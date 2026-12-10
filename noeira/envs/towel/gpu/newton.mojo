"""The towel's constraint solve on the device: the CPU's Newton
(`newton_solve.mojo`: elliptic cones, the discrete metric, MuJoCo 4.0.1's
line search and termination), without islands, one block per world at a
time.

The Hessian is stored by tiles of T x T: only the lower tiles of its
pattern (Mtilde's, the active contacts', and the fill a tile Cholesky
makes), at most `tcap` a block (from the scene, `tables.towel_tile_cap`).
The pattern is rebuilt at every assembly as column bitsets in shared
memory (`assemble_hessian`); a world whose pattern is past `tcap` stops
its iterations and raises `FL_TILES`. Newton starts from the warm start
when there is one; without one (the first step after a reset), the
smooth acceleration is solved first from Mtilde alone and the cheaper of
the two starts is taken, as MuJoCo always does (`-D
NOEIRA_TOWEL_MUJOCO_START` restores that at every step).

H is stored in its own order: dof d sits at position `pos(d)` (`NL.i_pos`,
from `tables.dof_positions`: the free vertices in reverse Cuthill-McKee
order of Mtilde's pattern, which a tile Cholesky fills less). Only the
assembly and the solve (`tile_solve_dofs`, through `v_t`) see positions;
every other vector is in dof order. `-D NOEIRA_TOWEL_NEWTON_TIMERS=1`
builds the per-phase timers (`So101TowelBatchedGpuEnv.newton_timers`).

`newton_pool` launches a fixed number of blocks that take worlds from an
atomic counter (cleared before the launch); the Hessian's tiles and
their map (`HT`) are the block's scratch. `newton` is the same solve with
one block per world.

The sizes come from the scene (`NL`, built by `tables.build_towel_tables`
and passed to every kernel that reads a slot). The problem of world w is
`pf[w * l.pf() ...]` / `pi[w * l.pib() ...]` (`NL`'s slots), packed by
`chain.packk`; the answer is `V[w * NVEC * l.np + l.v_q() ...]`, and
`outi[w * NOUT ...]` the iterations, the line search's evaluations, the
flags (`FL_TILES`) and the largest pattern in tiles.
"""
from std.math import sqrt
from .config import TOWEL_GDT, TOWEL_MUJOCO_START, TOWEL_SUP
from std.sys import size_of, get_defined_int
from std.utils.static_tuple import StaticTuple
from max.gpu import MAX_THREADS_PER_BLOCK_METADATA
from std.memory import stack_allocation
from std.sys._assembly import inlined_assembly
from std.atomic import Atomic, Ordering
from max.gpu import thread_idx, block_idx
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from max.gpu.primitives import warp
from max.gpu.host import DeviceContext

comptime DT = TOWEL_GDT
comptime IS64 = DT == DType.float64
comptime F = Scalar[DT]
comptime V4 = SIMD[DT, 4]
comptime P = Pointer[F, MutAnyOrigin]
comptime PI = Pointer[Int32, MutAnyOrigin]
comptime PU = Pointer[F, MutUntrackedOrigin]
comptime PIU = Pointer[Int32, MutUntrackedOrigin]
comptime PL = Pointer[Int64, MutAnyOrigin]


@always_inline
def gtimer() -> Int64:
    """The global timer of the device, read as a volatile instruction so it
    is never merged or moved; 0 unless the timers are built in."""
    comptime if TIMERS:
        return Int64(inlined_assembly["mov.u64 $0, %globaltimer;", UInt64, constraints="=l", has_side_effect=True]())
    else:
        return 0


comptime TIMERS = get_defined_int["NOEIRA_TOWEL_NEWTON_TIMERS", 0]() != 0  # per-phase device timers (profiling only; `So101TowelBatchedGpuEnv.newton_timers`)
comptime SMOOTH = True  # the smooth solve on the device
comptime WARMSTART = not TOWEL_MUJOCO_START  # a valid warm start skips the smooth solve
comptime NTM = 17  # init, assemble, factor, solve, line search, update, total, factors, 3 factor parts, trailing columns from pan / reloaded, the assembly's pattern / zeroing / Mtilde and scalar rows / contacts
comptime SH = Pointer[F, MutAnyOrigin, address_space=AddressSpace.SHARED]
comptime SHI = Pointer[Int32, MutAnyOrigin, address_space=AddressSpace.SHARED]
comptime SHU = Pointer[UInt32, MutAnyOrigin, address_space=AddressSpace.SHARED]

comptime T = 32
comptime TT = T * T  # a stored tile, row-major
comptime NTLMAX = 192  # tiles a side the shared column bitsets hold: nv <= NTLMAX * T (a 45x45 towel)
comptime NWMAX = NTLMAX // 32  # a column's words
comptime NOUT = 4  # a world's outputs: iterations, line search evaluations, flags, largest pattern in tiles
comptime FL_TILES = 1024  # the pattern had more tiles than the block holds (chain.FL_TILES)
comptime TPB = 256
comptime NG = TPB // T
comptime LD = T + 1
comptime PANEL = get_defined_int["G3_PANEL", 2 if IS64 else NG]()  # panel tiles staged at once (shared memory)
comptime MINB = get_defined_int["G3_MINB", 1]()  # blocks per SM the register allocation must allow
comptime SUP = TOWEL_SUP  # a contact's dofs (`config`): a shell's 18, two triangles' 6 vertices (a self contact); an arm body against a triangle is at most 6 + 9
comptime NS = 16
comptime ASM_WARP = get_defined_int["NOEIRA_TOWEL_ASM_WARP", 1]() != 0  # the assembly takes a contact a warp, a lane a support dof (0: a contact a thread)
comptime NWARP = TPB // 32
comptime ASM_RED = get_defined_int["NOEIRA_TOWEL_ASM_RED", 1]() != 0  # the contacts' adds as PTX `red` (no value back), not `atom`


@always_inline
def hadd(p: PU, v: F):
    """*p += v, atomically; nothing is read back (`red.add`), so a warp
    does not wait for it."""
    comptime if ASM_RED:
        comptime if IS64:
            inlined_assembly["red.add.f64 [$0], $1;", NoneType, constraints="l,d", has_side_effect=True](UInt64(Int(p)), v)
        else:
            inlined_assembly["red.add.f32 [$0], $1;", NoneType, constraints="l,f", has_side_effect=True](UInt64(Int(p)), v)
    else:
        _ = Atomic.fetch_add(p, v)
comptime NVEC = 7  # qacc, Ma, grad, search, Mv, qfrc, the solve's permuted copy
comptime NHDR = 8  # the int block's header: nv, nc, ns, niter, lsiter, warm start on, -, -


@fieldwise_init
struct NL(TrivialRegisterPassable):
    """The solve's sizes, which come from the scene, and the slots they
    place: a problem's float block (`o_*`, `pf` long), its int block (`i_*`,
    `pib` long) and a world's vectors (`v_*`, `NVEC * np` long).
    - `np`: the dofs padded to a whole tile (`ntl` tiles a side);
    - `mtcap`: Mtilde's entries;
    - `mc`: the active contacts a world can hold."""

    var np: Int
    var ntl: Int
    var mtcap: Int
    var mc: Int

    # float block
    @always_inline
    def o_qsm(self) -> Int:
        return 0

    @always_inline
    def o_fsm(self) -> Int:
        return self.np

    @always_inline
    def o_qws(self) -> Int:
        return 2 * self.np

    @always_inline
    def o_ma(self) -> Int:
        return 3 * self.np

    @always_inline
    def o_mtv(self) -> Int:
        return 4 * self.np

    @always_inline
    def o_cp(self) -> Int:
        return 4 * self.np + self.mtcap

    @always_inline
    def o_jn(self) -> Int:
        return self.o_cp() + self.mc * 10

    @always_inline
    def o_jt0(self) -> Int:
        return self.o_jn() + self.mc * SUP

    @always_inline
    def o_jt1(self) -> Int:
        return self.o_jt0() + self.mc * SUP

    @always_inline
    def o_sr(self) -> Int:
        return self.o_jt1() + self.mc * SUP

    @always_inline
    def o_sc(self) -> Int:
        return self.o_sr() + NS * 5

    @always_inline
    def o_qref(self) -> Int:
        return self.o_sc() + 3

    @always_inline
    def pf(self) -> Int:
        return self.o_qref() + self.np

    @always_inline
    def nw(self) -> Int:
        """The words of a column's bitset."""
        return (self.ntl + 31) // 32

    # int block
    @always_inline
    def i_rp(self) -> Int:
        return NHDR

    @always_inline
    def i_col(self) -> Int:
        return NHDR + self.np + 1

    @always_inline
    def i_nsup(self) -> Int:
        return self.i_col() + self.mtcap

    @always_inline
    def i_sup(self) -> Int:
        return self.i_nsup() + self.mc

    @always_inline
    def i_sdof(self) -> Int:
        return self.i_sup() + self.mc * SUP

    @always_inline
    def i_skind(self) -> Int:
        return self.i_sdof() + NS

    @always_inline
    def i_bits(self) -> Int:
        """The scene's pattern: column j's bitset at j * nw (lower part)."""
        return self.i_skind() + NS

    @always_inline
    def i_pos(self) -> Int:
        """Each dof's position in H (`tables`: the arm first, then the free
        vertices in reverse Cuthill-McKee order); the padding's own."""
        return self.i_bits() + self.ntl * self.nw()

    @always_inline
    def pib(self) -> Int:
        return self.i_pos() + self.np

    # a world's vectors
    @always_inline
    def v_q(self) -> Int:
        return 0

    @always_inline
    def v_ma(self) -> Int:
        return self.np

    @always_inline
    def v_g(self) -> Int:
        return 2 * self.np

    @always_inline
    def v_s(self) -> Int:
        return 3 * self.np

    @always_inline
    def v_mv(self) -> Int:
        return 4 * self.np

    @always_inline
    def v_qf(self) -> Int:
        return 5 * self.np

    @always_inline
    def v_t(self) -> Int:
        """`tile_solve_dofs`' right-hand side in H's positions."""
        return 6 * self.np


@always_inline
def nl_of[NPC: Int = 0](np_: Int64, mtcap_: Int64, mc_: Int64) -> NL:
    """The sizes a kernel gets as arguments (`np` already a whole tile);
    `NPC` > 0 is `np` known at compile time (the caller checked it)."""
    var np: Int
    comptime if NPC > 0:
        np = NPC
    else:
        np = Int(np_)
    return NL(np, np // T, Int(mtcap_), Int(mc_))


def nl_for(nv: Int, nnz: Int, mc: Int) -> NL:
    """The host's: `nv` padded to a whole tile, `nnz` Mtilde's entries."""
    var np = ((max(nv, 1) + T - 1) // T) * T
    return NL(np, np // T, nnz, mc)


comptime CW = 9  # jn jt0 jt1 fn ft0 ft1 jsn jst0 jst1

comptime E_SAT = 0
comptime E_QUAD = 1
comptime E_CONE = 2
comptime SROW_LIMIT = 0
comptime SROW_EQ = 2
comptime S_SAT = 0
comptime S_QUAD = 1
comptime S_LNEG = 2
comptime S_LPOS = 3
comptime ELL_MINVAL = 1e-12
comptime PRIMAL_MINVAL = 1e-12
comptime SEARCH_MINVAL = 1e-15 if IS64 else 1e-12
comptime LS_SLOPE_DROP_F32 = 1e-5
comptime STALL_RUN_F32 = 2
comptime LS_MAX = 50


# ── reductions ─────────────────────────────────────────────────────────────
@always_inline
def bsum3(a: F, b: F, c: F, red: SH, tid: Int) -> V4:
    """Block sums of three values; every thread gets the same three."""
    red[unsafe_offset=tid] = a
    red[unsafe_offset=TPB + tid] = b
    red[unsafe_offset=2 * TPB + tid] = c
    barrier()
    var h = TPB // 2
    while h > 0:
        if tid < h:
            red[unsafe_offset=tid] += red[unsafe_offset=tid + h]
            red[unsafe_offset=TPB + tid] += red[unsafe_offset=TPB + tid + h]
            red[unsafe_offset=2 * TPB + tid] += red[unsafe_offset=2 * TPB + tid + h]
        barrier()
        h //= 2
    var r = V4(red[unsafe_offset=0], red[unsafe_offset=TPB], red[unsafe_offset=2 * TPB], 0)
    barrier()
    return r


# ── one elliptic contact, condim 3 (elliptic_cone.mojo) ───────────────────
@always_inline
def ell_zone(jn: F, jt0: F, jt1: F, mu: F, fr0: F, fr1: F) -> Int:
    var N = jn * mu
    var u0 = jt0 * fr0
    var u1 = jt1 * fr1
    var Tn = sqrt(u0 * u0 + u1 * u1)
    if N >= mu * Tn or (Tn <= 0 and N >= 0):
        return E_SAT
    if mu * N + Tn <= 0 or (Tn <= 0 and N < 0):
        return E_QUAD
    return E_CONE


@always_inline
def ell_force(z: Int, jn: F, jt0: F, jt1: F, mu: F, Dn: F, Dt0: F, Dt1: F, fr0: F, fr1: F) -> V4:
    if z == E_SAT:
        return V4(0)
    if z == E_QUAD:
        return V4(-Dn * jn, -Dt0 * jt0, -Dt1 * jt1, 0)
    var N = jn * mu
    var u0 = jt0 * fr0
    var u1 = jt1 * fr1
    var Tn = sqrt(u0 * u0 + u1 * u1)
    var Ts = Tn if Tn > F(ELL_MINVAL) else F(ELL_MINVAL)
    var Dm = Dn / (mu * mu * (1 + mu * mu))
    var fnc = -Dm * (N - mu * Tn) * mu
    return V4(fnc, -fnc * (u0 / Ts) * fr0, -fnc * (u1 / Ts) * fr1, 0)


@always_inline
def ell_cost(z: Int, jn: F, jt0: F, jt1: F, mu: F, Dn: F, Dt0: F, Dt1: F, fr0: F, fr1: F) -> F:
    if z == E_SAT:
        return 0
    if z == E_QUAD:
        return F(0.5) * Dn * jn * jn + F(0.5) * Dt0 * jt0 * jt0 + F(0.5) * Dt1 * jt1 * jt1
    var N = jn * mu
    var u0 = jt0 * fr0
    var u1 = jt1 * fr1
    var Tn = sqrt(u0 * u0 + u1 * u1)
    var Dm = Dn / (mu * mu * (1 + mu * mu))
    var r = N - mu * Tn
    return F(0.5) * Dm * r * r


@always_inline
def ell_hblock(z: Int, jn: F, jt0: F, jt1: F, mu: F, Dn: F, Dt0: F, Dt1: F, fr0: F, fr1: F) -> SIMD[DT, 16]:
    """The 3x3 row-space block (row-major, stride 3), PSD-projected."""
    var H = SIMD[DT, 16](0)
    if z == E_SAT:
        return H
    if z == E_QUAD:
        H[0] = Dn
        H[4] = Dt0
        H[8] = Dt1
        return H
    var N = jn * mu
    var Tn = sqrt((jt0 * fr0) * (jt0 * fr0) + (jt1 * fr1) * (jt1 * fr1))
    var Ts = Tn if Tn > F(ELL_MINVAL) else F(ELL_MINVAL)
    var Dm = Dn / (mu * mu * (1 + mu * mu))
    var uh0 = jt0 * fr0 / Ts
    var uh1 = jt1 * fr1 / Ts
    H[0] = 1
    H[1] = -mu * uh0
    H[2] = -mu * uh1
    var scl = mu * (N / Ts)
    H[4] = scl * uh0 * uh0
    H[5] = scl * uh1 * uh0
    H[8] = scl * uh1 * uh1
    scl = mu * mu - scl
    H[4] += scl
    H[8] += scl
    var sv = SIMD[DT, 4](mu, fr0, fr1, 0)
    comptime for k in range(3):
        comptime for j in range(k, 3):
            H[k * 3 + j] *= (Dm * sv[k]) * sv[j]
    comptime for k in range(3):
        comptime for j in range(k + 1, 3):
            H[j * 3 + k] = H[k * 3 + j]
    # Cholesky with pivots clamped at 1e-15, then L L'
    comptime for j in range(3):
        var tj = H[j * 3 + j]
        comptime for k in range(j):
            tj -= H[j * 3 + k] * H[j * 3 + k]
        if tj < F(1e-15):
            tj = F(1e-15)
        H[j * 3 + j] = sqrt(tj)
        var inv = F(1) / H[j * 3 + j]
        comptime for i in range(j + 1, 3):
            var v = H[i * 3 + j]
            comptime for k in range(j):
                v -= H[i * 3 + k] * H[j * 3 + k]
            H[i * 3 + j] = v * inv
    var L = H
    comptime for i in range(3):
        comptime for j in range(i + 1):
            var acc = F(0)
            comptime for k in range(j + 1):
                acc += L[i * 3 + k] * L[j * 3 + k]
            H[i * 3 + j] = acc
            H[j * 3 + i] = acc
    return H


@always_inline
def ell_line(a: F, jn: F, jt0: F, jt1: F, sn: F, st0: F, st1: F, mu: F, Dn: F, Dt0: F, Dt1: F,
             fr0: F, fr1: F) -> V4:
    """`ell_line_eval`: (shifted cost, d1, d2) of one contact at alpha a."""
    var q0 = jn * Dn * jn + jt0 * Dt0 * jt0 + jt1 * Dt1 * jt1
    var q1 = sn * Dn * jn + st0 * Dt0 * jt0 + st1 * Dt1 * jt1
    var q2 = sn * Dn * sn + st0 * Dt0 * st0 + st1 * Dt1 * st1
    q0 *= F(0.5)
    q2 *= F(0.5)
    var U0 = jn * mu
    var V0 = sn * mu
    var u0 = jt0 * fr0
    var u1 = jt1 * fr1
    var v0 = st0 * fr0
    var v1 = st1 * fr1
    var w0 = u0 + a * v0
    var w1 = u1 + a * v1
    var UU = u0 * u0 + u1 * u1
    var Tsq = w0 * w0 + w1 * w1
    var WV = w0 * v0 + w1 * v1
    var Tsqd = a * v0 * (u0 + w0) + a * v1 * (u1 + w1)
    var Dm = Dn / (mu * mu * (1 + mu * mu))
    var T0 = sqrt(UU)
    var Tn = sqrt(Tsq)
    var z0: Int
    if T0 <= 0:
        z0 = 2 if U0 < 0 else 1
    elif U0 >= mu * T0:
        z0 = 1
    elif mu * U0 + T0 <= 0:
        z0 = 2
    else:
        z0 = 3
    var N = U0 + a * V0
    var za: Int
    if Tn <= 0:
        za = 2 if N < 0 else 1
    elif N >= mu * Tn:
        za = 1
    elif mu * N + Tn <= 0:
        za = 2
    else:
        za = 3
    var cost = F(0)
    if z0 == 2 and za == 2:
        cost = a * a * q2 + a * q1
    elif z0 == 3 and za == 3:
        var rd = a * V0 - mu * (Tsqd / (Tn + T0))
        var r0 = U0 - mu * T0
        cost = F(0.5) * Dm * rd * (2 * r0 + rd)
    elif z0 == 3 and za == 2:
        var b0 = mu * U0 + T0
        cost = a * (a * q2 + q1) + F(0.5) * Dm * b0 * b0
    elif z0 == 2 and za == 3:
        var b = mu * N + Tn
        cost = a * (a * q2 + q1) - F(0.5) * Dm * b * b
    elif z0 == 1 and za == 2:
        cost = a * a * q2 + a * q1 + q0
    elif z0 == 1 and za == 3:
        var r = N - mu * Tn
        cost = F(0.5) * Dm * r * r
    elif z0 == 3 and za == 1:
        var r0 = U0 - mu * T0
        cost = -F(0.5) * Dm * r0 * r0
    elif z0 == 2 and za == 1:
        cost = -q0
    var d1 = F(0)
    var d2 = F(0)
    if za == 2:
        d1 = Dn * (jn + a * sn) * sn + Dt0 * (jt0 + a * st0) * st0 + Dt1 * (jt1 + a * st1) * st1
        d2 = Dn * sn * sn + Dt0 * st0 * st0 + Dt1 * st1 * st1
    elif za == 3:
        var djk = (w0 / Tn) * v1 - (w1 / Tn) * v0
        var det = djk * djk
        var dN = V0 - mu * (WV / Tn)
        d1 = Dm * (N - mu * Tn) * dN
        d2 = Dm * (dN * dN + (N / Tn - mu) * (-mu * det))
    return V4(cost, d1, d2, 0)


# ── scalar rows (scalar_rows.mojo) ─────────────────────────────────────────
@always_inline
def srow_state(kind: Int, jar: F, R: F, floss: F) -> Int:
    if kind == SROW_EQ:
        return S_QUAD
    if kind == SROW_LIMIT:
        return S_SAT if jar >= 0 else S_QUAD
    if jar <= -R * floss:
        return S_LNEG
    if jar >= R * floss:
        return S_LPOS
    return S_QUAD


@always_inline
def srow_force(st: Int, jar: F, D: F, floss: F) -> F:
    if st == S_QUAD:
        return -D * jar
    if st == S_LNEG:
        return floss
    if st == S_LPOS:
        return -floss
    return 0


@always_inline
def srow_cost(st: Int, jar: F, D: F, R: F, floss: F) -> F:
    if st == S_QUAD:
        return F(0.5) * D * jar * jar
    if st == S_LNEG:
        return -F(0.5) * R * floss * floss - floss * jar
    if st == S_LPOS:
        return -F(0.5) * R * floss * floss + floss * jar
    return 0


# ── the world's pieces ─────────────────────────────────────────────────────
@fieldwise_init
struct W(TrivialRegisterPassable):
    """One world's addresses: problem blocks and scratch offsets."""
    var pf: PU
    var fo: Int
    var pi: PIU
    var io: Int
    var H: PU
    var ho: Int
    var HT: PIU
    var hto: Int
    var tcap: Int
    var V: PU
    var vo: Int
    var C: PU
    var co: Int
    var CI: PIU
    var cio: Int
    var SR: PU
    var so: Int
    var SRI: PIU
    var sio: Int
    var nv: Int
    var nc: Int
    var ns: Int
    var l: NL

    @always_inline
    def f(self, k: Int) -> F:
        return self.pf[unsafe_offset=self.fo + k]

    @always_inline
    def i(self, k: Int) -> Int:
        return Int(self.pi[unsafe_offset=self.io + k])

    @always_inline
    def v(self, k: Int) -> F:
        return self.V[unsafe_offset=self.vo + k]

    @always_inline
    def setv(self, k: Int, x: F):
        self.V[unsafe_offset=self.vo + k] = x

    @always_inline
    def mk(self) -> Int:
        """The contacts' tile marks, column-major (ntl x ntl)."""
        return self.hto

    @always_inline
    def sm(self) -> Int:
        """The tiles' slots, row-major (ntl x ntl; only the pattern's are current)."""
        return self.hto + self.l.ntl * self.l.ntl

    @always_inline
    def rw(self) -> Int:
        """The columns' row lists, by slot (tcap)."""
        return self.hto + 2 * self.l.ntl * self.l.ntl

    @always_inline
    def row(self, q: Int) -> Int:
        return Int(self.HT[unsafe_offset=self.rw() + q])

    @always_inline
    def slot(self, ti: Int, tj: Int) -> Int:
        """Tile (ti, tj)'s slot; a one-tile H's (the soft block's) is 0,
        without a load."""
        if self.l.ntl == 1:
            return 0
        return Int(self.HT[unsafe_offset=self.sm() + ti * self.l.ntl + tj])

    @always_inline
    def pos(self, d: Int) -> Int:
        """Dof d's position in H."""
        return Int(self.pi[unsafe_offset=self.io + self.l.i_pos() + d])

    @always_inline
    def hix(self, r: Int, c: Int) -> Int:
        """H's entry at positions (r, c), r >= c, in its stored tile."""
        return self.ho + self.slot(r // T, c // T) * TT + (r % T) * T + c % T

    @always_inline
    def c(self, c: Int, k: Int) -> F:
        return self.C[unsafe_offset=self.co + c * CW + k]

    @always_inline
    def setc(self, c: Int, k: Int, x: F):
        self.C[unsafe_offset=self.co + c * CW + k] = x


@always_inline
def mt_mul(w: W, src: Int, dst: Int, x_from_pf: Bool, tid: Int):
    """V[dst] = Mt . x, x = V[src] (or the problem's float block at src)."""
    var r = tid
    while r < w.l.np:
        var acc = F(0)
        if r < w.nv:
            for p in range(w.i(w.l.i_rp() + r), w.i(w.l.i_rp() + r + 1)):
                var cidx = w.i(w.l.i_col() + p)
                var xv = w.f(src + cidx) if x_from_pf else w.v(src + cidx)
                acc += w.f(w.l.o_mtv() + p) * xv
        w.setv(dst + r, acc)
        r += TPB
    barrier()


@always_inline
def rows_at(w: W, q: Int, q_from_pf: Bool, detect: Bool, tid: Int) -> V4:
    """The jar, zone and force of every contact and scalar row at q; returns this
    thread's (zone changes, cones, row cost)."""
    var chg = F(0)
    var cones = F(0)
    var cost = F(0)
    var c = tid
    while c < w.nc:
        var cp = w.l.o_cp() + c * 10
        var mu = w.f(cp)
        var Dn = w.f(cp + 1)
        var Dt0 = w.f(cp + 3)
        var Dt1 = w.f(cp + 4)
        var fr0 = w.f(cp + 5)
        var fr1 = w.f(cp + 6)
        var jn = w.f(cp + 2)
        var jt0 = w.f(cp + 7)
        var jt1 = w.f(cp + 8)
        for a in range(w.i(w.l.i_nsup() + c)):
            var ix = w.i(w.l.i_sup() + c * SUP + a)
            var qa = w.f(q + ix) if q_from_pf else w.v(q + ix)
            jn += w.f(w.l.o_jn() + c * SUP + a) * qa
            jt0 += w.f(w.l.o_jt0() + c * SUP + a) * qa
            jt1 += w.f(w.l.o_jt1() + c * SUP + a) * qa
        var z = ell_zone(jn, jt0, jt1, mu, fr0, fr1)
        if detect and Int(w.CI[unsafe_offset=w.cio + c]) != z:
            chg += 1
        w.CI[unsafe_offset=w.cio + c] = Int32(z)
        var fo = ell_force(z, jn, jt0, jt1, mu, Dn, Dt0, Dt1, fr0, fr1)
        w.setc(c, 0, jn)
        w.setc(c, 1, jt0)
        w.setc(c, 2, jt1)
        w.setc(c, 3, fo[0])
        w.setc(c, 4, fo[1])
        w.setc(c, 5, fo[2])
        if z == E_CONE:
            cones += 1
        cost += ell_cost(z, jn, jt0, jt1, mu, Dn, Dt0, Dt1, fr0, fr1)
        c += TPB
    var s = tid
    while s < w.ns:
        var sp = w.l.o_sr() + s * 5
        var dof = w.i(w.l.i_sdof() + s)
        var qd = w.f(q + dof) if q_from_pf else w.v(q + dof)
        var jar = w.f(sp + 3) + w.f(sp) * qd
        var st = srow_state(w.i(w.l.i_skind() + s), jar, w.f(sp + 2), w.f(sp + 4))
        if detect and Int(w.SRI[unsafe_offset=w.sio + s]) != st:
            chg += 1
        w.SRI[unsafe_offset=w.sio + s] = Int32(st)
        w.SR[unsafe_offset=w.so + s * 3] = jar
        w.SR[unsafe_offset=w.so + s * 3 + 1] = srow_force(st, jar, w.f(sp + 1), w.f(sp + 4))
        cost += srow_cost(st, jar, w.f(sp + 1), w.f(sp + 2), w.f(sp + 4))
        s += TPB
    barrier()
    return V4(chg, cones, cost, 0)


@always_inline
def assemble_qfrc(w: W, tid: Int):
    var r = tid
    while r < w.l.np:
        w.setv(w.l.v_qf() + r, 0)
        r += TPB
    barrier()
    var c = tid
    while c < w.nc:
        if Int(w.CI[unsafe_offset=w.cio + c]) != E_SAT:
            var fnc = w.c(c, 3)
            var f0 = w.c(c, 4)
            var f1 = w.c(c, 5)
            for a in range(w.i(w.l.i_nsup() + c)):
                var ix = w.i(w.l.i_sup() + c * SUP + a)
                var g = w.f(w.l.o_jn() + c * SUP + a) * fnc + w.f(w.l.o_jt0() + c * SUP + a) * f0 + w.f(w.l.o_jt1() + c * SUP + a) * f1
                hadd(w.V.unsafe_offset(w.vo + w.l.v_qf() + ix), g)
        c += TPB
    var s = tid
    while s < w.ns:
        var dof = w.i(w.l.i_sdof() + s)
        hadd(w.V.unsafe_offset(w.vo + w.l.v_qf() + dof), w.f(w.l.o_sr() + s * 5) * w.SR[unsafe_offset=w.so + s * 3 + 1])
        s += TPB
    barrier()


@always_inline
def _popc(x0: UInt32) -> Int:
    """The set bits of a word."""
    var x = x0 - ((x0 >> 1) & 0x55555555)
    x = (x & 0x33333333) + ((x >> 2) & 0x33333333)
    x = (x + (x >> 4)) & 0x0F0F0F0F
    return Int((x * 0x01010101) >> 24)


@always_inline
def _ctz(x0: UInt32) -> Int:
    """The lowest set bit of a non-zero word."""
    var x = x0
    var n = 0
    if (x & 0xFFFF) == 0:
        n += 16
        x >>= 16
    if (x & 0xFF) == 0:
        n += 8
        x >>= 8
    if (x & 0xF) == 0:
        n += 4
        x >>= 4
    if (x & 0x3) == 0:
        n += 2
        x >>= 2
    if (x & 0x1) == 0:
        n += 1
    return n


@always_inline
def hset(w: W, st: SH, r: Int, c: Int, v: F):
    """H(r, c) = v, r >= c: a one-tile H's in the staging tile `st`
    (`assemble_hessian` copies it out), a larger one's in its stored tile."""
    if w.l.ntl == 1:
        st[unsafe_offset=r * LD + c] = v
    else:
        w.H[unsafe_offset=w.hix(r, c)] = v


@always_inline
def hacc(w: W, st: SH, r: Int, c: Int, v: F):
    """H(r, c) += v, r >= c, atomically: a one-tile H's in the staging tile
    `st` (shared memory, the SM's own atomics), a larger one's in its
    stored tile (`hadd`, the L2's)."""
    if w.l.ntl == 1:
        # relaxed: the default order is sequentially consistent, a fence
        # an add (the pick 472k -> 342k world-steps/s)
        _ = Atomic.fetch_add[ordering=Ordering.RELAXED](st.unsafe_offset(r * LD + c), v)
    else:
        hadd(w.H.unsafe_offset(w.hix(r, c)), v)


comptime NACL = TPB + NWARP  # `_actives`' list and its warps' counts
comptime NSMALL = get_defined_int["NOEIRA_TOWEL_ASM_NSMALL", 6]()  # an active contact of at most this many dofs (a vertex on a plane: 3) is a thread's, a larger one a warp's


@always_inline
def _actives(w: W, acl: SHI, base: Int, tid: Int) -> Int:
    """The active (not satisfied) contacts of more than NSMALL dofs among
    base..base+TPB-1, in order, into acl[0..]; returns their count. Every
    thread gets it."""
    var lane = tid % 32
    var wp = tid // 32
    var c = base + tid
    var f = Int32(0)
    if c < w.nc and Int(w.CI[unsafe_offset=w.cio + c]) != E_SAT and w.i(w.l.i_nsup() + c) > NSMALL:
        f = 1
    var s = f
    var d = 1
    while d < 32:
        var t = warp.shuffle_idx(s, UInt32(max(lane - d, 0)))
        if lane >= d:
            s += t
        d *= 2
    if lane == 31:
        acl[unsafe_offset=TPB + wp] = s
    barrier()
    var off = Int32(0)
    var na = Int32(0)
    for q in range(NWARP):
        var x = acl[unsafe_offset=TPB + q]
        if q < wp:
            off += x
        na += x
    if f != 0:
        acl[unsafe_offset=Int(off + s - 1)] = Int32(c)
    barrier()
    return Int(na)


@always_inline
def assemble_hessian(w: W, bits: SHU, cp: SHI, acl: SHI, st: SH, tid: Int, tm: PL, to: Int) -> Int:
    """The pattern, then H's stored tiles: Mt + scalar rows + contact blocks;
    the padding dofs get 1 on the diagonal. Returns the pattern's tiles;
    past the block's `W.tcap` nothing is written (the caller flags it).

    The pattern, as column bitsets in shared memory (`bits`, word q of
    column j holds rows 32q..32q+31, lower part only):
    - the scene's (Mtilde's and the diagonal, `NL.i_bits`);
    - the tile pairs of every active contact's support, marked in the
      block's map (`W.mk`, cleared as it is read); a one-tile H (the soft
      block's, nv <= 32) has none, and skips the contacts (RTX 5090,
      float32, the pick at 4,096 worlds: the pattern 28 -> 6 us of the
      block's clock a world-step in the lift, the pick 448k -> 472k
      world-steps/s). A one-tile H is also built in the staging tile `st`
      (shared memory; `hset`, `hacc`) and copied out at the end: the
      adds were the contacts' largest part (by doubling, about 20 of their
      66 us in the lift), on the L2's atomics;
    - the tile Cholesky's fill: column k's rows below its first one go to
      that row's column (the elimination tree), one warp, lane q on word q.
    Then the columns' row lists (`W.rw`, ascending; `cp`: each column's
    first slot, the diagonal tile's) and the tiles' slots (`W.sm`).

    An active contact of at most NSMALL dofs (a vertex on the table) is a
    thread's; a larger one (two triangles: 18) is a warp's, lane a on its
    support dof a, column b by shuffle (`_actives` lists them, TPB at a
    time). The adds into H are `red` (`hadd`): a warp does not wait on
    them, which was most of the assembly (RTX 5090, float32, D0 with a 9x9
    towel on it at rest, 1,900 active contacts: the contacts 3.6 -> 0.74
    ms a world-step; a warp a contact with `atom` 3.3, plain racy adds
    0.5). `-D NOEIRA_TOWEL_ASM_WARP=0` / `NOEIRA_TOWEL_ASM_RED=0` restore a
    contact a thread / `atom`."""
    var tq = gtimer()
    var ntl = w.l.ntl
    var nw = w.l.nw()
    var lane = tid % 32
    if ntl == 1:
        pass  # one tile: no contact marks a tile below the diagonal
    elif ASM_WARP:
        var cs = tid
        while cs < w.nc:
            if Int(w.CI[unsafe_offset=w.cio + cs]) != E_SAT:
                var n = w.i(w.l.i_nsup() + cs)
                if n <= NSMALL:
                    for a in range(n):
                        var ta = w.pos(w.i(w.l.i_sup() + cs * SUP + a)) // T
                        for b in range(n):
                            var tb = w.pos(w.i(w.l.i_sup() + cs * SUP + b)) // T
                            if ta > tb:
                                w.HT[unsafe_offset=w.mk() + tb * ntl + ta] = 1
            cs += TPB
        # the larger ones, TPB at a time, then a warp each
        var base = 0
        while base < w.nc:
            var na = _actives(w, acl, base, tid)
            var k = tid // 32
            while k < na:
                var cm = Int(acl[unsafe_offset=k])
                var n = w.i(w.l.i_nsup() + cm)
                var ta = Int32(0)
                if lane < n:
                    ta = Int32(w.pos(w.i(w.l.i_sup() + cm * SUP + lane)) // T)
                for b in range(n):
                    var tb = warp.shuffle_idx(ta, UInt32(b))
                    if lane < n and ta > tb:
                        w.HT[unsafe_offset=w.mk() + Int(tb) * ntl + Int(ta)] = 1
                k += NWARP
            barrier()
            base += TPB
    else:
        var cm = tid
        while cm < w.nc:
            if Int(w.CI[unsafe_offset=w.cio + cm]) != E_SAT:
                var n = w.i(w.l.i_nsup() + cm)
                for a in range(n):
                    var ta = w.pos(w.i(w.l.i_sup() + cm * SUP + a)) // T
                    for b in range(n):
                        var tb = w.pos(w.i(w.l.i_sup() + cm * SUP + b)) // T
                        if ta > tb:
                            w.HT[unsafe_offset=w.mk() + tb * ntl + ta] = 1
            cm += TPB
    barrier()
    var e = tid
    while e < ntl * nw:
        var j = e // nw
        var q = e % nw
        var word = w.pi[unsafe_offset=w.io + w.l.i_bits() + e].cast[DType.uint32]()
        for b in range(32):
            var i = q * 32 + b
            if i > j and i < ntl:
                var mo = w.mk() + j * ntl + i
                if w.HT[unsafe_offset=mo] != 0:
                    word |= UInt32(1) << UInt32(b)
                    w.HT[unsafe_offset=mo] = 0
        bits[unsafe_offset=e] = word
        e += TPB
    barrier()
    if tid < 32:
        for k in range(ntl):
            var word = UInt32(0)
            if tid < nw:
                word = bits[unsafe_offset=k * nw + tid]
                var lo = k + 1 - tid * 32
                if lo >= 32:
                    word = 0
                elif lo > 0:
                    word &= ~((UInt32(1) << UInt32(lo)) - 1)
            var fr = Int32(ntl)
            if word != 0:
                fr = Int32(tid * 32 + _ctz(word))
            var sh = 16
            while sh > 0:
                fr = min(fr, warp.shuffle_xor(fr, UInt32(sh)))
                sh //= 2
            var p = Int(fr)
            if p < ntl and tid < nw:
                bits[unsafe_offset=p * nw + tid] |= word
    barrier()
    var j = tid
    while j < ntl:
        var cnt = 0
        for q in range(nw):
            cnt += _popc(bits[unsafe_offset=j * nw + q])
        cp[unsafe_offset=j + 1] = Int32(cnt)
        j += TPB
    barrier()
    if tid == 0:
        cp[unsafe_offset=0] = 0
        for jj in range(ntl):
            cp[unsafe_offset=jj + 1] += cp[unsafe_offset=jj]
    barrier()
    var ntile = Int(cp[unsafe_offset=ntl])
    if ntile > w.tcap:
        return ntile
    j = tid
    while j < ntl:
        var s = Int(cp[unsafe_offset=j])
        for q in range(nw):
            var word = bits[unsafe_offset=j * nw + q]
            while word != 0:
                var i = q * 32 + _ctz(word)
                word &= word - 1
                w.HT[unsafe_offset=w.rw() + s] = Int32(i)
                w.HT[unsafe_offset=w.sm() + i * ntl + j] = Int32(s)
                s += 1
        j += TPB
    barrier()
    comptime if TIMERS:
        if tid == 0:
            var _tn = gtimer()
            tm[unsafe_offset=to + 13] += _tn - tq
            tq = _tn
    var z = tid
    if ntl == 1:
        while z < T * LD:
            st[unsafe_offset=z] = 0
            z += TPB
    else:
        while z < ntile * TT:
            w.H[unsafe_offset=w.ho + z] = 0
            z += TPB
    barrier()
    comptime if TIMERS:
        if tid == 0:
            var _tn = gtimer()
            tm[unsafe_offset=to + 14] += _tn - tq
            tq = _tn
    var r = tid
    while r < w.l.np:
        if r < w.nv:
            var pr = w.pos(r)
            for p in range(w.i(w.l.i_rp() + r), w.i(w.l.i_rp() + r + 1)):
                var pc = w.pos(w.i(w.l.i_col() + p))
                if pc <= pr:
                    hset(w, st, pr, pc, w.f(w.l.o_mtv() + p))
        else:
            hset(w, st, r, r, 1)
        r += TPB
    barrier()
    var s = tid
    while s < w.ns:
        if Int(w.SRI[unsafe_offset=w.sio + s]) == S_QUAD:
            var d = w.pos(w.i(w.l.i_sdof() + s))
            hacc(w, st, d, d, w.f(w.l.o_sr() + s * 5 + 1))
        s += TPB
    comptime if TIMERS:
        barrier()
        if tid == 0:
            var _tn = gtimer()
            tm[unsafe_offset=to + 15] += _tn - tq
            tq = _tn
    comptime if ASM_WARP:
        # a small contact a thread
        var cs2 = tid
        while cs2 < w.nc:
            var zc = Int(w.CI[unsafe_offset=w.cio + cs2])
            if zc != E_SAT:
                var n = w.i(w.l.i_nsup() + cs2)
                if n <= NSMALL:
                    var cpo = w.l.o_cp() + cs2 * 10
                    var Hb = ell_hblock(zc, w.c(cs2, 0), w.c(cs2, 1), w.c(cs2, 2), w.f(cpo), w.f(cpo + 1), w.f(cpo + 3),
                                        w.f(cpo + 4), w.f(cpo + 5), w.f(cpo + 6))
                    for a in range(n):
                        var ia = w.pos(w.i(w.l.i_sup() + cs2 * SUP + a))
                        var ja0 = w.f(w.l.o_jn() + cs2 * SUP + a)
                        var ja1 = w.f(w.l.o_jt0() + cs2 * SUP + a)
                        var ja2 = w.f(w.l.o_jt1() + cs2 * SUP + a)
                        var hj0 = ja0 * Hb[0] + ja1 * Hb[3] + ja2 * Hb[6]
                        var hj1 = ja0 * Hb[1] + ja1 * Hb[4] + ja2 * Hb[7]
                        var hj2 = ja0 * Hb[2] + ja1 * Hb[5] + ja2 * Hb[8]
                        for b in range(n):
                            var ib = w.pos(w.i(w.l.i_sup() + cs2 * SUP + b))
                            if ia >= ib:
                                var v = hj0 * w.f(w.l.o_jn() + cs2 * SUP + b) + hj1 * w.f(w.l.o_jt0() + cs2 * SUP + b) + hj2 * w.f(w.l.o_jt1() + cs2 * SUP + b)
                                hacc(w, st, ia, ib, v)
            cs2 += TPB
        # a larger contact a warp: lane a holds support dof a (its position,
        # its Jacobian column and row a of J' Hb); column b comes by shuffle
        var base2 = 0
        while base2 < w.nc:
            var na2 = _actives(w, acl, base2, tid)
            var k2 = tid // 32
            while k2 < na2:
                var cw = Int(acl[unsafe_offset=k2])
                var zc = Int(w.CI[unsafe_offset=w.cio + cw])
                var cpo = w.l.o_cp() + cw * 10
                var Hb = ell_hblock(zc, w.c(cw, 0), w.c(cw, 1), w.c(cw, 2), w.f(cpo), w.f(cpo + 1), w.f(cpo + 3),
                                    w.f(cpo + 4), w.f(cpo + 5), w.f(cpo + 6))
                var n = w.i(w.l.i_nsup() + cw)
                var ia = Int32(0)
                var ja0 = F(0)
                var ja1 = F(0)
                var ja2 = F(0)
                if lane < n:
                    ia = Int32(w.pos(w.i(w.l.i_sup() + cw * SUP + lane)))
                    ja0 = w.f(w.l.o_jn() + cw * SUP + lane)
                    ja1 = w.f(w.l.o_jt0() + cw * SUP + lane)
                    ja2 = w.f(w.l.o_jt1() + cw * SUP + lane)
                var hj0 = ja0 * Hb[0] + ja1 * Hb[3] + ja2 * Hb[6]
                var hj1 = ja0 * Hb[1] + ja1 * Hb[4] + ja2 * Hb[7]
                var hj2 = ja0 * Hb[2] + ja1 * Hb[5] + ja2 * Hb[8]
                for b in range(n):
                    var ib = warp.shuffle_idx(ia, UInt32(b))
                    var jb0 = warp.shuffle_idx(ja0, UInt32(b))
                    var jb1 = warp.shuffle_idx(ja1, UInt32(b))
                    var jb2 = warp.shuffle_idx(ja2, UInt32(b))
                    if lane < n and ia >= ib:
                        var v = hj0 * jb0 + hj1 * jb1 + hj2 * jb2
                        hacc(w, st, Int(ia), Int(ib), v)
                k2 += NWARP
            barrier()
            base2 += TPB
    else:
        var c = tid
        while c < w.nc:
            var zc = Int(w.CI[unsafe_offset=w.cio + c])
            if zc != E_SAT:
                var cpo = w.l.o_cp() + c * 10
                var Hb = ell_hblock(zc, w.c(c, 0), w.c(c, 1), w.c(c, 2), w.f(cpo), w.f(cpo + 1), w.f(cpo + 3),
                                    w.f(cpo + 4), w.f(cpo + 5), w.f(cpo + 6))
                var n = w.i(w.l.i_nsup() + c)
                for a in range(n):
                    var ia = w.pos(w.i(w.l.i_sup() + c * SUP + a))
                    var ja = SIMD[DT, 4](w.f(w.l.o_jn() + c * SUP + a), w.f(w.l.o_jt0() + c * SUP + a), w.f(w.l.o_jt1() + c * SUP + a), 0)
                    # row a of Hb J: (Ja' Hb)_l
                    var hj0 = ja[0] * Hb[0] + ja[1] * Hb[3] + ja[2] * Hb[6]
                    var hj1 = ja[0] * Hb[1] + ja[1] * Hb[4] + ja[2] * Hb[7]
                    var hj2 = ja[0] * Hb[2] + ja[1] * Hb[5] + ja[2] * Hb[8]
                    for b in range(n):
                        var ib = w.pos(w.i(w.l.i_sup() + c * SUP + b))
                        if ia < ib:
                            continue
                        var v = hj0 * w.f(w.l.o_jn() + c * SUP + b) + hj1 * w.f(w.l.o_jt0() + c * SUP + b) + hj2 * w.f(w.l.o_jt1() + c * SUP + b)
                        if ntl == 1:
                            hacc(w, st, ia, ib, v)
                        else:
                            _ = Atomic.fetch_add(w.H.unsafe_offset(w.hix(ia, ib)), v)
            c += TPB
    barrier()
    if ntl == 1:
        # the staging tile out to H's one stored tile
        var e = tid
        while e < TT:
            w.H[unsafe_offset=w.ho + e] = st[unsafe_offset=(e // T) * LD + e % T]
            e += TPB
        barrier()
    comptime if TIMERS:
        if tid == 0:
            tm[unsafe_offset=to + 16] += gtimer() - tq
    return ntile


@always_inline
def tile_factor(w: W, cp: SHI, s: SH, pan: SH, tid: Int, tm: PL, to: Int):
    """A tile Cholesky: the stored tiles of H become L. Column k's tiles are
    the slots cp[k] (the diagonal) to cp[k + 1], rows ascending."""
    var tq = gtimer()
    var a = w.ho
    var A = w.H
    var g = tid // T
    var lane = tid % T
    for k in range(w.l.ntl):
        var c0 = Int(cp[unsafe_offset=k])
        var dk = a + c0 * TT
        var e = tid
        while e < T * T:
            s[unsafe_offset=(e // T) * LD + e % T] = A[unsafe_offset=dk + e]
            e += TPB
        barrier()
        if tid < T:
            # warp 0, lane = row, the row in registers; the other rows' L_cj
            # come by shuffle (same operations, same order)
            var row = SIMD[DT, T](0)
            comptime for c in range(T):
                row[c] = s[unsafe_offset=tid * LD + c]
            comptime for j in range(T):
                var d = sqrt(warp.shuffle_idx(row[j], UInt32(j)))
                var l = d if tid == j else row[j] / d
                if tid >= j:
                    row[j] = l
                comptime for c in range(j + 1, T):
                    var lc = warp.shuffle_idx(l, UInt32(c))
                    if tid > j and c <= tid:
                        row[c] -= l * lc
            comptime for c in range(T):
                s[unsafe_offset=tid * LD + c] = row[c]
        barrier()
        e = tid
        while e < T * T:
            var r = e // T
            var c = e % T
            if c <= r:
                A[unsafe_offset=dk + e] = s[unsafe_offset=r * LD + c]
            e += TPB
        comptime if TIMERS:
            if tid == 0:
                var _tn = gtimer()
                tm[unsafe_offset=to + 8] += _tn - tq
                tq = _tn
        var nlive = Int(cp[unsafe_offset=k + 1]) - c0 - 1
        var i0 = 0
        while i0 < nlive:
            # warp g takes the (i0 + g)-th live tile below the diagonal
            var live = g < PANEL and i0 + g < nlive
            var to_ = a + (c0 + 1 + i0 + g) * TT
            var tp = g * T * LD
            if live:
                for r in range(T):
                    pan[unsafe_offset=tp + r * LD + lane] = A[unsafe_offset=to_ + r * T + lane]
            barrier()
            if live:
                var rb = tp + lane * LD
                var x = SIMD[DT, T](0)
                comptime for c in range(T):
                    x[c] = pan[unsafe_offset=rb + c]
                comptime for c in range(T):
                    var v = x[c]
                    comptime for c2 in range(c):
                        v -= x[c2] * s[unsafe_offset=c * LD + c2]
                    x[c] = v / s[unsafe_offset=c * LD + c]
                comptime for c in range(T):
                    pan[unsafe_offset=rb + c] = x[c]
            barrier()
            if live:
                for r in range(T):
                    A[unsafe_offset=to_ + r * T + lane] = pan[unsafe_offset=tp + r * LD + lane]
            barrier()
            i0 += PANEL
        comptime if TIMERS:
            if tid == 0:
                var _tn = gtimer()
                tm[unsafe_offset=to + 9] += _tn - tq
                tq = _tn
        if nlive <= PANEL:
            # every live tile of the column is in pan (slot = its rank): all
            # pairs from there, no barrier between them
            comptime if TIMERS:
                if tid == 0 and nlive > 0:
                    tm[unsafe_offset=to + 11] += 1
            for sa in range(nlive):
                var jj = w.row(c0 + 1 + sa)
                for sb in range(sa, nlive):
                    var ii = w.row(c0 + 1 + sb)
                    var pj = sa * T * LD
                    var pi_ = sb * T * LD
                    var acc0 = F(0)
                    var acc1 = F(0)
                    var acc2 = F(0)
                    var acc3 = F(0)
                    for p in range(T):
                        var bj = pan[unsafe_offset=pj + lane * LD + p]
                        acc0 += pan[unsafe_offset=pi_ + g * LD + p] * bj
                        acc1 += pan[unsafe_offset=pi_ + (g + NG) * LD + p] * bj
                        acc2 += pan[unsafe_offset=pi_ + (g + 2 * NG) * LD + p] * bj
                        acc3 += pan[unsafe_offset=pi_ + (g + 3 * NG) * LD + p] * bj
                    var o = a + w.slot(ii, jj) * TT + lane
                    A[unsafe_offset=o + g * T] -= acc0
                    A[unsafe_offset=o + (g + NG) * T] -= acc1
                    A[unsafe_offset=o + (g + 2 * NG) * T] -= acc2
                    A[unsafe_offset=o + (g + 3 * NG) * T] -= acc3
            barrier()
            comptime if TIMERS:
                if tid == 0:
                    var _tn = gtimer()
                    tm[unsafe_offset=to + 10] += _tn - tq
                    tq = _tn
            continue
        comptime if TIMERS:
            if tid == 0:
                tm[unsafe_offset=to + 12] += 1
        var lj = 0
        var li = T * LD
        for sa in range(nlive):
            var jj = w.row(c0 + 1 + sa)
            var oj = a + (c0 + 1 + sa) * TT
            for r in range(g, T, NG):
                pan[unsafe_offset=lj + r * LD + lane] = A[unsafe_offset=oj + r * T + lane]
            for sb in range(sa, nlive):
                var ii = w.row(c0 + 1 + sb)
                var oi = a + (c0 + 1 + sb) * TT
                for r in range(g, T, NG):
                    pan[unsafe_offset=li + r * LD + lane] = A[unsafe_offset=oi + r * T + lane]
                barrier()
                var acc0 = F(0)
                var acc1 = F(0)
                var acc2 = F(0)
                var acc3 = F(0)
                for p in range(T):
                    var bj = pan[unsafe_offset=lj + lane * LD + p]
                    acc0 += pan[unsafe_offset=li + g * LD + p] * bj
                    acc1 += pan[unsafe_offset=li + (g + NG) * LD + p] * bj
                    acc2 += pan[unsafe_offset=li + (g + 2 * NG) * LD + p] * bj
                    acc3 += pan[unsafe_offset=li + (g + 3 * NG) * LD + p] * bj
                var o = a + w.slot(ii, jj) * TT + lane
                A[unsafe_offset=o + g * T] -= acc0
                A[unsafe_offset=o + (g + NG) * T] -= acc1
                A[unsafe_offset=o + (g + 2 * NG) * T] -= acc2
                A[unsafe_offset=o + (g + 3 * NG) * T] -= acc3
                barrier()
        barrier()
        comptime if TIMERS:
            if tid == 0:
                var _tn = gtimer()
                tm[unsafe_offset=to + 10] += _tn - tq
                tq = _tn


@always_inline
def _stage_diag(A: PU, dk: Int, sd: SH, tid: Int):
    """The tile at A[dk..] into shared memory, then a barrier."""
    var e = tid
    while e < T * T:
        sd[unsafe_offset=(e // T) * LD + e % T] = A[unsafe_offset=dk + e]
        e += TPB
    barrier()


@always_inline
def tile_solve_dofs(w: W, cp: SHI, red: SH, sd: SH, bo: Int, tid: Int):
    """`tile_solve` for V[bo..] in dof order: moved to H's positions
    (`v_t`), solved there, moved back."""
    var r = tid
    while r < w.l.np:
        w.setv(w.l.v_t() + w.pos(r), w.v(bo + r))
        r += TPB
    barrier()
    tile_solve(w, cp, red, sd, w.l.v_t(), tid)
    r = tid
    while r < w.l.np:
        w.setv(bo + r, w.v(w.l.v_t() + w.pos(r)))
        r += TPB
    barrier()


@always_inline
def tile_solve(w: W, cp: SHI, red: SH, sd: SH, bo: Int, tid: Int):
    """In place: V[bo..] becomes x with L L' x = b. Below the diagonal,
    warp g takes the tiles i with (i - k - 1) % NG == g, as the dense mask
    did (the same sums in the same order)."""
    var a = w.ho
    var A = w.H
    var b = w.V
    var bb = w.vo + bo
    var g = tid // T
    for k in range(w.l.ntl):
        var k0 = k * T
        var c0 = Int(cp[unsafe_offset=k])
        var c1 = Int(cp[unsafe_offset=k + 1])
        _stage_diag(A, a + c0 * TT, sd, tid)
        if tid < T:
            var xr = b[unsafe_offset=bb + k0 + tid]
            for c in range(T):
                var xc = warp.shuffle_idx(xr, UInt32(c)) / sd[unsafe_offset=c * LD + c]
                if tid == c:
                    xr = xc
                elif tid > c:
                    xr -= sd[unsafe_offset=tid * LD + c] * xc
            b[unsafe_offset=bb + k0 + tid] = xr
        barrier()
        var r = tid % T
        for q in range(c0 + 1, c1):
            var i = w.row(q)
            if (i - k - 1) % NG != g:
                continue
            var row = a + q * TT + r * T
            var acc = F(0)
            for c in range(T):
                acc += A[unsafe_offset=row + c] * b[unsafe_offset=bb + k0 + c]
            b[unsafe_offset=bb + i * T + r] -= acc
        barrier()
    var kk = w.l.ntl - 1
    while kk >= 0:
        var k0 = kk * T
        var c0 = Int(cp[unsafe_offset=kk])
        var c1 = Int(cp[unsafe_offset=kk + 1])
        var c = tid % T
        var acc = F(0)
        for q in range(c0 + 1, c1):
            var i = w.row(q)
            if (i - kk - 1) % NG != g:
                continue
            for rr in range(T):
                acc += A[unsafe_offset=a + q * TT + rr * T + c] * b[unsafe_offset=bb + i * T + rr]
        red[unsafe_offset=tid] = acc
        barrier()
        if tid < T:
            var sm = F(0)
            for gg in range(NG):
                sm += red[unsafe_offset=gg * T + tid]
            b[unsafe_offset=bb + k0 + tid] -= sm
        barrier()
        _stage_diag(A, a + c0 * TT, sd, tid)
        if tid < T:
            var xr = b[unsafe_offset=bb + k0 + tid]
            var cc = T - 1
            while cc >= 0:
                var xc = warp.shuffle_idx(xr, UInt32(cc)) / sd[unsafe_offset=cc * LD + cc]
                if tid == cc:
                    xr = xc
                elif tid < cc:
                    xr -= sd[unsafe_offset=cc * LD + tid] * xc
                cc -= 1
            b[unsafe_offset=bb + k0 + tid] = xr
        barrier()
        kk -= 1


@always_inline
def peval(w: W, a: F, ga: F, gb: F, red: SH, tid: Int) -> V4:
    """`PrimalEval`: (alpha, shifted cost, d0, d1) at a."""
    var co = F(0)
    var e1 = F(0)
    var e2 = F(0)
    var c = tid
    while c < w.nc:
        var cp = w.l.o_cp() + c * 10
        var r = ell_line(a, w.c(c, 0), w.c(c, 1), w.c(c, 2), w.c(c, 6), w.c(c, 7), w.c(c, 8), w.f(cp),
                         w.f(cp + 1), w.f(cp + 3), w.f(cp + 4), w.f(cp + 5), w.f(cp + 6))
        co += r[0]
        e1 += r[1]
        e2 += r[2]
        c += TPB
    var s = tid
    while s < w.ns:
        var sp = w.l.o_sr() + s * 5
        var kind = w.i(w.l.i_skind() + s)
        var D = w.f(sp + 1)
        var R = w.f(sp + 2)
        var fl = w.f(sp + 4)
        var jar = w.SR[unsafe_offset=w.so + s * 3]
        var js = w.SR[unsafe_offset=w.so + s * 3 + 2]
        var tj = jar + a * js
        var s1 = srow_state(kind, tj, R, fl)
        var s0 = Int(w.SRI[unsafe_offset=w.sio + s])
        co += srow_cost(s1, tj, D, R, fl) - srow_cost(s0, jar, D, R, fl)
        e1 += -srow_force(s1, tj, D, fl) * js
        if s1 == S_QUAD:
            e2 += D * js * js
        s += TPB
    var r = bsum3(co, e1, e2, red, tid)
    var d1 = ga + r[2]
    if d1 <= 0:
        d1 = F(PRIMAL_MINVAL)
    return V4(a, F(0.5) * ga * a * a + gb * a + r[0], ga * a + gb + r[1], d1)


@always_inline
def better(p: V4, cand: V4) -> Bool:
    """`updateBracket`'s test: same derivative sign, closer to zero."""
    return (p[2] < 0 and cand[2] < 0 and p[2] < cand[2]) or (p[2] > 0 and cand[2] > 0 and p[2] > cand[2])


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(TPB)))
@__llvm_metadata(`nvvm.minctasm`=SIMDLength(MINB))
@always_inline
def _newton_world(wid: Int, hb: Int, pf: P, pi: PI, nprob_: Int64, H: P, HT: PI, tcap: Int, V: P, C: P, CI: PI, SR: P,
                  SRI: PI, outi: PI, tm: PL, l: NL):
    """World `wid`'s solve; the Hessian's tiles and map are block `hb`'s
    scratch."""
    var tc = gtimer()
    var t0 = tc
    var tid = thread_idx.x
    var prob = wid % Int(nprob_)
    var fo = prob * l.pf()
    var io = prob * l.pib()
    var nv = Int(pi[unsafe_offset=io + 0])
    var nc = Int(pi[unsafe_offset=io + 1])
    var ns = Int(pi[unsafe_offset=io + 2])
    var niter = Int(pi[unsafe_offset=io + 3])
    var lsiter = Int(pi[unsafe_offset=io + 4])
    var ws = Int(pi[unsafe_offset=io + 5])
    var w = W(rebind[PU](pf), fo, rebind[PIU](pi), io, rebind[PU](H), hb * tcap * TT,
              rebind[PIU](HT), hb * (2 * l.ntl * l.ntl + tcap), tcap,
              rebind[PU](V), wid * NVEC * l.np,
              rebind[PU](C), wid * l.mc * CW, rebind[PIU](CI), wid * l.mc, rebind[PU](SR), wid * NS * 3, rebind[PIU](SRI), wid * NS,
              nv, nc, ns, l)
    var scale = w.f(l.o_sc())
    var tol = w.f(l.o_sc() + 1)
    var lstol = w.f(l.o_sc() + 2)
    var red = rebind[SH](stack_allocation[3 * TPB, F, address_space=AddressSpace.SHARED]())
    var sti = rebind[SH](stack_allocation[T * LD, F, address_space=AddressSpace.SHARED]())
    var pan = rebind[SH](stack_allocation[PANEL * T * LD, F, address_space=AddressSpace.SHARED]())
    var bits = rebind[SHU](stack_allocation[NTLMAX * NWMAX, UInt32, address_space=AddressSpace.SHARED]())
    var cpt = rebind[SHI](stack_allocation[NTLMAX + 1, Int32, address_space=AddressSpace.SHARED]())
    var acl = rebind[SHI](stack_allocation[NACL, Int32, address_space=AddressSpace.SHARED]())
    var fl = 0
    var tpeak = 0
    var nrows = nc + ns

    # By default a warm start that is on and not all zero (a reset zeroes
    # it) is the start, and the smooth solve is skipped: the problem is
    # strictly convex, so the start changes the path, not the minimum, and
    # the Gauss term reads FSM, not Mtilde qacc_smooth. MuJoCo instead
    # starts from the cheaper of qacc_smooth and the warm start
    # (`-D NOEIRA_TOWEL_MUJOCO_START`).
    var warm = False
    comptime if WARMSTART:
        if ws != 0:
            var aq = F(0)
            var rq = tid
            while rq < nv:
                aq += w.f(l.o_qws() + rq) * w.f(l.o_qws() + rq)
                rq += TPB
            warm = bsum3(aq, 0, 0, red, tid)[0] > F(0)
    comptime if SMOOTH:
        if not warm:
            # the smooth solve: Mtilde alone, factored and solved against FSM
            var w0 = W(rebind[PU](pf), fo, rebind[PIU](pi), io, rebind[PU](H), hb * tcap * TT,
                       rebind[PIU](HT), hb * (2 * l.ntl * l.ntl + tcap), tcap,
              rebind[PU](V), wid * NVEC * l.np,
                       rebind[PU](C), wid * l.mc * CW, rebind[PIU](CI), wid * l.mc, rebind[PU](SR), wid * NS * 3, rebind[PIU](SRI), wid * NS,
                       nv, 0, 0, l)
            var nt0 = assemble_hessian(w0, bits, cpt, acl, sti, tid, tm, wid * NTM)
            tpeak = max(tpeak, nt0)
            var ok0 = nt0 <= tcap
            if ok0:
                tile_factor(w0, cpt, sti, pan, tid, tm, wid * NTM)
            else:
                fl |= FL_TILES
            var r0 = tid
            while r0 < l.np:
                w.setv(l.v_s() + r0, w.f(l.o_fsm() + r0) if r0 < nv else F(0))
                r0 += TPB
            barrier()
            if ok0:
                tile_solve_dofs(w0, cpt, red, sti, l.v_s(), tid)
            r0 = tid
            while r0 < l.np:
                pf[unsafe_offset=fo + l.o_qsm() + r0] = w.v(l.v_s() + r0) if r0 < nv else F(0)
                r0 += TPB
            barrier()
            mt_mul(w, l.o_qsm(), l.v_mv(), True, tid)
            r0 = tid
            while r0 < l.np:
                pf[unsafe_offset=fo + l.o_ma() + r0] = w.v(l.v_mv() + r0)
                r0 += TPB
            barrier()
    var r = tid
    if warm:
        # the warm start, not compared with the smooth one
        mt_mul(w, l.o_qws(), l.v_mv(), True, tid)
        while r < l.np:
            w.setv(l.v_q() + r, w.f(l.o_qws() + r))
            w.setv(l.v_ma() + r, w.v(l.v_mv() + r))
            r += TPB
        barrier()
    else:
        # the smooth start, or the warm start if it is cheaper
        r = tid
        while r < l.np:
            w.setv(l.v_q() + r, w.f(l.o_qsm() + r))
            w.setv(l.v_ma() + r, w.f(l.o_ma() + r))
            r += TPB
        barrier()
        if ws != 0 and nrows > 0:
            var rs = rows_at(w, l.o_qsm(), True, False, tid)
            var cs = bsum3(rs[2], 0, 0, red, tid)[0]
            mt_mul(w, l.o_qws(), l.v_mv(), True, tid)
            var rw = rows_at(w, l.o_qws(), True, False, tid)
            var quad = F(0)
            r = tid
            while r < nv:
                quad += F(0.5) * (w.v(l.v_mv() + r) - w.f(l.o_fsm() + r)) * (w.f(l.o_qws() + r) - w.f(l.o_qsm() + r))
                r += TPB
            var cw = bsum3(rw[2], quad, 0, red, tid)
            if cw[0] + cw[1] <= cs:
                r = tid
                while r < l.np:
                    w.setv(l.v_q() + r, w.f(l.o_qws() + r))
                    w.setv(l.v_ma() + r, w.v(l.v_mv() + r))
                    r += TPB
                barrier()
    _ = rows_at(w, l.v_q(), False, False, tid)
    assemble_qfrc(w, tid)
    comptime if TIMERS:
        if tid == 0:
            var _tn = gtimer()
            tm[unsafe_offset=wid * NTM + 0] += _tn - tc
            tc = _tn
    var nt1 = assemble_hessian(w, bits, cpt, acl, sti, tid, tm, wid * NTM)
    tpeak = max(tpeak, nt1)
    if nt1 > tcap:
        fl |= FL_TILES
    comptime if TIMERS:
        if tid == 0:
            var _tn = gtimer()
            tm[unsafe_offset=wid * NTM + 1] += _tn - tc
            tc = _tn
    if fl == 0:
        tile_factor(w, cpt, sti, pan, tid, tm, wid * NTM)
    comptime if TIMERS:
        if tid == 0:
            var _tn = gtimer()
            tm[unsafe_offset=wid * NTM + 2] += _tn - tc
            tc = _tn
    comptime if TIMERS:
        if tid == 0:
            tm[unsafe_offset=wid * NTM + 7] += 1

    var iters = 0
    var lsev = 0
    var zero_run = 0
    for it in range(niter):
        if nrows == 0 or fl != 0:
            break
        var gl = F(0)
        r = tid
        while r < l.np:
            var g = w.v(l.v_ma() + r) - w.f(l.o_fsm() + r) - w.v(l.v_qf() + r) if r < nv else F(0)
            w.setv(l.v_g() + r, g)
            w.setv(l.v_s() + r, g)
            gl += g * g
            r += TPB
        var gn = sqrt(bsum3(gl, 0, 0, red, tid)[0])
        if it > 0 and scale * gn < tol:
            break
        tile_solve_dofs(w, cpt, red, sti, l.v_s(), tid)
        var dl = F(0)
        var nan = F(0)
        r = tid
        while r < l.np:
            var sv = -w.v(l.v_s() + r)
            w.setv(l.v_s() + r, sv)
            dl += -w.v(l.v_g() + r) * sv
            if sv != sv:
                nan += 1
            r += TPB
        var dn = bsum3(dl, nan, 0, red, tid)
        if dn[1] > 0:
            break
        var dec = F(0.5) * scale * dn[0]
        if dec < 0:
            dec = 0
        if it > 0 and dec < tol:
            break
        if it == 0 and scale * gn < tol and dec < tol:
            break
        comptime if TIMERS:
            if tid == 0:
                var _tn = gtimer()
                tm[unsafe_offset=wid * NTM + 3] += _tn - tc
                tc = _tn
        mt_mul(w, l.v_s(), l.v_mv(), False, tid)
        var c = tid
        while c < nc:
            var jsn = F(0)
            var js0 = F(0)
            var js1 = F(0)
            for a in range(w.i(l.i_nsup() + c)):
                var sx = w.v(l.v_s() + w.i(l.i_sup() + c * SUP + a))
                jsn += w.f(l.o_jn() + c * SUP + a) * sx
                js0 += w.f(l.o_jt0() + c * SUP + a) * sx
                js1 += w.f(l.o_jt1() + c * SUP + a) * sx
            w.setc(c, 6, jsn)
            w.setc(c, 7, js0)
            w.setc(c, 8, js1)
            c += TPB
        var s = tid
        while s < ns:
            w.SR[unsafe_offset=w.so + s * 3 + 2] = w.f(l.o_sr() + s * 5) * w.v(l.v_s() + w.i(l.i_sdof() + s))
            s += TPB
        var la = F(0)
        var lb = F(0)
        var ln = F(0)
        r = tid
        while r < nv:
            var sv = w.v(l.v_s() + r)
            la += w.v(l.v_mv() + r) * sv
            lb += (w.v(l.v_ma() + r) - w.f(l.o_fsm() + r)) * sv
            ln += sv * sv
            r += TPB
        var gg = bsum3(la, lb, ln, red, tid)  # also the barrier after Js
        var ga = gg[0]
        var gb = gg[1]
        var sn = sqrt(gg[2])
        var gtol = tol * lstol * sn / scale
        var budget = LS_MAX
        if lsiter > 0 and lsiter < budget:
            budget = lsiter
        var cnt = 0
        var alpha = F(0)
        var ls_c = F(0)
        if sn >= F(SEARCH_MINVAL):
            var p0 = peval(w, 0, ga, gb, red, tid)
            cnt += 1
            comptime if not IS64:
                gtol = max(gtol, F(LS_SLOPE_DROP_F32) * abs(p0[2]))
            var p1 = peval(w, p0[0] - p0[2] / p0[3], ga, gb, red, tid)
            cnt += 1
            if abs(p1[2]) < gtol and (p1[0] == 0 or p1[1] < 0):
                alpha = p1[0]
                ls_c = p1[1]
            else:
                var dr = F(1) if p1[2] < 0 else F(-1)
                var p2 = p0
                var settled = False
                while p1[2] * dr <= -gtol and cnt < budget:
                    p2 = p1
                    p1 = peval(w, p1[0] - p1[2] / p1[3], ga, gb, red, tid)
                    cnt += 1
                    if abs(p1[2]) < gtol and p1[1] < 0:
                        alpha = p1[0]
                        ls_c = p1[1]
                        settled = True
                        break
                if not settled and cnt >= budget:
                    alpha = p1[0]
                    ls_c = p1[1]
                    settled = True
                if not settled:
                    var n2 = p1
                    var n1 = peval(w, p1[0] - p1[2] / p1[3], ga, gb, red, tid)
                    cnt += 1
                    while cnt < budget:
                        var pm = peval(w, F(0.5) * (p1[0] + p2[0]), ga, gb, red, tid)
                        cnt += 1
                        var has = False
                        var best = V4(0)
                        if abs(n1[2]) < gtol:
                            best = n1
                            has = True
                        if abs(n2[2]) < gtol and (not has or n2[1] < best[1]):
                            best = n2
                            has = True
                        if abs(pm[2]) < gtol and (not has or pm[1] < best[1]):
                            best = pm
                            has = True
                        if has:
                            alpha = best[0]
                            ls_c = best[1]
                            settled = True
                            break
                        var b1 = False
                        if better(p1, n1):
                            p1 = n1
                            b1 = True
                        if better(p1, n2):
                            p1 = n2
                            b1 = True
                        if better(p1, pm):
                            p1 = pm
                            b1 = True
                        var b2 = False
                        if better(p2, n1):
                            p2 = n1
                            b2 = True
                        if better(p2, n2):
                            p2 = n2
                            b2 = True
                        if better(p2, pm):
                            p2 = pm
                            b2 = True
                        if b1:
                            n1 = peval(w, p1[0] - p1[2] / p1[3], ga, gb, red, tid)
                            cnt += 1
                        if b2:
                            n2 = peval(w, p2[0] - p2[2] / p2[3], ga, gb, red, tid)
                            cnt += 1
                        if not b1 and not b2:
                            alpha = pm[0]
                            ls_c = pm[1]
                            settled = True
                            break
                    if not settled:
                        if p1[1] <= p2[1] and p1[1] < 0:
                            alpha = p1[0]
                            ls_c = p1[1]
                        elif p2[1] <= p1[1] and p2[1] < 0:
                            alpha = p2[0]
                            ls_c = p2[1]
                        else:
                            alpha = 0
        lsev += cnt
        comptime if TIMERS:
            if tid == 0:
                var _tn = gtimer()
                tm[unsafe_offset=wid * NTM + 4] += _tn - tc
                tc = _tn
        if alpha == 0:
            break
        iters += 1
        r = tid
        while r < l.np:
            w.setv(l.v_q() + r, w.v(l.v_q() + r) + alpha * w.v(l.v_s() + r))
            w.setv(l.v_ma() + r, w.v(l.v_ma() + r) + alpha * w.v(l.v_mv() + r))
            r += TPB
        barrier()
        var rr = rows_at(w, l.v_q(), False, True, tid)
        var cz = bsum3(rr[0], rr[1], 0, red, tid)
        assemble_qfrc(w, tid)
        var impr = -scale * ls_c
        if impr > 0 and impr < tol:
            break
        comptime if not IS64:
            if impr == 0:
                zero_run += 1
            else:
                zero_run = 0
            if zero_run >= STALL_RUN_F32:
                break
        comptime if TIMERS:
            if tid == 0:
                var _tn = gtimer()
                tm[unsafe_offset=wid * NTM + 5] += _tn - tc
                tc = _tn
        if cz[0] > 0 or cz[1] > 0:
            var nt2 = assemble_hessian(w, bits, cpt, acl, sti, tid, tm, wid * NTM)
            tpeak = max(tpeak, nt2)
            if nt2 > tcap:
                fl |= FL_TILES
                break
            comptime if TIMERS:
                if tid == 0:
                    var _tn = gtimer()
                    tm[unsafe_offset=wid * NTM + 1] += _tn - tc
                    tc = _tn
            tile_factor(w, cpt, sti, pan, tid, tm, wid * NTM)
            comptime if TIMERS:
                if tid == 0:
                    var _tn = gtimer()
                    tm[unsafe_offset=wid * NTM + 2] += _tn - tc
                    tc = _tn
            comptime if TIMERS:
                if tid == 0:
                    tm[unsafe_offset=wid * NTM + 7] += 1
    comptime if TIMERS:
        if tid == 0:
            var _tn = gtimer()
            tm[unsafe_offset=wid * NTM + 3] += _tn - tc  # the last gradient and exit test
            tm[unsafe_offset=wid * NTM + 6] += _tn - t0
    if tid == 0:
        outi[unsafe_offset=wid * NOUT] = Int32(iters)
        outi[unsafe_offset=wid * NOUT + 1] = Int32(lsev)
        outi[unsafe_offset=wid * NOUT + 2] = Int32(fl)
        outi[unsafe_offset=wid * NOUT + 3] = Int32(tpeak)


def newton[NPC: Int](pf: P, pi: PI, nprob_: Int64, H: P, HT: PI, tcap_: Int64, V: P, C: P, CI: PI, SR: P, SRI: PI,
                     outi: PI, tm: PL, np_: Int64, mtcap_: Int64, mc_: Int64):
    """One block per world (H and HT a world's). `NPC`: 0, or `np_` known
    at compile time."""
    _newton_world(block_idx.x, block_idx.x, pf, pi, nprob_, H, HT, Int(tcap_), V, C, CI, SR, SRI, outi, tm,
                  nl_of[NPC](np_, mtcap_, mc_))


def newton_pool[NPC: Int](
    pf: P, pi: PI, nprob_: Int64, H: P, HT: PI, tcap_: Int64, V: P, C: P, CI: PI, SR: P, SRI: PI, outi: PI, tm: PL,
    CNT: PI, nw_: Int64, np_: Int64, mtcap_: Int64, mc_: Int64,
):
    """A fixed number of blocks taking worlds from the counter CNT (cleared
    before the launch); the Hessian's tiles (`tcap_` a block) and their map
    by block."""
    var cur = rebind[SHI](stack_allocation[1, Int32, address_space=AddressSpace.SHARED]())
    var nw = Int(nw_)
    var l = nl_of[NPC](np_, mtcap_, mc_)
    while True:
        if thread_idx.x == 0:
            cur[unsafe_offset=0] = Atomic[Int32].fetch_add(CNT, Int32(1))
        barrier()
        var w = Int(cur[unsafe_offset=0])
        barrier()
        if w >= nw:
            return
        _newton_world(w, block_idx.x, pf, pi, nprob_, H, HT, Int(tcap_), V, C, CI, SR, SRI, outi, tm, l)
        barrier()
