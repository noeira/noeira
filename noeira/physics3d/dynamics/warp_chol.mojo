"""A dense Cholesky factor and its solves on one warp (NVIDIA).

The factor is the packed lower triangle in shared memory. The warp takes a
column in ONE sweep (lane `l` has row `k + l`, and a second row `k + 32 + l`
while the column is longer than a warp), and the columns, their dot products
and the steps of the two triangular solves are unrolled at compile time:
straight-line loads at fixed offsets, no loop counter. On one warp a world's
work is a serial chain of instructions, and a counter and an index computed
at run time are links of it (`solver/newton_warp.mojo` has the measurements:
the factor of a 35-dof robot 2.5 times faster than the same sweep in a loop,
the solves 3.3 times).

Two users:

- `newton_warp._newton_warp_fields_kernel`, for the Newton step's Hessian;
- `chol_solve_warp` here, `x = M^-1 b` for one right-hand side, which stands
  for `ldl.ldl_factor` + `ldl.ldl_solve` where nothing else reads the factor
  (`EulerIntegrator` on the one-warp Newton route: the smooth acceleration,
  and Euler's damped solve). Those two are a block of `nv` threads with a
  barrier a column, and one thread walking 600 dependent loads, all in global
  memory: 179 and 116 us a launch at 4,096 worlds of the G1 on an RTX 5090,
  twice a substep.

TWO FORMS OF THE FACTOR. The one above recomputes a column from all the
columns before it, two loads from shared memory a term: 1,200 a lane on a
35-dof robot. `warp_chol_solve_bcast` (`gpu/warp_steps.WARP_CHOL_BCAST`) is
right-looking: a lane keeps ITS ROW in registers, a finished column goes
through shared memory once, four values a load, and every lane takes it off
its row; the forward solve is done on the way. NablaEngine's
`chol_solve_bcast` is laid out so. It takes up to 35 dofs: the rows past the
warp (three at most) are on every lane alike.

The factor is `L L'` with the pivot's RECIPROCAL on the diagonal (the solves
multiply). It is not `ldl`'s `L D L'`, and its sums are in another order: the
two agree to rounding.

At most 64 dofs: a lane has at most two rows of a column.
"""

from std.math import sqrt, rsqrt
from std.collections import Array
from std.sys.intrinsics import llvm_intrinsic
from std.sys import is_nvidia_gpu, size_of
from max.gpu import thread_idx, block_idx, WARP_SIZE
from max.gpu.host import DeviceContext
from max.gpu.primitives import warp
from max.gpu.sync import barrier
from max.gpu.memory import AddressSpace
from layout import TileTensor, TensorLayout
from noeira.core.tiles import Tile, shared_tile
from noeira.nn.core.tensor import TensorImpl
from ..gpu.warp_steps import WARP_SOLVE_BCAST
from ..gpu.constants import MODEL_JOINT_SIZE, JOINT_IDX_TYPE
from ..gpu.constants import JOINT_IDX_DOF_ADR, JOINT_IDX_DAMPING
from ..joint_types import joint_ndof

# A pivot under this is clamped to it, and the factor reports it.
comptime WARP_CHOL_MINVAL: Float64 = 1e-15


@always_inline
def wsum[DTYPE: DType](x: Scalar[DTYPE]) -> Scalar[DTYPE]:
    """The sum of `x` over the warp, the same bits on every lane."""
    return warp.shuffle_idx(warp.sum(x), 0)


@always_inline
def wsync():
    """Every lane of the warp is here before any goes on (`__syncwarp`): the
    stores to shared memory made before it are visible after it. In a block
    of one warp this is all a `barrier()` would do, without the block
    barrier's cost. On another device it IS the block barrier (the kernels
    of this family have one warp a block): they are routed on NVIDIA only, but
    their tests can run elsewhere."""
    comptime if is_nvidia_gpu():
        llvm_intrinsic["llvm.nvvm.bar.warp.sync", NoneType](UInt32(0xFFFFFFFF))
    else:
        barrier()


@always_inline
def sh[
    DT: DType, L: TensorLayout
](
    t: TileTensor[DT, L, MutAnyOrigin, address_space=AddressSpace.shared],
    i: Int,
) -> Scalar[DT]:
    """Word `i` of a tile in shared memory."""
    return rebind[Scalar[DT]](t[i])


@always_inline
def tri_row_of(e: Int) -> Int:
    """The row of word `e` of a packed lower triangle (`e = i (i + 1) / 2 +
    j`, `j <= i`), without a branch. Exact for rows up to 64: at a row's
    first word the square root is of a perfect square, and its last word is
    `2 / (2 i + 3)` short of the next row, 0.015 at worst against the 0.001
    added."""
    return Int(
        (sqrt(Scalar[DType.float32](8 * e + 1)) - Scalar[DType.float32](1))
        * Scalar[DType.float32](0.5)
        + Scalar[DType.float32](1e-3)
    )


@always_inline
def tri_word(i: Int, j: Int) -> Int:
    """Word of entry `(i, j)` of a symmetric matrix kept as its packed lower
    triangle, whichever of the two is larger.

    IN 32 BITS, and not for speed: with `Int`, ptxas (12.9, sm_120) compiled
    `hi * hi + hi` to a 64-bit maximum and, two instructions later, a multiply
    that read the register before the maximum had reached it. The index was
    the last column's squared, and the launch died of an illegal address
    (`test_warp_chol_gpu`, 32 dofs, damped; 16 Dec 2026). A nearer wrong index
    would have been a silent wrong answer."""
    var a = UInt32(i)
    var b = UInt32(j)
    var hi = max(a, b)
    return Int(((hi * (hi + 1)) >> 1) + min(a, b))


@always_inline
def warp_chol_factor[
    NV: Int, DT: DType, LL: TensorLayout
](
    L_sh: TileTensor[DT, LL, MutAnyOrigin, address_space=AddressSpace.shared],
    lane: Int,
) -> Bool:
    """Factor the packed lower triangle in `L_sh` in place. Left-looking:
    column `k` is rows `k .. NV-1` and the warp takes them in one sweep, lane
    `l` with row `k + l` (lane 0 the pivot), so every lane's dot product is
    `k` long. Rows owned by a fixed lane (`l`, `l + 32`) made a second sweep
    for the rows past 32, at the price of a first. Returns whether a pivot
    was clamped.

    `lane`: the lane index. A caller that factors inside a loop passes one
    the compiler cannot prove constant in the loop (`newton_warp`, THE
    REGISTER CAP), or every row index below is computed before the loop and
    kept in a register."""
    var fail = False
    comptime for k in range(NV):
        comptime rk = k * (k + 1) // 2
        var i0 = k + lane
        var ri0 = i0 * (i0 + 1) // 2
        var v0 = Scalar[DT](0)
        if i0 < NV:
            v0 = sh(L_sh, ri0 + k)
            comptime for j in range(k):
                v0 -= sh(L_sh, ri0 + j) * sh(L_sh, rk + j)
        var diag = warp.shuffle_idx(v0, 0)
        if diag < Scalar[DT](WARP_CHOL_MINVAL):
            fail = True
            diag = Scalar[DT](WARP_CHOL_MINVAL)
        var inv = Scalar[DT](1) / sqrt(diag)
        if i0 < NV:
            if lane == 0:
                L_sh[ri0 + k] = inv  # the solves multiply
            else:
                L_sh[ri0 + k] = v0 * inv
        comptime if k + WARP_SIZE < NV:
            var i1 = i0 + WARP_SIZE
            if i1 < NV:
                var ri1 = i1 * (i1 + 1) // 2
                var v1 = sh(L_sh, ri1 + k)
                comptime for j in range(k):
                    v1 -= sh(L_sh, ri1 + j) * sh(L_sh, rk + j)
                L_sh[ri1 + k] = v1 * inv
        wsync()
    return fail


@always_inline
def warp_chol_solve[
    NV: Int, NEGATE: Bool, DT: DType, LL: TensorLayout, LB: TensorLayout,
    LX: TensorLayout,
](
    L_sh: TileTensor[DT, LL, MutAnyOrigin, address_space=AddressSpace.shared],
    b_sh: TileTensor[DT, LB, MutAnyOrigin, address_space=AddressSpace.shared],
    x_sh: TileTensor[DT, LX, MutAnyOrigin, address_space=AddressSpace.shared],
    lane: Int,
    lane_idx: Int,
):
    """`x = (L L')^-1 b` (`-b` with `NEGATE`) from `warp_chol_factor`'s
    factor, into `x_sh`, visible to the warp on return.

    Lane `r` carries row `r` (the first 32 rows); each step one shuffle hands
    the pivot row's value to the warp. The rows past 32 (three on a 35-dof
    robot) are solved on every lane alike, from one warp sum each: carried
    as a second row of a lane they would add a row's work to each of the 70
    steps. A lane out of a step's range reads a valid word and keeps its
    value; a lane past the last row (a model of fewer than 32 dofs) computes
    row 0 again and stores nothing.

    `lane`: the lane; `lane_idx`: the same value, which the caller may make
    opaque to an enclosing loop (see `warp_chol_factor`)."""
    comptime NM = NV if NV < WARP_SIZE else WARP_SIZE
    comptime NT = NV - NM
    var row = lane_idx if lane_idx < NM else 0
    var tl = row * (row + 1) // 2
    var y = sh(b_sh, row)
    comptime if NEGATE:
        y = -y
    # forward: L y = b
    comptime for k in range(NM):
        var yk = warp.shuffle_idx(y, UInt32(k)) * sh(L_sh, k * (k + 1) // 2 + k)
        var lf = sh(L_sh, tl + (k if row > k else row))
        var y_upd = y - lf * yk
        y = yk if row == k else (y_upd if row > k else y)
    var yt = Array[Scalar[DT], NT if NT > 0 else 1](fill=Scalar[DT](0))
    comptime for t in range(NT):
        comptime rt = (NM + t) * (NM + t + 1) // 2
        var part = Scalar[DT](0)
        if lane < NM:
            part = sh(L_sh, rt + row) * y
        var acc_t = sh(b_sh, NM + t)
        comptime if NEGATE:
            acc_t = -acc_t
        acc_t -= wsum(part)
        comptime for u in range(t):
            acc_t -= sh(L_sh, rt + NM + u) * yt[u]
        yt[t] = acc_t * sh(L_sh, rt + NM + t)
    # backward: L' x = y, the tail rows first
    comptime for tt in range(NT):
        comptime t = NT - 1 - tt
        var x_t = yt[t]
        comptime for u in range(t + 1, NT):
            x_t -= sh(L_sh, (NM + u) * (NM + u + 1) // 2 + NM + t) * yt[u]
        yt[t] = x_t * sh(L_sh, (NM + t) * (NM + t + 1) // 2 + NM + t)
    comptime for t in range(NT):
        y -= sh(L_sh, (NM + t) * (NM + t + 1) // 2 + row) * yt[t]
    comptime for kk in range(NM):
        comptime k = NM - 1 - kk
        var xk = warp.shuffle_idx(y, UInt32(k)) * sh(L_sh, k * (k + 1) // 2 + k)
        var lb = sh(L_sh, k * (k + 1) // 2 + (row if row < k else k))
        var x_upd = y - lb * xk
        y = xk if row == k else (x_upd if row < k else y)
    if lane < NM:
        x_sh[lane] = y
    comptime if NT > 0:
        if lane == 0:
            comptime for t in range(NT):
                x_sh[NM + t] = yt[t]
    wsync()


# The widest system of the broadcast form: the warp, and three rows.
comptime CHOL_BCAST_MAX_NV: Int = WARP_SIZE + 3


def chol_bcast_route[NV: Int]() -> Bool:
    """Can the broadcast form take `NV` dofs?"""
    return 2 <= NV <= CHOL_BCAST_MAX_NV


@always_inline
def chol_bcast_words[NV: Int]() -> Int:
    """Words of `warp_chol_solve_bcast`'s scratch in shared memory, aligned to
    four: two columns, each with four words more."""
    comptime NM = NV if NV < WARP_SIZE else WARP_SIZE
    return 2 * ((NM + 3) // 4 * 4 + 4)


@always_inline
def _recip_sqrt[DT: DType](d: Scalar[DT]) -> Scalar[DT]:
    """`1 / sqrt(d)`: in float32 the card's approximation and one Newton step,
    in place of a square root and a division."""
    comptime if DT == DType.float32:
        var y = rsqrt(d)
        return y * (Scalar[DT](1.5) - (Scalar[DT](0.5) * d * y) * y)
    return Scalar[DT](1) / sqrt(d)


@always_inline
def warp_chol_solve_bcast[
    NV: Int, NEGATE: Bool, DT: DType, LL: TensorLayout, LB: TensorLayout,
    LX: TensorLayout, LC: TensorLayout,
](
    L_sh: TileTensor[DT, LL, MutAnyOrigin, address_space=AddressSpace.shared],
    b_sh: TileTensor[DT, LB, MutAnyOrigin, address_space=AddressSpace.shared],
    x_sh: TileTensor[DT, LX, MutAnyOrigin, address_space=AddressSpace.shared],
    col_sh: TileTensor[DT, LC, MutAnyOrigin, address_space=AddressSpace.shared],
    lane: Int,
    lane_idx: Int,
) -> Bool:
    """`x = A^-1 b` (`-b` with `NEGATE`), `A` the packed lower triangle in
    `L_sh`, into `x_sh`, visible to the warp on return. Returns whether a
    pivot was clamped (the caller may then start again from a larger `A`).

    Right-looking. Lane `r` has row `r` of what is left of `A` in registers,
    and its value of `b`. Step `k`: lane `k`'s diagonal is the pivot; each
    lane under it divides its entry, which is its word of column `k` of the
    factor, and posts it in `col_sh`; after one synchronisation every lane
    reads the column and takes its product with it off its row. Entries right
    of a lane's diagonal are updated too and never read. The rows past the
    warp, three at most, are carried by columns (lane `r` has their entries in
    column `r`), and their own corner is on every lane alike.

    `L_sh` is overwritten with the first 32 rows of the factor, which the
    backward solve reads; NOT with the rows past them.

    A lane past the last row (a model of fewer than 32 dofs) does row 0's
    work again and stores the same values.

    Two columns' buffers, one step apart: a lane may post column `k + 1`
    while another still reads column `k`.

    `col_sh`: `chol_bcast_words[NV]()` words, aligned to four of them.
    `lane`, `lane_idx`: see `warp_chol_solve`."""
    comptime assert chol_bcast_route[NV](), (
        "warp_chol_solve_bcast: 2 to 35 dofs (three rows past the warp)"
    )
    comptime NM = NV if NV < WARP_SIZE else WARP_SIZE
    comptime NT = NV - NM
    comptime NA = NT if NT > 0 else 1
    comptime NP = (NM + 3) // 4 * 4
    comptime ALIGN = 4 * size_of[Scalar[DT]]()
    var fail = False
    var r = lane_idx if lane_idx < NM else 0
    var tl = r * (r + 1) // 2

    var a = Array[Scalar[DT], NM](fill=Scalar[DT](0))
    comptime for j in range(NM):
        var v = sh(L_sh, tl + (j if r > j else r))
        a[j] = v if j <= r else Scalar[DT](0)
    var y = sh(b_sh, r)
    comptime if NEGATE:
        y = -y
    # the rows past the warp: their entries in column `r`, their corner (a
    # packed triangle), their `b`
    var tr = Array[Scalar[DT], NA](fill=Scalar[DT](0))
    var tc = Array[Scalar[DT], NA * (NA + 1) // 2](fill=Scalar[DT](0))
    var tb = Array[Scalar[DT], NA](fill=Scalar[DT](0))
    comptime for t in range(NT):
        comptime rt = (NM + t) * (NM + t + 1) // 2
        tr[t] = sh(L_sh, rt + r)
        tb[t] = -sh(b_sh, NM + t) if NEGATE else sh(b_sh, NM + t)
        comptime for u in range(t + 1):
            tc[t * (t + 1) // 2 + u] = sh(L_sh, rt + NM + u)
    var my_inv = Scalar[DT](0)
    # `L_sh` is written below, each word by the lane that has read it
    wsync()

    comptime for k in range(NM):
        comptime buf = (k & 1) * (NP + 4)
        var piv = warp.shuffle_idx(a[k], UInt32(k))
        if piv < Scalar[DT](WARP_CHOL_MINVAL):
            fail = True
            piv = Scalar[DT](WARP_CHOL_MINVAL)
        var inv = _recip_sqrt(piv)
        var l = Scalar[DT](0)
        if r == k:
            my_inv = inv
            y *= inv
            col_sh[buf + NP + 3] = y
            comptime for t in range(NT):
                tr[t] *= inv
                col_sh[buf + NP + t] = tr[t]
        elif r > k:
            l = a[k] * inv
            L_sh[tl + k] = l
            col_sh[buf + r] = l
        wsync()
        var w = col_sh.unsafe_ptr().unsafe_load[width=4, alignment=ALIGN](buf + NP)
        y -= l * w[3]
        comptime for t in range(NT):
            tr[t] -= w[t] * l
            tb[t] -= w[t] * w[3]
            comptime for u in range(t + 1):
                tc[t * (t + 1) // 2 + u] -= w[t] * w[u]
        comptime for g in range((k + 1) // 4, NP // 4):
            var c = col_sh.unsafe_ptr().unsafe_load[width=4, alignment=ALIGN](buf + 4 * g)
            comptime for q in range(4):
                comptime j = 4 * g + q
                comptime if j > k and j < NM:
                    a[j] -= l * c[q]

    # the corner: its factor, its forward and backward solves, on every lane
    var ti = Array[Scalar[DT], NA](fill=Scalar[DT](0))
    comptime for t in range(NT):
        comptime rt = t * (t + 1) // 2
        var piv = tc[rt + t]
        comptime for u in range(t):
            piv -= tc[rt + u] * tc[rt + u]
        if piv < Scalar[DT](WARP_CHOL_MINVAL):
            fail = True
            piv = Scalar[DT](WARP_CHOL_MINVAL)
        var inv = _recip_sqrt(piv)
        ti[t] = inv
        comptime for v in range(t + 1, NT):
            comptime rv = v * (v + 1) // 2
            var e = tc[rv + t]
            comptime for u in range(t):
                e -= tc[rv + u] * tc[rt + u]
            tc[rv + t] = e * inv
        comptime for u in range(t):
            tb[t] -= tc[rt + u] * tb[u]
        tb[t] *= inv
    comptime for tt in range(NT):
        comptime t = NT - 1 - tt
        comptime for v in range(t + 1, NT):
            tb[t] -= tc[v * (v + 1) // 2 + t] * tb[v]
        tb[t] *= ti[t]
    comptime for t in range(NT):
        y -= tr[t] * tb[t]

    # backward on the first rows: L' x = y, the last row first
    comptime for kk in range(NM):
        comptime k = NM - 1 - kk
        var xk = warp.shuffle_idx(y * my_inv, UInt32(k))
        var lb = sh(L_sh, k * (k + 1) // 2 + (r if r < k else k))
        var x_upd = y - lb * xk
        y = xk if r == k else (x_upd if r < k else y)
    if lane < NM:
        x_sh[lane] = y
    comptime if NT > 0:
        if lane == 0:
            comptime for t in range(NT):
                x_sh[NM + t] = tb[t]
    wsync()
    return fail


@always_inline
def warp_chol_run[
    NV: Int, BCAST: Bool, DT: DType, LL: TensorLayout, LB: TensorLayout,
    LX: TensorLayout,
](
    L_sh: TileTensor[DT, LL, MutAnyOrigin, address_space=AddressSpace.shared],
    b_sh: TileTensor[DT, LB, MutAnyOrigin, address_space=AddressSpace.shared],
    x_sh: TileTensor[DT, LX, MutAnyOrigin, address_space=AddressSpace.shared],
    lane: Int,
):
    """One factor and one solve, in either form, for the kernels that do it
    once. A clamped pivot is not reported: `M` is positive definite by
    construction (CRBA plus armature), as `ldl_factor` assumes too."""
    comptime if BCAST and chol_bcast_route[NV]():
        var col_sh = shared_tile[
            DT, chol_bcast_words[NV](), alignment = 4 * size_of[Scalar[DT]]()
        ]()
        _ = warp_chol_solve_bcast[NV, False](
            L_sh, b_sh, x_sh, col_sh, lane, lane
        )
    else:
        _ = warp_chol_factor[NV](L_sh, lane)
        warp_chol_solve[NV, False](L_sh, b_sh, x_sh, lane, lane)


@always_inline
def load_tri[
    DTYPE: DType, NV: Int, BATCH: Int, PACKED: Bool, LL: TensorLayout
](
    env: Int,
    lane: Int,
    M: Tile[DTYPE, BATCH, NV * NV],
    L_sh: TileTensor[DTYPE, LL, MutAnyOrigin, address_space=AddressSpace.shared],
):
    """`M`'s lower triangle into shared memory, from either form of `M`
    (`warp_crba`), 32 words a round: unrolled, so the loads of a lane are
    issued one after the other without waiting on a counter."""
    comptime NTRI = NV * (NV + 1) // 2
    comptime for r in range((NTRI + WARP_SIZE - 1) // WARP_SIZE):
        var e = lane + r * WARP_SIZE
        if (r + 1) * WARP_SIZE <= NTRI or e < NTRI:
            comptime if PACKED:
                L_sh[e] = rebind[Scalar[DTYPE]](M[env, e])
            else:
                var i = tri_row_of(e)
                L_sh[e] = rebind[Scalar[DTYPE]](
                    M[env, i * NV + (e - i * (i + 1) // 2)]
                )


def _chol_solve_warp_kernel[
    DTYPE: DType, NV: Int, BATCH: Int, PACKED: Bool, BCAST: Bool
](
    M: Tile[DTYPE, BATCH, NV * NV],
    b: Tile[DTYPE, BATCH, NV],
    x: Tile[DTYPE, BATCH, NV],
):
    """`x = M^-1 b`, one warp a world. `M` is read (its lower triangle) and
    left as it is; `x` may be `b`."""
    comptime NTRI = NV * (NV + 1) // 2
    var env = Int(block_idx.x)
    var lane = Int(thread_idx.x)
    if env >= BATCH:
        return
    var L_sh = shared_tile[DTYPE, NTRI]()
    var b_sh = shared_tile[DTYPE, NV]()
    var x_sh = shared_tile[DTYPE, NV]()
    load_tri[DTYPE, NV, BATCH, PACKED](env, lane, M, L_sh)
    for d in range(lane, NV, WARP_SIZE):
        b_sh[d] = rebind[Scalar[DTYPE]](b[env, d])
    wsync()
    warp_chol_run[NV, BCAST](L_sh, b_sh, x_sh, lane)
    for d in range(lane, NV, WARP_SIZE):
        x[env, d] = sh(x_sh, d)


def _eulerdamp_warp_kernel[
    DTYPE: DType, NV: Int, NJOINT: Int, BATCH: Int, BCAST: Bool
](
    dt: Scalar[DTYPE],
    joints: Tile[DTYPE, NJOINT, MODEL_JOINT_SIZE],
    M: Tile[DTYPE, BATCH, NV * NV],
    qacc: Tile[DTYPE, BATCH, NV],
    x: Tile[DTYPE, BATCH, NV],
):
    """`x = (M + dt diag(damping))^-1 M qacc` from the PACKED `M`, which is
    left as it is: `euler._finalize_rhs_kernel` and the solve after it, in one
    launch. Every joint's damping is added, as `_finalize_damping_env` does
    once one of them is positive; the caller has asked that
    (`euler.any_joint_damped`)."""
    comptime NTRI = NV * (NV + 1) // 2
    var env = Int(block_idx.x)
    var lane = Int(thread_idx.x)
    if env >= BATCH:
        return
    var L_sh = shared_tile[DTYPE, NTRI]()
    var a_sh = shared_tile[DTYPE, NV]()
    var b_sh = shared_tile[DTYPE, NV]()
    load_tri[DTYPE, NV, BATCH, True](env, lane, M, L_sh)
    for d in range(lane, NV, WARP_SIZE):
        a_sh[d] = rebind[Scalar[DTYPE]](qacc[env, d])
    wsync()
    # rows `lane` and `lane + 32` in one sweep over the columns
    var i0 = lane if lane < NV else 0
    var i1 = lane + WARP_SIZE if lane + WARP_SIZE < NV else 0
    var acc0 = Scalar[DTYPE](0)
    var acc1 = Scalar[DTYPE](0)
    comptime for j in range(NV):
        var aj = sh(a_sh, j)
        acc0 += sh(L_sh, tri_word(i0, j)) * aj
        comptime if NV > WARP_SIZE:
            acc1 += sh(L_sh, tri_word(i1, j)) * aj
    if lane < NV:
        b_sh[lane] = acc0
    if lane + WARP_SIZE < NV:
        b_sh[lane + WARP_SIZE] = acc1
    wsync()
    for j in range(lane, NJOINT, WARP_SIZE):
        var damp = rebind[Scalar[DTYPE]](joints[j, JOINT_IDX_DAMPING])
        var adr = Int(rebind[Scalar[DTYPE]](joints[j, JOINT_IDX_DOF_ADR]))
        var nd = joint_ndof(
            Int(rebind[Scalar[DTYPE]](joints[j, JOINT_IDX_TYPE]))
        )
        for d in range(adr, adr + nd):
            var e = tri_word(d, d)
            L_sh[e] = sh(L_sh, e) + dt * damp
    wsync()
    # `a_sh` is free: the answer goes there
    warp_chol_run[NV, BCAST](L_sh, b_sh, a_sh, lane)
    for d in range(lane, NV, WARP_SIZE):
        x[env, d] = sh(a_sh, d)


def chol_solve_warp[
    DTYPE: DType,
    NV: Int,
    BATCH: Int,
    # `M` as `warp_crba.mass_matrix_warp` packs it
    PACKED: Bool = False,
    BCAST: Bool = WARP_SOLVE_BCAST,
](
    mut M: TensorImpl[DTYPE],
    mut b: TensorImpl[DTYPE],
    mut x: TensorImpl[DTYPE],
    ctx: DeviceContext[],
) raises:
    """`x = M^-1 b` on the device for `BATCH` worlds (`M`: `[BATCH, NV*NV]`,
    symmetric positive definite, its lower triangle read, or that triangle
    packed). NVIDIA only."""
    comptime assert NV >= 1 and NV <= 2 * WARP_SIZE, (
        "chol_solve_warp: 1 to 64 dofs (a lane has at most two rows of a"
        " column)"
    )
    ctx.enqueue_function[
        _chol_solve_warp_kernel[DTYPE, NV, BATCH, PACKED, BCAST]
    ](
        M.tt["gpu", BATCH, NV * NV](),
        b.tt["gpu", BATCH, NV](),
        x.tt["gpu", BATCH, NV](),
        grid_dim=(BATCH,),
        block_dim=(WARP_SIZE,),
    )


def eulerdamp_warp[
    DTYPE: DType, NV: Int, NJOINT: Int, BATCH: Int,
    BCAST: Bool = WARP_SOLVE_BCAST,
](
    dt: Scalar[DTYPE],
    mut joints: TensorImpl[DTYPE],
    mut M: TensorImpl[DTYPE],
    mut qacc: TensorImpl[DTYPE],
    mut x: TensorImpl[DTYPE],
    ctx: DeviceContext[],
) raises:
    """`mj_Euler`'s implicit damping from the packed `M`: `x = (M + dt
    diag(damping))^-1 M qacc`. NVIDIA only."""
    comptime assert NV >= 1 and NV <= 2 * WARP_SIZE, "1 to 64 dofs"
    ctx.enqueue_function[
        _eulerdamp_warp_kernel[DTYPE, NV, NJOINT, BATCH, BCAST]
    ](
        dt,
        joints.tt["gpu", NJOINT, MODEL_JOINT_SIZE](),
        M.tt["gpu", BATCH, NV * NV](),
        qacc.tt["gpu", BATCH, NV](),
        x.tt["gpu", BATCH, NV](),
        grid_dim=(BATCH,),
        block_dim=(WARP_SIZE,),
    )
