"""One warp per world: the pyramidal Newton solve for legged robots (NVIDIA).

The blocked kernel (`newton_solve._newton_blocked_fields_kernel`) is a block of
64 threads a world with thread-0 passes and a block barrier between phases,
its rows dense `rows x nv` in global memory once the model has 30 dofs or
more. On the mjlab Unitree G1 (nv 35, 64 contacts) that is 3.9 ms a substep
at 4,096 worlds on an RTX 5090, most of it not arithmetic; this kernel takes
0.54 ms (2.14 ms a control step against 15.77, and 1.05 against 5.24 at 512
worlds). It is the other layout, the one NablaEngine's `k_post` uses
(`references/NablaEngine`, `g1_engine/step.py`):

- **one warp a world**: every phase runs across the 32 lanes, and the control
  flow is the same on every lane because each decision is taken on a value
  reduced over the warp;
- **a contact is three frame rows on its dof support** (normal, two tangents;
  the support is the dofs on exactly one of the two bodies' chains). The
  pyramid's rows `n +- mu t` are never stored: a row's `jar` is two of the
  three frame values, and the Hessian takes five coefficients a contact;
- **a limit or dry-friction row is a slot of its dof**, held by the lane that
  owns the dof. Its Jacobian is `+-e_dof`, so it costs no product;
- the factor is the packed lower triangle in shared memory, a column a sweep
  of the warp, and it and the triangular solves are unrolled at compile time:
  a world's solve is a serial chain of instructions on one warp, and a loop
  counter and an index computed at run time are on that chain;
- **a warp runs the union of its lanes' branches**: a loop that gives a lane
  rows `l` and `l + 32` makes the whole warp sweep twice for the three rows
  past 32 of a 35-dof robot. Work is dealt so that one sweep covers it (the
  factor's columns, the Hessian's pairs, `M v`).

What it solves is what the blocked kernel solves: the same rows from the same
formulas, MuJoCo's `PrimalSearch`, the same stopping rules. The sums are taken
in another order, so the two agree to rounding and not bit for bit.

Scope (`je_budget.newton_warp_route`): pyramidal cone with `MAX_CONDIM == 3`,
no equality, tendon, noslip or `discrete` rows, at most 64 dofs and 64 bodies,
and of those the class it was measured and gated on, one robot of 30 dofs and
more. Everything else stays on the blocked kernel. The gate is
`tests/physics3d/test_newton_warp_fields.mojo`: this kernel against the
blocked one from the same state.

The global workspace is a prefix of `cscratch.solver`, laid out here and read
by nothing else: `[c][3][NV]` frame rows on the support, `[c][NV]` the
support's dofs, `M`'s packed lower triangle, `[c][3]` the contacts' `aref`.
Shared memory holds what every iteration reads: the factor, five vectors, 11
words a contact, 7 a dof (7 KB on the G1). An SM runs as many worlds at once
as that footprint and the registers allow (12 on an RTX 5090: 163 registers a
thread), and a launch lasts at least as long as its slowest world.
"""

from std.math import sqrt, pow, abs
from std.bit import pop_count
from std.collections import Array
from std.sys.intrinsics import llvm_intrinsic
from max.gpu import thread_idx, block_idx, WARP_SIZE
from max.gpu.primitives import warp
from max.gpu.memory import AddressSpace
from layout import TileTensor, TensorLayout
from noeira.core.tiles import Tile, SharedTile, shared_tile
from ..types import _lane_rows
from ..joint_types import JNT_HINGE, JNT_SLIDE, JNT_FREE, JNT_BALL
from ..collision.contact_frame import contact_tangent_frame
from ..constraints.constraint_data import (
    solref_spring_damper,
    refsafe_timeconst,
)
from ..constraints.scalar_rows import (
    SROW_FRICTION,
    SROW_QUADRATIC,
    DOF_SOLREF_TIMECONST,
    DOF_SOLIMP_DMIN,
    DOF_SOLIMP_DMAX,
    scalar_row_state,
    scalar_row_force,
    scalar_row_cost,
)
from .primal import (
    ls_gtol_dtype_floor,
    newton_stall_stop,
    publish_solver_counters,
)
from ..gpu.constants import (
    CONTACT_SIZE,
    CONTACT_IDX_BODY_A,
    CONTACT_IDX_BODY_B,
    CONTACT_IDX_POS_X,
    CONTACT_IDX_POS_Y,
    CONTACT_IDX_POS_Z,
    CONTACT_IDX_NX,
    CONTACT_IDX_NY,
    CONTACT_IDX_NZ,
    CONTACT_IDX_DIST,
    CONTACT_IDX_INCLUDEMARGIN,
    CONTACT_IDX_FORCE_N,
    CONTACT_IDX_FORCE_T1,
    CONTACT_IDX_FORCE_T2,
    CONTACT_IDX_FRICTION,
    CONTACT_IDX_CONDIM,
    CONTACT_IDX_FRAME_T1_X,
    CONTACT_IDX_FRAME_T1_Y,
    CONTACT_IDX_FRAME_T1_Z,
    CONTACT_IDX_SOLREF_0,
    CONTACT_IDX_SOLREF_1,
    CONTACT_IDX_SOLIMP_0,
    CONTACT_IDX_SOLIMP_1,
    CONTACT_IDX_SOLIMP_2,
    CONTACT_IDX_SOLIMP_3,
    CONTACT_IDX_SOLIMP_4,
    CONTACT_SPEC_MARGIN_TEST,
    METADATA_SIZE,
    META_IDX_NUM_CONTACTS,
    META_IDX_EQ_FORCE_LIVE,
    MODEL_BODY_SIZE,
    BODY_IDX_PARENT,
    BODY_IDX_ROOTID,
    MODEL_JOINT_SIZE,
    JOINT_IDX_TYPE,
    JOINT_IDX_BODY_ID,
    JOINT_IDX_QPOS_ADR,
    JOINT_IDX_DOF_ADR,
    JOINT_IDX_RANGE_MIN,
    JOINT_IDX_RANGE_MAX,
    JOINT_IDX_FRICTIONLOSS,
    JOINT_IDX_SOLREF_LIMIT_0,
    JOINT_IDX_SOLREF_LIMIT_1,
    JOINT_IDX_SOLIMP_LIMIT_0,
    JOINT_IDX_SOLIMP_LIMIT_1,
    JOINT_IDX_SOLIMP_LIMIT_2,
    JOINT_IDX_SOLIMP_LIMIT_3,
    JOINT_IDX_SOLIMP_LIMIT_4,
    JOINT_IDX_MARGIN,
    MODEL_META_SIZE,
    MODEL_META_IDX_TIMESTEP,
    MODEL_META_IDX_IMPRATIO,
    MODEL_META_IDX_SOLREF_LIMIT_0,
    MODEL_META_IDX_SOLREF_LIMIT_1,
    MODEL_META_IDX_SOLIMP_LIMIT_0,
    MODEL_META_IDX_SOLIMP_LIMIT_1,
    MODEL_META_IDX_SOLIMP_LIMIT_2,
    MODEL_META_IDX_SOLIMP_LIMIT_3,
    MODEL_META_IDX_SOLIMP_LIMIT_4,
    MODEL_META_IDX_SOLVER_ITERATIONS,
    MODEL_META_IDX_SOLVER_TOLERANCE,
    MODEL_META_IDX_LS_ITERATIONS,
    MODEL_META_IDX_LS_TOLERANCE,
    MODEL_META_IDX_WARMSTART_DISABLED,
    MJ_MINMU,
)

# The blocked kernel's constants, by the same names.
comptime _W_ITER_CAP: Int = 1000
comptime _W_TOL_F32: Float64 = 1e-6
comptime _W_TOL_F64: Float64 = 1e-8
comptime _W_LS_ITER: Int = 50
comptime _W_LS_TOL: Float64 = 0.01
comptime _W_PRIMAL_MINVAL: Float64 = 1e-12
comptime _W_CHOL_MINVAL: Float64 = 1e-15
comptime _W_SCALE_MINVAL: Float64 = 1e-15
comptime _W_MINIMP: Float64 = 0.0001
comptime _W_MAXIMP: Float64 = 0.9999

# THE REGISTER CAP, BY CONSTRUCTION. The factor and the solve are unrolled
# into straight-line code whose indices depend on the lane alone: the row a
# lane has in column `k`, the word it reads in step `k` of the solve. Each is
# invariant in the Newton loop, so the compiler computes all of them before
# the loop and keeps them: 130 values, 255 registers a thread, and an SM then
# has room for 8 worlds, against 12 at the 163 registers of this form
# (measured, RTX 5090: with 255 the unrolled factor was no faster at 4,096
# worlds, 645 us a launch against 627, a single world's factor 2.5 times
# faster; with 163 it is 535). The lane these phases compute with is the lane
# plus a zero READ FROM SHARED MEMORY after a warp sync, which nothing can
# move out of the loop; the indices are then computed where they are used.
# (Sync points inside the unrolled chains were tried first, on the idea that
# the assembler was hoisting loads: 255 registers still, and slower.)

# A MEASUREMENT BUILD: with `True`, lane 0 times the phases of its world's
# solve on the SM's cycle counter and leaves the sums in the workspace
# (`newton_warp_profile_base`, `WARP_PROFILE_SLOTS` words: the warm start,
# then per phase of the iterations gradient, Hessian, factor, solve, `M p` and
# `J p`, line search, step; then the setup's contact rows, dof rows, copy of
# `M`, and smooth start). A world's duration is what a launch of few worlds
# lasts, and what the slowest world adds to a launch of many;
# `tests/physics3d/test_newton_warp_fields.mojo` prints the sums when this is
# on.
comptime WARP_PROFILE: Bool = False
comptime WARP_PROFILE_SLOTS: Int = 12


def newton_warp_profile_base[NV: Int, MAX_CONTACTS: Int]() -> Int:
    """Where the profile's words start in a world's solver workspace."""
    return 4 * MAX_CONTACTS * NV + NV * (NV + 1) // 2 + 3 * MAX_CONTACTS


@always_inline
def _tick[
    DTYPE: DType, BATCH: Int, SOLVER_WS: Int
](
    solver: Tile[DTYPE, BATCH, SOLVER_WS],
    env: Int,
    lane: Int,
    slot: Int,
    mut t_prev: Int64,
):
    """Add the cycles since the last tick to a phase's sum (lane 0)."""
    var t = llvm_intrinsic["llvm.nvvm.read.ptx.sreg.clock64", Int64]()
    if lane == 0:
        solver[env, slot] = rebind[Scalar[DTYPE]](solver[env, slot]) + Scalar[
            DTYPE
        ](Int(t - t_prev))
    t_prev = t


@always_inline
def _wsum[DTYPE: DType](x: Scalar[DTYPE]) -> Scalar[DTYPE]:
    """The sum of `x` over the warp, the same bits on every lane."""
    return warp.shuffle_idx(warp.sum(x), 0)


@always_inline
def _wsync():
    """Every lane of the warp is here before any goes on (`__syncwarp`): the
    stores to shared memory made before it are visible after it. The block
    is one warp, so this is all a `barrier()` would do, without the block
    barrier's cost."""
    llvm_intrinsic["llvm.nvvm.bar.warp.sync", NoneType](UInt32(0xFFFFFFFF))


@always_inline
def _tri(i: Int, j: Int) -> Int:
    """Entry `[i, j]`, `j <= i`, of a packed lower triangle."""
    return i * (i + 1) // 2 + j


@always_inline
def _sh[
    DT: DType, L: TensorLayout
](
    t: TileTensor[DT, L, MutAnyOrigin, address_space=AddressSpace.SHARED],
    i: Int,
) -> Scalar[DT]:
    return rebind[Scalar[DT]](t[i])


@always_inline
def _clamp_imp_w[DTYPE: DType](v: Scalar[DTYPE]) -> Scalar[DTYPE]:
    if v < Scalar[DTYPE](_W_MINIMP):
        return Scalar[DTYPE](_W_MINIMP)
    if v > Scalar[DTYPE](_W_MAXIMP):
        return Scalar[DTYPE](_W_MAXIMP)
    return v


@always_inline
def _impedance_w[
    DTYPE: DType
](
    x: Scalar[DTYPE],
    dmin: Scalar[DTYPE],
    dmax: Scalar[DTYPE],
    width: Scalar[DTYPE],
    midpoint: Scalar[DTYPE],
    power: Scalar[DTYPE],
) -> Scalar[DTYPE]:
    """MuJoCo's impedance at `x = penetration / width` (`getimpedance`), the
    arithmetic `_precompute_contact_normal` and the limit rows both carry.
    `dmin`, `dmax`, `width` and `power` are already clamped."""
    var imp: Scalar[DTYPE]
    if dmin == dmax or width <= Scalar[DTYPE](0):
        imp = Scalar[DTYPE](0.5) * (dmin + dmax)
    else:
        var y: Scalar[DTYPE]
        if x <= Scalar[DTYPE](0):
            y = Scalar[DTYPE](0)
        elif x >= Scalar[DTYPE](1):
            y = Scalar[DTYPE](1)
        elif power == Scalar[DTYPE](1):
            y = x
        elif x <= midpoint:
            y = pow(x, power) / pow(midpoint, power - Scalar[DTYPE](1))
        else:
            y = Scalar[DTYPE](1) - pow(Scalar[DTYPE](1) - x, power) / pow(
                Scalar[DTYPE](1) - midpoint, power - Scalar[DTYPE](1)
            )
        imp = dmin + y * (dmax - dmin)
    if imp < Scalar[DTYPE](1e-6):
        imp = Scalar[DTYPE](1e-6)
    return imp


@always_inline
def _edge[
    DTYPE: DType
](
    k: Int,
    vn: Scalar[DTYPE],
    v1: Scalar[DTYPE],
    v2: Scalar[DTYPE],
    mu: Scalar[DTYPE],
) -> Scalar[DTYPE]:
    """Pyramid row `k` of a contact from its three frame values: `n + mu t1`,
    `n - mu t1`, `n + mu t2`, `n - mu t2`."""
    if k == 0:
        return vn + mu * v1
    if k == 1:
        return vn - mu * v1
    if k == 2:
        return vn + mu * v2
    return vn - mu * v2


@always_inline
def _warp_matvec[
    DTYPE: DType, NV: Int, BATCH: Int
](
    env: Int,
    lane: Int,
    M: Tile[DTYPE, BATCH, NV * NV],
    v_sh: SharedTile[DTYPE, NV],
    out_sh: SharedTile[DTYPE, NV],
):
    """`out = M v` from the dense `M` in global memory (its rows are
    contiguous there). A lane computes rows `lane` and `lane + 32` in ONE
    sweep over the columns: a second sweep for the few rows past 32 would
    cost the whole warp a sweep."""
    var has0 = lane < NV
    var has1 = lane + WARP_SIZE < NV
    var b0 = (lane if has0 else 0) * NV
    var b1 = (lane + WARP_SIZE if has1 else 0) * NV
    var acc0 = Scalar[DTYPE](0)
    var acc1 = Scalar[DTYPE](0)
    comptime if NV > WARP_SIZE:
        for j in range(NV):
            var vj = _sh(v_sh, j)
            acc0 += rebind[Scalar[DTYPE]](M[env, b0 + j]) * vj
            acc1 += rebind[Scalar[DTYPE]](M[env, b1 + j]) * vj
    else:
        for j in range(NV):
            acc0 += rebind[Scalar[DTYPE]](M[env, b0 + j]) * _sh(v_sh, j)
    if has0:
        out_sh[lane] = acc0
    if has1:
        out_sh[lane + WARP_SIZE] = acc1


@always_inline
def _contact_act_dist[
    DTYPE: DType, MC: Int, BATCH: Int
](
    contacts: Tile[DTYPE, BATCH, MC * CONTACT_SIZE], env: Int, c: Int
) -> Scalar[DTYPE]:
    """The distance contact `c`'s rows are built at; it has rows when this is
    negative (`_precompute_contact_normal`'s rule, margin and the
    always-active marker included)."""
    var c_off = c * CONTACT_SIZE
    var dist = rebind[Scalar[DTYPE]](contacts[env, c_off + CONTACT_IDX_DIST])
    var margin = rebind[Scalar[DTYPE]](
        contacts[env, c_off + CONTACT_IDX_INCLUDEMARGIN]
    )
    var spec = margin >= Scalar[DTYPE](CONTACT_SPEC_MARGIN_TEST)
    if spec:
        margin = Scalar[DTYPE](0)
    var act_dist = dist - margin
    if spec and act_dist >= Scalar[DTYPE](0):
        act_dist = Scalar[DTYPE](-1e-30)
    return act_dist


@always_inline
def _warp_con_dot[
    DTYPE: DType,
    NV: Int,
    MC: Int,
    BATCH: Int,
    SOLVER_WS: Int,
    WS_AREF: Int,
    AREF: Bool,
](
    env: Int,
    lane: Int,
    nc: Int,
    solver: Tile[DTYPE, BATCH, SOLVER_WS],
    cinfo_sh: SharedTile[DType.uint32, MC],
    v_sh: SharedTile[DTYPE, NV],
    out_sh: SharedTile[DTYPE, 3 * MC],
):
    """`J v` for the three frame rows of every contact, into
    `out[3 c + 0..2]`; with `AREF`, plus the contact's `aref` (that is `jar`
    at `v`). A lane computes the contacts it owns."""
    comptime WS_DOF = 3 * MC * NV
    for c in range(lane, nc, WARP_SIZE):
        var nd = Int(_sh(cinfo_sh, c)) & 255
        var a0 = Scalar[DTYPE](0)
        var a1 = Scalar[DTYPE](0)
        var a2 = Scalar[DTYPE](0)
        var jb = c * 3 * NV
        for k in range(nd):
            var d = Int(rebind[Scalar[DTYPE]](solver[env, WS_DOF + c * NV + k]))
            var vd = _sh(v_sh, d)
            a0 += rebind[Scalar[DTYPE]](solver[env, jb + k]) * vd
            a1 += rebind[Scalar[DTYPE]](solver[env, jb + NV + k]) * vd
            a2 += rebind[Scalar[DTYPE]](solver[env, jb + 2 * NV + k]) * vd
        comptime if AREF:
            a0 += rebind[Scalar[DTYPE]](solver[env, WS_AREF + 3 * c])
            a1 += rebind[Scalar[DTYPE]](solver[env, WS_AREF + 3 * c + 1])
            a2 += rebind[Scalar[DTYPE]](solver[env, WS_AREF + 3 * c + 2])
        out_sh[3 * c] = a0
        out_sh[3 * c + 1] = a1
        out_sh[3 * c + 2] = a2


@always_inline
def _warp_rows_cost[
    DTYPE: DType, NV: Int, MC: Int, STEP: Bool
](
    lane: Int,
    nc: Int,
    alpha: Scalar[DTYPE],
    cjar_sh: SharedTile[DTYPE, 3 * MC],
    cjv_sh: SharedTile[DTYPE, 3 * MC],
    cD_sh: SharedTile[DTYPE, MC],
    cmu_sh: SharedTile[DTYPE, MC],
    cinfo_sh: SharedTile[DType.uint32, MC],
    dD_sh: SharedTile[DTYPE, 3 * NV],
    daref_sh: SharedTile[DTYPE, 3 * NV],
    dfl_sh: SharedTile[DTYPE, NV],
    qacc_sh: SharedTile[DTYPE, NV],
    p_sh: SharedTile[DTYPE, NV],
) -> Scalar[DTYPE]:
    """This lane's part of the rows' cost, its contacts and its dofs' rows:
    at the current point, or with `STEP` at `alpha` along the direction
    (`jar + alpha J p`, `qacc + alpha p`)."""
    var acc = Scalar[DTYPE](0)
    for c in range(lane, nc, WARP_SIZE):
        var nrow = (Int(_sh(cinfo_sh, c)) >> 8) & 255
        if nrow == 0:
            continue
        var jn = _sh(cjar_sh, 3 * c)
        var j1 = _sh(cjar_sh, 3 * c + 1)
        var j2 = _sh(cjar_sh, 3 * c + 2)
        comptime if STEP:
            jn += alpha * _sh(cjv_sh, 3 * c)
            j1 += alpha * _sh(cjv_sh, 3 * c + 1)
            j2 += alpha * _sh(cjv_sh, 3 * c + 2)
        var D = _sh(cD_sh, c)
        var mu = _sh(cmu_sh, c)
        for k in range(nrow):
            var x = _edge(k, jn, j1, j2, mu)
            if x < Scalar[DTYPE](0):
                acc += Scalar[DTYPE](0.5) * D * x * x
    for d in range(lane, NV, WARP_SIZE):
        var q = _sh(qacc_sh, d)
        comptime if STEP:
            q += alpha * _sh(p_sh, d)
        var Dl = _sh(dD_sh, d)
        if Dl > Scalar[DTYPE](0):
            var x = q + _sh(daref_sh, d)
            if x < Scalar[DTYPE](0):
                acc += Scalar[DTYPE](0.5) * Dl * x * x
        var Dh = _sh(dD_sh, NV + d)
        if Dh > Scalar[DTYPE](0):
            var x = _sh(daref_sh, NV + d) - q
            if x < Scalar[DTYPE](0):
                acc += Scalar[DTYPE](0.5) * Dh * x * x
        var Df = _sh(dD_sh, 2 * NV + d)
        if Df > Scalar[DTYPE](0):
            var x = q + _sh(daref_sh, 2 * NV + d)
            var R = Scalar[DTYPE](1) / Df
            var fl = _sh(dfl_sh, d)
            var st = scalar_row_state[DTYPE](SROW_FRICTION, x, R, fl)
            acc += scalar_row_cost[DTYPE](st, x, Df, R, fl)
    return acc


def _newton_warp_fields_kernel[
    DTYPE: DType,
    NQ: Int,
    NV: Int,
    NBODY: Int,
    NJOINT: Int,
    MAX_CONTACTS: Int,
    BATCH: Int,
    SOLVER_WS: Int,
    BW_LANES: Bool = False,
](
    qpos: Tile[DTYPE, BATCH, NQ],
    qvel: Tile[DTYPE, BATCH, NV],
    subtree_com: Tile[DTYPE, BATCH, NBODY * 3],
    contacts: Tile[DTYPE, BATCH, MAX_CONTACTS * CONTACT_SIZE],
    smeta: Tile[DTYPE, BATCH, METADATA_SIZE],
    joints: Tile[DTYPE, NJOINT, MODEL_JOINT_SIZE],
    bodies: Tile[DTYPE, NBODY, MODEL_BODY_SIZE],
    mmeta: Tile[DTYPE, MODEL_META_SIZE],
    body_invweight0: Tile[DTYPE, _lane_rows[NBODY, BATCH, BW_LANES](), 2],
    dof_invweight0: Tile[DTYPE, NV],
    cdof: Tile[DTYPE, BATCH, NV * 6],
    M: Tile[DTYPE, BATCH, NV * NV],
    qacc_constrained: Tile[DTYPE, BATCH, NV],
    qacc_warmstart: Tile[DTYPE, BATCH, NV],
    solver: Tile[DTYPE, BATCH, SOLVER_WS],
    eq_force: Tile[DTYPE, BATCH, 1],
):
    comptime assert NV <= 64 and NBODY <= 64, (
        "the one-warp Newton kernel holds a contact's support and a body"
        " chain as 64 bits: see `je_budget.newton_warp_route`"
    )
    comptime assert MAX_CONTACTS >= 1, "no contact capacity"
    comptime MC = MAX_CONTACTS
    comptime NTRI = NV * (NV + 1) // 2
    comptime WS_DOF = 3 * MC * NV
    comptime WS_M = 4 * MC * NV
    comptime WS_AREF = WS_M + NTRI
    comptime WS_PROF = WS_AREF + 3 * MC
    comptime assert SOLVER_WS >= WS_PROF + WARP_PROFILE_SLOTS, (
        "the frame rows, their supports, M's triangle and the contacts'"
        " aref do not fit the solver workspace"
    )
    comptime assert WS_PROF == newton_warp_profile_base[NV, MC](), (
        "newton_warp_profile_base is not the kernel's layout"
    )
    comptime ZERO = Scalar[DTYPE](0)
    comptime HALF = Scalar[DTYPE](0.5)

    var env = Int(block_idx.x)
    var lane = Int(thread_idx.x)
    var t_prev: Int64 = 0
    comptime if WARP_PROFILE:
        if lane == 0:
            for k in range(WARP_PROFILE_SLOTS):
                solver[env, WS_PROF + k] = Scalar[DTYPE](0)
        t_prev = llvm_intrinsic["llvm.nvvm.read.ptx.sreg.clock64", Int64]()

    # ── shared memory: one world ────────────────────────────────────────────
    var L_sh = shared_tile[DTYPE, NTRI]()
    # qacc; `r = M qacc - qfrc_smooth` (the Gauss gradient); the gradient; the
    # search direction and `M` times it.
    var qacc_sh = shared_tile[DTYPE, NV]()
    var r_sh = shared_tile[DTYPE, NV]()
    var grad_sh = shared_tile[DTYPE, NV]()
    var p_sh = shared_tile[DTYPE, NV]()
    var Mp_sh = shared_tile[DTYPE, NV]()
    # A contact: its frame `jar` (normal, two tangents); three scratch values
    # (`J p`, or the frame forces: one at a time); the curvature of its rows;
    # `mu`; its support as dof bits; and one word, `cinfo`: the support's
    # size (bits 0-7), the row count (8-15), "the same support as the contact
    # before it" (16), which rows are active (20-23, set every iteration).
    var cjar_sh = shared_tile[DTYPE, 3 * MC]()
    var cjv_sh = shared_tile[DTYPE, 3 * MC]()
    var cD_sh = shared_tile[DTYPE, MC]()
    var cmu_sh = shared_tile[DTYPE, MC]()
    var cinfo_sh = shared_tile[DType.uint32, MC]()
    var cmlo_sh = shared_tile[DType.uint32, MC]()
    var cmhi_sh = shared_tile[DType.uint32, MC]()
    # One word that holds zero (see THE REGISTER CAP).
    var zero_sh = shared_tile[DType.uint32, 1]()
    if lane == 0:
        zero_sh[0] = 0
    # A dof's rows: lower limit, upper limit, dry friction (`D == 0`: none).
    var dD_sh = shared_tile[DTYPE, 3 * NV]()
    var daref_sh = shared_tile[DTYPE, 3 * NV]()
    var dfl_sh = shared_tile[DTYPE, NV]()

    # ── the model's solver budget (the blocked kernel's rules) ──────────────
    var niter_rt = Int(
        rebind[Scalar[DTYPE]](mmeta[MODEL_META_IDX_SOLVER_ITERATIONS])
    )
    if niter_rt <= 0 or niter_rt > _W_ITER_CAP:
        niter_rt = _W_ITER_CAP
    var lsiter_rt = Int(
        rebind[Scalar[DTYPE]](mmeta[MODEL_META_IDX_LS_ITERATIONS])
    )
    if lsiter_rt <= 0 or lsiter_rt > _W_LS_ITER:
        lsiter_rt = _W_LS_ITER
    var tol_rt = rebind[Scalar[DTYPE]](mmeta[MODEL_META_IDX_SOLVER_TOLERANCE])
    comptime if DTYPE != DType.float64:
        if tol_rt < Scalar[DTYPE](_W_TOL_F32):
            tol_rt = Scalar[DTYPE](_W_TOL_F32)
    var lstol_rt = rebind[Scalar[DTYPE]](mmeta[MODEL_META_IDX_LS_TOLERANCE])
    if lstol_rt <= ZERO:
        lstol_rt = Scalar[DTYPE](_W_LS_TOL)
    var dt_m = rebind[Scalar[DTYPE]](mmeta[MODEL_META_IDX_TIMESTEP])
    var impratio = rebind[Scalar[DTYPE]](mmeta[MODEL_META_IDX_IMPRATIO])
    if impratio < Scalar[DTYPE](1e-6):
        impratio = Scalar[DTYPE](1.0)

    var nc = Int(rebind[Scalar[DTYPE]](smeta[env, META_IDX_NUM_CONTACTS]))
    if nc > MC:
        nc = MC
    var bw_row0 = 0
    comptime if BW_LANES:
        bw_row0 = env * NBODY

    # ── contacts: frame rows on the support, one lane a contact ─────────────
    # `_precompute_contact_normal` + `_precompute_contact_friction`'s
    # pyramidal leg, with the row written on the dofs of exactly one chain
    # (a dof on both gets `val - val` there, an exact zero).
    for c in range(lane, nc, WARP_SIZE):
        var c_off = c * CONTACT_SIZE
        var dist = rebind[Scalar[DTYPE]](contacts[env, c_off + CONTACT_IDX_DIST])
        var margin_raw = rebind[Scalar[DTYPE]](
            contacts[env, c_off + CONTACT_IDX_INCLUDEMARGIN]
        )
        var spec = margin_raw >= Scalar[DTYPE](CONTACT_SPEC_MARGIN_TEST)
        var includemargin = margin_raw
        if spec:
            includemargin = ZERO
        var act_dist = _contact_act_dist[DTYPE, MC, BATCH](contacts, env, c)
        var nd = 0
        var nrow = 0
        var mlo: UInt32 = 0
        var mhi: UInt32 = 0
        var D_c = ZERO
        var mu_row = ZERO
        var ar_n = ZERO
        var ar_1 = ZERO
        var ar_2 = ZERO
        if act_dist < ZERO:
            var body_a = Int(
                rebind[Scalar[DTYPE]](contacts[env, c_off + CONTACT_IDX_BODY_A])
            )
            var body_b = Int(
                rebind[Scalar[DTYPE]](contacts[env, c_off + CONTACT_IDX_BODY_B])
            )
            var px = rebind[Scalar[DTYPE]](contacts[env, c_off + CONTACT_IDX_POS_X])
            var py = rebind[Scalar[DTYPE]](contacts[env, c_off + CONTACT_IDX_POS_Y])
            var pz = rebind[Scalar[DTYPE]](contacts[env, c_off + CONTACT_IDX_POS_Z])
            var nx = rebind[Scalar[DTYPE]](contacts[env, c_off + CONTACT_IDX_NX])
            var ny = rebind[Scalar[DTYPE]](contacts[env, c_off + CONTACT_IDX_NY])
            var nz = rebind[Scalar[DTYPE]](contacts[env, c_off + CONTACT_IDX_NZ])
            var frame = contact_tangent_frame[DTYPE](
                nx, ny, nz,
                rebind[Scalar[DTYPE]](contacts[env, c_off + CONTACT_IDX_FRAME_T1_X]),
                rebind[Scalar[DTYPE]](contacts[env, c_off + CONTACT_IDX_FRAME_T1_Y]),
                rebind[Scalar[DTYPE]](contacts[env, c_off + CONTACT_IDX_FRAME_T1_Z]),
            )
            # The two chains as body bits.
            var ma: UInt64 = 0
            var mb: UInt64 = 0
            var cur = body_a
            while cur > 0 and cur < NBODY:
                ma |= UInt64(1) << UInt64(cur)
                cur = Int(rebind[Scalar[DTYPE]](bodies[cur, BODY_IDX_PARENT]))
            cur = body_b
            while cur > 0 and cur < NBODY:
                mb |= UInt64(1) << UInt64(cur)
                cur = Int(rebind[Scalar[DTYPE]](bodies[cur, BODY_IDX_PARENT]))
            var mx = ma ^ mb
            var vn = ZERO
            var vt1 = ZERO
            var vt2 = ZERO
            var jbase = c * 3 * NV
            for j in range(NJOINT):
                var jbody = Int(rebind[Scalar[DTYPE]](joints[j, JOINT_IDX_BODY_ID]))
                if ((mx >> UInt64(jbody)) & 1) == 0:
                    continue
                var sgn = Scalar[DTYPE](-1)
                if ((ma >> UInt64(jbody)) & 1) != 0:
                    sgn = Scalar[DTYPE](1)
                var jtype = Int(rebind[Scalar[DTYPE]](joints[j, JOINT_IDX_TYPE]))
                var d0 = Int(rebind[Scalar[DTYPE]](joints[j, JOINT_IDX_DOF_ADR]))
                var ndj = 1
                if jtype == JNT_FREE:
                    ndj = 6
                elif jtype == JNT_BALL:
                    ndj = 3
                var rid = Int(rebind[Scalar[DTYPE]](bodies[jbody, BODY_IDX_ROOTID]))
                var rx = px - rebind[Scalar[DTYPE]](subtree_com[env, rid * 3])
                var ry = py - rebind[Scalar[DTYPE]](subtree_com[env, rid * 3 + 1])
                var rz = pz - rebind[Scalar[DTYPE]](subtree_com[env, rid * 3 + 2])
                for e in range(ndj):
                    var d = d0 + e
                    var ax = rebind[Scalar[DTYPE]](cdof[env, d * 6])
                    var ay = rebind[Scalar[DTYPE]](cdof[env, d * 6 + 1])
                    var az = rebind[Scalar[DTYPE]](cdof[env, d * 6 + 2])
                    var lx = rebind[Scalar[DTYPE]](cdof[env, d * 6 + 3]) + (
                        ay * rz - az * ry
                    )
                    var ly = rebind[Scalar[DTYPE]](cdof[env, d * 6 + 4]) + (
                        az * rx - ax * rz
                    )
                    var lz = rebind[Scalar[DTYPE]](cdof[env, d * 6 + 5]) + (
                        ax * ry - ay * rx
                    )
                    var jn = sgn * (lx * nx + ly * ny + lz * nz)
                    var j1 = sgn * (lx * frame[0] + ly * frame[1] + lz * frame[2])
                    var j2 = sgn * (lx * frame[3] + ly * frame[4] + lz * frame[5])
                    solver[env, jbase + nd] = jn
                    solver[env, jbase + NV + nd] = j1
                    solver[env, jbase + 2 * NV + nd] = j2
                    solver[env, WS_DOF + c * NV + nd] = Scalar[DTYPE](d)
                    var qv = rebind[Scalar[DTYPE]](qvel[env, d])
                    vn += jn * qv
                    vt1 += j1 * qv
                    vt2 += j2 * qv
                    if d < 32:
                        mlo |= UInt32(1) << UInt32(d)
                    else:
                        mhi |= UInt32(1) << UInt32(d - 32)
                    nd += 1
            # Impedance, `R`, `aref`.
            var si_dmin = _clamp_imp_w[DTYPE](
                rebind[Scalar[DTYPE]](contacts[env, c_off + CONTACT_IDX_SOLIMP_0])
            )
            var si_dmax_raw = rebind[Scalar[DTYPE]](
                contacts[env, c_off + CONTACT_IDX_SOLIMP_1]
            )
            var si_dmax = _clamp_imp_w[DTYPE](si_dmax_raw)
            var si_width = rebind[Scalar[DTYPE]](
                contacts[env, c_off + CONTACT_IDX_SOLIMP_2]
            )
            if si_width < Scalar[DTYPE](1e-6):
                si_width = Scalar[DTYPE](1e-6)
            var si_power = rebind[Scalar[DTYPE]](
                contacts[env, c_off + CONTACT_IDX_SOLIMP_4]
            )
            if si_power < Scalar[DTYPE](1):
                si_power = Scalar[DTYPE](1)
            var x_imp = -(dist - includemargin) / si_width
            if spec and x_imp < ZERO:
                x_imp = -x_imp
            var imp = _impedance_w[DTYPE](
                x_imp, si_dmin, si_dmax, si_width,
                rebind[Scalar[DTYPE]](contacts[env, c_off + CONTACT_IDX_SOLIMP_3]),
                si_power,
            )
            var diag_n = ZERO
            if body_a > 0 and body_a < NBODY:
                diag_n += rebind[Scalar[DTYPE]](
                    body_invweight0[bw_row0 + body_a, 0]
                )
            if body_b > 0 and body_b < NBODY:
                diag_n += rebind[Scalar[DTYPE]](
                    body_invweight0[bw_row0 + body_b, 0]
                )
            if diag_n < Scalar[DTYPE](1e-10):
                # the blocked kernel's fallback: its `k` is never accumulated
                # there (`MINV_J=False`), so it is the floor
                diag_n = Scalar[DTYPE](1e-10)
            var R_n = (Scalar[DTYPE](1) - imp) / imp * diag_n
            if R_n < Scalar[DTYPE](1e-14):
                R_n = Scalar[DTYPE](1e-14)
            var mu_c = rebind[Scalar[DTYPE]](
                contacts[env, c_off + CONTACT_IDX_FRICTION]
            )
            if mu_c < Scalar[DTYPE](MJ_MINMU):
                mu_c = Scalar[DTYPE](MJ_MINMU)
            var diag_edge = diag_n + mu_c * mu_c * diag_n
            var R_edge = Scalar[DTYPE](2) * (mu_c * mu_c / impratio) * (
                diag_edge / diag_n
            ) * R_n
            if R_edge < Scalar[DTYPE](1e-14):
                R_edge = Scalar[DTYPE](1e-14)
            var kb = solref_spring_damper[DTYPE, REFSAFE=True](
                rebind[Scalar[DTYPE]](contacts[env, c_off + CONTACT_IDX_SOLREF_0]),
                rebind[Scalar[DTYPE]](contacts[env, c_off + CONTACT_IDX_SOLREF_1]),
                si_dmax_raw,
                dt_m,
            )
            var pen = -act_dist
            if spec:
                pen = -dist
            var condim = Int(
                rebind[Scalar[DTYPE]](contacts[env, c_off + CONTACT_IDX_CONDIM])
            )
            if condim < 1 or condim > 3:
                condim = 3
            if condim == 1:
                nrow = 1
                D_c = Scalar[DTYPE](1) / R_n
                mu_row = ZERO
            else:
                nrow = 2 * (condim - 1)
                D_c = Scalar[DTYPE](1) / R_edge
                mu_row = mu_c
            ar_n = kb[1] * vn - kb[0] * imp * pen
            ar_1 = kb[1] * vt1
            ar_2 = kb[1] * vt2
        cD_sh[c] = D_c
        cmu_sh[c] = mu_row
        solver[env, WS_AREF + 3 * c] = ar_n
        solver[env, WS_AREF + 3 * c + 1] = ar_1
        solver[env, WS_AREF + 3 * c + 2] = ar_2
        # The same two bodies as the contact before it, both with rows: the
        # same support, dof for dof, and the Hessian takes them together.
        var chained = 0
        if c > 0 and nrow > 0:
            var p_off = (c - 1) * CONTACT_SIZE
            if (
                contacts[env, p_off + CONTACT_IDX_BODY_A]
                == contacts[env, c_off + CONTACT_IDX_BODY_A]
                and contacts[env, p_off + CONTACT_IDX_BODY_B]
                == contacts[env, c_off + CONTACT_IDX_BODY_B]
                and _contact_act_dist[DTYPE, MC, BATCH](contacts, env, c - 1)
                < ZERO
            ):
                chained = 1
        cinfo_sh[c] = UInt32(nd | (nrow << 8) | (chained << 16))
        cmlo_sh[c] = mlo
        cmhi_sh[c] = mhi

    comptime if WARP_PROFILE:
        _tick[DTYPE, BATCH, SOLVER_WS](solver, env, lane, WS_PROF + 8, t_prev)
    # ── the dofs' rows: limits and dry friction, one lane a joint ───────────
    var lr_tc_def = rebind[Scalar[DTYPE]](mmeta[MODEL_META_IDX_SOLREF_LIMIT_0])
    var lr_dr_def = rebind[Scalar[DTYPE]](mmeta[MODEL_META_IDX_SOLREF_LIMIT_1])
    var f_imp = Scalar[DTYPE](DOF_SOLIMP_DMIN)
    var f_B = Scalar[DTYPE](2.0) / (
        Scalar[DTYPE](DOF_SOLIMP_DMAX)
        * refsafe_timeconst[DTYPE](Scalar[DTYPE](DOF_SOLREF_TIMECONST), dt_m)
    )
    var n_drow = ZERO
    for j in range(lane, NJOINT, WARP_SIZE):
        var jtype = Int(rebind[Scalar[DTYPE]](joints[j, JOINT_IDX_TYPE]))
        var dof = Int(rebind[Scalar[DTYPE]](joints[j, JOINT_IDX_DOF_ADR]))
        var ndj = 1
        if jtype == JNT_FREE:
            ndj = 6
        elif jtype == JNT_BALL:
            ndj = 3
        var floss = rebind[Scalar[DTYPE]](joints[j, JOINT_IDX_FRICTIONLOSS])
        for k in range(ndj):
            var d = dof + k
            dD_sh[d] = ZERO
            dD_sh[NV + d] = ZERO
            daref_sh[d] = ZERO
            daref_sh[NV + d] = ZERO
            if floss > ZERO:
                var R_f = (Scalar[DTYPE](1) - f_imp) / f_imp * rebind[
                    Scalar[DTYPE]
                ](dof_invweight0[d])
                if R_f < Scalar[DTYPE](1e-14):
                    R_f = Scalar[DTYPE](1e-14)
                dD_sh[2 * NV + d] = Scalar[DTYPE](1) / R_f
                daref_sh[2 * NV + d] = f_B * rebind[Scalar[DTYPE]](qvel[env, d])
                dfl_sh[d] = floss
                n_drow += Scalar[DTYPE](1)
            else:
                dD_sh[2 * NV + d] = ZERO
                daref_sh[2 * NV + d] = ZERO
                dfl_sh[d] = ZERO
        if jtype != JNT_HINGE and jtype != JNT_SLIDE:
            continue
        var rmin = rebind[Scalar[DTYPE]](joints[j, JOINT_IDX_RANGE_MIN])
        var rmax = rebind[Scalar[DTYPE]](joints[j, JOINT_IDX_RANGE_MAX])
        if rmin < Scalar[DTYPE](-1e9) or rmax > Scalar[DTYPE](1e9):
            continue
        var pos = rebind[Scalar[DTYPE]](
            qpos[env, Int(rebind[Scalar[DTYPE]](joints[j, JOINT_IDX_QPOS_ADR]))]
        )
        var jmargin = rebind[Scalar[DTYPE]](joints[j, JOINT_IDX_MARGIN])
        var dist_lo = pos - rmin - jmargin
        var dist_hi = rmax - pos - jmargin
        if dist_lo >= ZERO and dist_hi >= ZERO:
            continue
        var lr_tc = rebind[Scalar[DTYPE]](joints[j, JOINT_IDX_SOLREF_LIMIT_0])
        var lr_dr = rebind[Scalar[DTYPE]](joints[j, JOINT_IDX_SOLREF_LIMIT_1])
        if lr_tc == ZERO:
            lr_tc = lr_tc_def
        if lr_dr == ZERO:
            lr_dr = lr_dr_def
        var li_dmin = rebind[Scalar[DTYPE]](joints[j, JOINT_IDX_SOLIMP_LIMIT_0])
        var li_dmax = rebind[Scalar[DTYPE]](joints[j, JOINT_IDX_SOLIMP_LIMIT_1])
        var li_width = rebind[Scalar[DTYPE]](joints[j, JOINT_IDX_SOLIMP_LIMIT_2])
        var li_mid = rebind[Scalar[DTYPE]](joints[j, JOINT_IDX_SOLIMP_LIMIT_3])
        var li_power = rebind[Scalar[DTYPE]](joints[j, JOINT_IDX_SOLIMP_LIMIT_4])
        if li_dmax <= ZERO and li_width <= ZERO:
            li_dmin = rebind[Scalar[DTYPE]](mmeta[MODEL_META_IDX_SOLIMP_LIMIT_0])
            li_dmax = rebind[Scalar[DTYPE]](mmeta[MODEL_META_IDX_SOLIMP_LIMIT_1])
            li_width = rebind[Scalar[DTYPE]](mmeta[MODEL_META_IDX_SOLIMP_LIMIT_2])
            li_mid = rebind[Scalar[DTYPE]](mmeta[MODEL_META_IDX_SOLIMP_LIMIT_3])
            li_power = rebind[Scalar[DTYPE]](mmeta[MODEL_META_IDX_SOLIMP_LIMIT_4])
        if li_width < Scalar[DTYPE](1e-6):
            li_width = Scalar[DTYPE](1e-6)
        li_dmin = _clamp_imp_w[DTYPE](li_dmin)
        li_dmax = _clamp_imp_w[DTYPE](li_dmax)
        if li_power < Scalar[DTYPE](1):
            li_power = Scalar[DTYPE](1)
        var lkb = solref_spring_damper[DTYPE, REFSAFE=True](
            lr_tc, lr_dr, li_dmax, dt_m
        )
        var qv_l = rebind[Scalar[DTYPE]](qvel[env, dof])
        var diag_l = rebind[Scalar[DTYPE]](dof_invweight0[dof])
        if dist_lo < ZERO:
            var pen_l = -dist_lo
            var imp_l = _impedance_w[DTYPE](
                pen_l / li_width, li_dmin, li_dmax, li_width, li_mid, li_power
            )
            var R_l = (Scalar[DTYPE](1) - imp_l) / imp_l * diag_l
            if R_l < Scalar[DTYPE](1e-14):
                R_l = Scalar[DTYPE](1e-14)
            dD_sh[dof] = Scalar[DTYPE](1) / R_l
            daref_sh[dof] = lkb[1] * qv_l - lkb[0] * imp_l * pen_l
            n_drow += Scalar[DTYPE](1)
        if dist_hi < ZERO:
            var pen_h = -dist_hi
            var imp_h = _impedance_w[DTYPE](
                pen_h / li_width, li_dmin, li_dmax, li_width, li_mid, li_power
            )
            var R_h = (Scalar[DTYPE](1) - imp_h) / imp_h * diag_l
            if R_h < Scalar[DTYPE](1e-14):
                R_h = Scalar[DTYPE](1e-14)
            dD_sh[NV + dof] = Scalar[DTYPE](1) / R_h
            daref_sh[NV + dof] = -lkb[1] * qv_l - lkb[0] * imp_h * pen_h
            n_drow += Scalar[DTYPE](1)

    comptime if WARP_PROFILE:
        _tick[DTYPE, BATCH, SOLVER_WS](solver, env, lane, WS_PROF + 9, t_prev)
    # ── M's packed lower triangle, in the workspace: each iteration's
    # Hessian starts from it, read back in the order it is written here (a
    # lane's words are 32 apart, the warp's are consecutive). The scale; the
    # smooth start ────────────────────────────────────────────────────────────
    var diag_acc = ZERO
    for e in range(lane, NTRI, WARP_SIZE):
        var i = Int(
            (sqrt(Scalar[DType.float32](8 * e + 1)) - Scalar[DType.float32](1))
            * Scalar[DType.float32](0.5)
        )
        while (i + 1) * (i + 2) // 2 <= e:
            i += 1
        while i * (i + 1) // 2 > e:
            i -= 1
        var j = e - i * (i + 1) // 2
        var m_e = rebind[Scalar[DTYPE]](M[env, i * NV + j])
        solver[env, WS_M + e] = m_e
        if i == j:
            diag_acc += m_e
    for d in range(lane, NV, WARP_SIZE):
        qacc_sh[d] = rebind[Scalar[DTYPE]](qacc_constrained[env, d])
        r_sh[d] = ZERO
    var scale_db = _wsum(diag_acc)
    if scale_db < Scalar[DTYPE](_W_SCALE_MINVAL):
        scale_db = Scalar[DTYPE](_W_SCALE_MINVAL)
    var scale = Scalar[DTYPE](1) / scale_db
    var has_rows = nc > 0 or _wsum(n_drow) > ZERO
    _wsync()

    comptime if WARP_PROFILE:
        _tick[DTYPE, BATCH, SOLVER_WS](solver, env, lane, WS_PROF + 10, t_prev)
    var steps_taken = 0
    var ls_evals = 0
    if has_rows:
        # The smooth start: `r = M qacc_smooth - qfrc_smooth` is zero there,
        # and so is the Gauss term of the cost.
        _warp_con_dot[DTYPE, NV, MC, BATCH, SOLVER_WS, WS_AREF, True](
            env, lane, nc, solver, cinfo_sh, qacc_sh, cjar_sh
        )
        var cost = _wsum(
            _warp_rows_cost[DTYPE, NV, MC, False](
                lane, nc, ZERO, cjar_sh, cjv_sh, cD_sh, cmu_sh, cinfo_sh,
                dD_sh, daref_sh, dfl_sh, qacc_sh, p_sh,
            )
        )
        comptime if WARP_PROFILE:
            _tick[DTYPE, BATCH, SOLVER_WS](solver, env, lane, WS_PROF + 11, t_prev)
        # ── warmstart(): the cheaper of the two starts. The warm start is the
        # smooth one plus `p = qacc_warmstart - qacc_smooth`, a trial at
        # alpha = 1 like the line search's ───────────────────────────────────
        if rebind[Scalar[DTYPE]](mmeta[MODEL_META_IDX_WARMSTART_DISABLED]) == ZERO:
            for d in range(lane, NV, WARP_SIZE):
                p_sh[d] = rebind[Scalar[DTYPE]](
                    qacc_warmstart[env, d]
                ) - _sh(qacc_sh, d)
            _wsync()
            _warp_matvec[DTYPE, NV, BATCH](env, lane, M, p_sh, Mp_sh)
            _warp_con_dot[DTYPE, NV, MC, BATCH, SOLVER_WS, WS_AREF, False](
                env, lane, nc, solver, cinfo_sh, p_sh, cjv_sh
            )
            var cw = _warp_rows_cost[DTYPE, NV, MC, True](
                lane, nc, Scalar[DTYPE](1), cjar_sh, cjv_sh, cD_sh, cmu_sh,
                cinfo_sh, dD_sh, daref_sh, dfl_sh, qacc_sh, p_sh,
            )
            for d in range(lane, NV, WARP_SIZE):
                cw += HALF * _sh(Mp_sh, d) * _sh(p_sh, d)
            var cost_w = _wsum(cw)
            if cost_w <= cost:
                cost = cost_w
                for d in range(lane, NV, WARP_SIZE):
                    qacc_sh[d] = _sh(qacc_sh, d) + _sh(p_sh, d)
                    r_sh[d] = _sh(Mp_sh, d)
                for c in range(lane, nc, WARP_SIZE):
                    cjar_sh[3 * c] = _sh(cjar_sh, 3 * c) + _sh(cjv_sh, 3 * c)
                    cjar_sh[3 * c + 1] = _sh(cjar_sh, 3 * c + 1) + _sh(
                        cjv_sh, 3 * c + 1
                    )
                    cjar_sh[3 * c + 2] = _sh(cjar_sh, 3 * c + 2) + _sh(
                        cjv_sh, 3 * c + 2
                    )
        _wsync()

        comptime if WARP_PROFILE:
            _tick[DTYPE, BATCH, SOLVER_WS](solver, env, lane, WS_PROF + 0, t_prev)
        # ── Newton iterations ───────────────────────────────────────────────
        var grad_below_tol = False
        var stall_run = 0
        for iter_n in range(niter_rt):
            # The frame forces of this lane's contacts, and which of their
            # rows are active (the Hessian reads that).
            for c in range(lane, nc, WARP_SIZE):
                var info = Int(_sh(cinfo_sh, c))
                var nrow = (info >> 8) & 255
                var am = 0
                var g0 = ZERO
                var g1 = ZERO
                var g2 = ZERO
                if nrow > 0:
                    var jn = _sh(cjar_sh, 3 * c)
                    var j1 = _sh(cjar_sh, 3 * c + 1)
                    var j2 = _sh(cjar_sh, 3 * c + 2)
                    var D = _sh(cD_sh, c)
                    var mu = _sh(cmu_sh, c)
                    var f0 = ZERO
                    var f1 = ZERO
                    var f2 = ZERO
                    var f3 = ZERO
                    var x0 = _edge(0, jn, j1, j2, mu)
                    if x0 < ZERO:
                        f0 = -D * x0
                        am |= 1
                    if nrow > 1:
                        var x1 = _edge(1, jn, j1, j2, mu)
                        if x1 < ZERO:
                            f1 = -D * x1
                            am |= 2
                    if nrow > 2:
                        var x2 = _edge(2, jn, j1, j2, mu)
                        if x2 < ZERO:
                            f2 = -D * x2
                            am |= 4
                        var x3 = _edge(3, jn, j1, j2, mu)
                        if x3 < ZERO:
                            f3 = -D * x3
                            am |= 8
                    g0 = f0 + f1 + f2 + f3
                    g1 = mu * (f0 - f1)
                    g2 = mu * (f2 - f3)
                cjv_sh[3 * c] = g0
                cjv_sh[3 * c + 1] = g1
                cjv_sh[3 * c + 2] = g2
                cinfo_sh[c] = UInt32((info & 0xFFFFF) | (am << 20))
            _wsync()
            # grad = M a - qfrc_smooth - J^T f, gathered by the dof's lane.
            var gn = ZERO
            for d in range(lane, NV, WARP_SIZE):
                var acc = ZERO
                var q = _sh(qacc_sh, d)
                var Dl = _sh(dD_sh, d)
                if Dl > ZERO:
                    var xl = q + _sh(daref_sh, d)
                    if xl < ZERO:
                        acc -= Dl * xl
                var Dh = _sh(dD_sh, NV + d)
                if Dh > ZERO:
                    var xh = _sh(daref_sh, NV + d) - q
                    if xh < ZERO:
                        acc += Dh * xh
                var Df = _sh(dD_sh, 2 * NV + d)
                if Df > ZERO:
                    var xf = q + _sh(daref_sh, 2 * NV + d)
                    var fl = _sh(dfl_sh, d)
                    var stf = scalar_row_state[DTYPE](
                        SROW_FRICTION, xf, Scalar[DTYPE](1) / Df, fl
                    )
                    acc += scalar_row_force[DTYPE](stf, xf, Df, fl)
                var bit = UInt32(d & 31)
                var below = (UInt32(1) << bit) - 1
                for c in range(nc):
                    var m_lo = rebind[UInt32](cmlo_sh[c])
                    var m = m_lo
                    var k0 = 0
                    if d >= 32:
                        m = rebind[UInt32](cmhi_sh[c])
                        k0 = Int(pop_count(m_lo))
                    if ((m >> bit) & 1) != 0:
                        var k = k0 + Int(pop_count(m & below))
                        var jb = c * 3 * NV
                        acc += (
                            _sh(cjv_sh, 3 * c)
                            * rebind[Scalar[DTYPE]](solver[env, jb + k])
                            + _sh(cjv_sh, 3 * c + 1)
                            * rebind[Scalar[DTYPE]](solver[env, jb + NV + k])
                            + _sh(cjv_sh, 3 * c + 2)
                            * rebind[Scalar[DTYPE]](solver[env, jb + 2 * NV + k])
                        )
                var g = _sh(r_sh, d) - acc
                grad_sh[d] = g
                gn += g * g
            var gnorm = sqrt(_wsum(gn))
            grad_below_tol = scale * gnorm < tol_rt
            if iter_n > 0 and grad_below_tol:
                break
            _wsync()

            comptime if WARP_PROFILE:
                _tick[DTYPE, BATCH, SOLVER_WS](solver, env, lane, WS_PROF + 1, t_prev)
            # ── H = M + J^T D J into L, and its factor ─────────────────────
            for attempt in range(2):
                for e in range(lane, NTRI, WARP_SIZE):
                    L_sh[e] = rebind[Scalar[DTYPE]](solver[env, WS_M + e])
                # The dofs' rows are on the diagonal, each by its dof's lane.
                for d in range(lane, NV, WARP_SIZE):
                    var hd = ZERO
                    var q = _sh(qacc_sh, d)
                    var Dl = _sh(dD_sh, d)
                    if Dl > ZERO and q + _sh(daref_sh, d) < ZERO:
                        hd += Dl
                    var Dh = _sh(dD_sh, NV + d)
                    if Dh > ZERO and _sh(daref_sh, NV + d) - q < ZERO:
                        hd += Dh
                    var Df = _sh(dD_sh, 2 * NV + d)
                    if Df > ZERO:
                        var xf = q + _sh(daref_sh, 2 * NV + d)
                        if scalar_row_state[DTYPE](
                            SROW_FRICTION, xf, Scalar[DTYPE](1) / Df,
                            _sh(dfl_sh, d),
                        ) == SROW_QUADRATIC:
                            hd += Df
                    if attempt == 1:
                        hd += Scalar[DTYPE](1e-6)
                    if hd != ZERO:
                        var ed = _tri(d, d)
                        L_sh[ed] = _sh(L_sh, ed) + hd
                _wsync()
                # The contacts, a GROUP at a time: consecutive contacts on the
                # same support (the contacts of one foot on the floor). The
                # warp takes the group's pairs of dofs `(a, b)`, `b <= a`, one
                # each lane and round, and a lane sums its pair over the
                # group's contacts: `J_a . C J_b`, `C` the curvature of the
                # contact's active rows on its frame (five coefficients, from
                # `D`, `mu` and the rows' bits).
                var cg = 0
                while cg < nc:
                    var nd = Int(_sh(cinfo_sh, cg)) & 255
                    var gact = (Int(_sh(cinfo_sh, cg)) >> 20) & 15
                    var cend = cg + 1
                    while cend < nc:
                        var info_n = Int(_sh(cinfo_sh, cend))
                        if ((info_n >> 16) & 1) == 0:
                            break
                        gact |= (info_n >> 20) & 15
                        cend += 1
                    var npairs = nd * (nd + 1) // 2
                    if npairs > 0 and gact != 0:
                        var dbase = WS_DOF + cg * NV
                        for pr in range(lane, npairs, WARP_SIZE):
                            # pair `pr` is `(a, b)`: `pr = a (a + 1) / 2 + b`
                            var a = Int(
                                (
                                    sqrt(Scalar[DType.float32](8 * pr + 1))
                                    - Scalar[DType.float32](1)
                                ) * Scalar[DType.float32](0.5)
                                + Scalar[DType.float32](1e-3)
                            )
                            var b = pr - a * (a + 1) // 2
                            var h = ZERO
                            for cc in range(cg, cend):
                                var am = (Int(_sh(cinfo_sh, cc)) >> 20) & 15
                                if am == 0:
                                    continue
                                var D = _sh(cD_sh, cc)
                                var mu = _sh(cmu_sh, cc)
                                var e0 = Scalar[DTYPE](am & 1)
                                var e1 = Scalar[DTYPE]((am >> 1) & 1)
                                var e2 = Scalar[DTYPE]((am >> 2) & 1)
                                var e3 = Scalar[DTYPE]((am >> 3) & 1)
                                var muD = mu * D
                                var C0 = D * (e0 + e1 + e2 + e3)
                                var C1 = muD * (e0 - e1)
                                var C2 = mu * muD * (e0 + e1)
                                var C3 = muD * (e2 - e3)
                                var C4 = mu * muD * (e2 + e3)
                                var jb = cc * 3 * NV
                                var jn_b = rebind[Scalar[DTYPE]](solver[env, jb + b])
                                var j1_b = rebind[Scalar[DTYPE]](
                                    solver[env, jb + NV + b]
                                )
                                var j2_b = rebind[Scalar[DTYPE]](
                                    solver[env, jb + 2 * NV + b]
                                )
                                h += (
                                    rebind[Scalar[DTYPE]](solver[env, jb + a])
                                    * (C0 * jn_b + C1 * j1_b + C3 * j2_b)
                                    + rebind[Scalar[DTYPE]](
                                        solver[env, jb + NV + a]
                                    ) * (C1 * jn_b + C2 * j1_b)
                                    + rebind[Scalar[DTYPE]](
                                        solver[env, jb + 2 * NV + a]
                                    ) * (C3 * jn_b + C4 * j2_b)
                                )
                            var da = Int(
                                rebind[Scalar[DTYPE]](solver[env, dbase + a])
                            )
                            var db = Int(
                                rebind[Scalar[DTYPE]](solver[env, dbase + b])
                            )
                            var eh = _tri(da, db)
                            L_sh[eh] = _sh(L_sh, eh) + h
                        _wsync()
                    cg = cend
                comptime if WARP_PROFILE:
                    _tick[DTYPE, BATCH, SOLVER_WS](solver, env, lane, WS_PROF + 2, t_prev)
                # Left-looking Cholesky in place. Column `k` is rows `k .. NV-1`
                # and the warp takes them in ONE sweep: lane `l` has row
                # `k + l` (lane 0 the pivot), so every lane's dot product is `k`
                # long. Rows owned by a fixed lane (`l`, `l + 32`) made a
                # second sweep for the rows past 32, at the price of a first.
                # While the column is longer than a warp (`k < NV - 32`) a
                # lane has a second row, `k + 32 + l`. The diagonal holds the
                # pivot's reciprocal.
                # The columns and their dot products are unrolled at compile
                # time: straight-line loads at fixed offsets from a row's
                # start, no loop counter. A world's solve is a serial chain of
                # instructions on one warp, and the factor was 40 % of an
                # iteration's.
                var fail = False
                var lane_f = lane + Int(rebind[UInt32](zero_sh[0]))
                comptime for k in range(NV):
                    comptime rk = k * (k + 1) // 2
                    var i0 = k + lane_f
                    var ri0 = i0 * (i0 + 1) // 2
                    var v0 = ZERO
                    if i0 < NV:
                        v0 = _sh(L_sh, ri0 + k)
                        comptime for j in range(k):
                            v0 -= _sh(L_sh, ri0 + j) * _sh(L_sh, rk + j)
                    var diag = warp.shuffle_idx(v0, 0)
                    if diag < Scalar[DTYPE](_W_CHOL_MINVAL):
                        fail = True
                        diag = Scalar[DTYPE](_W_CHOL_MINVAL)
                    var inv = Scalar[DTYPE](1) / sqrt(diag)
                    if i0 < NV:
                        if lane_f == 0:
                            L_sh[ri0 + k] = inv  # the solve multiplies
                        else:
                            L_sh[ri0 + k] = v0 * inv
                    comptime if k + WARP_SIZE < NV:
                        var i1 = i0 + WARP_SIZE
                        if i1 < NV:
                            var ri1 = i1 * (i1 + 1) // 2
                            var v1 = _sh(L_sh, ri1 + k)
                            comptime for j in range(k):
                                v1 -= _sh(L_sh, ri1 + j) * _sh(L_sh, rk + j)
                            L_sh[ri1 + k] = v1 * inv
                    _wsync()
                comptime if WARP_PROFILE:
                    _tick[DTYPE, BATCH, SOLVER_WS](solver, env, lane, WS_PROF + 3, t_prev)
                if not fail:
                    break

            # ── p = -H^-1 grad. Lane `r` carries row `r` (the first 32 rows);
            # each step one shuffle hands the pivot row's value to the warp.
            # The rows past 32 (three on a 35-dof robot) are solved on every
            # lane alike, from one warp sum each: carried as a second row
            # of a lane they would add a row's work to each of the 70 steps.
            # Unrolled at compile time; a lane out of a step's range reads a
            # valid word and keeps its value ──────────────────────────────────
            comptime NM = NV if NV < WARP_SIZE else WARP_SIZE
            comptime NT = NV - NM
            # a lane past the last row (a model of fewer than 32 dofs)
            # computes row 0 again and stores nothing
            var lane_s = lane + Int(rebind[UInt32](zero_sh[0]))
            var row = lane_s if lane_s < NM else 0
            var tl = row * (row + 1) // 2
            var y = -_sh(grad_sh, row)
            # forward: L y = -grad
            comptime for k in range(NM):
                var yk = warp.shuffle_idx(y, UInt32(k)) * _sh(
                    L_sh, k * (k + 1) // 2 + k
                )
                var lf = _sh(L_sh, tl + (k if row > k else row))
                var y_upd = y - lf * yk
                y = yk if row == k else (y_upd if row > k else y)
            var yt = Array[Scalar[DTYPE], NT if NT > 0 else 1](fill=ZERO)
            comptime for t in range(NT):
                comptime rt = (NM + t) * (NM + t + 1) // 2
                var part = ZERO
                if lane < NM:
                    part = _sh(L_sh, rt + row) * y
                var acc_t = -_sh(grad_sh, NM + t) - _wsum(part)
                comptime for u in range(t):
                    acc_t -= _sh(L_sh, rt + NM + u) * yt[u]
                yt[t] = acc_t * _sh(L_sh, rt + NM + t)
            # backward: L' p = y, the tail rows first
            comptime for tt in range(NT):
                comptime t = NT - 1 - tt
                var x_t = yt[t]
                comptime for u in range(t + 1, NT):
                    x_t -= _sh(
                        L_sh, (NM + u) * (NM + u + 1) // 2 + NM + t
                    ) * yt[u]
                yt[t] = x_t * _sh(L_sh, (NM + t) * (NM + t + 1) // 2 + NM + t)
            comptime for t in range(NT):
                y -= _sh(L_sh, (NM + t) * (NM + t + 1) // 2 + row) * yt[t]
            comptime for kk in range(NM):
                comptime k = NM - 1 - kk
                var xk = warp.shuffle_idx(y, UInt32(k)) * _sh(
                    L_sh, k * (k + 1) // 2 + k
                )
                var lb = _sh(L_sh, k * (k + 1) // 2 + (row if row < k else k))
                var x_upd = y - lb * xk
                y = xk if row == k else (x_upd if row < k else y)
            if lane < NM:
                p_sh[lane] = y
            comptime if NT > 0:
                if lane == 0:
                    comptime for t in range(NT):
                        p_sh[NM + t] = yt[t]
            _wsync()

            comptime if WARP_PROFILE:
                _tick[DTYPE, BATCH, SOLVER_WS](solver, env, lane, WS_PROF + 4, t_prev)
            # ── M p, J p, and the line search's scalars ────────────────────
            _warp_matvec[DTYPE, NV, BATCH](env, lane, M, p_sh, Mp_sh)
            _warp_con_dot[DTYPE, NV, MC, BATCH, SOLVER_WS, WS_AREF, False](
                env, lane, nc, solver, cinfo_sh, p_sh, cjv_sh
            )
            var a_gp = ZERO
            var a_pmp = ZERO
            var a_gb = ZERO
            var a_pp = ZERO
            for d in range(lane, NV, WARP_SIZE):
                var pd = _sh(p_sh, d)
                a_gp += _sh(grad_sh, d) * pd
                a_pmp += _sh(Mp_sh, d) * pd
                a_gb += _sh(r_sh, d) * pd
                a_pp += pd * pd
            var decr = -HALF * scale * _wsum(a_gp)
            if decr < ZERO:
                decr = ZERO
            # MuJoCo 3.12's decrement stop: no step, the solve is done.
            if decr < tol_rt and (iter_n > 0 or grad_below_tol):
                break
            var gauss_a = _wsum(a_pmp)
            var gauss_b = _wsum(a_gb)
            var snorm = sqrt(_wsum(a_pp))
            var gtol_b = tol_rt * lstol_rt * snorm / scale
            var ls_budget = lsiter_rt

            # ── `PrimalSearch` (engine_solver.c:1692), the blocked kernel's
            # driver; a row evaluation is one sweep of the warp ───────────────
            @always_inline
            def _peval(
                a: Scalar[DTYPE],
                mut c_o: Scalar[DTYPE],
                mut d0_o: Scalar[DTYPE],
                mut d1_o: Scalar[DTYPE],
                mut it: Int,
            ) {imm}:
                var pc = Scalar[DTYPE](0)
                var pd0 = Scalar[DTYPE](0)
                var pd1 = Scalar[DTYPE](0)
                for cc in range(lane, nc, WARP_SIZE):
                    var nrow = (Int(_sh(cinfo_sh, cc)) >> 8) & 255
                    if nrow == 0:
                        continue
                    var jn = _sh(cjar_sh, 3 * cc)
                    var j1 = _sh(cjar_sh, 3 * cc + 1)
                    var j2 = _sh(cjar_sh, 3 * cc + 2)
                    var vn = _sh(cjv_sh, 3 * cc)
                    var v1 = _sh(cjv_sh, 3 * cc + 1)
                    var v2 = _sh(cjv_sh, 3 * cc + 2)
                    var D = _sh(cD_sh, cc)
                    var mu = _sh(cmu_sh, cc)
                    for k in range(nrow):
                        var x0 = _edge(k, jn, j1, j2, mu)
                        var v = _edge(k, vn, v1, v2, mu)
                        var x = x0 + a * v
                        if x < Scalar[DTYPE](0):
                            pc += Scalar[DTYPE](0.5) * D * x * x
                            pd0 += D * x * v
                            pd1 += D * v * v
                        if x0 < Scalar[DTYPE](0):
                            pc -= Scalar[DTYPE](0.5) * D * x0 * x0
                for d in range(lane, NV, WARP_SIZE):
                    var q = _sh(qacc_sh, d)
                    var pv = _sh(p_sh, d)
                    var Dl = _sh(dD_sh, d)
                    if Dl > Scalar[DTYPE](0):
                        var x0 = q + _sh(daref_sh, d)
                        var x = x0 + a * pv
                        if x < Scalar[DTYPE](0):
                            pc += Scalar[DTYPE](0.5) * Dl * x * x
                            pd0 += Dl * x * pv
                            pd1 += Dl * pv * pv
                        if x0 < Scalar[DTYPE](0):
                            pc -= Scalar[DTYPE](0.5) * Dl * x0 * x0
                    var Dh = _sh(dD_sh, NV + d)
                    if Dh > Scalar[DTYPE](0):
                        var x0 = _sh(daref_sh, NV + d) - q
                        var x = x0 - a * pv
                        if x < Scalar[DTYPE](0):
                            pc += Scalar[DTYPE](0.5) * Dh * x * x
                            pd0 -= Dh * x * pv
                            pd1 += Dh * pv * pv
                        if x0 < Scalar[DTYPE](0):
                            pc -= Scalar[DTYPE](0.5) * Dh * x0 * x0
                    var Df = _sh(dD_sh, 2 * NV + d)
                    if Df > Scalar[DTYPE](0):
                        var x0 = q + _sh(daref_sh, 2 * NV + d)
                        var x = x0 + a * pv
                        var R = Scalar[DTYPE](1) / Df
                        var fl = _sh(dfl_sh, d)
                        var st = scalar_row_state[DTYPE](SROW_FRICTION, x, R, fl)
                        var st0 = scalar_row_state[DTYPE](SROW_FRICTION, x0, R, fl)
                        pc += scalar_row_cost[DTYPE](
                            st, x, Df, R, fl
                        ) - scalar_row_cost[DTYPE](st0, x0, Df, R, fl)
                        pd0 -= scalar_row_force[DTYPE](st, x, Df, fl) * pv
                        if st == SROW_QUADRATIC:
                            pd1 += Df * pv * pv
                var sc = _wsum(pc)
                var sd0 = _wsum(pd0)
                var sd1 = _wsum(pd1)
                c_o = Scalar[DTYPE](0.5) * gauss_a * a * a + gauss_b * a + sc
                d0_o = gauss_a * a + gauss_b + sd0
                d1_o = gauss_a + sd1
                if d1_o <= Scalar[DTYPE](0):
                    d1_o = Scalar[DTYPE](_W_PRIMAL_MINVAL)
                it += 1

            comptime if WARP_PROFILE:
                _tick[DTYPE, BATCH, SOLVER_WS](solver, env, lane, WS_PROF + 5, t_prev)
            var lsiter_b = 0
            var p0_c = ZERO
            var p0_d0 = ZERO
            var p0_d1 = ZERO
            _peval(ZERO, p0_c, p0_d0, p0_d1, lsiter_b)
            gtol_b = ls_gtol_dtype_floor[DTYPE](gtol_b, p0_d0)
            var alpha = ZERO
            if snorm >= Scalar[DTYPE](_W_PRIMAL_MINVAL):
                var p1_a = -p0_d0 / p0_d1
                var p1_c = ZERO
                var p1_d0 = ZERO
                var p1_d1 = ZERO
                _peval(p1_a, p1_c, p1_d0, p1_d1, lsiter_b)
                var done_ls = False
                if abs(p1_d0) < gtol_b:
                    alpha = p1_a
                    done_ls = True
                var dir_b = Scalar[DTYPE](1) if p1_d0 < ZERO else Scalar[DTYPE](-1)
                var p2_a = ZERO
                var p2_c = p0_c
                var p2_d0 = p0_d0
                var p2_d1 = p0_d1
                if not done_ls:
                    while p1_d0 * dir_b <= -gtol_b and lsiter_b < ls_budget:
                        p2_a = p1_a
                        p2_c = p1_c
                        p2_d0 = p1_d0
                        p2_d1 = p1_d1
                        p1_a = p1_a - p1_d0 / p1_d1
                        _peval(p1_a, p1_c, p1_d0, p1_d1, lsiter_b)
                        if abs(p1_d0) < gtol_b:
                            alpha = p1_a
                            done_ls = True
                            break
                    if not done_ls and lsiter_b >= ls_budget:
                        alpha = p1_a
                        done_ls = True
                if not done_ls:
                    var n2_a = p1_a
                    var n2_c = p1_c
                    var n2_d0 = p1_d0
                    var n2_d1 = p1_d1
                    var n1_a = p1_a - p1_d0 / p1_d1
                    var n1_c = ZERO
                    var n1_d0 = ZERO
                    var n1_d1 = ZERO
                    _peval(n1_a, n1_c, n1_d0, n1_d1, lsiter_b)
                    var pm_a: Scalar[DTYPE]
                    var pm_c = ZERO
                    var pm_d0 = ZERO
                    var pm_d1 = ZERO
                    while lsiter_b < ls_budget:
                        pm_a = HALF * (p1_a + p2_a)
                        _peval(pm_a, pm_c, pm_d0, pm_d1, lsiter_b)
                        var best_a = ZERO
                        var best_c = ZERO
                        var has_best = False
                        if abs(n1_d0) < gtol_b:
                            best_a = n1_a
                            best_c = n1_c
                            has_best = True
                        if abs(n2_d0) < gtol_b and (
                            not has_best or n2_c < best_c
                        ):
                            best_a = n2_a
                            best_c = n2_c
                            has_best = True
                        if abs(pm_d0) < gtol_b and (
                            not has_best or pm_c < best_c
                        ):
                            best_a = pm_a
                            has_best = True
                        if has_best:
                            alpha = best_a
                            done_ls = True
                            break
                        var b1 = False
                        if p1_d0 < ZERO and n1_d0 < ZERO and p1_d0 < n1_d0:
                            p1_a = n1_a; p1_c = n1_c
                            p1_d0 = n1_d0; p1_d1 = n1_d1; b1 = True
                        elif p1_d0 > ZERO and n1_d0 > ZERO and p1_d0 > n1_d0:
                            p1_a = n1_a; p1_c = n1_c
                            p1_d0 = n1_d0; p1_d1 = n1_d1; b1 = True
                        if p1_d0 < ZERO and n2_d0 < ZERO and p1_d0 < n2_d0:
                            p1_a = n2_a; p1_c = n2_c
                            p1_d0 = n2_d0; p1_d1 = n2_d1; b1 = True
                        elif p1_d0 > ZERO and n2_d0 > ZERO and p1_d0 > n2_d0:
                            p1_a = n2_a; p1_c = n2_c
                            p1_d0 = n2_d0; p1_d1 = n2_d1; b1 = True
                        if p1_d0 < ZERO and pm_d0 < ZERO and p1_d0 < pm_d0:
                            p1_a = pm_a; p1_c = pm_c
                            p1_d0 = pm_d0; p1_d1 = pm_d1; b1 = True
                        elif p1_d0 > ZERO and pm_d0 > ZERO and p1_d0 > pm_d0:
                            p1_a = pm_a; p1_c = pm_c
                            p1_d0 = pm_d0; p1_d1 = pm_d1; b1 = True
                        var b2 = False
                        if p2_d0 < ZERO and n1_d0 < ZERO and p2_d0 < n1_d0:
                            p2_a = n1_a; p2_c = n1_c
                            p2_d0 = n1_d0; p2_d1 = n1_d1; b2 = True
                        elif p2_d0 > ZERO and n1_d0 > ZERO and p2_d0 > n1_d0:
                            p2_a = n1_a; p2_c = n1_c
                            p2_d0 = n1_d0; p2_d1 = n1_d1; b2 = True
                        if p2_d0 < ZERO and n2_d0 < ZERO and p2_d0 < n2_d0:
                            p2_a = n2_a; p2_c = n2_c
                            p2_d0 = n2_d0; p2_d1 = n2_d1; b2 = True
                        elif p2_d0 > ZERO and n2_d0 > ZERO and p2_d0 > n2_d0:
                            p2_a = n2_a; p2_c = n2_c
                            p2_d0 = n2_d0; p2_d1 = n2_d1; b2 = True
                        if p2_d0 < ZERO and pm_d0 < ZERO and p2_d0 < pm_d0:
                            p2_a = pm_a; p2_c = pm_c
                            p2_d0 = pm_d0; p2_d1 = pm_d1; b2 = True
                        elif p2_d0 > ZERO and pm_d0 > ZERO and p2_d0 > pm_d0:
                            p2_a = pm_a; p2_c = pm_c
                            p2_d0 = pm_d0; p2_d1 = pm_d1; b2 = True
                        if b1:
                            n1_a = p1_a - p1_d0 / p1_d1
                            _peval(n1_a, n1_c, n1_d0, n1_d1, lsiter_b)
                        if b2:
                            n2_a = p2_a - p2_d0 / p2_d1
                            _peval(n2_a, n2_c, n2_d0, n2_d1, lsiter_b)
                        if not b1 and not b2:
                            alpha = pm_a
                            done_ls = True
                            break
                if not done_ls:
                    if p1_c <= p2_c and p1_c < ZERO:
                        alpha = p1_a
                    elif p2_c <= p1_c and p2_c < ZERO:
                        alpha = p2_a
            comptime if WARP_PROFILE:
                _tick[DTYPE, BATCH, SOLVER_WS](solver, env, lane, WS_PROF + 6, t_prev)
            ls_evals += lsiter_b
            if alpha == ZERO:
                break  # "no improvement: done"
            steps_taken += 1

            # ── the step: qacc, M qacc and the frame `jar` are linear in
            # alpha; the new cost with them ───────────────────────────────────
            var gc = ZERO
            for d in range(lane, NV, WARP_SIZE):
                var qa = _sh(qacc_sh, d) + alpha * _sh(p_sh, d)
                var r_d = _sh(r_sh, d) + alpha * _sh(Mp_sh, d)
                qacc_sh[d] = qa
                r_sh[d] = r_d
                gc += HALF * r_d * (
                    qa - rebind[Scalar[DTYPE]](qacc_constrained[env, d])
                )
            for c in range(lane, nc, WARP_SIZE):
                cjar_sh[3 * c] = _sh(cjar_sh, 3 * c) + alpha * _sh(cjv_sh, 3 * c)
                cjar_sh[3 * c + 1] = _sh(cjar_sh, 3 * c + 1) + alpha * _sh(
                    cjv_sh, 3 * c + 1
                )
                cjar_sh[3 * c + 2] = _sh(cjar_sh, 3 * c + 2) + alpha * _sh(
                    cjv_sh, 3 * c + 2
                )
            gc += _warp_rows_cost[DTYPE, NV, MC, False](
                lane, nc, ZERO, cjar_sh, cjv_sh, cD_sh, cmu_sh, cinfo_sh,
                dD_sh, daref_sh, dfl_sh, qacc_sh, p_sh,
            )
            var new_cost = _wsum(gc)
            var improvement = scale * (cost - new_cost)
            cost = new_cost
            var stop = improvement > ZERO and improvement < tol_rt
            if newton_stall_stop[DTYPE](improvement, stall_run):
                stop = True
            _wsync()
            comptime if WARP_PROFILE:
                _tick[DTYPE, BATCH, SOLVER_WS](solver, env, lane, WS_PROF + 7, t_prev)
            if stop:
                break

    # ── write back: qacc, the contacts' forces, the counters ────────────────
    for d in range(lane, NV, WARP_SIZE):
        qacc_constrained[env, d] = _sh(qacc_sh, d)
    for c in range(lane, nc, WARP_SIZE):
        var nrow = (Int(_sh(cinfo_sh, c)) >> 8) & 255
        var fn_c = ZERO
        var ft1_c = ZERO
        var ft2_c = ZERO
        var c_off = c * CONTACT_SIZE
        if nrow > 0 and has_rows:
            var jn = _sh(cjar_sh, 3 * c)
            var j1 = _sh(cjar_sh, 3 * c + 1)
            var j2 = _sh(cjar_sh, 3 * c + 2)
            var D = _sh(cD_sh, c)
            var mu = _sh(cmu_sh, c)
            var f0 = ZERO
            var f1 = ZERO
            var f2 = ZERO
            var f3 = ZERO
            var x0 = _edge(0, jn, j1, j2, mu)
            if x0 < ZERO:
                f0 = -D * x0
            if nrow > 1:
                var x1 = _edge(1, jn, j1, j2, mu)
                if x1 < ZERO:
                    f1 = -D * x1
            if nrow > 2:
                var x2 = _edge(2, jn, j1, j2, mu)
                if x2 < ZERO:
                    f2 = -D * x2
                var x3 = _edge(3, jn, j1, j2, mu)
                if x3 < ZERO:
                    f3 = -D * x3
            fn_c = f0 + f1 + f2 + f3
            var dim_c = Int(
                rebind[Scalar[DTYPE]](contacts[env, c_off + CONTACT_IDX_CONDIM])
            )
            if dim_c > 1:
                var safe_mu = mu
                if safe_mu < Scalar[DTYPE](1e-8):
                    safe_mu = Scalar[DTYPE](1e-8)
                ft1_c = (f0 - f1) * safe_mu
                ft2_c = (f2 - f3) * safe_mu
        contacts[env, c_off + CONTACT_IDX_FORCE_N] = fn_c
        contacts[env, c_off + CONTACT_IDX_FORCE_T1] = ft1_c
        contacts[env, c_off + CONTACT_IDX_FORCE_T2] = ft2_c
    if lane == 0:
        publish_solver_counters[DTYPE](
            smeta, env, steps_taken, ls_evals, nc, niter_rt
        )
        eq_force[env, 0] = ZERO
        smeta[env, META_IDX_EQ_FORCE_LIVE] = ZERO
