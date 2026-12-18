"""One warp per world: the Newton solve for legged robots (NVIDIA).

The blocked kernel (`newton_solve._newton_blocked_fields_kernel`) is a block of
64 threads a world with thread-0 passes and a block barrier between phases,
its rows dense `rows x nv` in global memory once the model has 30 dofs or
more. On the mjlab Unitree G1 (nv 35, 64 contacts) that is 3.9 ms a substep
at 4,096 worlds on an RTX 5090, most of it not arithmetic; this kernel takes
0.46 ms (1.85 ms a control step against 15.77). It is the other layout, the one NablaEngine's `k_post` uses
(`references/NablaEngine`, `g1_engine/step.py`):

- **one warp a world**: every phase runs across the 32 lanes, and the control
  flow is the same on every lane because each decision is taken on a value
  reduced over the warp;
- **a contact is three frame rows on its dof support** (normal, two tangents;
  the support is the dofs on exactly one of the two bodies' chains). The
  pyramid's rows `n +- mu t` are never stored: a row's `jar` is two of the
  three frame values (the tangents are kept times `mu`), and the Hessian
  takes a contact as three scaled rows. On the ELLIPTIC cone a contact of
  condim 4 has a fourth frame row, the spin about the normal; every row is
  kept times its own friction, where the cone is round, and the Hessian takes
  a contact as as many scaled rows as it has frame rows (`ell_round`);
- **a limit or dry-friction row is a slot of its dof**, held by the lane that
  owns the dof. Its Jacobian is `+-e_dof`, so it costs no product;
- the factor is the packed lower triangle in shared memory, a column a sweep
  of the warp, and it and the triangular solves are unrolled at compile time
  (`dynamics/warp_chol.mojo`): a world's solve is a serial chain of
  instructions on one warp, and a loop counter and an index computed at run
  time are on that chain;
- **a warp runs the union of its lanes' branches**: a loop that gives a lane
  rows `l` and `l + 32` makes the whole warp sweep twice for the three rows
  past 32 of a 35-dof robot. Work is dealt so that one sweep covers it (the
  factor's columns, the Hessian's pairs, `M v`).

What it solves is what the blocked kernel solves: the same rows from the same
formulas, MuJoCo's `PrimalSearch`, the same stopping rules. The sums are taken
in another order, so the two agree to rounding and not bit for bit.

Scope (`je_budget.newton_warp_route`): the pyramidal cone with `MAX_CONDIM ==
3`, the elliptic one with 3 or 4; no equality, tendon, noslip or `discrete`
rows, 6 to 64 dofs and at most 64 bodies. Everything else stays on the blocked kernel. The gate is
`tests/physics3d/test_newton_warp_fields.mojo`: this kernel against the
blocked one from the same state.

The global workspace is a prefix of `cscratch.solver`, laid out here and read
by nothing else, `NF` being the frame rows a contact (`MAX_CONDIM`):
`[c][NF][NV]` frame rows on the support, `[c][NV]` the support's dofs, `M`'s
packed lower triangle, `[c][NF]` the contacts' `aref`. Shared memory holds
what every iteration reads: the factor, five vectors, 10 words a contact (13
at condim 4), 7 a dof (6.8 KB on the G1, 9.6 KB with a box to carry). An SM runs as many worlds at once
as that footprint and the registers allow (12 on an RTX 5090, at 137 registers a
thread), and a launch lasts at least as long as its slowest world.
"""

from std.math import sqrt, pow, abs
from std.bit import pop_count, count_trailing_zeros
from std.collections import Array
from std.sys import get_defined_int, size_of
from std.sys.intrinsics import llvm_intrinsic
from max.gpu import thread_idx, block_idx, WARP_SIZE
from max.gpu.memory import AddressSpace
from layout import TileTensor, TensorLayout
from noeira.core.tiles import Tile, SharedTile, shared_tile
from ..types import ConeType, _lane_rows
from ..joint_types import (
    JNT_HINGE,
    JNT_SLIDE,
    JNT_FREE,
    JNT_BALL,
    joint_ndof,
)
from ..collision.contact_frame import contact_tangent_frame
from ..constraints.constraint_data import (
    solref_spring_damper,
    refsafe_timeconst,
)
from ..dynamics.warp_chol import (
    wsum as _wsum,
    wsync as _wsync,
    sh as _sh,
    warp_chol_factor,
    warp_chol_solve,
    warp_chol_solve_bcast,
    chol_bcast_route,
    chol_bcast_words,
    tri_word,
)
from ..gpu.warp_steps import (
    WARP_CHOL_BCAST,
    WARP_CON_ROWS,
    WARP_HESS_SCHED,
    WARP_LS_REGS,
)
from .hess_sched import (
    HESS_PASSES,
    hess_sched_rows,
    hess_sched_word,
    hess_set_count,
    hess_set_lo,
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
from .ell_round import (
    ell_round_cost,
    ell_round_dot,
    ell_round_force,
    ell_round_hess,
    ell_round_line,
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
    CONTACT_IDX_FORCE_TORSION,
    CONTACT_IDX_FORCE_ROLL1,
    CONTACT_IDX_FORCE_ROLL2,
    CONTACT_IDX_FRICTION,
    CONTACT_IDX_FRICTION_SPIN,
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
    META_IDX_NEWTON_ITER,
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
comptime _W_EXIT_DIAG: Bool = get_defined_int["NEWTON_EXIT_DIAG", 0]() != 0
"""Diagnostic: `META_IDX_NEWTON_ITER` is 100 times the reason the solve ended
(0 the cap, 1 the gradient, 2 the decrement, 3 no step, 4 the improvement, 5 the
float32 stall) plus the iterations."""
comptime _W_TOL_F64: Float64 = 1e-8
comptime _W_LS_ITER: Int = 50
comptime _W_LS_TOL: Float64 = 0.01
comptime _W_PRIMAL_MINVAL: Float64 = 1e-12
comptime _W_SCALE_MINVAL: Float64 = 1e-15
comptime _W_MINIMP: Float64 = 0.0001
comptime _W_MAXIMP: Float64 = 0.9999

# THE REGISTER CAP, BY CONSTRUCTION. The factor and the solve are unrolled
# into straight-line code whose indices depend on the lane alone: the row a
# lane has in column `k`, the word it reads in step `k` of the solve. Each is
# invariant in the Newton loop, so the compiler computes all of them before
# the loop and keeps them: 130 values, 255 registers a thread, and an SM then
# has room for 8 worlds, against 12 at the 163 registers of the opaque form
# (measured, RTX 5090: with 255 the unrolled factor was no faster at 4,096
# worlds, 645 us a launch against 627, a single world's factor 2.5 times
# faster; with 163 it is 535). The lane these phases compute with is the lane
# plus a zero READ FROM SHARED MEMORY after a warp sync, which nothing can
# move out of the loop; the indices are then computed where they are used.
# (Sync points inside the unrolled chains were tried first, on the idea that
# the assembler was hoisting loads: 255 registers still, and slower.) The
# loop's other phases do the same, for the shared addresses they would keep
# alive through the solve, where the live registers peak (163 to 136).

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

# THE HESSIAN FROM SCALED ROWS. A contact's curvature on its frame,
# `C = sum over its active pyramid rows of D r r^T`, has rank 3 at most, so
# three rows a contact carry it: with both rows of a tangent active,
# `D ((n + t)^2 + (n - t)^2) = 2 D n^2 + 2 D t^2`; with one, `D (n +- t)^2`
# (`t` is the stored tangent row, already times `mu`). The warp writes those
# rows once a contact, on the support, and a pair of dofs is then three
# products a contact from shared memory, in place of six loads from global
# memory and five coefficients a pair. They go where the frame forces were
# (`cjv_sh`: read by the gradient before, rewritten by `J p` after).
#
# Measured on the mjlab G1, RTX 5090, 4,096 worlds, us a launch, each change
# added to the one before: 516; the scaled rows 491; the gradient in one walk
# of the contacts for a lane's two dofs 480; a contact's rows from its own
# joints 477; every phase of an iteration on the opaque lane 465 (163
# registers to 136); `mu` inside the tangent rows 463.
#
# Room for more worlds an SM is worth little now: with unused shared memory
# added, 12, 11, 10 and 9 worlds an SM take 3.556, 3.579, 3.615 and 3.677 ms
# a control step. The driver gives registers in steps of four worlds (12 up to
# 168 registers, 16 from 128).


@always_inline
def _frame_cap(max_contacts: Int, nv: Int) -> Int:
    """Entries (of one word a frame row) of `cjar_sh` and `cjv_sh`: one a
    contact, and room for the scaled rows of one contact on the widest
    support."""
    return max_contacts if max_contacts >= nv else nv


@always_inline
def _mu_cap[MC: Int, CONE_TYPE: Int]() -> Int:
    """Words of the contacts' `mu` in shared memory: the pyramid needs none."""
    return MC if CONE_TYPE == ConeType.ELLIPTIC else 1


def newton_warp_profile_base[
    NV: Int, MAX_CONTACTS: Int, MAX_CONDIM: Int = 3
]() -> Int:
    """Where the profile's words start in a world's solver workspace."""
    return (
        (MAX_CONDIM + 1) * MAX_CONTACTS * NV
        + NV * (NV + 1) // 2
        + MAX_CONDIM * MAX_CONTACTS
    )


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
def _tri(i: Int, j: Int) -> Int:
    """Entry `[i, j]`, `j <= i`, of a packed lower triangle."""
    return i * (i + 1) // 2 + j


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
) -> Scalar[DTYPE]:
    """Pyramid row `k` of a contact from its three frame values, the tangents'
    already times `mu`: `n + t1`, `n - t1`, `n + t2`, `n - t2`."""
    if k == 0:
        return vn + v1
    if k == 1:
        return vn - v1
    if k == 2:
        return vn + v2
    return vn - v2


@always_inline
def _warp_matvec[
    DTYPE: DType, NV: Int, BATCH: Int, PACKED: Bool = False
](
    env: Int,
    lane: Int,
    M: Tile[DTYPE, BATCH, NV * NV],
    v_sh: SharedTile[DTYPE, NV],
    out_sh: SharedTile[DTYPE, NV],
):
    """`out = M v` from the dense `M` in global memory (its rows are
    contiguous there), or from its packed lower triangle (`warp_crba`). A lane
    computes rows `lane` and `lane + 32` in ONE sweep over the columns: a
    second sweep for the few rows past 32 would cost the whole warp a
    sweep."""
    var has0 = lane < NV
    var has1 = lane + WARP_SIZE < NV
    comptime if PACKED:
        var i0 = lane if has0 else 0
        var i1 = lane + WARP_SIZE if has1 else 0
        var s0 = Scalar[DTYPE](0)
        var s1 = Scalar[DTYPE](0)
        for j in range(NV):
            var vj = _sh(v_sh, j)
            s0 += rebind[Scalar[DTYPE]](M[env, tri_word(i0, j)]) * vj
            comptime if NV > WARP_SIZE:
                s1 += rebind[Scalar[DTYPE]](M[env, tri_word(i1, j)]) * vj
        if has0:
            out_sh[lane] = s0
        if has1:
            out_sh[lane + WARP_SIZE] = s1
        return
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
    NF: Int = 3,
](
    env: Int,
    lane: Int,
    nc: Int,
    solver: Tile[DTYPE, BATCH, SOLVER_WS],
    cinfo_sh: SharedTile[DType.uint32, MC],
    v_sh: SharedTile[DTYPE, NV],
    out_sh: SharedTile[DTYPE, NF * _frame_cap(MC, NV)],
):
    """`J v` for the `NF` frame rows of every contact, into
    `out[NF c + 0..]`; with `AREF`, plus the contact's `aref` (that is `jar`
    at `v`). A lane computes the contacts it owns."""
    comptime WS_DOF = NF * MC * NV
    for c in range(lane, nc, WARP_SIZE):
        var nd = Int(_sh(cinfo_sh, c)) & 255
        var a0 = Scalar[DTYPE](0)
        var a1 = Scalar[DTYPE](0)
        var a2 = Scalar[DTYPE](0)
        var a3 = Scalar[DTYPE](0)
        var jb = c * NF * NV
        for k in range(nd):
            var d = Int(rebind[Scalar[DTYPE]](solver[env, WS_DOF + c * NV + k]))
            var vd = _sh(v_sh, d)
            a0 += rebind[Scalar[DTYPE]](solver[env, jb + k]) * vd
            a1 += rebind[Scalar[DTYPE]](solver[env, jb + NV + k]) * vd
            a2 += rebind[Scalar[DTYPE]](solver[env, jb + 2 * NV + k]) * vd
            comptime if NF > 3:
                a3 += rebind[Scalar[DTYPE]](solver[env, jb + 3 * NV + k]) * vd
        comptime if AREF:
            a0 += rebind[Scalar[DTYPE]](solver[env, WS_AREF + NF * c])
            a1 += rebind[Scalar[DTYPE]](solver[env, WS_AREF + NF * c + 1])
            a2 += rebind[Scalar[DTYPE]](solver[env, WS_AREF + NF * c + 2])
            comptime if NF > 3:
                a3 += rebind[Scalar[DTYPE]](solver[env, WS_AREF + NF * c + 3])
        out_sh[NF * c] = a0
        out_sh[NF * c + 1] = a1
        out_sh[NF * c + 2] = a2
        comptime if NF > 3:
            out_sh[NF * c + 3] = a3


@always_inline
def _warp_rows_cost[
    DTYPE: DType,
    NV: Int,
    MC: Int,
    STEP: Bool,
    CONE_TYPE: Int = ConeType.PYRAMIDAL,
    NF: Int = 3,
](
    lane: Int,
    nc: Int,
    alpha: Scalar[DTYPE],
    cjar_sh: SharedTile[DTYPE, NF * _frame_cap(MC, NV)],
    cjv_sh: SharedTile[DTYPE, NF * _frame_cap(MC, NV)],
    cD_sh: SharedTile[DTYPE, MC],
    cmu_sh: SharedTile[DTYPE, _mu_cap[MC, CONE_TYPE]()],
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
        var jn = _sh(cjar_sh, NF * c)
        var j1 = _sh(cjar_sh, NF * c + 1)
        var j2 = _sh(cjar_sh, NF * c + 2)
        comptime if STEP:
            jn += alpha * _sh(cjv_sh, NF * c)
            j1 += alpha * _sh(cjv_sh, NF * c + 1)
            j2 += alpha * _sh(cjv_sh, NF * c + 2)
        var D = _sh(cD_sh, c)
        comptime if CONE_TYPE == ConeType.ELLIPTIC:
            var j3 = Scalar[DTYPE](0)
            comptime if NF > 3:
                j3 = _sh(cjar_sh, NF * c + 3)
                comptime if STEP:
                    j3 += alpha * _sh(cjv_sh, NF * c + 3)
            acc += ell_round_cost[DTYPE, NF - 1](
                jn, j1, j2, j3, _sh(cmu_sh, c), D
            )
        else:
            for k in range(nrow):
                var x = _edge(k, jn, j1, j2)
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


@always_inline
def _warp_dof_rows_force[
    DTYPE: DType, NV: Int
](
    d: Int,
    qacc_sh: SharedTile[DTYPE, NV],
    dD_sh: SharedTile[DTYPE, 3 * NV],
    daref_sh: SharedTile[DTYPE, 3 * NV],
    dfl_sh: SharedTile[DTYPE, NV],
) -> Scalar[DTYPE]:
    """`J^T f` of dof `d`'s own rows at the current point: its two limits and
    its dry friction (their Jacobians are `+-e_d`)."""
    var acc = Scalar[DTYPE](0)
    var q = _sh(qacc_sh, d)
    var Dl = _sh(dD_sh, d)
    if Dl > Scalar[DTYPE](0):
        var xl = q + _sh(daref_sh, d)
        if xl < Scalar[DTYPE](0):
            acc -= Dl * xl
    var Dh = _sh(dD_sh, NV + d)
    if Dh > Scalar[DTYPE](0):
        var xh = _sh(daref_sh, NV + d) - q
        if xh < Scalar[DTYPE](0):
            acc += Dh * xh
    var Df = _sh(dD_sh, 2 * NV + d)
    if Df > Scalar[DTYPE](0):
        var xf = q + _sh(daref_sh, 2 * NV + d)
        var fl = _sh(dfl_sh, d)
        var stf = scalar_row_state[DTYPE](
            SROW_FRICTION, xf, Scalar[DTYPE](1) / Df, fl
        )
        acc += scalar_row_force[DTYPE](stf, xf, Df, fl)
    return acc


@always_inline
def _contact_scales[
    DTYPE: DType, MC: Int, BATCH: Int, IS_ELL: Bool, MAX_CONDIM: Int
](
    contacts: Tile[DTYPE, BATCH, MC * CONTACT_SIZE],
    env: Int,
    c_off: Int,
    impratio: Scalar[DTYPE],
    mut condim: Int,
    mut mu_c: Scalar[DTYPE],
    mut mu_row: Scalar[DTYPE],
    mut s_n: Scalar[DTYPE],
    mut mu_spin: Scalar[DTYPE],
):
    """What a contact's frame rows are multiplied by: the normal's `s_n` (1 on
    the pyramidal cone), the tangents' `mu_row`, the spin's `mu_spin`; and its
    condim and floored friction."""
    comptime ZERO = Scalar[DTYPE](0)
    # The tangent rows are stored times `mu` (zero for a frictionless
    # contact): the pyramid's rows are then `n +- t`, and `mu` is
    # read nowhere else before the forces are written back.
    condim = Int(
        rebind[Scalar[DTYPE]](contacts[env, c_off + CONTACT_IDX_CONDIM])
    )
    if condim < 1:
        condim = 3
    if condim > MAX_CONDIM:
        condim = MAX_CONDIM
    mu_c = rebind[Scalar[DTYPE]](
        contacts[env, c_off + CONTACT_IDX_FRICTION]
    )
    if mu_c < Scalar[DTYPE](MJ_MINMU):
        mu_c = Scalar[DTYPE](MJ_MINMU)
    mu_row = mu_c if condim > 1 else ZERO
    # THE ELLIPTIC ROWS ARE MuJoCo's `U` (`ell_round`): the normal
    # times the regularized `mu`, a tangential row times its friction.
    mu_spin = ZERO
    s_n = Scalar[DTYPE](1)
    comptime if IS_ELL:
        if condim > 1:
            s_n = mu_c / sqrt(impratio)
        if condim > 3:
            mu_spin = rebind[Scalar[DTYPE]](
                contacts[env, c_off + CONTACT_IDX_FRICTION_SPIN]
            )
            if mu_spin < ZERO:
                mu_spin = ZERO


@always_inline
def _contact_params[
    DTYPE: DType, MC: Int, BATCH: Int, NBODY: Int, NBW: Int, IS_ELL: Bool
](
    contacts: Tile[DTYPE, BATCH, MC * CONTACT_SIZE],
    body_invweight0: Tile[DTYPE, NBW, 2],
    env: Int,
    c: Int,
    bw_row0: Int,
    impratio: Scalar[DTYPE],
    dt_m: Scalar[DTYPE],
    condim: Int,
    mu_c: Scalar[DTYPE],
    s_n: Scalar[DTYPE],
    mut nrow: Int,
    mut D_c: Scalar[DTYPE],
    mut stiff: Scalar[DTYPE],
    mut damp: Scalar[DTYPE],
):
    """An active contact's rows but for their Jacobian: how many, their
    curvature `D`, and the two parts of `aref = damp * (J qvel) - stiff` (the
    second on the normal alone)."""
    comptime ZERO = Scalar[DTYPE](0)
    var c_off = c * CONTACT_SIZE
    var dist = rebind[Scalar[DTYPE]](contacts[env, c_off + CONTACT_IDX_DIST])
    var includemargin = rebind[Scalar[DTYPE]](
        contacts[env, c_off + CONTACT_IDX_INCLUDEMARGIN]
    )
    var spec = includemargin >= Scalar[DTYPE](CONTACT_SPEC_MARGIN_TEST)
    if spec:
        includemargin = ZERO
    var act_dist = _contact_act_dist[DTYPE, MC, BATCH](contacts, env, c)
    var body_a = Int(
        rebind[Scalar[DTYPE]](contacts[env, c_off + CONTACT_IDX_BODY_A])
    )
    var body_b = Int(
        rebind[Scalar[DTYPE]](contacts[env, c_off + CONTACT_IDX_BODY_B])
    )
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
    if condim == 1:
        nrow = 1
        D_c = Scalar[DTYPE](1) / R_n
    elif IS_ELL:
        # `D_n / mu^2`, and `D_t / fr_t^2` of every tangential row
        nrow = condim
        var R_t = R_n / impratio
        if R_t < Scalar[DTYPE](1e-14):
            R_t = Scalar[DTYPE](1e-14)
        D_c = Scalar[DTYPE](1) / (R_t * mu_c * mu_c)
    else:
        nrow = 2 * (condim - 1)
        D_c = Scalar[DTYPE](1) / R_edge
    stiff = kb[0] * imp * pen
    comptime if IS_ELL:
        stiff *= s_n
    damp = kb[1]


@always_inline
def _contact_dof_row[
    DTYPE: DType, IS_ELL: Bool, NF: Int
](
    # the dof's `cdof`: its axis, and its velocity at the root's centre of mass
    ax: Scalar[DTYPE], ay: Scalar[DTYPE], az: Scalar[DTYPE],
    c3: Scalar[DTYPE], c4: Scalar[DTYPE], c5: Scalar[DTYPE],
    # the contact point from that centre
    rx: Scalar[DTYPE], ry: Scalar[DTYPE], rz: Scalar[DTYPE],
    # the contact's normal and tangents
    nx: Scalar[DTYPE], ny: Scalar[DTYPE], nz: Scalar[DTYPE],
    t0: Scalar[DTYPE], t1: Scalar[DTYPE], t2: Scalar[DTYPE],
    t3: Scalar[DTYPE], t4: Scalar[DTYPE], t5: Scalar[DTYPE],
    # +1 on the first body's chain, -1 on the second's; `_contact_scales`
    sgn: Scalar[DTYPE],
    s_n: Scalar[DTYPE],
    mu_row: Scalar[DTYPE],
    mu_spin: Scalar[DTYPE],
    mut jn: Scalar[DTYPE],
    mut j1: Scalar[DTYPE],
    mut j2: Scalar[DTYPE],
    mut j3: Scalar[DTYPE],
):
    """One dof's word of a contact's frame rows."""
    var lx = c3 + (ay * rz - az * ry)
    var ly = c4 + (az * rx - ax * rz)
    var lz = c5 + (ax * ry - ay * rx)
    jn = sgn * (lx * nx + ly * ny + lz * nz)
    j1 = mu_row * sgn * (lx * t0 + ly * t1 + lz * t2)
    j2 = mu_row * sgn * (lx * t3 + ly * t4 + lz * t5)
    comptime if IS_ELL:
        jn *= s_n
    comptime if NF > 3:
        # the spin about the normal: the angular row
        j3 = mu_spin * sgn * (ax * nx + ay * ny + az * nz)


@always_inline
def _contact_chained[
    DTYPE: DType, MC: Int, BATCH: Int
](
    contacts: Tile[DTYPE, BATCH, MC * CONTACT_SIZE], env: Int, c: Int, nrow: Int
) -> Int:
    """1 when contact `c` is between the same two bodies as the contact before
    it, both with rows: the same support, dof for dof, and the Hessian takes
    them together."""
    if c > 0 and nrow > 0:
        var c_off = c * CONTACT_SIZE
        var p_off = (c - 1) * CONTACT_SIZE
        if (
            contacts[env, p_off + CONTACT_IDX_BODY_A]
            == contacts[env, c_off + CONTACT_IDX_BODY_A]
            and contacts[env, p_off + CONTACT_IDX_BODY_B]
            == contacts[env, c_off + CONTACT_IDX_BODY_B]
            and _contact_act_dist[DTYPE, MC, BATCH](contacts, env, c - 1)
            < Scalar[DTYPE](0)
        ):
            return 1
    return 0


struct _LineRows[DTYPE: DType, NV: Int, NF: Int](Movable):
    """THE LINE SEARCH'S ROWS IN REGISTERS (`WARP_LS_REGS`): a lane's first
    contact and its dofs' limits and dry friction, as `row at 0 + alpha * its
    slope`. An evaluation then reads nothing for them, and the cost at
    `alpha = 0`, which every evaluation takes off, is summed once. A row that
    does not exist is one that is never violated."""

    comptime SLOTS = (Self.NV + WARP_SIZE - 1) // WARP_SIZE
    comptime V4 = SIMD[Self.DTYPE, 4]
    comptime V2 = SIMD[Self.DTYPE, 2]

    # Does this lane have a contact with rows?
    var on: Bool
    var D: Scalar[Self.DTYPE]
    # Pyramidal: the four edges. Elliptic: the frame rows, and `mu`.
    var x0: Self.V4
    var v: Self.V4
    var mu: Scalar[Self.DTYPE]
    # A dof: its lower and upper limit; its dry friction.
    var lx: Array[Self.V2, Self.SLOTS]
    var lD: Array[Self.V2, Self.SLOTS]
    var pv: Array[Scalar[Self.DTYPE], Self.SLOTS]
    var fx: Array[Scalar[Self.DTYPE], Self.SLOTS]
    var fD: Array[Scalar[Self.DTYPE], Self.SLOTS]
    var fl: Array[Scalar[Self.DTYPE], Self.SLOTS]
    # The pyramid's, the limits' and the friction's cost at 0.
    var base: Scalar[Self.DTYPE]

    @always_inline
    def __init__(out self, lane: Int, nc: Int):
        comptime Z = Scalar[Self.DTYPE](0)
        self.on = lane < nc
        self.D = Z
        self.x0 = Self.V4(0)
        self.v = Self.V4(0)
        self.mu = Z
        self.lx = Array[Self.V2, Self.SLOTS](fill=Self.V2(0))
        self.lD = Array[Self.V2, Self.SLOTS](fill=Self.V2(0))
        self.pv = Array[Scalar[Self.DTYPE], Self.SLOTS](fill=Z)
        self.fx = Array[Scalar[Self.DTYPE], Self.SLOTS](fill=Z)
        self.fD = Array[Scalar[Self.DTYPE], Self.SLOTS](fill=Z)
        self.fl = Array[Scalar[Self.DTYPE], Self.SLOTS](fill=Z)
        self.base = Z

    @always_inline
    def load[
        MC: Int, CONE_TYPE: Int
    ](
        mut self,
        lane: Int,
        cjar_sh: SharedTile[Self.DTYPE, Self.NF * _frame_cap(MC, Self.NV)],
        cjv_sh: SharedTile[Self.DTYPE, Self.NF * _frame_cap(MC, Self.NV)],
        cD_sh: SharedTile[Self.DTYPE, MC],
        cmu_sh: SharedTile[Self.DTYPE, _mu_cap[MC, CONE_TYPE]()],
        cinfo_sh: SharedTile[DType.uint32, MC],
        dD_sh: SharedTile[Self.DTYPE, 3 * Self.NV],
        daref_sh: SharedTile[Self.DTYPE, 3 * Self.NV],
        dfl_sh: SharedTile[Self.DTYPE, Self.NV],
        qacc_sh: SharedTile[Self.DTYPE, Self.NV],
        p_sh: SharedTile[Self.DTYPE, Self.NV],
    ):
        comptime HALF = Scalar[Self.DTYPE](0.5)
        if self.on:
            var nrow = (Int(_sh(cinfo_sh, lane)) >> 8) & 255
            self.on = nrow > 0
            if self.on:
                self.D = _sh(cD_sh, lane)
                comptime for f in range(Self.NF):
                    self.x0[f] = _sh(cjar_sh, Self.NF * lane + f)
                    self.v[f] = _sh(cjv_sh, Self.NF * lane + f)
                comptime if CONE_TYPE == ConeType.ELLIPTIC:
                    self.mu = _sh(cmu_sh, lane)
                else:
                    var x = self.x0
                    var v = self.v
                    comptime for k in range(4):
                        # a row past the contact's: 0, with no slope
                        var has = k < nrow
                        self.x0[k] = _edge(
                            k, x[0], x[1], x[2]
                        ) if has else Scalar[Self.DTYPE](0)
                        self.v[k] = _edge(
                            k, v[0], v[1], v[2]
                        ) if has else Scalar[Self.DTYPE](0)
                        if self.x0[k] < Scalar[Self.DTYPE](0):
                            self.base += HALF * self.D * self.x0[k] * self.x0[k]
        comptime for s in range(Self.SLOTS):
            var d = lane + s * WARP_SIZE
            if d < Self.NV:
                var q = _sh(qacc_sh, d)
                self.pv[s] = _sh(p_sh, d)
                self.lD[s] = Self.V2(
                    _sh(dD_sh, d), _sh(dD_sh, Self.NV + d)
                )
                self.lx[s] = Self.V2(
                    q + _sh(daref_sh, d), _sh(daref_sh, Self.NV + d) - q
                )
                comptime for k in range(2):
                    if self.lx[s][k] < Scalar[Self.DTYPE](0):
                        self.base += (
                            HALF * self.lD[s][k] * self.lx[s][k] * self.lx[s][k]
                        )
                self.fD[s] = _sh(dD_sh, 2 * Self.NV + d)
                if self.fD[s] > Scalar[Self.DTYPE](0):
                    self.fx[s] = q + _sh(daref_sh, 2 * Self.NV + d)
                    self.fl[s] = _sh(dfl_sh, d)
                    var R = Scalar[Self.DTYPE](1) / self.fD[s]
                    self.base += scalar_row_cost[Self.DTYPE](
                        scalar_row_state[Self.DTYPE](
                            SROW_FRICTION, self.fx[s], R, self.fl[s]
                        ),
                        self.fx[s], self.fD[s], R, self.fl[s],
                    )

    @always_inline
    def at[
        CONE_TYPE: Int
    ](
        self,
        a: Scalar[Self.DTYPE],
        mut pc: Scalar[Self.DTYPE],
        mut pd0: Scalar[Self.DTYPE],
        mut pd1: Scalar[Self.DTYPE],
    ):
        """Add these rows' cost at `a` less their cost at 0, and its first two
        derivatives."""
        comptime HALF = Scalar[Self.DTYPE](0.5)
        comptime Z = Scalar[Self.DTYPE](0)
        pc -= self.base
        comptime if CONE_TYPE == ConeType.ELLIPTIC:
            if self.on:
                ell_round_line[Self.DTYPE, Self.NF - 1](
                    a, self.x0[0], self.x0[1], self.x0[2], self.x0[3],
                    self.v[0], self.v[1], self.v[2], self.v[3],
                    self.mu, self.D, pc, pd0, pd1,
                )
        else:
            comptime for k in range(4):
                var x = self.x0[k] + a * self.v[k]
                var D = self.D if x < Z else Z
                pc += HALF * D * x * x
                pd0 += D * x * self.v[k]
                pd1 += D * self.v[k] * self.v[k]
        comptime for s in range(Self.SLOTS):
            var pv = self.pv[s]
            comptime for k in range(2):
                var v = pv if k == 0 else -pv
                var x = self.lx[s][k] + a * v
                var D = self.lD[s][k] if x < Z else Z
                pc += HALF * D * x * x
                pd0 += D * x * v
                pd1 += D * v * v
            if self.fD[s] > Z:
                var x = self.fx[s] + a * pv
                var R = Scalar[Self.DTYPE](1) / self.fD[s]
                var st = scalar_row_state[Self.DTYPE](
                    SROW_FRICTION, x, R, self.fl[s]
                )
                pc += scalar_row_cost[Self.DTYPE](
                    st, x, self.fD[s], R, self.fl[s]
                )
                pd0 -= scalar_row_force[Self.DTYPE](
                    st, x, self.fD[s], self.fl[s]
                ) * pv
                if st == SROW_QUADRATIC:
                    pd1 += self.fD[s] * pv * pv


@always_inline
def _hess_set_add[
    DTYPE: DType, NV: Int, NF: Int, LR: TensorLayout, LG: TensorLayout,
    LL: TensorLayout,
](
    word: UInt32,
    nd: Int,
    ncon: Int,
    rows_sh: TileTensor[
        DTYPE, LR, MutAnyOrigin, address_space=AddressSpace.shared
    ],
    gdof_sh: TileTensor[
        DType.int32, LG, MutAnyOrigin, address_space=AddressSpace.shared
    ],
    L_sh: TileTensor[
        DTYPE, LL, MutAnyOrigin, address_space=AddressSpace.shared
    ],
):
    """This lane's three pairs of one set (`hess_sched.hess_sched_word`) for a
    group of `ncon` contacts on `nd` dofs: the column's scaled rows are read
    once a contact. No two lanes have one entry, nor two sets, so nothing is
    synchronised."""
    var b = Int(word & 255)
    if b >= nd:
        return
    var a = Array[Int, HESS_PASSES](fill=0)
    var h = Array[Scalar[DTYPE], HESS_PASSES](fill=Scalar[DTYPE](0))
    comptime for t in range(HESS_PASSES):
        var at = Int((word >> UInt32(8 + 8 * t)) & 255)
        # no such row: the column's own, and the sum is not stored
        a[t] = at if at < nd else b
    for g in range(ncon):
        var o = NF * nd * g
        var cb = Array[Scalar[DTYPE], NF](fill=Scalar[DTYPE](0))
        comptime for f in range(NF):
            cb[f] = _sh(rows_sh, o + NF * b + f)
        comptime for t in range(HESS_PASSES):
            var oa = o + NF * a[t]
            comptime for f in range(NF):
                h[t] += _sh(rows_sh, oa + f) * cb[f]
    var db = Int(rebind[Int32](gdof_sh[b]))
    comptime for t in range(HESS_PASSES):
        if Int((word >> UInt32(8 + 8 * t)) & 255) < nd:
            var e = _tri(Int(rebind[Int32](gdof_sh[a[t]])), db)
            L_sh[e] = _sh(L_sh, e) + h[t]


@always_inline
def _warp_contact_rows[
    DTYPE: DType,
    NV: Int,
    NBODY: Int,
    NJOINT: Int,
    MC: Int,
    BATCH: Int,
    SOLVER_WS: Int,
    NBW: Int,
    CONE_TYPE: Int,
    NF: Int,
    CHUNK: Int,
    LL: TensorLayout,
](
    env: Int,
    lane: Int,
    nc: Int,
    bw_row0: Int,
    impratio: Scalar[DTYPE],
    dt_m: Scalar[DTYPE],
    subtree_com: Tile[DTYPE, BATCH, NBODY * 3],
    contacts: Tile[DTYPE, BATCH, MC * CONTACT_SIZE],
    joints: Tile[DTYPE, NJOINT, MODEL_JOINT_SIZE],
    bodies: Tile[DTYPE, NBODY, MODEL_BODY_SIZE],
    body_invweight0: Tile[DTYPE, NBW, 2],
    cdof: Tile[DTYPE, BATCH, NV * 6],
    solver: Tile[DTYPE, BATCH, SOLVER_WS],
    stage_sh: TileTensor[
        DTYPE, LL, MutAnyOrigin, address_space=AddressSpace.shared
    ],
    dbody_sh: SharedTile[DTYPE, NV],
    cjar_sh: SharedTile[DTYPE, NF * _frame_cap(MC, NV)],
    cD_sh: SharedTile[DTYPE, MC],
    cmu_sh: SharedTile[DTYPE, _mu_cap[MC, CONE_TYPE]()],
    cinfo_sh: SharedTile[DType.uint32, MC],
    cmlo_sh: SharedTile[DType.uint32, MC],
    cmhi_sh: SharedTile[DType.uint32, MC],
):
    """THE CONTACTS' ROWS, THE DOFS ACROSS THE LANES (`WARP_CON_ROWS`).

    With one lane a contact, the warp walks every joint of the model and then
    as many dofs as the widest support has, one after the other, each from
    global memory; most of the lanes have no contact. Here:

      - a body has the mask of the dofs over it, made once, and a contact's
        support is the two masks' difference;
      - a sweep of the warp, one lane a contact, makes what does not depend on
        a dof, and stages the contact's frame in shared memory;
      - then the warp takes the contacts one at a time, a lane writing the
        words of ITS dofs (`lane`, `lane + 32`), whose `cdof` it has in
        registers, at their place in the support: a count of mask bits.

    The rows, their supports and `cinfo` are the ones of the other form. The
    contacts' `aref` is NOT written: `cjar_sh` is left holding its damping and
    stiffness, for `_warp_con_start`.

    `stage_sh` (the factor's room) and `dbody_sh` (the dry friction's) are
    scratch."""
    comptime IS_ELL = CONE_TYPE == ConeType.ELLIPTIC
    comptime ZERO = Scalar[DTYPE](0)
    comptime WS_DOF = NF * MC * NV
    comptime BODY_ROUNDS = (NBODY + WARP_SIZE - 1) // WARP_SIZE
    comptime SLOTS = (NV + WARP_SIZE - 1) // WARP_SIZE
    comptime ALIGN4 = 4 * size_of[Scalar[DTYPE]]()
    # The dofs over each body, a bit a dof.
    var dm_sh = shared_tile[DType.uint64, NBODY]()
    if nc == 0:
        return
    for j in range(lane, NJOINT, WARP_SIZE):
        var d0 = Int(rebind[Scalar[DTYPE]](joints[j, JOINT_IDX_DOF_ADR]))
        var ndj = joint_ndof(
            Int(rebind[Scalar[DTYPE]](joints[j, JOINT_IDX_TYPE]))
        )
        for e in range(ndj):
            dbody_sh[d0 + e] = rebind[Scalar[DTYPE]](
                joints[j, JOINT_IDX_BODY_ID]
            )
    _wsync()
    comptime for r in range(BODY_ROUNDS):
        var b = lane + r * WARP_SIZE
        if b < NBODY:
            var chain: UInt64 = 0
            var cur = b
            while cur > 0 and cur < NBODY:
                chain |= UInt64(1) << UInt64(cur)
                cur = Int(rebind[Scalar[DTYPE]](bodies[cur, BODY_IDX_PARENT]))
            var dm: UInt64 = 0
            comptime for d in range(NV):
                dm |= (
                    (chain >> UInt64(Int(_sh(dbody_sh, d)))) & 1
                ) << UInt64(d)
            dm_sh[b] = dm
    # this lane's dofs: `cdof`, and their root's centre of mass
    var cd = Array[Scalar[DTYPE], SLOTS * 9](fill=ZERO)
    comptime for s in range(SLOTS):
        var d = lane + s * WARP_SIZE
        if d < NV:
            comptime for k in range(6):
                cd[s * 9 + k] = rebind[Scalar[DTYPE]](cdof[env, d * 6 + k])
            var rid = Int(
                rebind[Scalar[DTYPE]](
                    bodies[Int(_sh(dbody_sh, d)), BODY_IDX_ROOTID]
                )
            )
            comptime for k in range(3):
                cd[s * 9 + 6 + k] = rebind[Scalar[DTYPE]](
                    subtree_com[env, rid * 3 + k]
                )
    _wsync()

    var bit = UInt32(lane)
    var below = (UInt32(1) << bit) - 1
    for c0 in range(0, nc, CHUNK):
        # ── what a contact has once ─────────────────────────────────────────
        var c = c0 + lane
        if lane < CHUNK and c < nc:
            var c_off = c * CONTACT_SIZE
            var nd = 0
            var nrow = 0
            var sup: UInt64 = 0
            var D_c = ZERO
            var stiff = ZERO
            var damp = ZERO
            var s_n = Scalar[DTYPE](1)
            if _contact_act_dist[DTYPE, MC, BATCH](contacts, env, c) < ZERO:
                var body_a = Int(
                    rebind[Scalar[DTYPE]](
                        contacts[env, c_off + CONTACT_IDX_BODY_A]
                    )
                )
                var body_b = Int(
                    rebind[Scalar[DTYPE]](
                        contacts[env, c_off + CONTACT_IDX_BODY_B]
                    )
                )
                if body_a <= 0 or body_a >= NBODY:
                    body_a = 0  # the world: no dof over it
                if body_b <= 0 or body_b >= NBODY:
                    body_b = 0
                sup = rebind[UInt64](dm_sh[body_a]) ^ rebind[UInt64](
                    dm_sh[body_b]
                )
                nd = Int(pop_count(sup))
                var nx = rebind[Scalar[DTYPE]](contacts[env, c_off + CONTACT_IDX_NX])
                var ny = rebind[Scalar[DTYPE]](contacts[env, c_off + CONTACT_IDX_NY])
                var nz = rebind[Scalar[DTYPE]](contacts[env, c_off + CONTACT_IDX_NZ])
                var frame = contact_tangent_frame[DTYPE](
                    nx, ny, nz,
                    rebind[Scalar[DTYPE]](contacts[env, c_off + CONTACT_IDX_FRAME_T1_X]),
                    rebind[Scalar[DTYPE]](contacts[env, c_off + CONTACT_IDX_FRAME_T1_Y]),
                    rebind[Scalar[DTYPE]](contacts[env, c_off + CONTACT_IDX_FRAME_T1_Z]),
                )
                var condim = 0
                var mu_c = ZERO
                var mu_row = ZERO
                var mu_spin = ZERO
                _contact_scales[DTYPE, MC, BATCH, IS_ELL, NF](
                    contacts, env, c_off, impratio, condim, mu_c, mu_row, s_n,
                    mu_spin,
                )
                _contact_params[DTYPE, MC, BATCH, NBODY, NBW, IS_ELL](
                    contacts, body_invweight0, env, c, bw_row0, impratio,
                    dt_m, condim, mu_c, s_n, nrow, D_c, stiff, damp,
                )
                var o = lane * 16
                stage_sh[o] = rebind[Scalar[DTYPE]](contacts[env, c_off + CONTACT_IDX_POS_X])
                stage_sh[o + 1] = rebind[Scalar[DTYPE]](contacts[env, c_off + CONTACT_IDX_POS_Y])
                stage_sh[o + 2] = rebind[Scalar[DTYPE]](contacts[env, c_off + CONTACT_IDX_POS_Z])
                stage_sh[o + 3] = mu_row
                stage_sh[o + 4] = nx
                stage_sh[o + 5] = ny
                stage_sh[o + 6] = nz
                stage_sh[o + 7] = mu_spin
                stage_sh[o + 8] = frame[0]
                stage_sh[o + 9] = frame[1]
                stage_sh[o + 10] = frame[2]
                stage_sh[o + 11] = s_n
                stage_sh[o + 12] = frame[3]
                stage_sh[o + 13] = frame[4]
                stage_sh[o + 14] = frame[5]
                stage_sh[o + 15] = Scalar[DTYPE](body_a)
            cD_sh[c] = D_c
            comptime if IS_ELL:
                cmu_sh[c] = s_n
            cjar_sh[NF * c] = damp
            cjar_sh[NF * c + 1] = stiff
            var chained = _contact_chained[DTYPE, MC, BATCH](
                contacts, env, c, nrow
            )
            cinfo_sh[c] = UInt32(nd | (nrow << 8) | (chained << 16))
            cmlo_sh[c] = UInt32(sup & 0xFFFFFFFF)
            cmhi_sh[c] = UInt32(sup >> 32)
        _wsync()
        # ── its rows, a contact at a time ───────────────────────────────────
        for c in range(c0, min(c0 + CHUNK, nc)):
            if Int(_sh(cinfo_sh, c)) & 255 == 0:
                continue
            var m_lo = rebind[UInt32](cmlo_sh[c])
            var m_hi = rebind[UInt32](cmhi_sh[c])
            var o = (c - c0) * 16
            var w0 = stage_sh.unsafe_ptr().unsafe_load[width=4, alignment=ALIGN4](o)
            var w1 = stage_sh.unsafe_ptr().unsafe_load[width=4, alignment=ALIGN4](o + 4)
            var w2 = stage_sh.unsafe_ptr().unsafe_load[width=4, alignment=ALIGN4](o + 8)
            var w3 = stage_sh.unsafe_ptr().unsafe_load[width=4, alignment=ALIGN4](o + 12)
            var first = rebind[UInt64](dm_sh[Int(w3[3])])
            var jbase = c * NF * NV
            comptime for s in range(SLOTS):
                var mw = m_lo if s == 0 else m_hi
                if ((mw >> bit) & 1) != 0:
                    var d = lane + s * WARP_SIZE
                    var k = Int(pop_count(mw & below))
                    comptime if s == 1:
                        k += Int(pop_count(m_lo))
                    var sgn = Scalar[DTYPE](-1)
                    if ((first >> UInt64(d)) & 1) != 0:
                        sgn = Scalar[DTYPE](1)
                    var jn = ZERO
                    var j1 = ZERO
                    var j2 = ZERO
                    var j3 = ZERO
                    _contact_dof_row[DTYPE, IS_ELL, NF](
                        cd[s * 9], cd[s * 9 + 1], cd[s * 9 + 2],
                        cd[s * 9 + 3], cd[s * 9 + 4], cd[s * 9 + 5],
                        w0[0] - cd[s * 9 + 6],
                        w0[1] - cd[s * 9 + 7],
                        w0[2] - cd[s * 9 + 8],
                        w1[0], w1[1], w1[2], w2[0], w2[1], w2[2],
                        w3[0], w3[1], w3[2],
                        sgn, w2[3], w0[3], w1[3], jn, j1, j2, j3,
                    )
                    solver[env, jbase + k] = jn
                    solver[env, jbase + NV + k] = j1
                    solver[env, jbase + 2 * NV + k] = j2
                    comptime if NF > 3:
                        solver[env, jbase + 3 * NV + k] = j3
                    solver[env, WS_DOF + c * NV + k] = Scalar[DTYPE](d)
        _wsync()


@always_inline
def _warp_con_start[
    DTYPE: DType,
    NV: Int,
    MC: Int,
    BATCH: Int,
    SOLVER_WS: Int,
    NF: Int,
](
    env: Int,
    lane: Int,
    nc: Int,
    solver: Tile[DTYPE, BATCH, SOLVER_WS],
    cinfo_sh: SharedTile[DType.uint32, MC],
    qacc_sh: SharedTile[DTYPE, NV],
    qvel_sh: SharedTile[DTYPE, NV],
    cjar_sh: SharedTile[DTYPE, NF * _frame_cap(MC, NV)],
):
    """Every contact's `jar` at `qacc`, after `_warp_contact_rows`:
    `J qacc + aref` with `aref = damp (J qvel) - stiff`, as ONE product,
    `J (qacc + damp qvel)`. `cjar_sh` holds `damp` and `stiff` before."""
    comptime WS_DOF = NF * MC * NV
    for c in range(lane, nc, WARP_SIZE):
        var nd = Int(_sh(cinfo_sh, c)) & 255
        var damp = _sh(cjar_sh, NF * c)
        var a0 = -_sh(cjar_sh, NF * c + 1)
        var a1 = Scalar[DTYPE](0)
        var a2 = Scalar[DTYPE](0)
        var a3 = Scalar[DTYPE](0)
        var jb = c * NF * NV
        for k in range(nd):
            var d = Int(rebind[Scalar[DTYPE]](solver[env, WS_DOF + c * NV + k]))
            var vd = _sh(qacc_sh, d) + damp * _sh(qvel_sh, d)
            a0 += rebind[Scalar[DTYPE]](solver[env, jb + k]) * vd
            a1 += rebind[Scalar[DTYPE]](solver[env, jb + NV + k]) * vd
            a2 += rebind[Scalar[DTYPE]](solver[env, jb + 2 * NV + k]) * vd
            comptime if NF > 3:
                a3 += rebind[Scalar[DTYPE]](solver[env, jb + 3 * NV + k]) * vd
        cjar_sh[NF * c] = a0
        cjar_sh[NF * c + 1] = a1
        cjar_sh[NF * c + 2] = a2
        comptime if NF > 3:
            cjar_sh[NF * c + 3] = a3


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
    CONE_TYPE: Int = ConeType.PYRAMIDAL,
    MAX_CONDIM: Int = 3,
    # `M` is the packed lower triangle (`dynamics/warp_crba`)
    M_PACKED: Bool = False,
    # THE NEWER FORMS OF THREE PHASES AND OF THE FACTOR (`gpu/warp_steps`)
    CHOL_BCAST: Bool = WARP_CHOL_BCAST,
    CON_ROWS: Bool = WARP_CON_ROWS,
    HESS_SCHED: Bool = WARP_HESS_SCHED,
    LS_REGS: Bool = WARP_LS_REGS,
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
    comptime assert NJOINT <= 64, "a contact's joints are marked in 64 bits"
    comptime IS_ELL = CONE_TYPE == ConeType.ELLIPTIC
    comptime assert MAX_CONDIM == 3 or (IS_ELL and MAX_CONDIM == 4), (
        "the one-warp Newton kernel takes a contact of up to condim 3 on the"
        " pyramidal cone and 4 on the elliptic one"
    )
    comptime MC = MAX_CONTACTS
    # A contact's frame rows: the normal, two tangents, and at condim 4 the
    # spin about the normal.
    comptime NF = MAX_CONDIM
    comptime NTRI = NV * (NV + 1) // 2
    comptime WS_DOF = NF * MC * NV
    comptime WS_M = (NF + 1) * MC * NV
    comptime WS_AREF = WS_M + NTRI
    comptime WS_PROF = WS_AREF + NF * MC
    comptime assert SOLVER_WS >= WS_PROF + WARP_PROFILE_SLOTS, (
        "the frame rows, their supports, M's triangle and the contacts'"
        " aref do not fit the solver workspace"
    )
    comptime assert WS_PROF == newton_warp_profile_base[NV, MC, NF](), (
        "newton_warp_profile_base is not the kernel's layout"
    )
    comptime ZERO = Scalar[DTYPE](0)
    comptime HALF = Scalar[DTYPE](0.5)
    comptime BCAST = CHOL_BCAST and chol_bcast_route[NV]()
    # `CON_ROWS`: contacts staged a sweep, 16 words each, where the factor
    # will be.
    comptime CHUNK = MC if MC < WARP_SIZE else WARP_SIZE
    comptime L_WORDS = max(NTRI, 16 * CHUNK) if CON_ROWS else NTRI
    comptime ALIGN4 = 4 * size_of[Scalar[DTYPE]]()
    # `HESS_SCHED`: rows the schedule covers, and the sets they are cut in.
    comptime KD = hess_sched_rows(NV)
    comptime NSETS = hess_set_count(KD)

    var env = Int(block_idx.x)
    var lane = Int(thread_idx.x)
    var t_prev: Int64 = 0
    comptime if WARP_PROFILE:
        if lane == 0:
            for k in range(WARP_PROFILE_SLOTS):
                solver[env, WS_PROF + k] = Scalar[DTYPE](0)
        t_prev = llvm_intrinsic["llvm.nvvm.read.ptx.sreg.clock64", Int64]()

    # ── shared memory: one world ────────────────────────────────────────────
    var L_sh = shared_tile[DTYPE, L_WORDS, alignment=ALIGN4]()
    # qacc; `r = M qacc - qfrc_smooth` (the Gauss gradient); the gradient; the
    # search direction and `M` times it.
    var qacc_sh = shared_tile[DTYPE, NV]()
    var r_sh = shared_tile[DTYPE, NV]()
    var grad_sh = shared_tile[DTYPE, NV]()
    var p_sh = shared_tile[DTYPE, NV]()
    var Mp_sh = shared_tile[DTYPE, NV]()
    # A contact: the `jar` of its frame rows; as many scratch values (the
    # frame forces, then a group's scaled rows, then `J p`: one at a time);
    # the curvature of its rows; its `mu` (elliptic); its support as dof bits;
    # and one word, `cinfo`: the support's size (bits 0-7), the row count
    # (8-15; elliptic: the condim), "the same support as the contact before
    # it" (16), and, set every iteration, which pyramid rows are active or the
    # elliptic zone (20-23, zero for a contact without force).
    var cjar_sh = shared_tile[DTYPE, NF * _frame_cap(MC, NV)]()
    var cjv_sh = shared_tile[DTYPE, NF * _frame_cap(MC, NV)]()
    var cD_sh = shared_tile[DTYPE, MC]()
    var cmu_sh = shared_tile[DTYPE, _mu_cap[MC, CONE_TYPE]()]()
    var cinfo_sh = shared_tile[DType.uint32, MC]()
    var cmlo_sh = shared_tile[DType.uint32, MC]()
    var cmhi_sh = shared_tile[DType.uint32, MC]()
    # The broadcast factor's column buffers; the schedule's words, a set a
    # row, and the dofs of the group of contacts in hand (`HESS_SCHED`).
    var col_sh = shared_tile[
        DTYPE, chol_bcast_words[NV]() if BCAST else 4, alignment=ALIGN4
    ]()
    var sched_sh = shared_tile[
        DType.uint32, NSETS * WARP_SIZE if HESS_SCHED else 1
    ]()
    var gdof_sh = shared_tile[DType.int32, NV if HESS_SCHED else 1]()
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
    # A NEGATIVE tolerance is taken as given, without the float32 floor: an
    # environment that differentiates the step asks for it.
    if tol_rt < ZERO:
        tol_rt = -tol_rt
    else:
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

    comptime if CON_ROWS:
        _warp_contact_rows[
            DTYPE, NV, NBODY, NJOINT, MC, BATCH, SOLVER_WS,
            _lane_rows[NBODY, BATCH, BW_LANES](), CONE_TYPE, NF, CHUNK,
        ](
            env, lane, nc, bw_row0, impratio, dt_m, subtree_com, contacts,
            joints, bodies, body_invweight0, cdof, solver, L_sh, dfl_sh,
            cjar_sh, cD_sh, cmu_sh, cinfo_sh, cmlo_sh, cmhi_sh,
        )
    # ── the same, one lane a contact ────────────────────────────────────────
    # `_precompute_contact_normal` + `_precompute_contact_friction`, with the
    # row written on the dofs of exactly one chain
    # (a dof on both gets `val - val` there, an exact zero).
    for c in range(lane, 0 if CON_ROWS else nc, WARP_SIZE):
        var c_off = c * CONTACT_SIZE
        var act_dist = _contact_act_dist[DTYPE, MC, BATCH](contacts, env, c)
        var nd = 0
        var nrow = 0
        var mlo: UInt32 = 0
        var mhi: UInt32 = 0
        var D_c = ZERO
        var ar_n = ZERO
        var ar_1 = ZERO
        var ar_2 = ZERO
        var ar_3 = ZERO
        var s_n = Scalar[DTYPE](1)  # elliptic: `mu`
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
            var condim = 0
            var mu_c = ZERO
            var mu_row = ZERO
            var mu_spin = ZERO
            _contact_scales[DTYPE, MC, BATCH, IS_ELL, MAX_CONDIM](
                contacts, env, c_off, impratio, condim, mu_c, mu_row, s_n,
                mu_spin,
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
            var vt3 = ZERO
            var jbase = c * NF * NV
            var jm: UInt64 = 0
            for j in range(NJOINT):
                var jb_j = UInt64(
                    Int(rebind[Scalar[DTYPE]](joints[j, JOINT_IDX_BODY_ID]))
                )
                jm |= ((mx >> jb_j) & 1) << UInt64(j)
            while jm != 0:
                var j = Int(count_trailing_zeros(jm))
                jm &= jm - 1
                var jbody = Int(
                    rebind[Scalar[DTYPE]](joints[j, JOINT_IDX_BODY_ID])
                )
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
                    var jn = ZERO
                    var j1 = ZERO
                    var j2 = ZERO
                    var j3 = ZERO
                    _contact_dof_row[DTYPE, IS_ELL, NF](
                        ax, ay, az,
                        rebind[Scalar[DTYPE]](cdof[env, d * 6 + 3]),
                        rebind[Scalar[DTYPE]](cdof[env, d * 6 + 4]),
                        rebind[Scalar[DTYPE]](cdof[env, d * 6 + 5]),
                        rx, ry, rz, nx, ny, nz,
                        frame[0], frame[1], frame[2],
                        frame[3], frame[4], frame[5],
                        sgn, s_n, mu_row, mu_spin, jn, j1, j2, j3,
                    )
                    comptime if NF > 3:
                        solver[env, jbase + 3 * NV + nd] = j3
                        vt3 += j3 * rebind[Scalar[DTYPE]](qvel[env, d])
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
            var stiff = ZERO
            var damp = ZERO
            _contact_params[
                DTYPE, MC, BATCH, NBODY, _lane_rows[NBODY, BATCH, BW_LANES](),
                IS_ELL,
            ](
                contacts, body_invweight0, env, c, bw_row0, impratio, dt_m,
                condim, mu_c, s_n, nrow, D_c, stiff, damp,
            )
            ar_n = damp * vn - stiff
            ar_1 = damp * vt1
            ar_2 = damp * vt2
            ar_3 = damp * vt3
        cD_sh[c] = D_c
        comptime if IS_ELL:
            cmu_sh[c] = s_n
        solver[env, WS_AREF + NF * c] = ar_n
        solver[env, WS_AREF + NF * c + 1] = ar_1
        solver[env, WS_AREF + NF * c + 2] = ar_2
        comptime if NF > 3:
            solver[env, WS_AREF + NF * c + 3] = ar_3
        var chained = _contact_chained[DTYPE, MC, BATCH](
            contacts, env, c, nrow
        )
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
    for e in range(lane, 0 if M_PACKED else NTRI, WARP_SIZE):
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
    comptime if M_PACKED:  # nothing to copy: the iterations read `M` itself
        for d in range(lane, NV, WARP_SIZE):
            diag_acc += rebind[Scalar[DTYPE]](M[env, _tri(d, d)])
    for d in range(lane, NV, WARP_SIZE):
        qacc_sh[d] = rebind[Scalar[DTYPE]](qacc_constrained[env, d])
        r_sh[d] = ZERO
        comptime if CON_ROWS:
            p_sh[d] = rebind[Scalar[DTYPE]](qvel[env, d])
    var scale_db = _wsum(diag_acc)
    if scale_db < Scalar[DTYPE](_W_SCALE_MINVAL):
        scale_db = Scalar[DTYPE](_W_SCALE_MINVAL)
    var scale = Scalar[DTYPE](1) / scale_db
    var has_rows = nc > 0 or _wsum(n_drow) > ZERO
    _wsync()

    comptime if WARP_PROFILE:
        _tick[DTYPE, BATCH, SOLVER_WS](solver, env, lane, WS_PROF + 10, t_prev)
    var steps_taken = Int32(0)
    var why_out = 0                 # `_W_EXIT_DIAG`
    var ls_evals = Int32(0)
    comptime if HESS_SCHED:
        # this lane's pairs, for the sets that the widest support reaches
        var nd_max = 0
        for c in range(nc):
            nd_max = max(nd_max, Int(_sh(cinfo_sh, c)) & 255)
        comptime for s in range(NSETS):
            comptime lo = hess_set_lo(s, KD)
            comptime hi = hess_set_lo(s + 1, KD)
            if lo < nd_max:
                sched_sh[s * WARP_SIZE + lane] = hess_sched_word(lo, hi, lane)
    if has_rows:
        # The smooth start: `r = M qacc_smooth - qfrc_smooth` is zero there,
        # and so is the Gauss term of the cost.
        comptime if CON_ROWS:
            _warp_con_start[DTYPE, NV, MC, BATCH, SOLVER_WS, NF](
                env, lane, nc, solver, cinfo_sh, qacc_sh, p_sh, cjar_sh
            )
            _wsync()  # `p_sh` is written next
        else:
            _warp_con_dot[DTYPE, NV, MC, BATCH, SOLVER_WS, WS_AREF, True, NF](
                env, lane, nc, solver, cinfo_sh, qacc_sh, cjar_sh
            )
        var cost = _wsum(
            _warp_rows_cost[DTYPE, NV, MC, False, CONE_TYPE, NF](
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
            _warp_matvec[DTYPE, NV, BATCH, M_PACKED](env, lane, M, p_sh, Mp_sh)
            _warp_con_dot[DTYPE, NV, MC, BATCH, SOLVER_WS, WS_AREF, False, NF](
                env, lane, nc, solver, cinfo_sh, p_sh, cjv_sh
            )
            var cw = _warp_rows_cost[DTYPE, NV, MC, True, CONE_TYPE, NF](
                lane, nc, Scalar[DTYPE](1), cjar_sh, cjv_sh, cD_sh,
                cmu_sh, cinfo_sh, dD_sh, daref_sh, dfl_sh, qacc_sh, p_sh,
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
                    cjar_sh[NF * c] = _sh(cjar_sh, NF * c) + _sh(cjv_sh, NF * c)
                    cjar_sh[NF * c + 1] = _sh(cjar_sh, NF * c + 1) + _sh(
                        cjv_sh, NF * c + 1
                    )
                    cjar_sh[NF * c + 2] = _sh(cjar_sh, NF * c + 2) + _sh(
                        cjv_sh, NF * c + 2
                    )
                    comptime if NF > 3:
                        cjar_sh[NF * c + 3] = _sh(cjar_sh, NF * c + 3) + _sh(
                            cjv_sh, NF * c + 3
                        )
        _wsync()

        comptime if WARP_PROFILE:
            _tick[DTYPE, BATCH, SOLVER_WS](solver, env, lane, WS_PROF + 0, t_prev)
        # ── Newton iterations ───────────────────────────────────────────────
        var grad_below_tol = False
        var stall_run = 0
        var iter_c = Int32(0)
        while iter_c < Int32(niter_rt):
            var iter_n = iter_c
            iter_c += 1
            var lane_i = lane + Int(rebind[UInt32](zero_sh[0]))
            # The frame forces of this lane's contacts, and which of their
            # rows are active (the Hessian reads that).
            for c in range(lane_i, nc, WARP_SIZE):
                var info = Int(_sh(cinfo_sh, c))
                var nrow = (info >> 8) & 255
                var am = 0
                var g0 = ZERO
                var g1 = ZERO
                var g2 = ZERO
                var g3 = ZERO
                comptime if IS_ELL:
                    if nrow > 0:
                        var j3 = ZERO
                        comptime if NF > 3:
                            j3 = _sh(cjar_sh, NF * c + 3)
                        am = ell_round_force[DTYPE, NF - 1](
                            _sh(cjar_sh, NF * c),
                            _sh(cjar_sh, NF * c + 1),
                            _sh(cjar_sh, NF * c + 2),
                            j3, _sh(cmu_sh, c), _sh(cD_sh, c),
                            g0, g1, g2, g3,
                        )
                if not IS_ELL and nrow > 0:
                    var jn = _sh(cjar_sh, NF * c)
                    var j1 = _sh(cjar_sh, NF * c + 1)
                    var j2 = _sh(cjar_sh, NF * c + 2)
                    var D = _sh(cD_sh, c)
                    var f0 = ZERO
                    var f1 = ZERO
                    var f2 = ZERO
                    var f3 = ZERO
                    var x0 = _edge(0, jn, j1, j2)
                    if x0 < ZERO:
                        f0 = -D * x0
                        am |= 1
                    if nrow > 1:
                        var x1 = _edge(1, jn, j1, j2)
                        if x1 < ZERO:
                            f1 = -D * x1
                            am |= 2
                    if nrow > 2:
                        var x2 = _edge(2, jn, j1, j2)
                        if x2 < ZERO:
                            f2 = -D * x2
                            am |= 4
                        var x3 = _edge(3, jn, j1, j2)
                        if x3 < ZERO:
                            f3 = -D * x3
                            am |= 8
                    g0 = f0 + f1 + f2 + f3
                    g1 = f0 - f1
                    g2 = f2 - f3
                cjv_sh[NF * c] = g0
                cjv_sh[NF * c + 1] = g1
                cjv_sh[NF * c + 2] = g2
                comptime if NF > 3:
                    cjv_sh[NF * c + 3] = g3
                cinfo_sh[c] = UInt32((info & 0xFFFFF) | (am << 20))
            _wsync()
            # grad = M a - qfrc_smooth - J^T f, gathered by the dof's lane.
            var gn = ZERO
            # dofs `lane` and `lane + 32` (the second on the first
            # `NV - 32` lanes) through one walk of the contacts
            var has1 = lane_i + WARP_SIZE < NV
            var has0 = True
            comptime if NV < WARP_SIZE:
                has0 = lane_i < NV
            var acc0 = ZERO
            if has0:
                acc0 = _warp_dof_rows_force[DTYPE, NV](
                    lane_i, qacc_sh, dD_sh, daref_sh, dfl_sh
                )
            var acc1 = ZERO
            if has1:
                acc1 = _warp_dof_rows_force[DTYPE, NV](
                    lane_i + WARP_SIZE, qacc_sh, dD_sh, daref_sh, dfl_sh
                )
            var bit = UInt32(lane_i)
            var below = (UInt32(1) << bit) - 1
            for c in range(nc):
                var m_lo = rebind[UInt32](cmlo_sh[c])
                var m_hi = rebind[UInt32](cmhi_sh[c])
                var jb = c * NF * NV
                if ((m_lo >> bit) & 1) != 0:
                    var k = Int(pop_count(m_lo & below))
                    acc0 += (
                        _sh(cjv_sh, NF * c)
                        * rebind[Scalar[DTYPE]](solver[env, jb + k])
                        + _sh(cjv_sh, NF * c + 1)
                        * rebind[Scalar[DTYPE]](solver[env, jb + NV + k])
                        + _sh(cjv_sh, NF * c + 2)
                        * rebind[Scalar[DTYPE]](solver[env, jb + 2 * NV + k])
                    )
                    comptime if NF > 3:
                        acc0 += _sh(cjv_sh, NF * c + 3) * rebind[
                            Scalar[DTYPE]
                        ](solver[env, jb + 3 * NV + k])
                if ((m_hi >> bit) & 1) != 0:
                    var k = Int(pop_count(m_lo)) + Int(
                        pop_count(m_hi & below)
                    )
                    acc1 += (
                        _sh(cjv_sh, NF * c)
                        * rebind[Scalar[DTYPE]](solver[env, jb + k])
                        + _sh(cjv_sh, NF * c + 1)
                        * rebind[Scalar[DTYPE]](solver[env, jb + NV + k])
                        + _sh(cjv_sh, NF * c + 2)
                        * rebind[Scalar[DTYPE]](solver[env, jb + 2 * NV + k])
                    )
                    comptime if NF > 3:
                        acc1 += _sh(cjv_sh, NF * c + 3) * rebind[
                            Scalar[DTYPE]
                        ](solver[env, jb + 3 * NV + k])
            if has0:
                var g0 = _sh(r_sh, lane_i) - acc0
                grad_sh[lane_i] = g0
                gn += g0 * g0
            if has1:
                var g1 = _sh(r_sh, lane_i + WARP_SIZE) - acc1
                grad_sh[lane_i + WARP_SIZE] = g1
                gn += g1 * g1
            var gnorm = sqrt(_wsum(gn))
            grad_below_tol = scale * gnorm < tol_rt
            if iter_n > 0 and grad_below_tol:
                comptime if _W_EXIT_DIAG:
                    why_out = 1
                break
            _wsync()

            comptime if WARP_PROFILE:
                _tick[DTYPE, BATCH, SOLVER_WS](solver, env, lane, WS_PROF + 1, t_prev)
            # ── H = M + J^T D J into L, and its factor ─────────────────────
            for attempt in range(2):
                for e in range(lane_i, NTRI, WARP_SIZE):
                    comptime if M_PACKED:
                        L_sh[e] = rebind[Scalar[DTYPE]](M[env, e])
                    else:
                        L_sh[e] = rebind[Scalar[DTYPE]](solver[env, WS_M + e])
                # The dofs' rows are on the diagonal, each by its dof's lane.
                for d in range(lane_i, NV, WARP_SIZE):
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
                # group's contacts (THE HESSIAN FROM SCALED ROWS).
                var cg = 0
                while cg < nc:
                    var nd = Int(_sh(cinfo_sh, cg)) & 255
                    var gact = (Int(_sh(cinfo_sh, cg)) >> 20) & 15
                    var cend = cg + 1
                    var used = nd
                    while cend < nc:
                        var info_n = Int(_sh(cinfo_sh, cend))
                        if ((info_n >> 16) & 1) == 0:
                            break
                        # the scaled rows of the group fit `cjv_sh`
                        if used + nd > _frame_cap(MC, NV):
                            break
                        used += nd
                        gact |= (info_n >> 20) & 15
                        cend += 1
                    var npairs = nd * (nd + 1) // 2
                    if npairs > 0 and gact != 0:
                        var dbase = WS_DOF + cg * NV
                        # The group's scaled rows, a contact a sweep, the
                        # support's dofs across the lanes. A contact with no
                        # active row writes zeros.
                        var sb = 0
                        for cc in range(cg, cend):
                            var jb = cc * NF * NV
                            comptime if IS_ELL:
                                # `ell_round_hess`: the coefficients on every
                                # lane, then the rows
                                var c_n = ZERO
                                var c_h = ZERO
                                var c_t = ZERO
                                var h1 = ZERO
                                var h2 = ZERO
                                var h3 = ZERO
                                var j3 = ZERO
                                comptime if NF > 3:
                                    j3 = _sh(cjar_sh, NF * cc + 3)
                                ell_round_hess[DTYPE, NF - 1](
                                    _sh(cjar_sh, NF * cc),
                                    _sh(cjar_sh, NF * cc + 1),
                                    _sh(cjar_sh, NF * cc + 2),
                                    j3, _sh(cmu_sh, cc), _sh(cD_sh, cc),
                                    c_n, c_h, c_t, h1, h2, h3,
                                )
                                for k in range(lane_i, nd, WARP_SIZE):
                                    var t1 = rebind[Scalar[DTYPE]](
                                        solver[env, jb + NV + k]
                                    )
                                    var t2 = rebind[Scalar[DTYPE]](
                                        solver[env, jb + 2 * NV + k]
                                    )
                                    var t3 = ZERO
                                    comptime if NF > 3:
                                        t3 = rebind[Scalar[DTYPE]](
                                            solver[env, jb + 3 * NV + k]
                                        )
                                    var q = ell_round_dot[DTYPE, NF - 1](
                                        h1, h2, h3, t1, t2, t3
                                    )
                                    var o = NF * (sb + k)
                                    cjv_sh[o] = c_n * rebind[Scalar[DTYPE]](
                                        solver[env, jb + k]
                                    ) + c_h * q
                                    cjv_sh[o + 1] = c_t * (t1 - h1 * q)
                                    cjv_sh[o + 2] = c_t * (t2 - h2 * q)
                                    comptime if NF > 3:
                                        cjv_sh[o + 3] = c_t * (t3 - h3 * q)
                                sb += nd
                                continue
                            var am = (Int(_sh(cinfo_sh, cc)) >> 20) & 15
                            var sD = sqrt(_sh(cD_sh, cc))
                            var both1 = am & (am >> 1) & 1
                            var both2 = (am >> 2) & (am >> 3) & 1
                            var one1 = (am ^ (am >> 1)) & 1
                            var one2 = ((am >> 2) ^ (am >> 3)) & 1
                            var sg1 = (am & 1) - ((am >> 1) & 1)
                            var sg2 = ((am >> 2) & 1) - ((am >> 3) & 1)
                            var k_n = sD * sqrt(
                                Scalar[DTYPE](2 * (both1 + both2))
                            )
                            var a_n = sD * Scalar[DTYPE](one1)
                            var a_t = sD * (
                                Scalar[DTYPE](sg1)
                                + Scalar[DTYPE](1.4142135623730951)
                                * Scalar[DTYPE](both1)
                            )
                            var b_n = sD * Scalar[DTYPE](one2)
                            var b_t = sD * (
                                Scalar[DTYPE](sg2)
                                + Scalar[DTYPE](1.4142135623730951)
                                * Scalar[DTYPE](both2)
                            )
                            for k in range(lane_i, nd, WARP_SIZE):
                                var jn_k = rebind[Scalar[DTYPE]](
                                    solver[env, jb + k]
                                )
                                var o = NF * (sb + k)
                                cjv_sh[o] = k_n * jn_k
                                cjv_sh[o + 1] = a_n * jn_k + a_t * rebind[
                                    Scalar[DTYPE]
                                ](solver[env, jb + NV + k])
                                cjv_sh[o + 2] = b_n * jn_k + b_t * rebind[
                                    Scalar[DTYPE]
                                ](solver[env, jb + 2 * NV + k])
                            sb += nd
                        comptime if HESS_SCHED:
                            for k in range(lane_i, nd, WARP_SIZE):
                                gdof_sh[k] = Int32(
                                    Int(
                                        rebind[Scalar[DTYPE]](
                                            solver[env, dbase + k]
                                        )
                                    )
                                )
                        _wsync()
                        var pr0 = 0
                        comptime if HESS_SCHED:
                            # a column and three rows of it a lane
                            # (`hess_sched`); the pairs below are then those
                            # of the rows it does not cover
                            pr0 = KD * (KD + 1) // 2
                            comptime for s in range(NSETS):
                                comptime lo = hess_set_lo(s, KD)
                                if lo < nd:
                                    _hess_set_add[DTYPE, NV, NF](
                                        rebind[UInt32](
                                            sched_sh[s * WARP_SIZE + lane_i]
                                        ),
                                        nd, cend - cg, cjv_sh, gdof_sh, L_sh,
                                    )
                        for pr in range(pr0 + lane_i, npairs, WARP_SIZE):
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
                            var oa = NF * a
                            var ob = NF * b
                            for _g in range(cg, cend):
                                h += (
                                    _sh(cjv_sh, oa) * _sh(cjv_sh, ob)
                                    + _sh(cjv_sh, oa + 1)
                                    * _sh(cjv_sh, ob + 1)
                                    + _sh(cjv_sh, oa + 2)
                                    * _sh(cjv_sh, ob + 2)
                                )
                                comptime if NF > 3:
                                    h += _sh(cjv_sh, oa + 3) * _sh(
                                        cjv_sh, ob + 3
                                    )
                                oa += NF * nd
                                ob += NF * nd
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
                # The factor, in place (`dynamics/warp_chol.mojo`: a column
                # a sweep of the warp, unrolled at compile time). It was 40 %
                # of an iteration's cycles as a loop.
                var lane_f = lane + Int(rebind[UInt32](zero_sh[0]))
                var fail: Bool
                comptime if BCAST:  # and the solve: `p = -H^-1 grad`
                    fail = warp_chol_solve_bcast[NV, True](
                        L_sh, grad_sh, p_sh, col_sh, lane, lane_f
                    )
                else:
                    fail = warp_chol_factor[NV](L_sh, lane_f)
                comptime if WARP_PROFILE:
                    _tick[DTYPE, BATCH, SOLVER_WS](solver, env, lane, WS_PROF + 3, t_prev)
                if not fail:
                    break

            # ── p = -H^-1 grad ─────────────────────────────────────────────
            comptime if not BCAST:
                var lane_s = lane + Int(rebind[UInt32](zero_sh[0]))
                warp_chol_solve[NV, True](L_sh, grad_sh, p_sh, lane, lane_s)

            comptime if WARP_PROFILE:
                _tick[DTYPE, BATCH, SOLVER_WS](solver, env, lane, WS_PROF + 4, t_prev)
            # ── M p, J p, and the line search's scalars ────────────────────
            lane_i = lane + Int(rebind[UInt32](zero_sh[0]))
            _warp_matvec[DTYPE, NV, BATCH, M_PACKED](env, lane_i, M, p_sh, Mp_sh)
            _warp_con_dot[DTYPE, NV, MC, BATCH, SOLVER_WS, WS_AREF, False, NF](
                env, lane_i, nc, solver, cinfo_sh, p_sh, cjv_sh
            )
            var a_gp = ZERO
            var a_pmp = ZERO
            var a_gb = ZERO
            var a_pp = ZERO
            for d in range(lane_i, NV, WARP_SIZE):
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
                comptime if _W_EXIT_DIAG:
                    why_out = 2
                break
            var gauss_a = _wsum(a_pmp)
            var gauss_b = _wsum(a_gb)
            var snorm = sqrt(_wsum(a_pp))
            var gtol_b = tol_rt * lstol_rt * snorm / scale
            var ls_budget = lsiter_rt

            var ls = _LineRows[DTYPE, NV, NF](
                lane_i, nc
            ) if LS_REGS else _LineRows[DTYPE, NV, NF](0, 0)
            comptime if LS_REGS:
                ls.load[MC, CONE_TYPE](
                    lane_i, cjar_sh, cjv_sh, cD_sh, cmu_sh, cinfo_sh, dD_sh,
                    daref_sh, dfl_sh, qacc_sh, p_sh,
                )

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
                comptime if LS_REGS:
                    ls.at[CONE_TYPE](a, pc, pd0, pd1)
                # (`LS_REGS`: a lane's contacts past its first; its dofs are
                # all in `ls`)
                for cc in range(
                    lane_i + (WARP_SIZE if LS_REGS else 0), nc, WARP_SIZE
                ):
                    var nrow = (Int(_sh(cinfo_sh, cc)) >> 8) & 255
                    if nrow == 0:
                        continue
                    var jn = _sh(cjar_sh, NF * cc)
                    var j1 = _sh(cjar_sh, NF * cc + 1)
                    var j2 = _sh(cjar_sh, NF * cc + 2)
                    var vn = _sh(cjv_sh, NF * cc)
                    var v1 = _sh(cjv_sh, NF * cc + 1)
                    var v2 = _sh(cjv_sh, NF * cc + 2)
                    var D = _sh(cD_sh, cc)
                    comptime if IS_ELL:
                        var j3 = Scalar[DTYPE](0)
                        var v3 = Scalar[DTYPE](0)
                        comptime if NF > 3:
                            j3 = _sh(cjar_sh, NF * cc + 3)
                            v3 = _sh(cjv_sh, NF * cc + 3)
                        ell_round_line[DTYPE, NF - 1](
                            a, jn, j1, j2, j3, vn, v1, v2, v3,
                            _sh(cmu_sh, cc), D, pc, pd0, pd1,
                        )
                        continue
                    for k in range(nrow):
                        var x0 = _edge(k, jn, j1, j2)
                        var v = _edge(k, vn, v1, v2)
                        var x = x0 + a * v
                        if x < Scalar[DTYPE](0):
                            pc += Scalar[DTYPE](0.5) * D * x * x
                            pd0 += D * x * v
                            pd1 += D * v * v
                        if x0 < Scalar[DTYPE](0):
                            pc -= Scalar[DTYPE](0.5) * D * x0 * x0
                for d in range(lane_i, 0 if LS_REGS else NV, WARP_SIZE):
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
            ls_evals += Int32(lsiter_b)
            if alpha == ZERO:
                comptime if _W_EXIT_DIAG:
                    why_out = 3
                break  # "no improvement: done"
            steps_taken += 1

            # ── the step: qacc, M qacc and the frame `jar` are linear in
            # alpha; the new cost with them ───────────────────────────────────
            var gc = ZERO
            for d in range(lane_i, NV, WARP_SIZE):
                var qa = _sh(qacc_sh, d) + alpha * _sh(p_sh, d)
                var r_d = _sh(r_sh, d) + alpha * _sh(Mp_sh, d)
                qacc_sh[d] = qa
                r_sh[d] = r_d
                gc += HALF * r_d * (
                    qa - rebind[Scalar[DTYPE]](qacc_constrained[env, d])
                )
            for c in range(lane_i, nc, WARP_SIZE):
                cjar_sh[NF * c] = _sh(cjar_sh, NF * c) + alpha * _sh(cjv_sh, NF * c)
                cjar_sh[NF * c + 1] = _sh(cjar_sh, NF * c + 1) + alpha * _sh(
                    cjv_sh, NF * c + 1
                )
                cjar_sh[NF * c + 2] = _sh(cjar_sh, NF * c + 2) + alpha * _sh(
                    cjv_sh, NF * c + 2
                )
                comptime if NF > 3:
                    cjar_sh[NF * c + 3] = _sh(
                        cjar_sh, NF * c + 3
                    ) + alpha * _sh(cjv_sh, NF * c + 3)
            gc += _warp_rows_cost[DTYPE, NV, MC, False, CONE_TYPE, NF](
                lane_i, nc, ZERO, cjar_sh, cjv_sh, cD_sh, cmu_sh, cinfo_sh,
                dD_sh, daref_sh, dfl_sh, qacc_sh, p_sh,
            )
            var new_cost = _wsum(gc)
            var improvement = scale * (cost - new_cost)
            cost = new_cost
            var stop = improvement > ZERO and improvement < tol_rt
            comptime if _W_EXIT_DIAG:
                if stop:
                    why_out = 4
            if newton_stall_stop[DTYPE](improvement, stall_run):
                stop = True
                comptime if _W_EXIT_DIAG:
                    why_out = 5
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
        comptime if IS_ELL:
            # the forces on the scaled rows, times the scaling
            var g0 = ZERO
            var g1 = ZERO
            var g2 = ZERO
            var g3 = ZERO
            if nrow > 0 and has_rows:
                var j3 = ZERO
                comptime if NF > 3:
                    j3 = _sh(cjar_sh, NF * c + 3)
                _ = ell_round_force[DTYPE, NF - 1](
                    _sh(cjar_sh, NF * c),
                    _sh(cjar_sh, NF * c + 1),
                    _sh(cjar_sh, NF * c + 2),
                    j3, _sh(cmu_sh, c), _sh(cD_sh, c), g0, g1, g2, g3,
                )
                if nrow > 1:
                    var mu_w = rebind[Scalar[DTYPE]](
                        contacts[env, c_off + CONTACT_IDX_FRICTION]
                    )
                    if mu_w < Scalar[DTYPE](MJ_MINMU):
                        mu_w = Scalar[DTYPE](MJ_MINMU)
                    g0 *= _sh(cmu_sh, c)
                    g1 *= mu_w
                    g2 *= mu_w
                    comptime if NF > 3:
                        g3 *= rebind[Scalar[DTYPE]](
                            contacts[env, c_off + CONTACT_IDX_FRICTION_SPIN]
                        )
            contacts[env, c_off + CONTACT_IDX_FORCE_N] = g0
            contacts[env, c_off + CONTACT_IDX_FORCE_T1] = g1
            contacts[env, c_off + CONTACT_IDX_FORCE_T2] = g2
            contacts[env, c_off + CONTACT_IDX_FORCE_TORSION] = g3
            contacts[env, c_off + CONTACT_IDX_FORCE_ROLL1] = ZERO
            contacts[env, c_off + CONTACT_IDX_FORCE_ROLL2] = ZERO
            continue
        if nrow > 0 and has_rows:
            var jn = _sh(cjar_sh, NF * c)
            var j1 = _sh(cjar_sh, NF * c + 1)
            var j2 = _sh(cjar_sh, NF * c + 2)
            var D = _sh(cD_sh, c)
            var f0 = ZERO
            var f1 = ZERO
            var f2 = ZERO
            var f3 = ZERO
            var x0 = _edge(0, jn, j1, j2)
            if x0 < ZERO:
                f0 = -D * x0
            if nrow > 1:
                var x1 = _edge(1, jn, j1, j2)
                if x1 < ZERO:
                    f1 = -D * x1
            if nrow > 2:
                var x2 = _edge(2, jn, j1, j2)
                if x2 < ZERO:
                    f2 = -D * x2
                var x3 = _edge(3, jn, j1, j2)
                if x3 < ZERO:
                    f3 = -D * x3
            fn_c = f0 + f1 + f2 + f3
            var dim_c = Int(
                rebind[Scalar[DTYPE]](contacts[env, c_off + CONTACT_IDX_CONDIM])
            )
            if dim_c > 1:
                var safe_mu = rebind[Scalar[DTYPE]](
                    contacts[env, c_off + CONTACT_IDX_FRICTION]
                )
                if safe_mu < Scalar[DTYPE](MJ_MINMU):
                    safe_mu = Scalar[DTYPE](MJ_MINMU)
                if safe_mu < Scalar[DTYPE](1e-8):
                    safe_mu = Scalar[DTYPE](1e-8)
                ft1_c = (f0 - f1) * safe_mu
                ft2_c = (f2 - f3) * safe_mu
        contacts[env, c_off + CONTACT_IDX_FORCE_N] = fn_c
        contacts[env, c_off + CONTACT_IDX_FORCE_T1] = ft1_c
        contacts[env, c_off + CONTACT_IDX_FORCE_T2] = ft2_c
    if lane == 0:
        publish_solver_counters[DTYPE](
            smeta, env, Int(steps_taken), Int(ls_evals), nc, niter_rt
        )
        comptime if _W_EXIT_DIAG:
            smeta[env, META_IDX_NEWTON_ITER] = Scalar[DTYPE](100 * why_out + Int(steps_taken))
        eq_force[env, 0] = ZERO
        smeta[env, META_IDX_EQ_FORCE_LIVE] = ZERO
