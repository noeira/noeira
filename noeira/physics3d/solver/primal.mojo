"""Shared primal-solver fragments over `Scratch` working sets (Stage-S
refactor). These are the reusable leaf computations extracted VERBATIM from
the inlined fields-Newton kernel (`solver/newton_solve.mojo`).

All helpers are `@always_inline` and operate on the per-env `Scratch`
working set the primal solvers already build (Je/De/bias_e/qacc/...), so
inlining them at the Newton call sites is codegen- (and thus bit-) identical
to the previous inline code — the Newton golden gates re-validate this after
each extraction.

PYRAMIDAL cone only (the pyramidal primal path is what the Walker2D Newton
gates exercise; the elliptic path is inlined in `newton_solve.mojo`).

ROW KINDS. The row list is no longer homogeneous. Contact edges and joint
limits are ONE-SIDED (`SROW_LIMIT`: inactive once jar >= 0), while
dry-friction dof rows are BOX-clamped to +-frictionloss (`SROW_FRICTION`),
which has a LINEAR regime where the force is constant and the row contributes
NOTHING to the Hessian. Classifying with `force > 0` — as this file did while
every row was one-sided — silently mis-handles a box row: a saturated negative
row has force > 0 and would wrongly add curvature. Callers therefore read the
per-row `state_e` that `pyramidal_edge_forces` now writes."""

from std.math import sqrt, abs
from std.sys import simd_width_of

from ..fields.scratch import Scratch, load_w
from .line_search import PrimalSearch
from layout import TileTensor, TensorLayout
from ..constraints.scalar_rows import (
    scalar_row_state,
    scalar_row_force,
    scalar_row_cost,
    scalar_row_cost_change,
    SROW_LIMIT,
    SROW_QUADRATIC,
)
from ..gpu.constants import (
    META_IDX_LS_EVAL,
    META_IDX_NEWTON_ITER,
    META_IDX_SOLVER_ACC_ITER,
    META_IDX_SOLVER_ACC_LSEV,
    META_IDX_SOLVER_ACC_NCON,
    META_IDX_SOLVER_ACC_CAPPED,
)


@always_inline
def publish_solver_counters[
    DTYPE: DType, L_SMETA: TensorLayout
](
    smeta: TileTensor[DTYPE, L_SMETA, MutAnyOrigin],
    env: Int,
    iters: Int,
    ls_evals: Int,
    nc: Int,
    niter_rt: Int,
):
    """The solve's counters onto `d.meta` — ONE rule for the three Newton
    legs (elliptic per-env, pyramidal per-env, blocked), so the words cannot
    drift apart by leg (`_a_rule_written_inline_twice_drifts`).

    `META_IDX_LS_EVAL` and `META_IDX_NEWTON_ITER` are the LAST solve; the
    four `ACC` words are running sums (see `gpu/constants.mojo`). A solve
    that broke out with no rows publishes zeros and adds nothing — MuJoCo
    reports `solver_niter = 0` there too.
    """
    smeta[env, META_IDX_LS_EVAL] = Scalar[DTYPE](ls_evals)
    smeta[env, META_IDX_NEWTON_ITER] = Scalar[DTYPE](iters)
    smeta[env, META_IDX_SOLVER_ACC_ITER] = (
        rebind[Scalar[DTYPE]](smeta[env, META_IDX_SOLVER_ACC_ITER])
        + Scalar[DTYPE](iters)
    )
    smeta[env, META_IDX_SOLVER_ACC_LSEV] = (
        rebind[Scalar[DTYPE]](smeta[env, META_IDX_SOLVER_ACC_LSEV])
        + Scalar[DTYPE](ls_evals)
    )
    smeta[env, META_IDX_SOLVER_ACC_NCON] = (
        rebind[Scalar[DTYPE]](smeta[env, META_IDX_SOLVER_ACC_NCON])
        + Scalar[DTYPE](nc)
    )
    if iters > 0 and iters >= niter_rt:
        smeta[env, META_IDX_SOLVER_ACC_CAPPED] = (
            rebind[Scalar[DTYPE]](smeta[env, META_IDX_SOLVER_ACC_CAPPED])
            + Scalar[DTYPE](1)
        )


# ── THE HOST'S ROW LOOPS (`SPARSE`) ───────────────────────────────────────
#
# The device runs one row at a time, one dof at a time. On the host that was
# half of walker2d's step (`PERFORMANCE.md` §13.58): `jar[e] += ...` through a
# `Scratch` is a store and a reload per term, and one term a cycle at best.
# Three changes, the same sums in another order:
#
#   - a row's product runs over the SPAN of its non-zeros, `W` lanes at a time,
#     where they are dense enough in it (`_row_dot`, `_row_axpy`);
#   - the leading ONE-SIDED rows (contact edges, then limits: `n_one` of them)
#     are classified, forced, priced and searched `W` rows at a time. The rows
#     after them (friction loss, equalities) keep the scalar branches;
#   - a row whose force is 0 adds nothing to `qfrc` and is skipped.
#
# ⚠ `SPAN = False` where `Je` is valid on the listed dofs ONLY (the `ROWS_AT`
# rows of a flex): the entries between them are uninitialized there.


@always_inline
def one_sided_prefix[
    E_CAP: Int
](num_edges: Int, kind_e: Scratch[Int, E_CAP]) -> Int:
    """How many rows from the first are one-sided."""
    var n = 0
    while n < num_edges and kind_e[n] == SROW_LIMIT:
        n += 1
    return n


@always_inline
def _row_dot[
    DTYPE: DType, V_CAP: Int, J_CAP: Int, IX_CAP: Int, SPAN: Bool
](
    Je: Scratch[Scalar[DTYPE], J_CAP],
    base: Int,
    q: Scratch[Scalar[DTYPE], V_CAP],
    je_ix: Scratch[Int, IX_CAP],
    n: Int,
) -> Scalar[DTYPE]:
    """`Je[base + i] * q[i]` over the row's `n` listed dofs (ascending)."""
    comptime W = simd_width_of[DTYPE]()
    var s = Scalar[DTYPE](0)
    if n > 0:
        var lo = je_ix[base]
        var len = je_ix[base + n - 1] + 1 - lo
        if SPAN and len <= W * n:
            var acc = SIMD[DTYPE, W](0)
            var k = 0
            while k + W <= len:
                acc += load_w[W](Je, base + lo + k) * load_w[W](q, lo + k)
                k += W
            s = acc.reduce_add()
            while k < len:
                s += Je[base + lo + k] * q[lo + k]
                k += 1
        else:
            for a in range(n):
                var i = je_ix[base + a]
                s += Je[base + i] * q[i]
    return s


@always_inline
def row_hessian_add[
    DTYPE: DType, J_CAP: Int, IX_CAP: Int, M_CAP: Int, SPAN: Bool
](
    Je: Scratch[Scalar[DTYPE], J_CAP],
    base: Int,
    De: Scalar[DTYPE],
    nv: Int,
    je_ix: Scratch[Int, IX_CAP],
    n: Int,
    mut H: Scratch[Scalar[DTYPE], M_CAP],
):
    """`H += De Je' Je` for one row, THE LOWER TRIANGLE: `je_ix` lists the
    row's `n` dofs, ascending. With `SPAN` (the row is exact zeros between
    them) and dofs close together, each row of `H` is one run, `W` lanes at a
    time; the last lanes may write past the diagonal, inside the row, where
    nothing reads (`chol_factor_seg`)."""
    comptime W = simd_width_of[DTYPE]()
    if n == 0:
        return
    var lo = je_ix[base]
    var len = je_ix[base + n - 1] + 1 - lo
    if SPAN and len <= W * n:
        var hp = H.unsafe_ptr()
        for a in range(n):
            var i = je_ix[base + a]
            var dji = De * Je[base + i]
            var j = lo
            while j <= i and j + W <= nv:
                hp.unsafe_store(
                    i * nv + j,
                    hp.unsafe_load[width=W](i * nv + j)
                    + SIMD[DTYPE, W](dji) * load_w[W](Je, base + j),
                )
                j += W
            while j <= i:
                hp[unsafe_offset=i * nv + j] = (
                    hp[unsafe_offset=i * nv + j] + dji * Je[base + j]
                )
                j += 1
        return
    for a in range(n):
        var i = je_ix[base + a]
        var dji = De * Je[base + i]
        for b in range(a + 1):
            var j = je_ix[base + b]
            H[i * nv + j] += dji * Je[base + j]


@always_inline
def _row_axpy[
    DTYPE: DType, V_CAP: Int, J_CAP: Int, IX_CAP: Int, SPAN: Bool
](
    Je: Scratch[Scalar[DTYPE], J_CAP],
    base: Int,
    f: Scalar[DTYPE],
    mut y: Scratch[Scalar[DTYPE], V_CAP],
    je_ix: Scratch[Int, IX_CAP],
    n: Int,
):
    """`y[i] += Je[base + i] * f` over the row's `n` listed dofs."""
    comptime W = simd_width_of[DTYPE]()
    if n > 0:
        var lo = je_ix[base]
        var len = je_ix[base + n - 1] + 1 - lo
        if SPAN and len <= W * n:
            var b = y.unsafe_ptr()
            var k = 0
            while k + W <= len:
                b.unsafe_store(
                    lo + k,
                    b.unsafe_load[width=W](lo + k)
                    + load_w[W](Je, base + lo + k)
                    * SIMD[DTYPE, W](f),
                )
                k += W
            while k < len:
                b[unsafe_offset=lo + k] = (
                    b[unsafe_offset=lo + k]
                    + Je[base + lo + k] * f
                )
                k += 1
        else:
            for a in range(n):
                var i = je_ix[base + a]
                y[i] += Je[base + i] * f


@always_inline
def pyramidal_rows_eval[
    DTYPE: DType, E_CAP: Int, V_CAP: Int, N_CAP: Int, IX_CAP: Int, SPAN: Bool
](
    num_edges: Int,
    n_one: Int,
    Je: Scratch[Scalar[DTYPE], E_CAP * V_CAP],
    De: Scratch[Scalar[DTYPE], E_CAP],
    bias_e: Scratch[Scalar[DTYPE], E_CAP],
    kind_e: Scratch[Int, E_CAP],
    R_e: Scratch[Scalar[DTYPE], E_CAP],
    floss_e: Scratch[Scalar[DTYPE], E_CAP],
    qacc: Scratch[Scalar[DTYPE], V_CAP],
    mut jar: Scratch[Scalar[DTYPE], E_CAP],
    mut force: Scratch[Scalar[DTYPE], E_CAP],
    mut state_e: Scratch[Int, E_CAP],
    nv: Int,
    je_n: Scratch[Int, N_CAP],
    je_ix: Scratch[Int, IX_CAP],
) -> Scalar[DTYPE]:
    """`jar`, `force` and `state_e` at `qacc`; returns the rows' cost there."""
    comptime W = simd_width_of[DTYPE]()
    for e in range(num_edges):
        jar[e] = bias_e[e] + _row_dot[SPAN=SPAN](
            Je, e * nv, qacc, je_ix, je_n[e]
        )
    var jp = jar.unsafe_ptr()
    var fp = force.unsafe_ptr()
    var sp = state_e.unsafe_ptr()
    comptime ZW = SIMD[DTYPE, W](0)
    var cv = ZW
    var e = 0
    while e + W <= n_one:
        var x = jp.unsafe_load[width=W](e)
        var below = x.lt(ZW)
        var f = below.select(-load_w[W](De, e) * x, ZW)
        fp.unsafe_store(e, f)
        comptime for k in range(W):
            sp[unsafe_offset=e + k] = Int(below[k])
        cv += f * x
        e += W
    var cost = Scalar[DTYPE](-0.5) * cv.reduce_add()
    while e < num_edges:
        var st = scalar_row_state[DTYPE](kind_e[e], jar[e], R_e[e], floss_e[e])
        state_e[e] = st
        force[e] = scalar_row_force[DTYPE](st, jar[e], De[e], floss_e[e])
        cost += scalar_row_cost[DTYPE](st, jar[e], De[e], R_e[e], floss_e[e])
        e += 1
    return cost


@always_inline
def pyramidal_rows_qfrc[
    DTYPE: DType, E_CAP: Int, V_CAP: Int, N_CAP: Int, IX_CAP: Int, SPAN: Bool
](
    num_edges: Int,
    Je: Scratch[Scalar[DTYPE], E_CAP * V_CAP],
    force: Scratch[Scalar[DTYPE], E_CAP],
    mut qfrc: Scratch[Scalar[DTYPE], V_CAP],
    nv: Int,
    je_n: Scratch[Int, N_CAP],
    je_ix: Scratch[Int, IX_CAP],
):
    """`qfrc = Je^T force`."""
    for i in range(nv):
        qfrc[i] = Scalar[DTYPE](0)
    for e in range(num_edges):
        var f = force[e]
        if f != Scalar[DTYPE](0):
            _row_axpy[SPAN=SPAN](Je, e * nv, f, qfrc, je_ix, je_n[e])


@always_inline
def pyramidal_edge_forces[
    DTYPE: DType,
    E_CAP: Int,
    V_CAP: Int,
    N_CAP: Int = 1,
    IX_CAP: Int = 1,
    SPARSE: Bool = False,
    SPAN: Bool = False,
](
    num_edges: Int,
    Je: Scratch[Scalar[DTYPE], E_CAP * V_CAP],
    De: Scratch[Scalar[DTYPE], E_CAP],
    bias_e: Scratch[Scalar[DTYPE], E_CAP],
    kind_e: Scratch[Int, E_CAP],
    R_e: Scratch[Scalar[DTYPE], E_CAP],
    floss_e: Scratch[Scalar[DTYPE], E_CAP],
    qacc: Scratch[Scalar[DTYPE], V_CAP],
    mut jar: Scratch[Scalar[DTYPE], E_CAP],
    mut force: Scratch[Scalar[DTYPE], E_CAP],
    mut state_e: Scratch[Int, E_CAP],
    mut qfrc: Scratch[Scalar[DTYPE], V_CAP],
    nv: Int,
    je_n: Scratch[Int, N_CAP],
    je_ix: Scratch[Int, IX_CAP],
    # Under `SPARSE`: the leading one-sided rows (`one_sided_prefix`).
    n_one: Int = 0,
):
    """Primal row forces given the current qacc.

        qfrc = 0
        for each row e:
            jar[e]   = bias_e[e] + Je[e]·qacc
            state[e] = branch(kind_e[e], jar[e], R_e[e], floss_e[e])
            force[e] = f(state[e])       one-sided or box, see scalar_rows
            qfrc    += Je[e] * force[e]

    Je is row-major [num_edges, nv], STRIDE `nv` — the live dof count, not
    `V_CAP`. The array is sized `E_CAP * V_CAP`, and on the static leg the cap
    and the stride are the same integer, which is why a mix-up here survives
    every gate in the tree; see `tests/physics3d/test_cholesky_both_legs.mojo`.
    Writes jar/force/state_e (per-row) and qfrc (per-dof).

    `SPARSE` is the host's form: `pyramidal_rows_eval` and
    `pyramidal_rows_qfrc`, which walk each row's nonzero dofs, listed in
    `je_ix[e*nv + 0 .. je_n[e])`. A contact row is nonzero on the two bodies'
    ancestor chains only (a dozen of humanoid_CMU's 62 dofs), and a limit or
    friction row on ONE. The same sums as the dense loops below, in another
    order."""
    comptime if SPARSE:
        _ = pyramidal_rows_eval[SPAN=SPAN](
            num_edges, n_one, Je, De, bias_e, kind_e, R_e, floss_e, qacc,
            jar, force, state_e, nv, je_n, je_ix,
        )
        pyramidal_rows_qfrc[E_CAP=E_CAP, SPAN=SPAN](
            num_edges, Je, force, qfrc, nv, je_n, je_ix
        )
    else:
        for i in range(nv):
            qfrc[i] = Scalar[DTYPE](0)
        for e_idx in range(num_edges):
            jar[e_idx] = bias_e[e_idx]
            for i in range(nv):
                jar[e_idx] += Je[e_idx * nv + i] * qacc[i]
            var st = scalar_row_state[DTYPE](
                kind_e[e_idx], jar[e_idx], R_e[e_idx], floss_e[e_idx]
            )
            state_e[e_idx] = st
            force[e_idx] = scalar_row_force[DTYPE](
                st, jar[e_idx], De[e_idx], floss_e[e_idx]
            )
            for i in range(nv):
                qfrc[i] += Je[e_idx * nv + i] * force[e_idx]


# ⚠ THE FLOAT32 STALL EXIT (2026-09-27). MuJoCo ends a Newton solve when the
# line search returns `alpha == 0` — "no improvement: done" (`mj_solPrimal`,
# engine_solver.c) — and otherwise keeps iterating through a zero or negative
# improvement (AUD-39). At float32 the search can return a step too small to
# move the cost, so the solve takes the SAME zero-improvement iteration again
# and again: on so101_tower (1024 lanes, blocked kernel) each env's slowest
# solve ran 4-20+ iterations and 17 envs hit the 100-iteration cap, those
# with 85-97 iterations of improvement EXACTLY 0 while the gradient and
# decrement sat orders above tolerance. The kernel waits for the slowest env,
# so those repeats set its time (~60 us an iteration).
#
# So at float32 a run of `NEWTON_STALL_RUN_F32` consecutive zero improvements
# is that `alpha == 0`. Not the first zero: a stalled solve on the tower did
# make real progress again after isolated zeros. Float64 is untouched —
# every MuJoCo-parity gate runs there.
comptime NEWTON_STALL_RUN_F32: Int = 2


@always_inline
def newton_stall_stop[
    DTYPE: DType
](improvement: Scalar[DTYPE], mut zero_run: Int) -> Bool:
    """True once the solve has taken `NEWTON_STALL_RUN_F32` iterations in a
    row whose improvement was exactly zero — never at float64. `zero_run` is
    the caller's counter, 0 at the start of the solve."""
    comptime if DTYPE == DType.float64:
        return False
    else:
        if improvement == Scalar[DTYPE](0):
            zero_run += 1
        else:
            zero_run = 0
        return zero_run >= NEWTON_STALL_RUN_F32


@always_inline
def pyramidal_linesearch[
    DTYPE: DType,
    E_CAP: Int,
    V_CAP: Int,
    LINESEARCH_ITER: Int,
    PRIMAL_MINVAL: Float64,
    N_CAP: Int = 1,
    IX_CAP: Int = 1,
    SPARSE: Bool = False,
    SPAN: Bool = False,
](
    num_edges: Int,
    Je: Scratch[Scalar[DTYPE], E_CAP * V_CAP],
    De: Scratch[Scalar[DTYPE], E_CAP],
    kind_e: Scratch[Int, E_CAP],
    R_e: Scratch[Scalar[DTYPE], E_CAP],
    floss_e: Scratch[Scalar[DTYPE], E_CAP],
    search: Scratch[Scalar[DTYPE], V_CAP],
    Mv: Scratch[Scalar[DTYPE], V_CAP],
    Ma: Scratch[Scalar[DTYPE], V_CAP],
    f_smooth: Scratch[Scalar[DTYPE], V_CAP],
    qacc: Scratch[Scalar[DTYPE], V_CAP],
    qacc_smooth: Scratch[Scalar[DTYPE], V_CAP],
    jar: Scratch[Scalar[DTYPE], E_CAP],
    nv: Int,
    # Row sparsity lists, read only under `SPARSE` — see
    # `pyramidal_edge_forces`.
    je_n: Scratch[Int, N_CAP],
    je_ix: Scratch[Int, IX_CAP],
    # The number of `peval` calls this search made — the line search's unit
    # of work, and the count the blocked kernel reports as `[lseval]`. The
    # caller zeroes it; MuJoCo's `neval` is the same quantity per iteration.
    mut lsiter: Int,
    # The shifted cost `cost(alpha) - cost(0)` of the point returned, 0 when
    # none: `-ls_cost` is `PrimalSearch`'s `improvement`.
    mut ls_cost: Scalar[DTYPE],
    # `<option ls_iterations>`. ⚠ THE COMPTIME `LINESEARCH_ITER` IS THE CEILING
    # A `range()` NEEDS, NOT THE BUDGET — a model asking for fewer iterations
    # (apollo asks for 10, so101 for 20) must get them. A non-positive value
    # means "use the ceiling".
    max_ls: Int = -1,
    # `opt.tolerance * opt.ls_tolerance / scale`. `PrimalSearch` converges on
    # `|deriv[0]| < tolerance * snorm / scale` (engine_solver.c:1711) where its
    # `tolerance` argument is already the PRODUCT of the two options
    # (engine_solver.c:2236). `snorm` is `|search|`, computed here because
    # this is where the direction lives. A non-positive value falls back to
    # the old single-step behaviour — no caller should pass one.
    gtol_scale: Scalar[DTYPE] = Scalar[DTYPE](0),
    # Under `SPARSE`: the leading one-sided rows (`one_sided_prefix`).
    n_one: Int = 0,
) -> Scalar[DTYPE]:
    """`PrimalSearch` for the pyramidal primal cost: the search is
    `line_search.PrimalSearch`, this is the line's evaluation.

    Returns the step length `alpha` minimising the Gauss + row-constraint cost
    along `search`, or 0 when there is no improvement to be had.
    """
    comptime ZERO = Scalar[DTYPE](0)
    comptime MINVAL = Scalar[DTYPE](PRIMAL_MINVAL)

    var budget = LINESEARCH_ITER
    if max_ls > 0 and max_ls < budget:
        budget = max_ls

    # Precompute Jv_e = Je · search for each row.
    var Jv_e = Scratch[Scalar[DTYPE], E_CAP](
        num_edges, uninitialized=Scalar[DTYPE](0)
    )
    for e_idx in range(num_edges):
        comptime if SPARSE:
            Jv_e[e_idx] = _row_dot[SPAN=SPAN](
                Je, e_idx * nv, search, je_ix, je_n[e_idx]
            )
        else:
            Jv_e[e_idx] = Scalar[DTYPE](0)
            for i in range(nv):
                Jv_e[e_idx] += Je[e_idx * nv + i] * search[i]

    var gauss_a: Scalar[DTYPE] = 0
    var gauss_b: Scalar[DTYPE] = 0
    var snorm_sq: Scalar[DTYPE] = 0
    for i in range(nv):
        gauss_a += Mv[i] * search[i]
        gauss_b += (Ma[i] - f_smooth[i]) * search[i]
        snorm_sq += search[i] * search[i]

    # `PrimalSearch` bails on a degenerate direction before anything else
    # (engine_solver.c:1705, LSresult 1).
    var snorm = sqrt(snorm_sq)
    ls_cost = ZERO
    if snorm < MINVAL:
        return ZERO

    var gtol = gtol_scale * snorm

    # ── `PrimalEval` (engine_solver.c:1511) ──────────────────────────────
    # The SHIFTED line cost `cost(alpha) - cost(0)` and its two derivatives,
    # in ONE pass. ⚠ THE COST IS CARRIED AT EVERY POINT, not computed on
    # demand: a point is accepted only if it improves.
    #
    # `d(cost)/dalpha = -f*Jv` in EVERY state; the second derivative is
    # `D*Jv^2` only where the row is quadratic. Rows are RE-CLASSIFIED at the
    # trial point — a step can move a row across a zone boundary, and not
    # re-classifying is what makes a line search a fixed quadratic model.
    #
    # The Gauss term's shifted cost is `0.5*a^2*(Mv·s) + a*((Ma - f)·s)`. The
    # cross term `Mv·(qacc - qacc_smooth)` equals `(Ma - f_smooth)·s` because
    # M is symmetric and `f_smooth = M*qacc_smooth`, which is why MuJoCo
    # stores two coefficients rather than three (`quadGauss[1..2]`).
    #
    @always_inline
    def peval(
        a: Scalar[DTYPE],
        mut c: Scalar[DTYPE],
        mut d0: Scalar[DTYPE],
        mut d1: Scalar[DTYPE],
    ) {imm}:
        c = Scalar[DTYPE](0.5) * gauss_a * a * a + gauss_b * a
        d0 = gauss_a * a + gauss_b
        d1 = gauss_a
        var first = 0
        comptime if SPARSE:
            # the one-sided rows, `one_sided_cost_change` `W` at a time
            comptime W = simd_width_of[DTYPE]()
            comptime ZW = SIMD[DTYPE, W](0)
            var cv = ZW
            var gv = ZW
            var hv = ZW
            while first + W <= n_one:
                var x0 = load_w[W](jar, first)
                var jv = load_w[W](Jv_e, first)
                var de = load_w[W](De, first)
                var step = SIMD[DTYPE, W](a) * jv
                var x = x0 + step
                var below0 = x0.lt(ZW)
                var below = x.lt(ZW)
                var p = below.select(
                    below0.select(step, x), below0.select(-x0, ZW)
                )
                var q = below.select(below0.select(x0 + x, x), x0)
                var djv = below.select(de * jv, ZW)
                cv += de * p * q
                gv += djv * x
                hv += djv * jv
                first += W
            c += Scalar[DTYPE](0.5) * cv.reduce_add()
            d0 += gv.reduce_add()
            d1 += hv.reduce_add()
        for e_idx in range(first, num_edges):
            var jt = jar[e_idx] + a * Jv_e[e_idx]
            var st = scalar_row_state[DTYPE](
                kind_e[e_idx], jt, R_e[e_idx], floss_e[e_idx]
            )
            var st0 = scalar_row_state[DTYPE](
                kind_e[e_idx], jar[e_idx], R_e[e_idx], floss_e[e_idx]
            )
            c += scalar_row_cost_change[DTYPE](
                st0, st, jar[e_idx], a * Jv_e[e_idx], jt,
                De[e_idx], R_e[e_idx], floss_e[e_idx],
            )
            d0 += (
                -scalar_row_force[DTYPE](st, jt, De[e_idx], floss_e[e_idx])
                * Jv_e[e_idx]
            )
            if st == SROW_QUADRATIC:
                d1 += De[e_idx] * Jv_e[e_idx] * Jv_e[e_idx]
        # ⚠ FLOOR ONLY A NON-POSITIVE SECOND DERIVATIVE, AND ONLY TO
        # `mjMINVAL`. `PrimalEval` (engine_solver.c:1643) reads
        # `if (deriv[1] <= 0) { mju_warning("not convex"); deriv[1] = mjMINVAL; }`
        # — a guard against a SHOULD-NOT-OCCUR convexity violation. Testing
        # `< PRIMAL_MINVAL` instead floors a legitimately SMALL POSITIVE
        # curvature, which is what this IS near the optimum, and crushes
        # `alpha = -d0/d1` by up to three orders.
        if d1 <= ZERO:
            d1 = MINVAL

    var ls = PrimalSearch[DTYPE](gtol, budget)
    while ls.running:
        var c = ZERO
        var d0 = ZERO
        var d1 = ZERO
        peval(ls.alpha, c, d0, d1)
        ls.take(c, d0, d1)
    lsiter += ls.evals
    ls_cost = ls.cost
    return ls.alpha
