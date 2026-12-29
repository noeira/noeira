"""A contact side that is not one body: a weighted set of bodies.

A contact record names its two sides by body id (`CONTACT_IDX_BODY_A`,
`CONTACT_IDX_BODY_B`), and the row builders take the Jacobian and the solver
weight of those two bodies. A point of a FLEX is not a body: it moves with
several node bodies, each by a weight. MuJoCo treats such a side as a list of
(body, weight) (`mj_contactBodyWeight`): the contact Jacobian is the weighted
sum of the bodies' (`mj_jacSum`) and the row's approximate inverse inertia the
weighted sum of their `body_invweight0` (`mj_diagApprox`).

Here such a side is written in the record as a CODE, a body id at or below
`SIDE_CODE_BASE`, and the row builders ask a `ContactSides` provider what the
code stands for. `NoSides` is the provider every solve had implicitly: no
code exists, and `ACTIVE = False` removes the question at compile time, so a
build without flexes is the build it was.

Side A carries a code for a flex against a static geom or a rigid body in
B; both sides do for a flex against itself (a shell's self-contact). The
row is then A's weighted Jacobian minus B's, and its approximate inverse
inertia the weighted sum over both sides, B's first (MuJoCo's side 0).

THE PROVIDER'S TERMS OF THE `discrete` METRIC ride on the same trait: under
`discrete` a flex's stiffness is part of the step's metric, coupling dofs of
different kinematic trees, and enters the Newton solve as always-active
quadratic rows (`flex/metric.mojo`). `build_metric` is called by the
integrator after `after_detection` when it is `DISCRETE`; the solve then
reads `metric_row_count` rows, each a Jacobian over the dofs, a weight `D`
and a bias, appended after the tendons' and the servos' rows.
"""

from std.math import sqrt
from ..fields import Model, Data, DimsLike

comptime SIDE_CODE_BASE: Int = -2
"""The largest body id that is a side code: code `k` is written
`SIDE_CODE_BASE - k`. -1 stays the world."""


@always_inline
def side_code(k: Int) -> Int:
    return SIDE_CODE_BASE - k


@always_inline
def side_index(body: Int) -> Int:
    """The index of a side code, or -1 for an ordinary body id."""
    if body <= SIDE_CODE_BASE:
        return SIDE_CODE_BASE - body
    return -1


trait ContactSides(Defaultable & Movable & Deinitable):
    comptime ACTIVE: Bool

    def side_count(self, index: Int) -> Int:
        """How many bodies carry side `index`."""
        ...

    def side_body(self, index: Int, k: Int) -> Int:
        ...

    def side_weight(self, index: Int, k: Int) -> Float64:
        ...

    def side_signed(self, index: Int) -> Bool:
        """Can the side's weights be negative? Its diagonal approximation
        then takes their squares (`flexHasSignedWeights`)."""
        ...

    def after_detection[
        DTYPE: DType, D: DimsLike, BATCH: Int
    ](
        mut self, mut d: Data[DTYPE, D, BATCH], mut m: Model[DTYPE, D]
    ) raises:
        """Called by the integrator on the host, after ordinary contact
        detection and before the solve: the provider appends its own contact
        records (with side codes) and refreshes what the codes stand for."""
        ...

    def build_metric[
        DTYPE: DType, D: DimsLike, BATCH: Int
    ](
        mut self, mut d: Data[DTYPE, D, BATCH], mut m: Model[DTYPE, D]
    ) raises:
        """Called by a `DISCRETE` integrator on the host, after
        `after_detection`: the provider's rows of the metric for this step."""
        ...

    def metric_row_count(self) -> Int:
        ...

    def metric_row_J(self, row: Int, dof: Int) -> Float64:
        ...

    def metric_row_D(self, row: Int) -> Float64:
        ...

    def metric_row_bias(self, row: Int) -> Float64:
        ...

    # The rows sparse: row `row` has `metric_row_nnz(row)` non-zeros, at
    # dofs `metric_row_index(row, k)` (ascending), of `metric_row_value`.
    def metric_row_nnz(self, row: Int) -> Int:
        ...

    def metric_row_index(self, row: Int, k: Int) -> Int:
        ...

    def metric_row_value(self, row: Int, k: Int) -> Float64:
        ...

    # The metric `Mtilde = M + sum D J'J` as a sparse operator and factor
    # (`solver/sparse_metric.mojo`), kept by the provider across the calls
    # of one solve: the Newton solve under `discrete` uses it in place of
    # the dense `M` and the dense factor. `M` is handed as its lower
    # non-zeros.
    def metric_prepare(
        self, n: Int, var mi: List[Int], var mj: List[Int], var mv: List[Float64]
    ) raises:
        ...

    def metric_mul(self, v: List[Float64], mut out: List[Float64]):
        ...

    def metric_factor(
        self, ei: List[Int], ej: List[Int], ev: List[Float64]
    ) raises -> Bool:
        ...

    # A rank-1 change of the last factor: `+ x x'` (`plus`) or `- x x'`,
    # `x` = `val` at the dofs `idx`. 1 done, 0 rank lost (refactor), -1 not
    # in the factor's pattern (untouched). Its cost, and a full factor's.
    def metric_update(
        self, idx: List[Int], val: List[Float64], plus: Bool
    ) -> Int:
        ...

    def metric_update_cost(self, idx: List[Int]) -> Int:
        ...

    def metric_lflops(self) -> Int:
        ...

    def metric_solve(self, b: List[Float64], mut x: List[Float64]):
        ...

    # `Mtilde^-1 b` for the smooth acceleration: MuJoCo's PCG to `tol`
    # (relative residual) within `cap` iterations where the provider has its
    # per-step factor (`solver/eff_chol.mojo`), else exactly. Returns the
    # PCG's iterations (0: exact). The last factor is not necessarily
    # `Mtilde`'s afterwards.
    def metric_solve_smooth(
        self, b: List[Float64], mut x: List[Float64], tol: Float64, cap: Int
    ) raises -> Int:
        ...

    # Added to the smooth start's force under `discrete`: the part of the
    # linearly implicit step that is not in the rows' biases (a shell's
    # `-h K qvel`, MuJoCo's `efm_c`). 0 past the provider's dofs.
    def metric_shift(self, i: Int) -> Float64:
        ...

    # MuJoCo's CG preconditioner under `discrete` (`solver/cg_metric.mojo`):
    # the dofs it takes by their diagonal alone (a flex's vertices when
    # MuJoCo assembles its stiffness, `nefmdof`), and on them the provider's
    # diagonal of `Mtilde - M`. Fills `n` entries of each.
    def metric_cover(self, n: Int, mut cov: List[Bool], mut kdiag: List[Float64]):
        ...

    # MuJoCo's constraint islands (`solver/islands.mojo`), built on the
    # provider's path only: whether the model asks for them (MuJoCo's
    # default; `<flag island="disable">` turns them off), and the pairs of
    # dofs the provider's metric couples with no constraint row (a star over
    # each flex's dofs), which `mj_island` unions.
    def islands(self) -> Bool:
        ...

    def metric_links(self, mut a: List[Int], mut b: List[Int]):
        ...


def metric_smooth_start[
    SIDES: ContactSides
](
    sides: SIDES,
    nv: Int,
    M: List[Float64],
    f_smooth: List[Float64],
    mut out: List[Float64],
) raises:
    """MuJoCo's `qacc_smooth` when the provider's rows are part of the metric.

    It is the solution of

        (M + sum D J'J) a = f_smooth - sum D bias J

    (`M` dense, `f_smooth = M * qacc_smooth`), which minimises the Gauss
    term in `M` plus the provider's quadratic rows, where MuJoCo's
    `mj_effSolve` minimises the Gauss term in `Mtilde`: the same function up
    to a constant. The solve starts there and prices the warm start against
    it, as MuJoCo's does; starting from `M^-1 f` instead is another path to
    the same optimum, and at a tolerance the two stop at different points
    (measured: a flex on a box, 4.8e-11 in velocity on one step).

    Dense Cholesky, `nv^3/3`; the host only."""
    var h = List[Float64](length=nv * nv, fill=0.0)
    var rhs = List[Float64](length=nv, fill=0.0)
    for k in range(nv * nv):
        h[k] = M[k]
    for i in range(nv):
        rhs[i] = f_smooth[i]
    for r in range(sides.metric_row_count()):
        var dw = sides.metric_row_D(r)
        var b = sides.metric_row_bias(r)
        var nnz = sides.metric_row_nnz(r)
        for a in range(nnz):
            var ia = sides.metric_row_index(r, a)
            var ja = sides.metric_row_value(r, a)
            rhs[ia] -= dw * b * ja
            for c in range(nnz):
                h[ia * nv + sides.metric_row_index(r, c)] += dw * ja * sides.metric_row_value(r, c)
    # Cholesky in place (lower), then the two triangular solves
    for j in range(nv):
        var s = h[j * nv + j]
        for k in range(j):
            s -= h[j * nv + k] * h[j * nv + k]
        if s <= 0.0:
            raise Error("metric_smooth_start: the metric is not positive definite")
        var ljj = sqrt(s)
        h[j * nv + j] = ljj
        for i in range(j + 1, nv):
            var t = h[i * nv + j]
            for k in range(j):
                t -= h[i * nv + k] * h[j * nv + k]
            h[i * nv + j] = t / ljj
    out.clear()
    out.resize(nv, 0.0)
    for i in range(nv):
        var t = rhs[i]
        for k in range(i):
            t -= h[i * nv + k] * out[k]
        out[i] = t / h[i * nv + i]
    for ii in range(nv):
        var i = nv - 1 - ii
        var t = out[i]
        for k in range(i + 1, nv):
            t -= h[k * nv + i] * out[k]
        out[i] = t / h[i * nv + i]


struct NoSides(ContactSides, Copyable, ImplicitlyCopyable, Movable):
    """No side is ever a code."""

    comptime ACTIVE: Bool = False

    def __init__(out self):
        pass

    def side_count(self, index: Int) -> Int:
        return 0

    def side_body(self, index: Int, k: Int) -> Int:
        return -1

    def side_weight(self, index: Int, k: Int) -> Float64:
        return 0.0

    def side_signed(self, index: Int) -> Bool:
        return False

    def after_detection[
        DTYPE: DType, D: DimsLike, BATCH: Int
    ](
        mut self, mut d: Data[DTYPE, D, BATCH], mut m: Model[DTYPE, D]
    ) raises:
        pass

    def build_metric[
        DTYPE: DType, D: DimsLike, BATCH: Int
    ](
        mut self, mut d: Data[DTYPE, D, BATCH], mut m: Model[DTYPE, D]
    ) raises:
        pass

    def metric_row_count(self) -> Int:
        return 0

    def metric_row_J(self, row: Int, dof: Int) -> Float64:
        return 0.0

    def metric_row_D(self, row: Int) -> Float64:
        return 0.0

    def metric_row_bias(self, row: Int) -> Float64:
        return 0.0

    def metric_row_nnz(self, row: Int) -> Int:
        return 0

    def metric_row_index(self, row: Int, k: Int) -> Int:
        return -1

    def metric_row_value(self, row: Int, k: Int) -> Float64:
        return 0.0

    def metric_prepare(
        self, n: Int, var mi: List[Int], var mj: List[Int], var mv: List[Float64]
    ) raises:
        pass

    def metric_mul(self, v: List[Float64], mut out: List[Float64]):
        pass

    def metric_factor(
        self, ei: List[Int], ej: List[Int], ev: List[Float64]
    ) raises -> Bool:
        return True

    def metric_update(
        self, idx: List[Int], val: List[Float64], plus: Bool
    ) -> Int:
        return -1

    def metric_update_cost(self, idx: List[Int]) -> Int:
        return 0

    def metric_lflops(self) -> Int:
        return 0

    def metric_solve(self, b: List[Float64], mut x: List[Float64]):
        pass

    def metric_solve_smooth(
        self, b: List[Float64], mut x: List[Float64], tol: Float64, cap: Int
    ) raises -> Int:
        return 0

    def metric_shift(self, i: Int) -> Float64:
        return 0.0

    def metric_cover(self, n: Int, mut cov: List[Bool], mut kdiag: List[Float64]):
        cov = List[Bool](length=n, fill=False)
        kdiag = List[Float64](length=n, fill=0.0)

    def islands(self) -> Bool:
        return False

    def metric_links(self, mut a: List[Int], mut b: List[Int]):
        a.clear()
        b.clear()
