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

Only side A carries a code today (a flex against a static geom or a rigid
body in B).

THE PROVIDER'S TERMS OF THE `discrete` METRIC ride on the same trait: under
`discrete` a flex's stiffness is part of the step's metric, coupling dofs of
different kinematic trees, and enters the Newton solve as always-active
quadratic rows (`flex/metric.mojo`). `build_metric` is called by the
integrator after `after_detection` when it is `DISCRETE`; the solve then
reads `metric_row_count` rows, each a Jacobian over the dofs, a weight `D`
and a bias, appended after the tendons' and the servos' rows.
"""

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
