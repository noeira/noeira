"""`discrete` and an interpolated flex: the flex's stiffness in the step's
metric, as rows of the solve.

WHAT MuJoCo DOES (`mj_effBuild`, `mj_effShift`, `mj_effMulAdd`,
engine_metric.c; `mjd_flexInterp_kernel`, engine_derivative.c). Under
`<option integrator="discrete"/>` the elastic force of an interpolated flex
is taken at the END of the step, linearised, and its damper implicitly:

    Mtilde = M + (h^2 + h*damping) * K
    qfrc   = qfrc_smooth - h * K * qvel

with `K` the COROTATED stiffness of the state the step starts from: per
cell, `R' K_cell R` on each 3x3 block, `R` the rotation the passive force
uses for that cell (`flex_cell_rotation`), frozen for the step. The elastic
and the damping force themselves stay in `qfrc_passive`, as under Euler.
Checked with NumPy on MuJoCo 4.0.1 before this was written
(`discrete_reading.py` in the notes): `(M + (h^2 + h d) K) qacc_smooth =
qfrc_smooth - h K qvel` holds to 3e-12 on accelerations of 550 with
`tolerance="1e-14"`.

⚠ MuJoCo SOLVES THAT SYSTEM BY CONJUGATE GRADIENT, to a relative residual of
`opt.tolerance` (`mj_effSolve`): at the default 1e-8 its own `qacc_smooth`
is 1.7e-06 from the solution on the same scene. A comparison with MuJoCo
below that needs its tolerance tightened; what is here is the solution.

HOW IT ENTERS THIS ENGINE. `K` couples dofs of different kinematic trees
(every node is a body of its own), which the factorisation of `M` cannot
take; it enters the Newton solve as always-active quadratic rows, the
construction a tendon's spring and a servo over several dofs already use
(`constraints/tendon_limit.build_tendon_metric_rows`,
`constraints/metric_rows.mojo`). With `K_cell = sum_j l_j l_j'`:

    row j:   J = (R' l_j on each node's three dofs),  D = h^2 + h*damping,
             bias = h * (J . qvel) / D

so that `sum D J'J = (h^2 + h d) K` and `sum D bias J' = h K qvel`.

`flex_stiffness_modes` finds the `l_j` once per flex: a Cholesky
factorisation of each cell's stiffness with diagonal pivoting, stopped when
what remains is below 1e-11 of the largest diagonal entry. A cell of a
trilinear flex has 24 dofs and 18 such vectors (the six rigid motions carry
no stiffness); a quadratic one 81 and 75.

`flex_metric_rows` rotates them for the step: one row per mode, in NODE
space (3 per node, world frame); the caller places them on the dofs.

Gate: `tests/physics3d/test_flex_discrete_vs_mujoco.mojo`.
"""

from std.math import sqrt
from .interp import FlexInterp, flex_cell_rotation, quat_to_mat9

comptime FLEX_MODE_TOL: Float64 = 1e-11
"""A cell's factorisation stops when the largest remaining diagonal entry is
below this fraction of the largest one it started with."""


def flex_stiffness_modes[DTYPE: DType](
    flex: FlexInterp[DTYPE],
    mut modes: List[Scalar[DTYPE]],
    mut mode_cell: List[Int],
) -> Scalar[DTYPE]:
    """Append, for every cell that has a stiffness, vectors `l` of `3 * npe`
    entries with `K_cell = sum l l'` (`K_cell` is MINUS the stored matrix),
    and to `mode_cell` the cell each belongs to. Returns the largest
    relative residual `max |K - sum l l'| / max diag` over the cells."""
    comptime ZERO = Scalar[DTYPE](0)
    var npe = flex.nodes_per_cell()
    var nd = 3 * npe
    var a = List[Scalar[DTYPE]](length=nd * nd, fill=ZERO)
    var worst = ZERO
    for fe in range(flex.cell_count()):
        var k0 = fe * nd * nd
        if flex.stiffness[k0] != ZERO:
            var top = ZERO
            for i in range(nd):
                for j in range(nd):
                    a[i * nd + j] = -flex.stiffness[k0 + i * nd + j]
                if a[i * nd + i] > top:
                    top = a[i * nd + i]
            var floor = Scalar[DTYPE](FLEX_MODE_TOL) * top
            for _step in range(nd):
                # the largest remaining diagonal entry
                var p = 0
                var dp = a[0]
                for i in range(1, nd):
                    if a[i * nd + i] > dp:
                        dp = a[i * nd + i]
                        p = i
                if dp <= floor:
                    break
                var inv = Scalar[DTYPE](1) / sqrt(dp)
                var first = len(modes)
                for i in range(nd):
                    modes.append(a[i * nd + p] * inv)
                mode_cell.append(fe)
                for i in range(nd):
                    var li = modes[first + i]
                    if li != ZERO:
                        for j in range(nd):
                            a[i * nd + j] -= li * modes[first + j]
            # what the vectors leave of the matrix
            if top > ZERO:
                for i in range(nd * nd):
                    var r = a[i]
                    if r < ZERO:
                        r = -r
                    if r / top > worst:
                        worst = r / top
    return worst


def flex_metric_rows_sparse[DTYPE: DType](
    flex: FlexInterp[DTYPE],
    modes: List[Scalar[DTYPE]],
    mode_cell: List[Int],
    xpos: List[Scalar[DTYPE]],
    mut vals: List[Scalar[DTYPE]],
    mut nodes: List[Int],
):
    """The modes rotated for the state `xpos` (the nodes' world positions, 3
    per node), on their cell's nodes only: mode `mo` touches the
    `npe = nodes_per_cell()` nodes `nodes[mo*npe : (mo+1)*npe]` (ASCENDING),
    with `vals[mo*3*npe + 3*n + r]` on node `n`'s axis `r`. Both OVERWRITTEN.
    `flex_metric_rows` is this, scattered into node space."""
    comptime ZERO = Scalar[DTYPE](0)
    var order = flex.order
    var npe = flex.nodes_per_cell()
    var nd = 3 * npe
    var nn = flex.node_count()
    var ny = flex.cy * order + 1
    var nz = flex.cz * order + 1
    var nmodes = len(mode_cell)
    vals.clear()
    vals.resize(nmodes * nd, ZERO)
    nodes.clear()
    nodes.resize(nmodes * npe, 0)
    var xe = List[Scalar[DTYPE]](length=nd, fill=ZERO)
    var idx = List[Int](length=npe, fill=0)
    var rm = Array[Scalar[DTYPE], 9](fill=ZERO)
    var cell = -1
    for mo in range(nmodes):
        var fe = mode_cell[mo]
        if fe != cell:
            # a new cell: its nodes and its rotation (the passive force's)
            cell = fe
            var ci = fe // (flex.cy * flex.cz)
            var cj = (fe // flex.cz) % flex.cy
            var ck = fe % flex.cz
            var local = 0
            for li in range(order + 1):
                for lj in range(order + 1):
                    for lk in range(order + 1):
                        var g = (
                            (ci * order + li) * ny * nz
                            + (cj * order + lj) * nz
                            + (ck * order + lk)
                        )
                        idx[local] = g
                        for r in range(3):
                            xe[3 * local + r] = xpos[3 * g + r]
                        local += 1
            var g_lo = (ci * order) * ny * nz + (cj * order) * nz + ck * order
            var g_hi = (
                ((ci + 1) * order) * ny * nz
                + ((cj + 1) * order) * nz
                + (ck + 1) * order
            )
            var dref = Array[Scalar[DTYPE], 3](fill=ZERO)
            for r in range(3):
                dref[r] = flex.node0[3 * g_hi + r] - flex.node0[3 * g_lo + r]
            var iters = 0
            var q = flex_cell_rotation[DTYPE](order, xe, dref, iters)
            rm = quat_to_mat9[DTYPE](q)
        # R' l on each node: world[r] = sum_c rm[3c + r] * l[c]
        for n in range(npe):
            var l0 = modes[mo * nd + 3 * n]
            var l1 = modes[mo * nd + 3 * n + 1]
            var l2 = modes[mo * nd + 3 * n + 2]
            nodes[mo * npe + n] = idx[n]
            for r in range(3):
                vals[mo * nd + 3 * n + r] = (
                    rm[r] * l0 + rm[3 + r] * l1 + rm[6 + r] * l2
                )


def flex_metric_rows[DTYPE: DType](
    flex: FlexInterp[DTYPE],
    modes: List[Scalar[DTYPE]],
    mode_cell: List[Int],
    xpos: List[Scalar[DTYPE]],
    mut rows: List[Scalar[DTYPE]],
):
    """The modes rotated for the state `xpos` (the nodes' world positions, 3
    per node): `rows` is OVERWRITTEN with one row of `3 * node_count()`
    entries per mode, so that `sum rows' rows` is the corotated stiffness
    `K` in node space (`flex_metric_rows_sparse`, scattered)."""
    var vals = List[Scalar[DTYPE]]()
    var nodes = List[Int]()
    flex_metric_rows_sparse[DTYPE](flex, modes, mode_cell, xpos, vals, nodes)
    var npe = flex.nodes_per_cell()
    var nn = flex.node_count()
    var nmodes = len(mode_cell)
    rows.clear()
    rows.resize(nmodes * 3 * nn, Scalar[DTYPE](0))
    for mo in range(nmodes):
        for n in range(npe):
            var g = nodes[mo * npe + n]
            for r in range(3):
                rows[mo * 3 * nn + 3 * g + r] = vals[mo * 3 * npe + 3 * n + r]
