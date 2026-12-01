"""A flex under `integrator="discrete"`, step for step against MuJoCo 4.0.1.

WHAT IS HELD

The flex's stiffness in the step's metric (`flex/metric.mojo`): under
`discrete` MuJoCo takes the elastic force of an interpolated flex at the END
of the step, linearised, and its damper implicitly,

    Mtilde = M + (h^2 + h*damping) K,     qfrc = qfrc_smooth - h K qvel

with `K` the stiffness corotated at the state the step starts from. Here it
enters the Newton solve as rows (one per stiffness mode of each cell), with
the contact rows of the flex beside them, themselves implicit under
`discrete`. Compared: every node's position and velocity after every step,
and the number of contacts of every step.

⚠ BOTH SIDES RUN AT `tolerance="1e-14"`, AND FOR MuJoCo THAT IS NOT A
DETAIL. With a flex in the metric MuJoCo solves `Mtilde qacc_smooth = qfrc`
by conjugate gradient to a RELATIVE residual of `opt.tolerance`
(`mj_effSolve`): at the default 1e-8 its own `qacc_smooth` is 1.7e-06 from
the solution of that system on a scene like these (`discrete_reading.py` in
the notes). `test_the_default_tolerance_is_mujocos_residual` measures what
that leaves after a rollout: MuJoCo at 1e-8 against MuJoCo at 1e-14.

⚠ THE NEGATIVE CONTROL IS IN EVERY CASE. The same scene is stepped by
MuJoCo's Euler: the two integrators must differ by orders of magnitude more
than the bound, or the metric is not exercised (a soft flex at a small step
is the same motion under both).

The two sides are built as in `test_flex_contact_step_vs_mujoco`.

Run with:
    pixi run mojo run -I . tests/physics3d/test_flex_discrete_vs_mujoco.mojo
"""

from std.math import abs
from std.python import Python, PythonObject
from std.testing import assert_true, TestSuite

from noeira.physics3d.fields import Model, Data, DynDims
from noeira.physics3d.types import ConeType
from noeira.physics3d.parser.full_parser import parse_xml_full
from noeira.physics3d.parser.runtime_load import (
    dims_from_flat,
    build_model_runtime,
    spec_fields_runtime,
)
from noeira.physics3d.integrator.euler import EulerIntegrator
from noeira.physics3d.gpu.constants import META_IDX_NUM_CONTACTS
from noeira.physics3d.flex import (
    FlexInterp,
    FlexNodes,
    FlexBody,
    FlexWorld,
    flex_interp_passive,
    flex_stiffness_modes,
    flex_metric_rows,
)

comptime DT = DType.float64
comptime S = Scalar[DT]

comptime PY = String("""
import numpy as np
def nodes_of(m):
    nn = int(m.flex_nodenum[0])
    return [int(b) for b in m.flex_nodebodyid[:nn]]
def plain_xml(m, cone):
    nb = set(nodes_of(m))
    o = m.opt
    s = ('<mujoco>\\\\n  <option timestep="%r" integrator="Euler" cone="%s" impratio="%r" gravity="%r %r %r"'
         ' tolerance="%r" iterations="%d" ccd_tolerance="%r" ccd_iterations="%d"/>\\\\n  <worldbody>\\\\n') % (
        float(o.timestep), cone, float(o.impratio), float(o.gravity[0]), float(o.gravity[1]), float(o.gravity[2]),
        float(o.tolerance), int(o.iterations), float(o.ccd_tolerance), int(o.ccd_iterations))
    for g in range(m.ngeom):
        assert m.geom_bodyid[g] == 0 and m.geom_type[g] in (0, 2, 3, 4, 5, 6), "planes, spheres, capsules, ellipsoids, cylinders and boxes of the world are written"
        p = m.geom_pos[g]; q = m.geom_quat[g]; f = m.geom_friction[g]; sr = m.geom_solref[g]; si = m.geom_solimp[g]
        z = m.geom_size[g]
        shape = {0: 'type="plane" size="3 3 .1"', 2: 'type="sphere" size="%r"' % float(z[0]),
                 3: 'type="capsule" size="%r %r"' % (float(z[0]), float(z[1])),
                 4: 'type="ellipsoid" size="%r %r %r"' % (float(z[0]), float(z[1]), float(z[2])),
                 5: 'type="cylinder" size="%r %r"' % (float(z[0]), float(z[1])),
                 6: 'type="box" size="%r %r %r"' % (float(z[0]), float(z[1]), float(z[2]))}[int(m.geom_type[g])]
        s += ('    <geom ' + shape + ' pos="%r %r %r" quat="%r %r %r %r" friction="%r %r %r" margin="%r" gap="%r"'
              ' condim="%d" priority="%d" contype="%d" conaffinity="%d" solref="%r %r" solimp="%r %r %r %r %r"/>\\\\n') % (
            float(p[0]), float(p[1]), float(p[2]), float(q[0]), float(q[1]), float(q[2]), float(q[3]),
            float(f[0]), float(f[1]), float(f[2]), float(m.geom_margin[g]), float(m.geom_gap[g]),
            int(m.geom_condim[g]), int(m.geom_priority[g]), int(m.geom_contype[g]), int(m.geom_conaffinity[g]),
            float(sr[0]), float(sr[1]), float(si[0]), float(si[1]), float(si[2]), float(si[3]), float(si[4]))
    for b in range(1, m.nbody):
        p = m.body_pos[b]; i = m.body_inertia[b]
        s += '    <body pos="%r %r %r">\\\\n      <inertial pos="0 0 0" mass="%r" diaginertia="%r %r %r"/>\\\\n' % (
            float(p[0]), float(p[1]), float(p[2]), float(m.body_mass[b]), float(i[0]), float(i[1]), float(i[2]))
        assert b in nb
        s += ('      <joint type="slide" axis="1 0 0"/>\\\\n      <joint type="slide" axis="0 1 0"/>\\\\n'
              '      <joint type="slide" axis="0 0 1"/>\\\\n    </body>\\\\n')
    return s + '  </worldbody>\\\\n</mujoco>\\\\n'
def squash(m, d, a, b, lift, s):
    # the flex squashed onto a tilted plane through its centre: every tetrahedron flat
    nb = m.flex_nodebodyid[:m.flex_nodenum[0]]
    p0 = m.body_pos[nb]
    c = p0.mean(axis=0)
    for i, bid in enumerate(nb):
        adr = m.jnt_qposadr[m.body_jntadr[bid]]
        d.qpos[adr + 2] = lift - (1 - s) * (p0[i, 2] - c[2]) + a * (p0[i, 0] - c[0]) + b * (p0[i, 1] - c[1])
def assumptions(m):
    nb = np.array(nodes_of(m)); nn = len(nb)
    return bool(m.nflex == 1 and m.flex_centered[0] and m.nv == 3 * nn and m.nq == m.nv and m.nbody == nn + 1
                and np.all(nb == np.arange(1, nn + 1)) and np.all(m.body_parentid[1:] == 0)
                and np.all(m.jnt_type == 2) and np.allclose(m.jnt_axis.reshape(-1, 3, 3), np.eye(3))
                and np.all(m.body_quat[1:] == np.array([1.0, 0, 0, 0])) and np.all(m.body_ipos[1:] == 0)
                and np.all(m.body_pos[1:] == m.flex_node0[:nn]) and np.all(m.qpos0 == 0)
                and np.all(m.dof_damping == 0) and np.all(m.jnt_stiffness == 0) and np.all(m.dof_armature == 0)
                and np.all(m.geom_solmix == 1) and np.all(m.flex_solmix == 1))
""")

# Measured with the routines in place, both sides at tolerance 1e-14:
# positions 4e-15 to 1.4e-14, velocities 4e-14 to 2.2e-13, and 1.1e-12 and
# 9.3e-12 on the six cells (see `test_several_cells`).
comptime TOL: Float64 = 1e-11


def _floats(o: PythonObject) raises -> List[S]:
    var n = Int(py=o.size)
    var l = o.flatten().tolist()
    var out = List[S](capacity=n)
    for i in range(n):
        out.append(S(Float64(py=l[i])))
    return out^


def _ints(o: PythonObject) raises -> List[Int]:
    var n = Int(py=o.size)
    var l = o.flatten().tolist()
    var out = List[Int](capacity=n)
    for i in range(n):
        out.append(Int(py=l[i]))
    return out^


def _case[CONE: Int](
    label: String, plane_attr: String, flexcomp: String, steps: Int,
    geom: String = "", h: String = "2e-3", min_modes: Int = 18, tol: Float64 = TOL,
    tolerance: String = "1e-14", at_least: Float64 = 0.0, max_contacts: Int = 128,
    free_only: Bool = False,
) raises:
    var mujoco = Python.import_module("mujoco")
    var np = Python.import_module("numpy")
    var ns = Python.dict()
    _ = Python.evaluate("exec")(PY, ns)
    var cone = String("pyramidal")
    comptime if CONE == ConeType.ELLIPTIC:
        cone = String("elliptic")
    var scene = (
        String('<mujoco>\n  <option solver="Newton" timestep="') + h + '" integrator="INTEGRATOR" cone="' + cone
        + '" tolerance="' + tolerance + '" iterations="500"/>\n  <size memory="20M"/>\n  <worldbody>\n'
        + '    <geom name="floor" type="plane" size="3 3 .1" pos="0.3 -0.2 0.15" euler="6 -9 0" ' + plane_attr + '/>\n'
        + geom + flexcomp + '  </worldbody>\n</mujoco>\n'
    )
    var mm = mujoco.MjModel.from_xml_string(scene.replace("INTEGRATOR", "discrete"))
    var md = mujoco.MjData(mm)
    # the negative control: the same scene under MuJoCo's Euler
    var me_ = mujoco.MjModel.from_xml_string(scene.replace("INTEGRATOR", "Euler"))
    var de_ = mujoco.MjData(me_)
    assert_true(Bool(py=ns["assumptions"](mm)), "MuJoCo's compiled flex is not what this fixture assumes")
    var nn = Int(py=mm.flex_nodenum[0])
    var nv = Int(py=mm.nv)

    var xml = String(py=ns["plain_xml"](mm, cone))
    var fmd = parse_xml_full(xml, String("."))
    var dims = dims_from_flat(fmd, max_contacts=max_contacts, nmesh_verts=8)
    assert_true(dims.get_nv() == nv, "the plain model does not have MuJoCo's nv")
    var m = Model[DT, DynDims](dims)
    build_model_runtime[DT](fmd, dims, m)
    var sf = spec_fields_runtime[DT](fmd, dims, m)
    var d = Data[DT, DynDims, 1](dims)

    var qadr = List[Int](capacity=nn)
    var dofadr = List[Int](capacity=nn)
    var node_body = List[Int](capacity=nn)
    for i in range(nn):
        qadr.append(3 * i)
        dofadr.append(3 * i)
        node_body.append(Int(py=mm.flex_nodebodyid[i]))
    var body = FlexBody[DT](
        FlexNodes[DT](
            FlexInterp[DT](
                Int(py=mm.flex_interp[0]),
                Int(py=mm.flex_cellnum[0][0]),
                Int(py=mm.flex_cellnum[0][1]),
                Int(py=mm.flex_cellnum[0][2]),
                S(Float64(py=mm.flex_damping[0])),
                _floats(mm.flex_node0),
                _floats(mm.flex_stiffness),
            ),
            qadr^,
            dofadr^,
        ),
        node_body^,
        _floats(mm.flex_vert0),
        _ints(mm.flex_vertcell),
        _ints(mm.flex_elem),
        _ints(mm.flex_elemlayer),
        Int(py=mm.flex_activelayers[0]),
        S(Float64(py=mm.flex_radius[0])),
        S(Float64(py=mm.flex_margin[0])),
        S(Float64(py=mm.flex_gap[0])),
        Int(py=mm.flex_condim[0]),
        Int(py=mm.flex_priority[0]),
        Int(py=mm.flex_contype[0]),
        Int(py=mm.flex_conaffinity[0]),
        _floats(mm.flex_friction),
        _floats(mm.flex_solref),
        _floats(mm.flex_solimp),
    )

    var integ = EulerIntegrator[
        DT, DynDims, CONE, 1, "newton", MAX_CONDIM=3, NOSLIP_ITER=0,
        CRBA_TREEWALK=True, FLEX=FlexWorld[DT], DISCRETE=True,
    ](dims)
    integ.flex.add(body^)

    for i in range(nv):
        var v = 0.3 * Float64(py=np.sin(1.7 * Float64(i)))
        md.qvel[i] = v
        de_.qvel[i] = v
        d.qvel.data[i] = S(v)
        d.qpos.data[i] = sf.qpos0.data[i]

    var worst_q = 0.0
    var worst_v = 0.0
    var first_bad = -1
    var steps_touching = 0
    var most_con = 0
    var count_mismatch = 0
    var first_count_mismatch = -1
    var lowest = 1e9
    var z_end = 0.0
    var most_tangential = 0.0
    var most_candidates = 0
    var on_elements = 0
    var on_vertices = 0
    var positive = 0
    var most_modes = 0
    var euler_apart = 0.0
    var per_geom = List[Int](length=Int(py=mm.ngeom), fill=0)
    var cf = np.zeros(6)
    for s in range(steps):
        for i in range(nv):
            d.qfrc.data[i] = S(0)
        integ.flex.apply_passive[DynDims, 1](d)
        integ.step["cpu"](d, m)
        if integ.flex.ncand > most_candidates:
            most_candidates = integ.flex.ncand
        if integ.flex.metric_row_count() > most_modes:
            most_modes = integ.flex.metric_row_count()
        mujoco.mj_step(mm, md)
        mujoco.mj_step(me_, de_)
        var eq_ = md.qpos.flatten().tolist()
        var ee_ = de_.qpos.flatten().tolist()
        for i in range(nv):
            var de = abs(Float64(py=eq_[i]) - Float64(py=ee_[i]))
            # (an Euler run that blew up counts as different)
            if not (de <= euler_apart):
                euler_apart = de
        var nc_mj = Int(py=md.ncon)
        var nc = Int(Float64(d.meta.data[META_IDX_NUM_CONTACTS]))
        if nc != nc_mj:
            count_mismatch += 1
            if first_count_mismatch < 0:
                first_count_mismatch = s
        if nc_mj > 0:
            steps_touching += 1
        if nc_mj > most_con:
            most_con = nc_mj
        for c in range(nc_mj):
            if Float64(py=md.contact[c].dist) > 0.0:
                positive += 1
            per_geom[Int(py=md.contact[c].geom[0])] += 1
            if Int(py=md.contact[c].elem[1]) >= 0:
                on_elements += 1
            else:
                on_vertices += 1
            if c == 0:
                mujoco.mj_contactForce(mm, md, 0, cf)
                var ft = abs(Float64(py=cf[1])) + abs(Float64(py=cf[2]))
                if ft > most_tangential:
                    most_tangential = ft
        var mq = md.qpos.flatten().tolist()
        var mv = md.qvel.flatten().tolist()
        var zmean = 0.0
        for i in range(nv):
            var eq = abs(Float64(d.qpos.data[i]) - Float64(py=mq[i]))
            var ev = abs(Float64(d.qvel.data[i]) - Float64(py=mv[i]))
            if eq > worst_q:
                worst_q = eq
            if ev > worst_v:
                worst_v = ev
            if first_bad < 0 and (eq > tol or ev > tol):
                first_bad = s
            if i % 3 == 2:
                zmean += Float64(py=mq[i])
        zmean = zmean / Float64(nn)
        if zmean < lowest:
            lowest = zmean
        z_end = zmean

    print(" ", label, cone, "| h", h, "| steps", steps, "touching", steps_touching, "contacts up to", most_con,
          "| worst |d qpos|", worst_q, " worst |d qvel|", worst_v)
    print("    first step past the bound", first_bad, "| steps with another contact count", count_mismatch,
          "(first", first_count_mismatch, ") | stiffness rows", most_modes,
          "| MuJoCo's Euler ends this far from its discrete:", euler_apart)
    print("    largest tangential force on a contact", most_tangential, "| contacts on elements", on_elements,
          "| on vertices", on_vertices)
    assert_true(most_modes >= min_modes, "the flex's stiffness gave fewer rows than its cells have modes")
    assert_true(
        not (euler_apart <= 1000.0 * TOL),
        "Euler and discrete are the same motion here: the metric is not exercised",
    )
    if free_only:
        assert_true(steps_touching == 0, "this case was meant to stay in the air")
    else:
        assert_true(steps_touching > steps // 8, "the flex hardly touched anything")
        assert_true(steps - steps_touching > steps // 8, "no free flight: the stiffness rows were never alone in the solve")
        assert_true(most_tangential > 0.01, "no friction force in MuJoCo's contacts: the tangent rows are not exercised")
    if geom.byte_length() > 0:
        assert_true(on_elements > 200, "the flex hardly touched the geom over the plane (its elements)")
    assert_true(count_mismatch == 0, "not MuJoCo's number of contacts on some step")
    assert_true(worst_q <= tol, "the nodes' positions are not MuJoCo's")
    assert_true(worst_v <= tol, "the nodes' velocities are not MuJoCo's")
    if at_least > 0.0:
        assert_true(
            worst_v >= at_least,
            "closer to MuJoCo than its own conjugate gradient's residual: has its solve changed?",
        )


comptime ELL = String('    <flexcomp type="ellipsoid" count="8 8 8" spacing=".07 .07 .07" pos="0 0 0.5" dim="3" radius=".001" mass="5" name="a" dof="trilinear"><elasticity young="3e5" poisson="0.3" damping="0.004"/><contact selfcollide="none"/></flexcomp>\n')
comptime GRID = String('    <flexcomp type="grid" count="7 5 9" spacing=".06 .06 .06" pos="0 0 0.5" dim="3" radius=".001" mass="5" name="a" dof="trilinear" cellcount="2 1 3"><elasticity young="3e5" poisson="0.3" damping="0.002"/><contact selfcollide="none"/></flexcomp>\n')
comptime ELL_HIGH = String('    <flexcomp type="ellipsoid" count="8 8 8" spacing=".07 .07 .07" pos="0 0 0.75" dim="3" radius=".01" mass="5" name="a" dof="trilinear"><elasticity young="3e5" poisson="0.3" damping="0.004"/><contact selfcollide="none"/></flexcomp>\n')
comptime QUAD = String('    <flexcomp type="grid" count="8 8 8" spacing=".07 .07 .07" pos="0 0 0.5" dim="3" radius=".001" mass="5" name="a" dof="quadratic"><elasticity young="3e5" poisson="0.2" damping="0.002"/><contact selfcollide="none"/></flexcomp>\n')


def _rows_case(label: String, flexcomp: String, want_per_cell: Int) raises:
    var mujoco = Python.import_module("mujoco")
    var np = Python.import_module("numpy")
    var mm = mujoco.MjModel.from_xml_string(
        String('<mujoco>\n  <size memory="20M"/>\n  <worldbody>\n') + flexcomp + '  </worldbody>\n</mujoco>\n'
    )
    var flex = FlexInterp[DT](
        Int(py=mm.flex_interp[0]),
        Int(py=mm.flex_cellnum[0][0]),
        Int(py=mm.flex_cellnum[0][1]),
        Int(py=mm.flex_cellnum[0][2]),
        S(Float64(py=mm.flex_damping[0])),
        _floats(mm.flex_node0),
        _floats(mm.flex_stiffness),
    )
    var nn = flex.node_count()
    var npe = flex.nodes_per_cell()
    var nd = 3 * npe
    var modes = List[S]()
    var mode_cell = List[Int]()
    var residual = Float64(flex_stiffness_modes[DT](flex, modes, mode_cell))
    # per cell: how many vectors, and what they leave of the matrix
    var cells = 0
    var worst_count_gap = 0
    for fe in range(flex.cell_count()):
        if Float64(flex.stiffness[fe * nd * nd]) != 0.0:
            cells += 1
            var n = 0
            for mo in range(len(mode_cell)):
                if mode_cell[mo] == fe:
                    n += 1
            if abs(Float64(n - want_per_cell)) > Float64(worst_count_gap):
                worst_count_gap = Int(abs(Float64(n - want_per_cell)))
    # a deformed, ROTATED state (0.9 rad about a skew axis) and a velocity
    var c = 0.6216099682706644  # cos 0.9
    var sn = 0.7833269096274834  # sin 0.9
    var ax = 0.2672612419124244
    var ay = 0.5345224838248488
    var az = 0.8017837257372732
    var xn = List[S](length=3 * nn, fill=S(0))
    var vn = List[S](length=3 * nn, fill=S(0))
    for i in range(nn):
        var x = Float64(flex.node0[3 * i]) * (1.0 + 0.05 * Float64(py=np.sin(1.3 * Float64(i))))
        var y = Float64(flex.node0[3 * i + 1]) * (1.0 + 0.04 * Float64(py=np.cos(0.7 * Float64(i))))
        var z = Float64(flex.node0[3 * i + 2]) * (1.0 - 0.03 * Float64(py=np.sin(2.1 * Float64(i))))
        # Rodrigues
        var dt = ax * x + ay * y + az * z
        xn[3 * i] = S(x * c + (ay * z - az * y) * sn + ax * dt * (1.0 - c) + 0.3)
        xn[3 * i + 1] = S(y * c + (az * x - ax * z) * sn + ay * dt * (1.0 - c) - 0.2)
        xn[3 * i + 2] = S(z * c + (ax * y - ay * x) * sn + az * dt * (1.0 - c) + 1.1)
        for r in range(3):
            vn[3 * i + r] = S(Float64(py=np.sin(0.37 * Float64(3 * i + r) + 0.5)))
    var frc = List[S](length=3 * nn, fill=S(0))
    var dmp = List[S](length=3 * nn, fill=S(0))
    _ = flex_interp_passive[DT](flex, xn, vn, frc, dmp)
    var rows = List[S]()
    flex_metric_rows[DT](flex, modes, mode_cell, xn, rows)
    # K v from the rows, against the damping force (- damping K v) of the
    # passive routine, which is held against MuJoCo's qfrc_damper
    var worst = 0.0
    var big = 0.0
    var kv = List[Float64](length=3 * nn, fill=0.0)
    for mo in range(len(mode_cell)):
        var jv = 0.0
        for i in range(3 * nn):
            jv += Float64(rows[mo * 3 * nn + i]) * Float64(vn[i])
        for i in range(3 * nn):
            kv[i] += Float64(rows[mo * 3 * nn + i]) * jv
    var damping = Float64(flex.damping)
    for i in range(3 * nn):
        var e = abs(damping * kv[i] + Float64(dmp[i]))
        if e > worst:
            worst = e
        if abs(Float64(dmp[i])) > big:
            big = abs(Float64(dmp[i]))
    print(" ", label, "| cells with a stiffness", cells, "| vectors", len(mode_cell), "| left of the matrices", residual,
          "| K v from the rows against the damping force: worst", worst, "of", big)
    assert_true(cells > 0 and worst_count_gap == 0, "not the number of stiffness vectors a cell has")
    assert_true(residual <= 1e-12, "the vectors do not rebuild the cell's stiffness")
    assert_true(damping > 0.0 and big > 1.0, "no damping force to compare with")
    assert_true(worst <= 1e-11 * big, "the rotated rows are not the corotated stiffness")


def test_the_rows_are_the_stiffness() raises:
    """`flex_stiffness_modes` and `flex_metric_rows` alone: a cell's
    stiffness as a sum of `l l'` (18 vectors for 24 dofs, 75 for 81: the six
    rigid motions carry none), and the rows rotated for a deformed and
    rotated state, whose `sum J'J v` must be the `K v` of the passive
    routine's damping force (held against MuJoCo's `qfrc_damper` by
    `test_flex_interp_passive_vs_mujoco`)."""
    print("--- flex under discrete: the stiffness as rows ---")
    _rows_case("one trilinear cell", ELL, 18)
    _rows_case("grid 2 1 3", GRID, 18)
    _rows_case("a quadratic cell", QUAD, 75)


def test_one_cell_pyramidal() raises:
    print("--- flex under discrete: one trilinear cell, pyramidal ---")
    _case[ConeType.PYRAMIDAL]("ellipsoid", 'friction="0.7 0.01 0.001"', ELL, 500)


def test_one_cell_elliptic() raises:
    print("--- flex under discrete: one trilinear cell, elliptic ---")
    _case[ConeType.ELLIPTIC]("ellipsoid", 'friction="0.7 0.01 0.001"', ELL, 500)


def test_several_cells() raises:
    """Six cells: 108 stiffness rows, nodes shared between cells.

    ⚠ HELD AT 1e-10, AND THE FIGURE IS THE SCENE'S. This case ends 9.3e-12
    from MuJoCo in velocity, the same at tolerance 1e-14 and at 1e-16 on
    both sides, so it is not the solvers' stopping rule. MuJoCo against
    ITSELF from an initial velocity moved by one unit in the last place
    (3e-17) ends 3.6e-13 away: the scene multiplies a last-bit difference by
    1e4 over these 500 steps, and the two engines differ by a last bit at
    every step (the conjugate gradient's residual on MuJoCo's side, the
    factorised stiffness rows here). The one-cell scenes multiply by 1e3."""
    print("--- flex under discrete: several cells ---")
    _case[ConeType.ELLIPTIC]("grid 2 1 3", 'friction="0.7 0.01 0.001"', GRID, 500, "", "2e-3", 108, 1e-10)


def test_more_stiffness_rows_than_the_other_rows_leave_room_for() raises:
    """80 cells: 1,440 stiffness rows on 450 dofs. The Newton legs size their
    row arrays by a budget (contacts, limits, friction loss, tendons,
    equalities) to which the provider's rows are added; a flex of few cells
    fits in what the other kinds leave unused, so a budget that forgot the
    flex's rows would go unseen there and DROP rows here, in silence (the
    capacity guard skips what does not fit). With 8 contact slots the other
    kinds leave room for 1,382 rows. 30 steps in the air."""
    print("--- flex under discrete: more stiffness rows than the rest of the budget ---")
    _case[ConeType.PYRAMIDAL](
        "grid 5 4 4", 'friction="0.7 0.01 0.001"',
        String('    <flexcomp type="grid" count="11 9 9" spacing=".04 .04 .04" pos="0 0 1.5" dim="3" radius=".001" mass="5" name="a" dof="trilinear" cellcount="5 4 4"><elasticity young="3e5" poisson="0.3" damping="0.002"/><contact selfcollide="none"/></flexcomp>\n'),
        30, "", "2e-3", 1440, 1e-10, "1e-14", 0.0, 8, True,
    )


def test_at_mujocos_default_tolerance() raises:
    """What a rollout compared with MuJoCo at its DEFAULT tolerance shows,
    measured so that it is known: both sides at `tolerance="1e-8"`. MuJoCo
    then stops its conjugate gradient for `qacc_smooth` at a relative
    residual of 1e-8, where this engine solves the same system directly, and
    the two rollouts end 4.0e-08 apart in velocity (2.8e-09 in position),
    against 9.3e-12 when both run at 1e-14. (MuJoCo at 1e-8 is itself
    2.7e-06 from MuJoCo at 1e-14 on this scene, `discrete_tolerance.py` in
    the notes: most of that is the Newton solver's own stopping rule, which
    this engine's follows step for step.) Held within 1e-6; and held ABOVE
    1e-9, so that a MuJoCo whose solve became exact, or a change here that
    made the two agree by accident, is seen."""
    print("--- flex under discrete: at MuJoCo's default tolerance ---")
    _case[ConeType.ELLIPTIC](
        "grid 2 1 3", 'friction="0.7 0.01 0.001"', GRID, 500, "", "2e-3", 108, 1e-6, "1e-8", 1e-9,
    )


def test_a_quadratic_cell() raises:
    """27 nodes, 81 dofs, 75 stiffness rows."""
    print("--- flex under discrete: a quadratic cell ---")
    _case[ConeType.PYRAMIDAL]("quadratic grid", 'friction="0.7 0.01 0.001"', QUAD, 400, "", "2e-3", 75)


def test_onto_a_box() raises:
    """The contact rows of the flex's tetrahedra, implicit under `discrete`,
    beside its stiffness rows."""
    print("--- flex under discrete: onto a box ---")
    _case[ConeType.ELLIPTIC](
        "ellipsoid", 'friction="0.7 0.01 0.001"', ELL_HIGH, 500,
        '    <geom type="box" size=".12 .2 .08" pos="0.05 -0.03 0.3" euler="20 35 10" friction="0.7 0.01 0.001"/>\n',
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
