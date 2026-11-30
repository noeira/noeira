"""A step of an interpolated flex with no contact, against MuJoCo 4.0.1.

WHAT IS HELD

That this engine's Euler step, fed the flex's passive force by
`apply_flex_passive`, moves the flex's nodes as MuJoCo moves them: positions
and velocities after every step of a rollout in which the flex is kicked,
turns, stretches and vibrates while it falls.

HOW THE TWO SIDES ARE BUILT, and why they are not the same file. MuJoCo
compiles `<flexcomp dof="trilinear">`. This engine's loader has no flexcomp
compiler, so the test writes, from MuJoCo's COMPILED model, the plain MJCF of
what the flex's degrees of freedom are: one body per node at the node's rest
position, a point mass, three slide joints along the world axes. That file is
loaded by this engine's own loader, and the flex's constant arrays
(`flex_node0`, `flex_stiffness`, `flex_damping`, `flex_cellnum`) are handed to
`FlexNodes` as MuJoCo compiled them.

So this file holds the STEP: the loader on bodies with three slides, the mass
matrix, the bias, the place the force enters, the integration. It does not
hold the compiler, and `test_flex_interp_passive_vs_mujoco` holds the force.

NO CONTACT: the scene has nothing to touch, and the plain model has no geom.
MuJoCo's flex has its collision elements; `ncon` is asserted to stay 0.

NON-VACUITY. A flex in free fall in its rest shape has no elastic force and
would be matched by any engine that integrates gravity. Each case asserts
that the elastic force was large, that the nodes moved against each other,
and that some cell turned.

Run with:
    pixi run mojo run -I . tests/physics3d/test_flex_step_vs_mujoco.mojo
"""

from std.math import abs
from std.python import Python, PythonObject
from std.testing import assert_true, TestSuite

from noeira.physics3d.fields import Model, Data, DynDims
from noeira.physics3d.parser.full_parser import parse_xml_full
from noeira.physics3d.parser.runtime_load import (
    dims_from_flat,
    build_model_runtime,
    spec_fields_runtime,
)
from noeira.physics3d.studio.stepping import StudioIntegPyr
from noeira.physics3d.flex import FlexInterp, FlexNodes, apply_flex_passive

comptime DT = DType.float64
comptime S = Scalar[DT]

comptime HEAD = String("""<mujoco>
  <option timestep="1e-3" integrator="Euler"/>
  <size memory="20M"/>
  <worldbody>
""")
# A rigid body on a free joint, declared BEFORE the flex: the flex's nodes
# then start at body 2, at dof 6 and at qpos 7, three addresses that are all
# 1, 0 and 0 less (and equal to each other) when the flex is alone.
comptime RIGID = String("""    <body pos="0.8 0.6 1.2">
      <freejoint/>
      <inertial pos="0 0 0" mass="0.3" diaginertia="1e-3 2e-3 3e-3"/>
    </body>
""")
comptime TAIL = String("""  </worldbody>
</mujoco>
""")

comptime PY = String("""
import numpy as np
def nodes_of(m):
    nn = int(m.flex_nodenum[0])
    return [int(b) for b in m.flex_nodebodyid[:nn]]
def plain_xml(m):
    # a flex node: rest position, point mass, three slides on the world axes;
    # any other body: its inertial and a free joint
    nb = set(nodes_of(m))
    s = '<mujoco>\\n  <option timestep="%r" integrator="Euler" gravity="%r %r %r"/>\\n  <worldbody>\\n' % (
        float(m.opt.timestep), float(m.opt.gravity[0]), float(m.opt.gravity[1]), float(m.opt.gravity[2]))
    for b in range(1, m.nbody):
        p = m.body_pos[b]; i = m.body_inertia[b]
        s += '    <body pos="%r %r %r">\\n      <inertial pos="0 0 0" mass="%r" diaginertia="%r %r %r"/>\\n' % (
            float(p[0]), float(p[1]), float(p[2]), float(m.body_mass[b]), float(i[0]), float(i[1]), float(i[2]))
        if b in nb:
            s += ('      <joint type="slide" axis="1 0 0"/>\\n      <joint type="slide" axis="0 1 0"/>\\n'
                  '      <joint type="slide" axis="0 0 1"/>\\n    </body>\\n')
        else:
            s += '      <freejoint/>\\n    </body>\\n'
    return s + '  </worldbody>\\n</mujoco>\\n'
def assumptions(m):
    nb = np.array(nodes_of(m)); nn = len(nb)
    ok = bool(m.nflex == 1 and m.flex_centered[0] and np.all(m.body_parentid[1:] == 0)
              and np.all(m.body_quat[1:] == np.array([1.0, 0, 0, 0])) and np.all(m.body_ipos[1:] == 0)
              and np.all(m.body_iquat[1:] == np.array([1.0, 0, 0, 0]))
              and np.all(m.body_pos[nb] == m.flex_node0[:nn])
              and np.all(m.dof_damping == 0) and np.all(m.jnt_stiffness == 0) and np.all(m.dof_armature == 0))
    for b in nb:
        j = m.body_jntadr[b]
        ok = ok and bool(m.body_jntnum[b] == 3 and np.all(m.jnt_type[j:j + 3] == 2)
                         and np.all(m.jnt_axis[j:j + 3] == np.eye(3))
                         and np.all(m.qpos0[m.jnt_qposadr[j]:m.jnt_qposadr[j] + 3] == 0)
                         and np.all(m.jnt_qposadr[j:j + 3] == m.jnt_qposadr[j] + np.arange(3))
                         and np.all(m.jnt_dofadr[j:j + 3] == m.body_dofadr[b] + np.arange(3)))
    for b in range(1, m.nbody):
        if b not in set(nb.tolist()):
            ok = ok and bool(m.body_jntnum[b] == 1 and m.jnt_type[m.body_jntadr[b]] == 0)
    return ok
def qadr(m, b):
    return int(m.jnt_qposadr[m.body_jntadr[b]])
""")

# Measured with the routines in place, 400 steps: positions 2e-16 to 2.4e-15,
# velocities 6e-15 (trilinear) and 2.6e-13 (the quadratic cell, whose forces
# are ten times larger).
comptime TOL: Float64 = 1e-11


def _floats(o: PythonObject) raises -> List[S]:
    var n = Int(py=o.size)
    var l = o.flatten().tolist()
    var out = List[S](capacity=n)
    for i in range(n):
        out.append(S(Float64(py=l[i])))
    return out^


def _case(label: String, flexcomp: String, steps: Int, rigid: Bool = False) raises:
    var mujoco = Python.import_module("mujoco")
    var np = Python.import_module("numpy")
    var ns = Python.dict()
    _ = Python.evaluate("exec")(PY, ns)
    var scene = HEAD
    if rigid:
        scene += RIGID
    var mm = mujoco.MjModel.from_xml_string(scene + flexcomp + TAIL)
    var md = mujoco.MjData(mm)
    assert_true(
        Bool(py=ns["assumptions"](mm)),
        "MuJoCo's compiled flex is not what this fixture assumes (one centred flex,"
        " a body per node at its rest position on three world-axis slides, no joint"
        " spring, damper or armature; any other body on a free joint)",
    )
    var nn = Int(py=mm.flex_nodenum[0])
    var nv = Int(py=mm.nv)
    var nq = Int(py=mm.nq)
    var node_body = ns["nodes_of"](mm)

    # this engine's side: the plain model through its own loader
    var xml = String(py=ns["plain_xml"](mm))
    var fmd = parse_xml_full(xml, String("."))
    var dims = dims_from_flat(fmd, max_contacts=8, nmesh_verts=8)
    assert_true(dims.get_nv() == nv and dims.get_nq() == nq, "the plain model does not have MuJoCo's nq and nv")
    var m = Model[DT, DynDims](dims)
    build_model_runtime[DT](fmd, dims, m)
    var sf = spec_fields_runtime[DT](fmd, dims, m)
    var d = Data[DT, DynDims, 1](dims)

    var adr = List[Int](capacity=nn)
    var adr2 = List[Int](capacity=nn)
    for i in range(nn):
        adr.append(Int(py=ns["qadr"](mm, node_body[i])))
        adr2.append(Int(py=mm.body_dofadr[node_body[i]]))
    if rigid:
        assert_true(adr[0] == 7 and adr2[0] == 6, "the rigid body did not shift the flex's addresses")
    var nodes = FlexNodes[DT](
        FlexInterp[DT](
            Int(py=mm.flex_interp[0]),
            Int(py=mm.flex_cellnum[0][0]),
            Int(py=mm.flex_cellnum[0][1]),
            Int(py=mm.flex_cellnum[0][2]),
            S(Float64(py=mm.flex_damping[0])),
            _floats(mm.flex_node0),
            _floats(mm.flex_stiffness),
        ),
        adr^,
        adr2^,
    )

    # the same kick on both sides: every node its own velocity, so the flex
    # stretches, shears and turns
    for i in range(nv):
        var v = 2.0 * Float64(py=np.sin(1.7 * Float64(i)))
        md.qvel[i] = v
        d.qvel.data[i] = S(v)
    for i in range(nq):
        d.qpos.data[i] = sf.qpos0.data[i]
        assert_true(Float64(sf.qpos0.data[i]) == Float64(py=mm.qpos0[i]), "the plain model's qpos0 is not MuJoCo's")
    # A FORCE THAT IS NOT THE FLEX'S, the same on both sides and constant: the
    # flex's force has to be ADDED to what `qfrc` already holds.
    var applied = List[Float64](capacity=nv)
    for i in range(nv):
        applied.append(0.05 * Float64(py=np.cos(0.9 * Float64(i))))
        md.qfrc_applied[i] = applied[i]

    var integ = StudioIntegPyr(dims)
    var worst_q = 0.0
    var worst_v = 0.0
    var worst_f = 0.0
    var big_f = 0.0
    var big_q = 0.0
    var most_iters = 0
    var most_con = 0
    var first_bad = -1
    for s in range(steps):
        for i in range(nv):
            d.qfrc.data[i] = S(applied[i])
        var iters = apply_flex_passive[DT, DynDims, 1](nodes, d)
        if iters > most_iters:
            most_iters = iters
        integ.step["cpu"](d, m)
        mujoco.mj_step(mm, md)
        # MuJoCo's passive forces after the step are those of the state the step started from
        var qs = md.qfrc_spring.flatten().tolist()
        var mq = md.qpos.flatten().tolist()
        var mv = md.qvel.flatten().tolist()
        for i in range(nn):
            for r in range(3):
                var fs = Float64(py=qs[nodes.dofadr[i] + r])
                var ef = abs(Float64(nodes.frc[3 * i + r]) - fs)
                if ef > worst_f:
                    worst_f = ef
                if abs(fs) > big_f:
                    big_f = abs(fs)
        for i in range(nq):
            var q = Float64(py=mq[i])
            var eq = abs(Float64(d.qpos.data[i]) - q)
            if eq > worst_q:
                worst_q = eq
            if abs(q) > big_q:
                big_q = abs(q)
            if first_bad < 0 and eq > TOL:
                first_bad = s
        for i in range(nv):
            var ev = abs(Float64(d.qvel.data[i]) - Float64(py=mv[i]))
            if ev > worst_v:
                worst_v = ev
            if first_bad < 0 and ev > TOL:
                first_bad = s
        var nc = Int(py=md.ncon)
        if nc > most_con:
            most_con = nc

    print(" ", label, "| nodes", nn, "steps", steps, "| worst |d qpos|", worst_q, " worst |d qvel|", worst_v)
    print("    elastic force: worst", worst_f, "of", big_f, "| largest displacement", big_q,
          "| rotation iterations up to", most_iters, "| first step past the bound", first_bad)
    assert_true(most_con == 0, "MuJoCo's flex touched something: this file is about a step without contact")
    assert_true(big_f > 5.0, "the elastic force stayed small: the rollout is a free fall")
    assert_true(most_iters > 10, "no cell turned")
    assert_true(worst_q <= TOL, "the nodes' positions are not MuJoCo's")
    assert_true(worst_v <= TOL, "the nodes' velocities are not MuJoCo's")


comptime ELAST_SOFT = String('<elasticity young="1e3" poisson="0.49" damping="0.1"/><contact selfcollide="none"/></flexcomp>')
comptime ELAST_MID = String('<elasticity young="2e3" poisson="0.3" damping="0.05"/><contact selfcollide="none"/></flexcomp>')
comptime ELAST_STIFF = String('<elasticity young="1e4" poisson="0.1" damping="0.0001"/><contact selfcollide="none"/></flexcomp>')


def test_one_trilinear_cell() raises:
    print("--- flex step: one trilinear cell ---")
    _case(
        "ellipsoid",
        String('<flexcomp type="ellipsoid" count="8 8 8" spacing=".07 .07 .07" pos="0 0 1" dim="3" radius=".001" mass="5" name="a" dof="trilinear">')
        + ELAST_SOFT,
        400,
    )


def test_several_trilinear_cells() raises:
    print("--- flex step: several trilinear cells ---")
    _case(
        "grid 2 1 3",
        String('<flexcomp type="grid" count="7 5 9" spacing=".06 .06 .06" pos="0 0 1" dim="3" radius=".001" mass="5" name="a" dof="trilinear" cellcount="2 1 3">')
        + ELAST_MID,
        400,
    )


def test_a_rigid_body_beside_the_flex() raises:
    """The real shape of a scene: something else in the state before the
    flex. Its free joint has seven positions and six velocities, so the
    nodes' addresses in `qpos` and in `qvel` differ, from each other and from
    three times the node index."""
    print("--- flex step: a rigid body beside the flex ---")
    _case(
        "rigid + grid 2 1 3",
        String('<flexcomp type="grid" count="7 5 9" spacing=".06 .06 .06" pos="0 0 1" dim="3" radius=".001" mass="5" name="a" dof="trilinear" cellcount="2 1 3">')
        + ELAST_MID,
        400,
        True,
    )


def test_one_quadratic_cell() raises:
    print("--- flex step: one quadratic cell ---")
    _case(
        "grid",
        String('<flexcomp type="grid" count="8 8 8" spacing=".07 .07 .07" pos="0 0 1" dim="3" radius=".001" mass="5" name="a" dof="quadratic">')
        + ELAST_STIFF,
        400,
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
