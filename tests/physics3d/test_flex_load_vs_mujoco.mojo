"""A flex loaded from MJCF by this engine alone, step for step against MuJoCo
4.0.1 loading the same text.

WHAT IS HELD

The whole chain with no array of MuJoCo's in it: `expand_mjcf` turns the
`<flexcomp>` into its node bodies, the loader builds the model from them,
`flexcomps_of_mjcf` and `add_flexes` compile the flex (cells, stiffness,
vertices, tetrahedra, layers, masses: `parser/flexcomp.mojo`) and hand it to
the integrator's `FlexWorld`. MuJoCo compiles the same text. Compared: the
model's size, every node's position and velocity after every step, and the
number of contacts of every step.

The other flex gates take the flex's arrays FROM MuJoCo's compiled model;
this one takes nothing from it but the trajectory to compare with.

Cases: Euler and `discrete`, both cones, trilinear and quadratic cells, a
plane (vertices) and a box (tetrahedra, the convex routine).

The refusals are held too: every `<flexcomp>` form that is not compiled
raises, by name.

Run with:
    pixi run mojo run -I . tests/physics3d/test_flex_load_vs_mujoco.mojo
"""

from std.math import abs
from std.python import Python, PythonObject
from std.testing import assert_true, TestSuite

from noeira.physics3d.fields import Model, Data, DynDims
from noeira.physics3d.types import ConeType
from noeira.physics3d.parser.full_parser import parse_xml_full
from noeira.physics3d.parser.expander import expand_mjcf, flexcomps_of_mjcf
from noeira.physics3d.parser.runtime_load import (
    dims_from_flat,
    build_model_runtime,
    spec_fields_runtime,
)
from noeira.physics3d.integrator.euler import EulerIntegrator
from noeira.physics3d.gpu.constants import META_IDX_NUM_CONTACTS
from noeira.physics3d.flex import FlexWorld, add_flexes

comptime DT = DType.float64
comptime S = Scalar[DT]

# Measured with the routines in place: see the output of each case.
comptime TOL: Float64 = 1e-11

comptime FLOOR = String('    <geom name="floor" type="plane" size="3 3 .1" pos="0.3 -0.2 0.15" euler="6 -9 0" friction="0.7 0.01 0.001"/>\n')
comptime BOX = String('    <geom type="box" size=".12 .2 .08" pos="0.05 -0.03 0.3" euler="20 35 10" friction="0.7 0.01 0.001"/>\n')


def _scene(option: String, geoms: String, flexcomp: String, flags: String = "") -> String:
    var opt = String('<option solver="Newton" ') + option + "/>"
    if flags.byte_length() > 0:
        opt = String('<option solver="Newton" ') + option + ">" + flags + "</option>"
    return (
        String('<mujoco>\n  ') + opt + '\n  <worldbody>\n' + geoms + flexcomp
        + '  </worldbody>\n</mujoco>\n'
    )


def _case[CONE: Int, DISCRETE: Bool](
    label: String, option: String, geoms: String, flexcomp: String, steps: Int, want_elements: Bool = False,
    tol: Float64 = TOL, flags: String = "",
) raises:
    var mujoco = Python.import_module("mujoco")
    var np = Python.import_module("numpy")
    var scene = _scene(option, geoms, flexcomp, flags)
    # MuJoCo's arena is sized for it alone
    var mm = mujoco.MjModel.from_xml_string(scene.replace("<worldbody>", '<size memory="20M"/>\n  <worldbody>'))
    var md = mujoco.MjData(mm)
    var nv = Int(py=mm.nv)

    var flat = expand_mjcf(scene, String("."))
    var fmd = parse_xml_full(flat, String("."))
    var dims = dims_from_flat(fmd, max_contacts=128, nmesh_verts=8)
    assert_true(dims.get_nv() == nv, "the loaded model does not have MuJoCo's nv")
    assert_true(dims.get_nbody() == Int(py=mm.nbody) - 1 or dims.get_nbody() == Int(py=mm.nbody),
                "the loaded model does not have MuJoCo's bodies")
    var m = Model[DT, DynDims](dims)
    build_model_runtime[DT](fmd, dims, m)
    var sf = spec_fields_runtime[DT](fmd, dims, m)
    var d = Data[DT, DynDims, 1](dims)
    var integ = EulerIntegrator[
        DT, DynDims, CONE, 1, "newton", MAX_CONDIM=3, NOSLIP_ITER=0,
        CRBA_TREEWALK=True, FLEX=FlexWorld[DT], DISCRETE=DISCRETE,
    ](dims)
    var specs = flexcomps_of_mjcf(scene, String("."))
    add_flexes[DT, DynDims](integ.flex, specs, fmd, m, dims)
    assert_true(len(specs) == Int(py=mm.nflex), "not MuJoCo's number of flexes")
    # the generated bodies carry MuJoCo's names, in MuJoCo's order
    var wrong_names = 0
    for b in range(1, Int(py=mm.nbody)):
        var mj_name = String(py=mujoco.mj_id2name(mm, mujoco.mjtObj.mjOBJ_BODY, b))
        if b >= len(fmd.body_names) or fmd.body_names[b] != mj_name:
            wrong_names += 1
    assert_true(wrong_names == 0, "a generated body does not have MuJoCo's name at MuJoCo's place")

    for i in range(nv):
        var v = 0.3 * Float64(py=np.sin(1.7 * Float64(i)))
        md.qvel[i] = v
        d.qvel.data[i] = S(v)
        d.qpos.data[i] = sf.qpos0.data[i]

    var worst_q = 0.0
    var worst_v = 0.0
    var first_bad = -1
    var steps_touching = 0
    var most_con = 0
    var count_mismatch = 0
    var on_elements = 0
    var on_vertices = 0
    for s in range(steps):
        for i in range(nv):
            d.qfrc.data[i] = S(0)
        integ.flex.apply_passive[DynDims, 1](d)
        integ.step["cpu"](d, m)
        mujoco.mj_step(mm, md)
        var nc_mj = Int(py=md.ncon)
        var nc = Int(Float64(d.meta.data[META_IDX_NUM_CONTACTS]))
        if nc != nc_mj:
            count_mismatch += 1
        if nc_mj > 0:
            steps_touching += 1
        if nc_mj > most_con:
            most_con = nc_mj
        for c in range(nc_mj):
            if Int(py=md.contact[c].elem[1]) >= 0:
                on_elements += 1
            else:
                on_vertices += 1
        var mq = md.qpos.flatten().tolist()
        var mv = md.qvel.flatten().tolist()
        for i in range(nv):
            var eq = abs(Float64(d.qpos.data[i]) - Float64(py=mq[i]))
            var ev = abs(Float64(d.qvel.data[i]) - Float64(py=mv[i]))
            if eq > worst_q:
                worst_q = eq
            if ev > worst_v:
                worst_v = ev
            if first_bad < 0 and (eq > tol or ev > tol):
                first_bad = s

    print(" ", label, "| nv", nv, "| steps", steps, "touching", steps_touching, "contacts up to", most_con,
          "(on elements", on_elements, ", on vertices", on_vertices, ")")
    print("    worst |d qpos|", worst_q, " worst |d qvel|", worst_v, "| first step past the bound", first_bad,
          "| steps with another contact count", count_mismatch)
    assert_true(steps_touching > steps // 8, "the flex hardly touched anything")
    if want_elements:
        assert_true(on_elements > 200, "the flex hardly touched the box (its tetrahedra)")
    else:
        assert_true(on_vertices > 200, "the flex hardly touched the plane (its vertices)")
    assert_true(count_mismatch == 0, "not MuJoCo's number of contacts on some step")
    assert_true(worst_q <= tol, "the nodes' positions are not MuJoCo's")
    assert_true(worst_v <= tol, "the nodes' velocities are not MuJoCo's")


comptime SOFT = String('    <flexcomp type="grid" count="7 5 9" spacing=".06 .06 .06" pos="0 0 0.6" dim="3" radius=".001" mass="5" name="a" dof="trilinear" cellcount="2 1 3"><elasticity young="2e3" poisson="0.3" damping="0.05"/><contact selfcollide="none"/></flexcomp>\n')
comptime STIFF = String('    <flexcomp type="grid" count="7 5 9" spacing=".06 .06 .06" pos="0 0 0.5" dim="3" radius=".001" mass="5" name="a" dof="trilinear" cellcount="2 1 3"><elasticity young="3e5" poisson="0.3" damping="0.002"/><contact selfcollide="none"/></flexcomp>\n')
comptime QUAD = String('    <flexcomp type="grid" count="8 8 8" spacing=".07 .07 .07" pos="0 0 0.5" dim="3" radius=".001" mass="5" name="q" dof="quadratic"><elasticity young="3e5" poisson="0.2" damping="0.002"/><contact selfcollide="none"/></flexcomp>\n')
comptime BLOCK = String('    <flexcomp type="grid" count="6 6 6" spacing=".06 .06 .06" pos="0.02 0.01 0.62" dim="3" radius=".01" mass="3" name="b" dof="trilinear"><elasticity young="3e5" poisson="0.3" damping="0.004"/><contact selfcollide="none" friction="0.8 0.005 0.0001" margin="0.004" gap="0.001" activelayers="2"/></flexcomp>\n')
# A rigid body BEFORE the flex in the file: the nodes' dofs do not start at 0.
comptime PENDULUM = String('    <body name="pendulum" pos="1.5 1.5 1"><joint type="hinge" axis="0 1 0"/><geom type="sphere" size=".05" pos="0.2 0 0" contype="0" conaffinity="0"/></body>\n')


def test_euler_on_a_plane() raises:
    """A rigid pendulum is declared BEFORE the flex, so the nodes' dofs do
    not start at 0 (dof 0 is the hinge).

    ⚠ `<flag island="disable"/>`, AND THE REASON IS A KNOWN DIFFERENCE, NOT
    THE FLEX'S. MuJoCo solves each constraint island alone: the pendulum is
    in none, and its acceleration is exactly the smooth one. This engine
    solves one problem, so the free pendulum takes a share of the Newton
    iterations' residual: with islands on, its velocity jumped 7.2e-09 from
    MuJoCo's at step 273, every flex dof still within 2e-15. With islands
    off MuJoCo solves one problem too."""
    print("--- flex from MJCF: Euler, a soft grid on a plane ---")
    _case[ConeType.PYRAMIDAL, False](
        "trilinear, cells 2 1 3, after a pendulum", 'timestep="1e-3" integrator="Euler" cone="pyramidal"',
        FLOOR + PENDULUM, SOFT, 800, False, TOL, '<flag island="disable"/>',
    )


def test_discrete_on_a_plane() raises:
    print("--- flex from MJCF: discrete, a stiff grid on a plane ---")
    _case[ConeType.ELLIPTIC, True](
        "trilinear, cells 2 1 3",
        'timestep="2e-3" integrator="discrete" cone="elliptic" tolerance="1e-14" iterations="500"',
        FLOOR, STIFF, 500,
    )


def test_discrete_quadratic() raises:
    print("--- flex from MJCF: discrete, a quadratic cell ---")
    _case[ConeType.PYRAMIDAL, True](
        "quadratic, one cell",
        'timestep="2e-3" integrator="discrete" cone="pyramidal" tolerance="1e-14" iterations="500"',
        FLOOR, QUAD, 400,
    )


def test_discrete_onto_a_box() raises:
    """The flex's own contact attributes (friction, margin, gap, two active
    layers of elements) come from its `<contact>` child, and its tetrahedra
    meet the box.

    ⚠ 400 STEPS, AND THE REASON IS THE SCENE'S. Over 500 steps this case
    ends 4.7e-10 from MuJoCo, past the bound from step 412; MuJoCo against
    ITSELF from an initial velocity moved by one ulp ends 5.9e-10 away, past
    1e-11 from step 412 as well (7e-13 at step 400).
    """
    print("--- flex from MJCF: discrete, a block onto a box ---")
    _case[ConeType.ELLIPTIC, True](
        "trilinear, one cell",
        'timestep="2e-3" integrator="discrete" cone="elliptic" tolerance="1e-14" iterations="500"',
        FLOOR + BOX, BLOCK, 400, True,
    )


# A two-link arm (two hinges on different axes), so that the mass matrix has
# entries off its diagonal: every other scene's is diagonal (nodes on
# slides, a one-dof pendulum).
comptime ARM = String('    <body name="upper" pos="1.2 1.2 1"><joint name="shoulder" type="hinge" axis="0 1 0"/><geom type="capsule" fromto="0 0 0 0.3 0 0" size=".03" contype="0" conaffinity="0"/><body name="lower" pos="0.3 0 0"><joint name="elbow" type="hinge" axis="1 0 0.3"/><geom type="capsule" fromto="0 0 0 0 0.25 0" size=".025" contype="0" conaffinity="0"/></body></body>\n')


def test_discrete_beside_an_arm() raises:
    """The sparse metric with an articulated body in the model: `M` has
    entries off its diagonal (the two hinges couple), which `Mtilde v` must
    take both ways, in both cones. With islands off, as the pendulum
    case."""
    print("--- flex from MJCF: discrete, beside a two-link arm ---")
    _case[ConeType.ELLIPTIC, True](
        "trilinear, cells 2 1 3, after an arm",
        'timestep="2e-3" integrator="discrete" cone="elliptic" tolerance="1e-14" iterations="500"',
        FLOOR + ARM, STIFF, 500, False, TOL, '<flag island="disable"/>',
    )
    _case[ConeType.PYRAMIDAL, True](
        "trilinear, cells 2 1 3, after an arm, pyramidal",
        'timestep="2e-3" integrator="discrete" cone="pyramidal" tolerance="1e-14" iterations="500"',
        FLOOR + ARM, STIFF, 500, False, TOL, '<flag island="disable"/>',
    )


def _refused(label: String, flexcomp: String, geoms: String = "") raises:
    var raised = False
    var why = String("")
    try:
        _ = expand_mjcf(_scene(String('timestep="1e-3"'), geoms, flexcomp), String("."))
    except e:
        raised = True
        why = String(e)
    print(" ", label, "->", why)
    assert_true(raised, String("a flexcomp that is not compiled was accepted: ") + label)
    assert_true(why.find("flexcomp") != -1, "the refusal does not name the flexcomp")


def test_what_is_not_compiled_is_refused() raises:
    print("--- flex from MJCF: the refusals ---")
    var el = String('<elasticity young="1e4" poisson="0.3"/><contact selfcollide="none"/></flexcomp>\n')
    _refused("an ellipsoid", String('<flexcomp name="a" type="ellipsoid" count="6 6 6" spacing=".05 .05 .05" dim="3" dof="trilinear">') + el)
    _refused("a cloth (dim 2)", String('<flexcomp name="a" type="grid" count="6 6 1" spacing=".05 .05 .05" dim="2" dof="trilinear">') + el)
    _refused("one body per vertex", String('<flexcomp name="a" type="grid" count="4 4 4" spacing=".05 .05 .05" dim="3">') + el)
    _refused("rotated", String('<flexcomp name="a" type="grid" count="4 4 4" spacing=".05 .05 .05" dim="3" dof="trilinear" euler="10 0 0">') + el)
    _refused("pinned", String('<flexcomp name="a" type="grid" count="4 4 4" spacing=".05 .05 .05" dim="3" dof="trilinear"><pin id="0"/>') + el)
    _refused("self-colliding", String('<flexcomp name="a" type="grid" count="4 4 4" spacing=".05 .05 .05" dim="3" dof="trilinear"><elasticity young="1e4"/></flexcomp>\n'))
    _refused("no stiffness", String('<flexcomp name="a" type="grid" count="4 4 4" spacing=".05 .05 .05" dim="3" dof="trilinear"><contact selfcollide="none"/></flexcomp>\n'))
    _refused("no name", String('<flexcomp type="grid" count="4 4 4" spacing=".05 .05 .05" dim="3" dof="trilinear">') + el)
    _refused(
        "inside a body",
        String('<body name="carrier" pos="0 0 1"><freejoint/><geom size=".1"/><flexcomp name="a" type="grid" count="4 4 4" spacing=".05 .05 .05" dim="3" dof="trilinear">')
        + el + "</body>\n",
    )
    _refused(
        "inside a frame",
        String('<frame pos="0 0 1"><flexcomp name="a" type="grid" count="4 4 4" spacing=".05 .05 .05" dim="3" dof="trilinear">')
        + el + "</frame>\n",
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
