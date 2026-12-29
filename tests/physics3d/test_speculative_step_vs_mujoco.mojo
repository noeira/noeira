"""Speculative contacts through a whole step, against MuJoCo 4.0.1.

    pixi run mojo run -I . tests/physics3d/test_speculative_step_vs_mujoco.mojo

`<option><flag speculative="enable"/></option>`: `test_speculative_pair_vs_mujoco`
holds the pair routine (the contact's distance, position and normal); this
file holds what is built on it, on the host:

- the FLAG reaches the model, and nothing changes without it;
- `speculative_pass` after the ordinary detection: which pairs are swept
  (the fast threshold, the swept bounding spheres, the body filters), the
  occlusion rays, the record;
- the ROWS: a speculative contact is in the solve whatever its distance, with
  the position `dist - margin` and the impedance of its absolute value;
- under `discrete`, the other formula for the distance.

Each scene is stepped here and in MuJoCo from the same state and the
generalized positions are compared after every step.
"""

from std.math import abs
from std.python import Python, PythonObject
from std.testing import assert_true, assert_equal, TestSuite

from noeira.physics3d.fields import Model, Data, DynDims
from noeira.physics3d.parser.full_parser import parse_xml_full
from noeira.physics3d.parser.runtime_load import (
    dims_from_flat,
    build_model_runtime,
    spec_fields_runtime,
)
from noeira.physics3d.gpu.constants import (
    META_IDX_NUM_CONTACTS,
    MODEL_META_IDX_SPECULATIVE,
)
from noeira.physics3d.studio.stepping import (
    StudioIntegPyr,
    StudioDiscPyr,
    StudioImpFastPyr,
    StudioRk4Pyr,
)

comptime DT = DType.float64
comptime TOL = 1e-8


comptime KIND_IMPLICITFAST = 2
comptime KIND_RK4 = 3


def _ours(
    xml: String, qvel: List[Float64], steps: Int, discrete: Bool,
    mut ncon: List[Int], kind: Int = 0,
) raises -> List[Float64]:
    """qpos after each step, end to end; `ncon` gets the contact count the
    solver saw at each step."""
    var fmd = parse_xml_full(xml, String("."))
    var dims = dims_from_flat(fmd, max_contacts=64, nmesh_verts=64)
    var m = Model[DT, DynDims](dims)
    build_model_runtime[DT](fmd, dims, m)
    var sf = spec_fields_runtime[DT](fmd, dims, m)
    var d = Data[DT, DynDims, 1](dims)
    for i in range(dims.get_nq()):
        d.qpos.data[i] = sf.qpos0.data[i]
    for i in range(dims.get_nv()):
        d.qvel.data[i] = Scalar[DT](qvel[i])
    var out = List[Float64]()
    if discrete:
        var integ = StudioDiscPyr(dims)
        for _ in range(steps):
            integ.step["cpu"](d, m)
            ncon.append(Int(Float64(d.meta.data[META_IDX_NUM_CONTACTS])))
            for i in range(dims.get_nq()):
                out.append(Float64(d.qpos.data[i]))
    elif kind == KIND_IMPLICITFAST:
        var integ = StudioImpFastPyr(dims)
        for _ in range(steps):
            integ.step["cpu"](d, m)
            ncon.append(Int(Float64(d.meta.data[META_IDX_NUM_CONTACTS])))
            for i in range(dims.get_nq()):
                out.append(Float64(d.qpos.data[i]))
    elif kind == KIND_RK4:
        var integ = StudioRk4Pyr(dims)
        for _ in range(steps):
            integ.step["cpu"](d, m)
            ncon.append(Int(Float64(d.meta.data[META_IDX_NUM_CONTACTS])))
            for i in range(dims.get_nq()):
                out.append(Float64(d.qpos.data[i]))
    else:
        var integ = StudioIntegPyr(dims)
        for _ in range(steps):
            integ.step["cpu"](d, m)
            ncon.append(Int(Float64(d.meta.data[META_IDX_NUM_CONTACTS])))
            for i in range(dims.get_nq()):
                out.append(Float64(d.qpos.data[i]))
    return out^


def _mujoco(
    xml: String, qvel: List[Float64], steps: Int, mut ncon: List[Int]
) raises -> List[Float64]:
    var mujoco = Python.import_module("mujoco")
    var m = mujoco.MjModel.from_xml_string(xml)
    var d = mujoco.MjData(m)
    mujoco.mj_resetData(m, d)
    for i in range(len(qvel)):
        d.qvel[i] = qvel[i]
    var out = List[Float64]()
    for _ in range(steps):
        mujoco.mj_step(m, d)
        # the contacts the step solved with are the ones of its own position
        # stage; `d.ncon` after the step is still theirs
        var act = 0
        for c in range(Int(py=d.ncon)):
            if Int(py=d.contact[c].exclude) == 0:
                act += 1
        ncon.append(act)
        for i in range(Int(py=m.nq)):
            out.append(Float64(py=d.qpos[i]))
    return out^


def _scene(integrator: String, flag: String, bodies: String, gravity: String = String("0 0 0")) -> String:
    return (
        String("<mujoco>\n  <option timestep=\"0.01\" gravity=\"") + gravity
        + String("\" integrator=\"") + integrator + String("\">") + flag
        + String("</option>\n  <worldbody>\n") + bodies
        + String("  </worldbody>\n</mujoco>")
    )


comptime ON = String("<flag speculative=\"enable\"/>")
comptime G = String("0 0 -9.81")
comptime WALL = String("""    <geom name="ground" type="plane" size="2 2 0.01" pos="0 0 -2"/>
    <geom name="thin_wall" type="box" size="1.0 1.0 0.02"/>
    <body pos="-0.4 0 0.25"><freejoint/><geom type="sphere" size="0.04" mass="1"/></body>
    <body pos="0 0 0.25" euler="12 -7 20"><freejoint/><geom type="box" size="0.04 0.04 0.04" mass="1"/></body>
    <body pos="0.4 0 0.25" euler="20 35 0"><freejoint/><geom type="capsule" size="0.03 0.02" mass="1"/></body>
""")


def _fall() -> List[Float64]:
    var q = List[Float64]()
    for _ in range(18):
        q.append(0.0)
    q[2] = -50.0
    q[8] = -50.0
    q[14] = -50.0
    return q^


def _roll(
    label: String, xml: String, qv: List[Float64], steps: Int, discrete: Bool,
    tol: Float64 = TOL, kind: Int = 0,
) raises -> Float64:
    var nc_o = List[Int]()
    var nc_m = List[Int]()
    var o = _ours(xml, qv, steps, discrete, nc_o, kind)
    var r = _mujoco(xml, qv, steps, nc_m)
    assert_equal(len(o), len(r), label + ": nq differs")
    var nq = len(o) // steps
    var worst = 0.0
    var worst_step = -1
    var trace = String("")
    var decade = 1e-12
    for s in range(steps):
        var e = 0.0
        for i in range(nq):
            e = max(e, abs(o[s * nq + i] - r[s * nq + i]))
        if e > worst:
            worst = e
            worst_step = s
        # the step at which the difference first passes each decade
        while e > decade:
            trace += String(decade) + "@" + String(s) + " "
            decade *= 10.0
    var cs = String("")
    for s in range(steps):
        cs += String(nc_o[s]) + "/" + String(nc_m[s]) + " "
    print("===", label, ": worst |d qpos|", worst, "at step", worst_step)
    print("    active contacts ours/MuJoCo per step:", cs)
    if trace != "":
        print("    first step past each decade:", trace)
    for s in range(steps):
        assert_equal(nc_o[s], nc_m[s], label + ": active contacts differ at step " + String(s))
    assert_true(worst <= tol, label + ": worst |d qpos| " + String(worst) + " at step " + String(worst_step))
    return worst


def test_the_wall_is_not_tunnelled_euler() raises:
    """MuJoCo's own scene, the box and the capsule tilted so that each lands
    on one point: a sphere, a box and a capsule at -50 m/s, 0.5 m a step, on
    a 4 cm wall.

    ⚠ GRAVITY IS ON, FOR THE COUNT OF CONTACTS. Without it the sphere comes
    to rest EXACTLY on the wall and whether its contact exists at the eighth
    step is the sign of a distance of 1e-17: MuJoCo has it at -6.9e-18 under
    Euler and not at all under implicitfast, and this engine landed on one
    side and then the other of it as its last digits moved, the positions
    agreeing to 1e-13 throughout."""
    var xml = _scene(String("Euler"), ON, WALL, G)
    _ = _roll(String("Euler, flag on"), xml, _fall(), 8, False)
    # and the control: without the flag all three are through, in both
    var off = _scene(String("Euler"), String(""), WALL, G)
    var nc = List[Int]()
    var o = _ours(off, _fall(), 1, False, nc)
    var r = _mujoco(off, _fall(), 1, nc)
    print("    flag off, z after one step: ours", o[2], o[9], o[16], " MuJoCo", r[2], r[9], r[16])
    assert_true(o[2] < -0.2 and o[9] < -0.2 and o[16] < -0.2 and r[2] < -0.2,
                "without the flag the geoms should be through the wall")
    var on_nc = List[Int]()
    var on = _ours(xml, _fall(), 1, False, on_nc)
    print("    flag on, z after one step: ours", on[2], on[9], on[16])
    # ⚠ THE TILTED BOX IS NOT ASSERTED ABOVE THE WALL, BECAUSE IN MuJoCo IT
    # IS NOT. Its one speculative contact is at a corner: the solve stops
    # the corner, the box turns about it and its centre goes on, at -0.040
    # after this step (the wall's top is at 0.02) and through to the ground
    # plane two metres below seven steps later (measured in MuJoCo 4.0.1,
    # 30 Nov 2026; the trajectory above is that one, to 1e-13). MuJoCo's own
    # test of this scene drops the box FLAT, where the manifold gives it
    # four contacts — `test_the_manifold_and_gravity` here.
    assert_true(on[2] > 0.02 and on[16] > 0.02,
                "with the flag the sphere and the capsule should be above the wall")
    assert_true(on[9] > -0.2,
                "with the flag the box should at least be slowed by its corner contact")


def test_the_wall_is_not_tunnelled_discrete() raises:
    """The same under `discrete`: the contact's distance is the other
    formula, `1 - t - t (b0 + k0)` over `k0`."""
    var xml = _scene(String("discrete"), ON, WALL, G)
    _ = _roll(String("discrete, flag on"), xml, _fall(), 8, True)


comptime SPIN = String("""    <geom name="wall" type="box" size="2.0 1.0 0.02"/>
    <body pos="-0.5 0 0.20" euler="10 20 30"><freejoint/>
      <geom type="sphere" size="0.03" mass="2"/>
      <geom type="box" size="0.03 0.02 0.03" pos="0.06 0.01 -0.02" mass="0.1"/></body>
    <body pos="0.5 0 0.22" euler="50 10 0"><freejoint/>
      <geom type="sphere" size="0.03" mass="2"/>
      <geom type="capsule" size="0.02 0.03" pos="-0.05 0.03 0.02" mass="0.1"/></body>
""")


def _spin() -> List[Float64]:
    var qv = List[Float64]()
    for _ in range(12):
        qv.append(0.0)
    qv[2] = -20.0
    qv[3] = 60.0
    qv[4] = -90.0
    qv[8] = -22.0
    qv[9] = -63.0
    qv[10] = 72.0
    return qv^


def test_under_implicitfast() raises:
    """The integrator a model gets when it says nothing here: the pass runs
    after ITS detection, on the velocities ITS step has at that point. Two
    scenes, the wall and the spinning bodies (whose gyroscopic terms the
    implicit integrators treat differently from Euler)."""
    var xml = _scene(String("implicitfast"), ON, WALL, G)
    _ = _roll(String("implicitfast, the wall"), xml, _fall(), 8, False, TOL, KIND_IMPLICITFAST)
    var xml2 = _scene(String("implicitfast"), ON, SPIN)
    _ = _roll(String("implicitfast, spinning"), xml2, _spin(), 8, False, TOL, KIND_IMPLICITFAST)


def test_under_rk4() raises:
    """RK4 detects at each of its four stages, at the stage's own position
    and velocity: so does the pass.

    The second body starts slower than in `_spin`: at -22 m/s a stage puts the
    capsule's AXIS inside the wall, where MuJoCo 4.0 finds one contact and 4.1,
    which `box_capsule_manifold` follows, two (measured 28 Dec 2026, step 1, the
    fourth stage). Here the axis stays 1.1 cm clear at every stage, with 49
    capsule contacts over the 32 stages.

    The first three start 4 cm higher than for the other integrators: from 0.25 at
    -50 m/s the second stage has their centres at 0 EXACTLY, the middle of the
    wall, where up and down are a tie (1e-9 either way flips every normal, in 4.0.1
    as in 4.2.0)."""
    var higher = String(WALL).replace(" 0 0.25\"", " 0 0.29\"")
    var xml = _scene(String("RK4"), ON, higher)
    _ = _roll(String("RK4, the wall"), xml, _fall(), 8, False, TOL, KIND_RK4)
    var xml2 = _scene(String("RK4"), ON, SPIN)
    var qv = _spin()
    qv[8] = -10.0
    qv[9] = 20.0
    qv[10] = 40.0
    var parts = Python.import_module("mujoco").__version__.split(".")
    if 100 * atol(String(parts[0])) + atol(String(parts[1])) < 402:
        print("=== RK4, spinning : NOT COMPARED, the contacts are 4.2's (0.0025 apart)")
        return
    _ = _roll(String("RK4, spinning"), xml2, qv, 8, False, TOL, KIND_RK4)


def test_the_manifold_and_gravity() raises:
    """A box coming down FLAT on the wall gets four speculative contacts and
    then rests; a capsule lying; gravity on, twenty steps."""
    var bodies = String("""    <geom name="thin_wall" type="box" size="1.0 1.0 0.02"/>
    <body pos="-0.3 0 0.30"><freejoint/><geom type="box" size="0.04 0.05 0.03" mass="1"/></body>
    <body pos="0.3 0 0.30" euler="0 90 0"><freejoint/><geom type="capsule" size="0.03 0.05" mass="1"/></body>
""")
    var qv = List[Float64]()
    for _ in range(12):
        qv.append(0.0)
    qv[2] = -40.0
    qv[8] = -40.0
    var xml = _scene(String("Euler"), ON, bodies, String("0 0 -9.81"))
    _ = _roll(String("manifold and gravity"), xml, qv, 20, False)


def test_a_floor_behind_a_table_is_occluded() raises:
    """A ball falls fast at a thin table that stands over a floor: its sweep
    reaches the floor too, and the ray from the ball to the floor crosses the
    table, so the floor's contact is not made. Without the occlusion test
    the ball would be stopped by both."""
    var bodies = String("""    <geom name="floor" type="plane" size="2 2 0.1" pos="0 0 -0.10"/>
    <geom name="table" type="box" size="0.5 0.5 0.01"/>
    <body pos="0 0 0.20"><freejoint/><geom type="sphere" size="0.03" mass="1"/></body>
""")
    var qv = List[Float64]()
    for _ in range(6):
        qv.append(0.0)
    qv[2] = -45.0
    var xml = _scene(String("Euler"), ON, bodies)
    _ = _roll(String("a floor behind a table"), xml, qv, 6, False)


def test_margins_and_an_explicit_pair() raises:
    """The record stores `dist - margin`: with a margin the two differ. And
    a `<contact><pair>` brings its own margin, `solref` and `solimp`, which
    the distance formula and the rows must both take from the pair."""
    var xml = String("""<mujoco>
  <option timestep="0.01" gravity="0 0 -9.81" integrator="Euler">
    <flag speculative="enable"/>
  </option>
  <worldbody>
    <geom name="wall" type="box" size="1.0 1.0 0.02" margin="0.004"/>
    <body pos="-0.4 0 0.25"><freejoint/><geom name="ball" type="sphere" size="0.04" margin="0.006" mass="1"/></body>
    <body pos="0 0 0.25"><freejoint/><geom name="brick" type="box" size="0.04 0.05 0.03" margin="0.002" mass="1"/></body>
    <body pos="0.4 0 0.25" euler="0 90 0"><freejoint/><geom name="pill" type="capsule" size="0.03 0.05" mass="1"/></body>
  </worldbody>
  <contact>
    <pair geom1="wall" geom2="pill" margin="0.003" solref="0.03 0.8" solimp="0.8 0.9 0.002" condim="3" friction="0.6 0.6"/>
  </contact>
</mujoco>""")
    var qv = List[Float64]()
    for _ in range(18):
        qv.append(0.0)
    qv[2] = -50.0
    qv[8] = -42.0
    qv[14] = -46.0
    _ = _roll(String("margins and an explicit pair"), xml, qv, 12, False)


def test_two_geoms_on_a_spinning_body() raises:
    """Two geoms of one body are not a pair, though each sweeps on its own
    (a sphere's sweep has no rotation, its neighbour's has): a pass that
    tried them would put a contact between the two and stop the spin. And a
    geom mounted off the body's centre moves mostly by `w x r`."""
    var xml = _scene(String("Euler"), ON, SPIN)
    _ = _roll(String("two geoms on a spinning body"), xml, _spin(), 8, False)


def test_a_direct_solref_without_stiffness() raises:
    """`solref="0 -300"`: damping and no stiffness, so the distance formula
    has nothing to divide by and the contact is put at the impedance's
    width inside (`delta = max(1e-4, solimp[2])`). With no stiffness the
    reference acceleration does not read that position; the IMPEDANCE does,
    and the default one runs from 0.9 at 0 to 0.95 at the width. (MuJoCo's
    cradle has this `solref` with a flat impedance, where a distance of 0
    steps the same.)"""
    var bodies = String("""    <geom name="thin_wall" type="box" size="1.0 1.0 0.02" solref="0 -300"/>
    <body pos="-0.4 0 0.25"><freejoint/><geom type="sphere" size="0.04" mass="1" solref="0 -300"/></body>
    <body pos="0 0 0.25"><freejoint/><geom type="box" size="0.04 0.05 0.03" mass="1" solref="0 -300"/></body>
    <body pos="0.4 0 0.25" euler="20 35 0"><freejoint/><geom type="capsule" size="0.03 0.02" mass="1" solref="0 -300"/></body>
""")
    var xml = _scene(String("Euler"), ON, bodies)
    _ = _roll(String("a direct solref without stiffness"), xml, _fall(), 6, False)


def test_small_bodies_and_a_ghost() raises:
    """No wide wall here, which hid two things. Small geoms far apart meet
    only through the SWEPT bounding spheres (a sphere and a capsule at a
    5 cm post from 35 cm, two boxes at each other from 60 cm): at their
    positions of this step every pair is out of reach. And a geom whose
    contact masks are 0 flies at the post and through it."""
    var bodies = String("""    <geom name="post" type="box" size="0.05 0.05 0.05"/>
    <body pos="-0.35 0.01 0.0"><freejoint/><geom type="sphere" size="0.03" mass="1"/></body>
    <body pos="0.40 0 0.01" euler="20 35 0"><freejoint/><geom type="capsule" size="0.02 0.03" mass="1"/></body>
    <body pos="0 0.35 0"><freejoint/><geom name="ghost" type="sphere" size="0.03" mass="1" contype="0" conaffinity="0"/></body>
    <body pos="0.02 -0.5 0.30"><freejoint/><geom type="box" size="0.03 0.03 0.03" mass="1"/></body>
    <body pos="0.0 -0.5 -0.30" euler="10 0 30"><freejoint/><geom type="box" size="0.03 0.02 0.03" mass="1"/></body>
""")
    var qv = List[Float64]()
    for _ in range(30):
        qv.append(0.0)
    qv[0] = 30.0
    qv[6] = -33.0
    qv[13] = -30.0
    qv[20] = -28.0
    qv[26] = 31.0
    var xml = _scene(String("Euler"), ON, bodies)
    var nc = List[Int]()
    var o = _ours(xml, qv, 1, False, nc)
    assert_equal(nc[0], 4, "the first step should have four speculative contacts (MuJoCo: 4)")
    # the ghost went through the post: 35 cm, then 30 cm a step
    assert_true(o[15] < 0.06, "the ghost should have crossed the post")
    _ = _roll(String("small bodies and a ghost"), xml, qv, 6, False)


def _example(
    name: String, steps: Int, old: String = String(""), new: String = String("")
) raises:
    """One of MuJoCo's own example models (`model/speculative/` of the
    release), stepped from its initial state with no control. `old` -> `new`
    is one edit of the file's text, which must be there exactly once."""
    var path = String("references/mujoco-4.0.1/model/speculative/") + name + String(".xml")
    var xml: String
    try:
        var f = open(path, "r")
        xml = f.read()
        f^.close()
    except e:
        raise Error("this gate needs MuJoCo's source tree: " + path + " is not there")
    if old != "":
        assert_equal(xml.count(old), 1, name + ": the attribute this test edits is not in the file once")
        xml = xml.replace(old, new)
    var qv = List[Float64]()
    var mujoco = Python.import_module("mujoco")
    var m = mujoco.MjModel.from_xml_string(xml)
    for _ in range(Int(py=m.nv)):
        qv.append(0.0)
    _ = _roll(String("MuJoCo's ") + name, xml, qv, steps, False)


# ⚠ THE THREE EXAMPLES ARE STEPPED AS SHIPPED. For a few hours on 30 Nov 2026
# `chain` and `newton` were stepped with `condim="1"`, because with friction
# they were 1.3e-8 and 5e-4 from MuJoCo. Neither was the flag's: the studio
# integrators replaced the solver's acceleration by one rebuilt from the
# forces (`test_zero_noslip_keeps_the_solvers_qacc_vs_mujoco`), and a
# friction of 0, which the cradle has, was solved at 0.5 instead of
# `mjMINMU`. Both fixed; in MuJoCo the flag changes each of the three inside
# the horizon below (from step 19, 136 and 9).


def test_mujocos_chain() raises:
    """Four interlocked links of 6 mm capsules, free, dropped on a bar:
    capsule against capsule, several geoms a body, the links catching each
    other one after the other."""
    _example(String("chain"), 80)


def test_mujocos_flipper() raises:
    """As shipped. A sprung plunger on a slide joint with a limit launches a
    ball; a 1.2 cm bat on a sprung hinge swings through its path.
    Articulated bodies: the geom's velocity comes from a joint, not from a
    free body."""
    _example(String("flipper"), 50)


def test_mujocos_newton() raises:
    """Five 3 mm plates on hinges with friction loss, each a metre from its
    hinge, and a direct `solref="0 -499"`: no stiffness, so the distance
    formula has nothing to divide by and the contact is given the
    impedance's width, 1 mm inside. The first plate reaches the second at
    step 136 and the impact goes down the row, one plate a step."""
    _example(String("newton"), 150)


def test_without_the_flag_nothing_changes() raises:
    """The control of the wiring: the same scene without the flag steps as
    MuJoCo steps it without the flag (through the wall), so the pass is the
    flag's and nothing else's."""
    var off = _scene(String("Euler"), String(""), WALL)
    _ = _roll(String("flag off"), off, _fall(), 6, False)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
