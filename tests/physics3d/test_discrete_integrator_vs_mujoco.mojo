"""`<option integrator="discrete">` — joint springs and dampers in the metric.

    pixi run mojo run -I . tests/physics3d/test_discrete_integrator_vs_mujoco.mojo

MuJoCo 4's `discrete` integrator solves the constraints and the implicit
velocity update as one problem in the effective metric `M + h*D + h^2*K`
(`integrator/discrete.mojo`). This gate holds the FIRST step of that port:
the per-joint classes, on a model with no constraint row at all.

    hinge   stiffness 40, damping 1.5, springref 0.3
    slide   stiffness 300, damping 4
    ball    stiffness 6, damping 0.2        (isotropic on its three dofs)
    hinge   damping 0.05

Both engines are stepped live from the same state. Nothing here is frozen.

⚠ THE NEGATIVE CONTROL IS HALF OF THE GATE. The same model is also stepped by
Euler on both sides: ours must still match MuJoCo's Euler, and the two
integrators must differ by orders of magnitude more than the bound. Measured
on `qvel` after one step from the gate's state, MuJoCo 4.0.1 and numpy:

    discrete against Euler                          0.96
    the metric's diagonal without the shift         0.15
    no metric at all (explicit, `eulerdamp` off)   43.4
    the formula in `integrator/discrete.mojo`       8.9e-16

THE SERVOS are the reason this integrator is wanted here (stiff position
servos: SO-101, BHL). `test_servos_match_mujoco` steps four of them on a
four-joint arm, MuJoCo 4.0.1 alone giving, at the same controls:

    max |qvel| over 300 steps    discrete 24.2    implicitfast 7,924    Euler 1.0e7

    <position kp=5000 kv=20>                 h^2*kp is 3.3 times the joint's inertia
    <position kp=300 gear=2>                 kp and no kv; the moment is the gear
    <velocity kv=0.5>
    <position kp=2000 kv=5 forcerange=+-3>   saturated on 262 of the 300 steps

The last one is the skip rule: a servo clamped by its `forcerange` contributes
nothing to the metric that step (`mjd_actuatorDerivSkip`), and the gate counts
the steps on each side of the clamp. A numpy replica of the rule along
MuJoCo's own trajectory is within 9.7e-9 of its `qacc` on all 300 steps; with
the clamped servo left IN the metric it is 1.66 off at best on a clamped step.

⚠ THE GEOMS OF THAT FIXTURE DO NOT COLLIDE, ON PURPOSE. Its first version let
the slider's box reach the forearm at step 33: MuJoCo then had four contact
rows and this path, which builds none yet, did not — a 4.2 drift that was the
fixture's and looked like the servo's.

⚠ WHAT THIS DOES NOT COVER, and the integrator refuses rather than steps:
limits, contacts, equalities, friction loss, tendons, fluid drag, an actuator
with gains on a transmission of several dofs.
`test_unsupported_models_are_refused` holds two of those refusals, so a later
step that lands one has a row to turn around.

A FREE BODY is covered by its own test: the metric is symmetric and the
gyroscopic derivative is not, so MuJoCo re-solves a standalone free body's six
rows against `Mtilde + h*B` (`mj_discreteGyro`). The tumbling box has damping
on its free joint as well, so the block is the metric's and not the bare mass
matrix's.
"""

from std.math import abs
from std.python import Python
from std.testing import assert_true, TestSuite

from noeira.physics3d.fields import Data, Model, DynDims
from noeira.physics3d.parser.full_parser import parse_xml_full
from noeira.physics3d.parser.xml_parser import parse_xml
from noeira.physics3d.parser.expander import expand_mjcf
from noeira.physics3d.parser.runtime_load import (
    dims_from_flat, build_model_runtime, spec_fields_runtime,
)
from noeira.physics3d.integrator.euler import EulerIntegrator
from noeira.physics3d.dynamics.actuation import apply_actions_fields
from noeira.physics3d.types import ConeType, IntegratorType

comptime DT = DType.float64

comptime Disc = EulerIntegrator[
    DT, DynDims, ConeType.PYRAMIDAL, 1, "newton", CRBA_TREEWALK=True,
    DISCRETE=True,
]
comptime Eul = EulerIntegrator[
    DT, DynDims, ConeType.PYRAMIDAL, 1, "newton", CRBA_TREEWALK=True,
]

comptime XML = """<mujoco model="discrete joint classes">
  <compiler angle="radian"/>
  <option timestep="0.01" integrator="discrete" gravity="0 0 -9.81"/>
  <worldbody>
    <body name="a" pos="0 0 1">
      <joint name="h1" type="hinge" axis="0 1 0" stiffness="40" damping="1.5" springref="0.3"/>
      <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.03" mass="1"/>
      <body name="b" pos="0.3 0 0">
        <joint name="s1" type="slide" axis="1 0 0" stiffness="300" damping="4"/>
        <geom type="box" size=".05 .04 .03" mass="0.7"/>
        <body name="c" pos="0.1 0 0">
          <joint name="b1" type="ball" stiffness="6" damping="0.2"/>
          <geom type="box" size=".08 .02 .03" pos="0.08 0 0" mass="0.4"/>
          <body name="e" pos="0.16 0 0">
            <joint name="h2" type="hinge" axis="0 0 1" damping="0.05"/>
            <geom type="capsule" fromto="0 0 0 0.15 0.02 0" size="0.02" mass="0.2"/>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""

comptime XML_SERVO = """<mujoco model="discrete servos">
  <compiler angle="radian"/>
  <option timestep="0.01" integrator="discrete" gravity="0 0 -9.81"/>
  <default>
    <geom contype="0" conaffinity="0"/>
  </default>
  <worldbody>
    <body name="u" pos="0 0 1">
      <joint name="j1" type="hinge" axis="0 1 0" damping="0.1"/>
      <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.03" mass="1"/>
      <body name="f" pos="0.3 0 0">
        <joint name="j2" type="hinge" axis="0 1 0"/>
        <geom type="capsule" fromto="0 0 0 0.25 0 0" size="0.025" mass="0.6"/>
        <body name="w" pos="0.25 0 0">
          <joint name="j3" type="hinge" axis="1 0 0" armature="0.001"/>
          <geom type="box" size=".04 .03 .01" pos="0.04 0 0" mass="0.2"/>
          <body name="s" pos="0.08 0 0">
            <joint name="j4" type="slide" axis="1 0 0"/>
            <geom type="box" size=".02 .02 .02" mass="0.1"/>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="a1" joint="j1" kp="5000" kv="20"/>
    <position name="a2" joint="j2" kp="300" gear="2"/>
    <velocity name="a3" joint="j3" kv="0.5"/>
    <position name="a4" joint="j4" kp="2000" kv="5" forcerange="-3 3"/>
  </actuator>
</mujoco>
"""

comptime XML_LIMITED = """<mujoco>
  <compiler angle="radian"/>
  <option timestep="0.01" integrator="discrete"/>
  <worldbody>
    <body pos="0 0 1">
      <joint type="hinge" axis="0 1 0" damping="1" range="-1 1" limited="true"/>
      <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.03" mass="1"/>
    </body>
  </worldbody>
</mujoco>
"""

comptime XML_FREE = """<mujoco model="discrete free body">
  <option timestep="0.002" integrator="discrete" gravity="0 0 -9.81"/>
  <worldbody>
    <body pos="0 0 1">
      <joint type="free" damping="0.0005"/>
      <geom type="box" size="0.1 0.05 0.02" mass="1" pos="0.03 0 0.01"/>
    </body>
  </worldbody>
</mujoco>
"""

comptime XML_EQUALITY = """<mujoco>
  <compiler angle="radian"/>
  <option timestep="0.01" integrator="discrete"/>
  <worldbody>
    <body name="a" pos="0 0 1">
      <joint name="ja" type="hinge" axis="0 1 0" damping="1"/>
      <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.03" mass="1"/>
    </body>
    <body name="b" pos="0 0.3 1">
      <joint name="jb" type="hinge" axis="0 1 0" damping="1"/>
      <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.03" mass="1"/>
    </body>
  </worldbody>
  <equality>
    <joint joint1="ja" joint2="jb"/>
  </equality>
</mujoco>
"""

comptime PM = parse_xml(XML)

comptime NSTEPS = 200


def _q0() -> List[Float64]:
    # hinge, slide, ball (w x y z, unit), hinge
    return [0.5, 0.02, 0.9695359714832658, 0.1, 0.2, 0.1, -0.4]


def _v0() -> List[Float64]:
    return [1.2, -0.3, 0.7, -0.5, 0.9, 2.0]


@fieldwise_init
struct Gap(Copyable, Movable):
    var v1: Float64  # worst |d qvel| after the first step
    var v: Float64  # worst |d qvel| over the run
    var q: Float64  # worst |d qpos| over the run
    var moved: Float64  # how far MuJoCo's qvel went from the start state


def _side_by_side[DISCRETE: Bool](nsteps: Int) raises -> Gap:
    """Step both engines from the same state; `DISCRETE` picks the pair."""
    var warnings = Python.import_module("warnings")
    _ = warnings.filterwarnings("ignore")
    var mujoco = Python.import_module("mujoco")
    var builtins = Python.import_module("builtins")
    var mm = mujoco.MjModel.from_xml_string(XML)
    comptime if DISCRETE:
        assert_true(
            Int(py=mm.opt.integrator) == IntegratorType.DISCRETE,
            "fixture: MuJoCo must read the file as discrete (4); it reads "
            + String(Int(py=mm.opt.integrator)),
        )
    else:
        _ = builtins.setattr(mm.opt, "integrator", IntegratorType.EULER)
    var md = mujoco.MjData(mm)

    var fmd = parse_xml_full(expand_mjcf(XML, String("")), String(""))
    var dims = dims_from_flat(fmd, max_contacts=8, nmesh_verts=64)
    var m = Model[DT, DynDims](dims)
    build_model_runtime[DT](fmd, dims, m)
    var _sf = spec_fields_runtime[DT](fmd, dims, m)
    var d = Data[DT, DynDims, 1](dims)
    var nq = dims.get_nq()
    var nv = dims.get_nv()
    var q0 = _q0()
    var v0 = _v0()
    assert_true(
        nq == len(q0) and nv == len(v0),
        "fixture: nq/nv " + String(nq) + "/" + String(nv),
    )
    for i in range(nq):
        d.qpos.data[i] = Scalar[DT](q0[i])
        md.qpos[i] = q0[i]
    for i in range(nv):
        d.qvel.data[i] = Scalar[DT](v0[i])
        md.qvel[i] = v0[i]
        d.qfrc.data[i] = Scalar[DT](0)

    var disc = Disc(dims)
    var eul = Eul(dims)
    var g = Gap(0.0, 0.0, 0.0, 0.0)
    for step in range(nsteps):
        mujoco.mj_step(mm, md)
        comptime if DISCRETE:
            disc.step["cpu", CONTACTS=False](d, m)
        else:
            eul.step["cpu", CONTACTS=False](d, m)
        var wv = 0.0
        for i in range(nv):
            var e = abs(Float64(d.qvel.data[i]) - Float64(py=md.qvel[i]))
            if e > wv:
                wv = e
            if step == 0:
                var mv = abs(Float64(py=md.qvel[i]) - v0[i])
                if mv > g.moved:
                    g.moved = mv
        var wq = 0.0
        for i in range(nq):
            var e = abs(Float64(d.qpos.data[i]) - Float64(py=md.qpos[i]))
            if e > wq:
                wq = e
        if step == 0:
            g.v1 = wv
        if wv > g.v:
            g.v = wv
        if wq > g.q:
            g.q = wq
    return g.copy()


def _mj_first_step_qvel(integrator: Int) raises -> List[Float64]:
    var mujoco = Python.import_module("mujoco")
    var builtins = Python.import_module("builtins")
    var mm = mujoco.MjModel.from_xml_string(XML)
    _ = builtins.setattr(mm.opt, "integrator", integrator)
    var md = mujoco.MjData(mm)
    var q0 = _q0()
    var v0 = _v0()
    for i in range(len(q0)):
        md.qpos[i] = q0[i]
    for i in range(len(v0)):
        md.qvel[i] = v0[i]
    mujoco.mj_step(mm, md)
    var out = List[Float64]()
    for i in range(len(v0)):
        out.append(Float64(py=md.qvel[i]))
    return out^


def test_the_option_reaches_both_parsers() raises:
    """Parsed is not honoured, but unparsed is certainly not."""
    print("=== <option integrator='discrete'> is read ===")
    var fmd = parse_xml_full(expand_mjcf(XML, String("")), String(""))
    print("  runtime parser", fmd.integrator, "  comptime parser", PM.INTEGRATOR)
    assert_true(
        fmd.integrator == IntegratorType.DISCRETE,
        "the runtime parser reads integrator='discrete' as "
        + String(fmd.integrator) + "; until 29 Nov 2026 it fell through to"
        " Euler with nothing said.",
    )
    assert_true(
        PM.INTEGRATOR == IntegratorType.DISCRETE,
        "the comptime parser reads integrator='discrete' as "
        + String(PM.INTEGRATOR),
    )
    print("  PASS")


def test_the_fixture_tells_the_integrators_apart() raises:
    """MuJoCo alone: discrete and Euler must disagree on this model."""
    print("=== MuJoCo, first step: discrete vs Euler ===")
    var vd = _mj_first_step_qvel(IntegratorType.DISCRETE)
    var ve = _mj_first_step_qvel(IntegratorType.EULER)
    var gap = 0.0
    for i in range(len(vd)):
        var e = abs(vd[i] - ve[i])
        if e > gap:
            gap = e
    print("  worst |qvel(discrete) - qvel(Euler)| =", gap)
    assert_true(
        gap > 1e-2,
        "MuJoCo's discrete and Euler steps differ by only " + String(gap)
        + " on this fixture; the gate below could then be passed by an"
        " integrator that never built the metric.",
    )
    print("  PASS")


def test_discrete_matches_mujoco_step_for_step() raises:
    """The metric's joint classes, against MuJoCo 4's own answer."""
    print("=== discrete: hinge / slide / ball springs and dampers ===")
    var g = _side_by_side[True](NSTEPS)
    print("  after 1 step: |d qvel| =", g.v1, "  (MuJoCo moved qvel by", g.moved, ")")
    print("  over", NSTEPS, "steps: worst |d qvel| =", g.v, " worst |d qpos| =", g.q)
    assert_true(
        g.moved > 1.0,
        "the first step barely moved qvel (" + String(g.moved)
        + "); the comparison would be of the start state with itself",
    )
    assert_true(
        g.v1 < 1e-11,
        "one discrete step is " + String(g.v1) + " from MuJoCo 4.0.1. On this"
        " fixture 43.4 is the metric missing entirely (an explicit step),"
        " 0.96 is Euler's own answer, and 0.15 is the diagonal without the"
        " shift `-h*K*qvel`.",
    )
    assert_true(
        g.v < 1e-9 and g.q < 1e-9,
        String(NSTEPS) + " discrete steps drift " + String(g.v) + " / "
        + String(g.q) + " from MuJoCo 4.0.1",
    )
    print("  PASS")


def test_euler_is_still_euler() raises:
    """The control: the same model on Euler, both sides."""
    print("=== Euler on the same model (the control) ===")
    var g = _side_by_side[False](NSTEPS)
    print("  after 1 step: |d qvel| =", g.v1)
    print("  over", NSTEPS, "steps: worst |d qvel| =", g.v, " worst |d qpos| =", g.q)
    assert_true(
        g.v1 < 1e-11 and g.v < 1e-9 and g.q < 1e-9,
        "our Euler no longer reproduces MuJoCo's Euler on this model ("
        + String(g.v1) + " / " + String(g.v) + " / " + String(g.q)
        + "); the discrete wiring must leave Euler exactly as it was.",
    )
    print("  PASS")


def test_tumbling_free_body_matches_mujoco() raises:
    """`mj_discreteGyro`: the local, unsymmetric six-row solve."""
    print("=== discrete: a tumbling, damped free box ===")
    var warnings = Python.import_module("warnings")
    _ = warnings.filterwarnings("ignore")
    var mujoco = Python.import_module("mujoco")
    var mm = mujoco.MjModel.from_xml_string(XML_FREE)
    assert_true(
        Int(py=mm.opt.integrator) == IntegratorType.DISCRETE,
        "fixture: MuJoCo must read the file as discrete",
    )
    var md = mujoco.MjData(mm)
    var fmd = parse_xml_full(expand_mjcf(XML_FREE, String("")), String(""))
    var dims = dims_from_flat(fmd, max_contacts=8, nmesh_verts=64)
    var m = Model[DT, DynDims](dims)
    build_model_runtime[DT](fmd, dims, m)
    var sf = spec_fields_runtime[DT](fmd, dims, m)
    var d = Data[DT, DynDims, 1](dims)
    for i in range(dims.get_nq()):
        d.qpos.data[i] = sf.qpos0.data[i]
    var v0: List[Float64] = [0.3, -0.2, 0.5, 1.0, 5.0, 2.0]
    for i in range(6):
        d.qvel.data[i] = Scalar[DT](v0[i])
        md.qvel[i] = v0[i]
        d.qfrc.data[i] = Scalar[DT](0)
    var disc = Disc(dims)
    var v1 = 0.0
    var wv = 0.0
    var wq = 0.0
    comptime FREE_STEPS = 500
    for step in range(FREE_STEPS):
        mujoco.mj_step(mm, md)
        disc.step["cpu", CONTACTS=False](d, m)
        var ev = 0.0
        for i in range(6):
            var e = abs(Float64(d.qvel.data[i]) - Float64(py=md.qvel[i]))
            if e > ev:
                ev = e
        for i in range(7):
            var e = abs(Float64(d.qpos.data[i]) - Float64(py=md.qpos[i]))
            if e > wq:
                wq = e
        if step == 0:
            v1 = ev
        if ev > wv:
            wv = ev
    var spin = 0.0
    for i in range(3, 6):
        var w = abs(Float64(py=md.qvel[i]))
        if w > spin:
            spin = w
    print("  after 1 step: |d qvel| =", v1)
    print("  over", FREE_STEPS, "steps: worst |d qvel| =", wv,
          " worst |d qpos| =", wq, "  (still spinning at", spin, ")")
    assert_true(
        spin > 2.0,
        "the box stopped tumbling (" + String(spin) + "); the gyroscopic"
        " term would be exercised by nothing",
    )
    assert_true(
        v1 < 1e-11,
        "one discrete step of a tumbling free body is " + String(v1)
        + " from MuJoCo 4.0.1; without the local `Mtilde + h*B` solve the"
        " symmetric metric alone leaves the gyroscopic term explicit.",
    )
    assert_true(
        wv < 1e-8 and wq < 1e-8,
        String(FREE_STEPS) + " steps drift " + String(wv) + " / "
        + String(wq) + " from MuJoCo 4.0.1",
    )
    print("  PASS")


def test_servos_match_mujoco() raises:
    """`mj_effActuation` on one-dof transmissions, clamped and not."""
    print("=== discrete: position and velocity servos in the metric ===")
    var warnings = Python.import_module("warnings")
    _ = warnings.filterwarnings("ignore")
    var mujoco = Python.import_module("mujoco")
    var mm = mujoco.MjModel.from_xml_string(XML_SERVO)
    assert_true(
        Int(py=mm.opt.integrator) == IntegratorType.DISCRETE,
        "fixture: MuJoCo must read the file as discrete",
    )
    var md = mujoco.MjData(mm)
    var fmd = parse_xml_full(expand_mjcf(XML_SERVO, String("")), String(""))
    var dims = dims_from_flat(fmd, max_contacts=8, nmesh_verts=64)
    var m = Model[DT, DynDims](dims)
    build_model_runtime[DT](fmd, dims, m)
    var sf = spec_fields_runtime[DT](fmd, dims, m)
    var d = Data[DT, DynDims, 1](dims)
    var nq = dims.get_nq()
    var nv = dims.get_nv()
    var nact = dims.get_nact()
    assert_true(
        nact == 4 and nv == 4,
        "fixture: 4 actuators on 4 dofs; got " + String(nact) + " / "
        + String(nv),
    )
    for i in range(nq):
        d.qpos.data[i] = sf.qpos0.data[i]
    var ctrl: List[Float64] = [0.4, -0.3, 1.5, 0.05]
    for i in range(nact):
        md.ctrl[i] = ctrl[i]
    var act = List[Scalar[DT]](length=nact, fill=Scalar[DT](0))
    var disc = Disc(dims)
    comptime SERVO_STEPS = 300
    var v1 = 0.0
    var wv = 0.0
    var wq = 0.0
    var vmax = 0.0
    var n_sat = 0
    var n_free = 0
    for step in range(SERVO_STEPS):
        mujoco.mj_step(mm, md)
        apply_actions_fields[DT](sf, d, ctrl, act, fmd.timestep)
        disc.step["cpu", CONTACTS=False](d, m)
        # MuJoCo's own clamp state of the fourth servo, for the coverage count
        var f4 = abs(Float64(py=md.actuator_force[3]))
        if f4 >= 3.0:
            n_sat += 1
        else:
            n_free += 1
        var ev = 0.0
        for i in range(nv):
            var mv = Float64(py=md.qvel[i])
            var e = abs(Float64(d.qvel.data[i]) - mv)
            if e > ev:
                ev = e
            if abs(mv) > vmax:
                vmax = abs(mv)
        for i in range(nq):
            var e = abs(Float64(d.qpos.data[i]) - Float64(py=md.qpos[i]))
            if e > wq:
                wq = e
        if step == 0:
            v1 = ev
        if ev > wv:
            wv = ev
    print("  after 1 step: |d qvel| =", v1)
    print("  over", SERVO_STEPS, "steps: worst |d qvel| =", wv,
          " worst |d qpos| =", wq)
    print("  MuJoCo's max |qvel|", vmax, "  fourth servo clamped on", n_sat,
          "steps, free on", n_free)
    assert_true(
        n_sat > 20 and n_free > 20,
        "the fourth servo must spend steps on BOTH sides of its forcerange"
        " (clamped " + String(n_sat) + ", free " + String(n_free)
        + "), or the skip rule is exercised one way only",
    )
    assert_true(
        vmax < 100.0,
        "MuJoCo's own discrete step ran away (" + String(vmax)
        + "); the fixture no longer shows a stable stiff servo",
    )
    assert_true(
        v1 < 1e-10,
        "one discrete step with servos is " + String(v1) + " from MuJoCo"
        " 4.0.1. On this fixture implicitfast's first step is 227 away and"
        " Euler's 990: a value of that size is `kp` missing from the metric.",
    )
    assert_true(
        wv < 1e-7 and wq < 1e-8,
        String(SERVO_STEPS) + " steps drift " + String(wv) + " / "
        + String(wq) + " from MuJoCo 4.0.1",
    )
    print("  PASS")


def _refuses(xml: String) raises -> String:
    """The message `Disc.step` raises on `xml`, or "" when it steps."""
    var fmd = parse_xml_full(expand_mjcf(xml, String("")), String(""))
    var dims = dims_from_flat(fmd, max_contacts=8, nmesh_verts=64)
    var m = Model[DT, DynDims](dims)
    build_model_runtime[DT](fmd, dims, m)
    var _sf = spec_fields_runtime[DT](fmd, dims, m)
    var d = Data[DT, DynDims, 1](dims)
    for i in range(dims.get_nq()):
        d.qpos.data[i] = _sf.qpos0.data[i]
    var disc = Disc(dims)
    var msg = String("")
    try:
        disc.step["cpu", CONTACTS=False](d, m)
    except e:
        msg = String(e)
    return msg


def test_unsupported_models_are_refused() raises:
    """A term the metric does not hold yet is a raise, not an Euler step."""
    print("=== discrete refuses what it cannot step ===")
    var lim = _refuses(XML_LIMITED)
    var eq = _refuses(XML_EQUALITY)
    var ok = _refuses(XML)
    print("  limited joint ->", lim)
    print("  equality      ->", eq)
    print("  the fixture   ->", ok if ok.byte_length() > 0 else String("(steps)"))
    assert_true(
        lim.find("limit") != -1,
        "a limited joint must be refused by name until the limit rows are"
        " taken implicitly; got '" + lim + "'",
    )
    assert_true(
        eq.find("equality") != -1,
        "an equality must be refused by name until its rows are taken"
        " implicitly; got '" + eq + "'",
    )
    assert_true(
        ok.byte_length() == 0,
        "the gate's own fixture was refused: " + ok,
    )
    print("  PASS")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
