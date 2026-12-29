"""D0's towel pinched and held by two box jaws on slides, from MJCF, step for
step against MuJoCo 4.2.0 loading the same text.

WHAT IS HELD: a shell against geoms of MOVING bodies (`flex/world.mojo`):
the geom's pose from its body now, side B of the contact its body (the row
is the triangle's weighted Jacobian minus the body's, `diagApprox` the
body's weight first), the contacts grouped by body as MuJoCo's broadphase
sorts its pairs (the world's first). Compared after every step: every
position and velocity (the towel's vertices and the two slides), the
number of contacts and of self-contacts.
Each step starts from MuJoCo's own state, and is held to round-off, or to
ten times MuJoCo's own one-step spread where a state 1e-15 off already leads it
elsewhere (`flex_spread.py`: which copy of a merged contact it keeps).

The scene (`step7d/probe_pinch.py`): a carriage on a vertical slide carries
the lower jaw, and the upper jaw on a slide of its own; both are position
servos. The towel falls with its edge on the lower jaw, the upper jaw
closes on it (step 150), the carriage lifts (from step 300) and holds it:
up to ~140 jaw contacts (MuJoCo 4.2 merges the coincident ones), the towel 6 cm up. The jaws touch nothing but the
towel (`contype` 2, `conaffinity` 0; the towel's `conaffinity` 3), so no
rigid contact comes between the flex contacts in MuJoCo's list.

Run with:
    pixi run mojo run -I . tests/physics3d/test_flex_shell_pinch_vs_mujoco.mojo
"""

from std.math import abs, max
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
from noeira.physics3d.dynamics.actuation import apply_actions_fields
from noeira.physics3d.gpu.constants import META_IDX_NUM_CONTACTS, META_IDX_SOLVER_ACC_ITER
from noeira.physics3d.flex import FlexWorld, add_flexes

comptime DT = DType.float64
comptime S = Scalar[DT]


def _scene(cone: String, tol: String = String("1e-14")) -> String:
    return (
        String('<mujoco>\n  <size memory="80M"/>\n  <option solver="Newton" timestep="2e-3" integrator="discrete" cone="')
        + cone + '" tolerance="' + tol + '" iterations="500"><flag island="disable"/></option>\n  <worldbody>\n'
        + '    <geom name="floor" type="plane" size="3 3 .1" euler="6 -9 0" friction="0.7 0.01 0.001"/>\n'
        + '    <body name="carriage" pos="0.06 0 0.02">\n'
        + '      <joint name="lift" type="slide" axis="0 0 1" damping="2"/>\n'
        + '      <geom name="lower" type="box" size=".025 .04 .004" contype="2" conaffinity="0" friction="1 0.01 0.001" mass="0.1"/>\n'
        + '      <body name="upper" pos="0 0 0.06">\n'
        + '        <joint name="close" type="slide" axis="0 0 1" damping="1"/>\n'
        + '        <geom name="upperg" type="box" size=".025 .04 .004" contype="2" conaffinity="0" friction="1 0.01 0.001" mass="0.05"/>\n'
        + '      </body>\n    </body>\n'
        + '    <flexcomp type="grid" count="15 15 1" spacing=".01 .01 .01" pos="0 0 0.04" dim="2" radius=".002"'
        + ' mass="0.0075" name="towel"><elasticity young="1e6" poisson="0.3" thickness="3e-4" damping="1e-2"'
        + ' elastic2d="both"/><contact condim="3" solref="0.01 1" solimp=".95 .99 .0001" friction="0.3"'
        + ' contype="1" conaffinity="3"/></flexcomp>\n'
        + '  </worldbody>\n  <actuator><position joint="lift" kp="60"/><position joint="close" kp="30"/></actuator>\n'
        + '</mujoco>\n'
    )


def _ctrl(s: Int) -> List[Float64]:
    """The script: close the upper jaw at step 150, lift from step 300."""
    var lift = 0.0
    if s >= 300:
        lift = Float64(s - 300) * 0.0002
        if lift > 0.06:
            lift = 0.06
    return [lift, 0.0 if s < 150 else -0.0505]


def _pinch[CONE: Int](steps: Int, tol: Float64, solver_tol: String = String("1e-14")) raises:
    var mujoco = Python.import_module("mujoco")
    var np = Python.import_module("numpy")
    var cone = String("elliptic") if CONE == ConeType.ELLIPTIC else String("pyramidal")
    var scene = _scene(cone, solver_tol)
    var mm = mujoco.MjModel.from_xml_string(scene)
    var md = mujoco.MjData(mm)
    var sys = Python.import_module("sys")
    sys.path.insert(0, "tests/physics3d")
    var own = Python.import_module("flex_spread").Spread(mm)
    var nv = Int(py=mm.nv)

    var flat = expand_mjcf(scene, String("."))
    var fmd = parse_xml_full(flat, String("."))
    var dims = dims_from_flat(fmd, max_contacts=2048, nmesh_verts=8)
    assert_true(dims.get_nv() == nv and dims.get_nq() == Int(py=mm.nq), "the loaded model does not have MuJoCo's nq, nv")
    var m = Model[DT, DynDims](dims)
    build_model_runtime[DT](fmd, dims, m)
    var sf = spec_fields_runtime[DT](fmd, dims, m)
    var d = Data[DT, DynDims, 1](dims)
    var integ = EulerIntegrator[
        DT, DynDims, CONE, 1, "newton", MAX_CONDIM=3, NOSLIP_ITER=0,
        CRBA_TREEWALK=True, FLEX=FlexWorld[DT], DISCRETE=True,
    ](dims)
    var specs = flexcomps_of_mjcf(scene, String("."))
    add_flexes[DT, DynDims](integ.flex, specs, fmd, m, dims)
    for i in range(Int(py=mm.nq)):
        d.qpos.data[i] = sf.qpos0.data[i]
    for i in range(nv):
        d.qvel.data[i] = S(0)
    var act = List[S](length=2, fill=S(0))

    var worst_q = 0.0
    var worst_v = 0.0
    var first_bad = -1
    var count_mismatch = 0
    var self_mismatch = 0
    var jaw_total = 0
    var most_jaw = 0
    var own_steps = 0  # steps on which MuJoCo leaves itself
    var worst_own = 0.0
    var ratio = 0.0
    var top = 0.0
    var iter_mismatch = 0
    for s in range(steps):
        var ctrl = _ctrl(s)
        for k in range(2):
            md.ctrl[k] = ctrl[k]
        var rq = md.qpos.tolist()
        var rv = md.qvel.tolist()
        for i in range(Int(py=mm.nq)):
            d.qpos.data[i] = S(Float64(py=rq[i]))
        for i in range(nv):
            d.qvel.data[i] = S(Float64(py=rv[i]))
        var rw = md.qacc_warmstart.tolist()
        for i in range(nv):
            d.qacc_warmstart.data[i] = S(Float64(py=rw[i]))
        var o = own.step(md)
        var sp = max(Float64(py=o[0]), Float64(py=o[1]))
        for i in range(nv):
            d.qfrc.data[i] = S(0)
        apply_actions_fields[DT](sf, d, ctrl, act, fmd.timestep)
        integ.flex.apply_passive[DynDims, 1](d)
        var it0 = Int(Float64(d.meta.data[META_IDX_SOLVER_ACC_ITER]))
        integ.step["cpu"](d, m)
        var it_ours = Int(Float64(d.meta.data[META_IDX_SOLVER_ACC_ITER])) - it0
        mujoco.mj_step(mm, md)
        var ours_v = Python.list()
        for i in range(nv):
            ours_v.append(Float64(d.qvel.data[i]))
        o = own.recheck(md, ours_v, tol, it_ours == Int(py=md.solver_niter[0]))
        sp = max(Float64(py=o[0]), Float64(py=o[1]))
        var own_n = Bool(py=o[2])
        worst_own = max(worst_own, sp)
        var loose = sp > tol
        if loose:
            own_steps += 1
        # the Newton's iterations, step for step, but where MuJoCo itself
        # flips under a 1e-15 kick (its exit tests are scaled by the trace
        # of `d->M`: a scale off shows here first)
        var it_mj = Int(py=md.solver_niter[0])
        if Bool(py=o[3]) and it_ours != it_mj:
            iter_mismatch += 1
            if iter_mismatch <= 3:
                print("    step", s, "Newton iterations ours", it_ours, "MuJoCo", it_mj)
        var nc = Int(Float64(d.meta.data[META_IDX_NUM_CONTACTS]))
        var ncm = Int(py=md.ncon)
        if nc != ncm and own_n:
            count_mismatch += 1
        var nself = 0
        var njaw = 0
        if ncm > 0:
            var fl = md.contact.flex.tolist()
            var ge = md.contact.geom.tolist()
            for c in range(ncm):
                if Int(py=fl[c][0]) == 0 and Int(py=fl[c][1]) == 0:
                    nself += 1
                elif Int(py=ge[c][0]) >= 1:
                    njaw += 1
        if nself != integ.flex.nself and own_n:
            self_mismatch += 1
        jaw_total += njaw
        if njaw > most_jaw:
            most_jaw = njaw
        var mq = md.qpos.flatten().tolist()
        var mv = md.qvel.flatten().tolist()
        var step_v = 0.0
        for i in range(nv):
            var eq = abs(Float64(d.qpos.data[i]) - Float64(py=mq[i]))
            var ev = abs(Float64(d.qvel.data[i]) - Float64(py=mv[i]))
            step_v = max(step_v, ev)
            if loose:
                ratio = max(ratio, max(eq, ev) / sp)
                continue
            worst_q = max(worst_q, eq)
            worst_v = max(worst_v, ev)
            if first_bad < 0 and (eq > tol or ev > tol):
                first_bad = s
        var ztop = Float64(py=md.flexvert_xpos.max(axis=0)[2])
        if ztop > top:
            top = ztop
        if s % 100 == 99:
            print("    step", s + 1, "| contacts", nc, "jaw", njaw, "self", nself, "| |d qvel|", step_v,
                  "| MuJoCo vs itself", sp, "| towel top", ztop)
    print("  pinch and hold", cone, "| nv", nv, "| steps", steps, "| jaw contacts", jaw_total, "(up to", most_jaw,
          "a step) | towel top", top)
    print("    worst |d qpos|", worst_q, " worst |d qvel|", worst_v, "| first step past the bound", first_bad,
          "| steps with another count: contacts", count_mismatch, "self", self_mismatch,
          "Newton iterations", iter_mismatch)
    print("    steps where MuJoCo leaves itself", own_steps, "(by up to", worst_own,
          ") | this engine there, over MuJoCo's own spread", ratio)
    assert_true(most_jaw >= 100, "the jaws hardly held the towel: the gate measures nothing")
    assert_true(top > 0.05, "the towel was not lifted")
    assert_true(count_mismatch == 0, "not MuJoCo's number of contacts on some step")
    assert_true(self_mismatch == 0, "not MuJoCo's number of self-contacts on some step")
    assert_true(iter_mismatch == 0, "not MuJoCo's number of Newton iterations on a step where MuJoCo's own holds")
    assert_true(ratio <= 10.0, "further from MuJoCo than ten times its own spread")
    assert_true(worst_q <= tol, "the positions are not MuJoCo's")
    assert_true(worst_v <= tol, "the velocities are not MuJoCo's")


def test_pinch_and_hold_elliptic() raises:
    print("--- D0's towel pinched and held by moving jaws ---")
    _pinch[ConeType.ELLIPTIC](700, 1e-11)


def test_pinch_and_hold_pyramidal() raises:
    _pinch[ConeType.PYRAMIDAL](700, 1e-11)


def test_pinch_and_hold_pyramidal_loose() raises:
    # at tolerance 1e-10 many more solves end on a test near its threshold:
    # the Newton's iteration counts then hold the scale of the exit tests
    # (the trace of `d->M`, not of the metric) on the pyramidal path too
    _pinch[ConeType.PYRAMIDAL](1000, 1e-11, String("1e-10"))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
