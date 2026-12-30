"""MuJoCo's constraint islands (`solver/islands.mojo`) under `discrete` with
a flex, this engine against MuJoCo 4.2 on the same MJCF.

The scene has three kinds of tree, each solved its own way:

  * a towel (`flexcomp dim="2"`, 6 x 6) landing on the desk: one island,
    its vertices joined by the metric's couplings and by their contacts.
    It bounces: for a few steps it touches nothing and is an island with
    no row, which takes `qacc_smooth` with no iteration;
  * a 2 kg block resting on the desk, far from the towel: an island of its
    own, with its own exit scale (the inverse trace over its six dofs, not
    over the towel's light vertices);
  * a pendulum swinging free (no contact, no limit): in no island, its dof
    takes `qacc_smooth`, not the warmstart.

WHAT IS HELD

1. Tolerance 1e-14: every position and velocity within 1e-11 on every
   step, the same number of contacts, and the Newton's iteration count
   (summed over the islands) equal to MuJoCo's on every step where
   MuJoCo's own holds under 1e-15 kicks (it moves on 9 steps with the
   elliptic cone, on none with the pyramidal; measured under 4.2).
2. D0's tolerance 1e-6: there the solve stops short and the round-off is
   not damped; MuJoCo against itself under three 1e-15 kicks (+, -,
   random) leaves 1e-11 before step 200 and reaches 1.8e-9, with another
   iteration count on 80 steps (measured). This engine's distance to
   MuJoCo stays within three times MuJoCo's own (running maxima), its
   contacts are MuJoCo's on every step, and its iteration count is
   MuJoCo's on every step until MuJoCo leaves 1e-11 of itself. Past it,
   this engine is a fourth perturbed run: it reads another count where the
   three kicked runs happen to agree on 11 steps of 114 (measured).

BOTH CONES. Each run is held with `cone="elliptic"` and again with
`cone="pyramidal"` (the pyramidal leg of `_newton_solve_env`, its edge
rows grouped by the dofs of their Jacobian row). Measured on the pyramidal
legs: at 1e-14, positions within 5.6e-17 and velocities within 1.3e-15,
and the iteration count is MuJoCo's on all 300 steps. At 1e-6, MuJoCo
leaves 1e-11 of itself from step 254 (its own count moves on 27 steps).
This engine's count is MuJoCo's on all 254 steps before it, and its
distance peaks at 1.59 times MuJoCo's own, at step 267.

NON-VACUITY: MuJoCo must see two islands from the towel's landing (step 7)
on every step, an island with no row on some step, and an unconstrained
dof on every step; at 1e-6 MuJoCo without islands (`<flag
island="disable">`) must end measurably elsewhere than MuJoCo with them.

Run with:
    pixi run mojo run -I . tests/physics3d/test_flex_islands_vs_mujoco.mojo
"""

from std.math import abs
from std.python import Python, PythonObject
from std.testing import assert_true, TestSuite

from noeira.physics3d.fields import Model, Data, DynDims
from noeira.physics3d.types import ConeType
from noeira.physics3d.parser.full_parser import parse_xml_full
from noeira.physics3d.parser.expander import expand_mjcf, flexcomps_of_mjcf
from noeira.physics3d.parser.runtime_load import dims_from_flat, build_model_runtime
from noeira.physics3d.integrator.euler import EulerIntegrator
from noeira.physics3d.gpu.constants import META_IDX_NUM_CONTACTS, META_IDX_SOLVER_ACC_ITER
from noeira.physics3d.flex import FlexWorld, add_flexes

comptime DT = DType.float64
comptime S = Scalar[DT]

comptime STEPS: Int = 300
comptime TOL: Float64 = 1e-11


def _scene(tolerance: String, islands: Bool, cone: String) raises -> String:
    var flag = String("") if islands else String('<flag island="disable"/>')
    return (
        String('<mujoco>\n  <option timestep="0.002" integrator="discrete" solver="Newton" cone="') + cone + String('"'
               ' impratio="10" tolerance="') + tolerance + '" iterations="100">' + flag + '</option>\n'
        + '  <size memory="50M"/>\n  <worldbody>\n'
        + '    <geom name="desk" type="plane" size="1 1 0.05" friction="0.5"/>\n'
        + '    <flexcomp name="towel" type="grid" dim="2" count="6 6 1" spacing="0.02 0.02 0.02"'
        + ' pos="0 0 0.006" radius="0.002" mass="0.0075">\n'
        + '      <contact condim="3" friction="0.3" solref="0.01 1" solimp=".95 .99 .0001" selfcollide="none"/>\n'
        + '      <edge equality="false"/>\n'
        + '      <elasticity young="1e6" poisson="0.3" thickness="3e-4" elastic2d="both" damping="0.01"/>\n'
        + '    </flexcomp>\n'
        + '    <body name="block" pos="0.3 0.05 0.051"><freejoint/>'
        + '<geom type="box" size="0.05 0.04 0.05" mass="2" friction="0.6"/></body>\n'
        + '    <body name="pendulum" pos="-0.3 0 0.5"><joint type="hinge" axis="0 1 0"/>'
        + '<geom type="capsule" fromto="0 0 0 0.2 0 0.05" size="0.01" mass="0.3" contype="0" conaffinity="0"/></body>\n'
        + '  </worldbody>\n</mujoco>\n'
    )


def _niter(md: PythonObject) raises -> Int:
    var n = Int(py=md.nisland)
    n = n if n > 1 else 1
    var t = 0
    for k in range(n):
        t += Int(py=md.solver_niter[k])
    return t


def _run[CONE: Int](tolerance: String, strict: Bool) raises:
    var mujoco = Python.import_module("mujoco")
    var np = Python.import_module("numpy")
    var cone = String("pyramidal") if CONE == ConeType.PYRAMIDAL else String("elliptic")
    var scene = _scene(tolerance, True, cone)
    var mm = mujoco.MjModel.from_xml_string(scene)
    var md = mujoco.MjData(mm)
    var mono_m = mujoco.MjModel.from_xml_string(_scene(tolerance, False, cone))
    var mono = mujoco.MjData(mono_m)
    mujoco.mj_forward(mm, md)
    var nv = Int(py=mm.nv)
    var nq = Int(py=mm.nq)
    # MuJoCo against itself, every velocity 1e-15 off (+, -, random signs)
    var kicked = Python.list()
    var rng = np.random.default_rng(0)
    for k in range(3):
        var dk = mujoco.MjData(mm)
        mujoco.mj_forward(mm, dk)
        if k == 0:
            dk.qvel[:] = md.qvel + 1e-15
        elif k == 1:
            dk.qvel[:] = md.qvel - 1e-15
        else:
            dk.qvel[:] = md.qvel + rng.choice(Python.list(-1e-15, 1e-15), nv)
        kicked.append(dk)

    var flat = expand_mjcf(scene, String("."))
    var fmd = parse_xml_full(flat, String("."))
    var dims = dims_from_flat(fmd, max_contacts=512)
    assert_true(dims.get_nv() == nv and dims.get_nq() == nq, "the loaded model does not have MuJoCo's nq, nv")
    var m = Model[DT, DynDims](dims)
    build_model_runtime[DT](fmd, dims, m)
    var d = Data[DT, DynDims, 1](dims)
    var integ = EulerIntegrator[
        DT, DynDims, CONE, 1, "newton", MAX_CONDIM=3, NOSLIP_ITER=0,
        CRBA_TREEWALK=True, FLEX=FlexWorld[DT], DISCRETE=True,
    ](dims)
    var specs = flexcomps_of_mjcf(scene, String("."))
    add_flexes[DT, DynDims](integ.flex, specs, fmd, m, dims)
    var q0 = md.qpos.tolist()
    for i in range(nq):
        d.qpos.data[i] = S(Float64(py=q0[i]))
    for i in range(nv):
        d.qvel.data[i] = S(0)

    var worst_q = 0.0
    var worst_v = 0.0
    var first_bad = -1
    var count_off = 0
    var iter_off = 0
    var iter_self_off = 0
    var iter_checked = 0
    var two_islands = 0
    var first_two = -1
    var no_row = 0
    var free_dof = 0
    var ours_max = 0.0
    var self_max = 0.0
    var worst_ratio = 0.0
    var ratio_at = -1
    for s in range(STEPS):
        for i in range(nv):
            d.qfrc.data[i] = S(0)
        integ.flex.apply_passive[DynDims, 1](d)
        var it0 = Int(Float64(d.meta.data[META_IDX_SOLVER_ACC_ITER]))
        integ.step["cpu"](d, m)
        var it_ours = Int(Float64(d.meta.data[META_IDX_SOLVER_ACC_ITER])) - it0
        mujoco.mj_step(mm, md)
        mujoco.mj_step(mono_m, mono)
        var sp = 0.0
        var it_mj = _niter(md)
        var it_holds = True
        for k in range(3):
            mujoco.mj_step(mm, kicked[k])
            var e = Float64(py=np.abs(md.qvel - kicked[k].qvel).max())
            sp = e if e > sp else sp
            if _niter(kicked[k]) != it_mj:
                it_holds = False
        if not it_holds:
            iter_self_off += 1
        # compared while MuJoCo is within round-off of itself
        if sp > TOL or self_max > TOL:
            it_holds = False
        var nisl = Int(py=md.nisland)
        if nisl == 2:
            two_islands += 1
            if first_two < 0:
                first_two = s
        for k in range(nisl):
            if Int(py=md.island_nefc[k]) == 0:
                no_row += 1
                break
        if Int(py=(md.dof_island < 0).sum()) > 0:
            free_dof += 1
        var mq = md.qpos.tolist()
        var mv = md.qvel.tolist()
        var ev = 0.0
        var eq = 0.0
        for i in range(nv):
            var e = abs(Float64(d.qvel.data[i]) - Float64(py=mv[i]))
            ev = e if e > ev else ev
        for i in range(nq):
            var e = abs(Float64(d.qpos.data[i]) - Float64(py=mq[i]))
            eq = e if e > eq else eq
        worst_v = ev if ev > worst_v else worst_v
        worst_q = eq if eq > worst_q else worst_q
        if first_bad < 0 and (ev > TOL or eq > TOL):
            first_bad = s
        ours_max = ev if ev > ours_max else ours_max
        self_max = sp if sp > self_max else self_max
        if self_max > 1e-13:
            var r = ours_max / self_max
            if r > worst_ratio:
                worst_ratio = r
                ratio_at = s
        if Int(Float64(d.meta.data[META_IDX_NUM_CONTACTS])) != Int(py=md.ncon):
            count_off += 1
        if it_holds:
            iter_checked += 1
        if it_holds and it_ours != it_mj:
            iter_off += 1
            if iter_off <= 3:
                print("    step", s, "Newton iterations ours", it_ours, "MuJoCo", it_mj)
    var mono_off = Float64(py=np.abs(md.qvel - mono.qvel).max())
    print("  tolerance", tolerance, "| steps with two islands", two_islands, "from step", first_two,
          "| with an island of no row", no_row, "| with an unconstrained dof", free_dof,
          "| contacts at the end", Int(py=md.ncon))
    print("  worst |d qpos|", worst_q, " |d qvel|", worst_v, "| first past", TOL, first_bad,
          "| MuJoCo vs itself, |d qvel|", self_max, "worst ratio", worst_ratio, "at step", ratio_at)
    print("  steps with another count: contacts", count_off, "Newton iterations", iter_off, "of", iter_checked,
          "compared (MuJoCo's own count moves on", iter_self_off, "steps) | MuJoCo without islands, |d qvel| at the end",
          mono_off)
    # one island (the block) until the towel lands, then two on every step
    assert_true(first_two >= 0 and first_two < 20 and two_islands == STEPS - first_two,
                "MuJoCo did not see the towel and the block as two islands from the landing on")
    assert_true(no_row > 0, "MuJoCo never had an island with no row: that branch is not exercised")
    assert_true(free_dof == STEPS, "MuJoCo did not leave the pendulum unconstrained on every step")
    assert_true(count_off == 0, "not MuJoCo's number of contacts on some step")
    assert_true(iter_off == 0, "not MuJoCo's number of Newton iterations where MuJoCo's own holds")
    assert_true(iter_checked >= 180, "too few steps had their iteration count compared")
    if strict:
        assert_true(iter_self_off <= 15, "MuJoCo's own iteration count moves under the kick: not a round-off case")
        assert_true(first_bad < 0, "a position or a velocity is not MuJoCo's")
    else:
        assert_true(self_max > 1e-11, "MuJoCo stays within round-off of itself: the band measures nothing")
        assert_true(worst_ratio <= 3.0, "this engine leaves MuJoCo faster than MuJoCo leaves itself")
        assert_true(mono_off > 1e-9, "MuJoCo ends where it ends without islands: the islands are not exercised")


def test_islands_round_off() raises:
    print("--- a towel, a block, a free pendulum: MuJoCo's islands at tolerance 1e-14 ---")
    _run[ConeType.ELLIPTIC](String("1e-14"), True)


def test_islands_at_d0s_tolerance() raises:
    print("--- a towel, a block, a free pendulum: MuJoCo's islands at tolerance 1e-6, in MuJoCo's own band ---")
    _run[ConeType.ELLIPTIC](String("1e-06"), False)


def test_islands_pyramidal_round_off() raises:
    print("--- the same scene, pyramidal cone: MuJoCo's islands at tolerance 1e-14 ---")
    _run[ConeType.PYRAMIDAL](String("1e-14"), True)


def test_islands_pyramidal_at_d0s_tolerance() raises:
    print("--- the same scene, pyramidal cone: MuJoCo's islands at tolerance 1e-6, in MuJoCo's own band ---")
    _run[ConeType.PYRAMIDAL](String("1e-06"), False)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
