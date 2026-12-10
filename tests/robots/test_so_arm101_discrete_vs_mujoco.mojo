"""SO-ARM101 stepped by `discrete` THROUGH THE ENVIRONMENT, against MuJoCo 4.0.1.

    pixi run mojo run -I . tests/robots/test_so_arm101_discrete_vs_mujoco.mojo

`tests/physics3d/test_discrete_integrator_vs_mujoco.mojo` holds the integrator
itself, built directly. This file holds the route a training script takes:
`SoArm101ReachDiscrete` is `Phyics3dEnv` over a config whose `INTEGRATOR` is
`"discrete"`, and the environment base has to hand that to the Euler
integrator's `DISCRETE` flag at every one of its dispatch points — the
integrator's construction, the pose-transmission scratch, the step. A dispatch
that still read `== "euler"` would send the config to RK4 with nothing said.

⚠ A GATE THAT BYPASSES THE PRODUCTION PATH PROVES IT ONLY BY COINCIDENCE (the
note on `MAX_CONDIM` in `phyics3d_env.mojo` is the precedent), so both
directions are asserted:

  * the environment follows MuJoCo's `discrete` at round-off;
  * it is FAR from MuJoCo's Euler on the same rollout — measured on MuJoCo
    alone, the two integrators are up to 1.8e-2 rad apart over its 1000
    substeps (a servo sits at its forcerange on 154 of them), so an
    environment that quietly stepped Euler, or RK4, could not pass the first.

Same shared-state protocol, poses and controls as
`test_so_arm101_vs_mujoco.mojo`; see that file for why the action is
normalised and the control is rebuilt from the round trip.
"""

from std.math import abs
from std.python import Python, PythonObject
from std.testing import assert_true, TestSuite

from noeira.core.cont_action import ContAction
from noeira.envs.robots.so_arm101 import SoArm101ReachDiscrete
from noeira.envs.robots.so_arm101_xml import SoArm101Model
from noeira.physics3d.fields import actuator_column
from noeira.physics3d.gpu.constants import ACT_IDX_CTRL_MAX, ACT_IDX_CTRL_MIN
from noeira.physics3d.types import IntegratorType

comptime NQ = SoArm101Model.NQ
comptime NU = 6
comptime FRAME_SKIP = 10
comptime CONTROL_STEPS = 100


def _pose(i: Int) -> Float64:
    if i == 0:
        return 0.35
    if i == 1:
        return -1.10
    if i == 2:
        return 0.90
    if i == 3:
        return 0.40
    if i == 4:
        return -0.60
    return 0.25


def _ctrl(i: Int) -> Float64:
    if i == 0:
        return -0.20
    if i == 1:
        return -1.60
    if i == 2:
        return 1.40
    if i == 3:
        return 0.80
    if i == 4:
        return 0.30
    return 1.00


def _mj(integrator: Int) raises -> PythonObject:
    var mujoco = Python.import_module("mujoco")
    var builtins = Python.import_module("builtins")
    var m = mujoco.MjModel.from_xml_path(
        "noeira/envs/robots/assets/so_arm101.xml"
    )
    _ = builtins.setattr(m.opt, "integrator", integrator)
    return m


@fieldwise_init
struct Rollout(Copyable, Movable):
    var vs_discrete: Float64  # worst |d qpos|, env against MuJoCo discrete
    var vs_euler: Float64  # worst |d qpos|, env against MuJoCo Euler
    var mj_gap: Float64  # worst |d qpos|, MuJoCo discrete against MuJoCo Euler
    var sat_steps: Int  # substeps with a servo at its forcerange (MuJoCo)
    var free_steps: Int


def _rollout() raises -> Rollout:
    var warnings = Python.import_module("warnings")
    _ = warnings.filterwarnings("ignore")
    var mujoco = Python.import_module("mujoco")
    var md_m = _mj(IntegratorType.DISCRETE)
    var me_m = _mj(IntegratorType.EULER)
    var md = mujoco.MjData(md_m)
    var me = mujoco.MjData(me_m)
    for i in range(NQ):
        md.qpos[i] = _pose(i)
        me.qpos[i] = _pose(i)
    mujoco.mj_forward(md_m, md)
    mujoco.mj_forward(me_m, me)

    var env = SoArm101ReachDiscrete[DType.float64]()
    _ = env.reset()
    var qp = List[Float64]()
    var qv = List[Float64]()
    for i in range(NQ):
        qp.append(_pose(i))
        qv.append(0.0)
    env.set_state(qp, qv)

    var sf_c = SoArm101Model.make_spec_fields[DType.float64]()
    var c_lo = actuator_column(sf_c, ACT_IDX_CTRL_MIN, NU)
    var c_hi = actuator_column(sf_c, ACT_IDX_CTRL_MAX, NU)
    var a = ContAction[SoArm101Model.ACTION_DIM]()
    for i in range(NU):
        var lo = c_lo[i]
        var hi = c_hi[i]
        var norm = 2.0 * (_ctrl(i) - lo) / (hi - lo) - 1.0
        a.data[i] = norm
        var c = lo + (norm + 1.0) * 0.5 * (hi - lo)
        md.ctrl[i] = c
        me.ctrl[i] = c

    var r = Rollout(0.0, 0.0, 0.0, 0, 0)
    for _ in range(CONTROL_STEPS):
        for _ in range(FRAME_SKIP):
            mujoco.mj_step(md_m, md)
            mujoco.mj_step(me_m, me)
            var any_sat = False
            for k in range(NU):
                var lim = Float64(py=md_m.actuator_forcerange[k][1])
                if abs(Float64(py=md.actuator_force[k])) >= lim:
                    any_sat = True
            if any_sat:
                r.sat_steps += 1
            else:
                r.free_steps += 1
        _ = env.step(a)
        for i in range(NQ):
            var q = Float64(env.d.qpos.data[i])
            var ed = abs(q - Float64(py=md.qpos[i]))
            var ee = abs(q - Float64(py=me.qpos[i]))
            var eg = abs(Float64(py=md.qpos[i]) - Float64(py=me.qpos[i]))
            if ed > r.vs_discrete:
                r.vs_discrete = ed
            if ee > r.vs_euler:
                r.vs_euler = ee
            if eg > r.mj_gap:
                r.mj_gap = eg
    return r.copy()


def test_env_steps_discrete_and_not_something_else() raises:
    """The config's `INTEGRATOR = "discrete"` reaches the integrator."""
    print("=== SoArm101ReachDiscrete vs MuJoCo 4.0.1, 100 control steps ===")
    var r = _rollout()
    print("  env vs MuJoCo discrete : worst |d qpos| =", r.vs_discrete)
    print("  env vs MuJoCo Euler    : worst |d qpos| =", r.vs_euler)
    print("  MuJoCo discrete vs Euler (the size of what is being told apart):",
          r.mj_gap)
    print("  substeps with a servo at its forcerange:", r.sat_steps,
          " without:", r.free_steps)
    assert_true(
        r.mj_gap > 1e-4,
        "MuJoCo's discrete and Euler differ by only " + String(r.mj_gap)
        + " on this rollout; the gate could not tell which one the"
        " environment stepped",
    )
    assert_true(
        r.sat_steps > 20 and r.free_steps > 20,
        "the rollout must cross the servos' forcerange both ways (clamped "
        + String(r.sat_steps) + ", free " + String(r.free_steps)
        + " substeps), or the rule that takes a clamped servo out of the"
        " metric runs one way only",
    )
    assert_true(
        r.vs_discrete < 1e-10,
        "the environment is " + String(r.vs_discrete) + " from MuJoCo's"
        " discrete over the rollout. For scale it is " + String(r.vs_euler)
        + " from MuJoCo's Euler and the two MuJoCo integrators are "
        + String(r.mj_gap) + " apart: a residual near that last number is a"
        " dispatch in `phyics3d_env.mojo` still reading `== \"euler\"`.",
    )
    assert_true(
        r.vs_euler > 0.1 * r.mj_gap,
        "the environment is as close to MuJoCo's EULER (" + String(r.vs_euler)
        + ") as to its discrete — it is not stepping what its config names",
    )
    print("  PASS")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
