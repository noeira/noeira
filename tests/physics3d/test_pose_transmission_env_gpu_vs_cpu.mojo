"""Pose transmissions THROUGH THE ENVIRONMENTS: batched device env vs CPU env.

    pixi run -e apple mojo run -I . tests/physics3d/test_pose_transmission_env_gpu_vs_cpu.mojo

`test_pose_transmission_gpu_vs_cpu.mojo` holds the device pass itself, one
call, against the CPU pass and against MuJoCo. This file holds the route a
training run takes: `Phyics3dBatchedEnv.step_batch` has to launch that pass
after its actuation kernel at every substep, for a model that declares
`pose_transmissions=True` — and a model that did not is refused at build, so
what is left to get wrong is the wiring: the launch missing, at the wrong
cadence, on the wrong activation slab, before the actuation kernel zeroes
`qfrc`.

⚠ A GATE THAT BYPASSES THE PRODUCTION PATH PROVES IT ONLY BY COINCIDENCE, so
both sides here are environments: `Phyics3dEnv` (float64) per lane, stepped
with `step`, and `Phyics3dBatchedEnv` (float32) stepped with `step_batch`.

Same fixture as the pass's own gate: a free body with an off-axis site motor,
a joint motor, a servo on a spatial tendon that wraps a sphere, a filtered
`<general>` on a second spatial tendon that has a spring and a damper.
Gravity is off and nothing touches anything, so every motion is actuation.

⚠ THE CONTROL: the same CPU environment with the four pose actuators'
controls at ZERO. The rollouts end 0.9 apart or more on their worst `qpos`
entry, so a device env that
left those actuators at zero force — the defect this work removes — could not
sit within the bound. (The tendon spring acts in both; its own pass is held by
the other file's mutation C.)

⚠ TWO LANES, DIFFERENT STATES AND ACTIONS, each against its own CPU env.

UNDER `discrete` the servos on the sites and on the spatial tendon, the
tendon's spring and the tendon's limit are rows of the device's Newton solve:
the servos' rows are switched by the flags the device pose pass publishes,
and a spatial tendon's length and Jacobian come from a table a kernel of
their own fills each step (`dynamics/tendon_table.mojo`). The control there
is the CPU's Euler environment. A second fixture with SITE transmissions only
runs the same way.

⚠ THE TABLE EXISTS BECAUSE THIS FILE FAILED. With the tendon's routing
inlined in the device's solve kernel, this rollout under `discrete` was
2.3e-4 from the CPU on the lane whose tendon wraps and whose servo is free,
and a tendon at its limit 0.03 to 0.2 — while a float32 CPU environment was
1e-7 from the float64 one. See `tendon_table.mojo`.

MUTATIONS OF THE WIRING, one build each, all red: the launch removed (the
device ends at the control's distance), the launch on the first substep only,
the device pose pass not publishing the servos' flags under `discrete` (the
device ends at Euler's distance, 0.041 and 0.104), the table kernel not
launched (3.2 and 8.7e-4 on the spatial fixture; the site fixture, which
reads no table, unchanged).
"""

from max.gpu.host import DeviceContext
from std.math import abs, sqrt
from std.testing import assert_true, TestSuite

from noeira.nn.constants import DT
from noeira.core.cont_action import ContAction
from noeira.envs.phyics3d_env import Phyics3dEnv
from noeira.envs.phyics3d_batched_env import Phyics3dBatchedEnv
from noeira.envs.phyics3d_env_config import Phyics3dEnvConfig
from noeira.physics3d.fields import Data, DimsLike
from noeira.physics3d.parser import parse_xml, ModelDefFromXML
from noeira.physics3d.model.model_def import ModelDefLike
from noeira.physics3d.types import ConeType

comptime XML = """
<mujoco model="pose transmission env">
  <option timestep="0.002" gravity="0 0 0"/>
  <worldbody>
    <body name="drone" pos="0 0 1">
      <freejoint name="root"/>
      <geom name="gb" type="box" size="0.1 0.1 0.02" density="500"/>
      <geom name="wrap" type="sphere" pos="0.1 0 0.04" size="0.03"
            contype="0" conaffinity="0"/>
      <site name="thrust" pos="0.08 0.06 0.01" euler="0 12 25" size="0.01"/>
      <site name="a0" pos="-0.05 0.02 0.03" size="0.005"/>
      <body name="arm" pos="0.1 0 0">
        <joint name="el" type="hinge" axis="0 1 0" damping="0.05"/>
        <geom name="ga" type="capsule" fromto="0 0 0 0.15 0 0" size="0.02"/>
        <site name="a1" pos="0.11 0.02 0.03" size="0.005"/>
        <body name="fore" pos="0.15 0 0">
          <joint name="wr" type="hinge" axis="0 0 1" damping="0.05"/>
          <geom name="gf" type="capsule" fromto="0 0 0 0.1 0 0" size="0.015"/>
          <site name="a2" pos="0.1 0.01 0.02" size="0.005"/>
        </body>
      </body>
    </body>
  </worldbody>
  <tendon>
    <!-- A RANGE, so the tendon's LIMIT row is in the solve: lane 0 starts
         beyond it (0.266) and lane 1 inside (0.243). -->
    <spatial name="pull" limited="true" range="0 0.25">
      <site site="a0"/>
      <geom geom="wrap"/>
      <site site="a1"/>
    </spatial>
    <spatial name="spring" stiffness="40" damping="1.5" springlength="0.05">
      <site site="a1"/>
      <site site="a2"/>
    </spatial>
  </tendon>
  <actuator>
    <motor name="thr" site="thrust" gear="0 0 1 0 0 -0.0201"/>
    <motor name="mel" joint="el" gear="2"/>
    <position name="pt" tendon="pull" kp="50" kv="2" gear="1.7"
              ctrlrange="0 0.5" forcerange="-9 9"/>
    <general name="gt" tendon="spring" dyntype="filter" dynprm="0.04"
             gear="0.6" gainprm="30" biastype="affine" biasprm="0 -30 -1"
             ctrlrange="-1 1"/>
    <position name="ps" site="a2" kp="3" kv="0.4" gear="0 1 0 0.02 0 0"/>
  </actuator>
</mujoco>
"""

comptime p = parse_xml(XML)

comptime PM = ModelDefFromXML[
    xml=XML, nbody=p.NBODY, njoint=p.NJOINT, nq=p.NQ, nv=p.NV,
    ngeom=p.NGEOM, nact=p.NACT, ntex=p.NTEX, nmat=p.NMAT, nlight=p.NLIGHT,
    ncam=p.NCAM, nsite=p.NSITE, max_tendon=p.NTENDON,
    cone_type=ConeType.PYRAMIDAL, max_contacts=8, max_condim=p.MAX_CONDIM,
    nexclude=p.NEXCLUDE, npair=p.NPAIR,
    obs_dim_override=p.NQ + p.NV, obs_qpos_skip=0,
    timestep=p.TIMESTEP, na=1, pose_transmissions=True,
]


# The same bodies with SITE transmissions only: what the device serves under
# `discrete` (a spatial tendon's rows are refused there, see
# `discrete_refusal`). A thrust motor, a stiff position servo and a velocity
# servo on sites of the two child links, and the joint motor.
comptime XML_SITES = """
<mujoco model="site transmissions env">
  <option timestep="0.002" gravity="0 0 0"/>
  <worldbody>
    <body name="drone" pos="0 0 1">
      <freejoint name="root"/>
      <geom name="gb" type="box" size="0.1 0.1 0.02" density="500"/>
      <site name="thrust" pos="0.08 0.06 0.01" euler="0 12 25" size="0.01"/>
      <body name="arm" pos="0.1 0 0">
        <joint name="el" type="hinge" axis="0 1 0" damping="0.05"/>
        <geom name="ga" type="capsule" fromto="0 0 0 0.15 0 0" size="0.02"/>
        <site name="a1" pos="0.11 0.02 0.03" euler="10 0 20" size="0.005"/>
        <body name="fore" pos="0.15 0 0">
          <joint name="wr" type="hinge" axis="0 0 1" damping="0.05"/>
          <geom name="gf" type="capsule" fromto="0 0 0 0.1 0 0" size="0.015"/>
          <site name="a2" pos="0.1 0.01 0.02" size="0.005"/>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="thr" site="thrust" gear="0 0 1 0 0 -0.0201"/>
    <motor name="mel" joint="el" gear="2"/>
    <position name="ps" site="a2" kp="400" kv="20" gear="0 1 0 0.02 0 0"/>
    <velocity name="vs" site="a1" kv="30" gear="0 0 1 0 0.05 0"/>
  </actuator>
</mujoco>
"""

comptime psi = parse_xml(XML_SITES)

comptime PS = ModelDefFromXML[
    xml=XML_SITES, nbody=psi.NBODY, njoint=psi.NJOINT, nq=psi.NQ, nv=psi.NV,
    ngeom=psi.NGEOM, nact=psi.NACT, ntex=psi.NTEX, nmat=psi.NMAT,
    nlight=psi.NLIGHT, ncam=psi.NCAM, nsite=psi.NSITE,
    max_tendon=psi.NTENDON, cone_type=ConeType.PYRAMIDAL, max_contacts=8,
    max_condim=psi.MAX_CONDIM, nexclude=psi.NEXCLUDE, npair=psi.NPAIR,
    obs_dim_override=psi.NQ + psi.NV, obs_qpos_skip=0,
    timestep=psi.TIMESTEP, pose_transmissions=True,
]


struct PoseCfg(Phyics3dEnvConfig):
    comptime FRAME_SKIP: Int = 4
    comptime MAX_STEPS: Int = 1000
    comptime INTEGRATOR_WS_EXTRA: Int = 0
    comptime SYNC_FK_AFTER_STEP: Bool = True
    comptime INTEGRATOR: StaticString = "euler"
    # The trait's default device hooks: reward 0, the model's default
    # observation. This gate reads `qpos`, not either of them.
    comptime HAS_GPU_HOOKS: Bool = True

    @staticmethod
    def custom_extract_obs_cpu[DTYPE: DType, D: DimsLike](
        d: Data[DTYPE, D, 1],
        m_bodies: List[Scalar[DTYPE]], m_joints: List[Scalar[DTYPE]],
        m_geoms: List[Scalar[DTYPE]], m_sites: List[Scalar[DTYPE]],
        mut obs: List[Scalar[DTYPE]],
    ) -> Bool:
        for i in range(D.NQ):
            obs.append(d.qpos.data[i])
        for i in range(D.NV):
            obs.append(d.qvel.data[i])
        return True

    @staticmethod
    def compute_reward_and_done_cpu[DTYPE: DType, D: DimsLike](
        d: Data[DTYPE, D, 1],
        m_bodies: List[Scalar[DTYPE]], m_joints: List[Scalar[DTYPE]],
        m_geoms: List[Scalar[DTYPE]], m_sites: List[Scalar[DTYPE]],
        prev_x: Scalar[DTYPE], actions: List[Float64], step_count: Int,
        frame_skip: Int,
    ) -> Tuple[Scalar[DTYPE], Bool]:
        return (Scalar[DTYPE](0), False)

    @staticmethod
    def get_timestep() -> Float64:
        return Float64(PM.TIMESTEP)



struct PoseCfgDiscrete(Phyics3dEnvConfig):
    comptime FRAME_SKIP: Int = 4
    comptime MAX_STEPS: Int = 1000
    comptime INTEGRATOR_WS_EXTRA: Int = 0
    comptime SYNC_FK_AFTER_STEP: Bool = True
    comptime INTEGRATOR: StaticString = "discrete"
    # The trait's default device hooks: reward 0, the model's default
    # observation. This gate reads `qpos`, not either of them.
    comptime HAS_GPU_HOOKS: Bool = True

    @staticmethod
    def custom_extract_obs_cpu[DTYPE: DType, D: DimsLike](
        d: Data[DTYPE, D, 1],
        m_bodies: List[Scalar[DTYPE]], m_joints: List[Scalar[DTYPE]],
        m_geoms: List[Scalar[DTYPE]], m_sites: List[Scalar[DTYPE]],
        mut obs: List[Scalar[DTYPE]],
    ) -> Bool:
        for i in range(D.NQ):
            obs.append(d.qpos.data[i])
        for i in range(D.NV):
            obs.append(d.qvel.data[i])
        return True

    @staticmethod
    def compute_reward_and_done_cpu[DTYPE: DType, D: DimsLike](
        d: Data[DTYPE, D, 1],
        m_bodies: List[Scalar[DTYPE]], m_joints: List[Scalar[DTYPE]],
        m_geoms: List[Scalar[DTYPE]], m_sites: List[Scalar[DTYPE]],
        prev_x: Scalar[DTYPE], actions: List[Float64], step_count: Int,
        frame_skip: Int,
    ) -> Tuple[Scalar[DTYPE], Bool]:
        return (Scalar[DTYPE](0), False)

    @staticmethod
    def get_timestep() -> Float64:
        return Float64(PM.TIMESTEP)


comptime N_ENVS = 2
comptime NQ = PM.NQ
comptime NV = PM.NV
comptime CONTROL_STEPS = 40

# float32 device against float64 host over 160 substeps of free flight under
# two servos, a spring and a tendon at its limit: measured on Metal at most
# 4.6e-7 under Euler (against 0.9 and more for the control) and 2.1e-6 under
# `discrete` (against 2.3e-3 and more between CPU discrete and CPU Euler).
comptime TOL: Float64 = 1e-4
comptime TOL_DISC: Float64 = 2e-5


def _qpos(l: Int) -> List[Float64]:
    if l == 0:
        return [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.3, -0.2]
    var n = sqrt(0.9 * 0.9 + 0.1 * 0.1 + 0.3 * 0.3 + 0.2 * 0.2)
    return [0.2, -0.1, 1.1, 0.9 / n, 0.1 / n, -0.3 / n, 0.2 / n, -0.4, 0.5]


def _qvel(l: Int) -> List[Float64]:
    if l == 0:
        return [0.1, -0.2, 0.05, 0.3, -0.1, 0.2, 0.8, -0.6]
    return [-0.3, 0.1, 0.2, -0.5, 0.4, 0.1, -1.1, 0.7]


def _ctrl(l: Int) -> List[Float64]:
    if l == 0:
        return [3.4, 0.7, 0.21, 0.5, 0.4]
    return [1.2, -0.4, 0.33, -0.6, -0.3]


def _ctrl_sites(l: Int) -> List[Float64]:
    # thr, mel, ps, vs
    if l == 0:
        return [3.4, 0.7, 0.02, 0.5]
    return [1.2, -0.4, -0.03, -0.6]


def _cpu_final[FM: ModelDefLike, C: Phyics3dEnvConfig](
    l: Int, c: List[Float64], zero_pose: Bool
) raises -> List[Float64]:
    """Lane `l`'s `qpos` after the rollout, through `Phyics3dEnv[FM, C]`.

    `zero_pose` keeps the joint motor (actuator 1) and drops every other
    actuator, which are the pose transmissions: the control.
    """
    var env = Phyics3dEnv[FM, C, DType.float64, False]()
    _ = env.reset()
    env.set_state(_qpos(l), _qvel(l))
    var a = ContAction[FM.ACTION_DIM]()
    for i in range(FM.ACTION_DIM):
        a.data[i] = 0.0 if zero_pose and i != 1 else c[i]
    for _ in range(CONTROL_STEPS):
        _ = env.step(a)
    var out = List[Float64]()
    for i in range(NQ):
        out.append(Float64(env.d.qpos.data[i]))
    return out^


def _gpu_final[FM: ModelDefLike, C: Phyics3dEnvConfig](
    ctx: DeviceContext[], c0: List[Float64], c1: List[Float64]
) raises -> List[Float64]:
    """Both lanes' `qpos` after the rollout, through `Phyics3dBatchedEnv`."""
    comptime ACT_DIM = FM.ACTION_DIM
    var gpu = Phyics3dBatchedEnv[FM, C, N_ENVS](ctx)
    gpu.reset_batch[N_ENVS](Optional(ctx), UInt64(7))
    gpu.d.qpos.download(ctx)
    gpu.d.qvel.download(ctx)
    ctx.synchronize()
    var h_act = ctx.enqueue_create_host_buffer[DT](N_ENVS * ACT_DIM)
    ctx.synchronize()
    for l in range(N_ENVS):
        var q = _qpos(l)
        var v = _qvel(l)
        for i in range(NQ):
            gpu.d.qpos.data[l * NQ + i] = Scalar[DT](q[i])
        for i in range(NV):
            gpu.d.qvel.data[l * NV + i] = Scalar[DT](v[i])
        for i in range(ACT_DIM):
            h_act[l * ACT_DIM + i] = Scalar[DT](c0[i] if l == 0 else c1[i])
    gpu.d.qpos.upload(ctx)
    gpu.d.qvel.upload(ctx)
    ctx.synchronize()
    for _ in range(CONTROL_STEPS):
        ctx.enqueue_copy(gpu._action, h_act)
        gpu.step_batch[N_ENVS](Optional(ctx), 0)
    gpu.d.qpos.download(ctx)
    ctx.synchronize()
    var out = List[Float64]()
    for i in range(N_ENVS * NQ):
        out.append(Float64(gpu.d.qpos.data[i]))
    return out^


def _worst(a: List[Float64], ao: Int, b: List[Float64]) -> Float64:
    var w = 0.0
    for i in range(NQ):
        var e = abs(a[ao + i] - b[i])
        if e > w:
            w = e
    return w


def test_the_batched_env_serves_pose_transmissions() raises:
    print("=== pose transmissions: batched device env vs CPU env ===")
    with DeviceContext() as ctx:
        var g = _gpu_final[PM, PoseCfg](ctx, _ctrl(0), _ctrl(1))
        var worst = 0.0
        var least_gap = 0.0
        for l in range(N_ENVS):
            var cpu = _cpu_final[PM, PoseCfg](l, _ctrl(l), False)
            var ctl = _cpu_final[PM, PoseCfg](l, _ctrl(l), True)
            var w = _worst(g, l * NQ, cpu)
            var gp = _worst(cpu, 0, ctl)
            print("  lane", l, " device vs CPU: worst |d qpos| =", w,
                  "   CPU vs CPU without the pose actuators:", gp)
            if w > worst:
                worst = w
            if l == 0 or gp < least_gap:
                least_gap = gp
        assert_true(
            least_gap > 100.0 * TOL,
            "the pose actuators move the CPU rollout by only "
            + String(least_gap) + "; the bound " + String(TOL) + " could not"
            " tell a device env that left them at zero force",
        )
        assert_true(
            worst < TOL,
            "the batched device env is " + String(worst) + " from the CPU env"
            " after " + String(CONTROL_STEPS) + " control steps (bound "
            + String(TOL) + "). The CPU env without the pose actuators is "
            + String(least_gap) + " away: a residual near that is"
            " `step_batch` not launching `apply_pose_transmission_gpu`.",
        )
        print("  PASS")


def test_the_batched_env_serves_site_servos_under_discrete() raises:
    """Under `discrete` a servo on a site is a row of the device's Newton
    solve whose Jacobian is rebuilt each step from the device's own
    kinematics, switched by the "live this step" flag the device pose pass
    publishes.

    ⚠ THE CONTROL IS THE EULER ENVIRONMENT ON THE CPU. If the device stepped
    Euler, or `discrete` without those rows, it could not sit within the
    bound of the CPU's `discrete`.
    """
    print("=== site servos under discrete: batched device env vs CPU env ===")
    with DeviceContext() as ctx:
        var g = _gpu_final[PS, PoseCfgDiscrete](
            ctx, _ctrl_sites(0), _ctrl_sites(1)
        )
        var worst = 0.0
        var least_gap = 0.0
        for l in range(N_ENVS):
            var cpu = _cpu_final[PS, PoseCfgDiscrete](l, _ctrl_sites(l), False)
            var eul = _cpu_final[PS, PoseCfg](l, _ctrl_sites(l), False)
            var w = _worst(g, l * NQ, cpu)
            var gp = _worst(cpu, 0, eul)
            print("  lane", l, " device vs CPU, discrete: worst |d qpos| =", w,
                  "   CPU discrete vs CPU Euler:", gp)
            if w > worst:
                worst = w
            if l == 0 or gp < least_gap:
                least_gap = gp
        assert_true(
            least_gap > 50.0 * TOL_DISC,
            "discrete and Euler end only " + String(least_gap) + " apart on"
            " the CPU; the bound " + String(TOL_DISC) + " could not tell which"
            " one the device stepped",
        )
        assert_true(
            worst < TOL_DISC,
            "under discrete the batched device env is " + String(worst)
            + " from the CPU env (bound " + String(TOL_DISC) + "); CPU discrete"
            " and CPU Euler are " + String(least_gap) + " apart. A residual"
            " near that is the device stepping Euler, or its metric rows for"
            " the site servos missing.",
        )
        print("  PASS")


def test_the_batched_env_serves_spatial_tendons_under_discrete() raises:
    """The fixture with the spatial tendons, under `discrete`: the servo on
    the wrapped tendon, the tendon's spring and the tendon's LIMIT are rows of
    the device's solve, on the Jacobians the table kernel wrote.

    ⚠ THE CONTROL IS THE EULER ENVIRONMENT ON THE CPU, as for the site
    fixture.
    """
    print("=== spatial tendons under discrete: batched device env vs CPU env ===")
    with DeviceContext() as ctx:
        var g = _gpu_final[PM, PoseCfgDiscrete](ctx, _ctrl(0), _ctrl(1))
        var worst = 0.0
        var least_gap = 0.0
        for l in range(N_ENVS):
            var cpu = _cpu_final[PM, PoseCfgDiscrete](l, _ctrl(l), False)
            var eul = _cpu_final[PM, PoseCfg](l, _ctrl(l), False)
            var w = _worst(g, l * NQ, cpu)
            var gp = _worst(cpu, 0, eul)
            print("  lane", l, " device vs CPU, discrete: worst |d qpos| =", w,
                  "   CPU discrete vs CPU Euler:", gp)
            if w > worst:
                worst = w
            if l == 0 or gp < least_gap:
                least_gap = gp
        assert_true(
            least_gap > 50.0 * TOL_DISC,
            "discrete and Euler end only " + String(least_gap) + " apart on"
            " the CPU; the bound " + String(TOL_DISC) + " could not tell which"
            " one the device stepped",
        )
        assert_true(
            worst < TOL_DISC,
            "under discrete the batched device env is " + String(worst)
            + " from the CPU env (bound " + String(TOL_DISC) + "); CPU discrete"
            " and CPU Euler are " + String(least_gap) + " apart. 2e-4 on the"
            " lane whose tendon wraps is what the routing inlined in the"
            " solve kernel gave; 0.03 and more, a tendon at its limit.",
        )
        print("  PASS")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
