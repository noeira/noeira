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
controls at ZERO. The rollouts end 1.3 apart or more on their worst `qpos`
entry, so a device env that
left those actuators at zero force — the defect this work removes — could not
sit within the bound. (The tendon spring acts in both; its own pass is held by
the other file's mutation C.)

⚠ TWO LANES, DIFFERENT STATES AND ACTIONS, each against its own CPU env.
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
    <spatial name="pull">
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


comptime CpuEnv = Phyics3dEnv[PM, PoseCfg, DType.float64, False]
comptime N_ENVS = 2
comptime Batched = Phyics3dBatchedEnv[PM, PoseCfg, N_ENVS]
comptime NQ = PM.NQ
comptime NV = PM.NV
comptime ACT_DIM = PM.ACTION_DIM
comptime CONTROL_STEPS = 40

# float32 device against float64 host over 160 substeps of free flight under
# two servos and a spring: measured 3.4e-6 and 2.7e-7 on Metal (lanes 0 and
# 1), against 1.57 and 1.37 for the control.
comptime TOL: Float64 = 1e-4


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


def test_the_batched_env_serves_pose_transmissions() raises:
    print("=== pose transmissions: batched device env vs CPU env ===")
    with DeviceContext() as ctx:
        var gpu = Batched(ctx)
        gpu.reset_batch[N_ENVS](Optional(ctx), UInt64(7))

        gpu.d.qpos.download(ctx)
        gpu.d.qvel.download(ctx)
        ctx.synchronize()
        var h_act = ctx.enqueue_create_host_buffer[DT](N_ENVS * ACT_DIM)
        ctx.synchronize()
        for l in range(N_ENVS):
            var q = _qpos(l)
            var v = _qvel(l)
            var c = _ctrl(l)
            for i in range(NQ):
                gpu.d.qpos.data[l * NQ + i] = Scalar[DT](q[i])
            for i in range(NV):
                gpu.d.qvel.data[l * NV + i] = Scalar[DT](v[i])
            for i in range(ACT_DIM):
                h_act[l * ACT_DIM + i] = Scalar[DT](c[i])
        gpu.d.qpos.upload(ctx)
        gpu.d.qvel.upload(ctx)
        ctx.synchronize()

        for _ in range(CONTROL_STEPS):
            ctx.enqueue_copy(gpu._action, h_act)
            gpu.step_batch[N_ENVS](Optional(ctx), 0)
        gpu.d.qpos.download(ctx)
        ctx.synchronize()

        var worst = 0.0
        var least_gap = 0.0
        var travelled = 0.0
        for l in range(N_ENVS):
            var cpu = CpuEnv()
            var ctl = CpuEnv()
            _ = cpu.reset()
            _ = ctl.reset()
            cpu.set_state(_qpos(l), _qvel(l))
            ctl.set_state(_qpos(l), _qvel(l))
            var c = _ctrl(l)
            var a = ContAction[ACT_DIM]()
            var a0 = ContAction[ACT_DIM]()
            for i in range(ACT_DIM):
                a.data[i] = c[i]
                a0.data[i] = 0.0
            # The control keeps the joint motor and drops the four pose
            # actuators (0 = `thr`, 2 = `pt`, 3 = `gt`, 4 = `ps`).
            a0.data[1] = c[1]
            for _ in range(CONTROL_STEPS):
                _ = cpu.step(a)
                _ = ctl.step(a0)
            var w = 0.0
            var g = 0.0
            var q0 = _qpos(l)
            for i in range(NQ):
                var qc = Float64(cpu.d.qpos.data[i])
                var e = abs(Float64(gpu.d.qpos.data[l * NQ + i]) - qc)
                if e > w:
                    w = e
                var e2 = abs(qc - Float64(ctl.d.qpos.data[i]))
                if e2 > g:
                    g = e2
                if i < 3 and abs(qc - q0[i]) > travelled:
                    travelled = abs(qc - q0[i])
            print("  lane", l, " device vs CPU: worst |d qpos| =", w,
                  "   CPU vs CPU without the pose actuators:", g)
            if w > worst:
                worst = w
            if l == 0 or g < least_gap:
                least_gap = g
        print("  worst |d qpos| =", worst, "  least control gap =", least_gap,
              "  the body travelled", travelled, "m")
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


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
