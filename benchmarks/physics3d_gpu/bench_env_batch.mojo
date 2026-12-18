"""Env steps a second of any batched robot env, for an A/B of two builds.

    pixi run -e nvidia mojo build -I . -D ENV=1 -D WORLDS=4096 benchmarks/physics3d_gpu/bench_env_batch.mojo -o bench_ant
    ./bench_ant [warmup=200] [steps=400] [rounds=3]

ENV: 0 HalfCheetah, 1 Ant, 2 Humanoid, 3 HumanoidStandup, 4 Walker2d,
5 Hopper, 6 Berkeley Humanoid Lite, 7 Unitree G1 (meshes), 8 mjlab G1 + box,
9 SO-ARM101 reach, 10 SO-101 park with 3 objects, 11 LIBERO object (needs its
asset pack, and few worlds: try 256; an action is a 7-word OSC_POSE one),
12 dm_control quadruped, 13 dm_control humanoid, 14 SO-ARM100 reach,
15 LIBERO goal (as 11; 37 dofs, where 11 has 75).

A timed step is what training runs: an action per world, `step_batch` (the
env's FRAME_SKIP physics steps, then observation, reward and done) and the
selective reset. Actions are uniform in [-1, 1], 16 sets drawn once from a
fixed seed, uploaded before the loop and copied in turn on the device. Worlds
that end an episode are reset, as in training, so the mix of standing and
fallen robots is the env's own. Nothing is launched from a saved state: two
builds whose sums round differently run different trajectories of the same
distribution, and the counters printed beside the time (contacts and Newton
iterations a solve, solves at the cap, mean reward, worlds not finite) say
whether they did the same work.
"""

from max.gpu.host import DeviceBuffer, DeviceContext
from std.random import seed, random_float64
from std.sys import argv, get_defined_int
from std.time import perf_counter_ns

from noeira.nn.constants import DT
from noeira.physics3d.model.model_def import ModelDefLike
from noeira.physics3d.gpu.constants import (
    METADATA_SIZE,
    META_IDX_SOLVER_ACC_ITER,
    META_IDX_SOLVER_ACC_NCON,
    META_IDX_SOLVER_ACC_CAPPED,
)
from noeira.envs.phyics3d_batched_env import Phyics3dBatchedEnv
from noeira.envs.phyics3d_env_config import Phyics3dEnvConfig

from noeira.physics3d.dynamics.osc_pose import ARM_DOF, OscPoseConfig
from noeira.physics3d.dynamics.osc_pose_gpu import build_osc_refs
from noeira.physics3d.parser.runtime_load import parse_model_runtime

comptime ENV = get_defined_int["ENV", 0]()
comptime N = get_defined_int["WORLDS", 4096]()
comptime ACTION_SETS = 16


def _index(names: List[String], want: String) raises -> Int:
    for i in range(len(names)):
        if names[i] == want:
            return i
    raise Error("no '" + want + "' in the scene")


def libero_osc_refs(scene: String) raises -> List[Float64]:
    """The controller's record for a composed LIBERO scene, as
    `tests/libero/test_libero_osc_env.mojo` builds it."""
    var fmd = parse_model_runtime(scene)
    var qadr_all = List[Int]()
    var dadr_all = List[Int]()
    var qa = 0
    var da = 0
    for i in range(len(fmd.joints)):
        qadr_all.append(qa)
        dadr_all.append(da)
        qa += fmd.joints[i].nq
        da += fmd.joints[i].nv
    var dof = List[Int]()
    var qadr = List[Int]()
    var jidx = List[Int]()
    var act = List[Int]()
    var tmin = List[Float64]()
    var tmax = List[Float64]()
    for j in range(ARM_DOF):
        var ji = _index(fmd.joint_names, "robot_joint" + String(j + 1))
        var ai = _index(fmd.actuator_names, "robot_torq_j" + String(j + 1))
        dof.append(dadr_all[ji])
        qadr.append(qadr_all[ji])
        jidx.append(ji)
        act.append(ai)
        tmin.append(fmd.actuators[ai].ctrl_min)
        tmax.append(fmd.actuators[ai].ctrl_max)
    var site = _index(fmd.site_names, "robot_grip_site")
    var g1 = _index(fmd.actuator_names, "robot_gripper_finger_joint1")
    var g2 = _index(fmd.actuator_names, "robot_gripper_finger_joint2")
    var cfg = OscPoseConfig()
    return build_osc_refs(
        dof.copy(), qadr.copy(), jidx.copy(), tmin.copy(), tmax.copy(),
        act.copy(), site, fmd.sites[site].body_id, g1, g2,
        fmd.actuators[g1].ctrl_min, fmd.actuators[g1].ctrl_max,
        fmd.actuators[g2].ctrl_min, fmd.actuators[g2].ctrl_max,
        cfg.kp, cfg.damping_ratio, cfg.output_max_pos, cfg.output_max_ori,
        cfg.nullspace_kp, cfg.gripper_speed,
    )


def bench[
    MODEL: ModelDefLike,
    CONFIG: Phyics3dEnvConfig,
    LANE_DR: Bool = False,
](
    name: String,
    warmup: Int,
    steps: Int,
    rounds: Int,
    osc_refs: List[Float64] = List[Float64](),
) raises:
    comptime ACT = MODEL.ACTION_DIM
    var ctx = DeviceContext()
    var env = Phyics3dBatchedEnv[
        MODEL, CONFIG, N, TERMINATE_ON_UNHEALTHY=True, LANE_DR=LANE_DR
    ](ctx)
    comptime if CONFIG.HAS_OSC_CONTROLLER:
        env.set_osc_refs(osc_refs, ctx)
    env.reset_batch[N](ctx=ctx, rng_seed=UInt64(7))

    seed(11)
    var act_host = ctx.enqueue_create_host_buffer[DT](ACTION_SETS * N * ACT)
    ctx.synchronize()
    var ah = act_host.unsafe_ptr()
    for k in range(ACTION_SETS * N * ACT):
        ah[unsafe_offset=k] = Scalar[DT](random_float64(-1.0, 1.0))
    var act_all = ctx.enqueue_create_buffer[DT](ACTION_SETS * N * ACT)
    ctx.enqueue_copy(act_all, act_host)
    var act_dev = DeviceBuffer[DT](ctx, env.action_ptr(), N * ACT, owning=False)
    ctx.synchronize()

    var done_steps = 0

    @always_inline
    def one_step() raises {imm, mut env, mut act_dev, mut act_all, mut done_steps}:
        ctx.enqueue_copy(
            act_dev,
            act_all.create_sub_buffer[DT](
                (done_steps % ACTION_SETS) * N * ACT, N * ACT
            ),
        )
        env.step_batch[N](ctx=ctx, rng_seed=UInt64(1))
        env.selective_reset_batch[N](
            ctx=ctx, rng_seed=UInt64(done_steps + 1) * 7
        )
        done_steps += 1

    def counter(word: Int) raises {imm, mut env} -> Float64:
        var s: Float64 = 0.0
        for e in range(N):
            s += Float64(env.d.meta.data[e * METADATA_SIZE + word])
        return s

    for _ in range(warmup):
        one_step()
    ctx.synchronize()
    env.d.meta.download(ctx)
    ctx.synchronize()
    var it0 = counter(META_IDX_SOLVER_ACC_ITER)
    var nc0 = counter(META_IDX_SOLVER_ACC_NCON)
    var cap0 = counter(META_IDX_SOLVER_ACC_CAPPED)

    var best: Float64 = 1e30
    var total: Float64 = 0.0
    for _ in range(rounds):
        ctx.synchronize()
        var t0 = perf_counter_ns()
        for _ in range(steps):
            one_step()
        ctx.synchronize()
        var ms = Float64(perf_counter_ns() - t0) / 1e6 / Float64(steps)
        total += ms
        if ms < best:
            best = ms

    env.d.meta.download(ctx)
    env.d.qpos.download(ctx)
    var rew_host = ctx.enqueue_create_host_buffer[DT](N)
    ctx.enqueue_copy(
        rew_host, DeviceBuffer[DT](ctx, env.reward_ptr(), N, owning=False)
    )
    ctx.synchronize()
    comptime STAGES = 1 if CONFIG.INTEGRATOR != "rk4" else 4
    var solves = Float64(N * rounds * steps * CONFIG.FRAME_SKIP * STAGES)
    var bad = 0
    for e in range(N):
        for k in range(MODEL.NQ):
            var v = env.d.qpos.data[e * MODEL.NQ + k]
            if not (abs(v) < Scalar[DT](1e6)):
                bad += 1
                break
    var rew: Float64 = 0.0
    for e in range(N):
        rew += Float64(rew_host.unsafe_ptr()[unsafe_offset=e])
    print(
        "RESULT env=" + name,
        "worlds=" + String(N),
        "integrator=" + String(CONFIG.INTEGRATOR),
        "ms_per_env_step_best=" + String(best),
        "ms_per_env_step_mean=" + String(total / Float64(rounds)),
        "env_steps_per_s=" + String(Int(Float64(N) / best * 1e3)),
    )
    print(
        "CHECK nv=" + String(MODEL.NV),
        "nbody=" + String(MODEL.NBODY),
        "contacts_per_solve="
        + String((counter(META_IDX_SOLVER_ACC_NCON) - nc0) / solves),
        "iters_per_solve="
        + String((counter(META_IDX_SOLVER_ACC_ITER) - it0) / solves),
        "capped_solves="
        + String(Int(counter(META_IDX_SOLVER_ACC_CAPPED) - cap0)),
        "mean_reward=" + String(rew / Float64(N)),
        "worlds_not_finite=" + String(bad),
    )


def main() raises:
    var args = argv()
    var w = Int(String(args[1])) if len(args) > 1 else 200
    var s = Int(String(args[2])) if len(args) > 2 else 400
    var r = Int(String(args[3])) if len(args) > 3 else 3
    comptime if ENV == 0:
        from noeira.envs.half_cheetah import HalfCheetahModel, HalfCheetahConfig
        bench[HalfCheetahModel, HalfCheetahConfig]("HalfCheetah", w, s, r)
    elif ENV == 1:
        from noeira.envs.ant import AntModel, AntConfig
        bench[AntModel, AntConfig]("Ant", w, s, r)
    elif ENV == 2:
        from noeira.envs.humanoid.humanoid_xml import HumanoidModel
        from noeira.envs.humanoid.humanoid_config import HumanoidConfig
        bench[HumanoidModel, HumanoidConfig]("Humanoid", w, s, r)
    elif ENV == 3:
        from noeira.envs.humanoid_standup.humanoid_standup_xml import HumanoidStandupModel
        from noeira.envs.humanoid_standup.humanoid_standup_config import HumanoidStandupConfig
        bench[HumanoidStandupModel, HumanoidStandupConfig]("HumanoidStandup", w, s, r)
    elif ENV == 4:
        from noeira.envs.walker2d.walker2d_xml import Walker2dModel
        from noeira.envs.walker2d.walker2d_config import Walker2dConfig
        bench[Walker2dModel, Walker2dConfig]("Walker2d", w, s, r)
    elif ENV == 5:
        from noeira.envs.hopper.hopper_xml import HopperModel
        from noeira.envs.hopper.hopper_config import HopperConfig
        bench[HopperModel, HopperConfig]("Hopper", w, s, r)
    elif ENV == 6:
        from noeira.envs.robots import BerkeleyHumanoidLiteModel, BerkeleyHumanoidLiteConfig
        bench[BerkeleyHumanoidLiteModel, BerkeleyHumanoidLiteConfig]("BerkeleyHumanoidLite", w, s, r)
    elif ENV == 7:
        from noeira.envs.robots import UnitreeG1Model, UnitreeG1Config
        bench[UnitreeG1Model, UnitreeG1Config]("UnitreeG1", w, s, r)
    elif ENV == 8:
        from noeira.envs.robots import UnitreeG1MjlabBoxModel, UnitreeG1MjlabConfig
        bench[UnitreeG1MjlabBoxModel, UnitreeG1MjlabConfig]("G1MjlabBox", w, s, r)
    elif ENV == 9:
        from noeira.envs.robots.so_arm101 import SoArm101ReachConfig
        from noeira.envs.robots.so_arm101_xml import SoArm101Model
        bench[SoArm101Model, SoArm101ReachConfig]("SoArm101Reach", w, s, r)
    elif ENV == 10:
        from noeira.envs.robots.so101_park_xml import SoArm101ParkK3Model
        from noeira.envs.robots.so101_park_config import So101ParkProbeConfig
        bench[
            SoArm101ParkK3Model,
            So101ParkProbeConfig[SoArm101ParkK3Model.NQ, SoArm101ParkK3Model.NV, 3],
        ]("So101ParkK3", w, s, r)
    elif ENV == 11:
        from noeira.envs.libero.libero_object_config import LiberoObjectOscConfig
        from noeira.envs.libero.models.libero_object_xml import LiberoObjectModel
        bench[LiberoObjectModel, LiberoObjectOscConfig](
            "LiberoObject", w, s, r,
            libero_osc_refs("noeira/envs/libero/scenes/libero_object.xml"),
        )
    elif ENV == 12:
        from noeira.envs.dm_control.quadruped.quadruped_xml import DMQuadrupedWalkModel
        from noeira.envs.dm_control.quadruped.quadruped_config import DMQuadrupedConfig
        bench[DMQuadrupedWalkModel, DMQuadrupedConfig[0.5]]("DMQuadruped", w, s, r)
    elif ENV == 14:
        from noeira.envs.robots.so_arm100 import SoArm100ReachConfig
        from noeira.envs.robots.so_arm100_xml import SoArm100Model
        bench[SoArm100Model, SoArm100ReachConfig]("SoArm100Reach", w, s, r)
    elif ENV == 15:
        from noeira.envs.libero.libero_goal_config import LiberoGoalOscConfig
        from noeira.envs.libero.models.libero_goal_xml import LiberoGoalModel
        bench[LiberoGoalModel, LiberoGoalOscConfig](
            "LiberoGoal", w, s, r,
            libero_osc_refs("noeira/envs/libero/scenes/libero_goal.xml"),
        )
    else:
        from noeira.envs.dm_control.humanoid.humanoid_xml import DMHumanoidModel
        from noeira.envs.dm_control.humanoid.humanoid_config import DMHumanoidConfig
        bench[DMHumanoidModel, DMHumanoidConfig[1.0, False]]("DMHumanoid", w, s, r)
