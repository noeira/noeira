"""Robots on the one-warp kernels, stepped by their batched env against their
CPU env. NVIDIA only.

`test_warp_fk_gpu`, `test_warp_rne_gpu`, `test_warp_chol_gpu`,
`test_warp_pairs_gpu` and `test_newton_warp_fields` hold each kernel to the
kernel it stands for. This file holds the WIRING, which they do not run: the
two integrators launch those kernels in place of others, and a field a skipped
kernel used to write and that no new one writes keeps its last value with
nothing failing. RK4 asks it four times a step, at poses its stages move.

  - the Ant (RK4, a free root, spheres and capsules on a plane);
  - Walker2D (RK4, a planar root);
  - HalfCheetah (Euler, a planar root);
  - Berkeley Humanoid Lite (Euler, a free root, 28 dofs);
  - the SO-101 arm and three loose boxes, two of them stacked (Euler, four
    trees, meshes);
  - the Gym Humanoid and HumanoidStandup (RK4, a free root), one on its feet
    and one on its back: their two tendons put no row in the solve;
  - the mjlab G1 and the box it carries (Euler, two free roots), on the
    elliptic cone with condim 4: the box lies on its forearms;
  - dm_control's quadruped (Euler, a free root), whose tendon equalities keep
    its Newton solve on the blocked kernel: the dynamics alone are one-warp,
    and its sensors read the velocities `rne_warp` writes.

Two lanes, each from its own state, and each against its own run of the CPU
env in float64. Compared after every env step: `qpos`, `qvel` and the sensors
(those the model has), absolute plus relative to the world's largest value.
The window is short because contacts amplify a float32 rounding; the bars are
ten times what that gives over it, far below what a stale field does.

Checked on every run, so that the comparison is of what it says:
  - THE ROUTE: which kernel computed the bias forces is read from
    `scratch.rne_cfrc`, which only `compute_bias_forces_rne` writes: filled
    with 777 before the first step, it must still hold it after the last. And
    which Newton kernel ran, from `scratch.L`: the factor of `M` is formed for
    the blocked kernel's route alone;
  - every lane had contacts in the window, and `qpos` moved by more than 100
    times the bar.

Run: pixi run -e nvidia mojo run -I . tests/physics3d/test_warp_route_envs_gpu.mojo
"""

from std.math import abs, sin, sqrt
from max.gpu.host import default_accelerator

from max.gpu.host import DeviceContext

from noeira.core.cont_action import ContAction
from noeira.envs.ant.ant_config import AntConfig
from noeira.envs.ant.ant_xml import AntModel
from noeira.envs.dm_control.quadruped.quadruped_config import DMQuadrupedConfig
from noeira.envs.dm_control.quadruped.quadruped_xml import DMQuadrupedWalkModel
from noeira.envs.half_cheetah import HalfCheetahConfig, HalfCheetahModel
from noeira.envs.humanoid.humanoid_config import HumanoidConfig
from noeira.envs.humanoid.humanoid_xml import HumanoidModel
from noeira.envs.humanoid_standup.humanoid_standup_config import (
    HumanoidStandupConfig,
)
from noeira.envs.humanoid_standup.humanoid_standup_xml import (
    HumanoidStandupModel,
)
from noeira.envs.phyics3d_batched_env import Phyics3dBatchedEnv
from noeira.envs.phyics3d_env import Phyics3dEnv
from noeira.envs.phyics3d_env_config import Phyics3dEnvConfig
from noeira.envs.robots import (
    BerkeleyHumanoidLiteConfig,
    BerkeleyHumanoidLiteModel,
)
from noeira.envs.robots.unitree_g1_mjlab_box_xml import (
    UnitreeG1MjlabBoxModel,
)
from noeira.envs.robots.unitree_g1_mjlab_config import UnitreeG1MjlabConfig
from noeira.envs.robots.so101_park_config import So101ParkProbeConfig
from noeira.envs.robots.so101_park_xml import SoArm101ParkK3Model
from noeira.envs.walker2d.walker2d_config import Walker2dConfig
from noeira.envs.walker2d.walker2d_xml import Walker2dModel
from noeira.nn.constants import DT
from noeira.physics3d.gpu.constants import (
    METADATA_SIZE,
    META_IDX_NUM_CONTACTS,
)
from noeira.physics3d.model.model_def import ModelDefLike

comptime NL = 2
comptime POISON = 777.0
# The bars of `qpos` and of `qvel`, on 1 + the lane's largest value.
# Measured on an RTX 5090 (2026-12-15), the largest of the five: HalfCheetah,
# 1.1e-5 and 1.4e-4 (5.1e-6 and 6.4e-5 on the kernels these replace).
comptime BAR_Q = 1e-4
comptime BAR_V = 2e-3
# And of the sensors, on 1 + the lane's largest reading.
comptime BAR_S = 2e-3


def _case[
    MODEL: ModelDefLike, CFG: Phyics3dEnvConfig, BOXES: Int = 0
](
    ctx: DeviceContext[],
    name: String,
    root_z: Int,
    drop: Float64,
    steps: Int,
    newton: Bool = True,
    big_box: Bool = False,
) raises:
    """`root_z`: the coordinate lowered by `drop` from the reset pose, to put
    the robot on the floor (-1: none). `BOXES`: 4 cm boxes on free joints at
    the end of `qpos`, the second put on the first; with `big_box` the one
    box is the G1's, on its forearms. `newton`: its solve is
    expected on the one-warp kernel."""
    comptime NQ = MODEL.NQ
    comptime NV = MODEL.NV
    comptime ACT = MODEL.ACTION_DIM
    comptime RK4 = CFG.INTEGRATOR == "rk4"
    print("--- ", name, ": nv", NV, " bodies", MODEL.NBODY, " ", CFG.INTEGRATOR)

    comptime GEnv = Phyics3dBatchedEnv[
        MODEL, CFG, NL, TERMINATE_ON_UNHEALTHY=False
    ]
    var gpu = GEnv(ctx)
    gpu.reset_batch[NL](Optional(ctx), UInt64(3))
    gpu.d.qpos.download(ctx)
    gpu.d.qvel.download(ctx)

    # ── each lane's state ───────────────────────────────────────────────────
    var q0 = List[List[Float64]]()
    var v0 = List[List[Float64]]()
    comptime NQ_ROBOT = NQ - 7 * BOXES
    var first = 7 if MODEL.NQ - 7 * BOXES > MODEL.NV - 6 * BOXES else 3
    if root_z < 0:
        first = 0
    for l in range(NL):
        var q = List[Float64]()
        var v = List[Float64]()
        for i in range(NQ):
            q.append(Float64(gpu.d.qpos.data[i]))  # lane 0's reset, for both
        for i in range(first, NQ_ROBOT):
            q[i] += 0.04 * Float64((i * 5 + l * 3) % 7 - 3) / 3.0
        if root_z >= 0:
            q[root_z] -= drop + 0.004 * Float64(l)
        for b in range(BOXES):
            var o = NQ_ROBOT + 7 * b
            var yaw = 0.1 * Float64(l + b)
            var n = sqrt(1.0 + yaw * yaw)
            q[o + 0] = 0.5 + (0.004 if b == 1 else 0.0)
            q[o + 1] = 0.0 if b < 2 else 0.2
            q[o + 2] = 0.0595 if b == 1 else 0.0198
            if big_box:
                q[o + 0] = 0.25
                q[o + 2] = 0.82
            q[o + 3] = 1.0 / n
            q[o + 4] = 0.0
            q[o + 5] = 0.0
            q[o + 6] = yaw / n
        for i in range(NV):
            v.append(0.1 * Float64((i * 5 + l * 4) % 7 - 3))
        for i in range(NV - 6 * BOXES, NV):
            v[i] = 0.0
        for i in range(NQ):
            gpu.d.qpos.data[l * NQ + i] = Scalar[DT](q[i])
        for i in range(NV):
            gpu.d.qvel.data[l * NV + i] = Scalar[DT](v[i])
        q0.append(q^)
        v0.append(v^)
    gpu.d.qpos.upload(ctx)
    gpu.d.qvel.upload(ctx)
    for i in range(NL * NV):
        gpu.d.qacc_warmstart.data[i] = 0
    gpu.d.qacc_warmstart.upload(ctx)

    comptime if RK4:
        for i in range(gpu.integ_rk4.scratch.rne_cfrc.n):
            gpu.integ_rk4.scratch.rne_cfrc.data[i] = POISON
        gpu.integ_rk4.scratch.rne_cfrc.upload_resident(ctx)
        for i in range(gpu.integ_rk4.scratch.L.n):
            gpu.integ_rk4.scratch.L.data[i] = POISON
        gpu.integ_rk4.scratch.L.upload_resident(ctx)
    else:
        for i in range(gpu.integ_euler.scratch.rne_cfrc.n):
            gpu.integ_euler.scratch.rne_cfrc.data[i] = POISON
        gpu.integ_euler.scratch.rne_cfrc.upload_resident(ctx)
        for i in range(gpu.integ_euler.scratch.L.n):
            gpu.integ_euler.scratch.L.data[i] = POISON
        gpu.integ_euler.scratch.L.upload_resident(ctx)

    # ── the device's run, every step's state kept ───────────────────────────
    var h_act = ctx.enqueue_create_host_buffer[DT](NL * ACT)
    ctx.synchronize()
    var gq = List[Float64]()
    var gv = List[Float64]()
    var gs = List[Float64]()
    comptime NSD = GEnv.MD.NSENSORDATA
    var touched = List[Int](length=NL, fill=0)
    for t in range(steps):
        for l in range(NL):
            for j in range(ACT):
                h_act[l * ACT + j] = Scalar[DT](
                    0.4 * sin(Float64(t) * 0.31 + Float64(j) * 0.7 + Float64(l))
                )
        ctx.enqueue_copy(gpu._action, h_act)
        gpu.step_batch[NL](Optional(ctx), 0)
        gpu.d.qpos.download(ctx)
        gpu.d.qvel.download(ctx)
        gpu.d.meta.download(ctx)
        comptime if NSD > 0:
            gpu.d.sensordata.download(ctx)
        ctx.synchronize()
        for i in range(NL * NQ):
            gq.append(Float64(gpu.d.qpos.data[i]))
        for i in range(NL * NV):
            gv.append(Float64(gpu.d.qvel.data[i]))
        for i in range(NL * NSD):
            gs.append(Float64(gpu.d.sensordata.data[i]))
        for l in range(NL):
            touched[l] += Int(
                gpu.d.meta.data[l * METADATA_SIZE + META_IDX_NUM_CONTACTS]
            )

    var routed = True
    var factored = False
    comptime if RK4:
        gpu.integ_rk4.scratch.rne_cfrc.download(ctx)
        for i in range(gpu.integ_rk4.scratch.rne_cfrc.n):
            if Float64(gpu.integ_rk4.scratch.rne_cfrc.data[i]) != POISON:
                routed = False
        gpu.integ_rk4.scratch.L.download(ctx)
        for i in range(gpu.integ_rk4.scratch.L.n):
            if Float64(gpu.integ_rk4.scratch.L.data[i]) != POISON:
                factored = True
    else:
        gpu.integ_euler.scratch.rne_cfrc.download(ctx)
        for i in range(gpu.integ_euler.scratch.rne_cfrc.n):
            if Float64(gpu.integ_euler.scratch.rne_cfrc.data[i]) != POISON:
                routed = False
        gpu.integ_euler.scratch.L.download(ctx)
        for i in range(gpu.integ_euler.scratch.L.n):
            if Float64(gpu.integ_euler.scratch.L.data[i]) != POISON:
                factored = True

    # ── the CPU's, a lane at a time ─────────────────────────────────────────
    var worst_q = Float64(0)
    var worst_v = Float64(0)
    var worst_s = Float64(0)
    var read_s = Float64(0)
    var moved = Float64(0)
    for l in range(NL):
        var cpu = Phyics3dEnv[MODEL, CFG, DType.float64, False]()
        _ = cpu.reset()
        cpu.set_state(q0[l], v0[l])
        for i in range(NV):
            cpu.d.qacc_warmstart.data[i] = 0
        for t in range(steps):
            var act = ContAction[ACT]()
            for j in range(ACT):
                act.data[j] = 0.4 * sin(
                    Float64(t) * 0.31 + Float64(j) * 0.7 + Float64(l)
                )
            _ = cpu.step(act)
            var big_q = Float64(1)
            var big_v = Float64(1)
            var dq = Float64(0)
            var dv = Float64(0)
            for i in range(NQ):
                var c = Float64(cpu.d.qpos.data[i])
                var g = gq[(t * NL + l) * NQ + i]
                if not (abs(g) < 1e6):
                    raise Error(name + ": the device's qpos is not finite")
                big_q = max(big_q, 1 + abs(c))
                dq = max(dq, abs(g - c))
                moved = max(moved, abs(c - q0[l][i]))
            for i in range(NV):
                var c = Float64(cpu.d.qvel.data[i])
                var g = gv[(t * NL + l) * NV + i]
                if not (abs(g) < 1e6):
                    raise Error(name + ": the device's qvel is not finite")
                big_v = max(big_v, 1 + abs(c))
                dv = max(dv, abs(g - c))
            worst_q = max(worst_q, dq / big_q)
            worst_v = max(worst_v, dv / big_v)
            var big_s = Float64(1)
            var ds = Float64(0)
            for i in range(NSD):
                var c = Float64(cpu.d.sensordata.data[i])
                big_s = max(big_s, 1 + abs(c))
                var e = abs(gs[(t * NL + l) * NSD + i] - c)
                if not (e < 1e9):
                    raise Error(name + ": a sensor is not finite")
                ds = max(ds, e)
            worst_s = max(worst_s, ds / big_s)
            read_s = max(read_s, big_s - 1)
    print(
        "      one-warp dynamics:", routed, "; one-warp Newton:", not factored,
        "; contacts summed over", steps,
        "steps:", touched[0], touched[1], "; qpos moved by", moved,
    )
    print(
        "      device against CPU: qpos", worst_q, "(bar", BAR_Q, ") qvel",
        worst_v, "(bar", BAR_V, ")",
    )
    comptime if NSD > 0:
        print(
            "      its", NSD, "sensor words:", worst_s, "(bar", BAR_S,
            "; largest reading", read_s, ")",
        )
    if not routed:
        raise Error(name + ": the step did not take the one-warp route")
    if factored == newton:
        raise Error(
            name + ": its Newton solve is on the "
            + ("blocked" if factored else "one-warp") + " kernel"
        )
    for l in range(NL):
        if touched[l] == 0:
            raise Error(name + ": lane " + String(l) + " had no contact")
    if moved < 100 * BAR_Q:
        raise Error(name + ": the robot hardly moved")
    if NSD > 0 and read_s < 0.5:
        raise Error(name + ": the sensors read nothing")
    if worst_s > BAR_S:
        raise Error(name + ": the sensors are " + String(worst_s) + " from the CPU env's")
    if worst_q > BAR_Q or worst_v > BAR_V:
        raise Error(
            name + ": the batched env leaves the CPU env (qpos "
            + String(worst_q) + ", qvel " + String(worst_v) + ")"
        )


def main() raises:
    comptime if not default_accelerator().is_nvidia_gpu():
        print("SKIP test_warp_route_envs_gpu: needs an NVIDIA accelerator")
        return
    else:
        var ctx = DeviceContext()
        _case[AntModel, AntConfig](ctx, "Ant", 2, 0.35, 8)
        _case[Walker2dModel, Walker2dConfig](ctx, "Walker2D", 1, 0.02, 8)
        _case[HalfCheetahModel, HalfCheetahConfig](
            ctx, "HalfCheetah", 1, 0.02, 8
        )
        _case[BerkeleyHumanoidLiteModel, BerkeleyHumanoidLiteConfig](
            ctx, "Berkeley Humanoid Lite", 2, 0.02, 8
        )
        _case[
            SoArm101ParkK3Model,
            So101ParkProbeConfig[
                SoArm101ParkK3Model.NQ, SoArm101ParkK3Model.NV, 3
            ],
            3,
        ](ctx, "SO-101 and three boxes", -1, 0.0, 20)
        _case[HumanoidModel, HumanoidConfig](ctx, "Humanoid", 2, 0.13, 8)
        _case[HumanoidStandupModel, HumanoidStandupConfig](
            ctx, "HumanoidStandup", 2, 0.01, 8
        )
        _case[UnitreeG1MjlabBoxModel, UnitreeG1MjlabConfig, 1](
            ctx, "the G1 and its box", 2, 0.01, 8, big_box=True
        )
        _case[DMQuadrupedWalkModel, DMQuadrupedConfig[0.5]](
            ctx, "dm_control quadruped", 2, 0.05, 8, newton=False
        )
        print("test_warp_route_envs_gpu: ALL PASS")
