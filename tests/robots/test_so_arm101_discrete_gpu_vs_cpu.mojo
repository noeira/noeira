"""SO-ARM101 under `discrete`: the batched device environment against the CPU one.

    pixi run -e apple mojo run -I . tests/robots/test_so_arm101_discrete_gpu_vs_cpu.mojo

The CPU environment is held against MuJoCo 4.0.1 by
`test_so_arm101_discrete_vs_mujoco.mojo`. This file holds the DEVICE route a
training run takes against that CPU route, on the piece no integrator-level
gate can reach: the servos. Their terms of the metric are summed per dof from a
per-actuator flag ("this servo's force derivative is live this step") that the
two actuation twins publish — `apply_actions_fields` on the host,
`apply_actions_kernel_gpu` on the device — by two spellings of one summation
(`dynamics/efm_sum.mojo`). A servo clamped by its forcerange must leave the
metric on both sides at the same step, so the rollout drives the arm through
its forcerange in both directions and the gate counts both regimes on the CPU
side.

⚠ THE NEGATIVE CONTROL: the Euler environment on the CPU, same state, same
actions. `discrete` and Euler end this rollout 1.6e-2 rad apart (measured
against MuJoCo in the CPU gate), so a device that stepped Euler, or `discrete`
with its servo sums at zero, could not sit within the bound of the CPU's
discrete. Float32 on the device against float64 on the host: the bound is a
float32 one.

⚠ TWO NEWTON KERNELS, ONE PER VENDOR: Apple runs the per-environment kernel,
NVIDIA the blocked one since 10 Dec 2026 (`solve_newton`,
`NEWTON_DISCRETE_BLOCKED`). On an RTX 5090 that day this rollout ended
1.198e-6 rad from the CPU on either kernel.
"""

from max.gpu.host import DeviceContext
from std.math import abs
from std.testing import assert_true, TestSuite

from noeira.nn.constants import DT
from noeira.core.cont_action import ContAction
from noeira.envs.phyics3d_batched_env import Phyics3dBatchedEnv
from noeira.envs.robots.so_arm101 import (
    SoArm101Reach, SoArm101ReachDiscrete, SoArm101ReachDiscreteConfig,
)
from noeira.envs.robots.so_arm101_xml import SoArm101Model
from noeira.physics3d.fields import actuator_column
from noeira.physics3d.gpu.constants import (
    ACT_IDX_CTRL_MAX, ACT_IDX_CTRL_MIN, ACT_IDX_FORCE_MAX,
)

comptime N_ENVS = 2
comptime NQ = SoArm101Model.NQ
comptime NV = SoArm101Model.NV
comptime NU = 6
comptime ACT_DIM = SoArm101Model.ACTION_DIM
comptime CONTROL_STEPS = 60
comptime Batched = Phyics3dBatchedEnv[
    SoArm101Model, SoArm101ReachDiscreteConfig, N_ENVS
]

# float32 device against float64 host, 600 substeps of a kp-998 servo arm:
# measured 1.2e-6 on Metal, against 1.6e-2 between discrete and Euler.
comptime TOL: Float64 = 1e-4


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


def test_device_env_follows_cpu_env_under_discrete() raises:
    print("=== SO-ARM101, discrete: batched device env vs CPU env ===")
    with DeviceContext() as ctx:
        var cpu = SoArm101ReachDiscrete[DType.float64]()
        var cpu_euler = SoArm101Reach[DType.float64]()
        var gpu = Batched(ctx)

        _ = cpu.reset()
        _ = cpu_euler.reset()
        gpu.reset_batch[N_ENVS](Optional(ctx), UInt64(7))

        var qp = List[Float64]()
        var qv = List[Float64]()
        for i in range(NQ):
            qp.append(_pose(i))
            qv.append(0.0)
        cpu.set_state(qp, qv)
        cpu_euler.set_state(qp, qv)

        gpu.d.qpos.download(ctx)
        gpu.d.qvel.download(ctx)
        ctx.synchronize()
        for e in range(N_ENVS):
            for i in range(NQ):
                gpu.d.qpos.data[e * NQ + i] = Scalar[DT](qp[i])
            for i in range(NV):
                gpu.d.qvel.data[e * NV + i] = Scalar[DT](0)
        gpu.d.qpos.upload(ctx)
        gpu.d.qvel.upload(ctx)
        ctx.synchronize()

        # The normalised action that commands `_ctrl` (see the CPU gate).
        var sf_c = SoArm101Model.make_spec_fields[DType.float64]()
        var c_lo = actuator_column(sf_c, ACT_IDX_CTRL_MIN, NU)
        var c_hi = actuator_column(sf_c, ACT_IDX_CTRL_MAX, NU)
        var f_hi = actuator_column(sf_c, ACT_IDX_FORCE_MAX, NU)
        var a = ContAction[ACT_DIM]()
        var h_act = ctx.enqueue_create_host_buffer[DT](N_ENVS * ACT_DIM)
        ctx.synchronize()
        for i in range(NU):
            var norm = 2.0 * (_ctrl(i) - c_lo[i]) / (c_hi[i] - c_lo[i]) - 1.0
            a.data[i] = norm
            for e in range(N_ENVS):
                h_act[e * ACT_DIM + i] = Scalar[DT](norm)

        var worst = 0.0
        var worst_euler = 0.0
        var n_sat = 0
        var n_free = 0
        for _ in range(CONTROL_STEPS):
            ctx.enqueue_copy(gpu._action, h_act)
            gpu.step_batch[N_ENVS](Optional(ctx), 0)
            _ = cpu.step(a)
            _ = cpu_euler.step(a)
            # The CPU's own view of the clamp at the end of this control step:
            # the last substep's servo forces are in `d.qfrc` (joint
            # transmissions, gear 1).
            var any_sat = False
            for k in range(NU):
                if abs(Float64(cpu.d.qfrc.data[k])) >= f_hi[k]:
                    any_sat = True
            if any_sat:
                n_sat += 1
            else:
                n_free += 1
            gpu.d.qpos.download(ctx)
            ctx.synchronize()
            for e in range(N_ENVS):
                for i in range(NQ):
                    var d0 = abs(
                        Float64(gpu.d.qpos.data[e * NQ + i])
                        - Float64(cpu.d.qpos.data[i])
                    )
                    if d0 > worst:
                        worst = d0
            for i in range(NQ):
                var d1 = abs(
                    Float64(cpu.d.qpos.data[i])
                    - Float64(cpu_euler.d.qpos.data[i])
                )
                if d1 > worst_euler:
                    worst_euler = d1

        print("  device vs CPU, discrete : worst |d qpos| =", worst)
        print("  CPU discrete vs CPU Euler: worst |d qpos| =", worst_euler)
        print("  control steps ending with a servo at its forcerange:", n_sat,
              " without:", n_free)
        assert_true(
            n_sat > 3 and n_free > 3,
            "the rollout must end control steps on both sides of the servos'"
            " forcerange (clamped " + String(n_sat) + ", free "
            + String(n_free) + ")",
        )
        assert_true(
            worst_euler > 5.0 * TOL,
            "discrete and Euler are only " + String(worst_euler) + " apart on"
            " the CPU; the bound could not tell the device's integrator",
        )
        assert_true(
            worst < TOL,
            "the batched device environment is " + String(worst) + " from the"
            " CPU one under discrete (bound " + String(TOL) + "); CPU"
            " discrete and CPU Euler are " + String(worst_euler) + " apart. A"
            " residual near that is the device stepping Euler, or its servo"
            " sums (`efm_sum_kernel`) missing.",
        )
        print("  PASS")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
