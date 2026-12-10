"""SO-ARM101 reach on the GPU: what `discrete` costs next to Euler.

`Phyics3dBatchedEnv` stepping N SO-ARM101 reach environments under two
configs that differ by the integrator alone (`SoArm101ReachConfig`, Euler,
and `SoArm101ReachDiscreteConfig`). The protocol is
`bench_half_cheetah_batch.mojo`'s: reset, one action per world held for the
whole run, WARMUP untimed env steps, STEPS env steps timed between two
device synchronisations, the action upload and the selective reset inside
the timed loop as in training. One env step is FRAME_SKIP (10) physics
steps.

WHY THE TWO DIFFER BY MORE THAN THE INTEGRATOR ON NVIDIA. Under Euler the
constraint solve goes to the blocked Newton kernel there (one environment a
thread block). Under `discrete` it goes to the per-environment kernel (one
environment a thread), because the blocked kernel builds its own limit and
friction rows and has not been given `discrete`'s
(`solver/newton_solve.mojo`, "NEVER THE BLOCKED KERNEL UNDER `DISCRETE`").
So the Euler row is the blocked kernel's and the `discrete` row is the
per-environment kernel's plus the integrator's own kernels (the metric's
diagonal and shift, the servo sums). To separate the two, build once more
with `newton_solve.NEWTON_FORCE_PER_ENV = True` (a measurement build, never
shipped): its Euler row is the per-environment kernel without `discrete`.
The run prints the knob's value.

Each row ends with the sum of every world's `qpos`: it must be finite, and
the two integrators' sums differ (they are different trajectories).

MEASURED on an RTX 5090 (10 Dec 2026, float32, 50 + 300 env steps), physics
steps a second:

| worlds | Euler, blocked kernel | Euler, per-env kernel forced | `discrete` |
|---|---|---|---|
| 256 | 0.86 M | 0.64 M | 0.62 M |
| 1,024 | 3.07 M | 1.56 M | 1.51 M |
| 4,096 | 6.47 M | 3.00 M | 2.90 M |

`discrete` itself costs 3 to 4 % of the per-environment kernel's step; the
rest of its distance to Euler, a factor 2.2 at 4,096 worlds, is the kernel.
The `discrete` rows gave the same `qpos` sum in the two builds, as they must
(the knob does not reach them).

MuJoCo Warp 4.0.1 on the same model and card
(`bench_so_arm101_discrete_mjwarp.py`, physics only, its CUDA graph): 0.46 M,
1.69 M and 6.01 M under `discrete`, so 2.1 times this env at 4,096 worlds and
behind it at 256; under Euler 0.50 M, 1.86 M and 6.70 M.

    pixi run -e nvidia mojo build -I . benchmarks/physics3d_gpu/bench_so_arm101_discrete.mojo -o bench_so101_discrete
    ./bench_so101_discrete [warmup=50] [steps=300]
"""

from max.gpu.host import DeviceBuffer, DeviceContext
from std.math import sin
from std.sys import argv
from std.time import perf_counter_ns

from noeira.nn.constants import DT
from noeira.envs.phyics3d_batched_env import Phyics3dBatchedEnv
from noeira.envs.phyics3d_env_config import Phyics3dEnvConfig
from noeira.envs.robots.so_arm101 import (
    SoArm101ReachConfig, SoArm101ReachDiscreteConfig,
)
from noeira.envs.robots.so_arm101_xml import SoArm101Model
from noeira.physics3d.solver.newton_solve import NEWTON_FORCE_PER_ENV


comptime ACT = SoArm101Model.ACTION_DIM
comptime NQ = SoArm101Model.NQ


def bench[
    CFG: Phyics3dEnvConfig, N: Int
](ctx: DeviceContext, warmup: Int, steps: Int) raises:
    var env = Phyics3dBatchedEnv[SoArm101Model, CFG, N](ctx)
    env.reset_batch[N](ctx=ctx, rng_seed=UInt64(7))

    # one action per world, held: every world goes to its own pose
    var act_host = ctx.enqueue_create_host_buffer[DT](N * ACT)
    ctx.synchronize()
    var ah = act_host.unsafe_ptr()
    for w in range(N):
        for i in range(ACT):
            ah[unsafe_offset=w * ACT + i] = Scalar[DT](
                0.5 * sin(0.37 * Float64(w) + 1.1 * Float64(i))
            )
    var act_dev = DeviceBuffer[DT](ctx, env.action_ptr(), N * ACT, owning=False)

    @always_inline
    def one_step(it: Int) raises capturing:
        ctx.enqueue_copy(act_dev, act_host)
        env.step_batch[N](ctx=ctx, rng_seed=UInt64(1))
        env.selective_reset_batch[N](ctx=ctx, rng_seed=UInt64(it + 1) * 7)

    for it in range(warmup):
        one_step(it)
    ctx.synchronize()
    var t0 = perf_counter_ns()
    for it in range(steps):
        one_step(warmup + it)
    ctx.synchronize()
    var dt = Float64(perf_counter_ns() - t0) / 1e9
    var env_sps = Float64(N * steps) / dt

    env.d.qpos.download(ctx)
    ctx.synchronize()
    var checksum: Float64 = 0.0
    for k in range(N * NQ):
        checksum += Float64(env.d.qpos.data[k])

    print(
        "RESULT model=so_arm101 integrator=" + String(CFG.INTEGRATOR),
        "per_env_forced=" + String(NEWTON_FORCE_PER_ENV),
        "n_envs=" + String(N),
        "steps=" + String(steps),
        "wall_s=" + String(dt),
        "us_per_batch_step=" + String(dt / Float64(steps) * 1e6),
        "env_steps_per_s=" + String(Int(env_sps)),
        "physics_steps_per_s=" + String(Int(env_sps * Float64(CFG.FRAME_SKIP))),
        "qpos_sum=" + String(checksum),
    )


def main() raises:
    var args = argv()
    var warmup = Int(String(args[1])) if len(args) > 1 else 50
    var steps = Int(String(args[2])) if len(args) > 2 else 300
    var ctx = DeviceContext()
    print("device:", ctx.name(), "| warmup", warmup, "| steps", steps)
    bench[SoArm101ReachConfig, 256](ctx, warmup, steps)
    bench[SoArm101ReachDiscreteConfig, 256](ctx, warmup, steps)
    bench[SoArm101ReachConfig, 1024](ctx, warmup, steps)
    bench[SoArm101ReachDiscreteConfig, 1024](ctx, warmup, steps)
    bench[SoArm101ReachConfig, 4096](ctx, warmup, steps)
    bench[SoArm101ReachDiscreteConfig, 4096](ctx, warmup, steps)
