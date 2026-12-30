"""Where a ∇PO update goes, on HalfCheetah: each stage captured as a CUDA graph
of its own and replayed, after some updates of training.

    pixi run -e nvidia mojo build -I . \\
        benchmarks/bench_nablapo_update_gpu.mojo -o /tmp/b
    /tmp/b [updates before=2000] [replays=1000]

The stages add up to a little more than the whole, which is one graph. The
physics alone is `env.step` and `env.step_vjp` with what they do for the reward;
the networks' part of a pass is the rest of it.
"""

from std.random import seed
from std.sys import argv
from std.sys.defines import get_defined_int
from std.time import perf_counter_ns

from max.gpu.host import DeviceContext

from noeira.cuda import CUDAGraph, maybe_capture_replay
from noeira.deep_agents.nablapo import NablaPO, NablaPOConfig
from noeira.deep_agents.nablapo.trainer import at
from noeira.envs.diff_physics_env import DiffPhysicsEnv
from noeira.envs.half_cheetah.half_cheetah_diff import HalfCheetahDiff

comptime WORLDS = get_defined_int["WORLDS", 512]()
comptime HORIZON = get_defined_int["HORIZON", 8]()
comptime Env = DiffPhysicsEnv[HalfCheetahDiff, WORLDS, HORIZON]
comptime ACT = Env.ACT_DIM
comptime OBS = Env.OBS_DIM


def _time[
    STAGE: def() raises -> None, //
](name: String, replays: Int, ctx: DeviceContext[], stage: STAGE) raises -> Float64:
    var graph: Optional[CUDAGraph] = None
    maybe_capture_replay[VERBOSE=False](graph, ctx, stage)
    ctx.synchronize()
    var best = 1e30
    for _ in range(3):
        var t0 = perf_counter_ns()
        for _ in range(replays):
            maybe_capture_replay[VERBOSE=False](graph, ctx, stage)
        ctx.synchronize()
        best = min(best, Float64(perf_counter_ns() - t0) / 1e6)
    var ms = best / Float64(replays)
    print("  ", name, ms, "ms")
    return ms


def main() raises:
    var args = argv()
    var before = Int(String(args[1])) if len(args) > 1 else 2000
    var replays = Int(String(args[2])) if len(args) > 2 else 1000
    seed(1)
    var ctx = DeviceContext()
    var env = Env(ctx)
    var agent = NablaPO[Env](ctx, NablaPOConfig(total_steps=100_000_000))
    agent.trainer.start(env)
    var whole: Optional[CUDAGraph] = None
    for _ in range(before):
        agent.trainer.update(env, whole)
    ctx.synchronize()
    var t0 = perf_counter_ns()
    for _ in range(replays):
        agent.trainer.update(env, whole)
    ctx.synchronize()
    var update = Float64(perf_counter_ns() - t0) / 1e6 / Float64(replays)
    print(WORLDS, "worlds,", HORIZON, "steps, after", before, "updates")
    print("   the whole update", update, "ms")

    def physics() raises {imm, mut env, mut agent} -> None:
        for t in range(HORIZON):
            var r = t * WORLDS
            env.step(
                t, at(agent.trainer.a, r * ACT), at(agent.trainer.reward, r),
                at(agent.trainer.post, r * OBS), at(agent.trainer.dead, r),
            )

    def rollout() raises {imm, mut env, mut agent} -> None:
        agent.trainer.rollout(env)

    def physics_back() raises {imm, mut env, mut agent} -> None:
        env.begin_vjp()
        for t in range(HORIZON - 1, -1, -1):
            var r = t * WORLDS
            env.scale_vjp(at(agent.trainer.by))
            env.step_vjp(
                t, at(agent.trainer.a, r * ACT), at(agent.trainer.g_a, r * ACT),
                at(agent.trainer.bad), at(agent.trainer.resid),
            )
        env.end_vjp()

    def backward() raises {imm, mut env, mut agent} -> None:
        agent.trainer.backward(env)

    def targets() raises {imm, mut agent} -> None:
        agent.trainer.targets()

    def fit_actor() raises {imm, mut env, mut agent} -> None:
        agent.trainer.fit_actor(env)

    def fit_critic() raises {imm, mut agent} -> None:
        agent.trainer.fit_critic()

    def rest() raises {imm, mut agent} -> None:
        agent.trainer.draw_noise()
        agent.trainer.close()

    var r = _time(String("the window"), replays, ctx, rollout)
    var b = _time(String("back through it"), replays, ctx, backward)
    var t = _time(String("targets"), replays, ctx, targets)
    var a = _time(String("the policy's fit"), replays, ctx, fit_actor)
    var c = _time(String("the critic's fit"), replays, ctx, fit_critic)
    var o = _time(String("noise, statistics, log"), replays, ctx, rest)
    print("   sum", r + b + t + a + c + o, "ms")
    # last: without the policy the worlds go on under the same actions
    _ = _time(String("of which physics, backward"), replays, ctx, physics_back)
    _ = _time(String("of which physics, forward"), replays, ctx, physics)
    _ = whole^
