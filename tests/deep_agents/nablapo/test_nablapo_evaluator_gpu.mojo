"""Gate: an evaluation in the middle of a training says what the policy does.

The evaluator captures its graph at the first evaluation and replays it at the
others, with updates of the trainer (and their graph) in between. Here each
evaluation is made twice from the same start: by that evaluator in its env, and by
a new one that launches every kernel in a new env; then once more with the policy
as it was saved, in a new agent. The worlds draw nothing, so the returns must
agree to the bit, and they must have changed since the evaluation before. And no
update may write into memory that is not the training's (`Canaries`).

    pixi run -e nvidia mojo build -I . -D NN_CUBLAS_FP32=1 \\
        -D NN_GEMM_PATH=cublas \\
        tests/deep_agents/nablapo/test_nablapo_evaluator_gpu.mojo -o /tmp/ev
    /tmp/ev

NVIDIA only."""

from std.random import seed

from max.gpu.host import DeviceContext

from noeira.cuda.graph import CUDAGraph
from noeira.deep_agents.nablapo import (
    NablaPOConfig, NablaPOEvaluator, NablaPOHumanoid, StateReplay,
)
from noeira.envs.g1_joystick.env import G1JoystickEnv, JoystickOptions
from noeira.envs.g1_joystick.task import JOY_GOAL
from noeira.nn.core.tensor import Tensor

comptime N = 64
comptime H = 8
comptime Env = G1JoystickEnv[N, H]
comptime Others = G1JoystickEnv[128, 1]
comptime Eval = G1JoystickEnv[32, 1]


struct Canaries(Movable):
    """Buffers of many sizes, allocated once the training runs, which nobody
    else may write. ⚠ A graph captured before a network's scratch grew goes on
    writing where the old one was. What gets that memory next is spoiled, at
    every update and in silence: it was the list of the pairs that can touch, of
    an env first stepped by an evaluation, and its robots fell through the
    floor."""

    var all: List[Tensor]

    def __init__(out self, ctx: DeviceContext[]) raises:
        self.all = List[Tensor]()
        for k in range(8, 23):  # 1 KB to 16 MB
            for _ in range(16 if k < 20 else 4):
                var t = Tensor.alloc_gpu(ctx, 1 << k)
                t.dev.value().enqueue_fill(7)
                self.all.append(t^)
        ctx.synchronize()

    def spoiled(mut self, ctx: DeviceContext[]) raises -> Int:
        var n = 0
        for i in range(len(self.all)):
            self.all[i].download(ctx)
            for j in range(self.all[i].n):
                if self.all[i].data[j] != 7:
                    n += 1
                    break
        return n


def new_env(ctx: DeviceContext[]) raises -> Eval:
    var how = JoystickOptions()
    how.seed = 6
    how.chance = False
    var env = Eval(ctx, how)
    var given = List[Float32]()
    for w in range(Eval.N_ENVS):
        given.append(Float32(0.4) if w % 2 else Float32(0))
        given.append(0)
        given.append(Float32(0.5) if w % 3 == 0 else Float32(0))
    env.hold_commands(given)
    return env^


def config() -> NablaPOConfig:
    var cfg = NablaPOConfig.for_humanoid(N * H * 1000, 0.125, seed=3)
    cfg.warmup = 0
    cfg.ema = 0.5
    return cfg^


def main() raises:
    seed(3)
    var fails = 0
    with DeviceContext() as ctx:
        var path = String("/tmp/test_nablapo_evaluator.ckpt")
        var agent = NablaPOHumanoid[Env, JOY_GOAL, 256, 2](ctx, config())
        var how = JoystickOptions()
        how.seed = 5
        var env = Env(ctx, how)
        how.seed = 6
        var starts = StateReplay[Others, 50, N](ctx, Others(ctx, how), seed=3)
        var eval_env = new_env(ctx)

        agent.trainer.start(env)
        starts.begin()
        var graph: Optional[CUDAGraph] = None
        var judge = NablaPOEvaluator[Eval](ctx)
        var before = List[Float32](length=Eval.N_ENVS, fill=0)
        agent.trainer.update[True](env, graph, starts)
        ctx.synchronize()
        var canaries = Canaries(ctx)
        for round in range(4):
            for _ in range(1 if round == 0 else 25):
                agent.trainer.update[True](env, graph, starts)
            ctx.synchronize()
            var got = judge.run[USE_GRAPH=True](agent.trainer, eval_env)
            var other = new_env(ctx)
            var fresh = NablaPOEvaluator[Eval](ctx)
            var want = fresh.run[USE_GRAPH=False](agent.trainer, other)
            # and the policy as it was saved, in a new agent
            agent.save(path)
            var clean = NablaPOHumanoid[Env, JOY_GOAL, 256, 2](ctx, config())
            clean.load(path)
            var third = new_env(ctx)
            var judge_clean = NablaPOEvaluator[Eval](ctx)
            var saved = judge_clean.run[USE_GRAPH=False](clean.trainer, third)
            var off = Float32(0)
            var moved = Float32(0)
            var mean_got = Float32(0)
            var mean_want = Float32(0)
            var mean_saved = Float32(0)
            var off_saved = Float32(0)
            for w in range(Eval.N_ENVS):
                off = max(off, abs(got[w] - want[w]))
                moved = max(moved, abs(want[w] - before[w]))
                mean_got += got[w] / Float32(Eval.N_ENVS)
                mean_want += want[w] / Float32(Eval.N_ENVS)
                mean_saved += saved[w] / Float32(Eval.N_ENVS)
                off_saved = max(off_saved, abs(got[w] - saved[w]))
            before = want.copy()
            var spoiled = canaries.spoiled(ctx)
            var ok = (
                off == 0 and off_saved == 0 and moved > 0 and spoiled == 0
            )
            fails += 0 if ok else 1
            print(
                "PASS" if ok else "FAIL", "evaluation", round, "| replayed",
                mean_got, "launched", mean_want, "saved", mean_saved,
                "| worst world off by", off, off_saved,
                "| moved by", moved, "| spoiled buffers", spoiled,
            )
        # What is held above is a replay. Without the interceptor in the process
        # (`[CUDAGraph] DISABLED`) everything is launched and passes for nothing.
        var captured = (
            Bool(graph) and graph.value().is_captured()
            and Bool(starts.graph) and starts.graph.value().is_captured()
            and Bool(judge.graph) and judge.graph.value().is_captured()
        )
        fails += 0 if captured else 1
        print(
            "PASS" if captured else "FAIL",
            "the update, the replay's steps and the evaluation are captured graphs",
        )
    if fails:
        raise Error(String(fails) + " failures")
    print("ALL PASS")
