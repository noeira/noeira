"""`run_nablapo`: the training loop, with its log, its checkpoints and its
evaluations. `NablaPOAgent.train` calls it."""

from std.math import sqrt
from std.time import perf_counter_ns

from max.gpu.host import DeviceContext

from noeira.core.logger import Logger
from noeira.cuda import CUDAGraph
from noeira.io.artifact_sink import ArtifactSink
from noeira.nn.core.module import Module

from ..training.checkpoint import announce_checkpoint
from ..training.diff_env import DiffBatchedEnv
from .starts import WindowStarts
from .trainer import NablaPOEvaluator, NablaPOTrainer


@fieldwise_init
struct NablaPOResult(Copyable, Movable):
    var steps: Int
    var train_seconds: Float64
    """Of updates: evaluations, logs and checkpoints are left out."""
    var eval_return: Float64
    """The last evaluation's mean, 0 without one; `eval_best`, the best's."""
    var eval_best: Float64


def _mean_std(x: List[Float32]) -> Tuple[Float64, Float64]:
    var m = Float64(0)
    for i in range(len(x)):
        m += Float64(x[i]) / Float64(len(x))
    var s = Float64(0)
    for i in range(len(x)):
        s += (Float64(x[i]) - m) ** 2 / Float64(len(x))
    return (m, sqrt(s))


def run_nablapo[
    E: DiffBatchedEnv,
    ACTOR: Module,
    CRITIC: Module,
    MINIBATCH: Int,
    BATCH: Int,
    S: WindowStarts,
    EE: DiffBatchedEnv,
    L: Logger,
    //,
    USE_CUDA_GRAPH: Bool = True,
](
    mut trainer: NablaPOTrainer[E, ACTOR, CRITIC, MINIBATCH, BATCH],
    mut env: E,
    mut starts: S,
    ctx: DeviceContext[],
    *,
    logger: Optional[Pointer[L, MutAnyOrigin]] = None,
    eval_env: Optional[Pointer[EE, MutAnyOrigin]] = None,
    log_every: Int = 100,
    eval_every: Int = 0,
    checkpoint_every: Int = 0,
    checkpoint_path: String = "",
    artifacts: Optional[ArtifactSink] = None,
    run_dir: String = "",
    verbose: Bool = True,
) raises -> NablaPOResult:
    """`starts`: where the worlds of a window start (`starts.mojo`).

    Trains until `cfg.total_steps` env steps (a loaded trainer goes on from
    its count). The cadences are in UPDATES of N_ENVS * HORIZON env steps; a 0
    leaves that out, but with an `eval_env` there is always an evaluation at the
    end, and with a `checkpoint_path` a checkpoint: one file written over, or
    one for each if the path says `{updates}`."""
    comptime ROWS = E.N_ENVS * E.HORIZON
    trainer.start(env)
    starts.begin()
    var graph: Optional[CUDAGraph] = None
    var evaluator = NablaPOEvaluator[EE](ctx)
    var spent = Float64(0)
    var last = Float64(0)
    var best = Float64(-1e30)
    var first = trainer.updates
    var t0 = perf_counter_ns()
    while trainer.updates < trainer.total_updates:
        trainer.update[USE_CUDA_GRAPH](env, graph, starts)
        var u = trainer.updates
        var end = u == trainer.total_updates
        var log_now = end or (log_every > 0 and u % log_every == 0)
        var eval_now = Bool(eval_env) and (
            end or (eval_every > 0 and u % eval_every == 0)
        )
        var save_now = checkpoint_path.byte_length() > 0 and (
            end or (checkpoint_every > 0 and u % checkpoint_every == 0)
        )
        if not (log_now or eval_now or save_now):
            continue
        ctx.synchronize()
        spent += Float64(perf_counter_ns() - t0) / 1e9
        var step = u * ROWS
        var sps = Float64((u - first) * ROWS) / spent
        if log_now:
            var whole: Optional[Tuple[Float32, Float32]] = None
            comptime if S.MOVES:
                whole = starts.episodes()
            var m = trainer.flush_metrics[L](logger, step, whole)
            if logger:
                logger.value()[].log_scalar("sps", sps, step)
            if not (m.reward_mean.v == m.reward_mean.v):
                raise Error("NablaPO: the reward is not a number any more")
        if eval_now:
            var r = _mean_std(
                evaluator.run[USE_GRAPH=USE_CUDA_GRAPH](
                    trainer, eval_env.value()[]
                )
            )
            last = r[0]
            best = max(best, last)
            if logger:
                logger.value()[].log_scalar("eval_return", last, step)
                logger.value()[].log_scalar("eval_return_best", best, step)
                logger.value()[].log_scalar("eval_return_std", r[1], step)
            if verbose:
                print(
                    "  step", step, "| eval", Int(last), "+-", Int(r[1]),
                    "|", Int(sps), "steps/s |", Int(spent), "s",
                )
        if save_now:
            var path = checkpoint_path.replace("{updates}", String(u))
            trainer.save_state(path)
            announce_checkpoint(path, artifacts, run_dir)
        ctx.synchronize()
        t0 = perf_counter_ns()
    return NablaPOResult(
        trainer.updates * ROWS, spent, last, best if best > -1e30 else 0.0
    )
