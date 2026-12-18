"""NablaPOAgent: the facade over `NablaPOTrainer` and `run_nablapo`.

    comptime Env = DiffPhysicsEnv[HalfCheetahDiff, 512, 8]
    comptime EvalEnv = DiffPhysicsEnv[HalfCheetahDiff, 512, 1]
    var env = Env(ctx)
    var eval_env = EvalEnv(ctx)
    var agent = NablaPO[Env](ctx, NablaPOConfig(total_steps=100_000_000))
    var res = agent.train(
        env, eval_env=Pointer(to=eval_env).as_unsafe_any_origin(),
        eval_every=1000, logger=logger_ptr, checkpoint_path=path,
    )

On the device only, and only for an env that can be run backwards
(`training/diff_env.mojo`): that is what sets it apart from SAC and PPO.
"""

from max.gpu.host import DeviceContext

from noeira.core.logger import Logger, NoOpLogger
from noeira.io.artifact_sink import ArtifactSink
from noeira.nn.constants import DT
from noeira.nn.core.module import Module

from ..training.diff_env import DiffBatchedEnv
from .driver import NablaPOResult, run_nablapo
from .metrics import NablaPOMetrics
from .options import NablaPOConfig
from .starts import GoOn, WindowStarts
from .trainer import NablaPOEvaluator, NablaPOTrainer


struct NablaPOAgent[
    E: DiffBatchedEnv, ACTOR: Module, CRITIC: Module, MINIBATCH: Int,
    BATCH: Int = E.N_ENVS * E.HORIZON,
](Movable):
    """`MINIBATCH`: the critic's, a divisor of N_ENVS * HORIZON. `BATCH`: the
    rows of a step of the policy's fit. The dimensions are the env's."""

    var trainer: NablaPOTrainer[
        Self.E, Self.ACTOR, Self.CRITIC, Self.MINIBATCH, Self.BATCH
    ]

    def __init__(out self, ctx: DeviceContext[], var cfg: NablaPOConfig) raises:
        self.trainer = type_of(self.trainer)(ctx, cfg^)

    def train[
        EE: DiffBatchedEnv = Self.E,
        L: Logger = NoOpLogger,
        USE_CUDA_GRAPH: Bool = True,
    ](
        mut self,
        mut env: Self.E,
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
        """See `run_nablapo`. `eval_env` is another env than the training one.
        `USE_CUDA_GRAPH` does nothing on Metal."""
        var on = GoOn()
        return self.train_from[USE_CUDA_GRAPH=USE_CUDA_GRAPH](
            env,
            on,
            logger=logger,
            eval_env=eval_env,
            log_every=log_every,
            eval_every=eval_every,
            checkpoint_every=checkpoint_every,
            checkpoint_path=checkpoint_path,
            artifacts=artifacts,
            run_dir=run_dir,
            verbose=verbose,
        )

    def train_from[
        S: WindowStarts,
        EE: DiffBatchedEnv = Self.E,
        L: Logger = NoOpLogger,
        USE_CUDA_GRAPH: Bool = True,
    ](
        mut self,
        mut env: Self.E,
        mut starts: S,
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
        """`train`, with windows that start where `starts` says: a `StateReplay`,
        for long windows."""
        var ctx = self.trainer.ctx
        return run_nablapo[USE_CUDA_GRAPH=USE_CUDA_GRAPH](
            self.trainer,
            env,
            starts,
            ctx,
            logger=logger,
            eval_env=eval_env,
            log_every=log_every,
            eval_every=eval_every,
            checkpoint_every=checkpoint_every,
            checkpoint_path=checkpoint_path,
            artifacts=artifacts,
            run_dir=run_dir,
            verbose=verbose,
        )

    def eval[
        EE: DiffBatchedEnv, USE_CUDA_GRAPH: Bool = True
    ](mut self, mut env: EE) raises -> List[Scalar[DT]]:
        """The return of one whole episode a world: the averaged policy,
        without noise."""
        var e = NablaPOEvaluator[EE](self.trainer.ctx)
        return e.run[USE_GRAPH=USE_CUDA_GRAPH](self.trainer, env)

    def select_greedy_action(
        mut self, ref obs: List[Scalar[DT]], mut action_out: List[Scalar[DT]]
    ) raises:
        """For one raw observation, e.g. in a host env that is drawn."""
        self.trainer.greedy_action(obs, action_out)

    def flush_metrics[
        L: Logger = NoOpLogger
    ](
        mut self,
        logger: Optional[Pointer[L, MutAnyOrigin]] = None,
        step: Int = 0,
    ) raises -> NablaPOMetrics:
        return self.trainer.flush_metrics[L](logger, step)

    def save(mut self, path: String) raises:
        self.trainer.save_state(path)

    def load(mut self, path: String) raises:
        self.trainer.load_state(path)
