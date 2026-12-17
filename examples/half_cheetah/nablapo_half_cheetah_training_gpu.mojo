"""∇PO on HalfCheetah: learned from the gradients of the simulator, on the GPU.

    pixi run -e nvidia mojo build -I . \\
        examples/half_cheetah/nablapo_half_cheetah_training_gpu.mojo -o hc_nabla
    ./hc_nabla [seed=1] [env_steps=100000000] [name=value ...]  # NablaPOConfig

512 worlds, windows of 8 control steps, the published settings. On Metal the
one-warp physics opens with `-D WARP_ON_METAL=1` (slow: for a smoke run, with
`-D WORLDS=64`). `-D NN_CUBLAS_FP32=1 -D NN_GEMM_PATH=cublas` computes every
matrix product in full float32.
"""

from std.random import seed
from std.sys import argv
from std.sys.defines import get_defined_int

from max.gpu.host import DeviceContext

from noeira.core.run import RunContext, register_run
from noeira.core.run_session import RunLogger, finish_run, run_logger
from noeira.deep_agents.nablapo import NablaPO, NablaPOConfig
from noeira.envs.diff_physics_env import DiffPhysicsEnv
from noeira.envs.half_cheetah.half_cheetah_diff import HalfCheetahDiff
from noeira.io.artifact_sink import sink_for_run

comptime WORLDS = get_defined_int["WORLDS", 512]()
comptime HORIZON = get_defined_int["HORIZON", 8]()
comptime Env = DiffPhysicsEnv[HalfCheetahDiff, WORLDS, HORIZON]
comptime EvalEnv = DiffPhysicsEnv[HalfCheetahDiff, WORLDS, 1]


def main() raises:
    var args = argv()
    var run_seed = Int(String(args[1])) if len(args) > 1 else 1
    var steps = Int(String(args[2])) if len(args) > 2 else 100_000_000
    var cfg = NablaPOConfig(total_steps=steps, seed=run_seed)
    for i in range(3, len(args)):
        cfg.take(String(args[i]))
    seed(run_seed)

    with DeviceContext() as ctx:
        var run = RunContext(
            project=String("mujoco"),
            driver=String(
                "examples/half_cheetah/nablapo_half_cheetah_training_gpu.mojo"
            ),
            slug=String("nablapo-half-cheetah-gpu"),
            env=String("builtin:mujoco/half_cheetah"),
            seed=run_seed,
        )
        var logger = run_logger(run, buffer_size=64)
        logger.set_config("algorithm", "NablaPO")
        logger.set_config("env", "HalfCheetah")
        logger.set_config("target", "gpu")
        logger.set_config("seed", String(run_seed))
        logger.set_config("n_envs", String(WORLDS))
        logger.set_config("horizon", String(HORIZON))
        logger.set_config("total_steps", String(steps))
        register_run(run, logger)
        var artifacts = sink_for_run(run.id, run.dir)

        var env = Env(ctx)
        var eval_env = EvalEnv(ctx)
        var agent = NablaPO[Env](ctx, cfg^)
        var updates = agent.trainer.total_updates
        var res = agent.train[EvalEnv, RunLogger](
            env,
            logger=Pointer(to=logger).as_unsafe_any_origin(),
            eval_env=Pointer(to=eval_env).as_unsafe_any_origin(),
            log_every=max(1, updates // 250),
            eval_every=max(1, updates // 25),
            checkpoint_every=max(1, updates // 5),
            checkpoint_path=run.checkpoint_path(String("last")),
            artifacts=artifacts,
            run_dir=run.dir,
        )
        finish_run(
            run, logger, artifacts,
            String("eval_return=") + String(res.eval_return),
        )
        print(
            "RESULT seed", run_seed, "env_steps", res.steps, "train_s",
            res.train_seconds, "greedy_eval", res.eval_return, "best",
            res.eval_best,
        )
        _ = eval_env^
        _ = logger
