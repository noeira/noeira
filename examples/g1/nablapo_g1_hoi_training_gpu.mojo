"""∇PO on the G1 and a box: walking to it, lifting it and carrying it along a
clip, learned from the gradients of the simulator.

    pixi run -e nvidia mojo build -I . \\
        examples/g1/nablapo_g1_hoi_training_gpu.mojo -o g1_hoi
    ./g1_hoi <clip> [seed=1] [updates=3000] [name=value ...]  # NablaPOConfig
    ./g1_hoi <clip> eval <checkpoint> [...]                   # the judgement alone

`<clip>` is the unpacked clip of OmniRetarget, `sub12_largebox_036_original`
(`noeira/envs/g1_hoi/clip.mojo` says where it comes from).

2,048 worlds, windows of 64 control steps (131,072 env steps an update), from the
last 1,000 states of 4,096 others. An episode starts at a frame of the clip,
the frames with the robot already on the box included (`starts.mojo`, with the
3 cm of the original's demo), and ends where it fails, with the clip, or after
500 steps (`-D LIMIT`). NVIDIA only: the one-warp physics.

The learner is the original demo's (`NablaPOConfig.for_tracking`,
`NablaPOTracker`): normalised SiLU networks that start at no action, Muon on
the policy's hidden matrices, the policy's rate boosted for 500 updates, and
restarts that go where the returns are low. Each can be turned off from the
command line: `muon=0`, `boost=1`, `most_return=0`.

Each checkpoint is then judged as the original's are (its `hoi_box_nominal`):
256 worlds from the clip's first frame, each moved a little from it and the
first not, the averaged policy without noise over the whole clip. A world
succeeds if it reaches the last frame with nothing failed and the box never
0.2 m from its place nor 30 degrees from its orientation. The original, on an
RTX PRO 6000 with these start frames (its `docs/results/demos/hoi.md`, "contact
starts", two seeds): 0.9 at update 300 and 400, never under 0.977 from update
1,200 on, 1.000 at 3,000. (Without the frames on the box, its first demo: 0.98
at update 1,200, and five evaluations of the nineteen after that below 0.1.)
"""

from std.random import seed
from std.sys import argv
from std.sys.defines import get_defined_int

from max.gpu.host import DeviceContext

from noeira.core.run import RunContext, register_run
from noeira.core.run_session import RunLogger, finish_run, run_logger
from noeira.deep_agents.nablapo import (
    NablaPOAgent, NablaPOConfig, NablaPOEvaluator, NablaPOTracker, StateReplay,
)
from noeira.deep_agents.training.diff_env import DiffBatchedEnv
from noeira.envs.g1_hoi.clip import HoiClip, load_hoi_clip
from noeira.envs.g1_hoi.env import G1HoiEnv
from noeira.envs.g1_hoi.starts import hoi_start_frames
from noeira.envs.g1_hoi.task import HOI_ACTOR, HOI_GOAL, hoi_max_reward
from noeira.io.artifact_sink import sink_for_run
from noeira.nn.core.module import Module

comptime WORLDS = get_defined_int["WORLDS", 2048]()
comptime HORIZON = get_defined_int["HORIZON", 64]()
comptime OTHERS = get_defined_int["OTHERS", 4096]()
comptime KEEP = get_defined_int["KEEP", 1000]()
comptime BATCH = get_defined_int["BATCH", 16384]()
comptime JUDGED = get_defined_int["JUDGED", 256]()
comptime LIMIT = get_defined_int["LIMIT", 500]()  # an episode's steps, in training
comptime Env = G1HoiEnv[WORLDS, HORIZON, LIMIT]
comptime OtherEnv = G1HoiEnv[OTHERS, 1, LIMIT]
comptime EvalEnv = G1HoiEnv[JUDGED, 1]  # the whole clip
comptime TOLD = HOI_ACTOR + HOI_GOAL  # after the history: the box now, the clip next


struct Judge:
    """What the original reports of a policy."""

    var judge: NablaPOEvaluator[EvalEnv]
    var steps: Int  # of the clip, from its first frame

    def __init__(out self, ctx: DeviceContext[], clip: HoiClip) raises:
        self.judge = NablaPOEvaluator[EvalEnv](ctx)
        self.steps = clip.frames - 1

    def run[
        E: DiffBatchedEnv, ACTOR: Module, CRITIC: Module, MB: Int, RB: Int, //
    ](
        mut self, mut agent: NablaPOAgent[E, ACTOR, CRITIC, MB, RB],
        mut env: EvalEnv, name: String,
    ) raises:
        self.judge.begin(agent.trainer, env)
        for _ in range(self.steps):
            self.judge.step(agent.trainer, env)
        var said = env.verdict()
        self.judge.total.download(self.judge.ctx)
        var paid = Float64(0)
        for w in range(EvalEnv.N_ENVS):
            paid += Float64(self.judge.total.data[w])
        paid /= Float64(EvalEnv.N_ENVS * self.steps) * hoi_max_reward()
        print(
            "JUDGED", name, "| success", said.success, "| to the end", said.whole,
            "| box off", said.off, "m, at most", said.off_most, "| turned",
            said.turn * 57.29577951308232, "deg, at most",
            said.turn_most * 57.29577951308232, "| steps", said.steps, "of",
            self.steps, "| return", paid, "of the most",
        )


def main() raises:
    var args = argv()
    if len(args) < 2:
        raise Error("the folder of the unpacked clip, please (noeira/envs/g1_hoi/clip.mojo)")
    var clip = load_hoi_clip(String(args[1]))
    var only = len(args) > 3 and String(args[2]) == "eval"
    var run_seed = 1 if only or len(args) < 3 else Int(String(args[2]))
    var updates = 3000 if only or len(args) < 4 else Int(String(args[3]))
    var steps = updates * WORLDS * HORIZON
    var cfg = NablaPOConfig.for_tracking(steps, hoi_max_reward(), seed=run_seed)
    if LIMIT != 500:
        cfg.most_return = (
            hoi_max_reward() * (1 - cfg.gamma**LIMIT) / (1 - cfg.gamma)
        )
    if not only:
        for i in range(4, len(args)):
            cfg.take(String(args[i]))
    seed(run_seed)

    with DeviceContext() as ctx:
        var agent = NablaPOTracker[Env, TOLD, BATCH](ctx, cfg^)
        var eval_env = EvalEnv(ctx, clip)
        eval_env.start_at([0])
        eval_env.move_starts(True)
        var judge = Judge(ctx, clip)
        if only:
            for i in range(3, len(args)):
                var path = String(args[i])
                agent.load(path)
                judge.run(agent, eval_env, path)
            return

        var from_ = hoi_start_frames(ctx, clip, tol=0.03, max_penetration=0.03)
        print(
            "start frames:", len(from_.frames), "of", clip.frames, "|", from_.clear,
            "with nothing on the box,", from_.settled(), "of", len(from_.asked),
            "with the robot on it",
        )

        var run = RunContext(
            project=String("g1"),
            driver=String("examples/g1/nablapo_g1_hoi_training_gpu.mojo"),
            slug=String("nablapo-g1-hoi-gpu"),
            env=String("builtin:g1_hoi"),
            seed=run_seed,
        )
        var logger = run_logger(run, buffer_size=64)
        logger.set_config("algorithm", "NablaPO")
        logger.set_config("env", "G1Hoi")
        logger.set_config("target", "gpu")
        logger.set_config("seed", String(run_seed))
        logger.set_config("n_envs", String(WORLDS))
        logger.set_config("horizon", String(HORIZON))
        logger.set_config("replay_envs", String(OTHERS))
        logger.set_config("total_steps", String(steps))
        logger.set_config("start_frames", String(len(from_.frames)))
        logger.set_config("episode_limit", String(LIMIT))
        logger.set_config("muon", String(agent.trainer.cfg.muon))
        logger.set_config("boost", String(agent.trainer.cfg.boost))
        logger.set_config("most_return", String(agent.trainer.cfg.most_return))
        register_run(run, logger)
        var artifacts = sink_for_run(run.id, run.dir)

        var env = Env(ctx, clip)
        env.start_at(from_.frames)
        var others = OtherEnv(ctx, clip)
        others.start_at(from_.frames)
        if agent.trainer.cfg.most_return > 0:
            # the learner's windows say where the returns are low, and the
            # collector's episodes begin there too
            env.weigh_starts()
            others.follow_starts(env.start_chances())
        var starts = StateReplay[OtherEnv, KEEP, WORLDS](
            ctx, others^, seed=run_seed
        )
        var stage = max(1, updates // 12)
        var path = run.checkpoint_path(String("u{updates}"))
        var res = agent.train_from[EE=EvalEnv, L=RunLogger](
            env,
            starts,
            logger=Pointer(to=logger).as_unsafe_any_origin(),
            eval_env=Pointer(to=eval_env).as_unsafe_any_origin(),
            log_every=max(1, updates // 200),
            eval_every=stage,
            checkpoint_every=stage,
            checkpoint_path=path,
            artifacts=artifacts,
            run_dir=run.dir,
        )
        for u in range(stage, updates + 1, stage):
            agent.load(path.replace("{updates}", String(u)))
            judge.run(agent, eval_env, String(u))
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
