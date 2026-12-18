"""∇PO on the G1's joystick: walking at a commanded velocity, learned from the
gradients of the simulator.

    pixi run -e nvidia mojo build -I . \\
        examples/g1/nablapo_g1_joystick_training_gpu.mojo -o g1_joystick
    ./g1_joystick [seed=1] [updates=2000] [name=value ...]  # NablaPOConfig
    ./g1_joystick eval <checkpoint> [...]                   # the grid alone

1,536 worlds, windows of 64 control steps (98,304 env steps an update), from the
last 1,000 states of 4,096 others. NVIDIA only: the one-warp physics.

Each checkpoint is then judged as the original's are: 15 commands held for 500
steps from standing, 16 worlds each; the mean velocity in the heading frame after
the first 100 against the command, and how many fall. Once as the robot is, once
with everything that training draws (pushes, noise, friction, masses, gains).
"""

from std.math import sqrt
from std.random import seed
from std.sys import argv
from std.sys.defines import get_defined_int

from max.gpu.host import DeviceContext

from noeira.core.run import RunContext, register_run
from noeira.core.run_session import RunLogger, finish_run, run_logger
from noeira.deep_agents.nablapo import (
    NablaPOAgent, NablaPOConfig, NablaPOEvaluator, NablaPOHumanoid, StateReplay,
)
from noeira.deep_agents.training.diff_env import DiffBatchedEnv
from noeira.envs.g1_joystick.env import G1JoystickEnv, JoystickOptions
from noeira.envs.g1_joystick.task import JOY_GOAL, JOY_NQ, JOY_NV, heading
from noeira.io.artifact_sink import sink_for_run
from noeira.nn.core.module import Module
from noeira.physics3d.kinematics.tree_fk import Q4

comptime WORLDS = get_defined_int["WORLDS", 1536]()
comptime HORIZON = get_defined_int["HORIZON", 64]()
comptime OTHERS = get_defined_int["OTHERS", 4096]()
comptime KEEP = get_defined_int["KEEP", 1000]()
comptime BATCH = get_defined_int["BATCH", 16384]()
comptime Env = G1JoystickEnv[WORLDS, HORIZON]
comptime OtherEnv = G1JoystickEnv[OTHERS, 1]

comptime CASES = 15
comptime EACH = 16
comptime EvalEnv = G1JoystickEnv[CASES * EACH, 1]
comptime HOLD = 500
comptime SETTLE = 100
comptime MOST_REWARD = 0.125  # the weights' sum times a control step


def commands() -> List[Float32]:
    """Forward and left (m/s), turning left (rad/s)."""
    return [
        0.0, 0.0, 0.0, -0.8, 0.0, 0.0, -0.4, 0.0, 0.0, 0.2, 0.0, 0.0,
        0.5, 0.0, 0.0, 0.8, 0.0, 0.0, 1.2, 0.0, 0.0, 0.0, 0.4, 0.0,
        0.0, -0.4, 0.0, 0.0, 0.0, 0.8, 0.0, 0.0, -0.8, 0.0, 0.0, 1.2,
        0.5, 0.0, 0.5, 0.8, 0.2, -0.4, -0.4, -0.2, 0.4,
    ]


def make_eval_env(ctx: DeviceContext[]) raises -> EvalEnv:
    var how = JoystickOptions()
    how.seed = 7001
    var env = EvalEnv(ctx, how)
    var all = List[Float32]()
    var given = commands()
    for i in range(CASES):
        for _ in range(EACH):
            for k in range(3):
                all.append(given[3 * i + k])
    env.hold_commands(all)
    return env^


struct Grid:
    """What the original reports, with the draws of training or without."""

    var judge: NablaPOEvaluator[EvalEnv]
    var chance: Bool

    def __init__(out self, ctx: DeviceContext[], chance: Bool) raises:
        self.judge = NablaPOEvaluator[EvalEnv](ctx)
        self.chance = chance

    def run[
        E: DiffBatchedEnv, ACTOR: Module, CRITIC: Module, MB: Int, RB: Int, //
    ](
        mut self, mut agent: NablaPOAgent[E, ACTOR, CRITIC, MB, RB],
        mut env: EvalEnv, name: String, cases: Bool,
    ) raises:
        comptime N = EvalEnv.N_ENVS
        var c = self.judge.ctx
        env.chance = self.chance
        self.judge.begin(agent.trainer, env)
        var sums = List[Float64](length=3 * N, fill=0)
        var steps = List[Float64](length=N, fill=0)
        for t in range(HOLD):
            self.judge.step(agent.trainer, env)
            if t < SETTLE:
                continue
            env.q1.download(c)
            env.v1.download(c)
            self.judge.alive.download(c)
            for w in range(N):
                if self.judge.alive.data[w] == 0:
                    continue
                var at = w * JOY_NQ + 3
                var q = Q4[DType.float64](
                    Float64(env.q1.data[at]), Float64(env.q1.data[at + 1]),
                    Float64(env.q1.data[at + 2]), Float64(env.q1.data[at + 3]),
                )
                var v = List[Float64]()
                for k in range(6):
                    v.append(Float64(env.v1.data[w * JOY_NV + k]))
                var h = heading(q)
                sums[3 * w] += h.along(v[0], v[1])
                sums[3 * w + 1] += h.across(v[0], v[1])
                # the body's own rates, about the vertical
                sums[3 * w + 2] += (
                    2 * (q[1] * q[3] - q[0] * q[2]) * v[3]
                    + 2 * (q[2] * q[3] + q[0] * q[1]) * v[4]
                    + (1 - 2 * (q[1] * q[1] + q[2] * q[2])) * v[5]
                )
                steps[w] += 1
        var given = commands()
        var err = Float64(0)
        var worst = Float64(0)
        var err_yaw = Float64(0)
        var seen = 0
        var fallen = 0
        for i in range(CASES):
            var m = SIMD[DType.float64, 4](0)
            var n = 0
            var down = 0
            for w in range(i * EACH, (i + 1) * EACH):
                down += 1 if self.judge.alive.data[w] == 0 else 0
                if steps[w] > 0:
                    n += 1
                    for k in range(3):
                        m[k] += sums[3 * w + k] / steps[w]
            fallen += down
            if n == 0:
                print("     ", given[3 * i], given[3 * i + 1], given[3 * i + 2],
                      "| all fell before step", SETTLE)
                continue
            m /= Float64(n)
            var dx = m[0] - Float64(given[3 * i])
            var dy = m[1] - Float64(given[3 * i + 1])
            var dw = abs(m[2] - Float64(given[3 * i + 2]))
            var d = sqrt(dx * dx + dy * dy)
            err += d
            worst = max(worst, d)
            err_yaw += dw
            seen += 1
            if cases:
                print("     ", given[3 * i], given[3 * i + 1], given[3 * i + 2],
                      "| got", m[0], m[1], m[2], "| fell", down)
        var k = Float64(max(1, seen))
        print(
            "GRID", name, "| with chance" if self.chance else "| as it is",
            "| speed off", err / k, "m/s, worst", worst, "| turning off",
            err_yaw / k, "rad/s | fell", fallen, "of", N, "| cases", seen,
        )


def main() raises:
    var args = argv()
    var only = len(args) > 2 and String(args[1]) == "eval"
    var run_seed = 1 if only or len(args) < 2 else Int(String(args[1]))
    var updates = 2000 if only or len(args) < 3 else Int(String(args[2]))
    var steps = updates * WORLDS * HORIZON
    var cfg = NablaPOConfig.for_humanoid(steps, MOST_REWARD, seed=run_seed)
    if not only:
        for i in range(3, len(args)):
            cfg.take(String(args[i]))
    seed(run_seed)

    with DeviceContext() as ctx:
        var agent = NablaPOHumanoid[Env, JOY_GOAL, BATCH](ctx, cfg^)
        var eval_env = make_eval_env(ctx)
        var as_is = Grid(ctx, False)
        var drawn = Grid(ctx, True)
        if only:
            for i in range(2, len(args)):
                var path = String(args[i])
                agent.load(path)
                as_is.run(agent, eval_env, path, True)
                drawn.run(agent, eval_env, path, True)
            return

        var run = RunContext(
            project=String("g1"),
            driver=String("examples/g1/nablapo_g1_joystick_training_gpu.mojo"),
            slug=String("nablapo-g1-joystick-gpu"),
            env=String("builtin:g1_joystick"),
            seed=run_seed,
        )
        var logger = run_logger(run, buffer_size=64)
        logger.set_config("algorithm", "NablaPO")
        logger.set_config("env", "G1Joystick")
        logger.set_config("target", "gpu")
        logger.set_config("seed", String(run_seed))
        logger.set_config("n_envs", String(WORLDS))
        logger.set_config("horizon", String(HORIZON))
        logger.set_config("replay_envs", String(OTHERS))
        logger.set_config("total_steps", String(steps))
        register_run(run, logger)
        var artifacts = sink_for_run(run.id, run.dir)

        var how = JoystickOptions()
        how.seed = run_seed
        var env = Env(ctx, how)
        how.seed = run_seed + 1000
        var starts = StateReplay[OtherEnv, KEEP, WORLDS](
            ctx, OtherEnv(ctx, how), seed=run_seed
        )
        var stage = max(1, updates // 8)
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
            as_is.run(agent, eval_env, String(u), u == updates)
            drawn.run(agent, eval_env, String(u), u == updates)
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
