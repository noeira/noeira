"""SuperMimic's prompt-interface benchmark (the suite, the step test, the
honesty probe), generic over the robot: the core of
`examples/g1/supermimic_prompt_eval.mojo` (its docstring lists the options).
`deep_agents/supermimic/prompt_eval.mojo` says what each number means. A
robot's program is a thin main.

    comptime C = SMPromptEvalC[MyRobot]
    def main() raises:
        sm_prompt_eval_main[C, MyBatchedSim[C.LANES]](step_only, note, suite_refusal)

The build flags read here: `-D SM_GPU=` (0 CPU, 2 the device env),
`-D SM_PAPER=1`, `-D SM_LIGHT=1`, `-D SM_PROMPT_VEL=1`, `-D SM_LANES=` (the
training run's widths, `supermimic_prompt_train.mojo`).
"""

from std.math import sqrt
from std.sys import get_defined_int

from max.gpu.host import DeviceContext

from noeira.deep_agents.supermimic.cli import sm_args, sm_flag, sm_library_first, sm_opt
from noeira.deep_agents.supermimic.config import SMConfig, SMConfigT
from noeira.deep_agents.supermimic.env import SMReplayOf, SMTrackingEnv
from noeira.deep_agents.supermimic.env_gpu import SMReplayGpuOf, SMTrackingEnvGpu, ST_ENDING
from noeira.deep_agents.supermimic.heads import qapply_inv, yaw_quat
from noeira.deep_agents.supermimic.kinematics import Q4, qapply
from noeira.deep_agents.supermimic.lanes import talloc, tp
from noeira.deep_agents.supermimic.motion_library import SMMotionLibrary
from noeira.deep_agents.supermimic.prompt import SMSpec, sm_spec_velocity
from noeira.deep_agents.supermimic.prompt_bank import SMBankScale, sm_prompt_data
from noeira.deep_agents.supermimic.prompt_eval import (
    SM_E_SKIP, SM_E_STEP_STEPS, SM_E_STEP_TAIL, SM_E_SUITE_STEPS, SMEvalTally, SMEvalTask, SMStepCmd, sm_eval_tasks, sm_median,
    sm_stand_library, sm_step_commands,
)
from noeira.deep_agents.supermimic.prompt_imagination import SMPromptBatch, sm_imagine_prompt
from noeira.deep_agents.supermimic.prompt_policy import SMPromptConfig, SMPromptConfigT
from noeira.deep_agents.supermimic.prompt_trainer import SMPromptTrainer
from noeira.deep_agents.supermimic.robot import SMDims, TrackingBatchedSim, TrackingRobot, TrackingSim
from noeira.deep_agents.supermimic.trainer import SuperMimicTrainer
from noeira.nn.constants import DT
from noeira.nn.core.tensor import TensorImpl


comptime MODE = get_defined_int["SM_GPU", 0]()
comptime TARGET: StaticString = "gpu" if MODE != 0 else "cpu"
comptime PAPER = get_defined_int["SM_PAPER", 0]() != 0
comptime VEL = get_defined_int["SM_PROMPT_VEL", 0]() != 0
comptime LIGHT = get_defined_int["SM_LIGHT", 0]() != 0 and not PAPER
comptime BIG = PAPER or LIGHT
comptime SM_PEVAL_LANES = get_defined_int["SM_LANES", 4096 if BIG else 8]()
comptime SM_PEVAL_H = 32
# the training run's widths (`supermimic_prompt_train.mojo`)
comptime SMPromptEvalC[R: TrackingRobot] = SMConfig[
    TARGET, R,
    2048 if PAPER else (1024 if LIGHT else 128), 64,
    2048 if PAPER else (1024 if LIGHT else 128), 1024 if PAPER else (512 if LIGHT else 64),
    512 if PAPER else (256 if LIGHT else 64), 256 if PAPER else (128 if LIGHT else 32),
    2048 if PAPER else (1024 if LIGHT else 128), 1024 if PAPER else (512 if LIGHT else 64),
    512 if PAPER else (256 if LIGHT else 64), 256 if PAPER else (128 if LIGHT else 32),
    256 if PAPER else (128 if LIGHT else 64), 128 if PAPER else (64 if LIGHT else 32),
    SM_PEVAL_LANES, 16, SM_PEVAL_LANES, SM_PEVAL_H,
]
comptime SMPromptEvalCmd[R: TrackingRobot] = 3 if VEL else SMDims[R].LATENT
comptime SMPromptEvalP[C: SMConfigT] = SMPromptConfig[
    C, SMPromptEvalCmd[C.ROBOT], 256 if BIG else 32, 256 if BIG else 32, 256 if BIG else 32, 128 if BIG else 32,
]
comptime NOISE_AMP = 0.1
comptime STAND_CLIPS = 64
comptime HONEST_T0 = 100


trait SMEvalEnvT(Movable):
    comptime PC: SMPromptConfigT     # the interface the env drives

    def restart(mut self, frames: List[Int]) raises:
        ...

    def step(mut self, mut tr: SMPromptTrainer[Self.PC], mut cmds: TensorImpl[DT], mut specs: TensorImpl[DT]) raises:
        """One step; then `read` returns its outcome."""
        ...

    def read(mut self, mut states: List[Scalar[DT]], mut ended: List[Bool], mut rews: List[Float64]) raises:
        """`states` [L·S], the lanes the env ended, their task reward."""
        ...

    def snapshot(mut self, mut ib: SMPromptBatch[Self.PC.BASE.ROBOT, Self.PC.CMD]) raises:
        """The lanes' current states, histories, last actions and contexts."""
        ...


struct SMCpuEval[P: SMPromptConfigT](SMEvalEnvT):
    """The CPU env's lanes."""
    comptime PC = Self.P
    var env: SMTrackingEnv[Self.P.BASE.ROBOT]
    var rb: SMReplayOf[Self.P.BASE.ROBOT]
    var hist: TensorImpl[DT]
    var goals: TensorImpl[DT]

    def __init__(out self, var lib: SMMotionLibrary[Self.P.BASE.ROBOT]) raises:
        self.env = SMTrackingEnv[Self.P.BASE.ROBOT](Self.P.BASE.LANES, lib^, dr=False, obs_noise=False, reset_noise=False, action_noise=0.0, max_episode_steps=0)
        self.env.prompt_from = 0
        self.rb = SMReplayOf[Self.P.BASE.ROBOT](Self.P.BASE.LANES, 8)
        self.hist = TensorImpl[DT].alloc(Self.P.BASE.LANES * SMDims[Self.P.BASE.ROBOT].HIST * SMDims[Self.P.BASE.ROBOT].OBS)
        self.goals = TensorImpl[DT].alloc(Self.P.BASE.LANES * SMDims[Self.P.BASE.ROBOT].GOAL)

    def __init__(out self, *, deinit move: Self):
        self.env = move.env^
        self.rb = move.rb^
        self.hist = move.hist^
        self.goals = move.goals^

    def restart(mut self, frames: List[Int]) raises:
        self.env.restart(frames)

    def step(mut self, mut tr: SMPromptTrainer[Self.PC], mut cmds: TensorImpl[DT], mut specs: TensorImpl[DT]) raises:
        self.env.policy_inputs(self.hist, self.goals)
        var a = tr.act[Self.P.BASE.LANES](self.hist, self.goals, cmds, 0)
        _ = self.env.step(a.data, self.rb, specs.data.unsafe_ptr().as_unsafe_any_origin())

    def read(mut self, mut states: List[Scalar[DT]], mut ended: List[Bool], mut rews: List[Float64]) raises:
        for l in range(Self.P.BASE.LANES):
            ended[l] = self.env.lanes[l].ep_len == 0
            rews[l] = self.env.last_prompt_r[l]
            for k in range(SMDims[Self.P.BASE.ROBOT].S):
                states[l * SMDims[Self.P.BASE.ROBOT].S + k] = self.env.lanes[l].s[k]

    def snapshot(mut self, mut ib: SMPromptBatch[Self.PC.BASE.ROBOT, Self.PC.CMD]) raises:
        self.env.policy_inputs(self.hist, self.goals)
        for l in range(Self.P.BASE.LANES):
            for k in range(SMDims[Self.P.BASE.ROBOT].S):
                ib.state.data[l * SMDims[Self.P.BASE.ROBOT].S + k] = self.env.lanes[l].s[k]
            for k in range(SMDims[Self.P.BASE.ROBOT].X):
                ib.xi.data[l * SMDims[Self.P.BASE.ROBOT].X + k] = self.env.lanes[l].xi[k]
            for k in range(Self.P.BASE.ROBOT.NDOF):
                ib.prev_action.data[l * Self.P.BASE.ROBOT.NDOF + k] = self.env.lanes[l].a_last[k]
            for hh in range(SMDims[Self.P.BASE.ROBOT].HIST):
                for k in range(SMDims[Self.P.BASE.ROBOT].OBS):
                    ib.hist0.data[(hh * Self.P.BASE.LANES + l) * SMDims[Self.P.BASE.ROBOT].OBS + k] = self.hist.data[(l * SMDims[Self.P.BASE.ROBOT].HIST + hh) * SMDims[Self.P.BASE.ROBOT].OBS + k]


struct SMGpuEval[P: SMPromptConfigT, Sim: TrackingBatchedSim](SMEvalEnvT):
    """The device env's lanes (`Sim` at the config's lane count)."""
    comptime PC = Self.P
    var ctx: DeviceContext[]
    var env: SMTrackingEnvGpu[Self.P.BASE.ROBOT, Self.Sim]
    var rb: SMReplayGpuOf[Self.P.BASE.ROBOT]
    var goals: TensorImpl[DT]

    def __init__(out self, ctx: DeviceContext[], var lib: SMMotionLibrary[Self.P.BASE.ROBOT]) raises:
        self.ctx = ctx
        self.env = SMTrackingEnvGpu[Self.P.BASE.ROBOT, Self.Sim](
            ctx, lib^, Self.Sim.create(ctx), dr=False, obs_noise=False, reset_noise=False, action_noise=0.0, max_episode_steps=0,
        )
        self.env.prompt_from = 0
        self.rb = SMReplayGpuOf[Self.P.BASE.ROBOT](ctx, Self.P.BASE.LANES, 8)
        self.goals = talloc["gpu"](Self.P.BASE.LANES * SMDims[Self.P.BASE.ROBOT].GOAL, Optional(ctx))

    def __init__(out self, *, deinit move: Self):
        self.ctx = move.ctx
        self.env = move.env^
        self.rb = move.rb^
        self.goals = move.goals^

    def restart(mut self, frames: List[Int]) raises:
        self.env.restart(self.ctx, frames)

    def step(mut self, mut tr: SMPromptTrainer[Self.PC], mut cmds: TensorImpl[DT], mut specs: TensorImpl[DT]) raises:
        cmds.upload_resident(self.ctx)
        specs.upload_resident(self.ctx)
        var a = tr.act[Self.P.BASE.LANES](self.env.hist, self.goals, cmds, 0, resident=True)
        _ = self.env.step(self.ctx, a, self.rb, tp["gpu"](specs))

    def read(mut self, mut states: List[Scalar[DT]], mut ended: List[Bool], mut rews: List[Float64]) raises:
        self.env.s.download(self.ctx)
        self.env.prompt_r.download(self.ctx)
        for l in range(Self.P.BASE.LANES):
            ended[l] = (self.env.h_out_i[2 * l + 1] & ST_ENDING) != 0
            rews[l] = Float64(self.env.prompt_r.data[l])
        for i in range(Self.P.BASE.LANES * SMDims[Self.P.BASE.ROBOT].S):
            states[i] = self.env.s.data[i]

    def snapshot(mut self, mut ib: SMPromptBatch[Self.PC.BASE.ROBOT, Self.PC.CMD]) raises:
        self.env.s.download(self.ctx)
        self.env.xi.download(self.ctx)
        self.env.a_last.download(self.ctx)
        self.env.hist.download(self.ctx)
        for l in range(Self.P.BASE.LANES):
            for k in range(SMDims[Self.P.BASE.ROBOT].S):
                ib.state.data[l * SMDims[Self.P.BASE.ROBOT].S + k] = self.env.s.data[l * SMDims[Self.P.BASE.ROBOT].S + k]
            for k in range(SMDims[Self.P.BASE.ROBOT].X):
                ib.xi.data[l * SMDims[Self.P.BASE.ROBOT].X + k] = self.env.xi.data[l * SMDims[Self.P.BASE.ROBOT].X + k]
            for k in range(Self.P.BASE.ROBOT.NDOF):
                ib.prev_action.data[l * Self.P.BASE.ROBOT.NDOF + k] = self.env.a_last.data[l * Self.P.BASE.ROBOT.NDOF + k]
            for hh in range(SMDims[Self.P.BASE.ROBOT].HIST):
                for k in range(SMDims[Self.P.BASE.ROBOT].OBS):
                    ib.hist0.data[(hh * Self.P.BASE.LANES + l) * SMDims[Self.P.BASE.ROBOT].OBS + k] = self.env.hist.data[(l * SMDims[Self.P.BASE.ROBOT].HIST + hh) * SMDims[Self.P.BASE.ROBOT].OBS + k]


def _stand_frames[LANES: Int](lib_starts: List[Int]) -> List[Int]:
    var out = List[Int](length=LANES, fill=0)
    for l in range(LANES):
        out[l] = lib_starts[l % len(lib_starts)]
    return out^


def _suite[E: SMEvalEnvT](mut e: E, mut tr: SMPromptTrainer[E.PC], tasks: List[SMEvalTask], frames: List[Int]) raises:
    """The suite, and the honesty probe at step `HONEST_T0` on the same lanes."""
    comptime P = E.PC
    comptime C = P.BASE
    comptime Robot = C.ROBOT
    comptime D = SMDims[Robot]
    comptime LANES = C.LANES
    comptime CMD = P.CMD
    comptime H = C.HORIZON
    var nt = len(tasks)
    var task_of = List[Int](length=LANES, fill=0)
    # host-filled: `step` uploads them (`talloc` on the device has no host list)
    var cmds = TensorImpl[DT].alloc(LANES * CMD)
    var specs = TensorImpl[DT].alloc(LANES * SMSpec.SIZE)
    for l in range(LANES):
        var k = l % nt
        task_of[l] = k
        for i in range(CMD):
            cmds.data[l * CMD + i] = tasks[k].cmd[i]
        for i in range(SMSpec.SIZE):
            specs.data[l * SMSpec.SIZE + i] = tasks[k].spec[i]
    print("suite:", nt, "tasks,", LANES // nt, "lanes each,", SM_E_SUITE_STEPS, "steps")
    e.restart(frames)
    var tally = SMEvalTally(LANES, D.FK_BLOCK)
    var states = List[Scalar[DT]](length=LANES * D.S, fill=0)
    var ended = List[Bool](length=LANES, fill=False)
    var rews = List[Float64](length=LANES, fill=0.0)
    var ib = SMPromptBatch[Robot, CMD](LANES, H, 0)
    var imag = List[Float64](length=LANES, fill=0.0)
    var sim = List[Float64](length=LANES, fill=0.0)
    var live = List[Bool](length=LANES, fill=True)
    for t in range(SM_E_SUITE_STEPS):
        if t == HONEST_T0:
            e.snapshot(ib)
            for tt in range(H + 1):
                for l in range(LANES):
                    for i in range(CMD):
                        ib.cmds.data[(tt * LANES + l) * CMD + i] = cmds.data[l * CMD + i]
                    if tt < H:
                        for i in range(SMSpec.SIZE):
                            ib.specs.data[(tt * LANES + l) * SMSpec.SIZE + i] = specs.data[l * SMSpec.SIZE + i]
            comptime if TARGET == "gpu":
                ib.to_device(tr.base.ctx.value())
            var o = sm_imagine_prompt[P, LANES, TARGET](
                tr.base.wm, tr.base.pol, tr.enc, tr.critic, tr.base.tables, ib, C.DEF_GAMMA, 0.0, False, 0, tr.base.ctx,
            )
            comptime if TARGET == "gpu":
                o.to_host(tr.base.ctx.value())
            for tt in range(H):
                for l in range(LANES):
                    imag[l] += Float64(o.rewards.data[tt * LANES + l])
        e.step(tr, cmds, specs)
        e.read(states, ended, rews)
        for l in range(LANES):
            tally.step[Robot](tr.base.tables, l, t, states.unsafe_ptr().unsafe_offset(l * D.S).as_unsafe_any_origin(), ended[l], tasks[task_of[l]])
            if t >= SM_E_SKIP and not tally.ended[l]:
                tally.trained[l] += rews[l]
            if t >= HONEST_T0 and t < HONEST_T0 + H:
                sim[l] += rews[l]
                if ended[l]:
                    live[l] = False
    tally.report(tasks, task_of)
    print("--- honesty, reward over", H, "steps from step", HONEST_T0, ", the lanes alive throughout: imagined | simulated | mean |gap|")
    for g in range(4):
        var si = 0.0
        var ss = 0.0
        var sg = 0.0
        var n = 0
        for l in range(LANES):
            if live[l] and tasks[task_of[l]].family == g and not tally.ended[l]:
                si += imag[l]
                ss += sim[l]
                sg += abs(imag[l] - sim[l])
                n += 1
        if n > 0:
            print(" ", g, ":", si / Float64(n), "|", ss / Float64(n), "|", sg / Float64(n), "(", n, "lanes )")


def _step_test[E: SMEvalEnvT](mut e: E, mut tr: SMPromptTrainer[E.PC], cmd_of: List[Scalar[DT]], frames: List[Int]) raises:
    """Appendix G.2. `cmd_of` [672·CMD]: the interface's command for each."""
    comptime P = E.PC
    comptime C = P.BASE
    comptime Robot = C.ROBOT
    comptime D = SMDims[Robot]
    comptime LANES = C.LANES
    comptime CMD = P.CMD
    comptime H = C.HORIZON
    var cl = sm_step_commands[Robot]()
    var nc = min(len(cl), LANES // 4)
    # host-filled: `step` uploads them (`talloc` on the device has no host list)
    var cmds = TensorImpl[DT].alloc(LANES * CMD)
    var specs = TensorImpl[DT].alloc(LANES * SMSpec.SIZE)
    for l in range(LANES):
        var k = (l // 4) % nc
        for i in range(CMD):
            cmds.data[l * CMD + i] = cmd_of[k * CMD + i]
        sm_spec_velocity[DT, Robot](
            specs.data.unsafe_ptr().unsafe_offset(l * SMSpec.SIZE).as_unsafe_any_origin(),
            Scalar[DT](cl[k].vx), Scalar[DT](cl[k].vy), Scalar[DT](cl[k].wz),
        )
    print("step test:", nc, "commands, 4 trials each")
    e.restart(frames)
    var states = List[Scalar[DT]](length=LANES * D.S, fill=0)
    var ended = List[Bool](length=LANES, fill=False)
    var rews = List[Float64](length=LANES, fill=0.0)
    var fell = List[Bool](length=LANES, fill=False)
    var mv = List[Float64](length=LANES * 3, fill=0.0)
    for t in range(SM_E_STEP_STEPS):
        e.step(tr, cmds, specs)
        e.read(states, ended, rews)
        for l in range(LANES):
            fell[l] = fell[l] or ended[l]
            if t >= SM_E_STEP_STEPS - SM_E_STEP_TAIL and not fell[l]:
                var o = sm_step_velocity[Robot](states.unsafe_ptr().unsafe_offset(l * D.S).as_unsafe_any_origin())
                mv[l * 3] += o[0] / Float64(SM_E_STEP_TAIL)
                mv[l * 3 + 1] += o[1] / Float64(SM_E_STEP_TAIL)
                mv[l * 3 + 2] += o[2] / Float64(SM_E_STEP_TAIL)
    var per = List[Float64]()
    var all_fell = 0
    var n_fall = 0
    for k in range(nc):
        var errs = List[Float64]()
        for tr_i in range(4):
            var l = k * 4 + tr_i
            if l >= LANES:
                continue
            if fell[l]:
                n_fall += 1
                continue
            var dx = mv[l * 3] - cl[k].vx
            var dy = mv[l * 3 + 1] - cl[k].vy
            var dw = mv[l * 3 + 2] - cl[k].wz
            var nc2 = cl[k].vx * cl[k].vx + cl[k].vy * cl[k].vy + cl[k].wz * cl[k].wz
            errs.append(sqrt((dx * dx + dy * dy + dw * dw) / nc2))
        if len(errs) == 0:
            all_fell += 1
        else:
            per.append(sm_median(errs))
    print("median relative error", sm_median(per), "over", len(per), "commands (the paper: 0.16, distillation 0.49)")
    print("trials fallen", n_fall, "| commands fallen in every trial", all_fell)
    _step_axes[LANES](cl, nc, mv, fell)


def _step_axes[LANES: Int](cl: List[SMStepCmd], nc: Int, mv: List[Float64], fell: List[Bool]):
    """What the robot did against what one axis asked, the two others at zero:
    the mean over the trials that stood, and how many fell. The median above
    is over the whole grid, most of it large compound commands."""
    print("--- single-axis commands: asked | did (vx vy wz), mean of the trials that stood | fell of 4")
    for axis in range(3):
        var ks = List[Int]()
        for k in range(nc):
            var c0 = cl[k].vx if axis == 0 else (cl[k].vy if axis == 1 else cl[k].wz)
            var o1 = cl[k].vy if axis == 0 else cl[k].vx
            var o2 = cl[k].wz if axis != 2 else cl[k].vy
            if abs(c0) > 1e-6 and abs(o1) < 1e-6 and abs(o2) < 1e-6:
                # the planes share their axes: keep the first lane block of each value
                var seen = False
                for q in range(len(ks)):
                    var cq = cl[ks[q]].vx if axis == 0 else (cl[ks[q]].vy if axis == 1 else cl[ks[q]].wz)
                    if abs(cq - c0) < 1e-9:
                        seen = True
                if not seen:
                    ks.append(k)
        for q in range(len(ks)):
            var k = ks[q]
            var m = List[Float64](length=3, fill=0.0)
            var n = 0
            var nf = 0
            for tr_i in range(4):
                var l = k * 4 + tr_i
                if l >= LANES:
                    continue
                if fell[l]:
                    nf += 1
                    continue
                for i in range(3):
                    m[i] += mv[l * 3 + i]
                n += 1
            var d = Float64(max(n, 1))
            var name = String("vx") if axis == 0 else (String("vy") if axis == 1 else String("wz"))
            var c0 = cl[k].vx if axis == 0 else (cl[k].vy if axis == 1 else cl[k].wz)
            print(" ", name, _r3(c0), "|", _r3(m[0] / d), _r3(m[1] / d), _r3(m[2] / d), "|", nf)


def _r3(v: Float64) -> Float64:
    """`v` to three decimals, for a table."""
    return Float64(Int(v * 1000.0 + (0.5 if v >= 0.0 else -0.5))) / 1000.0


def sm_step_velocity[R: TrackingRobot](s: Pointer[Scalar[DT], MutAnyOrigin]) -> Tuple[Float64, Float64, Float64]:
    """(vx, vy, wz): the heading frame's velocity and the world yaw rate."""
    var q = Q4[DT](s[unsafe_offset=3], s[unsafe_offset=4], s[unsafe_offset=5], s[unsafe_offset=6])
    var v = Q4[DT](s[unsafe_offset=SMDims[R].NQ], s[unsafe_offset=SMDims[R].NQ + 1], s[unsafe_offset=SMDims[R].NQ + 2], 0)
    var w = Q4[DT](s[unsafe_offset=SMDims[R].NQ + 3], s[unsafe_offset=SMDims[R].NQ + 4], s[unsafe_offset=SMDims[R].NQ + 5], 0)
    var vh = qapply_inv(yaw_quat(q), v)
    return (Float64(vh[0]), Float64(vh[1]), Float64(qapply(q, w)[2]))


def _run[E: SMEvalEnvT](
    mut e: E, mut tr: SMPromptTrainer[E.PC], tasks: List[SMEvalTask], cmd_of: List[Scalar[DT]], frames: List[Int], do_suite: Bool, do_step: Bool,
) raises:
    if do_suite:
        _suite(e, tr, tasks, frames)
    if do_step:
        _step_test(e, tr, cmd_of, frames)


def sm_prompt_eval_main[C: SMConfigT, Sim: TrackingBatchedSim](
    step_only: Bool, note: String, suite_refusal: String,
) raises:
    """The prompt interface's benchmark on `C.ROBOT`: `Sim` is its batched
    simulator at `C.LANES` lanes (the device env only uses it). `step_only`:
    the suite is not this robot's (its heights and widths are metres on the
    G1), so only the step test runs, `--suite` is refused with
    `suite_refusal`, and `note` is printed."""
    comptime Robot = C.ROBOT
    comptime CMD = SMPromptEvalCmd[Robot]
    comptime P = SMPromptEvalP[C]
    comptime KB = SMBankScale[Robot]
    comptime LANES = C.LANES
    var args = sm_args()
    var tracker = sm_opt(args, String("--tracker"), String(""))
    var prompt = sm_opt(args, String("--prompt"), String(""))
    var store = sm_opt(args, String("--store"), String(""))
    var bank = Int(sm_opt(args, String("--bank"), String("4096" if BIG else "64")))
    var pool = Int(sm_opt(args, String("--pool"), String("131072")))
    var z_beta = Float64(sm_opt(args, String("--z-beta"), String("1")))
    var z_ess = Float64(sm_opt(args, String("--z-ess"), String("0")))
    var max_clips = Int(sm_opt(args, String("--max-clips"), String("0")))
    var do_suite = sm_flag(args, String("--suite")) or not sm_flag(args, String("--step-test"))
    var do_step = sm_flag(args, String("--step-test"))
    if step_only:
        if sm_flag(args, String("--suite")):
            raise Error(suite_refusal)
        do_suite = False
        do_step = True
        print(note)
    if store == "":
        raise Error("give --store: z is computed over its frames")
    var lib = sm_library_first[Robot](store, max_clips)
    var ctx: Optional[DeviceContext[]] = None
    comptime if TARGET == "gpu":
        ctx = DeviceContext()
    var sim0 = Robot.SIM.create()
    var root_z = sim0.qpos(2)
    var base = SuperMimicTrainer[C].for_robot(Robot.SIM.create(), ctx)
    if tracker != "":
        print("tracker at iteration", base.load_state(tracker)[0])
    var data = sm_prompt_data[C, CMD](base, lib, bank, pool, z_beta, z_ess)
    var tr = SMPromptTrainer[P](base^)
    if prompt != "":
        print("prompt interface at iteration", tr.load_state(prompt)[0])
    var tasks = List[SMEvalTask]()
    if do_suite:
        tasks = sm_eval_tasks[CMD](data)
    # every step-test command as the interface reads it
    var cl = sm_step_commands[Robot]()
    var cmd_of = List[Scalar[DT]](length=len(cl) * CMD, fill=0)
    if do_step:
        var spec = List[Scalar[DT]](length=SMSpec.SIZE, fill=0)
        for k in range(len(cl)):
            sm_spec_velocity[DT, Robot](spec.unsafe_ptr().as_unsafe_any_origin(), Scalar[DT](cl[k].vx), Scalar[DT](cl[k].vy), Scalar[DT](cl[k].wz))
            comptime if VEL:
                cmd_of[k * CMD] = Scalar[DT](cl[k].vx / KB.VX_HI)
                cmd_of[k * CMD + 1] = Scalar[DT](cl[k].vy / KB.VY)
                cmd_of[k * CMD + 2] = Scalar[DT](cl[k].wz / KB.WZ)
            else:
                _ = data.z_of(spec.unsafe_ptr().as_unsafe_any_origin(), cmd_of.unsafe_ptr().unsafe_offset(k * CMD).as_unsafe_any_origin())
    var stand = sm_stand_library[Robot](STAND_CLIPS, SM_E_SUITE_STEPS + 40, NOISE_AMP, root_z)
    var starts = stand.clip_start.copy()
    var frames = _stand_frames[LANES](starts)
    comptime if MODE == 2:
        var e = SMGpuEval[P, Sim](ctx.value(), stand^)
        _run(e, tr, tasks, cmd_of, frames, do_suite, do_step)
    else:
        var e = SMCpuEval[P](stand^)
        _run(e, tr, tasks, cmd_of, frames, do_suite, do_step)
