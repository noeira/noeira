"""SuperMimic's prompt-interface trainer, generic over the robot: the core of
`examples/g1/supermimic_prompt_train.mojo` (its docstring lists the options,
the scales and the build flags). A robot's program is a thin main.

    comptime C = SMPromptTrainC[MyRobot]
    def main() raises:
        sm_prompt_train_main[C, MyBatchedSim[C.LANES], my_synthetic](banner)

`my_synthetic` builds the library the program uses without `--store` (smoke
only); `banner`, when not empty, is printed after the arguments are read
(BHL: its actuator knobs). The build flags read here are the robot-agnostic
ones: `-D SM_GPU=` (0 CPU, 2 all on the device), `-D SM_PAPER=1`,
`-D SM_LIGHT=1`, `-D SM_PROMPT_VEL=1`, `-D SM_LANES=`, `-D SM_WM_BATCH=`,
`-D SM_PI_BATCH=`.
"""

from std.sys import get_defined_int
from std.time import perf_counter_ns

from max.gpu.host import DeviceContext

from noeira.deep_agents.supermimic.agent import sm_schedule
from noeira.deep_agents.supermimic.cli import sm_args, sm_flag, sm_library_first, sm_opt
from noeira.deep_agents.supermimic.config import SMConfig, SMConfigT
from noeira.deep_agents.supermimic.motion_library import SMMotionLibrary
from noeira.deep_agents.supermimic.prompt_agent import SMPromptAgent
from noeira.deep_agents.supermimic.prompt_agent_gpu import SMPromptAgentGpu
from noeira.deep_agents.supermimic.prompt_bank import sm_prompt_data
from noeira.deep_agents.supermimic.prompt_policy import SMPromptConfig
from noeira.deep_agents.supermimic.prompt_trainer import SMPromptTrainer
from noeira.deep_agents.supermimic.robot import SMDims, TrackingBatchedSim, TrackingRobot, TrackingSim
from noeira.deep_agents.supermimic.trainer import SuperMimicTrainer


comptime MODE = get_defined_int["SM_GPU", 0]()       # 0 CPU, 2 all on the device
comptime TARGET: StaticString = "gpu" if MODE != 0 else "cpu"
comptime PAPER = get_defined_int["SM_PAPER", 0]() != 0
comptime VEL = get_defined_int["SM_PROMPT_VEL", 0]() != 0
# the tracker's size: the paper's, the light one's (`supermimic_train.mojo`'s
# -D SM_LIGHT=1: half-width networks), or the smoke scale
comptime LIGHT = get_defined_int["SM_LIGHT", 0]() != 0 and not PAPER
comptime BIG = PAPER or LIGHT
comptime SMPromptTrainC[R: TrackingRobot] = SMConfig[
    TARGET, R,
    2048 if PAPER else (1024 if LIGHT else 128), 64,
    2048 if PAPER else (1024 if LIGHT else 128), 1024 if PAPER else (512 if LIGHT else 64),
    512 if PAPER else (256 if LIGHT else 64), 256 if PAPER else (128 if LIGHT else 32),
    2048 if PAPER else (1024 if LIGHT else 128), 1024 if PAPER else (512 if LIGHT else 64),
    512 if PAPER else (256 if LIGHT else 64), 256 if PAPER else (128 if LIGHT else 32),
    256 if PAPER else (128 if LIGHT else 64), 128 if PAPER else (64 if LIGHT else 32),
    get_defined_int["SM_LANES", 4096 if PAPER else (1024 if LIGHT else 8)](),
    get_defined_int["SM_WM_BATCH", 2048 if PAPER else (1024 if LIGHT else 16)](),
    get_defined_int["SM_PI_BATCH", 2048 if PAPER else (1024 if LIGHT else 16)](), 32,
]
comptime SMPromptCmd[R: TrackingRobot] = 3 if VEL else SMDims[R].LATENT
# the prompt encoder is the paper's at either tracker size: it is small beside the decoder
comptime SMPromptTrainP[C: SMConfigT] = SMPromptConfig[
    C, SMPromptCmd[C.ROBOT], 256 if BIG else 32, 256 if BIG else 32, 256 if BIG else 32, 128 if BIG else 32,
]


def sm_prompt_train_main[
    C: SMConfigT, Sim: TrackingBatchedSim, synthetic: def() raises thin -> SMMotionLibrary[C.ROBOT],
](banner: String) raises:
    """The prompt-interface trainer on `C.ROBOT`: `Sim` is its batched
    simulator at `C.LANES` lanes (the device env only uses it)."""
    comptime Robot = C.ROBOT
    comptime CMD = SMPromptCmd[Robot]
    comptime P = SMPromptTrainP[C]
    var args = sm_args()
    var tracker = sm_opt(args, String("--tracker"), String(""))
    var store = sm_opt(args, String("--store"), String(""))
    var iters = Int(sm_opt(args, String("--iters"), String("40")))
    var log_every = Int(sm_opt(args, String("--log"), String("10")))
    var seed_v = Int(sm_opt(args, String("--seed"), String("0")))
    var max_clips = Int(sm_opt(args, String("--max-clips"), String("0")))
    var bank = Int(sm_opt(args, String("--bank"), String("4096" if BIG else "64")))
    var pool = Int(sm_opt(args, String("--pool"), String("131072")))
    var z_beta = Float64(sm_opt(args, String("--z-beta"), String("1")))
    var z_ess = Float64(sm_opt(args, String("--z-ess"), String("0")))
    var split = Int(sm_opt(args, String("--split"), String(C.LANES // 2)))
    var ckpt_every = Int(sm_opt(args, String("--ckpt-every"), String("0")))
    var align_warm = Int(sm_opt(args, String("--align-warm"), String("2000" if BIG else "0")))
    var out_path = sm_opt(args, String("--out"), String(""))
    var resume = sm_opt(args, String("--resume"), String(""))
    var noise = not sm_flag(args, String("--no-noise"))
    comptime if BIG:
        if tracker == "":
            raise Error("a trained tracker's widths need --tracker PATH")
    if banner.byte_length() > 0:
        print(banner)

    var lib = sm_library_first[Robot](store, max_clips) if store != "" else synthetic()
    print("library:", lib.num_clips, "clips,", lib.num_frames, "frames")
    var ctx: Optional[DeviceContext[]] = None
    comptime if TARGET == "gpu":
        ctx = DeviceContext()
    var base = SuperMimicTrainer[C].for_robot(Robot.SIM.create(), ctx)
    if tracker != "":
        var c0 = base.load_state(tracker)
        print("tracker at iteration", c0[0])
    var t0 = perf_counter_ns()
    var data = sm_prompt_data[C, CMD](base, lib, bank, pool, z_beta, z_ess, not sm_flag(args, String("--no-hold-out")))
    print("tables:", data.frames, "frames,", data.bank_n, "bank rows in", Float64(perf_counter_ns() - t0) * 1e-9, "s")
    var tr = SMPromptTrainer[P](base^)
    var at_it = 0
    var at_up = 0
    if resume != "":
        var c1 = tr.load_state(resume)
        at_it = c1[0]
        at_up = c1[1]
        print("resuming at iteration", at_it, ", update", at_up)
    var sched = sm_schedule[C](iters, noise, seed_v)
    print("prompt interface:", CMD, "-D command,", C.LANES - split, "of", C.LANES, "lanes, H =", C.HORIZON, ", batch", C.PI_BATCH)
    comptime if MODE == 2:
        var agent = SMPromptAgentGpu[P, Sim](ctx.value(), lib^, Sim.create(ctx.value()), tr^, data^, sched^, split)
        agent.align_warm = align_warm
        agent.resume(at_it, at_up)
        agent.train(iters, log_every, ckpt_every, out_path)
    else:
        var agent = SMPromptAgent[P](lib^, tr^, data^, sched^, split)
        agent.align_warm = align_warm
        agent.resume(at_it, at_up)
        agent.train(iters, log_every, out_path)
    print("done")
