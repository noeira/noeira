"""SuperMimic's tracker trainer, generic over the robot: the core of
`examples/g1/supermimic_train.mojo` (its docstring lists the options and the
build flags). A robot's program is a thin main.

    comptime C = SMTrainC[MyRobot]
    def main() raises:
        sm_train_main[C, MyBatchedSim[C.LANES], MyBatchedSim[SM_TRAIN_BENCH_LANES]](
            SMRunNames(project, env, driver), sway0, sway1)

The build flags read here are the robot-agnostic ones: `-D SM_GPU=` (0 CPU,
1 nets on the GPU, 2 all on the device), `-D SM_PAPER=1`, `-D SM_LIGHT=1`,
`-D SM_FAST=1`.
"""

from std.math import sin
from std.sys import get_defined_int
from std.time import perf_counter_ns

from max.gpu.host import DeviceContext

from noeira.core.run import RunContext, register_run
from noeira.core.run_session import RunLogger, finish_run, run_logger
from noeira.deep_agents.supermimic.sim_dynamics import SM_EXACT
from noeira.deep_agents.supermimic.agent import sm_agent
from noeira.deep_agents.supermimic.agent_gpu import sm_agent_gpu
from noeira.deep_agents.supermimic.cli import SMRunNames, sm_args, sm_flag, sm_library_sized, sm_opt, sm_q0
from noeira.deep_agents.supermimic.config import SMConfig, SMConfigT
from noeira.deep_agents.supermimic.eval import SMInRunBench
from noeira.deep_agents.supermimic.fast import SMFastOpts
from noeira.deep_agents.supermimic.motion_library import SMMotionLibrary, SMResetSampler
from noeira.deep_agents.supermimic.robot import SM_POLICY_ORI, SM_POLICY_SYM, SMDims, TrackingBatchedSim, TrackingRobot, TrackingSim
from noeira.deep_agents.supermimic.state_spec import SM_WM_DRIFT_MILLI
from noeira.io.artifact_sink import ArtifactSink, sink_for_run
from noeira.nn.constants import DT


comptime MODE = get_defined_int["SM_GPU", 0]()       # 0 CPU, 1 nets on the GPU, 2 all on the GPU
comptime TARGET: StaticString = "gpu" if MODE != 0 else "cpu"
comptime P = get_defined_int["SM_PAPER", 0]() != 0
comptime LIGHT = get_defined_int["SM_LIGHT", 0]() != 0 and not P
# `-D SM_FAST=1` with `-D SM_PAPER=1`: the recipes' sizes (InstantTrack's 1024³ world
# model, BlinkMimic's imagined batch of 2048); the other knobs of the recipes are run-time flags (`--fast`)
comptime FAST = get_defined_int["SM_FAST", 0]() != 0

# `-D SM_HORIZON=N`: the imagined steps (32, the reproduction's)
comptime HORIZON = get_defined_int["SM_HORIZON", 32]()

# SMPaperG1's widths with -D SM_PAPER=1, a quarter of them with -D SM_LIGHT=1
# (1024 lanes, half-width networks: a small library without the hardest
# clips), SMSmokeG1's otherwise (one concrete SMConfig, so its robot stays
# the robot for the library's type)
comptime SMTrainC[R: TrackingRobot] = SMConfig[
    TARGET, R,
    (1024 if FAST else 2048) if P else (1024 if LIGHT else 128), 64,
    2048 if P else (1024 if LIGHT else 128), 1024 if P else (512 if LIGHT else 64),
    512 if P else (256 if LIGHT else 64), 256 if P else (128 if LIGHT else 32),
    2048 if P else (1024 if LIGHT else 128), 1024 if P else (512 if LIGHT else 64),
    512 if P else (256 if LIGHT else 64), 256 if P else (128 if LIGHT else 32),
    256 if P else (128 if LIGHT else 64), 128 if P else (64 if LIGHT else 32),
    4096 if P else (1024 if LIGHT else 8), 2048 if P else (1024 if LIGHT else 64),
    (2048 if FAST else 4096) if P else (2048 if LIGHT else 16), HORIZON,
]
comptime SM_TRAIN_BENCH_LANES = 512 if P else (256 if LIGHT else 8)   # the in-run benchmark's simulator (memory: see SMInRunBench)


def _synthetic[R: TrackingRobot](sway0: Int, sway1: Int) raises -> SMMotionLibrary[R]:
    """The robot settled 2 s under zero action, then two clips of it swaying
    joints `sway0` .. `sway1` (the G1's arms and waist, BHL's arms):
    sinusoids on the reference joints, velocities consistent."""
    comptime S = SMDims[R].S
    var sim = R.SIM.create()
    var zero = List[Float64](length=R.NDOF, fill=0.0)
    for _ in range(100):
        sim.control_step(zero, zero)
    var lens: List[Int] = [300, 200]
    var rows = List[Scalar[DT]](length=500 * S, fill=0)
    comptime QD = R.NQ + 6      # joint velocities in a row
    for f in range(500):
        var t = Float64(f) * 0.02
        for k in range(R.NQ):
            rows[f * S + k] = Scalar[DT](sim.qpos(k))
        for j in range(sway0, sway1):
            var w = 1.5 + 0.1 * Float64(j)
            rows[f * S + 7 + j] += Scalar[DT](0.3 * sin(w * t))
            rows[f * S + QD + j] = Scalar[DT](0.3 * w * sin(w * t + 1.5707963267948966))
    return SMMotionLibrary[R](rows^, lens, sm_q0[R]())


def _subset_of[C: SMConfigT](lib: SMMotionLibrary[C.ROBOT], clips: List[Int]) raises -> SMMotionLibrary[C.ROBOT]:
    """The listed clips of `lib`, in that order."""
    var lens = List[Int]()
    var rows = List[Scalar[DT]]()
    for i in range(len(clips)):
        var c = clips[i]
        if c < 0 or c >= lib.num_clips:
            raise Error("--bench-list: clip " + String(c) + " is outside the library's " + String(lib.num_clips))
        var f0 = lib.clip_start[c]
        var l = lib.clip_len[c]
        lens.append(l)
        var o = len(rows)
        rows.resize(o + l * SMDims[C.ROBOT].S, 0)
        for j in range(l * SMDims[C.ROBOT].S):
            rows[o + j] = lib.rows[f0 * SMDims[C.ROBOT].S + j]
    return SMMotionLibrary[C.ROBOT](rows^, lens, sm_q0[C.ROBOT]())


def _read_benchmark(path: String, n_clips: Int) raises -> Tuple[List[Float64], List[Bool]]:
    """A benchmark.csv's per-clip normalised return and failure, indexed by its `clip` column."""
    var ret = List[Float64](length=n_clips, fill=-1.0)
    var failed = List[Bool](length=n_clips, fill=False)
    var seen = 0
    with open(path, "r") as f:
        var lines = f.read().split("\n")
        for i in range(1, len(lines)):
            var t = String(lines[i].strip())
            if t.byte_length() == 0:
                continue
            var cols = t.split(",")
            var c = Int(String(cols[0]))
            if c < 0 or c >= n_clips:
                raise Error("--sampler-seed: clip " + String(c) + " is outside the library's " + String(n_clips))
            ret[c] = Float64(String(cols[3]))
            failed[c] = String(cols[4]) == "1"
            seen += 1
    if seen != n_clips:
        raise Error("--sampler-seed: " + String(seen) + " clips in " + path + ", the library has " + String(n_clips))
    return (ret^, failed^)


def _read_ints(path: String) raises -> List[Int]:
    var out = List[Int]()
    with open(path, "r") as f:
        for line in f.read().split("\n"):
            var t = String(line.strip())
            if t.byte_length() > 0:
                out.append(Int(t))
    return out^


def _subset[C: SMConfigT](lib: SMMotionLibrary[C.ROBOT], k: Int) raises -> SMMotionLibrary[C.ROBOT]:
    """K clips evenly spaced over `lib` (clip i · n / K): a fixed set that
    spans every store of a sorted import."""
    var n = lib.num_clips
    var kk = min(max(k, 1), n)
    var lens = List[Int]()
    var rows = List[Scalar[DT]]()
    for i in range(kk):
        var c = i * n // kk
        var f0 = lib.clip_start[c]
        var l = lib.clip_len[c]
        lens.append(l)
        var o = len(rows)
        rows.resize(o + l * SMDims[C.ROBOT].S, 0)
        for j in range(l * SMDims[C.ROBOT].S):
            rows[o + j] = lib.rows[f0 * SMDims[C.ROBOT].S + j]
    return SMMotionLibrary[C.ROBOT](rows^, lens, sm_q0[C.ROBOT]())


def _bench[C: SMConfigT, BenchSim: TrackingBatchedSim](
    ctx: DeviceContext[], var lib: SMMotionLibrary[C.ROBOT], every: Int,
) raises -> SMInRunBench[C, BenchSim]:
    print("  in-run benchmark:", lib.num_clips, "clips,", lib.num_frames, "frames, every", every, "steps")
    var sim = BenchSim.create(ctx)
    return SMInRunBench[C, BenchSim](ctx, lib^, sim^, every)


def _train[C: SMConfigT, TrainSim: TrackingBatchedSim, BenchSim: TrackingBatchedSim](
    var lib: SMMotionLibrary[C.ROBOT], iters: Int, log_every: Int, noise: Bool, seed_v: Int, ckpt_every: Int,
    lp: Pointer[RunLogger, MutAnyOrigin], ckpt: String, artifacts: Optional[ArtifactSink], run_dir: String,
    bench_every: Int, bench_clips: Int, bench_list: List[Int], resume: String, lr_restart: Float64, lr_restart_decay: Int,
    count: Bool, sampler_seed: String, lr: Float64, fast: SMFastOpts, sched_iters: Int, bench_live: Bool, factored: Bool, gamma: Float64,
    lr_floor: Float64, lr_end: Int, ckpt_keep: Bool, act_clip: Float64, fail_reset: Float64, clip_div: Float64, start_room: Int,
) raises -> String:
    """Train in the build's mode; returns the run's outcome."""
    var t0 = perf_counter_ns()
    var updates: Int
    var avg: Float64
    comptime if MODE == 2:
        var dctx = DeviceContext()
        var bench_lib = Optional(_subset_of[C](lib, bench_list) if len(bench_list) > 0 else _subset[C](lib, (bench_clips if bench_clips > 0 else BenchSim.N) if bench_every > 0 else 1))
        lib.to_device(dctx)           # before the simulator and the networks take their host memory
        lib.release_host_rows()
        var agent = sm_agent_gpu[C, TrainSim](dctx, lib^, TrainSim.create(dctx), sched_iters, noise, seed_v, lr=lr)
        agent.sched.lr_floor = lr_floor
        agent.sched.lr_end = lr_end
        agent.trainer.act_clip = act_clip
        agent.trainer.actor_blk.clip_div = clip_div
        agent.start_room = start_room
        agent.set_fast(fast)          # before a resume's load
        if factored:
            agent.set_factored(True)  # the factored critic (T1), before a resume's load
        if gamma > 0.0:
            agent.trainer.gamma = gamma   # the imagination's and the TD(lambda) targets' discount (an ablation of T1's 0.98)
        agent.bench_live = bench_live
        if count:
            agent.env.sampler = SMResetSampler(agent.env.lib.num_bins, True)
            if sampler_seed.byte_length() > 0:
                var bm = _read_benchmark(sampler_seed, agent.env.lib.num_clips)
                agent.env.sampler.seed_from_benchmark(agent.env.lib.bin_clip, bm[0], bm[1])
                print("  count estimator seeded from", sampler_seed)
        agent.env.sampler.set_fail_reset(fail_reset, agent.env.lib.bin_clip)     # after the estimator's choice
        if resume.byte_length() > 0:
            var ctr = agent.trainer.load_state(resume)
            if agent.trainer.factored and not factored:
                agent.set_factored(True)  # a factored checkpoint: F's window buffers
            var decay = lr_restart_decay if lr_restart_decay > 0 else iters - ctr[0]
            agent.resume(ctr[0], ctr[1], lr_restart, decay)
            print("  resumed from", resume, "at iteration", ctr[0], "(", ctr[1], "updates ), to", iters, "| lr restart", lr_restart, "over", decay, "iterations")
        print("  reset sampler:", "count (realmimic)" if count else "ema (the reproduction's)")
        if bench_every > 0:
            var bench = _bench[C, BenchSim](dctx, bench_lib.take(), bench_every)
            agent.train[RunLogger, BenchSim](
                iters, log_every, logger=lp, checkpoint_every=ckpt_every, checkpoint_path=ckpt, artifacts=artifacts, run_dir=run_dir,
                bench=Pointer(to=bench).as_unsafe_any_origin(), checkpoint_keep=ckpt_keep,
            )
            _ = bench^
        else:
            agent.train[RunLogger](iters, log_every, logger=lp, checkpoint_every=ckpt_every, checkpoint_path=ckpt, artifacts=artifacts, run_dir=run_dir, checkpoint_keep=ckpt_keep)
        updates = agent.updates
        avg = agent.last_avg_reward
    else:
        var ctx: Optional[DeviceContext[]] = None
        comptime if TARGET == "gpu":
            ctx = DeviceContext()
        if factored:
            raise Error("--factored-critic needs the device env (-D SM_GPU=2)")
        var agent = sm_agent[C](lib^, sched_iters, noise, seed_v, lr=lr, ctx=ctx)
        agent.sched.lr_floor = lr_floor
        agent.sched.lr_end = lr_end
        agent.trainer.act_clip = act_clip
        agent.trainer.actor_blk.clip_div = clip_div
        agent.set_fast(fast)          # before a resume's load
        if gamma > 0.0:
            agent.trainer.gamma = gamma
        if count:
            agent.env.sampler = SMResetSampler(agent.env.lib.num_bins, True)
            if sampler_seed.byte_length() > 0:
                var bm = _read_benchmark(sampler_seed, agent.env.lib.num_clips)
                agent.env.sampler.seed_from_benchmark(agent.env.lib.bin_clip, bm[0], bm[1])
                print("  count estimator seeded from", sampler_seed)
        agent.env.sampler.set_fail_reset(fail_reset, agent.env.lib.bin_clip)     # after the estimator's choice
        if resume.byte_length() > 0:
            var ctr = agent.trainer.load_state(resume)
            var decay = lr_restart_decay if lr_restart_decay > 0 else iters - ctr[0]
            agent.resume(ctr[0], ctr[1], lr_restart, decay)
            print("  resumed from", resume, "at iteration", ctr[0], "(", ctr[1], "updates ), to", iters, "| lr restart", lr_restart, "over", decay, "iterations")
        print("  reset sampler:", "count (realmimic)" if count else "ema (the reproduction's)")
        agent.train[RunLogger](iters, log_every, logger=lp, checkpoint_every=ckpt_every, checkpoint_path=ckpt, artifacts=artifacts, run_dir=run_dir, checkpoint_keep=ckpt_keep)
        updates = agent.updates
        avg = agent.last_avg_reward
    print("done:", iters, "steps,", updates, "updates in", Float64(perf_counter_ns() - t0) * 1e-9, "s")
    return String("avg_reward=") + String(avg) + String(",updates=") + String(updates)


def sm_train_main[C: SMConfigT, TrainSim: TrackingBatchedSim, BenchSim: TrackingBatchedSim](
    names: SMRunNames, sway0: Int, sway1: Int,
) raises:
    """The tracker trainer (`examples/g1/supermimic_train.mojo`'s program) on
    `C.ROBOT`: `TrainSim` is the robot's batched simulator at `C.LANES` lanes,
    `BenchSim` at `SM_TRAIN_BENCH_LANES` (only the device env uses them);
    `sway0` .. `sway1` the joints the synthetic library sways."""
    var args = sm_args()
    var store = sm_opt(args, String("--store"), String(""))
    var iters = Int(sm_opt(args, String("--iters"), String("200")))
    var log_every = Int(sm_opt(args, String("--log"), String("25")))
    var seed_v = Int(sm_opt(args, String("--seed"), String("0")))
    var max_clips = Int(sm_opt(args, String("--max-clips"), String("0")))
    var noise = not sm_flag(args, String("--no-noise"))

    var ckpt_every = Int(sm_opt(args, String("--ckpt-every"), String("0")))
    var bench_every = Int(sm_opt(args, String("--bench-every"), String("0")))
    var bench_clips = Int(sm_opt(args, String("--bench-clips"), String("0")))
    var bench_list_path = sm_opt(args, String("--bench-list"), String(""))
    var resume = sm_opt(args, String("--resume"), String(""))
    var lr_restart = Float64(sm_opt(args, String("--lr-restart"), String("0.3")))
    var lr_restart_decay = Int(sm_opt(args, String("--lr-restart-decay"), String("0")))
    var sampler = sm_opt(args, String("--sampler"), String("ema"))
    if sampler != "ema" and sampler != "count":
        raise Error("--sampler is ema or count, not " + sampler)
    var sampler_seed = sm_opt(args, String("--sampler-seed"), String(""))
    if sampler_seed.byte_length() > 0 and sampler != "count":
        raise Error("--sampler-seed seeds the count estimator: give --sampler count")
    var bench_list = _read_ints(bench_list_path) if bench_list_path.byte_length() > 0 else List[Int]()
    var sched_iters = Int(sm_opt(args, String("--sched-iters"), String("0")))
    var lr_floor = Float64(sm_opt(args, String("--lr-floor"), String("0.03")))
    var lr_end = Int(sm_opt(args, String("--lr-end"), String("0")))
    if lr_floor < 0.0 or lr_floor > 1.0 or lr_end < 0:
        raise Error("--lr-floor is a share of --lr in [0, 1] and --lr-end an iteration")
    var ckpt_keep = sm_flag(args, String("--ckpt-keep"))
    if ckpt_keep and ckpt_every <= 0:
        raise Error("--ckpt-keep keeps the checkpoints of --ckpt-every: give it")
    var bench_live = sm_flag(args, String("--bench-live"))
    # the fast-training options: `--fast` is BlinkMimic's preset (and lr 4e-4), each knob overridable
    var fast = SMFastOpts.blink() if sm_flag(args, String("--fast")) else SMFastOpts.off()
    var lr = Float64(sm_opt(args, String("--lr"), String("0.0004") if sm_flag(args, String("--fast")) else String(C.DEF_LR)))
    fast.pi_ema = Float64(sm_opt(args, String("--pi-ema"), String(fast.pi_ema)))
    fast.wm_batches = Int(sm_opt(args, String("--wm-batches"), String(fast.wm_batches)))
    fast.pi_lr_mult = Float64(sm_opt(args, String("--pi-lr-mult"), String(fast.pi_lr_mult)))
    fast.lr_decay_ret = Float64(sm_opt(args, String("--lr-decay-ret"), String(fast.lr_decay_ret)))
    fast.lr_decay_len = Int(sm_opt(args, String("--lr-decay-len"), String(fast.lr_decay_len)))
    fast.lr_decay_by = Int(sm_opt(args, String("--lr-decay-by"), String(fast.lr_decay_by)))
    fast.action_noise = Float64(sm_opt(args, String("--action-noise"), String(fast.action_noise)))
    if sm_flag(args, String("--ref-skip")):
        fast.ref_skip = True
    if sm_flag(args, String("--no-ref-skip")):
        fast.ref_skip = False
    if sm_flag(args, String("--analytic-term")):
        fast.analytic_term = True
    if sm_flag(args, String("--learned-term")):
        fast.analytic_term = False
    fast.v_max = Float64(sm_opt(args, String("--v-max"), String(fast.v_max)))
    if sm_flag(args, String("--muon")):
        fast.muon = True
    if sm_flag(args, String("--no-muon")):
        fast.muon = False
    fast.muon_wd = Float64(sm_opt(args, String("--muon-wd"), String(fast.muon_wd)))
    fast.wm_mirror = Float64(sm_opt(args, String("--wm-mirror"), String(fast.wm_mirror)))
    var factored = sm_flag(args, String("--factored-critic"))
    var gamma = Float64(sm_opt(args, String("--gamma"), String("0")))   # 0 = the config's (or the factored critic's 0.98)
    var act_clip = Float64(sm_opt(args, String("--act-clip"), String("0")))
    var fail_reset = Float64(sm_opt(args, String("--fail-reset"), String("0")))   # BlinkMimic 2: 0.3
    var clip_div = Float64(sm_opt(args, String("--pi-clip-div"), String("1")))   # 32 = BlinkMimic 2's limits: its loss is not divided by H
    var start_room = Int(sm_opt(args, String("--start-room"), String("0")))      # 32 = BlinkMimic 2's: a whole horizon before the clip's end
    if clip_div <= 0.0 or start_room < 0:
        raise Error("--pi-clip-div is positive, --start-room is 0 or more")
    if start_room > 0 and MODE != 2:
        raise Error("--start-room needs the device env (-D SM_GPU=2)")
    if bench_every > 0 and MODE != 2:
        raise Error("--bench-every needs the device env (-D SM_GPU=2)")

    var lib = sm_library_sized[C.ROBOT](store, max_clips) if store != "" else _synthetic[C.ROBOT](sway0, sway1)
    var mode_s = String("cpu") if MODE == 0 else (String("gpu-nets") if MODE == 1 else String("gpu-all"))
    var run = RunContext(
        project=names.project,
        driver=names.driver,
        slug=String("supermimic-") + mode_s + (String("-paper") if P else (String("-light") if LIGHT else String("-smoke")))
        + names.slug_suffix,
        env=names.env,
        dataset=String("synthetic") if store == "" else store,
        seed=seed_v,
    )
    var logger = run_logger(run, buffer_size=64)
    logger.set_config("algorithm", "SuperMimic")
    logger.set_config("target", String(TARGET))
    logger.set_config("mode", mode_s)
    for k in range(len(names.keys)):      # the robot's own settings, from its main
        logger.set_config(names.keys[k], names.values[k])
    logger.set_config("lanes", String(C.LANES))
    logger.set_config("horizon", String(C.HORIZON))
    logger.set_config("wm_width", String(C.WM_H))
    logger.set_config("wm_batch", String(C.WM_BATCH))
    logger.set_config("pi_batch", String(C.PI_BATCH))
    logger.set_config("lr", String(lr))
    logger.set_config("sched_iters", String(sched_iters if sched_iters > 0 else iters))
    logger.set_config("lr_floor", String(lr_floor))
    logger.set_config("lr_end", String(lr_end) if lr_end > 0 else String("250/320 of sched_iters"))
    logger.set_config("pi_ema", String(fast.pi_ema))
    logger.set_config("wm_batches", String(fast.wm_batches if fast.wm_batches > 0 else C.DEF_WM_BATCHES))
    logger.set_config("pi_lr_mult", String(fast.pi_lr_mult))
    logger.set_config("lr_decay", String(fast.lr_decay_ret) + String(" / ") + String(fast.lr_decay_len) + String(" / by ") + String(fast.lr_decay_by))
    logger.set_config("action_noise", String(fast.action_noise) if fast.action_noise >= 0.0 else String("default"))
    logger.set_config("ref_skip", String(fast.ref_skip))
    logger.set_config("analytic_term", String(fast.analytic_term))
    logger.set_config("v_max", String(fast.v_max))
    logger.set_config("wm_mirror", String(fast.wm_mirror))
    logger.set_config("muon", String(fast.muon) + (String(" wd ") + String(fast.muon_wd) if fast.muon else String("")))
    logger.set_config("wm_drift_milli", String(SM_WM_DRIFT_MILLI))
    logger.set_config("utd", String(C.DEF_UTD))
    logger.set_config("noise", String(noise))
    logger.set_config("library_frames", String(lib.num_frames))
    logger.set_config("library_clips", String(lib.num_clips))
    logger.set_config("bench_every", String(bench_every))
    logger.set_config("sampler", sampler + (String(" seeded from ") + sampler_seed if sampler_seed.byte_length() > 0 else String("")))
    logger.set_config("resume", resume)
    logger.set_config("gamma", String(gamma) if gamma > 0.0 else String("default"))
    logger.set_config("act_clip", String(act_clip) if act_clip > 0.0 else String("off"))
    logger.set_config("fail_reset", String(fail_reset) if fail_reset > 0.0 else String("off"))
    logger.set_config("pi_clip_div", String(clip_div))
    logger.set_config("start_room", String(start_room))
    logger.set_config("policy_ori", String(SM_POLICY_ORI))
    logger.set_config("policy_sym", String(SM_POLICY_SYM))
    logger.set_config("dynamics", String("simulator") if SM_EXACT else String("world model"))
    logger.set_config("factored_critic", String("on (gamma 0.98, gamma_f 0.995, F windows 16)") if factored else String("off"))
    logger.set_config("lr_restart", String(lr_restart) if resume.byte_length() > 0 else String("off"))
    register_run(run, logger)
    var artifacts = sink_for_run(run.id, run.dir)
    var lp = Pointer(to=logger).as_unsafe_any_origin()
    var ckpt = run.checkpoint_path(String("last"))
    print("SuperMimic, mode", MODE, "(" + String(TARGET) + "):", C.LANES, "lanes, H =", C.HORIZON, ", WM batch", C.WM_BATCH, ", policy batch", C.PI_BATCH, ", noise", noise)
    print("  run", run.dir)
    if SM_EXACT:
        if MODE != 2:
            raise Error("-D SM_EXACT=1 needs the device env (-D SM_GPU=2)")
        print("  the simulator moves the imagined state, with its own gradient (SM_EXACT)")
    if SM_POLICY_ORI:
        print("  the policy sees the reference's orientation relative to its own (SM_POLICY_ORI)")
    if SM_POLICY_SYM:
        print("  the policy is left-right symmetric (SM_POLICY_SYM)")
    if fail_reset > 0.0:
        print("  failure-directed resets:", fail_reset, "of the draws")
    if clip_div != 1.0:
        print("  policy gradient limits divided by", clip_div)
    if start_room > 0:
        print("  imagination starts with", start_room, "frames left in their clip")
    var outcome = _train[C, TrainSim, BenchSim](
        lib^, iters, log_every, noise, seed_v, ckpt_every, lp, ckpt, artifacts, run.dir, bench_every, bench_clips, bench_list, resume,
        lr_restart, lr_restart_decay, sampler == "count", sampler_seed, lr, fast,
        sched_iters if sched_iters > 0 else iters, bench_live, factored, gamma,
        lr_floor, lr_end, ckpt_keep, act_clip, fail_reset, clip_div, start_room,
    )
    finish_run(run, logger, artifacts, outcome)
    _ = logger  # lifetime extender for lp
