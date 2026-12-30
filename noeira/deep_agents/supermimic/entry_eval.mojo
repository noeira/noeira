"""SuperMimic's Appendix F benchmark of a checkpoint, generic over the robot:
the core of `examples/g1/supermimic_eval.mojo` (its docstring lists the
options). A robot's program is a thin main.

    comptime C = SMEvalC[MyRobot]
    def main() raises:
        sm_eval_main[C, MyBatchedSim[C.LANES]](SMRunNames(project, env, driver))

The build flags read here: `-D SM_PAPER=1`, `-D SM_LIGHT=1`, `-D SM_FAST=1`
(the training example's widths: a checkpoint loads only into its own config).
"""

from std.sys import get_defined_int
from std.time import perf_counter_ns

from max.gpu.host import DeviceContext

from noeira.core.run import RunContext, register_run
from noeira.core.run_session import finish_run, run_logger
from noeira.deep_agents.supermimic.cli import SMRunNames, sm_args, sm_library_sized, sm_opt
from noeira.deep_agents.supermimic.config import SMConfig, SMConfigT
from noeira.deep_agents.supermimic.eval import sm_benchmark_gpu, sm_summarize, sm_term_name
from noeira.deep_agents.supermimic.heads import SM_N_TERMS
from noeira.deep_agents.supermimic.robot import TrackingBatchedSim, TrackingRobot, TrackingSim
from noeira.deep_agents.supermimic.trainer import SuperMimicTrainer
from noeira.io.artifact_sink import sink_for_run
from noeira.io.fileio import write_text_atomic


comptime P = get_defined_int["SM_PAPER", 0]() != 0
comptime LIGHT = get_defined_int["SM_LIGHT", 0]() != 0 and not P
comptime FAST = get_defined_int["SM_FAST", 0]() != 0      # with SM_PAPER: the fast recipe's 1024^3 world model
# the training example's widths (`supermimic_train.mojo`, the same four
# sizes): a checkpoint loads only into its own config
comptime SMEvalC[R: TrackingRobot] = SMConfig[
    "gpu", R,
    (1024 if FAST else 2048) if P else (1024 if LIGHT else 128), 64,
    2048 if P else (1024 if LIGHT else 128), 1024 if P else (512 if LIGHT else 64),
    512 if P else (256 if LIGHT else 64), 256 if P else (128 if LIGHT else 32),
    2048 if P else (1024 if LIGHT else 128), 1024 if P else (512 if LIGHT else 64),
    512 if P else (256 if LIGHT else 64), 256 if P else (128 if LIGHT else 32),
    256 if P else (128 if LIGHT else 64), 128 if P else (64 if LIGHT else 32),
    4096 if P else (1024 if LIGHT else 8), 2048 if P else (1024 if LIGHT else 64),
    4096 if P else (2048 if LIGHT else 16), 32,
]


def sm_eval_main[C: SMConfigT, Sim: TrackingBatchedSim](names: SMRunNames) raises:
    """The benchmark on `C.ROBOT`: `Sim` is its batched simulator at `C.LANES` lanes."""
    comptime Robot = C.ROBOT
    var args = sm_args()
    var ckpt = sm_opt(args, String("--ckpt"), String(""))
    var store = sm_opt(args, String("--store"), String(""))
    var max_clips = Int(sm_opt(args, String("--max-clips"), String("0")))
    if ckpt == "" or store == "":
        raise Error("give --ckpt PATH and --store PATH")
    var run = RunContext(
        project=names.project, driver=names.driver,
        slug=String("supermimic-eval") + names.slug_suffix,
        env=names.env, dataset=store,
    )
    var logger = run_logger(run, buffer_size=64)
    logger.set_config("algorithm", "SuperMimic")
    logger.set_config("protocol", "appendix_f")
    for k in range(len(names.keys)):      # the robot's own settings, from its main
        logger.set_config(names.keys[k], names.values[k])
    logger.set_config("checkpoint", ckpt)
    logger.set_config("lanes", String(C.LANES))
    register_run(run, logger)
    var artifacts = sink_for_run(run.id, run.dir)
    print("SuperMimic benchmark:", ckpt, "| run", run.dir)
    var ctx = DeviceContext()
    var trainer = SuperMimicTrainer[C].for_robot(Robot.SIM.create(), Optional(ctx))
    var paths = List[String]()
    for p in ckpt.split(","):
        paths.append(String(p.strip()))
    var ctr = trainer.load_average(paths)      # one file: that checkpoint
    if len(paths) > 1:
        print("  the mean policy of", len(paths), "checkpoints; the counters are the last one's")
    var save = sm_opt(args, String("--save"), String(""))
    if save != "":
        trainer.save_state(save, ctr[0], ctr[1])
        print("  written to", save)
    print("  checkpoint at iteration", ctr[0], ",", ctr[1], "updates")
    var lib = sm_library_sized[Robot](store, max_clips)
    lib.to_device(ctx)
    lib.release_host_rows()
    var t0 = perf_counter_ns()
    var res = sm_benchmark_gpu[C, Sim](ctx, trainer, lib^, Sim.create(ctx), max_clips)
    var s = sm_summarize(res)
    var secs = Float64(perf_counter_ns() - t0) * 1e-9
    print("\n", s.clips, "clips | failed", s.failed, "(", 100.0 * Float64(s.failed) / Float64(max(s.clips, 1)), "% ) | mean norm return", s.mean_norm_return, "| step-weighted", s.step_weighted_norm_return, "|", secs, "s")
    print("per-step term means (max 0.02 for the body terms, 0.01 for the root terms):")
    for k in range(SM_N_TERMS):
        print("  ", sm_term_name(k), s.terms[k])
    # the 10 worst clips
    var order = List[Int]()
    for i in range(len(res)):
        order.append(i)
    for i in range(min(10, len(order))):
        var best = i
        for j in range(i + 1, len(order)):
            if res[order[j]].norm_return < res[order[best]].norm_return:
                best = j
        var tmp = order[i]
        order[i] = order[best]
        order[best] = tmp
        var r = res[order[i]].copy()
        print("  worst: clip", r.clip, "ret", r.norm_return, "steps", r.steps, "/", r.frames, "FAILED" if r.failed else "")
    # per-clip CSV
    var path = run.eval_dir() + "/benchmark.csv"
    var csv = String("clip,frames,steps,norm_return,failed")
    for k in range(SM_N_TERMS):
        csv += "," + sm_term_name(k)
    csv += "\n"
    for i in range(len(res)):
        csv += String(res[i].clip) + "," + String(res[i].frames) + "," + String(res[i].steps) + "," + String(res[i].norm_return) + "," + ("1" if res[i].failed else "0")
        for k in range(SM_N_TERMS):
            csv += "," + String(res[i].terms[k])
        csv += "\n"
    write_text_atomic(String(path), csv)
    print("  per-clip results:", path)
    logger.log_scalar("eval_return", s.mean_norm_return, ctr[0])
    logger.log_scalar("eval_return_step_weighted", s.step_weighted_norm_return, ctr[0])
    logger.log_scalar("eval_success_rate", 1.0 - Float64(s.failed) / Float64(max(s.clips, 1)), ctr[0])
    logger.log_scalar("eval_episodes", Float64(s.clips), ctr[0])
    for k in range(SM_N_TERMS):
        logger.log_scalar("eval_term_" + sm_term_name(k), s.terms[k], ctr[0])
    finish_run(run, logger, artifacts, String("eval_return=") + String(s.mean_norm_return) + ",failed=" + String(s.failed) + "/" + String(s.clips))
