# +--------------------------------------------------------------------------+ #
# | SuperMimic on our G1 — the benchmark with test-time action refinement (R1)
# +--------------------------------------------------------------------------+ #
"""The Appendix F benchmark with every action refined at test time.

`supermimic_eval.mojo`'s benchmark with each action refined through the world
model (`deep_agents/supermimic/refine.mojo`), for several K in one process.

    pixi run -e apple mojo build -I . -D SM_PAPER=1 examples/g1/supermimic_refine_eval.mojo -o sm_refine
    ./sm_refine --ckpt ft2_final.ckpt --store seed1200.h5 --ks 0,2,5 --eta 0.01 --h 16 --out DIR

Per K: mean normalised return, failed clips, the four tracking errors
(global / local MPJPE, anchor drift, anchor orientation; per-step means per
clip, then over clips), the iterate the lanes executed, the mean gain in
imagined J over the policy's action, and the wall-clock per control step.
`DIR/refine_k<K>.csv` holds the per-clip rows. ⚠ SEED is confidential:
private compute only.

Options
-------
--ckpt PATH      a `SuperMimicTrainer.save_state` checkpoint (the config's widths)
--store PATH     a store, a comma-separated list or a directory of stores
--max-clips N    the first N clips only (0 = all)
--ks LIST        the K values, comma-separated (default 0,2,5)
--eta X          the normalised step (default 0.01)
--h N            the imagined horizon (default 16)
--out DIR        where the per-clip CSVs go (default .)

Build flags: `-D SM_PAPER=1` (the paper's widths), `-D SM_REFINE_LANES=N`
(simulator lanes, default 1200: one SEED-1200 clip per lane).
"""

from std.sys import get_defined_int
from std.time import perf_counter_ns

from max.gpu.host import DeviceContext

from noeira.deep_agents.supermimic.cli import sm_args, sm_library_grown, sm_opt
from noeira.deep_agents.supermimic.entry_eval import SMEvalC
from noeira.deep_agents.supermimic.env_gpu import SMReplayGpuOf
from noeira.deep_agents.supermimic.eval import sm_benchmark_env
from noeira.deep_agents.supermimic.refine import SM_N_ERR, SMRefiner, sm_refined_benchmark_run
from noeira.deep_agents.supermimic.robot import G1MjlabBatchedSim, G1MjlabRobot
from noeira.deep_agents.supermimic.trainer import SuperMimicTrainer
from noeira.io.fileio import write_text_atomic


comptime LANES = get_defined_int["SM_REFINE_LANES", 1200]()
comptime Robot = G1MjlabRobot
comptime C = SMEvalC[Robot]
comptime BS = G1MjlabBatchedSim[LANES]


def main() raises:
    var args = sm_args()
    var ckpt = sm_opt(args, String("--ckpt"), String(""))
    var store = sm_opt(args, String("--store"), String(""))
    var max_clips = Int(sm_opt(args, String("--max-clips"), String("0")))
    var ks_s = sm_opt(args, String("--ks"), String("0,2,5"))
    var eta = Float64(sm_opt(args, String("--eta"), String("0.01")))
    var h = Int(sm_opt(args, String("--h"), String("16")))
    var out = sm_opt(args, String("--out"), String("."))
    if ckpt == "" or store == "":
        raise Error("give --ckpt PATH and --store PATH")
    var ks = List[Int]()
    for p in ks_s.split(","):
        ks.append(Int(String(p)))
    var ctx = DeviceContext()
    var trainer = SuperMimicTrainer[C].for_robot(Robot.SIM.create(), Optional(ctx))
    var ctr = trainer.load_state(ckpt)
    print("refined benchmark:", ckpt, "| iteration", ctr[0], "| lanes", LANES, "| H", h, "| eta", eta, "| ref skip", trainer.ref_skip)
    var lib = sm_library_grown[Robot](store, max_clips)
    var n_clips = lib.num_clips if max_clips <= 0 else min(max_clips, lib.num_clips)
    var env = sm_benchmark_env[Robot, BS](ctx, lib^, BS.create(ctx))
    var rb = SMReplayGpuOf[Robot](ctx, LANES, 4)
    var table = String("K | return | failed | global mm | local mm | root mm | ori mrad | global end mm | s/step | picked | dJ\n")
    for ki in range(len(ks)):
        var k = ks[ki]
        var ref_ = SMRefiner[C, LANES](ctx, k, eta, h)
        var t0 = perf_counter_ns()
        var r = sm_refined_benchmark_run[C, BS](ctx, trainer, env, rb, ref_, n_clips)
        var res = r[0].copy()
        var n = len(res)
        var failed = 0
        var mret = 0.0
        var me = List[Float64](length=SM_N_ERR, fill=0.0)
        var mee = 0.0
        var csv = String("clip,frames,steps,norm_return,failed,global_m,local_m,root_m,ori_rad,global_end_m\n")
        for i in range(n):
            failed += 1 if res[i].failed else 0
            mret += res[i].norm_return
            for e in range(SM_N_ERR):
                me[e] += res[i].err[e]
            mee += res[i].err_end[0]
            csv += String(res[i].clip) + "," + String(res[i].frames) + "," + String(res[i].steps) + "," + String(res[i].norm_return) + "," + ("1" if res[i].failed else "0")
            for e in range(SM_N_ERR):
                csv += "," + String(res[i].err[e])
            csv += "," + String(res[i].err_end[0]) + "\n"
        write_text_atomic(out + "/refine_k" + String(k) + ".csv", csv)
        var dn = Float64(max(n, 1))
        var picked = String("")
        for i in range(len(ref_.picked)):
            picked += ("/" if i > 0 else "") + String(ref_.picked[i])
        var dj = ref_.gain_sum / Float64(max(ref_.lane_steps, 1))
        var line = (
            String(k) + " | " + String(mret / dn) + " | " + String(failed) + " | " + String(1000.0 * me[0] / dn) + " | "
            + String(1000.0 * me[1] / dn) + " | " + String(1000.0 * me[2] / dn) + " | " + String(1000.0 * me[3] / dn) + " | "
            + String(1000.0 * mee / dn) + " | " + String(r[1]) + " | " + picked + " | " + String(dj) + "\n"
        )
        table += line
        print("\nK =", k, "done in", Float64(perf_counter_ns() - t0) * 1e-9, "s, refinement", ref_.secs, "s over", ref_.calls, "steps")
        print(table)
    write_text_atomic(out + "/refine_summary.txt", table)
    print(table)
