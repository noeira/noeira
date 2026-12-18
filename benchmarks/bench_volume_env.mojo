"""World-steps per second of `SoftBlockBatchedGpuEnv` (`noeira/envs/towel/gpu/
volume_env.mojo`, G6e4) through `step_batch`, as a driver steps it. NVIDIA,
a volume build.

Every world runs the scripted pick of `tests/physics3d/so101_block_ref.py`
from the reset: the arm over the block, down, the jaws closing, the lift,
the hold (4.5 s, 225 policy steps of `FS` = 10 physics steps). Each policy
step is followed by `selective_reset_batch`, as a driver's is (the episode
is longer than the run: it resets nobody). The host's write of the action
slab is not timed (a driver writes it on the device); the first policy
step is not timed.

  world-steps/s = worlds * FS * timed policy steps / seconds (physics steps)

printed for the whole pick and by phase (approach, grasp, lift, hold),
with each phase's mean counts a world (volume and rigid contacts, active
contacts, the arm's one-dof rows (`packk`'s `ns`, not the contacts'), Newton iterations and line search evaluations: the
last physics step of each policy step). Built with
`-D NOEIRA_TOWEL_PROFILE`, each phase also prints its wall time by stage
(`volume_chain.vprof_names`, us a physics step for all the worlds); the
syncs that measure it slow the step, so its world-steps/s are not the
chain's (on an idle RTX 5090, 388k against 391k at 4,096 worlds). Another
process on the GPU puts a floor of about 2 ms under every stage: profile
on an idle card. It also prints vck's insides (`volume_chain.vck_prof_names`,
the VCK lines; cycles from the SM's counter). Built with
`-D NOEIRA_TOWEL_NEWTON_TIMERS=1`, each phase prints Newton's phase timers
(the NEWTON_TIMERS lines, `bench_towel_gpu_env`'s).

Run (CUDA; the chain is float32 unless built with `-D NOEIRA_TOWEL_F64`):
  mojo build -I . -D NOEIRA_TOWEL_VOLUME=1 benchmarks/bench_volume_env.mojo -o bench_volume
  ./bench_volume [worlds ...]       # among 256, 1024, 4096 (default: all three)
"""

from std.python import Python
from std.sys import argv
from std.time import perf_counter_ns
from max.gpu.host import DeviceContext

from noeira.envs.towel.gpu.config import TOWEL_GDT, TOWEL_PROFILE
from noeira.envs.towel.gpu.chain import NST
from noeira.envs.towel.gpu.volume_chain import NVPROF, NVCKPROF, vprof_names
from noeira.envs.towel.gpu.volume_contacts import VCTPB
from noeira.envs.towel.gpu.newton import TIMERS, NTM
from noeira.envs.towel.gpu.volume_env import SoftBlockBatchedGpuEnv
from noeira.envs.towel.volume_tasks import LiftBlockTask

comptime FS = 10
comptime NU = 6


def _bench[NW: Int](
    ctx: DeviceContext[], scene: String, arm_q0: List[Float64], acts: List[List[Float64]], h: Float64,
) raises:
    var octx = Optional(ctx)
    var env = SoftBlockBatchedGpuEnv[LiftBlockTask](ctx, NW, scene, arm_q0, FS, 1000000)
    env.reset_batch[NW](octx, 0)
    var P = len(acts)
    # phases by the script's time (`so101_block_ref.targets`): down by 1.2 s,
    # closed by 2.2 s, lifted by 3.2 s, held to the end
    var edges: List[Float64] = [1.2, 2.2, 3.2, 1e9]
    var pnames: List[String] = ["approach", "grasp", "lift", "hold"]
    var pns = List[Int](length=4, fill=0)
    var psteps = List[Int](length=4, fill=0)
    # by phase: counts summed over worlds and policy steps (STAT slots 0, 7, 3, 4, 5, 6)
    var slots: List[Int] = [0, 7, 3, 4, 5, 6]
    var pcnt = List[Float64](length=4 * 6, fill=0.0)
    var pprof = List[Int](length=4 * NVPROF, fill=0)
    var pvck = List[Int](length=4 * NVCKPROF, fill=0)
    var pnt = List[Int](length=4 * NTM, fill=0)
    var ns = 0
    for p in range(P):
        var a = List[Float64](capacity=NW * NU)
        for _w in range(NW):
            a.extend(acts[p].copy())
        env.set_actions(ctx, a)
        ctx.synchronize()
        var pr0 = env.ch.profile()
        var nt0 = env.ch.newton_timers(ctx)
        var t0 = Int(perf_counter_ns())
        env.step_batch[NW](octx, 0)
        env.selective_reset_batch[NW](octx, 0)
        ctx.synchronize()
        var dt = Int(perf_counter_ns()) - t0
        if p == 0:
            continue
        ns += dt
        var t = Float64(p * FS) * h
        var k = 0
        while t >= edges[k]:
            k += 1
        pns[k] += dt
        psteps[k] += 1
        var st = env.ch.stats(ctx)
        for w in range(NW):
            for j in range(6):
                pcnt[k * 6 + j] += Float64(st[w * NST + slots[j]])
        comptime if TIMERS:
            var nt1 = env.ch.newton_timers(ctx)
            for j in range(NTM):
                pnt[k * NTM + j] += nt1[j] - nt0[j]
        comptime if TOWEL_PROFILE:
            var pr1 = env.ch.profile()
            for j in range(NVPROF):
                pprof[k * NVPROF + j] += pr1[j] - pr0[j]
            for j in range(NVCKPROF):
                pvck[k * NVCKPROF + j] += pr1[NVPROF + 1 + j] - pr0[NVPROF + 1 + j]
    var fl = env.flags(ctx)
    var nflag = 0
    for w in range(NW):
        if fl[w] != 0:
            nflag += 1
    var r = env.reward64_host(ctx)
    var line = String(NW) + " worlds | " + String(
        Float64(NW * FS * (P - 1)) / (Float64(ns) * 1e-9)) + " world-steps/s | "
    for k in range(4):
        if psteps[k] > 0:
            line += pnames[k] + " " + String(Float64(NW * FS * psteps[k]) / (Float64(pns[k]) * 1e-9)) + " | "
    print(line + "reward at the end " + String(r[0]) + " | flagged worlds " + String(nflag))
    var cn: List[String] = ["volume contacts", "rigid", "active", "arm rows", "Newton its", "ls evals"]
    var pn = vprof_names()
    for k in range(4):
        if psteps[k] == 0:
            continue
        var cl = String("COUNTS ") + String(NW) + " " + pnames[k] + " | a world:"
        for j in range(6):
            cl += " " + cn[j] + " " + String(pcnt[k * 6 + j] / Float64(NW * psteps[k]))
        print(cl)
        comptime if TIMERS:
            # Newton's phases, a world's block: us of the block's own clock a
            # physics step (blocks share the SMs, so a phase's share, not its
            # wall time); the factor counts a physics step
            var tn: List[String] = ["init", "assemble", "factor", "solve", "linesearch", "update", "total", "factors",
                                    "f_part0", "f_part1", "f_part2", "f_trailing_cols", "f_reloaded",
                                    "a_pattern", "a_zero", "a_mtilde", "a_contacts"]
            var nws = Float64(NW * FS * psteps[k])
            var nl = String("NEWTON_TIMERS ") + String(NW) + " " + pnames[k] + " | us a world-step:"
            for j in range(NTM):
                var v = Float64(pnt[k * NTM + j]) / nws
                nl += " " + tn[j] + " " + String(v / 1000.0 if j != 7 and j != 11 and j != 12 else v)
            print(nl)
        comptime if TOWEL_PROFILE:
            var tot = 0
            for j in range(NVPROF):
                tot += pprof[k * NVPROF + j]
            var nst = Float64(FS * psteps[k])
            var pl = String("PROFILE ") + String(NW) + " " + pnames[k] + " | us a physics step, all worlds: total " + String(
                Float64(tot) / nst / 1000.0) + " |"
            for j in range(NVPROF):
                pl += " " + pn[j] + " " + String(Float64(pprof[k * NVPROF + j]) / nst / 1000.0)
            print(pl)
            # vck inside, a world-step: its convex routine's calls and hits, the
            # cycles a call, each pass's cycles, and the lanes' share of pass 1
            # spent in the convex routine
            var vb = k * NVCKPROF
            var nws = Float64(NW) * nst
            var misses = Float64(pvck[vb])
            var hits = Float64(pvck[vb + 1])
            var c1 = Float64(pvck[vb + 4])
            print("VCK " + String(NW) + " " + pnames[k] + " | a world-step: gjk calls " + String((misses + hits) / nws)
                + " hits " + String(hits / nws) + " | cycles a hit " + String(Float64(pvck[vb + 2]) / max(hits, 1.0))
                + " a miss " + String(Float64(pvck[vb + 3]) / max(misses, 1.0))
                + " | pass 1 " + String(c1 / nws) + " passes 2-4 " + String(Float64(pvck[vb + 5]) / nws)
                + " | lanes busy in gjk in pass 1 " + String(Float64(pvck[vb + 2] + pvck[vb + 3]) / max(c1 * Float64(VCTPB), 1.0)))


def main() raises:
    var sys = Python.import_module("sys")
    sys.path.insert(0, "tests/physics3d")
    var ref_ = Python.import_module("so101_block_ref")
    var d0r = Python.import_module("d0_fold_ref")
    var mujoco = Python.import_module("mujoco")
    var scene = String(py=ref_.scene_xml(1e-6, 100, "elliptic"))
    var mm = mujoco.MjModel.from_xml_string(scene)
    var tq = ref_.targets(mm)
    var h = Float64(py=mm.opt.timestep)
    var P = Int(Float64(py=ref_.T_END) / (h * Float64(FS)) + 0.5)
    var arm_q0 = List[Float64]()
    for a in range(NU):
        arm_q0.append(Float64(py=tq[1][0][a]))
    var acts = List[List[Float64]]()
    for p in range(P):
        var c = d0r.ctrl(Float64(p * FS) * h, tq[0], tq[1])
        var a = List[Float64]()
        for j in range(NU):
            var lo = Float64(py=mm.actuator_ctrlrange[j][0])
            var hi = Float64(py=mm.actuator_ctrlrange[j][1])
            a.append(2.0 * (Float64(py=c[j]) - lo) / (hi - lo) - 1.0)
        acts.append(a^)
    var worlds = List[Int]()
    for i in range(1, len(argv())):
        worlds.append(Int(argv()[i]))
    if len(worlds) == 0:
        worlds = [256, 1024, 4096]
    print("bench_volume_env:", P, "policy steps of", FS, "physics steps | chain", TOWEL_GDT, "| solver tol 1e-6, 100 iters")
    var ctx = DeviceContext()
    for w in worlds:
        if w == 256:
            _bench[256](ctx, scene, arm_q0, acts, h)
        elif w == 1024:
            _bench[1024](ctx, scene, arm_q0, acts, h)
        elif w == 4096:
            _bench[4096](ctx, scene, arm_q0, acts, h)
        else:
            raise Error("bench_volume_env: worlds among 256, 1024, 4096")
