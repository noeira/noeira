"""World-steps per second of `So101TowelBatchedGpuEnv` (`noeira/envs/towel/gpu/`)
through `step_batch`, as a driver steps it. NVIDIA only.

Every world starts from one state of D0's fold (`tests/physics3d/d0_fold_ref.py`,
run on the CPU env up to it): the towel at rest (step 151), held up by the
gripper (2124), folding (3500). One policy step is `fs` physics steps (5 by
default) at the fold's targets for that time, 100 physics steps timed; every policy step is followed by
`selective_reset_batch`, as a driver's is (it resets nobody here: the
episode is longer than the run). The first policy step is not timed, nor
the host's write of the action slab before each (a driver writes it on the
device).

  world-steps/s = worlds * FS * timed policy steps / seconds (physics steps)

Run (CUDA; the chain is float32 unless built with `-D NOEIRA_TOWEL_F64`):
  mojo build -I . benchmarks/bench_towel_gpu_env.mojo -o bench_towel && ./bench_towel [fs=N] [n=N] [m=M] [side=S] [radius=R] [worlds ...]
Worlds among 256, 1024, 2048, 4096 (default: the last three); `fs=1` follows
the fold's targets every physics step. The towel is D0's (15x15, 0.14 m,
radius 2 mm) unless `n=`, `m=`, `side=` or `radius=` say otherwise
(`d0_fold_ref.scene_xml`); the states are then the fold's at the same steps
on that towel. `second=N2,S2` lays a second towel of N2 x N2 vertices and
S2 metres on the first (`scene_xml(second=)`, G6e3b).
Built with `-D NOEIRA_TOWEL_PROFILE`, each start also prints the timed
steps' wall time by kernel (ms a physics step); the syncs that measure it
slow the step, so its world-steps/s are not the chain's.
"""

from std.python import Python
from std.sys import argv
from std.time import perf_counter_ns
from max.gpu.host import DeviceContext

from noeira.envs.towel import So101TowelEnv
from noeira.envs.towel.gpu.config import TOWEL_GDT, TOWEL_PROFILE
from noeira.envs.towel.gpu.towel_gpu_env import So101TowelBatchedGpuEnv, prof_names, NPROF
from noeira.envs.towel.gpu.newton import TIMERS, NTM

comptime NPHYS = 100  # timed physics steps per state
comptime NU = 6


def _bench[NW: Int](
    ctx: DeviceContext[], scene: String, arm_q0: List[Float64], names: List[String], starts: List[Int],
    ST0: List[List[Float64]], QW0: List[List[Float64]], ctrl: List[List[Float64]], lo: List[Float64],
    hi: List[Float64], nq: Int, nv: Int, h: Float64, FS: Int,
) raises:
    """Every start at NW worlds."""
    var NPOL = 1 + NPHYS // FS
    var octx = Optional(ctx)
    var env = So101TowelBatchedGpuEnv(ctx, NW, scene, arm_q0, FS, 1000000)
    for k in range(len(starts)):
        var states = List[Float64](capacity=NW * (nq + nv))
        var warms = List[Float64](capacity=NW * nv)
        var steps0 = List[Int](length=NW, fill=0)
        for _w in range(NW):
            states.extend(ST0[k].copy())
            warms.extend(QW0[k].copy())
        env.load_states(ctx, states, warms, steps0)
        env.clear_peaks(ctx)
        var ns = 0
        var pr0 = List[Int]()
        var nt0 = List[Int]()
        var its = 0
        var lse = 0
        for p in range(NPOL):
            var a = List[Float64](capacity=NW * NU)
            for _w in range(NW):
                for j in range(NU):
                    a.append(2.0 * (ctrl[k * NPOL + p][j] - lo[j]) / (hi[j] - lo[j]) - 1.0)
            env.set_actions(ctx, a)  # synchronizes; the host copy is not timed
            var t0 = Int(perf_counter_ns())
            env.step_batch[NW](octx, 0)
            env.selective_reset_batch[NW](octx, 0)
            ctx.synchronize()
            if p > 0:
                ns += Int(perf_counter_ns()) - t0
                var tq = env.newton_timers(ctx)
                its += tq[NTM]
                lse += tq[NTM + 1]
            else:
                pr0 = env.profile()
                nt0 = env.newton_timers(ctx)
        var fl = env.flags(ctx)
        var nflag = 0
        for w in range(NW):
            if fl[w] != 0:
                nflag += 1
        var ws = Float64(NW * FS * (NPOL - 1)) / (Float64(ns) / 1e9)
        print("BENCH", TOWEL_GDT, "| towel nv", nv, "| frame_skip", FS, "| worlds", NW, "|", names[k], "(" + String(starts[k]) + ")", "|",
              Int(ws), "world-steps/s |", ws * h, "x real time | worlds with a flag", nflag)
        var pk = env.peaks(ctx)
        print("PEAKS", names[k], "| active contacts", pk[4], "| the solve's pattern in tiles", pk[5], "( cap", pk[11], ")")
        # the last solve of each policy step: its iterations and line search, a world
        print("NEWTON", names[k], "| last solve of a policy step: iterations", Float64(its) / Float64(NW * (NPOL - 1)),
              "line search evaluations", Float64(lse) / Float64(NW * (NPOL - 1)))
        comptime if TIMERS:
            var nt1 = env.newton_timers(ctx)
            var tn: List[String] = ["init", "assemble", "factor", "solve", "linesearch", "update", "total", "factors",
                                    "f_part0", "f_part1", "f_part2", "f_trailing_cols", "f_reloaded",
                                    "a_pattern", "a_zero", "a_mtilde", "a_contacts"]
            var nst = Float64(NW * FS * (NPOL - 1))
            var line = String("NEWTON_TIMERS ") + names[k] + " | us a world-step:"
            for j in range(NTM):
                var v = Float64(nt1[j] - nt0[j]) / nst
                line += " " + tn[j] + " " + String(v / 1000.0 if j != 7 and j != 11 and j != 12 else v)
            print(line)
        comptime if TOWEL_PROFILE:
            var pr = env.profile()
            var nst = pr[NPROF] - pr0[NPROF]
            var pn = prof_names()
            var line = String("PROFILE ") + names[k] + " | worlds " + String(NW) + " | ms a physics step:"
            var tot = 0.0
            for j in range(NPROF):
                var ms = Float64(pr[j] - pr0[j]) / 1e6 / Float64(nst)
                tot += ms
                line += " " + pn[j] + " " + String(ms)
            print(line, "| total", tot)


def main() raises:
    var worlds = List[Int]()
    var FS = 5
    var n = 15
    var m = -1
    var side = 0.14
    var radius = 0.002
    var second = String("")
    for k in range(1, len(argv())):
        var a = String(argv()[k])
        if a.startswith("fs="):
            FS = Int(String(a[byte=3 : a.byte_length()]))
        elif a.startswith("n="):
            n = Int(String(a[byte=2 : a.byte_length()]))
        elif a.startswith("m="):
            m = Int(String(a[byte=2 : a.byte_length()]))
        elif a.startswith("side="):
            side = Float64(String(a[byte=5 : a.byte_length()]))
        elif a.startswith("radius="):
            radius = Float64(String(a[byte=7 : a.byte_length()]))
        elif a.startswith("second="):
            second = String(a[byte=7 : a.byte_length()]).replace(",", " ")
        else:
            worlds.append(Int(a))
    if m < 0:
        m = n
    if FS < 1 or FS > NPHYS:
        raise Error("bench_towel_gpu_env: fs between 1 and 100")
    var NPOL = 1 + NPHYS // FS
    if len(worlds) == 0:
        worlds = [1024, 2048, 4096]
    var sys = Python.import_module("sys")
    sys.path.insert(0, "tests/physics3d")
    var d0r = Python.import_module("d0_fold_ref")
    var mujoco = Python.import_module("mujoco")
    var scene: String
    if second.byte_length() > 0:
        scene = String(py=d0r.scene_xml(1e-6, 100, n=n, side=side, m=m, radius=radius, second=second))
    else:
        scene = String(py=d0r.scene_xml(1e-6, 100, n=n, side=side, m=m, radius=radius))
    var mm = mujoco.MjModel.from_xml_string(scene)
    var tq = d0r.targets(mm, side=side)
    var ts = tq[0]
    var qs = tq[1]
    var c0 = d0r.ctrl(0.0, ts, qs)
    var arm_q0 = List[Float64]()
    for j in range(NU):
        arm_q0.append(Float64(py=c0[j]))

    var names: List[String] = ["rest", "held", "folding"]
    var starts: List[Int] = [151, 2124, 3500]
    var fold = So101TowelEnv(scene, arm_q0, 1, 1000000)
    var nq = fold.nq
    var nv = fold.nv
    var h = fold.h
    var ST0 = List[List[Float64]]()
    var QW0 = List[List[Float64]]()
    var si = 0
    var s = 0
    while si < len(starts):
        if s == starts[si]:
            var st = List[Float64]()
            for i in range(nq):
                st.append(Float64(fold.d.qpos.data[i]))
            for i in range(nv):
                st.append(Float64(fold.d.qvel.data[i]))
            var qw = List[Float64]()
            for i in range(nv):
                qw.append(Float64(fold.d.qacc_warmstart.data[i]))
            ST0.append(st^)
            QW0.append(qw^)
            si += 1
            continue
        var c = d0r.ctrl(Float64(s) * h, ts, qs)
        for j in range(NU):
            fold.ctrl[j] = Float64(py=c[j])
        fold._physics_step()
        s += 1

    var ctrl = List[List[Float64]]()  # [start * NPOL + p][j]: the fold's targets at the policy step
    for k in range(len(starts)):
        for p in range(NPOL):
            var c = d0r.ctrl(Float64(starts[k] + p * FS) * h, ts, qs)
            var cl = List[Float64]()
            for j in range(NU):
                cl.append(Float64(py=c[j]))
            ctrl.append(cl^)
    var ctx = DeviceContext()
    for nw in worlds:
        if nw == 256:
            _bench[256](ctx, scene, arm_q0, names, starts, ST0, QW0, ctrl, fold.ctrl_lo, fold.ctrl_hi, nq, nv, h, FS)
        elif nw == 1024:
            _bench[1024](ctx, scene, arm_q0, names, starts, ST0, QW0, ctrl, fold.ctrl_lo, fold.ctrl_hi, nq, nv, h, FS)
        elif nw == 2048:
            _bench[2048](ctx, scene, arm_q0, names, starts, ST0, QW0, ctrl, fold.ctrl_lo, fold.ctrl_hi, nq, nv, h, FS)
        elif nw == 4096:
            _bench[4096](ctx, scene, arm_q0, names, starts, ST0, QW0, ctrl, fold.ctrl_lo, fold.ctrl_hi, nq, nv, h, FS)
        else:
            raise Error("bench_towel_gpu_env: worlds among 256, 1024, 2048, 4096 (step_batch's BATCH is compile-time)")
