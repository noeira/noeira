"""`So101TowelBatchedGpuEnv` (`noeira/envs/towel/gpu/`) against
`So101TowelEnv` on the CPU: the same states, actions and resets give the
same observations, rewards and `done`. NVIDIA only.

THE CASE. D0's fold (`tests/physics3d/d0_fold_ref.py`: the SO-101 and a
15x15 towel, the scripted fold; G6a's other towels with `n=`, `m=` and
`side=`, see Run) is run once on the CPU env, one physics
step a policy step, and its state and warm start kept at 16 steps spread
over the fold: the towel at rest, grasped, lifted, folding, folded (0, 400,
..., 4400, and 1051, 2001, 3201, 4401 where the gripper's contacts change).
64 worlds start from them, four per state, each with its own actions (the
fold's targets at its time, normalised, plus 0.2 sin(1.3 w + 0.7 p + j))
for `NPOL` policy steps of `FS` physics steps. The odd worlds start with
`MAXS - RST` steps of their episode already taken, so the time limit ends
their episode after `RST` policy steps: `done` is set for them only, and
`selective_reset_batch` puts them back at the reset state, from which they
go on.

One world per state (16 of the 64, odd and even ones) is replayed on the
CPU env from the same state, warm start, step count and actions (rounded
to the action slab's `DT`, as the device reads them):

  [1] the observation (float64, `obs64_host`) after every policy step and
      right after the reset, against the CPU env's;
  [2] the reward (float64) after every policy step;
  [3] `done` after every policy step, exactly; no chain flag in any world
      (read after every policy step, before the reset clears it); nothing
      non-finite;
  [4] the driver's slabs: the observation slab is the float64 one rounded
      to `DT`;
  [5] not vacuous: the reward of at least 8 of the 16 compared worlds moves
      by 1e-4 over the policy steps, and the 8 reset worlds are compared
      right after their reset.

  [6] (float64) the device lies no farther from the CPU than the CPU
      does from itself when its solver converges further: the same worlds
      on the CPU env at solver tolerance 1e-8 (D0's is 1e-6), against the
      CPU at 1e-6, bound the device's worst obs and reward.

WHY [6]. The device's step is the CPU engine's, but its Newton solve runs
without islands and, by default, from the warm start without comparing it
with the smooth one (`config.mojo`): an answer as good as the CPU's, not
the same one. Both stop at tolerance 1e-6, so where they stop at
different iterates the states differ at the tolerance's level, not
roundoff's. Two device runs agree to ~1e-14 (the float atomics); the CPU
moved by 1e-12 in `qvel` moves by ~1e-12 (it keeps its iteration path), so
neither measures this; the CPU at 1e-8 does.

Bounds (the worst over 16 worlds and 6 policy steps), measured on an RTX
5090 (Dec 2026):
- float64 chain (`-D NOEIRA_TOWEL_F64`), Newton from the warm start (the
  default): obs 5e-6, reward 5e-7 (the converged CPU column's), the reset
  1e-15. Measured: obs 1.3e-6, reward 1.2e-7, the reset 0; the converged
  CPU column 1.0e-5 and 5.0e-7.
- float64 chain with MuJoCo's start (`-D NOEIRA_TOWEL_MUJOCO_START`): obs
  5e-6, reward 5e-8, the reset 1e-15. Measured: obs 1.4e-6 (a `qvel` of
  world 56, start 4400; the other starts <= 3.1e-7; qpos and corners <=
  3.1e-7), reward 6.0e-9, the reset 0.
- float32 chain (the default): obs 1e-2, reward 5e-6, the reset 1e-15
  (the state is float64 on the device and a reset copies it). Measured:
  obs 2.5e-3 (one arm `qvel`, world 32 at its last policy step; every
  other world and step <= 1.1e-5; qpos and corners <= 1.6e-5), reward
  1.1e-6 (two device runs: 3.3e-6 and up to 1.1e-6 apart); from the warm
  start, obs 2.5e-3 and reward 9.4e-7.

Run (CUDA):
  mojo build -I . -D NOEIRA_TOWEL_F64 tests/envs/towel/test_towel_gpu_env.mojo -o t64 && ./t64
  (add -D NOEIRA_TOWEL_MUJOCO_START for MuJoCo's start)
  mojo build -I . tests/envs/towel/test_towel_gpu_env.mojo -o t32 && ./t32 [n=N] [m=M] [side=S]
The towel is D0's (15x15, 0.14 m) unless `n=` (vertices a side), `m=` (the
other side's, n by default) or `side=` (metres) say otherwise: G6a's cases
are n 8, 10, 12, 15, 20, 24, the 12x20 grid and a 0.12 m towel (a towel
past 0.14 m is not grasped by the script: its near corner comes too close
to the base). The bounds above are D0's. On another towel in float64, [1]
and [2] take the larger of D0's bound and the converged CPU column's (the
case's own tolerance-level spread), and [6] holds as on D0; in float32 the
bounds stay D0's. The run prints the largest contact counts the device
reached against the caps the scene got (`tables.towel_caps`).

G6a's cases, measured on an RTX 5090 (Dec 2026), worst obs / reward:
- float64: every case passes; 8x8 1.0e-6 / 5.4e-7, 10x10 1.1e-5 / 1.2e-6,
  12x12 3.1e-7 / 3.7e-8, 20x20 3.1e-7 / 4.1e-8, 24x24 6.8e-7 / 4.7e-8,
  0.12 m 6.7e-6 / 1.7e-6. The 12x20 grid fails [6] at tolerance 1e-6 (one
  world at the grasp, start 1200, a corner's height 1.2e-4 off where the
  CPU's own two answers differ by 4.3e-5: a branch the solve's stopping
  point picks) and passes at `tol=1e-8` (3.1e-7 / 4.0e-9).
- float32: 8x8, 12x12, 20x20 and 12x20 pass D0's bounds. Three do not:
  10x10's reward 3.0e-5 (two device runs differ by 3.5e-5 there), the
  0.12 m towel's reward 7.7e-5 (an arm `qvel` 9.7e-3 off at a contact
  change, start 1051), and 24x24, where one world (start 3600) takes a
  0.33 rad/s wrist velocity jump at its sixth policy step in one device
  run and not the other (float64: 5e-8). Open.

`tol=` sets the solver tolerance of the compared runs (D0's 1e-6 by
default; the converged CPU column is then at tol / 100): a device-CPU
difference that shrinks with the tolerance is the solve stopping at a
different iterate, not a different step.
"""

from std.python import Python
from std.sys import argv
from std.math import sin, abs
from max.gpu.host import DeviceContext

from noeira.nn.constants import DT
from noeira.envs.towel import So101TowelEnv
from noeira.envs.towel.gpu.config import TOWEL_F64, TOWEL_MUJOCO_START
from noeira.envs.towel.gpu.towel_gpu_env import So101TowelBatchedGpuEnv

comptime NW = 64
comptime NG = 16  # worlds compared, one per start
comptime NPOL = 6
comptime FS = 5
comptime RST = 3  # the odd worlds' episode ends after RST policy steps
comptime MAXS = 100
comptime NU = 6
comptime NOBS = 24

comptime OBS_BOUND = 5e-6 if TOWEL_F64 else 1e-2
comptime REW_BOUND = (5e-8 if TOWEL_MUJOCO_START else 5e-7) if TOWEL_F64 else 5e-6
comptime RESET_BOUND = 1e-15


struct DeviceRun(Movable):
    var obs: List[List[Float64]]  # per policy step, [NW * 24]
    var rew: List[List[Float64]]
    var done: List[List[Bool]]
    var obsr: List[Float64]  # right after the reset
    var slab_bad: Int
    var nflag: Int
    var flag_or: List[Int]  # per world, every policy step's flags ORed
    var peaks: List[Int]

    def __init__(out self):
        self.obs = List[List[Float64]]()
        self.rew = List[List[Float64]]()
        self.done = List[List[Bool]]()
        self.obsr = List[Float64]()
        self.slab_bad = 0
        self.nflag = 0
        self.flag_or = List[Int](length=NW, fill=0)
        self.peaks = List[Int]()


def _run_device(
    ctx: DeviceContext, scene: String, arm_q0: List[Float64], states: List[Float64], warms: List[Float64],
    steps0: List[Int], ACT: List[Float64],
) raises -> DeviceRun:
    var r = DeviceRun()
    var env = So101TowelBatchedGpuEnv(ctx, NW, scene, arm_q0, FS, MAXS)
    var octx = Optional(ctx)
    env.reset_batch[NW](octx, 0)
    env.load_states(ctx, states, warms, steps0)
    for p in range(NPOL):
        var a = List[Float64]()
        for k in range(NW * NU):
            a.append(ACT[p * NW * NU + k])
        env.set_actions(ctx, a)
        env.step_batch[NW](octx, 0)
        var o64 = env.obs64_host(ctx)
        var o = env.obs_host(ctx)
        for k in range(NW * NOBS):
            if o[k] != Float64(Scalar[DT](o64[k])):
                r.slab_bad += 1
        r.obs.append(o64^)
        r.rew.append(env.reward64_host(ctx))
        r.done.append(env.done_host(ctx))
        var flp = env.flags(ctx)  # before the reset clears them
        for w in range(NW):
            if flp[w] != 0:
                print("    device flag: policy step", p, "world", w, "flags", flp[w])
            r.flag_or[w] |= flp[w]
        env.selective_reset_batch[NW](octx, 0)
        if p == RST - 1:
            r.obsr = env.obs64_host(ctx)
    for w in range(NW):
        if r.flag_or[w] != 0:
            r.nflag += 1
    r.peaks = env.peaks(ctx)
    return r^


def main() raises:
    var n = 15
    var m = -1
    var side = 0.14
    var tol = 1e-6
    for k in range(1, len(argv())):
        var a = String(argv()[k])
        if a.startswith("tol="):
            tol = Float64(String(a[byte=4 : a.byte_length()]))
        elif a.startswith("n="):
            n = Int(String(a[byte=2 : a.byte_length()]))
        elif a.startswith("m="):
            m = Int(String(a[byte=2 : a.byte_length()]))
        elif a.startswith("side="):
            side = Float64(String(a[byte=5 : a.byte_length()]))
        else:
            raise Error("test_towel_gpu_env: arguments n=N, m=M, side=S, tol=T")
    if m < 0:
        m = n
    print("towel", n, "x", m, "vertices, side", side, "m, solver tolerance", tol)
    var sys = Python.import_module("sys")
    sys.path.insert(0, "tests/physics3d")
    var d0r = Python.import_module("d0_fold_ref")
    var mujoco = Python.import_module("mujoco")
    var scene = String(py=d0r.scene_xml(tol, 100, n=n, side=side, m=m))
    var scene8 = String(py=d0r.scene_xml(tol * 0.01, 100, n=n, side=side, m=m))
    var mm = mujoco.MjModel.from_xml_string(scene)
    var tq = d0r.targets(mm, side=side)
    var ts = tq[0]
    var qs = tq[1]
    var c0 = d0r.ctrl(0.0, ts, qs)
    var arm_q0 = List[Float64]()
    for j in range(NU):
        arm_q0.append(Float64(py=c0[j]))

    # ---- the fold on the CPU env: states and warm starts at the starts
    var uniq: List[Int] = [0, 400, 800, 1051, 1200, 1600, 2000, 2001, 2400, 2800, 3200, 3201, 3600, 4000, 4400, 4401]
    var fold = So101TowelEnv(scene, arm_q0, 1, 1000000)
    var nq = fold.nq
    var nv = fold.nv
    var snw = nq + nv
    var h = fold.h
    var ST0 = List[List[Float64]]()
    var QW0 = List[List[Float64]]()
    var si = 0
    var s = 0
    while si < len(uniq):
        if s == uniq[si]:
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
    print("CPU fold:", s, "steps, states kept at", len(uniq), "starts")

    # ---- the worlds: four per start, their actions, their step counts
    var start_of = List[Int]()
    var states = List[Float64]()
    var warms = List[Float64]()
    var steps0 = List[Int]()
    for w in range(NW):
        var u = (w * len(uniq)) // NW
        start_of.append(uniq[u])
        states.extend(ST0[u].copy())
        warms.extend(QW0[u].copy())
        steps0.append(MAXS - RST if w % 2 == 1 else 0)
    var ACT = List[Float64](length=NPOL * NW * NU, fill=0.0)
    for p in range(NPOL):
        for w in range(NW):
            var c = d0r.ctrl(Float64(start_of[w] + p * FS) * h, ts, qs)
            for j in range(NU):
                var lo = fold.ctrl_lo[j]
                var hi = fold.ctrl_hi[j]
                var a = 2.0 * (Float64(py=c[j]) - lo) / (hi - lo) - 1.0
                a += 0.2 * sin(1.3 * Float64(w) + 0.7 * Float64(p) + Float64(j))
                ACT[(p * NW + w) * NU + j] = Float64(Scalar[DT](a))  # what the device reads

    # ---- the device, twice: two runs differ (the chain's float atomics),
    # and their spread says how much of a device-CPU difference a state's
    # sensitivity alone explains
    var ctx = DeviceContext()
    var R1 = _run_device(ctx, scene, arm_q0, states, warms, steps0, ACT)
    var R2 = _run_device(ctx, scene, arm_q0, states, warms, steps0, ACT)
    ref OBS = R1.obs
    ref REW = R1.rew
    ref DONE = R1.done
    ref OBSR = R1.obsr
    var slab_bad = R1.slab_bad
    var nflag = R1.nflag + R2.nflag

    # ---- the CPU env, one world per start
    var nonfin = 0
    var done_bad = 0
    var nmoved = 0
    var nreset = 0
    var nfail = 0
    var dobs = List[Float64](length=NPOL, fill=0.0)
    var drew = List[Float64](length=NPOL, fill=0.0)
    var dres = 0.0
    var spread_o = 0.0
    var worst_pos = 0.0
    var worst_vel = 0.0
    var sens_o = 0.0
    var sens_r = 0.0
    var spread_r = 0.0
    for g in range(NG):
        var w = (g * NW) // NG + (g % 2)
        var env_c = So101TowelEnv(scene, arm_q0, FS, MAXS)
        for i in range(nq):
            env_c.d.qpos.data[i] = states[w * snw + i]
        for i in range(nv):
            env_c.d.qvel.data[i] = states[w * snw + nq + i]
            env_c.d.qacc_warmstart.data[i] = warms[w * nv + i]
        env_c.steps = steps0[w]
        # the same world on the CPU with the solver converged to 1e-8: how
        # far two converged answers to the same steps lie apart
        var env_p = So101TowelEnv(scene8, arm_q0, FS, MAXS)
        for i in range(nq):
            env_p.d.qpos.data[i] = states[w * snw + i]
        for i in range(nv):
            env_p.d.qvel.data[i] = states[w * snw + nq + i]
            env_p.d.qacc_warmstart.data[i] = warms[w * nv + i]
        env_p.steps = steps0[w]
        var po = 0.0
        var pr = 0.0
        var r_first = 0.0
        var r_last = 0.0
        var trace = String("")
        var wo = 0.0
        var wr = 0.0
        var so = 0.0
        var sr = 0.0
        for p in range(NPOL):
            for q in range(NOBS):
                so = max(so, abs(R1.obs[p][w * NOBS + q] - R2.obs[p][w * NOBS + q]))
            sr = max(sr, abs(R1.rew[p][w] - R2.rew[p][w]))
            var a = List[Float64]()
            for j in range(NU):
                a.append(ACT[(p * NW + w) * NU + j])
            env_c.set_action(a)
            var rd = env_c._advance()
            env_p.set_action(a)
            var rp = env_p._advance()
            var op = env_p.get_obs_list()
            var oc = env_c.get_obs_list()
            for q in range(NOBS):
                po = max(po, abs(Float64(op[q]) - Float64(oc[q])))
            pr = max(pr, abs(rp[0] - rd[0]))
            if rp[1]:
                _ = env_p.reset()
            if env_c.failed():
                nfail += 1
            var o = env_c.get_obs_list()
            var dmax = 0.0
            var qmax = 0
            for q in range(NOBS):
                var x = OBS[p][w * NOBS + q]
                if not (x == x) or abs(x) > 1e30:
                    nonfin += 1
                if q < 6 or q >= 12:
                    worst_pos = max(worst_pos, abs(Float64(o[q]) - x))
                else:
                    worst_vel = max(worst_vel, abs(Float64(o[q]) - x))
                if abs(Float64(o[q]) - x) > dmax:
                    dmax = abs(Float64(o[q]) - x)
                    qmax = q
            trace += String(" | p", p, " obs[", qmax, "] ", dmax, " r ", abs(rd[0] - REW[p][w]))
            dobs[p] = max(dobs[p], dmax)
            wo = max(wo, dmax)
            var rx = REW[p][w]
            if not (rx == rx):
                nonfin += 1
            drew[p] = max(drew[p], abs(rd[0] - rx))
            wr = max(wr, abs(rd[0] - rx))
            if rd[1] != DONE[p][w]:
                done_bad += 1
            if p == 0:
                r_first = rd[0]
            r_last = rd[0]
            if rd[1]:
                _ = env_c.reset()
                var orr = env_c.get_obs_list()
                if p == RST - 1:
                    nreset += 1
                    for q in range(NOBS):
                        dres = max(dres, abs(Float64(orr[q]) - OBSR[w * NOBS + q]))
        if abs(r_last - r_first) > 1e-4:
            nmoved += 1
        sens_o = max(sens_o, po)
        sens_r = max(sens_r, pr)
        spread_o = max(spread_o, so)
        spread_r = max(spread_r, sr)
        print("  world", w, "start", start_of[w], "| last reward CPU", r_last, "device", REW[NPOL - 1][w],
              "| device - CPU: obs", wo, "reward", wr, "| device run 1 - run 2: obs", so, "reward", sr,
              "| CPU at tol 1e-8 - CPU: obs", po, "reward", pr)
        if wo > 1e-8:
            print("    by policy step (obs: 0-5 qpos, 6-11 qvel, 12-23 corners):" + trace)

    var worst_o = 0.0
    var worst_r = 0.0
    for p in range(NPOL):
        print("policy step", p, "| obs max |device - CPU|", dobs[p], "| reward", drew[p])
        worst_o = max(worst_o, dobs[p])
        worst_r = max(worst_r, drew[p])
    print("GATE float64 chain" if TOWEL_F64 else "GATE float32 chain", "| worst obs", worst_o, "(bound", OBS_BOUND,
          ") | worst reward", worst_r, "(bound", REW_BOUND, ") | right after the reset", dres, "(bound", RESET_BOUND,
          ") | reset worlds", nreset, "| done mismatches", done_bad, "| flags", nflag, "| non-finite", nonfin,
          "| CPU failures", nfail, "| DT slab mismatches", slab_bad, "| rewards that moved", nmoved, "of", NG)
    print("SPLIT worst obs over qpos and corners", worst_pos, "| over qvel", worst_vel)
    print("SPREAD two device runs | obs", spread_o, "| reward", spread_r)
    print("CONVERGED the CPU at solver tol", tol * 0.01, "against the CPU at", tol, "| obs", sens_o, "| reward", sens_r)
    ref pk = R1.peaks
    print("PEAKS device (cap) | geom contacts", pk[0], "(", pk[5], ") | self contacts", pk[1], "(", pk[6],
          ") | self pairs", pk[2], "(", pk[7], ") | merged rows", pk[3], "(", pk[8], ") | active contacts", pk[4],
          "(", pk[9], ")")
    var obs_bound = OBS_BOUND
    var rew_bound = REW_BOUND
    comptime if TOWEL_F64:
        if not (n == 15 and m == 15 and side == 0.14 and tol == 1e-6):
            obs_bound = max(OBS_BOUND, sens_o)
            rew_bound = max(REW_BOUND, sens_r)
    print("BOUNDS obs", obs_bound, "| reward", rew_bound)
    var fails = 0
    if worst_o > obs_bound:
        print("FAIL [1] obs")
        fails += 1
    if dres > RESET_BOUND or nreset != NG // 2:
        print("FAIL [1] the reset")
        fails += 1
    if worst_r > rew_bound:
        print("FAIL [2] reward")
        fails += 1
    if done_bad != 0 or nflag != 0 or nonfin != 0 or nfail != 0:
        print("FAIL [3] done, flags, non-finite or a CPU failure")
        fails += 1
    if slab_bad != 0:
        print("FAIL [4] the DT observation slab")
        fails += 1
    comptime if TOWEL_F64:
        if worst_o > sens_o or worst_r > sens_r:
            print("FAIL [6] the device is farther from the CPU than two converged CPU answers are")
            fails += 1
    if nmoved < 8:
        print("FAIL [5] vacuous: too few rewards moved")
        fails += 1
    if fails > 0:
        raise Error(String(fails, " check(s) failed"))
    print("test_towel_gpu_env: ALL PASS")
