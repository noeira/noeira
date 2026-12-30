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

  [6] (float64) the device lies no farther from the CPU than `SPREAD_K`
      (10) times the CPU does from itself when its solver converges
      further: the same worlds on the CPU env at solver tolerance 1e-8
      (D0's is 1e-6), against the CPU at 1e-6, bound the device's worst
      obs and reward;
  [6b] (float64) the device-CPU gap is the solver's, not the step's: the
      device and the CPU run again with the solver at `tolb` (tol * 1e-6
      by default, 1e-14 at the least; `tolb=`), and in each compared world the gap there is
      `TIGHT_K` (5) times smaller than at tol, or under 1e-9, or within
      `SPREAD_K` times the CPU's own spread at `tolb` (the CPU at tolb / 100
      against tolb, and `NKICK` CPU copies whose first state is moved by
      round-off: 4.2's merging of a cloth's equal contacts picks one by the
      last bits, and no tolerance takes that out).

WHY [6]. The device's step is the CPU engine's, but its Newton solve runs
without islands and, by default, from the warm start without comparing it
with the smooth one (`config.mojo`): an answer as good as the CPU's, not
the same one. Both stop at tolerance 1e-6, so where they stop at
different iterates the states differ at the tolerance's level, not
roundoff's. Two device runs agree to ~1e-14 (the float atomics); the CPU
moved by 1e-12 in `qvel` moves by ~1e-12 (it keeps its iteration path), so
neither measures this; the CPU at 1e-8 does.

[6] is only an order of magnitude: the device's own iteration path lands
1.15 to 5.3 times the CPU's spread from it (the Panda's reward at 1e-10
the most), and a contact at its activation threshold puts a kink in the
solver's cost that Newton crawls to, each tolerance stopping at another
point. A 1e-6 step in tolerance (1e-2 may stop at the same iterate, and
1e-4 did on 28 Dec 2026, for one to three worlds of three scenes)
separates the solver from the step: where the device's step is the CPU's,
the gap shrinks with the tolerance (D0: obs 3.7e-7 at 1e-6, 2.6e-8 at
1e-10; the 12x20 grid's 3.1e-7 at 1e-8, 4.9e-10 at 1e-12); where it is not,
it stays. `mutate=X` checks this: the device's towel stiffer by 1 + X,
the CPU's not. At X = 1e-6, [1] to [6] pass and [6b] fails 2 worlds (a
gap of 5e-9 that stays 2.1 times where the CPU's spread is 3e-10); at
1e-5 it fails 9; at 1e-7 it passes, [6b]'s limit (Dec 2026).

Bounds (the worst over 16 worlds and 6 policy steps), measured on an RTX
5090 (Dec 2026):
- float64 chain (`-D NOEIRA_TOWEL_F64`), Newton from the warm start: obs 5e-6, reward 5e-7 (the converged CPU column's), the reset
  1e-15. Measured: obs 1.3e-6, reward 1.2e-7, the reset 0; the converged
  CPU column 1.0e-5 and 5.0e-7.
- float32 chain (the default): obs 1e-2, reward the larger of 5e-6 and
  `SPREAD_K` times the larger of two spreads: the largest reward gap
  between two device runs, and the converged CPU column's; the reset 1e-15
  (the state is float64 on the device and a reset copies it). Two runs
  differ by the float atomics' order in float32 sums, and the fold's
  contacts amplify it as they amplify float32 against the CPU's float64.
  A fixed 5e-6 fails correct code: since the ulp-level move of the scene's
  parse (77ffb80b0), D0's world 53 lies 1.5e-5 from the CPU, and its two
  runs 5.6e-6 apart. That spread is itself a sample, from 1.7e-7 to
  1.9e-5 over D0's runs; with two towels it reaches 1.1e-3. So this [2]
  sees a towel 1 % stiffer (1.2e-4 against a bound of 9.7e-6 when the runs
  agree) but not always, and not 0.1 % (1.0e-5). The fine check is
  float64's [6b]. Earlier,
  obs 2.5e-3 (one arm `qvel`, world 32 at its last policy step; every
  other world and step <= 1.1e-5; qpos and corners <= 1.6e-5), reward
  1.1e-6 (two device runs: 3.3e-6 and up to 1.1e-6 apart); from the warm
  start, obs 2.5e-3 and reward 9.4e-7.

Run (CUDA):
  mojo build -I . -D NOEIRA_TOWEL_F64 tests/envs/towel/test_towel_gpu_env.mojo -o t64 && ./t64
  mojo build -I . tests/envs/towel/test_towel_gpu_env.mojo -o t32 && ./t32 [n=N] [m=M] [side=S] [radius=R] [params]
The towel is D0's (15x15, 0.14 m, radius 2 mm) unless `n=` (vertices a
side), `m=` (the other side's, n by default), `side=` (metres) or `radius=`
(the flex's, metres; G6c's 32x32 and 40x40 take 1.2 mm, see
`d0_fold_ref.scene_xml`) say otherwise: G6a's cases
are n 8, 10, 12, 15, 20, 24, the 12x20 grid and a 0.12 m towel (a towel
past 0.14 m is not grasped by the script: its near corner comes too close
to the base). The bounds above are D0's. On another towel in float64, [1]
and [2] take the larger of D0's bound and `SPREAD_K` times the converged
CPU column's (the case's own tolerance-level spread; D0 too since
28 Dec 2026, its obs 1.5e-5 where that spread is 6.0e-5), and [6] and [6b]
hold as on D0; in float32 the
bounds are D0's rule (the reward's from the case's own two device runs). The run prints the largest contact counts the device
reached against the caps the scene got (`tables.towel_caps`,
`tables.towel_tile_cap`).

G6a's cases, measured on an RTX 5090 (Dec 2026), worst obs / reward:
- float64: every case passes; 8x8 1.0e-6 / 5.4e-7, 10x10 1.1e-5 / 1.2e-6,
  12x12 3.1e-7 / 3.7e-8, 20x20 3.1e-7 / 4.1e-8, 24x24 6.8e-7 / 4.7e-8,
  0.12 m 6.7e-6 / 1.7e-6. The 12x20 grid failed [6] (then 1x the spread) at tolerance 1e-6 (one
  world at the grasp, start 1200, a corner's height 1.2e-4 off where the
  CPU's own two answers differ by 4.3e-5: a branch the solve's stopping
  point picks) and passes at `tol=1e-8` (3.1e-7 / 4.0e-9).
  On 10 Dec 2026 (f25ff3274, an RTX 5090) 20x20 failed [1], [2] and [6] at
  tolerance 1e-6: one world of the folded towel (start 4400) leaves the
  CPU's branch at its fifth policy step (obs 3.6e-4, reward 1.9e-5, the same
  on two device runs), while the two engines at 1e-10 are 2.6e-8 apart
  there and no world fails [6b]. It passes at `tol=1e-8` with the values
  above (3.1e-7 / 6.5e-9). Which change since 7 Dec moved the 1e-6 iterate
  was not searched for; D0, 8x8, the two-towel cases and the Panda gave
  their earlier values to the printed digits on the same run.
- float32: 8x8, 12x12, 20x20 and 12x20 pass D0's bounds. Three do not:
  10x10's reward 3.0e-5 (two device runs differ by 3.5e-5 there), the
  0.12 m towel's reward 7.7e-5 (an arm `qvel` 9.7e-3 off at a contact
  change, start 1051), and 24x24, where one world (start 3600) takes a
  0.33 rad/s wrist velocity jump at its sixth policy step in one device
  run and not the other (float64: 5e-8). Open.

ANOTHER ROBOT (G6d, `robot=panda`): the Panda of
`tests/physics3d/panda_fold_ref.py` (7 arm joints and 2 fingers on position
servos, its collision meshes, D0's towel at x = 0.5 m) on the same
timeline, built for its sizes:
  mojo build -I . -D NOEIRA_TOWEL_F64 -D NOEIRA_TOWEL_NB=17 -D NOEIRA_TOWEL_NA=9 \
      -D NOEIRA_TOWEL_NU=9 -D NOEIRA_TOWEL_RNG=12 tests/envs/towel/test_towel_gpu_env.mojo -o t64p
  ./t64p robot=panda
(a build for the wrong robot raises at the env's construction, naming the
`-D` values the scene needs). Its bounds are as on another towel. The CPU
engine follows MuJoCo over the Panda's whole fold within MuJoCo's own
spread (velocities 2.3e-8 against 3.4e-7, the same contact count every
step; measured on the laptop, Dec 2026), so the CPU column is a sound
reference there too. Its fold is chaotic at tolerance 1e-6 (the CPU at
1e-8 lies 2.3e-4 from the CPU at 1e-6; a towel vertex within 1e-7 m of the
desk's contact threshold gets its contact one step apart on the two):
run it at `tol=1e-10`, where it passes (obs 6.0e-8, reward 7.7e-8; at
`tolb` 1e-14, 3.6e-10 and 1.2e-10; pinned, `pin=0,0,1,1`, 7.1e-8 and
1.4e-8; an RTX 5090, Dec 2026).

The actions' wobble is 0.02 there, not 0.2 (`amp=` sets it): it is in
normalised units, and the Panda's joint ranges are about three times the
SO-101's on an arm twice as long. At 0.2 the shoulder swings 0.58 rad,
the hand some 30 cm, and its collision meshes reach the towel, which
neither engine builds (on an RTX 5090, Dec 2026: the CPU raised in 7 of
the 16 compared worlds and the device flagged 66 times).

PINNED VERTICES (G6e, `pin=i0,j0,i1,j1`): the towel's grid vertices in that
range are pinned to the world (`<pin gridrange="i0 j0 i1 j1"/>`, the
references' `scene_xml(pin=)`): they have no dofs and stay on their rest
place; the chain maps its dofs to the free vertices (`tables.FVSl`), and a
pair or a contact side with a pinned vertex couples nothing to it. With
D0's SO-101, `pin=13,0,14,1` pins the far corner; with the Panda
(`robot=panda pin=0,0,1,1`) a side corner, which the carry then drags. A
pinned vertex touching a plane is not built (the CPU raises, the device
flags it). Bounds as on another towel.

The Panda's is the pin case that moves. On D0's SO-101 any pin (the far
corner, a side corner, one vertex) stops the pinch, in MuJoCo as in this
engine (the CPU env's fold lies 1e-6 m from MuJoCo's; no vertex rises
past 15 mm): the open jaw touches the corner with 2 contacts, not 12, and
closing presses it down. The towel then barely moves, and [5] reports the
comparison as vacuous (7 of 16 rewards moved at `13,0,14,1`; 8 or 9 at
the others). `g6_host_check pinfold` measures it.

TASKS (G6e, `towel_tasks.mojo`): the envs observe the task's keypoints and
reward the task's reward; both envs call the same task functions. D0's
fold (`FoldTask`) by default; `-D NOEIRA_TOWEL_TEST_TASK=1` builds the test
for `LiftCornerTask` (the near corner 5 cm up, the far half in place),
compared the same way on the same fold's states. Its bounds are as on
another towel.

`tol=` sets the solver tolerance of the compared runs (D0's 1e-6 by
default; the converged CPU column is then at tol / 100): a device-CPU
difference that shrinks with the tolerance is the solve stopping at a
different iterate, not a different step.

SEVERAL TOWELS (G6e3b, `second=N2,S2`): a second towel of N2 x N2
vertices and S2 metres lies on the first (`d0_fold_ref.scene_xml(second=)`,
0.5 mm above it, the same material); the chain runs the two as one shell
of two pieces (`tables._merged_shell`), its self kernel finding their
pairs, and the CPU engine's own pair (`FlexWorld._shell_pair_contacts`)
is the reference. The task reads the first towel. Bounds as on another
towel. `second=N2,S2,b` gives the second towel another material (every
contact and elastic value, its radius, damping and mass:
`d0_fold_ref.SECOND_MATERIALS`), `,c` the same at contact priority 1; with
`params` the factors act on both towels, each about its own centre. Not
with `mutate=` or the Panda. Measured on an RTX 5090 (Dec 2026), float64:
- `n=10 second=7,0.08`: obs 2.3e-5, reward 6.3e-7 (the converged CPU
  column 3.8e-5 / 2.2e-7); at `tolb` 2.6e-8 / 6.0e-11, no [6b] world;
  at `tol=1e-8` 6.2e-6 / 5.5e-8, at its `tolb` 1.7e-10. Peaks: 414 self
  and pair contacts (cap 1192), 520 rows (1788), 91 Hessian tiles (all
  120: two towels in contact fill the factor between them).
- `second=9,0.08` (on D0's 15x15): obs 5.5e-5, reward 2.9e-5 (the column
  1.9e-4 / 3.3e-5); at `tolb` 2.6e-8 / 1.5e-9, no [6b] world. Peaks 1664
  self and pair contacts (2448), 1895 rows (3672), 245 tiles (435); 159 s
  against D0's 35 (the factor's fill).
In float32 the pair passes [1] and [3] to [5]; [2] fails as D0's does,
by more (6.9e-5 at 10x10 + 7x7, D0's 1.5e-5).
Two materials (Dec 2026, float64, `n=10`):
- `second=7,0.08,b`: obs 5.1e-7, reward 1.5e-7; at `tolb` 2.6e-8 / 1.9e-10,
  no [6b] world. `,c`: obs 2.5e-6, reward 9.8e-7 (within `SPREAD_K` times
  the column); at `tolb` 2.6e-8 / 1.9e-10, no [6b] world. A device that
  gives the second towel the first's material (its damping, friction,
  radius and contact values) fails [1], [2], [6] and [6b] in all 16
  worlds (obs 4.1e-3, reward 1.3e-3).
- `second=7,0.08,b params`: at `tol=1e-8` every check passes (obs 6.5e-8,
  reward 7.6e-9, [7] 11 of 12). At D0's 1e-6 one world (40, set 2, start
  3200) lands 20 times the CPU's spread from it (reward 1.9e-4, its column
  9.3e-6) and fails [2] and [6]; at `tolb` its gap is 9e-10, the solver's
  kink, not the step, and no world fails [6b].
- In float32 `second=7,0.08,b` passes (obs 2.5e-3, reward 5.9e-5).

PER-WORLD PARAMETERS (G6b, `params`): every world gets one of `NK` sets of
`TowelParams` factors (`_factors`; set 0 is the scene's; the others vary
all six values, size included), set (w / 4) mod NK, so the 16 compared
worlds cycle through the sets over the starts. Each set's fold is run on
the CPU env built with its values (`d0_fold_ref.scene_xml(...,
factors=)`, its script `targets(side=side * size)`), and a world starts
from its set's fold's state and acts by its set's script. After
`load_states` the odd worlds are given the next set, which they must take
at their reset (policy step RST - 1) and not before: from then on its
size, its corners and its fold line are the next set's. Each compared
world runs on the CPU env with its set's values, and on the next set's
from its reset on. [1] to [6b] as above (in float64 the bounds are the larger of
D0's and `SPREAD_K` times the converged CPU column's, as on G6a's other towels), plus:

  [7] the parameters took effect: after the run every world's parameter
      slots (`params_host`) are exactly its expected set's (the odd
      worlds' next set, the even worlds' first); and not vacuous: of the
      12 compared worlds whose first set is not the scene's, at least 6 lie
      10 times closer to the CPU env with their own values than the CPU env
      with the scene's lies from it (a device that ignored the parameters
      would sit at that distance).
"""

from std.python import Python, PythonObject
from std.sys import argv
from std.math import sin, abs
from max.gpu.host import DeviceContext

from noeira.nn.constants import DT
from std.sys import get_defined_int
from noeira.envs.towel import TowelEnv, TowelTask, FoldTask, LiftCornerTask
from noeira.envs.towel.gpu.config import TOWEL_F64, TOWEL_NU
from noeira.envs.towel.gpu.towel_gpu_env import So101TowelBatchedGpuEnv
from noeira.envs.towel.gpu.params import TowelParams, NPW, pack_params

comptime NW = 64
comptime NG = 16  # worlds compared, one per start
comptime NPOL = 6
comptime FS = 5
comptime RST = 3  # the odd worlds' episode ends after RST policy steps
comptime MAXS = 100
comptime NU = TOWEL_NU  # the robot's servos: 6 (the SO-101) unless built for another (G6d)
comptime CEnv[T: TowelTask] = TowelEnv[NU, T]
# the task compared (G6e): 0 D0's fold (`FoldTask`), 1 `LiftCornerTask`
comptime TEST_TASK = get_defined_int["NOEIRA_TOWEL_TEST_TASK", 0]()
comptime NK = 4  # `params`: the parameter sets
comptime SPREAD_K = 10.0  # [6]: the device may lie SPREAD_K times the CPU's own spread from it
comptime TIGHT_K = 5.0  # [6b]: at `tolb` a world's device-CPU gap shrinks TIGHT_K times, ...
comptime NKICK = 6  # [6b]: the CPU copies kicked by round-off
comptime TIGHT_FLOOR = 1e-9  # ... or lies under this, or within SPREAD_K times the CPU's own spread there


def _factors(k: Int) -> List[Float64]:
    """Set k's factors (young, thickness, damping, mass, friction, size); 0
    is the scene's. Powers of two and their small multiples: the products
    are exact. Friction 2 takes the desk's contacts past the desk's 0.5.
    The sizes stay at or under D0's 0.14 m (the script misses the grasp of
    a larger towel) and give short spacings (8.75 and 7.5 mm at 15x15)."""
    if k == 1:
        return [2.0, 1.0, 0.5, 1.5, 2.0, 0.875]
    if k == 2:
        return [0.5, 1.25, 2.0, 0.75, 0.5, 1.0]
    if k == 3:
        return [1.5, 0.75, 1.0, 2.0, 1.5, 0.75]
    return [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]


def _params(k: Int) -> TowelParams:
    var f = _factors(k)
    return TowelParams(f[0], f[1], f[2], f[3], f[4], f[5])

comptime OBS_BOUND = 5e-6 if TOWEL_F64 else 1e-2
comptime REW_BOUND = 5e-7 if TOWEL_F64 else 5e-6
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
    var pw_bad: Int  # `params`: worlds whose parameter slots are not the expected set's
    var nrig: Int  # rigid contacts over the policy steps' last physics steps and the worlds
    var rig_worlds: Int  # the worlds that had one

    def __init__(out self):
        self.obs = List[List[Float64]]()
        self.rew = List[List[Float64]]()
        self.done = List[List[Bool]]()
        self.obsr = List[Float64]()
        self.slab_bad = 0
        self.nflag = 0
        self.flag_or = List[Int](length=NW, fill=0)
        self.peaks = List[Int]()
        self.pw_bad = 0
        self.nrig = 0
        self.rig_worlds = 0


def _run_device[T: TowelTask](
    ctx: DeviceContext[], scene: String, arm_q0: List[Float64], states: List[Float64], warms: List[Float64],
    steps0: List[Int], ACT: List[Float64], kset0: List[Int], kset1: List[Int],
) raises -> DeviceRun:
    """`kset0`, `kset1` (`params`, else empty): each world's set from the
    start, and the one it is given after `load_states`."""
    comptime NOBS = 2 * NU + 3 * T.NKP
    var r = DeviceRun()
    var env = So101TowelBatchedGpuEnv[T](ctx, NW, scene, arm_q0, FS, MAXS)
    var octx = Optional(ctx)
    var pmode = len(kset0) > 0
    if pmode:
        var p0 = List[TowelParams]()
        for w in range(NW):
            p0.append(_params(kset0[w]))
        env.set_params(ctx, p0)
    env.reset_batch[NW](octx, 0)
    env.load_states(ctx, states, warms, steps0)
    if pmode:
        var p1 = List[TowelParams]()
        for w in range(NW):
            p1.append(_params(kset1[w]))
        env.set_params(ctx, p1)
    var rig_seen = List[Bool](length=NW, fill=False)
    for p in range(NPOL):
        var a = List[Float64]()
        for k in range(NW * NU):
            a.append(ACT[p * NW * NU + k])
        env.set_actions(ctx, a)
        env.step_batch[NW](octx, 0)
        var rg = env.rigid_contacts(ctx)
        for w in range(NW):
            r.nrig += rg[w]
            if rg[w] > 0:
                rig_seen[w] = True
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
        if rig_seen[w]:
            r.rig_worlds += 1
    r.peaks = env.peaks(ctx)
    if pmode:
        # the even worlds keep their first set; the odd ones were reset
        var pw = env.params_host(ctx)
        for w in range(NW):
            var want = pack_params(_params(kset1[w] if w % 2 == 1 else kset0[w]), env.cen[0], env.cen[1], env.cen[2])
            for k in range(NPW):
                if pw[w * NPW + k] != want[k]:
                    r.pw_bad += 1
                    break
    return r^


def _scene_effect[T: TowelTask](
    scene: String, arm_q0: List[Float64], states: List[Float64], warms: List[Float64], steps0: List[Int],
    ACT: List[Float64], w: Int, nq: Int, nv: Int, ocs: List[Float64],
) raises -> Float64:
    """`params`: world w replayed on the CPU env with the scene's values (what
    a device that ignored the parameters would follow): its largest obs
    distance over the policy steps from `ocs`, the CPU's obs with the
    world's own values."""
    comptime NOBS = 2 * NU + 3 * T.NKP
    var snw = nq + nv
    var env_s = CEnv[T](scene, arm_q0, FS, MAXS)
    for i in range(nq):
        env_s.d.qpos.data[i] = states[w * snw + i]
    for i in range(nv):
        env_s.d.qvel.data[i] = states[w * snw + nq + i]
        env_s.d.qacc_warmstart.data[i] = warms[w * nv + i]
    env_s.steps = steps0[w]
    var eff = 0.0
    for p in range(NPOL):
        var a = List[Float64]()
        for j in range(NU):
            a.append(ACT[(p * NW + w) * NU + j])
        env_s.set_action(a)
        var rs = env_s._advance()
        var o = env_s.get_obs_list()
        for q in range(NOBS):
            eff = max(eff, abs(Float64(o[q]) - ocs[p * NOBS + q]))
        if rs[1]:
            _ = env_s.reset()
    return eff


def _cpu_kicked[T: TowelTask](
    scene0: String, scene1: String, arm_q0: List[Float64], states: List[Float64], warms: List[Float64],
    steps0: List[Int], ACT: List[Float64], w: Int, nq: Int, nv: Int, seed: Int,
    mut obs: List[Float64], mut rew: List[Float64],
) raises:
    """World `w` on the CPU, its first state moved by round-off (at most 5e-16
    in `qpos`, 2e-15 in `qvel`): its obs and rewards, policy step by step."""
    var snw = nq + nv
    var env = CEnv[T](scene0, arm_q0, FS, MAXS)
    var x = 48271 * (seed + 1) + w
    for i in range(nq):
        x = (x * 48271) % 2147483647
        env.d.qpos.data[i] = states[w * snw + i] + Float64(x % 11 - 5) * 1e-16
    for i in range(nv):
        x = (x * 48271) % 2147483647
        env.d.qvel.data[i] = states[w * snw + nq + i] + Float64(x % 5 - 2) * 1e-15
        env.d.qacc_warmstart.data[i] = warms[w * nv + i]
    env.steps = steps0[w]
    for p in range(NPOL):
        var a = List[Float64]()
        for j in range(NU):
            a.append(ACT[(p * NW + w) * NU + j])
        env.set_action(a)
        var r = env._advance()
        var o = env.get_obs_list()
        for q in range(len(o)):
            obs.append(Float64(o[q]))
        rew.append(r[0])
        if r[1]:
            if scene1 != scene0:
                env = CEnv[T](scene1, arm_q0, FS, MAXS)
            _ = env.reset()


def _scene_xml(
    d0r: PythonObject, t: Float64, n: Int, side: Float64, m: Int, radius: Float64, pin_py: PythonObject, second: String
) raises -> String:
    """The reference's scene at solver tolerance t; `second` (G6e3b) the
    second towel's "n2 side2[ material]" ("": none)."""
    if second.byte_length() > 0:
        return String(py=d0r.scene_xml(t, 100, n=n, side=side, m=m, radius=radius, pin=pin_py, second=second))
    return String(py=d0r.scene_xml(t, 100, n=n, side=side, m=m, radius=radius, pin=pin_py))


def _scene_xml_f(
    d0r: PythonObject, t: Float64, n: Int, side: Float64, m: Int, radius: Float64, fp: PythonObject,
    pin_py: PythonObject, second: String,
) raises -> String:
    """`_scene_xml` with the factors fp (`params`), on both towels with `second`."""
    if second.byte_length() > 0:
        return String(
            py=d0r.scene_xml(t, 100, n=n, side=side, m=m, radius=radius, factors=fp, pin=pin_py, second=second)
        )
    return String(py=d0r.scene_xml(t, 100, n=n, side=side, m=m, radius=radius, factors=fp, pin=pin_py))


def main() raises:
    comptime if TEST_TASK == 1:
        print("task: LiftCornerTask")
        _main[LiftCornerTask]()
    else:
        _main[FoldTask]()


def _main[T: TowelTask]() raises:
    comptime NOBS = 2 * NU + 3 * T.NKP
    var n = 15
    var m = -1
    var side = 0.14
    var radius = 0.002
    var tol = 1e-6
    var tolb = -1.0  # [6b]'s tolerance; -1: tol * 1e-6, 1e-14 at the least
    var mutate = 0.0  # [6b]'s own check: the device's towel stiffer by 1 + mutate
    var second = String("")  # G6e3b: a second towel on the first, "n2,side2"
    var pmode = False
    var panda = False
    var pin = String("")
    var amp = -1.0  # the actions' wobble (normalised units); -1: the robot's
    for k in range(1, len(argv())):
        var a = String(argv()[k])
        if a.startswith("tol="):
            tol = Float64(String(a[byte=4 : a.byte_length()]))
        elif a.startswith("second="):
            second = String(a[byte=7 : a.byte_length()]).replace(",", " ")
        elif a.startswith("mutate="):
            mutate = Float64(String(a[byte=7 : a.byte_length()]))
        elif a.startswith("tolb="):
            tolb = Float64(String(a[byte=5 : a.byte_length()]))
        elif a.startswith("n="):
            n = Int(String(a[byte=2 : a.byte_length()]))
        elif a.startswith("m="):
            m = Int(String(a[byte=2 : a.byte_length()]))
        elif a.startswith("side="):
            side = Float64(String(a[byte=5 : a.byte_length()]))
        elif a.startswith("radius="):
            radius = Float64(String(a[byte=7 : a.byte_length()]))
        elif a == "params":
            pmode = True
        elif a == "robot=panda":
            panda = True
        elif a.startswith("pin="):
            pin = String(a[byte=4 : a.byte_length()]).replace(",", " ")
        elif a.startswith("amp="):
            amp = Float64(String(a[byte=4 : a.byte_length()]))
        else:
            raise Error(
                "test_towel_gpu_env: arguments n=N, m=M, side=S, radius=R, tol=T, tolb=T, mutate=X, second=N2,S2[,b|c], params, robot=panda, pin=i0,j0,i1,j1, amp=A"
            )
    if m < 0:
        m = n
    if tolb < 0.0:
        tolb = max(tol * 1e-6, 1e-14)
    if amp < 0.0:
        amp = 0.02 if panda else 0.2
    print("towel", n, "x", m, "vertices, side", side, "m, radius", radius, "m, solver tolerance", tol,
          "| per-world parameters" if pmode else "", "| action wobble", amp)
    var sys = Python.import_module("sys")
    sys.path.insert(0, "tests/physics3d")
    # the reference scene and script: D0's SO-101, or G6d's Panda (the same
    # towel and timeline; `scene_xml`, `targets` and `ctrl` alike)
    if panda and pmode:
        raise Error("test_towel_gpu_env: `params` runs on D0's scene (its factors are d0_fold_ref's)")
    if second.byte_length() > 0 and (panda or mutate != 0.0):
        raise Error("test_towel_gpu_env: `second=` runs on D0's scene, not with `mutate=`")
    if second.byte_length() > 0:
        print("a second towel on the first (G6e3b): n2 side2 =", second)
    var d0r = Python.import_module("panda_fold_ref" if panda else "d0_fold_ref")
    if panda:
        print("robot: the Panda (tests/physics3d/panda_fold_ref.py)")
    var mujoco = Python.import_module("mujoco")
    var pin_py = PythonObject(pin)  # "": no pin (`scene_xml(pin=)`)
    if pin.byte_length() > 0:
        print("pinned: the grid's vertices", pin)
    var scene = String(py=_scene_xml(d0r, tol, n, side, m, radius, pin_py, second))
    var scene8 = String(py=_scene_xml(d0r, tol * 0.01, n, side, m, radius, pin_py, second))
    var sceneb = String(py=_scene_xml(d0r, tolb, n, side, m, radius, pin_py, second))
    var scenebb = String(py=_scene_xml(d0r, tolb * 0.01, n, side, m, radius, pin_py, second))
    # the CPU's scenes of each set (`params`; set 0 is the scene's own text)
    # and each set's fold script, for its towel's side
    var nset = NK if pmode else 1
    var scenes = List[String]()
    var scenes8 = List[String]()
    var scenesb = List[String]()  # [6b]
    var scenesbb = List[String]()
    var tss = Python.list()
    var qss = Python.list()
    for k in range(nset):
        var f = _factors(k)
        if k == 0:
            scenes.append(scene.copy())
            scenes8.append(scene8.copy())
            scenesb.append(sceneb.copy())
            scenesbb.append(scenebb.copy())
        else:
            var fp = Python.tuple(f[0], f[1], f[2], f[3], f[4], f[5])
            scenes.append(_scene_xml_f(d0r, tol, n, side, m, radius, fp, pin_py, second))
            scenes8.append(_scene_xml_f(d0r, tol * 0.01, n, side, m, radius, fp, pin_py, second))
            scenesb.append(_scene_xml_f(d0r, tolb, n, side, m, radius, fp, pin_py, second))
            scenesbb.append(_scene_xml_f(d0r, tolb * 0.01, n, side, m, radius, fp, pin_py, second))
        var mmk = mujoco.MjModel.from_xml_string(scenes[k])
        var tqk = d0r.targets(mmk, side=side * f[5])
        tss.append(tqk[0])
        qss.append(tqk[1])
    # the env's reset pose: the scene's script's first targets, in every set
    var c0 = d0r.ctrl(0.0, tss[0], qss[0])
    var arm_q0 = List[Float64]()
    for j in range(NU):
        arm_q0.append(Float64(py=c0[j]))

    # ---- the fold on the CPU env, one a set: states and warm starts at the
    # starts (`ST0[k * len(uniq) + u]`)
    var uniq: List[Int] = [0, 400, 800, 1051, 1200, 1600, 2000, 2001, 2400, 2800, 3200, 3201, 3600, 4000, 4400, 4401]
    var ST0 = List[List[Float64]]()
    var QW0 = List[List[Float64]]()
    var nq = 0
    var nv = 0
    var h = 0.0
    var clo = List[Float64]()  # the actuators' ctrlrange (the arm's: every set's)
    var chi = List[Float64]()
    for k in range(nset):
        var fold = CEnv[T](scenes[k], arm_q0, 1, 1000000)
        nq = fold.nq
        nv = fold.nv
        h = fold.h
        if k == 0:
            for j in range(NU):
                clo.append(Float64(fold.ctrl_lo[j]))
                chi.append(Float64(fold.ctrl_hi[j]))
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
            var c = d0r.ctrl(Float64(s) * h, tss[k], qss[k])
            for j in range(NU):
                fold.ctrl[j] = Float64(py=c[j])
            fold._physics_step()
            s += 1
        print("CPU fold of set", k, ":", s, "steps, states kept at", len(uniq), "starts")
    var snw = nq + nv

    # ---- the worlds: four per start, their actions, their step counts
    var start_of = List[Int]()
    var states = List[Float64]()
    var warms = List[Float64]()
    var steps0 = List[Int]()
    var kset0 = List[Int]()
    var kset1 = List[Int]()
    for w in range(NW):
        var u = (w * len(uniq)) // NW
        var k0 = (w // 4) % NK if pmode else 0
        start_of.append(uniq[u])
        states.extend(ST0[k0 * len(uniq) + u].copy())
        warms.extend(QW0[k0 * len(uniq) + u].copy())
        steps0.append(MAXS - RST if w % 2 == 1 else 0)
        if pmode:
            kset0.append(k0)
            kset1.append((k0 + 1) % NK if w % 2 == 1 else k0)
    var ACT = List[Float64](length=NPOL * NW * NU, fill=0.0)
    for p in range(NPOL):
        for w in range(NW):
            var kw = kset0[w] if pmode else 0
            var c = d0r.ctrl(Float64(start_of[w] + p * FS) * h, tss[kw], qss[kw])
            for j in range(NU):
                var lo = clo[j]
                var hi = chi[j]
                var a = 2.0 * (Float64(py=c[j]) - lo) / (hi - lo) - 1.0
                a += amp * sin(1.3 * Float64(w) + 0.7 * Float64(p) + Float64(j))
                ACT[(p * NW + w) * NU + j] = Float64(Scalar[DT](a))  # what the device reads

    # ---- the device, twice: two runs differ (the chain's float atomics),
    # and their spread says how much of a device-CPU difference a state's
    # sensitivity alone explains
    var ctx = DeviceContext()
    var scene_dev = scene.copy()
    var sceneb_dev = sceneb.copy()
    if mutate != 0.0:
        if panda or pmode:
            raise Error("test_towel_gpu_env: `mutate=` runs on D0's scene")
        var fpm = Python.tuple(1.0 + mutate, 1.0, 1.0, 1.0, 1.0, 1.0)
        scene_dev = String(py=d0r.scene_xml(tol, 100, n=n, side=side, m=m, radius=radius, factors=fpm, pin=pin_py))
        sceneb_dev = String(py=d0r.scene_xml(tolb, 100, n=n, side=side, m=m, radius=radius, factors=fpm, pin=pin_py))
        print("MUTANT the device's towel is stiffer by 1 +", mutate, "(the CPU's is not): [1] and [6] may pass, [6b] must fail")
    var R1 = _run_device[T](ctx, scene_dev, arm_q0, states, warms, steps0, ACT, kset0, kset1)
    var R2 = _run_device[T](ctx, scene_dev, arm_q0, states, warms, steps0, ACT, kset0, kset1)
    ref OBS = R1.obs
    ref REW = R1.rew
    ref DONE = R1.done
    ref OBSR = R1.obsr
    var slab_bad = R1.slab_bad
    var nflag = R1.nflag + R2.nflag
    # [6b] (float64): the device again with the solver at `tolb`
    var RB = DeviceRun()
    comptime if TOWEL_F64:
        RB = _run_device[T](ctx, sceneb_dev, arm_q0, states, warms, steps0, ACT, kset0, kset1)
        nflag += RB.nflag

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
    var gapb_o = 0.0  # [6b]: |device - CPU|, both at `tolb`
    var gapb_r = 0.0
    var nb6 = 0  # [6b]'s failing worlds
    var spread_r = 0.0
    var n_varied = 0  # `params`: compared worlds whose first set is not the scene's
    var n_effect = 0  # ... and that lie 10 times closer to their own CPU than the scene's CPU does
    for g in range(NG):
        var w = (g * NW) // NG + (g % 2)
        var k0 = kset0[w] if pmode else 0
        var k1 = kset1[w] if pmode else 0
        var env_c = CEnv[T](scenes[k0], arm_q0, FS, MAXS)
        for i in range(nq):
            env_c.d.qpos.data[i] = states[w * snw + i]
        for i in range(nv):
            env_c.d.qvel.data[i] = states[w * snw + nq + i]
            env_c.d.qacc_warmstart.data[i] = warms[w * nv + i]
        env_c.steps = steps0[w]
        # the same world on the CPU with the solver converged to 1e-8: how
        # far two converged answers to the same steps lie apart
        var env_p = CEnv[T](scenes8[k0], arm_q0, FS, MAXS)
        for i in range(nq):
            env_p.d.qpos.data[i] = states[w * snw + i]
        for i in range(nv):
            env_p.d.qvel.data[i] = states[w * snw + nq + i]
            env_p.d.qacc_warmstart.data[i] = warms[w * nv + i]
        env_p.steps = steps0[w]
        # [6b]: the same world on the CPU at `tolb`, against the device at `tolb`
        var env_b = CEnv[T](scenesb[k0], arm_q0, FS, MAXS)
        for i in range(nq):
            env_b.d.qpos.data[i] = states[w * snw + i]
        for i in range(nv):
            env_b.d.qvel.data[i] = states[w * snw + nq + i]
            env_b.d.qacc_warmstart.data[i] = warms[w * nv + i]
        env_b.steps = steps0[w]
        # ... and at `tolb` / 100: the CPU's own spread there (a contact at
        # its threshold puts a kink in the solver's cost; Newton crawls to
        # it, and each tolerance stops at another point)
        var env_bb = CEnv[T](scenesbb[k0], arm_q0, FS, MAXS)
        for i in range(nq):
            env_bb.d.qpos.data[i] = states[w * snw + i]
        for i in range(nv):
            env_bb.d.qvel.data[i] = states[w * snw + nq + i]
            env_bb.d.qacc_warmstart.data[i] = warms[w * nv + i]
        env_bb.steps = steps0[w]
        var bo = 0.0
        var br = 0.0
        var bbo = 0.0
        var bbr = 0.0
        var kick_o = 0.0  # the kicked CPU copies' distance from the CPU at `tolb`
        var kick_r = 0.0
        var obl = List[Float64]()
        var rbl = List[Float64]()
        var ocs = List[Float64]()  # the CPU's obs, NOBS a policy step (`params`)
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
            for q in range(NOBS):
                ocs.append(Float64(oc[q]))
            if rp[1]:
                if pmode:
                    env_p = CEnv[T](scenes8[k1], arm_q0, FS, MAXS)
                _ = env_p.reset()
            comptime if TOWEL_F64:
                env_b.set_action(a)
                var rb = env_b._advance()
                var ob = env_b.get_obs_list()
                rbl.append(rb[0])
                for q in range(NOBS):
                    obl.append(Float64(ob[q]))
                    bo = max(bo, abs(Float64(ob[q]) - RB.obs[p][w * NOBS + q]))
                br = max(br, abs(rb[0] - RB.rew[p][w]))
                env_bb.set_action(a)
                var rbb = env_bb._advance()
                var obb = env_bb.get_obs_list()
                for q in range(NOBS):
                    bbo = max(bbo, abs(Float64(obb[q]) - Float64(ob[q])))
                bbr = max(bbr, abs(rbb[0] - rb[0]))
                if rb[1]:
                    if pmode:
                        env_b = CEnv[T](scenesb[k1], arm_q0, FS, MAXS)
                    _ = env_b.reset()
                if rbb[1]:
                    if pmode:
                        env_bb = CEnv[T](scenesbb[k1], arm_q0, FS, MAXS)
                    _ = env_bb.reset()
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
                if pmode:
                    env_c = CEnv[T](scenes[k1], arm_q0, FS, MAXS)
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
        gapb_o = max(gapb_o, bo)
        gapb_r = max(gapb_r, br)
        comptime if TOWEL_F64:
            for kick in range(NKICK):
                var ok = List[Float64]()
                var rk = List[Float64]()
                _cpu_kicked[T](scenesb[k0], scenesb[k1], arm_q0, states, warms, steps0, ACT, w, nq, nv, kick, ok, rk)
                for q in range(len(ok)):
                    kick_o = max(kick_o, abs(ok[q] - obl[q]))
                for q in range(len(rk)):
                    kick_r = max(kick_r, abs(rk[q] - rbl[q]))
            var own_o = max(bbo, kick_o)
            var own_r = max(bbr, kick_r)
            if bo > max(wo / TIGHT_K, SPREAD_K * own_o, TIGHT_FLOOR) or br > max(wr / TIGHT_K, SPREAD_K * own_r, TIGHT_FLOOR):
                nb6 += 1
                print("    [6b] world", w, ": the gap does not shrink at tolb, and the CPU there is converged")
        spread_o = max(spread_o, so)
        spread_r = max(spread_r, sr)
        if pmode and k0 != 0:
            var eff = _scene_effect[T](scene, arm_q0, states, warms, steps0, ACT, w, nq, nv, ocs)
            n_varied += 1
            if eff > 10.0 * wo:
                n_effect += 1
            print("  world", w, "sets", k0, "then", k1, "| scene's values on the CPU - its own: obs", eff)
        print("  world", w, "start", start_of[w], "| last reward CPU", r_last, "device", REW[NPOL - 1][w],
              "| device - CPU: obs", wo, "reward", wr, "| device run 1 - run 2: obs", so, "reward", sr,
              "| CPU at tol 1e-8 - CPU: obs", po, "reward", pr, "| at tolb, device - CPU: obs", bo, "reward", br,
              "| CPU at tolb / 100 - at tolb: obs", bbo, "reward", bbr,
              "| CPU kicked by round-off at tolb: obs", kick_o, "reward", kick_r)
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
    comptime if TOWEL_F64:
        print("TIGHTER device - CPU, both at solver tol", tolb, "| obs", gapb_o, "| reward", gapb_r,
              "| at", tol, ": obs", worst_o, "| reward", worst_r, "| worlds failing [6b]", nb6)
    ref pk = R1.peaks
    print("PEAKS device (cap) | geom contacts", pk[0], "(", pk[6], ") | self contacts", pk[1], "(", pk[7],
          ") | self pairs", pk[2], "(", pk[8], ") | merged rows", pk[3], "(", pk[9], ") | active contacts", pk[4],
          "(", pk[10], ") | Hessian tiles", pk[5], "(", pk[11], ")")
    print("RIGID contacts (the policy steps' last physics steps)", R1.nrig, "| worlds with one", R1.rig_worlds, "of", NW)
    var obs_bound = OBS_BOUND
    var rew_bound = REW_BOUND
    comptime if TOWEL_F64:
        obs_bound = max(OBS_BOUND, SPREAD_K * sens_o)
        rew_bound = max(REW_BOUND, SPREAD_K * sens_r)
    else:
        # float32: the reward's bound is SPREAD_K times the larger of the
        # chain's own float32 noise (two device runs, the float atomics'
        # order, apart) and the solver's (the converged CPU column)
        rew_bound = max(REW_BOUND, SPREAD_K * max(spread_r, sens_r))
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
        if worst_o > SPREAD_K * sens_o or worst_r > SPREAD_K * sens_r:
            print("FAIL [6] the device is farther from the CPU than", SPREAD_K, "times two converged CPU answers are")
            fails += 1
        if nb6 > 0:
            print("FAIL [6b] worlds whose device-CPU gap does not shrink at solver tol", tolb, ":", nb6)
            fails += 1
    if nmoved < 8:
        print("FAIL [5] vacuous: too few rewards moved")
        fails += 1
    if pmode:
        print("PARAMS worlds whose slots are not their set's", R1.pw_bad + R2.pw_bad,
              "| compared worlds off the scene's set", n_varied, "| of them 10x closer to their own CPU", n_effect)
        if R1.pw_bad + R2.pw_bad != 0 or n_varied != 12 or n_effect < 6:
            print("FAIL [7] the per-world parameters")
            fails += 1
    if fails > 0:
        raise Error(String(fails, " check(s) failed"))
    print("test_towel_gpu_env: ALL PASS")
