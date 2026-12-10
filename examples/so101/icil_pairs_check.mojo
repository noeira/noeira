"""Pseudo-task PAIRS on the prop pool, checked: does the arm reach them, do
context and target agree in object frames, and do they hold in physics. Steps
P1a and P1c of the track (`noeira/experimental/icil/README.md`).

    pixi run mojo run -I . examples/so101/icil_pairs_check.mojo
    pixi run mojo run -I . examples/so101/icil_pairs_check.mojo --pairs 300 --verbose
    pixi run mojo run -I . examples/so101/icil_pairs_check.mojo --grasp-sweep 40

Per pair: a grasped prop A, another prop B, sometimes a third that only
stands there, one pseudo-task (`experimental/icil/pseudo_task.mojo`), and two
scenes drawn independently (`experimental/icil/pool.sample_scene`). On each
scene the task is rolled out kinematically, then the same joint path is
commanded to the physics sim.

## The columns

- `reached`: kinematic rollouts the arm reaches (every step's IK within
  tolerance), over all rollouts.
- `pairs`: pairs reached on BOTH scenes — the generator's yield before physics.
- `held`: of the reached rollouts, A came up with the gripper.
- `true`: of the reached rollouts, A was also within `--tol-mm` of where the
  kinematic rollout has it when the jaw let go. A rollout that is not `true`
  is a demonstration of something that did not happen.
- `valid pairs`: reached and `true` on both scenes, over all pairs — the yield
  of a generator that keeps only what holds in physics.

## The pair test (the track's P1 gate)

Over the reached pairs, per contact step: the point A's origin is aimed at and
the pinch yaw, AS REACHED, in the anchor's frame, on the first scene against
the second. The gate is 5 mm and 3 deg on every contact step of every pair.

## The start-up test

Each prop alone on the desk must come to rest with its origin where
`pool.pool_props` says: that table restates the assets' sizes, and a prop
edited in one place only would aim every grasp at the wrong height.
"""

from std.math import sqrt, pi
from std.sys import argv

from max.gpu.host import DeviceContext
from noeira.experimental.icil.pool import (
    PoolEnv, Rng, make_pool_rig, pool_props, sample_scene, prop_qadr,
    N_POOL, DESK_TOP_Z,
)
from noeira.experimental.icil.pseudo_task import (
    GraspRange, sample_task, kin_rollout, phys_rollout, task_name,
    N_TASK_KINDS, T_LIFT,
)
from noeira.experimental.icil.tower_kin import (
    TowerExpertEnv, make_rig, fold_angle,
)
from noeira.utils.fmt import fixed

comptime KIN_TASK = "so101_tower_cube_in_bowl"
"""The tower task whose env the arm's kinematics run on (see `pool.mojo`)."""
comptime PAIR_POS_MM: Float64 = 5.0
comptime PAIR_YAW_DEG: Float64 = 3.0
comptime REST_TOL_M: Float64 = 0.0015


def _slice(ref q: List[Float64], start: Int, n: Int) -> List[Float64]:
    var out = List[Float64]()
    for i in range(n):
        out.append(q[start + i])
    return out^


def _pad(s: String, n: Int) -> String:
    var out = s
    while out.byte_length() < n:
        out += " "
    return out


def main() raises:
    var args = argv()
    var n_pairs = 40
    var seed0 = 20000
    var task_seed = 1
    var dilation = 3
    var dwell = 10
    var tol_mm = 25.0
    var max_step_mm = 20.0
    var only_kind = -1
    var sweep = 0
    var verbose = False
    var grasp = GraspRange()
    var i = 1
    while i < len(args):
        var a = String(args[i])
        var more = i + 1 < len(args)
        if a == "--pairs" and more:
            n_pairs = Int(String(args[i + 1]))
            i += 1
        elif a == "--seed" and more:
            seed0 = Int(String(args[i + 1]))
            i += 1
        elif a == "--task-seed" and more:
            task_seed = Int(String(args[i + 1]))
            i += 1
        elif a == "--dilation" and more:
            dilation = Int(String(args[i + 1]))
            i += 1
        elif a == "--dwell" and more:
            dwell = Int(String(args[i + 1]))
            i += 1
        elif a == "--tol-mm" and more:
            tol_mm = Float64(String(args[i + 1]))
            i += 1
        elif a == "--max-step-mm" and more:
            max_step_mm = Float64(String(args[i + 1]))
            i += 1
        elif a == "--kind" and more:
            only_kind = Int(String(args[i + 1]))
            i += 1
        elif a == "--grasp-sweep" and more:
            sweep = Int(String(args[i + 1]))
            i += 1
        elif a == "--verbose":
            verbose = True
        else:
            raise Error(
                "usage: icil_pairs_check.mojo [--pairs N] [--seed S] [--task-seed S]"
                + " [--kind K] [--dilation N] [--dwell N] [--tol-mm X]"
                + " [--max-step-mm X] [--grasp-sweep SCENES] [--verbose]; got " + a
            )
        i += 1

    print("=" * 78)
    print("so101_icil — PSEUDO-TASK PAIRS on the prop pool: reach, agreement, physics")
    print("=" * 78)
    print("  pairs", n_pairs, "| scenes from seed", seed0, "| tasks from seed", task_seed,
          "| frame step <=", max_step_mm, "mm | physics:", dilation,
          "steps per frame,", dwell, "at a toggle | true within", tol_mm, "mm")

    var ctx = DeviceContext()
    var kenv = TowerExpertEnv(ctx)
    var rig = make_rig(kenv, String(KIN_TASK))
    var penv = PoolEnv(ctx)
    var prig = make_pool_rig(penv, rig.planner.arm.lo, rig.planner.arm.hi)
    var props = pool_props()
    var rng = Rng(UInt64(task_seed))

    # ── the start-up test: every prop rests where the table says ─────────
    var graspable = List[Int]()
    var line = String("  props:")
    for k in range(N_POOL):
        var srng = Rng(UInt64(900 + k))
        var one: List[Int] = [k]
        var q0 = sample_scene(srng, one)
        prig.reset_to(penv, q0, one)
        for _s in range(20):
            prig.step(penv)
        var z = Float64(penv.d.qpos.data[prop_qadr(k) + 2])
        var want = DESK_TOP_Z + props[k].rest_h
        if abs(z - want) > REST_TOL_M:
            raise Error(
                "prop " + props[k].name + " rests with its origin at "
                + fixed(z * 1000.0, 2) + " mm, and pool_props says "
                + fixed(want * 1000.0, 2) + ": the table and the asset disagree"
            )
        if props[k].graspable():
            graspable.append(k)
        line += " " + props[k].name + ("*" if props[k].graspable() else "")
    print(line, "(* graspable) | each rests where pool_props says")

    if sweep > 0:
        # THE GRASP SWEEP: the pick and a lift only, per graspable prop, each
        # on `sweep` scenes of its own. `held` is over the reached ones.
        print("-" * 78)
        for gi in range(len(graspable)):
            var a = graspable[gi]
            var n_reached = 0
            var n_held = 0
            var only: List[Int] = [a]
            for m in range(sweep):
                var task = sample_task(rng, T_LIFT, a, a, grasp, props)
                var srng = Rng(UInt64(seed0 + m))
                var q0 = sample_scene(srng, only)
                prig.reset_to(penv, q0, only)
                var qs = prig.qpos(penv)
                var ap = _slice(qs, prop_qadr(a), 7)
                var bp = ap.copy()
                var kin = kin_rollout(
                    kenv, rig, task, _slice(qs, 0, 6), ap, bp, props[a], props[a],
                    max_step_mm / 1000.0,
                )
                if not kin.ok:
                    continue
                n_reached += 1
                var out = phys_rollout(penv, prig, kin, qs, only, a, dilation, dwell)
                if out.held():
                    n_held += 1
            print("  lift", _pad(props[a].name, 7), "| reached", n_reached, "/", sweep,
                  "| held", n_held, "/", n_reached)
        return

    var k_tasks = List[Int](length=N_TASK_KINDS, fill=0)
    var k_reached = List[Int](length=N_TASK_KINDS, fill=0)
    var k_pairs = List[Int](length=N_TASK_KINDS, fill=0)
    var k_held = List[Int](length=N_TASK_KINDS, fill=0)
    var k_true = List[Int](length=N_TASK_KINDS, fill=0)
    var k_valid = List[Int](length=N_TASK_KINDS, fill=0)
    var a_reached = List[Int](length=N_POOL, fill=0)
    var a_true = List[Int](length=N_POOL, fill=0)
    var b_reached = List[Int](length=N_POOL, fill=0)
    var b_true = List[Int](length=N_POOL, fill=0)
    var fail_contact = 0
    var fail_transit = 0
    var fail_attach = 0
    var fail_long = 0
    var frames_sum = 0
    var frames_max = 0
    var frames_n = 0
    var pair_pos_max = 0.0
    var pair_yaw_max = 0.0
    var pair_bad = 0
    var pair_n = 0
    var true_n = 0
    var uneven = 0
    var step_max = 0.0
    var rot_max = 0.0

    for p in range(n_pairs):
        var kind = rng.below(N_TASK_KINDS)
        if only_kind >= 0:
            kind = only_kind
        var a = graspable[rng.below(len(graspable))]
        var b = rng.below(N_POOL - 1)
        if b >= a:
            b += 1
        var active: List[Int] = [a, b]
        if rng.below(2) == 0:
            # a third prop that only stands there
            var c = rng.below(N_POOL)
            if c != a and c != b:
                active.append(c)
        var task = sample_task(rng, kind, a, b, grasp, props)
        k_tasks[kind] += 1
        var reached = List[Bool]()
        var true_ = List[Bool]()
        var rels = List[List[Float64]]()
        for j in range(2):
            var seed = seed0 + 2 * p + j
            var srng = Rng(UInt64(seed))
            var q0 = sample_scene(srng, active)
            prig.reset_to(penv, q0, active)
            var qs = prig.qpos(penv)
            var kin = kin_rollout(
                kenv, rig, task, _slice(qs, 0, 6), _slice(qs, prop_qadr(a), 7),
                _slice(qs, prop_qadr(b), 7), props[a], props[b],
                max_step_mm / 1000.0,
            )
            reached.append(kin.ok)
            rels.append(kin.contact_rel.copy())
            var what = task_name(kind) + " " + props[a].name + " / " + props[b].name
            if not kin.ok:
                true_.append(False)
                if kin.reason.startswith("contact"):
                    fail_contact += 1
                elif kin.reason.startswith("transit"):
                    fail_transit += 1
                elif kin.reason.startswith("too long"):
                    fail_long += 1
                else:
                    fail_attach += 1
                if verbose:
                    print("  pair", p, "scene", seed, what, "-> NOT REACHED:", kin.reason)
                continue
            k_reached[kind] += 1
            a_reached[a] += 1
            if kind == T_ONTO_KIND:
                b_reached[b] += 1
            frames_sum += kin.n
            frames_n += 1
            if kin.n > frames_max:
                frames_max = kin.n
            var out = phys_rollout(penv, prig, kin, qs, active, a, dilation, dwell)
            if out.held():
                k_held[kind] += 1
            var ok = out.reproduced(tol_mm)
            true_.append(ok and out.even())
            if ok:
                true_n += 1
                if not out.even():
                    uneven += 1
                if out.max_step_mm > step_max:
                    step_max = out.max_step_mm
                if out.max_rot_deg > rot_max:
                    rot_max = out.max_rot_deg
                k_true[kind] += 1
                a_true[a] += 1
                if kind == T_ONTO_KIND:
                    b_true[b] += 1
            if verbose:
                print("  pair", p, "scene", seed, what, "| frames", kin.n,
                      "| rise mm", fixed(out.rise_mm, 0), "of", fixed(out.kin_rise_mm, 0),
                      "| at release off by xy", fixed(out.release_xy_mm, 0), "z",
                      fixed(out.release_z_mm, 0), "| at close: tip off",
                      fixed(out.close_tip_mm, 1), "mm, A in gripper x",
                      fixed(out.close_x_mm, 1), "y", fixed(out.close_y_mm, 1), "z",
                      fixed(out.close_z_mm, 1), "pushed", fixed(out.pushed_mm, 1), "->",
                      "TRUE" if ok else ("held, misplaced" if out.held() else "NOT HELD"))
        if reached[0] and reached[1]:
            k_pairs[kind] += 1
            pair_n += 1
            var bad = False
            for c in range(len(rels[0]) // 4):
                var d2 = 0.0
                for k in range(3):
                    d2 += (rels[0][c * 4 + k] - rels[1][c * 4 + k]) ** 2
                var dpos = sqrt(d2) * 1000.0
                var dyaw = abs(fold_angle(rels[0][c * 4 + 3] - rels[1][c * 4 + 3], pi)) * 180.0 / pi
                if dpos > pair_pos_max:
                    pair_pos_max = dpos
                if dyaw > pair_yaw_max:
                    pair_yaw_max = dyaw
                if dpos > PAIR_POS_MM or dyaw > PAIR_YAW_DEG:
                    bad = True
            if bad:
                pair_bad += 1
            if true_[0] and true_[1]:
                k_valid[kind] += 1

    print("-" * 78)
    print("  kind       tasks  reached   pairs    held      true      valid pairs")
    var t_tasks = 0
    var t_reached = 0
    var t_pairs = 0
    var t_held = 0
    var t_true = 0
    var t_valid = 0
    for k in range(N_TASK_KINDS):
        if k_tasks[k] == 0:
            continue
        print("  " + _pad(task_name(k), 9), " ", k_tasks[k], "   ", k_reached[k], "/",
              2 * k_tasks[k], "  ", k_pairs[k], "/", k_tasks[k], "  ", k_held[k], "/",
              k_reached[k], "  ", k_true[k], "/", k_reached[k], "  ", k_valid[k], "/",
              k_tasks[k])
        t_tasks += k_tasks[k]
        t_reached += k_reached[k]
        t_pairs += k_pairs[k]
        t_held += k_held[k]
        t_true += k_true[k]
        t_valid += k_valid[k]
    print("  all        ", t_tasks, "   ", t_reached, "/", 2 * t_tasks, "  ", t_pairs,
          "/", t_tasks, "  ", t_held, "/", t_reached, "  ", t_true, "/", t_reached,
          "  ", t_valid, "/", t_tasks)
    print("-" * 78)
    var la = String("  true by grasped prop:")
    for k in range(N_POOL):
        if a_reached[k] > 0:
            la += " " + props[k].name + " " + String(a_true[k]) + "/" + String(a_reached[k])
    print(la)
    var lb = String("  `onto`, true by what it is put on:")
    for k in range(N_POOL):
        if b_reached[k] > 0:
            lb += " " + props[k].name + " " + String(b_true[k]) + "/" + String(b_reached[k])
    print(lb)
    print("  not reached: a contact step", fail_contact, "| a transit step", fail_transit,
          "| the close off the prop", fail_attach, "| over 80 frames", fail_long)
    if frames_n > 0:
        print("  frames per rollout: mean", frames_sum // frames_n, "max", frames_max)
    print("  frame steps over the", true_n, "true rollouts: largest",
          fixed(step_max, 0), "mm and", fixed(rot_max, 0), "deg | rollouts with a step",
          "over the store's limits (not counted in valid pairs):", uneven)
    print("  pair test over", pair_n, "reached pairs: worst contact step differs by",
          fixed(pair_pos_max, 2), "mm and", fixed(pair_yaw_max, 2), "deg | pairs over",
          PAIR_POS_MM, "mm or", PAIR_YAW_DEG, "deg:", pair_bad, "->",
          "PASS" if pair_bad == 0 and pair_n > 0 else "FAIL")


comptime T_ONTO_KIND = 0
"""`pseudo_task.T_ONTO`."""
