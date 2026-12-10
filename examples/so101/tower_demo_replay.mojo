"""ONE demonstration, replayed on re-drawn scenes — no learning. Step E0 of the
in-context imitation track (`noeira/experimental/icil/README.md`).

    pixi run mojo run -I . examples/so101/tower_demo_replay.mojo
    pixi run mojo run -I . examples/so101/tower_demo_replay.mojo --episodes 100 --demos 3
    pixi run mojo run -I . examples/so101/tower_demo_replay.mojo --from-state --verbose

## What it measures

What a perfect "demo reader" achieves on this 5-DoF arm under physics: the
ceiling a learned one-demo policy is compared against, and how often the same
object-relative gripper pose is reachable at all once the objects have moved.

1. The scripted expert (`tasks/so101_tower_expert_plan.mojo`, vertical
   posture) runs cube-in-bowl once. Its rows — the commanded joint targets and
   the full `qpos` — are THE DEMO. Nothing else of the plan is kept.
2. The demo is cut into KEYFRAMES: where the jaw changes state, and at the
   corners of the fingertip path (Ramer-Douglas-Peucker, `--rdp-mm`).
3. Each keyframe is anchored to an object: the grasped one at its START pose
   before the close, afterwards whichever of {that start pose, the other
   object} is nearer in the horizontal plane. A keyframe is kept when its
   fingertip is OVER its anchor: within `--near-m` of it in the horizontal
   plane and `ABOVE_MAX_M` in height. The others are transit (the unfold
   from the start pose, the swing between objects) and are dropped: the
   joints ramp straight between the kept ones, as the expert's own legs do.
   This is the top-down family of the track's task families.
4. On a re-drawn scene every kept keyframe moves rigidly with its anchor
   (translation + yaw; the cube's yaw is folded by its 90-degree symmetry, the
   bowl's is ignored), the arm's IK solves it, and the joints ramp between the
   solutions over the demo's own row counts. The jaw replays the demo's
   command row for row. OPEN LOOP: planned once from the settled scene.

## The numbers

- `expert`: the scripted expert on the same scenes, planned per scene from
  privileged poses — the yardstick. This file's executor is a rewrite of the
  recorder's default path (`tower_expert_record.mojo`): on seeds 5000..5099
  both give 45/100 with the same outcome on every scene (27 Nov 2026).
- `self`: the demo replayed on ITS OWN scene. Must succeed, or the keyframes
  or the executor lose something the demo had.
- `replay`: the demo replayed on the re-drawn scenes.
- `strict`: per kept keyframe, whether the IK solution matches the EXACT
  object-relative pose — fingertip within 5 mm, finger axis within 10 deg,
  pinch axis within 10 deg (mod 180). The arm has five joints: away from a
  vertical finger its yaw follows the base azimuth, so this is not a given.

⚠ THE DEMO'S POSES ARE THE COMMANDED ONES (FK of the joint TARGETS), not the
reached ones: the servo rests a sag short of its target, and a replay that
aims at the reached pose sags a second time. `--from-state` uses the reached
poses instead — what a camera-only demonstration would give.

`--lean-free`: the demo's finger lean is never a target; every keyframe asks
for a vertical finger with the IK's relaxing weight, as the vertical expert's
own plan does. The lean of a vertical-posture demo is what the IK gave up at
that radius, not something the task needs.

⚠ PRIVILEGED: object poses come from `qpos`, the objects' symmetries are
declared here, and success is the family's `Near(brick, bowl, 0.045)` held 31
steps, computed from `qpos`. This is a ceiling, not a deployable policy.
"""

from std.math import sqrt, atan2, cos, sin, asin, acos, pi
from std.sys import argv

from max.gpu.host import DeviceContext
from noeira.experimental.icil.tower_kin import (
    Demo, Rig, make_rig, fold_angle, free_pos, free_yaw, quat_yaw, scene_desc,
    JAW_OPEN, POSE,
)
from noeira.tasks.so101_tower_expert_plan import (
    TowerExpertEnv, ACT, N_ARM, NQ, TIP_REACH,
    N_PRE, N_DESCEND, N_LIFT, N_CARRY, N_PLACE, N_OPEN, N_RETREAT, N_HOLD_MAX,
    BRICK_QADR, BOWL_QADR,
)
from noeira.utils.fmt import fixed

comptime TASK = "so101_tower_cube_in_bowl"
comptime E = TowerExpertEnv

comptime LIFTED_M: Float64 = 0.03
"""A brick that rose this far above its start height was grasped."""
comptime STRICT_POS_MM: Float64 = 5.0
comptime STRICT_DEG: Float64 = 10.0
comptime UNREACHED_MM: Float64 = 10.0
"""A kept keyframe whose IK misses the fingertip by more: out of reach."""
comptime LEAN_MIN: Float64 = 5.0 * pi / 180.0
"""An outward finger lean below this is replayed as vertical (the IK's
relaxing preference), above it as a target."""
comptime ABOVE_MAX_M: Float64 = 0.25
"""A kept keyframe's fingertip is at most this far above or below its anchor."""
comptime ANCHOR_BRICK = 0
"""The grasped object where it STARTED."""
comptime ANCHOR_BOWL = 1


@fieldwise_init
struct Keyframe(Copyable, Movable):
    var row: Int
    var phase: Int
    """0 before the close, 1 the close, 2 holding, 3 after the release."""
    var anchor: Int
    var rel: List[Float64]
    """The fingertip point minus the anchor's position, in the demo's world."""
    var fz: List[Float64]
    """The finger axis in the demo's world."""
    var yaw: Float64
    """The pinch axis's world yaw in the demo."""
    var lean: Float64
    """The finger's signed outward lean from vertical (rad)."""
    var anchor_yaw: Float64


struct ReplayPlan(Movable):
    var q: List[List[Float64]]
    var rows: List[Int]
    var phases: List[Int]
    var e_pos_mm: List[Float64]
    var e_finger_deg: List[Float64]
    var e_pinch_deg: List[Float64]

    def __init__(out self):
        self.q = List[List[Float64]]()
        self.rows = List[Int]()
        self.phases = List[Int]()
        self.e_pos_mm = List[Float64]()
        self.e_finger_deg = List[Float64]()
        self.e_pinch_deg = List[Float64]()

    def strict_ok(self, j: Int) -> Bool:
        return (
            self.e_pos_mm[j] <= STRICT_POS_MM
            and self.e_finger_deg[j] <= STRICT_DEG
            and self.e_pinch_deg[j] <= STRICT_DEG
        )


def expert_episode(mut env: E, mut rig: Rig, record: Bool, seed: Int) raises -> Bool:
    """The scripted cube-in-bowl expert, vertical posture, from a settled
    reset: `tower_expert_record.mojo`'s default path."""
    rig.begin(env, record, seed)
    var lo_jaw = rig.planner.arm.lo[5]
    var pb = free_pos(env, BRICK_QADR)
    var q = List[Float64]()
    for i in range(N_ARM):
        q.append(Float64(env.d.qpos.data[i]))
    var plan = rig.planner.plan_grasp(
        env, pb, free_yaw(env, BRICK_QADR), q, JAW_OPEN
    )
    rig.expert_ik_mm = max(plan.e_pre, max(plan.e_grasp, plan.e_lift)) * 1000.0
    var done = rig.ramp(env, plan.q_pre, JAW_OPEN, N_PRE)
    if not done:
        done = rig.ramp(env, plan.q_grasp, JAW_OPEN, N_DESCEND, close_on_height=True)
    if not done:
        done = rig.hold(env, lo_jaw, 1)
    if not done:
        done = rig.ramp(env, plan.q_lift, lo_jaw, N_LIFT)
    if not done:
        # planned from the bowl where it is after the lift, as the recorder does
        var pw = free_pos(env, BOWL_QADR)
        rig.planner.plan_place(env, plan, pw)
        done = rig.ramp(env, plan.q_carry, lo_jaw, N_CARRY)
        if not done:
            done = rig.ramp(env, plan.q_place, lo_jaw, N_PLACE)
        if not done:
            done = rig.hold(env, JAW_OPEN, N_OPEN)
        if not done:
            done = rig.ramp(env, plan.q_carry, JAW_OPEN, N_RETREAT)
    if not done:
        done = rig.hold(env, lo_jaw, N_HOLD_MAX)
    rig.recording = False
    return done


def _seg_dist(ref pts: List[Float64], i: Int, a: Int, b: Int) -> Float64:
    """Point `i` to the segment a-b, over the rows' fingertip points."""
    var ab = List[Float64]()
    var ai = List[Float64]()
    var ab2 = 0.0
    var dot = 0.0
    for k in range(3):
        ab.append(pts[b * POSE + k] - pts[a * POSE + k])
        ai.append(pts[i * POSE + k] - pts[a * POSE + k])
        ab2 += ab[k] * ab[k]
        dot += ab[k] * ai[k]
    var t = dot / ab2 if ab2 > 1e-12 else 0.0
    if t < 0.0:
        t = 0.0
    if t > 1.0:
        t = 1.0
    var s = 0.0
    for k in range(3):
        var d = ai[k] - t * ab[k]
        s += d * d
    return sqrt(s)


def extract_keyframes(
    mut env: E, mut rig: Rig, ref demo: Demo, rdp_m: Float64, near_m: Float64,
    from_state: Bool, verbose: Bool,
) -> List[Keyframe]:
    var n = demo.n
    # the tool pose of every row
    var poses = List[Float64]()
    for r in range(n):
        var q = List[Float64]()
        for i in range(N_ARM):
            q.append(demo.qpos[r * NQ + i] if from_state else demo.cmd[r * ACT + i])
        var tp = rig.tool_pose(env, q)
        for k in range(POSE):
            poses.append(tp[k])
    # the jaw's state, and the rows where it changes
    var mid = (rig.planner.arm.lo[5] + JAW_OPEN) / 2.0
    var marks = List[Bool](length=n, fill=False)
    marks[0] = True
    marks[n - 1] = True
    var first_close = -1
    for r in range(1, n):
        var c_now = demo.cmd[r * ACT + 5] < mid
        var c_prev = demo.cmd[(r - 1) * ACT + 5] < mid
        if c_now != c_prev:
            marks[r] = True
            if c_now and first_close < 0:
                first_close = r
    # corners of the fingertip path between those rows
    var events = List[Int]()
    for r in range(n):
        if marks[r]:
            events.append(r)
    for e in range(len(events) - 1):
        var sa: List[Int] = [events[e]]
        var sb: List[Int] = [events[e + 1]]
        while len(sa) > 0:
            var a = sa.pop()
            var b = sb.pop()
            if b <= a + 1:
                continue
            var worst = -1
            var dmax = rdp_m
            for i in range(a + 1, b):
                var d = _seg_dist(poses, i, a, b)
                if d > dmax:
                    dmax = d
                    worst = i
            if worst >= 0:
                marks[worst] = True
                sa.append(a)
                sb.append(worst)
                sa.append(worst)
                sb.append(b)
    # anchors
    var brick0 = List[Float64]()
    for k in range(3):
        brick0.append(demo.qpos[BRICK_QADR + k])
    var brick0_yaw = quat_yaw(
        demo.qpos[BRICK_QADR + 3], demo.qpos[BRICK_QADR + 4],
        demo.qpos[BRICK_QADR + 5], demo.qpos[BRICK_QADR + 6],
    )
    var out = List[Keyframe]()
    for r in range(n):
        if not marks[r]:
            continue
        var tip = List[Float64]()
        var fz = List[Float64]()
        for k in range(3):
            tip.append(poses[r * POSE + k])
            fz.append(poses[r * POSE + 3 + k])
        var bowl = List[Float64]()
        for k in range(3):
            bowl.append(demo.qpos[r * NQ + BOWL_QADR + k])
        var anchor = ANCHOR_BRICK
        if first_close >= 0 and r > first_close:
            var db = (tip[0] - brick0[0]) ** 2 + (tip[1] - brick0[1]) ** 2
            var dw = (tip[0] - bowl[0]) ** 2 + (tip[1] - bowl[1]) ** 2
            if dw < db:
                anchor = ANCHOR_BOWL
        var rel = List[Float64]()
        for k in range(3):
            var a_k = bowl[k] if anchor == ANCHOR_BOWL else brick0[k]
            rel.append(tip[k] - a_k)
        var dist_xy = sqrt(rel[0] * rel[0] + rel[1] * rel[1])
        var rad = sqrt(tip[0] * tip[0] + tip[1] * tip[1])
        var out_c = (fz[0] * tip[0] + fz[1] * tip[1]) / rad if rad > 1e-9 else 0.0
        if out_c > 1.0:
            out_c = 1.0
        if out_c < -1.0:
            out_c = -1.0
        var lean = asin(out_c)
        var yaw = atan2(poses[r * POSE + 7], poses[r * POSE + 6])
        var kept = dist_xy <= near_m and abs(rel[2]) <= ABOVE_MAX_M
        if verbose:
            print(
                "    row", r, "| jaw", "closed" if demo.cmd[r * ACT + 5] < mid else "open  ",
                "| anchor", "bowl " if anchor == ANCHOR_BOWL else "brick",
                "| tip rel mm", fixed(rel[0] * 1000.0, 0), fixed(rel[1] * 1000.0, 0),
                fixed(rel[2] * 1000.0, 0), "| lean", fixed(lean * 180.0 / pi, 1),
                "deg |", "kept" if kept else "transit",
            )
        if kept:
            var phase = 0
            if first_close >= 0 and r == first_close:
                phase = 1
            elif first_close >= 0 and r > first_close:
                phase = 2 if demo.cmd[r * ACT + 5] < mid else 3
            out.append(Keyframe(
                r, phase, anchor, rel.copy(), fz.copy(), yaw, lean,
                0.0 if anchor == ANCHOR_BOWL else brick0_yaw,
            ))
    return out^


def plan_replay(
    mut env: E, mut rig: Rig, ref kfs: List[Keyframe], lean_free: Bool,
) -> ReplayPlan:
    """The keyframes on the scene the env is in (settled), solved by IK."""
    var plan = ReplayPlan()
    var brick = free_pos(env, BRICK_QADR)
    var brick_yaw = free_yaw(env, BRICK_QADR)
    var bowl = free_pos(env, BOWL_QADR)
    var q_prev = List[Float64]()
    for i in range(N_ARM):
        q_prev.append(Float64(env.d.qpos.data[i]))
    for j in range(len(kfs)):
        var dpsi = 0.0
        if kfs[j].anchor == ANCHOR_BRICK:
            # a cube: any of its four yaws is the same object
            dpsi = fold_angle(brick_yaw - kfs[j].anchor_yaw, pi / 2.0)
        var c = cos(dpsi)
        var s = sin(dpsi)
        var tip = List[Float64]()
        var fz = List[Float64]()
        for k in range(3):
            var a_k = bowl[k] if kfs[j].anchor == ANCHOR_BOWL else brick[k]
            var r_k = kfs[j].rel[k]
            if k == 0:
                r_k = c * kfs[j].rel[0] - s * kfs[j].rel[1]
            elif k == 1:
                r_k = s * kfs[j].rel[0] + c * kfs[j].rel[1]
            tip.append(a_k + r_k)
        fz.append(c * kfs[j].fz[0] - s * kfs[j].fz[1])
        fz.append(s * kfs[j].fz[0] + c * kfs[j].fz[1])
        fz.append(kfs[j].fz[2])
        var yaw = kfs[j].yaw + dpsi
        var tilt = kfs[j].lean if kfs[j].lean >= LEAN_MIN and not lean_free else 0.0
        # the IK's convention: its target is the site of a vertical finger
        # whose fingertip point is `tip`
        var target: List[Float64] = [tip[0], tip[1], tip[2] + TIP_REACH]
        var q = List[Float64](length=N_ARM, fill=0.0)
        _ = rig.planner.arm.ik(env, target, q_prev, yaw, q, tilt)
        var got = rig.tool_pose(env, q)
        var e2 = 0.0
        var dotf = 0.0
        for k in range(3):
            e2 += (got[k] - tip[k]) ** 2
            dotf += got[3 + k] * fz[k]
        if dotf > 1.0:
            dotf = 1.0
        if dotf < -1.0:
            dotf = -1.0
        var got_yaw = atan2(got[7], got[6])
        plan.e_pos_mm.append(sqrt(e2) * 1000.0)
        plan.e_finger_deg.append(acos(dotf) * 180.0 / pi)
        plan.e_pinch_deg.append(abs(fold_angle(got_yaw - yaw, pi)) * 180.0 / pi)
        plan.rows.append(kfs[j].row)
        plan.phases.append(kfs[j].phase)
        plan.q.append(q.copy())
        for i in range(N_ARM):
            q_prev[i] = q[i]
    return plan^


def replay_episode(
    mut env: E, mut rig: Rig, ref plan: ReplayPlan, ref demo: Demo,
) -> Bool:
    """Ramp the joints between the keyframes' solutions over the demo's own
    row counts; the jaw replays the demo's command row for row."""
    rig.begin(env, False, 0)
    var prev_row = 0
    for j in range(len(plan.rows)):
        var n = plan.rows[j] - prev_row
        if n < 1:
            continue
        var q_start = rig.q_cmd.copy()
        for k in range(n):
            var a = Float64(k + 1) / Float64(n)
            for i in range(N_ARM):
                rig.q_cmd[i] = q_start[i] + (plan.q[j][i] - q_start[i]) * a
            rig.q_cmd[5] = demo.cmd[(prev_row + k + 1) * ACT + 5]
            if rig.step(env):
                return True
        prev_row = plan.rows[j]
    for r in range(prev_row + 1, demo.n):
        rig.q_cmd[5] = demo.cmd[r * ACT + 5]
        if rig.step(env):
            return True
    for _ in range(N_HOLD_MAX):
        if rig.step(env):
            return True
    return False


def _median(ref xs: List[Float64]) -> Float64:
    if len(xs) == 0:
        return 0.0
    var v = xs.copy()
    for i in range(1, len(v)):
        var x = v[i]
        var j = i - 1
        while j >= 0 and v[j] > x:
            v[j + 1] = v[j]
            j -= 1
        v[j + 1] = x
    return v[len(v) // 2]


def _max(ref xs: List[Float64]) -> Float64:
    var m = 0.0
    for x in xs:
        if x > m:
            m = x
    return m


def main() raises:
    var args = argv()
    var n_episodes = 20
    var seed0 = 5000
    var demo_seed0 = 1000
    var n_demos = 1
    var rdp_mm = 15.0
    var near_m = 0.06
    var from_state = False
    var lean_free = False
    var verbose = False
    var i = 1
    while i < len(args):
        var a = String(args[i])
        if a == "--episodes" and i + 1 < len(args):
            n_episodes = Int(String(args[i + 1]))
            i += 1
        elif a == "--seed" and i + 1 < len(args):
            seed0 = Int(String(args[i + 1]))
            i += 1
        elif a == "--demo-seed" and i + 1 < len(args):
            demo_seed0 = Int(String(args[i + 1]))
            i += 1
        elif a == "--demos" and i + 1 < len(args):
            n_demos = Int(String(args[i + 1]))
            i += 1
        elif a == "--rdp-mm" and i + 1 < len(args):
            rdp_mm = Float64(String(args[i + 1]))
            i += 1
        elif a == "--near-m" and i + 1 < len(args):
            near_m = Float64(String(args[i + 1]))
            i += 1
        elif a == "--from-state":
            from_state = True
        elif a == "--lean-free":
            lean_free = True
        elif a == "--verbose":
            verbose = True
        else:
            raise Error(
                "usage: tower_demo_replay.mojo [--episodes N] [--seed S]"
                + " [--demos M] [--demo-seed D] [--rdp-mm X] [--near-m X]"
                + " [--from-state] [--lean-free] [--verbose]; got " + a
            )
        i += 1

    print("=" * 66)
    print("so101_tower —", TASK, "— ONE DEMO, OBJECT-RELATIVE REPLAY")
    print("=" * 66)
    print("  scenes", n_episodes, "from seed", seed0, "| demos", n_demos,
          "from seed", demo_seed0, "| poses from the",
          "REACHED state" if from_state else "COMMANDS", "| corners over",
          rdp_mm, "mm | kept within", near_m, "m of the anchor, horizontally | finger lean",
          "FREE (vertical preference)" if lean_free else "a TARGET where the demo leans over 5 deg")

    var ctx = DeviceContext()
    var env = E(ctx)
    var rig = make_rig(env, String(TASK))

    # ── the yardstick: the scripted expert on the evaluation scenes ──
    var expert_ok = 0
    var expert_nograsp = 0
    var expert_scene = List[Bool]()
    var expert_unreached = 0
    var expert_unreached_ok = 0
    for ep in range(n_episodes):
        rig.reset_scene(env, seed0 + ep)
        var desc = scene_desc(env)
        var ok = expert_episode(env, rig, False, seed0 + ep)
        expert_scene.append(ok)
        if rig.expert_ik_mm > UNREACHED_MM:
            expert_unreached += 1
            if ok:
                expert_unreached_ok += 1
        if ok:
            expert_ok += 1
        elif rig.max_rise < LIFTED_M:
            expert_nograsp += 1
        if verbose:
            print("  expert scene", seed0 + ep, "->", "SUCCESS" if ok else "failed",
                  "| brick rose", fixed(rig.max_rise * 1000.0, 0), "mm | IK miss",
                  fixed(rig.expert_ik_mm, 1), "mm |", desc)
    print("-" * 66)
    print("  expert: pick out of reach (IK misses by >", UNREACHED_MM, "mm) on",
          expert_unreached, "/", n_episodes, "scenes, of which succeeded",
          expert_unreached_ok)
    print("  expert (planned per scene) :", expert_ok, "/", n_episodes,
          "| failures: no grasp", expert_nograsp, ", lifted but not placed",
          n_episodes - expert_ok - expert_nograsp)

    # ── the demos, and their replay ──
    var total_ok = 0
    var total_n = 0
    var total_nograsp = 0
    var total_unreached = 0
    var total_self_ok = 0
    var both_ok = 0
    var expert_only = 0
    var replay_only = 0
    var neither = 0
    var kf_n = 0
    var kf_strict = 0
    var ep_strict = 0
    var all_pos = List[Float64]()
    var phase_n = List[Int](length=4, fill=0)
    var phase_unreached = List[Int](length=4, fill=0)
    var reach_ok_n = 0
    var reach_ok_success = 0
    var all_finger = List[Float64]()
    var all_pinch = List[Float64]()
    var ds = demo_seed0
    for d in range(n_demos):
        # a demo is a SUCCESS of the expert: try seeds until one is
        var got = False
        for _ in range(50):
            rig.reset_scene(env, ds)
            got = expert_episode(env, rig, True, ds)
            ds += 1
            if got:
                break
        if not got:
            raise Error("the expert did not succeed on 50 consecutive seeds")
        var demo = Demo()
        demo.n = rig.demo.n
        demo.cmd = rig.demo.cmd.copy()
        demo.qpos = rig.demo.qpos.copy()
        demo.seed = rig.demo.seed
        print("-" * 66)
        rig.reset_scene(env, demo.seed)
        print("  demo", d, "| scene seed", demo.seed, "| rows", demo.n, "|",
              scene_desc(env))
        var kfs = extract_keyframes(env, rig, demo, rdp_mm / 1000.0, near_m, from_state, True)
        print("  demo", d, "| keyframes kept", len(kfs))
        if len(kfs) == 0:
            raise Error("no keyframe over an anchor")

        rig.reset_scene(env, demo.seed)
        var self_plan = plan_replay(env, rig, kfs, lean_free)
        var self_ok = replay_episode(env, rig, self_plan, demo)
        if self_ok:
            total_self_ok += 1
        print("  demo", d, "| self (its own scene) ->", "SUCCESS" if self_ok else "FAILED",
              "| brick rose", fixed(rig.max_rise * 1000.0, 0), "mm | worst IK miss",
              fixed(_max(self_plan.e_pos_mm), 1), "mm")

        var n_ok = 0
        for ep in range(n_episodes):
            rig.reset_scene(env, seed0 + ep)
            var desc = scene_desc(env)
            var plan = plan_replay(env, rig, kfs, lean_free)
            var all_ok = True
            var unreached = False
            for j in range(len(plan.rows)):
                kf_n += 1
                if plan.strict_ok(j):
                    kf_strict += 1
                else:
                    all_ok = False
                phase_n[plan.phases[j]] += 1
                if plan.e_pos_mm[j] > UNREACHED_MM:
                    unreached = True
                    phase_unreached[plan.phases[j]] += 1
                all_pos.append(plan.e_pos_mm[j])
                all_finger.append(plan.e_finger_deg[j])
                all_pinch.append(plan.e_pinch_deg[j])
            if all_ok:
                ep_strict += 1
            if unreached:
                total_unreached += 1
            var ok = replay_episode(env, rig, plan, demo)
            total_n += 1
            if ok:
                n_ok += 1
                total_ok += 1
            elif rig.max_rise < LIFTED_M:
                total_nograsp += 1
            if not unreached:
                reach_ok_n += 1
                if ok:
                    reach_ok_success += 1
            if ok and expert_scene[ep]:
                both_ok += 1
            elif expert_scene[ep]:
                expert_only += 1
            elif ok:
                replay_only += 1
            else:
                neither += 1
            if verbose:
                print("  demo", d, "scene", seed0 + ep, "->",
                      "SUCCESS" if ok else "failed", "| brick rose",
                      fixed(rig.max_rise * 1000.0, 0), "mm | IK miss mm max",
                      fixed(_max(plan.e_pos_mm), 1), "| finger deg max",
                      fixed(_max(plan.e_finger_deg), 1), "| strict",
                      "yes" if all_ok else "no", "|", desc)
        print("  demo", d, "| replay on", n_episodes, "re-drawn scenes :", n_ok,
              "/", n_episodes)

    print("=" * 66)
    print("  expert (planned per scene)   :", expert_ok, "/", n_episodes)
    print("  self-replay (demo's own scene):", total_self_ok, "/", n_demos)
    print("  replay (re-drawn scenes)     :", total_ok, "/", total_n,
          "| failures: no grasp", total_nograsp, ", lifted but not placed",
          total_n - total_ok - total_nograsp)
    print("  scene by scene vs the expert  : both", both_ok, "| expert only",
          expert_only, "| replay only", replay_only, "| neither", neither)
    print("  out of reach (a keyframe's IK misses by >", UNREACHED_MM, "mm):",
          total_unreached, "/", total_n, "scenes")
    print("    by phase (keyframes missed / all): before the close",
          phase_unreached[0], "/", phase_n[0], "| the close", phase_unreached[1],
          "/", phase_n[1], "| holding", phase_unreached[2], "/", phase_n[2],
          "| after the release", phase_unreached[3], "/", phase_n[3])
    print("    replay where every keyframe is reached:", reach_ok_success, "/",
          reach_ok_n)
    print("  strict object-relative pose  : keyframes", kf_strict, "/", kf_n,
          "| scenes with every keyframe strict", ep_strict, "/", total_n)
    print("  IK error over keyframes      : fingertip mm median",
          fixed(_median(all_pos), 1), "max", fixed(_max(all_pos), 1),
          "| finger axis deg median", fixed(_median(all_finger), 1), "max",
          fixed(_max(all_finger), 1), "| pinch axis deg median",
          fixed(_median(all_pinch), 1), "max", fixed(_max(all_pinch), 1))
