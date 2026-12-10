"""Pseudo-tasks on the prop pool: object-centric waypoints, their kinematic
rollout on a scene, and the same rollout in the physics sim. Steps P1a
and P1c of the track (`noeira/experimental/icil/README.md`).

    var task = sample_task(rng, kind, a, b, GraspRange(), props)
    var kin = kin_rollout(kenv, rig, task, arm_q, a_pose, b_pose, props[a], props[b], 0.02)
    var phys = phys_rollout(penv, prig, kin, q0, active, a, 3, 10)

## A pseudo-task

A short list of steps with no meaning beyond their geometry: fingertip targets
RELATIVE TO AN OBJECT, and jaw toggles. Two props are named: A, which is
grasped, and B, which some steps are relative to. Run on two scenes drawn
independently, a task gives a context trajectory and a target trajectory that
agree only in object frames — the training pair of Instant Policy and
SynthICL. The kinds share their first steps, so the scene alone does not say
which one is being shown:

    onto       pick A, release it over B (into the bowl, onto the plate, a block, another prop)
    beside     pick A, set it on the desk at an offset from B
    displace   pick A, set it down at an offset from where it was, turned
    drag       pinch A, slide it along the desk, release
    random     pick A, visit one to three random points, release

## What "relative to an object" means on this arm

Five joints: the fingertip POINT and the pinch axis's YAW follow the object;
the finger's direction is the arm's (`solve_step`). An anchor is A WHERE IT
STARTED, or B; its yaw turns the offsets, except for a round prop (the bowl),
whose frame is the world's axes at its centre.

## The two rollouts

`kin_rollout` is the plan: IK per step on the scripted expert's arm, the
joints interpolated so the fingertip moves at most `max_step` per frame, A
rigidly attached to the gripper from a close on it to the next open. It
refuses (`ok == False`) a task the arm does not reach.

`phys_rollout` commands the same joint path to the pool's physics env through
a `Tracker` and reports whether A came up with the gripper and where it was
when the jaw let go. It also returns the env's state at every frame: what the
generator renders.
"""

from std.math import sqrt, atan2, cos, sin, acos, ceil, log, pi

from noeira.experimental.icil.pool import (
    PE, PoolRig, Prop, Rng, PNQ, prop_qadr,
)
from noeira.experimental.icil.tower_kin import (
    E, Rig, JAW_OPEN, fold_angle, quat_yaw, quat_to_mat, mat_to_quat, mat_mul,
    mat_t, mat_vec, mat_to_rotvec, rot_from_axes,
)
from noeira.tasks.so101_tower_expert_plan import ACT, N_ARM, TIP_REACH
from noeira.utils.fmt import fixed

comptime STEP_MOVE = 0
comptime STEP_CLOSE = 1
comptime STEP_OPEN = 2

comptime ANCHOR_A = 0
"""The grasped prop WHERE IT STARTED (position and yaw)."""
comptime ANCHOR_B = 1
"""The other prop."""

comptime T_ONTO = 0
comptime T_BESIDE = 1
comptime T_DISPLACE = 2
comptime T_DRAG = 3
comptime T_RANDOM = 4
comptime N_TASK_KINDS = 5
comptime T_LIFT = 5
"""The pick and a lift, nothing else: the grasp sweep's task. Not drawn."""

comptime CONTACT_POS_MM: Float64 = 2.5
comptime CONTACT_YAW_DEG: Float64 = 1.5
comptime CONTACT_LEAN_DEG: Float64 = 50.0
"""A step that touches or releases the prop must be reached this well. The
position and yaw are HALF the pair gate (5 mm, 3 deg): two rollouts each
within these of the same target differ by at most the gate."""
comptime TRANSIT_POS_MM: Float64 = 20.0
comptime MAX_DQ: Float64 = 0.2
"""No joint moves more than this (rad) between two frames."""
comptime ATTACH_XY_M: Float64 = 0.012
comptime MAX_FRAMES = 80
"""The reference trainer drops frames beyond this (`task_length`)."""
comptime SETTLE_MAX = 60
"""The physics rollout waits at most this many steps for the arm to come to
rest on its reference before a jaw toggle."""
comptime STALL_STEPS = 6
"""... or until the lag has not shrunk by 0.002 rad for this many steps."""
comptime SETTLE_LAG: Float64 = 0.02
"""... and "on its reference" is every joint within this (rad, 1.1 deg)."""
comptime TRACK_KI: Float64 = 0.15
comptime TRACK_BIAS_MAX: Float64 = 0.35
"""The recorder's `SAG_KI` and `SAG_MAX`."""
comptime TRACK_SLOW_VEL: Float64 = 0.3
"""The bias integrates only while every arm joint is slower (rad/s)."""
comptime LAG_MAX: Float64 = 0.12
"""The reference does not run further ahead of any joint than this (rad)."""
comptime LAG_WAIT = 100
"""... for at most this many steps per frame. It was 25, and the arm, slow
to leave its folded rest pose, was let fall three frames behind and then
caught up 30-50 degrees in one: frames 6-9 cm apart in a store whose others
are under 2 (27 Nov)."""
comptime READY_LIFT: Float64 = -1.0
comptime READY_ELBOW: Float64 = 1.2
comptime READY_WRIST: Float64 = 1.0
"""The pose the arm unfolds to before its first move (shoulder lift, elbow,
wrist flex, rad): one of the scripted expert's IK seeds, the nearest to the
folded rest pose (-1.91, 1.54, 1.34)."""
comptime FRAME_STEP_MAX_MM: Float64 = 45.0
comptime FRAME_ROT_MAX_DEG: Float64 = 35.0
"""A rollout with two consecutive frames further apart than this is not
written (`PhysOutcome.even`): the trainer scales actions by their global
minimum and maximum, so a few outliers flatten every other label."""


def task_name(kind: Int) -> String:
    if kind == T_ONTO:
        return String("onto")
    if kind == T_BESIDE:
        return String("beside")
    if kind == T_DISPLACE:
        return String("displace")
    if kind == T_DRAG:
        return String("drag")
    if kind == T_LIFT:
        return String("lift")
    return String("random")


@fieldwise_init
struct TaskStep(Copyable, Movable):
    var kind: Int
    var anchor: Int
    var rel: List[Float64]
    """Where A's ORIGIN is aimed, in the anchor's frame (m). The fingertip is
    `PseudoTask.z_tip` above it."""
    var yaw_rel: Float64
    """The pinch axis's yaw relative to the anchor's (rad)."""
    var contact: Bool
    """The step grasps or releases: held to the tight tolerances."""


struct GraspRange(Copyable, Movable):
    """What a grasp is drawn from."""

    var tip_lo: Float64
    var tip_hi: Float64
    """The fingertip point's height ABOVE THE DESK at the grasp (m). The
    finger pads reach 17 mm below the fingertip point: a lower aim is under
    the desk, the arm never reaches it and presses instead. Measured on the
    25 mm brick, 80 scenes each (`icil_pairs_check.mojo --grasp-sweep`,
    27 Nov): held 62 % at 7.5 mm, 73 % at 12.5, 79 % at 17.5."""
    var jaw_open: Float64
    var pinch_shift_lo: Float64
    var pinch_shift_hi: Float64
    """The fingertip point's offset along the gripper's OWN pinch axis (m).
    Measured to make no difference between -12 and +12 mm; 0."""

    def __init__(out self):
        self.tip_lo = 0.0155
        self.tip_hi = 0.0185
        self.jaw_open = JAW_OPEN
        self.pinch_shift_lo = 0.0
        self.pinch_shift_hi = 0.0


struct PseudoTask(Copyable, Movable):
    var kind: Int
    var a: Int
    var b: Int
    """The grasped prop and the other one, as pool indices."""
    var steps: List[TaskStep]
    var jaw_open: Float64
    var z_tip: Float64
    """The fingertip point's height above A's origin while A is held (m)."""
    var pinch_shift: Float64

    def __init__(out self, kind: Int, a: Int, b: Int):
        self.kind = kind
        self.a = a
        self.b = b
        self.steps = List[TaskStep]()
        self.jaw_open = JAW_OPEN
        self.z_tip = 0.0
        self.pinch_shift = 0.0

    def move(
        mut self, anchor: Int, x: Float64, y: Float64, z: Float64,
        yaw_rel: Float64, contact: Bool = False,
    ):
        var rel: List[Float64] = [x, y, z]
        self.steps.append(TaskStep(STEP_MOVE, anchor, rel.copy(), yaw_rel, contact))

    def toggle(mut self, close: Bool):
        var none = List[Float64](length=3, fill=0.0)
        self.steps.append(TaskStep(
            STEP_CLOSE if close else STEP_OPEN, ANCHOR_A, none.copy(), 0.0, False,
        ))


def sample_task(
    mut rng: Rng, kind: Int, a: Int, b: Int, grasp: GraspRange,
    ref props: List[Prop],
) raises -> PseudoTask:
    """One task of `kind` on props `a` (grasped) and `b`. Every kind starts
    with the same pick: above A, down onto it, close."""
    if not props[a].graspable():
        raise Error("sample_task: " + props[a].name + " is not graspable")
    var t = PseudoTask(kind, a, b)
    t.jaw_open = grasp.jaw_open
    t.z_tip = rng.uniform(grasp.tip_lo, grasp.tip_hi) - props[a].rest_h
    t.pinch_shift = rng.uniform(grasp.pinch_shift_lo, grasp.pinch_shift_hi)
    # the pinch closes across two faces: along A's x, or along its y
    var yaw_g = 0.0
    if props[a].pinch_x() and props[a].pinch_y():
        yaw_g = (pi / 2.0) * Float64(rng.below(2))
    elif props[a].pinch_y():
        yaw_g = pi / 2.0
    t.move(ANCHOR_A, 0.0, 0.0, rng.uniform(0.05, 0.08) - t.z_tip, yaw_g)
    t.move(ANCHOR_A, 0.0, 0.0, 0.0, yaw_g, contact=True)
    t.toggle(close=True)
    if kind == T_DRAG:
        var d = rng.uniform(0.04, 0.08)
        var ang = rng.uniform(0.0, 2.0 * pi)
        t.move(ANCHOR_A, d * cos(ang), d * sin(ang), 0.0, yaw_g, contact=True)
        t.toggle(close=False)
        t.move(ANCHOR_A, d * cos(ang), d * sin(ang), rng.uniform(0.05, 0.08), yaw_g)
        return t^
    t.move(ANCHOR_A, 0.0, 0.0, rng.uniform(0.06, 0.11), yaw_g)
    if kind == T_LIFT:
        return t^
    if kind == T_RANDOM:
        var n_pts = 1 + rng.below(3)
        var anchor = ANCHOR_A
        var x = 0.0
        var y = 0.0
        var z = 0.0
        var yaw = yaw_g
        for _pt in range(n_pts):
            anchor = ANCHOR_A if rng.below(2) == 0 else ANCHOR_B
            x = rng.uniform(-0.10, 0.10)
            y = rng.uniform(-0.10, 0.10)
            z = rng.uniform(0.05, 0.11)
            if anchor == ANCHOR_B:
                z += props[b].top_h
            yaw = rng.uniform(-pi / 2.0, pi / 2.0)
            t.move(anchor, x, y, z, yaw)
        # the last point is where it is let go
        t.steps[len(t.steps) - 1].contact = True
        t.toggle(close=False)
        t.move(anchor, x, y, z + rng.uniform(0.02, 0.04), yaw)
        return t^
    # the three places: where A's ORIGIN ends, in the anchor's frame
    var anchor = ANCHOR_B
    var px: Float64
    var py: Float64
    var pz: Float64
    var yaw_p: Float64
    if kind == T_ONTO:
        var r = rng.uniform(0.0, props[b].land_r)
        var ang = rng.uniform(0.0, 2.0 * pi)
        px = r * cos(ang)
        py = r * sin(ang)
        pz = props[b].land_z + props[a].rest_h + rng.uniform(
            props[b].drop_lo, props[b].drop_hi
        )
        yaw_p = rng.uniform(-pi / 2.0, pi / 2.0)
    elif kind == T_BESIDE:
        var r = props[b].h_radius + props[a].h_radius + rng.uniform(0.015, 0.045)
        var ang = rng.uniform(0.0, 2.0 * pi)
        px = r * cos(ang)
        py = r * sin(ang)
        pz = props[a].rest_h - props[b].rest_h + rng.uniform(0.002, 0.006)
        yaw_p = rng.uniform(-pi / 2.0, pi / 2.0)
    else:
        anchor = ANCHOR_A
        var r = rng.uniform(0.06, 0.11)
        var ang = rng.uniform(0.0, 2.0 * pi)
        px = r * cos(ang)
        py = r * sin(ang)
        pz = rng.uniform(0.002, 0.006)
        yaw_p = yaw_g + rng.uniform(-pi / 4.0, pi / 4.0)
    t.move(anchor, px, py, pz + rng.uniform(0.06, 0.10), yaw_p)
    t.move(anchor, px, py, pz, yaw_p, contact=True)
    t.toggle(close=False)
    t.move(anchor, px, py, pz + rng.uniform(0.06, 0.10), yaw_p)
    return t^


comptime WP_NOISE_POS: Float64 = 0.005
comptime WP_NOISE_ROT: Float64 = 0.04
"""The SynthICL generator's waypoint noise (`configs/all_objects_skills.yaml`,
`waypoint_noise`): each axis uniform in +-5 mm, a rotation of N(0, 0.04 rad)
about a random axis."""


def _normal(mut rng: Rng) -> Float64:
    var u1 = rng.u()
    if u1 < 1e-300:
        u1 = 1e-300
    return sqrt(-2.0 * log(u1)) * cos(2.0 * pi * rng.u())


def perturbed(ref task: PseudoTask, mut rng: Rng, pos: Float64, rot: Float64) -> PseudoTask:
    """`task` with every move's target shifted, as SynthICL's generator does
    before each trajectory (`envs/real_gripper.py`, `reset`): a draw PER
    TRAJECTORY, so the two of a pair no longer share exact waypoints, and the
    labels lead back from a missed waypoint to the next. Its reason: repeated
    wrist views are otherwise nearly identical, and the model overfits them
    (SynthICL paper, p. 15).

    As there: the last two steps are exact, toggles carry no pose, each axis
    of the target is moved uniformly in +-`pos`, and the rotation is turned
    by N(0, `rot`) about a uniformly random axis. Two departures, both forced
    by this arm and this sim:
    - Only the rotation's VERTICAL part is kept (`yaw_rel`): the finger's
      direction is the arm's, not the task's (`solve_step`).
    - A CONTACT step is never moved down. Its height is already the lowest
      the pads allow (`GraspRange`) or a few millimetres above the desk; the
      reference attaches the prop kinematically, our physics would press the
      prop into the desk."""
    var t = task.copy()
    var n = len(t.steps)
    for i in range(n - 2):
        if t.steps[i].kind != STEP_MOVE:
            continue
        for k in range(3):
            var e = rng.uniform(-pos, pos)
            if k == 2 and t.steps[i].contact:
                e = abs(e)
            t.steps[i].rel[k] += e
        var ax = _normal(rng)
        var ay = _normal(rng)
        var az = _normal(rng)
        var an = sqrt(ax * ax + ay * ay + az * az) + 1e-12
        t.steps[i].yaw_rel += rot * _normal(rng) * az / an
    return t^


def _tip_err(mut env: E, mut rig: Rig, ref q: List[Float64], ref tip: List[Float64]) -> Float64:
    var a = rig.tool_pose(env, q)
    var e = 0.0
    for k in range(3):
        e += (a[k] - tip[k]) ** 2
    return sqrt(e)


def solve_step(
    mut env: E, mut rig: Rig, ref tip: List[Float64], yaw: Float64,
    ref q_seed: List[Float64], polish: Bool,
) -> List[Float64]:
    """The arm's joints for a fingertip point `tip` with the pinch axis at
    `yaw`.

    THE FINGER'S DIRECTION IS THE ARM'S. A vertical finger is asked first
    (the IK's relaxing preference). Far from the base or high up it does not
    reach — the wrist would have to be further than the arm is long — so an
    outward lean of 15, 30, then 45 degrees is asked as a target, and the
    first that brings the fingertip within the step's tolerance is kept; the
    closest otherwise.

    `polish` (a contact step): the planner's IK keeps the best POSITION over
    its restarts and weights the pinch yaw at 0.02, so its answer gets one
    more descent with the yaw weighted at 1, kept when the fingertip stays
    within half a millimetre."""
    var target: List[Float64] = [tip[0], tip[1], tip[2] + TIP_REACH]
    var want = (CONTACT_POS_MM if polish else TRANSIT_POS_MM / 4.0) / 1000.0
    var leans: List[Float64] = [0.0, 15.0, 30.0, 45.0]
    var best = List[Float64](length=N_ARM, fill=0.0)
    var best_e = 1e9
    var best_tilt = 0.0
    for ld in leans:
        var tilt = ld * pi / 180.0
        var q = List[Float64](length=N_ARM, fill=0.0)
        _ = rig.planner.arm.ik(env, target, q_seed, yaw, q, tilt)
        var e = _tip_err(env, rig, q, tip)
        if e < best_e - 1e-5:
            best_e = e
            best_tilt = tilt
            for i in range(N_ARM):
                best[i] = q[i]
        if best_e <= want:
            break
    if not polish:
        return best^
    var saved = List[Float64]()
    for i in range(N_ARM):
        saved.append(Float64(env.d.qpos.data[i]))
    var q2 = List[Float64](length=N_ARM, fill=0.0)
    _ = rig.planner.arm._ik_once(
        env, target, best, yaw, 0.3 if best_tilt > 0.0 else 0.003, 1.0, 60, q2,
        best_tilt, False,
    )
    for i in range(N_ARM):
        env.d.qpos.data[i] = saved[i]
    env._fields_fk()
    if _tip_err(env, rig, q2, tip) <= best_e + 0.0005:
        return q2^
    return best^


struct KinTraj(Movable):
    """A task's kinematic rollout on one scene, frame by frame."""

    var ok: Bool
    var reason: String
    var n: Int
    var q: List[Float64]
    """`n * ACT`: the arm's joints and the jaw's target (rad)."""
    var tip: List[Float64]
    """`n * 3`: the fingertip point."""
    var grip: List[Int]
    """1 open, 0 closed."""
    var a_pose: List[Float64]
    """`n * 7`: A's position and quaternion (w, x, y, z)."""
    var assigned: List[Int]
    """The move each frame belongs to, counted from 1; 0 for the start."""
    var wp_idx: List[Int]
    """The start, then the last frame of every move (a toggle that follows a
    move takes its place) — the frames a context shows."""
    var contact_rel: List[Float64]
    """Per contact step, what was REACHED: the point A's origin is aimed at,
    in the anchor's frame (3), and the pinch yaw relative to the anchor's (1)."""
    var close_frame: Int
    var lift_frame: Int
    """The last frame of the move after the close."""
    var open_frame: Int
    var attached: Bool
    var close_lean_deg: Float64
    """The finger's angle from vertical at the close."""
    var e_pos_mm: Float64
    var e_yaw_deg: Float64
    """The worst contact step's IK errors."""

    def __init__(out self):
        self.ok = True
        self.reason = String("")
        self.n = 0
        self.q = List[Float64]()
        self.tip = List[Float64]()
        self.grip = List[Int]()
        self.a_pose = List[Float64]()
        self.assigned = List[Int]()
        self.wp_idx = List[Int]()
        self.contact_rel = List[Float64]()
        self.close_frame = -1
        self.lift_frame = -1
        self.open_frame = -1
        self.attached = False
        self.close_lean_deg = 0.0
        self.e_pos_mm = 0.0
        self.e_yaw_deg = 0.0

    def _frame(
        mut self, ref q: List[Float64], jaw: Float64, ref pose: List[Float64],
        open: Bool, ref a: List[Float64], move: Int,
    ):
        for i in range(N_ARM):
            self.q.append(q[i])
        self.q.append(jaw)
        for k in range(3):
            self.tip.append(pose[k])
        self.grip.append(1 if open else 0)
        for k in range(7):
            self.a_pose.append(a[k])
        self.assigned.append(move)
        self.n += 1


def kin_rollout(
    mut env: E, mut rig: Rig, ref task: PseudoTask, ref arm_q: List[Float64],
    ref a_start: List[Float64], ref b_pose: List[Float64], a_prop: Prop,
    b_prop: Prop, max_step: Float64,
) -> KinTraj:
    """`task` from the arm at `arm_q` (five joints and the jaw), with A at
    `a_start` and B at `b_pose` (position, quaternion w x y z), both settled."""
    var traj = KinTraj()
    var lo_jaw = rig.planner.arm.lo[5]
    var a = a_start.copy()
    var a_yaw0 = quat_yaw(a_start[3], a_start[4], a_start[5], a_start[6])
    var b_yaw = 0.0
    if b_prop.sym > 0.0:
        b_yaw = quat_yaw(b_pose[3], b_pose[4], b_pose[5], b_pose[6])
    var q_cur = List[Float64]()
    for i in range(N_ARM):
        q_cur.append(arm_q[i])
    var pose = rig.tool_pose(env, q_cur)
    var open = True
    traj._frame(q_cur, arm_q[5], pose, open, a, 0)
    traj.wp_idx.append(0)
    # OUT OF THE FOLD FIRST. The arm rests folded on its hard stops with the
    # gripper low over the desk, and the straight joint-space line from there
    # to a point over a prop drives it INTO the desk: the arm jams, the
    # executor's integral builds, and it breaks free 30-50 degrees in one
    # frame (86 of 310 true rollouts, 27 Nov). So the shoulder, elbow and
    # wrist first go to a fixed pose that carries the gripper up, the pan and
    # the roll staying where they are. These frames belong to the first move.
    var q_ready: List[Float64] = [
        q_cur[0], READY_LIFT, READY_ELBOW, READY_WRIST, q_cur[4],
    ]
    var dq_r = 0.0
    for i in range(N_ARM):
        var dqi = abs(q_ready[i] - q_cur[i])
        if dqi > dq_r:
            dq_r = dqi
    var n_r = Int(ceil(dq_r / MAX_DQ))
    var q_fold = q_cur.copy()
    for k in range(1, n_r + 1):
        var al = Float64(k) / Float64(n_r)
        for i in range(N_ARM):
            q_cur[i] = q_fold[i] + (q_ready[i] - q_fold[i]) * al
        pose = rig.tool_pose(env, q_cur)
        traj._frame(q_cur, task.jaw_open, pose, open, a, 1)
    var move = 0
    var holding = False
    var await_lift = False
    var held_rel = List[Float64](length=3, fill=0.0)
    var held_rot = List[Float64](length=9, fill=0.0)
    for si in range(len(task.steps)):
        var kind = task.steps[si].kind
        if kind != STEP_MOVE:
            var closing = kind == STEP_CLOSE
            open = not closing
            if closing:
                var dx = a[0] - pose[0]
                var dy = a[1] - pose[1]
                var dz = a[2] - pose[2]
                # the fingertip point is between A's top and 10 mm above its bottom
                if (
                    sqrt(dx * dx + dy * dy) < ATTACH_XY_M
                    and dz > -(a_prop.top_h + 0.002) and dz < a_prop.rest_h - 0.010
                ):
                    holding = True
                    traj.attached = True
                    var fz: List[Float64] = [pose[3], pose[4], pose[5]]
                    var gx: List[Float64] = [pose[6], pose[7], pose[8]]
                    var rg_t = mat_t(rot_from_axes(fz, gx))
                    var d: List[Float64] = [dx, dy, dz]
                    held_rel = mat_vec(rg_t, d)
                    held_rot = mat_mul(rg_t, quat_to_mat(a[3], a[4], a[5], a[6]))
                traj.close_frame = traj.n
                var dn = -pose[5]
                if dn > 1.0:
                    dn = 1.0
                traj.close_lean_deg = acos(dn) * 180.0 / pi
                await_lift = True
            else:
                holding = False
                traj.open_frame = traj.n
            traj._frame(q_cur, lo_jaw if closing else task.jaw_open, pose, open, a, move)
            traj.wp_idx[len(traj.wp_idx) - 1] = traj.n - 1
            continue
        var a_pos = List[Float64]()
        var a_yaw = b_yaw
        if task.steps[si].anchor == ANCHOR_B:
            for k in range(3):
                a_pos.append(b_pose[k])
        else:
            for k in range(3):
                a_pos.append(a_start[k])
            a_yaw = a_yaw0
        var c = cos(a_yaw)
        var s = sin(a_yaw)
        var rx = task.steps[si].rel[0]
        var ry = task.steps[si].rel[1]
        # the fingertip: `z_tip` above where A's origin is aimed
        var tip_t: List[Float64] = [
            a_pos[0] + c * rx - s * ry, a_pos[1] + s * rx + c * ry,
            a_pos[2] + task.steps[si].rel[2] + task.z_tip,
        ]
        var yaw_t = a_yaw + task.steps[si].yaw_rel
        var q_w = solve_step(env, rig, tip_t, yaw_t, q_cur, task.steps[si].contact)
        var got = rig.tool_pose(env, q_w)
        # less the shift along the pinch axis the solution has
        var px_n = sqrt(got[6] * got[6] + got[7] * got[7])
        var ux = got[6] / px_n if px_n > 1e-9 else 0.0
        var uy = got[7] / px_n if px_n > 1e-9 else 0.0
        if task.pinch_shift != 0.0:
            var shifted: List[Float64] = [
                tip_t[0] + task.pinch_shift * ux, tip_t[1] + task.pinch_shift * uy,
                tip_t[2],
            ]
            q_w = solve_step(env, rig, shifted, yaw_t, q_w, task.steps[si].contact)
            got = rig.tool_pose(env, q_w)
            px_n = sqrt(got[6] * got[6] + got[7] * got[7])
            ux = got[6] / px_n if px_n > 1e-9 else 0.0
            uy = got[7] / px_n if px_n > 1e-9 else 0.0
            got[0] -= task.pinch_shift * ux
            got[1] -= task.pinch_shift * uy
        var e2 = 0.0
        for k in range(3):
            e2 += (got[k] - tip_t[k]) ** 2
        var e_pos = sqrt(e2) * 1000.0
        var got_yaw = atan2(got[7], got[6])
        var e_yaw = abs(fold_angle(got_yaw - yaw_t, pi)) * 180.0 / pi
        var down = -got[5]
        if down > 1.0:
            down = 1.0
        if down < -1.0:
            down = -1.0
        var lean = acos(down) * 180.0 / pi
        move += 1
        if task.steps[si].contact:
            if e_pos > traj.e_pos_mm:
                traj.e_pos_mm = e_pos
            if e_yaw > traj.e_yaw_deg:
                traj.e_yaw_deg = e_yaw
            if e_pos > CONTACT_POS_MM or e_yaw > CONTACT_YAW_DEG or lean > CONTACT_LEAN_DEG:
                traj.ok = False
                traj.reason = (
                    String("contact step ") + String(move) + ": off by "
                    + fixed(e_pos, 1) + " mm, pinch " + fixed(e_yaw, 1)
                    + " deg, lean " + fixed(lean, 0) + " deg, at height "
                    + fixed(tip_t[2] * 1000.0, 0) + " mm radius "
                    + fixed(sqrt(tip_t[0] ** 2 + tip_t[1] ** 2) * 1000.0, 0) + " mm"
                )
                return traj^
            var dxa = got[0] - a_pos[0]
            var dya = got[1] - a_pos[1]
            traj.contact_rel.append(c * dxa + s * dya)
            traj.contact_rel.append(-s * dxa + c * dya)
            traj.contact_rel.append(got[2] - a_pos[2])
            traj.contact_rel.append(fold_angle(got_yaw - a_yaw, pi))
        elif e_pos > TRANSIT_POS_MM:
            traj.ok = False
            traj.reason = (
                String("transit step ") + String(move) + ": off by "
                + fixed(e_pos, 1) + " mm, lean " + fixed(lean, 0) + " deg, at height "
                + fixed(tip_t[2] * 1000.0, 0) + " mm radius "
                + fixed(sqrt(tip_t[0] ** 2 + tip_t[1] ** 2) * 1000.0, 0) + " mm"
            )
            return traj^
        var end = rig.tool_pose(env, q_w)
        var dist2 = 0.0
        var dq_max = 0.0
        for k in range(3):
            dist2 += (end[k] - pose[k]) ** 2
        for i in range(N_ARM):
            var dq = abs(q_w[i] - q_cur[i])
            if dq > dq_max:
                dq_max = dq
        var n = Int(ceil(sqrt(dist2) / max_step))
        var n_q = Int(ceil(dq_max / MAX_DQ))
        if n_q > n:
            n = n_q
        if n < 1:
            n = 1
        var q_from = q_cur.copy()
        for k in range(1, n + 1):
            var al = Float64(k) / Float64(n)
            for i in range(N_ARM):
                q_cur[i] = q_from[i] + (q_w[i] - q_from[i]) * al
            pose = rig.tool_pose(env, q_cur)
            if holding:
                var fz: List[Float64] = [pose[3], pose[4], pose[5]]
                var gx: List[Float64] = [pose[6], pose[7], pose[8]]
                var rg = rot_from_axes(fz, gx)
                var off = mat_vec(rg, held_rel)
                var qa = mat_to_quat(mat_mul(rg, held_rot))
                for j in range(3):
                    a[j] = pose[j] + off[j]
                for j in range(4):
                    a[3 + j] = qa[j]
            traj._frame(q_cur, task.jaw_open if open else lo_jaw, pose, open, a, move)
        traj.wp_idx.append(traj.n - 1)
        if await_lift:
            traj.lift_frame = traj.n - 1
            await_lift = False
    if traj.close_frame >= 0 and not traj.attached:
        traj.ok = False
        traj.reason = String("the close was not on the prop")
    elif traj.n > MAX_FRAMES:
        traj.ok = False
        traj.reason = String("too long: ") + String(traj.n) + String(" frames")
    return traj^


@fieldwise_init
struct PhysOutcome(Copyable, Movable):
    var rise_mm: Float64
    """How far A rose by the end of the move after the close."""
    var kin_rise_mm: Float64
    var final_xy_mm: Float64
    """A, settled, against the kinematic rollout's last frame."""
    var final_z_mm: Float64
    var close_x_mm: Float64
    var close_y_mm: Float64
    var close_z_mm: Float64
    """Just before the close: A's origin from the fingertip point, in the
    gripper's frame — x along the pinch axis, z up the finger."""
    var pushed_mm: Float64
    """How far A had moved from its start by then (horizontal)."""
    var waited: Int
    """Steps waited for the arm to settle before the close."""
    var close_tip_mm: Float64
    """Just before the close: the fingertip point against the kinematic one."""
    var release_xy_mm: Float64
    var release_z_mm: Float64
    """Just before the open: A against the kinematic rollout's. -1 when the
    task never opens."""
    var states: List[Float64]
    """`n * PNQ`: the physics env's `qpos` at every frame of the kinematic
    rollout — frame 0 the settled start, frame f once its reference has been
    followed. What the generator renders."""
    var poses: List[Float64]
    """`n * 9`: the tool pose the env was in at each of those frames."""
    var max_step_mm: Float64
    var max_rot_deg: Float64
    """The largest fingertip step and gripper rotation between two
    consecutive frames of `poses`."""

    def even(self) -> Bool:
        """No two consecutive frames are further apart than the limits."""
        return (
            self.max_step_mm <= FRAME_STEP_MAX_MM
            and self.max_rot_deg <= FRAME_ROT_MAX_DEG
        )

    def held(self) -> Bool:
        """A came up with the gripper. A drag does not lift: it is judged on
        where A is when the jaw lets go."""
        if self.kin_rise_mm < 15.0:
            return True
        return self.rise_mm >= 0.6 * self.kin_rise_mm

    def reproduced(self, tol_mm: Float64) -> Bool:
        """A came up, and was where the kinematic world has it when the jaw
        let go. What it does AFTER the release (a fall, a bounce) is the
        physics sim's to show, not the kinematic rollout's to predict."""
        if not self.held():
            return False
        if self.release_xy_mm < 0.0:
            return self.final_xy_mm <= tol_mm
        return self.release_xy_mm <= tol_mm and abs(self.release_z_mm) <= tol_mm


struct Tracker(Movable):
    """The physics rollout's executor: it follows a joint reference the way a
    careful operator would.

    - INTEGRAL ACTION on the arm joints, as the recorder's tilted executor
      (`tower_expert_record.mojo`, `SAG_KI`): the position servo rests short
      of its target under gravity — the shoulder by 7-10 degrees, 35-60 mm at
      the fingertips — and the bias takes that out. It integrates only while
      the arm is slow, so a lag during a fast move does not wind it up, and
      not at all while `freeze` (the jaw is toggling).
    - IT WAITS FOR THE ARM. A reference that runs ahead of torque-limited
      servos leaves them far behind, and the arm then cuts its own path and
      jams on the desk (measured: 40 % of rollouts at three steps per frame).
      After each frame it holds until every joint is within `LAG_MAX`."""

    var ref_q: List[Float64]
    var bias: List[Float64]
    var jaw: Float64
    var freeze: Bool

    def __init__(out self, mut env: PE):
        self.freeze = False
        self.ref_q = List[Float64]()
        self.bias = List[Float64](length=N_ARM, fill=0.0)
        for i in range(N_ARM):
            self.ref_q.append(Float64(env.d.qpos.data[i]))
        self.jaw = Float64(env.d.qpos.data[5])

    def step(mut self, mut env: PE, mut rig: PoolRig):
        for i in range(N_ARM):
            rig.q_cmd[i] = self.ref_q[i] + self.bias[i]
        rig.q_cmd[5] = self.jaw
        rig.step(env)
        var slow = True
        for i in range(N_ARM):
            if abs(Float64(env.d.qvel.data[i])) > TRACK_SLOW_VEL:
                slow = False
        if slow and not self.freeze:
            for i in range(N_ARM):
                var b = self.bias[i] + TRACK_KI * (
                    self.ref_q[i] - Float64(env.d.qpos.data[i])
                )
                if b > TRACK_BIAS_MAX:
                    b = TRACK_BIAS_MAX
                if b < -TRACK_BIAS_MAX:
                    b = -TRACK_BIAS_MAX
                self.bias[i] = b

    def lag(self, mut env: PE) -> Float64:
        var m = 0.0
        for i in range(N_ARM):
            var d = abs(self.ref_q[i] - Float64(env.d.qpos.data[i]))
            if d > m:
                m = d
        return m

    def go(
        mut self, mut env: PE, mut rig: PoolRig, ref q: List[Float64], n_steps: Int,
    ):
        """The reference ramps to `q` over `n_steps`, then holds until the arm
        has caught up (at most `LAG_WAIT` steps)."""
        var q_from = self.ref_q.copy()
        for k in range(n_steps):
            var al = Float64(k + 1) / Float64(n_steps)
            for i in range(N_ARM):
                self.ref_q[i] = q_from[i] + (q[i] - q_from[i]) * al
            self.step(env, rig)
        var w = 0
        while w < LAG_WAIT and self.lag(env) > LAG_MAX:
            self.step(env, rig)
            w += 1


def phys_rollout(
    mut env: PE, mut rig: PoolRig, ref traj: KinTraj, ref q0: List[Float64],
    ref active: List[Int], a: Int, dilation: Int, dwell: Int,
) -> PhysOutcome:
    """The rollout's joint path commanded to the pool env from the scene `q0`
    (a full `qpos`, the props in `active` on the desk) by a `Tracker`:
    `dilation` control steps per frame; at a jaw toggle the arm first comes
    to rest on its reference, then the jaw's command steps and `dwell` steps
    pass (twice that for an open); a second of settling at the end."""
    var aq = prop_qadr(a)
    rig.reset_to(env, q0, active)
    var tr = Tracker(env)
    var z0 = Float64(env.d.qpos.data[aq + 2])
    var x0 = Float64(env.d.qpos.data[aq])
    var y0 = Float64(env.d.qpos.data[aq + 1])
    var rise = 0.0
    var cx = 0.0
    var cy = 0.0
    var cz = 0.0
    var pushed = 0.0
    var waited = 0
    var tip_err = 0.0
    var rel_xy = -1.0
    var rel_z = 0.0
    var q = List[Float64](length=N_ARM, fill=0.0)
    var states = List[Float64]()
    var poses = List[Float64]()
    for i in range(PNQ):
        states.append(Float64(env.d.qpos.data[i]))
    var lp0 = rig.live_pose(env)
    for k in range(9):
        poses.append(lp0[k])
    for f in range(1, traj.n):
        for i in range(N_ARM):
            q[i] = traj.q[f * ACT + i]
        var toggled = traj.grip[f] != traj.grip[f - 1]
        if toggled:
            # the arm comes to rest ON its reference before the jaw moves (the
            # scripted expert's close waits for that too) — or stops getting
            # closer: fingers resting on the desk never reach a reference
            # below it, and an integral left running there presses until its
            # clamp (measured: every wait ran out, and the hold rate of
            # arrived grasps fell from 91 to 51 %)
            var w = 0
            var best_lag = tr.lag(env)
            var stalled = 0
            while w < SETTLE_MAX and stalled < STALL_STEPS and not (
                w >= 3 and rig.settled(env) and tr.lag(env) < SETTLE_LAG
            ):
                tr.step(env, rig)
                w += 1
                var lg = tr.lag(env)
                if lg < best_lag - 0.002:
                    best_lag = lg
                    stalled = 0
                else:
                    stalled += 1
            tr.freeze = True
            if f == traj.open_frame:
                var b = (f - 1) * 7
                var ex = Float64(env.d.qpos.data[aq]) - traj.a_pose[b]
                var ey = Float64(env.d.qpos.data[aq + 1]) - traj.a_pose[b + 1]
                rel_xy = sqrt(ex * ex + ey * ey) * 1000.0
                rel_z = (Float64(env.d.qpos.data[aq + 2]) - traj.a_pose[b + 2]) * 1000.0
            if f == traj.close_frame:
                waited = w
                var lp = rig.live_pose(env)
                var d: List[Float64] = [
                    Float64(env.d.qpos.data[aq]) - lp[0],
                    Float64(env.d.qpos.data[aq + 1]) - lp[1],
                    Float64(env.d.qpos.data[aq + 2]) - lp[2],
                ]
                var te = 0.0
                for k in range(3):
                    te += (lp[k] - traj.tip[(f - 1) * 3 + k]) ** 2
                tip_err = sqrt(te) * 1000.0
                var fzl: List[Float64] = [lp[3], lp[4], lp[5]]
                var gxl: List[Float64] = [lp[6], lp[7], lp[8]]
                var loc = mat_vec(mat_t(rot_from_axes(fzl, gxl)), d)
                cx = loc[0] * 1000.0
                cy = loc[1] * 1000.0
                cz = loc[2] * 1000.0
                pushed = sqrt(
                    (Float64(env.d.qpos.data[aq]) - x0) ** 2
                    + (Float64(env.d.qpos.data[aq + 1]) - y0) ** 2
                ) * 1000.0
        tr.jaw = traj.q[f * ACT + 5]
        # an opening jaw is given twice the time: it has to swing clear of
        # the prop before the arm leaves (the expert's open lasts 20 steps)
        var n_go = dilation
        if toggled:
            n_go = 2 * dwell if traj.grip[f] == 1 else dwell
        tr.go(env, rig, q, n_go)
        if toggled:
            tr.freeze = False
        for i in range(PNQ):
            states.append(Float64(env.d.qpos.data[i]))
        var lpf = rig.live_pose(env)
        for k in range(9):
            poses.append(lpf[k])
        if f == traj.lift_frame:
            rise = Float64(env.d.qpos.data[aq + 2]) - z0
    for _end in range(31):
        tr.step(env, rig)
    var last = (traj.n - 1) * 7
    var dx = Float64(env.d.qpos.data[aq]) - traj.a_pose[last]
    var dy = Float64(env.d.qpos.data[aq + 1]) - traj.a_pose[last + 1]
    var dz = Float64(env.d.qpos.data[aq + 2]) - traj.a_pose[last + 2]
    var kin_rise = 0.0
    if traj.lift_frame >= 0:
        kin_rise = traj.a_pose[traj.lift_frame * 7 + 2] - traj.a_pose[2]
    var max_step = 0.0
    var max_rot = 0.0
    for f in range(traj.n - 1):
        var st2 = 0.0
        for k in range(3):
            st2 += (poses[(f + 1) * 9 + k] - poses[f * 9 + k]) ** 2
        if sqrt(st2) > max_step:
            max_step = sqrt(st2)
        var f0: List[Float64] = [poses[f * 9 + 3], poses[f * 9 + 4], poses[f * 9 + 5]]
        var g0: List[Float64] = [poses[f * 9 + 6], poses[f * 9 + 7], poses[f * 9 + 8]]
        var f1: List[Float64] = [
            poses[(f + 1) * 9 + 3], poses[(f + 1) * 9 + 4], poses[(f + 1) * 9 + 5],
        ]
        var g1: List[Float64] = [
            poses[(f + 1) * 9 + 6], poses[(f + 1) * 9 + 7], poses[(f + 1) * 9 + 8],
        ]
        var rv = mat_to_rotvec(mat_mul(rot_from_axes(f1, g1), mat_t(rot_from_axes(f0, g0))))
        var ang = sqrt(rv[0] * rv[0] + rv[1] * rv[1] + rv[2] * rv[2])
        if ang > max_rot:
            max_rot = ang
    return PhysOutcome(
        rise * 1000.0, kin_rise * 1000.0, sqrt(dx * dx + dy * dy) * 1000.0,
        dz * 1000.0, cx, cy, cz, pushed, waited, tip_err, rel_xy, rel_z,
        states.copy(), poses.copy(), max_step * 1000.0, max_rot * 180.0 / pi,
    )
