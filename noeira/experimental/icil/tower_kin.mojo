"""The tower rig as the in-context track uses it: scenes, the arm's tool pose,
and an executor that steps joint targets through the physics env.

Shared by `examples/so101/tower_demo_replay.mojo` (step E0) and the
pseudo-demonstration generator (`pseudo_task.mojo`, step P1). The track:
`noeira/experimental/icil/README.md`.

    var env = TowerExpertEnv(ctx)
    var rig = make_rig(env, "so101_tower_cube_in_bowl")
    rig.reset_scene(env, seed)            # the task's placement, settled
    var pose = rig.tool_pose(env, q)      # fingertip point, finger axis, pinch axis
    _ = rig.ramp(env, q_target, JAW_OPEN, 40)

The env is the scripted expert's (`tasks/so101_tower_expert_plan.mojo`): the
teleop config, float64, host. The executor's constants are the recorder's
(`examples/so101/tower_expert_record.mojo`), same values; on seeds 5000..5099
this executor and the recorder give the same outcome on every scene.

⚠ PRIVILEGED BY DESIGN: object poses are read from `qpos`, and the goal test
is the family's `Near(brick, bowl, 0.045)` computed from `qpos`.
"""

from std.math import sqrt, atan2, acos, pi

from noeira.core.cont_action import ContAction
from noeira.deep_agents.demos.ctrl_range import CtrlRange
from noeira.physics3d.gpu.constants import MODEL_CURRICULUM_SIZE
from noeira.physics3d.parser.runtime_load import parse_model_runtime
from noeira.tasks.eval import region_sites, region_rects, region_half_heights
from noeira.tasks.family import scene_path
from noeira.tasks.family_config import So101TowerConfig, So101TowerTeleopConfig
from noeira.tasks.gpu_eval import region_table_words
from noeira.tasks.placement.so101_tower import So101TowerPlacement
from noeira.tasks.posed_reset import posed_qpos, task_meta_words
from noeira.tasks.so101_tower_expert_plan import (
    TowerExpertEnv, TowerGraspPlanner, ACT, N_ARM, NQ, NV, GS, TIP_REACH,
    GRIPPER_BODY, BRICK_QADR, BOWL_QADR,
)
from noeira.tasks.spec import load_family
from noeira.utils.fmt import fixed

comptime FAMILY = "so101_tower"
comptime FAMILY_PATH = "noeira/tasks/families/so101_tower.family"
comptime CFG = So101TowerTeleopConfig
comptime E = TowerExpertEnv

comptime JAW_OPEN: Float64 = 0.9
comptime Z_CLOSE_ABOVE_MM: Float64 = 27.0
comptime SETTLED_VEL: Float64 = 0.15
comptime HOLD_STEPS: Int = 31
comptime GOAL_NEAR_M: Float64 = 0.045
"""`goal=Near(brick, bowl, 0.045)` of `so101_tower_cube_in_bowl.task`."""
comptime POSE = 9
"""A tool pose, flat: fingertip point (3), finger axis (3), pinch axis (3)."""


def fold_angle(a: Float64, period: Float64) -> Float64:
    """`a` into (-period/2, period/2]."""
    var x = a
    while x > period / 2.0:
        x -= period
    while x <= -period / 2.0:
        x += period
    return x


def free_pos(mut env: E, adr: Int) -> List[Float64]:
    var p = List[Float64]()
    for k in range(3):
        p.append(Float64(env.d.qpos.data[adr + k]))
    return p^


def quat_yaw(w: Float64, x: Float64, y: Float64, z: Float64) -> Float64:
    return atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def free_yaw(mut env: E, adr: Int) -> Float64:
    """A free joint's yaw about world z; its quaternion is (w, x, y, z)."""
    return quat_yaw(
        Float64(env.d.qpos.data[adr + 3]), Float64(env.d.qpos.data[adr + 4]),
        Float64(env.d.qpos.data[adr + 5]), Float64(env.d.qpos.data[adr + 6]),
    )


def scene_desc(mut env: E) -> String:
    """The settled scene in the terms a grasp cares about: the brick's radius
    from the base, and how far its nearest face normal is from the radial
    direction (0 = a radial pinch closes on two faces, 45 = on two corners)."""
    var b = free_pos(env, BRICK_QADR)
    var w = free_pos(env, BOWL_QADR)
    var off = abs(fold_angle(free_yaw(env, BRICK_QADR) - atan2(b[1], b[0]), pi / 2.0))
    return (
        "brick r " + fixed(sqrt(b[0] * b[0] + b[1] * b[1]) * 1000.0, 0)
        + " mm off-face " + fixed(off * 180.0 / pi, 0) + " deg | bowl r "
        + fixed(sqrt(w[0] * w[0] + w[1] * w[1]) * 1000.0, 0) + " mm"
    )


# ── rotations as flat 3x3, row-major ─────────────────────────────────────


def rot_from_axes(ref fz: List[Float64], ref gx: List[Float64]) -> List[Float64]:
    """The gripper's rotation from its finger axis (gripper -z) and its pinch
    axis (gripper +x), both in the world."""
    var z: List[Float64] = [-fz[0], -fz[1], -fz[2]]
    var y: List[Float64] = [
        z[1] * gx[2] - z[2] * gx[1],
        z[2] * gx[0] - z[0] * gx[2],
        z[0] * gx[1] - z[1] * gx[0],
    ]
    return [gx[0], y[0], z[0], gx[1], y[1], z[1], gx[2], y[2], z[2]]


def mat_mul(ref a: List[Float64], ref b: List[Float64]) -> List[Float64]:
    var out = List[Float64](length=9, fill=0.0)
    for i in range(3):
        for j in range(3):
            var s = 0.0
            for k in range(3):
                s += a[i * 3 + k] * b[k * 3 + j]
            out[i * 3 + j] = s
    return out^


def mat_t(ref a: List[Float64]) -> List[Float64]:
    return [a[0], a[3], a[6], a[1], a[4], a[7], a[2], a[5], a[8]]


def mat_vec(ref a: List[Float64], ref v: List[Float64]) -> List[Float64]:
    var out = List[Float64]()
    for i in range(3):
        out.append(a[i * 3] * v[0] + a[i * 3 + 1] * v[1] + a[i * 3 + 2] * v[2])
    return out^


def mat_to_rotvec(ref m: List[Float64]) -> List[Float64]:
    """Axis times angle. For the small rotations between two frames of a
    trajectory; an angle near pi is not handled."""
    var c = (m[0] + m[4] + m[8] - 1.0) / 2.0
    if c > 1.0:
        c = 1.0
    if c < -1.0:
        c = -1.0
    var angle = acos(c)
    var ax: List[Float64] = [m[7] - m[5], m[2] - m[6], m[3] - m[1]]
    var s2 = sqrt(ax[0] * ax[0] + ax[1] * ax[1] + ax[2] * ax[2])
    if s2 < 1e-9:
        return [ax[0] / 2.0, ax[1] / 2.0, ax[2] / 2.0]
    return [ax[0] / s2 * angle, ax[1] / s2 * angle, ax[2] / s2 * angle]


def quat_to_mat(w: Float64, x: Float64, y: Float64, z: Float64) -> List[Float64]:
    return [
        1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y),
        2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x),
        2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y),
    ]


def mat_to_quat(ref m: List[Float64]) -> List[Float64]:
    """(w, x, y, z), w >= 0 up to rounding."""
    var tr = m[0] + m[4] + m[8]
    var w: Float64
    var x: Float64
    var y: Float64
    var z: Float64
    if tr > 0.0:
        var s = sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (m[7] - m[5]) / s
        y = (m[2] - m[6]) / s
        z = (m[3] - m[1]) / s
    elif m[0] > m[4] and m[0] > m[8]:
        var s = sqrt(1.0 + m[0] - m[4] - m[8]) * 2.0
        w = (m[7] - m[5]) / s
        x = 0.25 * s
        y = (m[1] + m[3]) / s
        z = (m[2] + m[6]) / s
    elif m[4] > m[8]:
        var s = sqrt(1.0 + m[4] - m[0] - m[8]) * 2.0
        w = (m[2] - m[6]) / s
        x = (m[1] + m[3]) / s
        y = 0.25 * s
        z = (m[5] + m[7]) / s
    else:
        var s = sqrt(1.0 + m[8] - m[0] - m[4]) * 2.0
        w = (m[3] - m[1]) / s
        x = (m[2] + m[6]) / s
        y = (m[5] + m[7]) / s
        z = 0.25 * s
    if w < 0.0:
        return [-w, -x, -y, -z]
    return [w, x, y, z]


struct Demo(Movable):
    """One episode as rows: row 0 is the settled start, row r the state after
    step r and the command that produced it."""

    var n: Int
    var cmd: List[Float64]
    """`n * ACT` joint targets, MODEL radians (the jaw is column 5)."""
    var qpos: List[Float64]
    """`n * NQ`."""
    var seed: Int

    def __init__(out self):
        self.n = 0
        self.cmd = List[Float64]()
        self.qpos = List[Float64]()
        self.seed = 0


struct Rig(Movable):
    """The env's executor: joint targets in, steps, the goal's hold count and
    the brick's rise out. Optionally records the rows of a demo."""

    var planner: TowerGraspPlanner
    var ctrl: CtrlRange
    var task: String
    var q_cmd: List[Float64]
    var held: Int
    var steps: Int
    var brick_z0: Float64
    var max_rise: Float64
    var recording: Bool
    var demo: Demo
    var expert_ik_mm: Float64
    """The expert's last plan: its worst IK position error (mm)."""
    var mw_idx: List[Int]
    var mw_val: List[Float64]

    def __init__(
        out self, mut env: E, ref body_names: List[String], task: String,
    ) raises:
        self.planner = TowerGraspPlanner(env, body_names)
        self.ctrl = CtrlRange(
            self.planner.arm.lo.copy(), self.planner.arm.hi.copy()
        )
        self.task = task
        self.q_cmd = List[Float64](length=ACT, fill=0.0)
        self.held = 0
        self.steps = 0
        self.brick_z0 = 0.0
        self.max_rise = 0.0
        self.recording = False
        self.demo = Demo()
        self.expert_ik_mm = 0.0
        self.mw_idx = List[Int]()
        self.mw_val = List[Float64]()

    def reset_scene(mut self, mut env: E, seed: Int) raises:
        """The task's placement at `seed`, settled — the recorder's reset."""
        var q0 = posed_qpos[So101TowerPlacement](
            self.task, String(FAMILY), So101TowerConfig.SLOT_RADIUS,
            UInt64(seed),
        )
        self.reset_to(env, q0)

    def reset_to(mut self, mut env: E, ref q0: List[Float64]):
        """The env at `q0` (the full `qpos`), at rest, then five settle steps
        holding the arm where it is."""
        _ = env.reset()
        for k in range(len(self.mw_idx)):
            env.d.meta.data[self.mw_idx[k]] = Scalar[DType.float64](self.mw_val[k])
        var v0 = List[Float64](length=NV, fill=0.0)
        _ = env.obs_at(q0.copy(), v0)
        var zero = ContAction[ACT]()
        for k in range(ACT):
            zero.data[k] = self.ctrl.normalize(k, Float64(env.d.qpos.data[k]))
        for _settle in range(5):
            var o = env.step(zero)
            _ = o[2]

    def qpos(self, mut env: E) -> List[Float64]:
        var q = List[Float64]()
        for i in range(NQ):
            q.append(Float64(env.d.qpos.data[i]))
        return q^

    def begin(mut self, mut env: E, record: Bool, seed: Int):
        for i in range(ACT):
            self.q_cmd[i] = Float64(env.d.qpos.data[i])
        self.held = 0
        self.steps = 0
        self.brick_z0 = Float64(env.d.qpos.data[BRICK_QADR + 2])
        self.max_rise = 0.0
        self.recording = record
        if record:
            self.demo = Demo()
            self.demo.seed = seed
            self._record_row(env)

    def _record_row(mut self, mut env: E):
        for i in range(ACT):
            self.demo.cmd.append(self.q_cmd[i])
        for i in range(NQ):
            self.demo.qpos.append(Float64(env.d.qpos.data[i]))
        self.demo.n += 1

    def goal_dist(self, mut env: E) -> Float64:
        var s = 0.0
        for k in range(3):
            var d = Float64(env.d.qpos.data[BRICK_QADR + k]) - Float64(
                env.d.qpos.data[BOWL_QADR + k]
            )
            s += d * d
        return sqrt(s)

    def step(mut self, mut env: E) -> Bool:
        """One control step at `q_cmd`. True once the goal has held
        `HOLD_STEPS` consecutive steps."""
        var action = ContAction[ACT]()
        for i in range(ACT):
            action.data[i] = self.ctrl.normalize(i, self.q_cmd[i])
        _ = env.step(action)
        self.steps += 1
        if self.recording:
            self._record_row(env)
        var rise = Float64(env.d.qpos.data[BRICK_QADR + 2]) - self.brick_z0
        if rise > self.max_rise:
            self.max_rise = rise
        if self.goal_dist(env) < GOAL_NEAR_M:
            self.held += 1
        else:
            self.held = 0
        return self.held >= HOLD_STEPS

    def settled(self, mut env: E) -> Bool:
        for i in range(ACT):
            if abs(Float64(env.d.qvel.data[i])) > SETTLED_VEL:
                return False
        return True

    def ramp(
        mut self, mut env: E, ref q_target: List[Float64], jaw: Float64,
        n_steps: Int, close_on_height: Bool = False,
    ) -> Bool:
        """The recorder's `step_to` (ramps, no noise): the command goes
        linearly from where it is to the target over `n_steps`. With
        `close_on_height` the jaw steps to its target and the leg ends at the
        first settled row with the gripper site under `Z_CLOSE_ABOVE_MM`
        above the brick's centre."""
        var q_start = self.q_cmd.copy()
        for k in range(n_steps):
            var a = Float64(k + 1) / Float64(n_steps)
            for i in range(N_ARM):
                self.q_cmd[i] = q_start[i] + (q_target[i] - q_start[i]) * a
            self.q_cmd[5] = q_start[5] + (jaw - q_start[5]) * a
            if close_on_height:
                self.q_cmd[5] = jaw
            if self.step(env):
                return True
            if close_on_height and k + 1 >= 3 and self.settled(env):
                var above = Float64(env.d.site_xpos.data[GS * 3 + 2]) - Float64(
                    env.d.qpos.data[BRICK_QADR + 2]
                )
                if above * 1000.0 < Z_CLOSE_ABOVE_MM:
                    return False
        return False

    def hold(mut self, mut env: E, jaw: Float64, n_steps: Int) -> Bool:
        var q = List[Float64]()
        for i in range(N_ARM):
            q.append(self.q_cmd[i])
        return self.ramp(env, q, jaw, n_steps)

    def live_pose(self, mut env: E) -> List[Float64]:
        """The tool pose the env is IN (its derived poses, as they stand)."""
        var o = GRIPPER_BODY * 4
        var x = Float64(env.d.xquat.data[o])
        var y = Float64(env.d.xquat.data[o + 1])
        var z = Float64(env.d.xquat.data[o + 2])
        var w = Float64(env.d.xquat.data[o + 3])
        var m = quat_to_mat(w, x, y, z)
        var out = List[Float64]()
        for k in range(3):
            out.append(Float64(env.d.site_xpos.data[GS * 3 + k]) - TIP_REACH * m[k * 3 + 2])
        for k in range(3):
            out.append(-m[k * 3 + 2])
        for k in range(3):
            out.append(m[k * 3])
        return out^

    def tool_pose(mut self, mut env: E, ref q: List[Float64]) -> List[Float64]:
        """The tool pose at arm joints `q` (the env's FK). The env's own arm
        joints are put back."""
        var saved = List[Float64]()
        for i in range(N_ARM):
            saved.append(Float64(env.d.qpos.data[i]))
        var p = List[Float64](length=3, fill=0.0)
        var fz = List[Float64](length=3, fill=0.0)
        var gx = List[Float64](length=3, fill=0.0)
        self.planner.arm.fk(env, q, p, fz, gx)
        for i in range(N_ARM):
            env.d.qpos.data[i] = saved[i]
        env._fields_fk()
        var out = List[Float64]()
        for k in range(3):
            out.append(p[k] + TIP_REACH * fz[k])
        for k in range(3):
            out.append(fz[k])
        for k in range(3):
            out.append(gx[k])
        return out^


def make_rig(mut env: E, task: String) raises -> Rig:
    """The rig on `env`, with the family's region table and the task's meta
    words written as the recorder writes them."""
    var f = load_family(String(FAMILY_PATH))
    var fmd = parse_model_runtime(scene_path(f))
    var rsites = region_sites(f, fmd.site_names)
    var rects = region_rects(f)
    var rheights = region_half_heights(f)
    var cw = region_table_words(
        rsites[0], rects[0][0], rects[0][1], rects[0][2], rects[0][3],
        rheights[0],
    )
    for k in range(MODEL_CURRICULUM_SIZE):
        env.mf.curriculum.data[k] = Scalar[DType.float64](cw[k])
    var mw = task_meta_words(
        task, String(FAMILY), CFG.SHAPE_W_GOAL, CFG.SHAPE_W_REACH,
        CFG.GOAL_MARGIN, CFG.REACH_MARGIN,
    )
    var body_names = List[String]()
    for b in range(len(fmd.body_names)):
        body_names.append(String(fmd.body_names[b]))
    var rig = Rig(env, body_names, task)
    rig.mw_idx = mw[0].copy()
    rig.mw_val = mw[1].copy()
    return rig^
