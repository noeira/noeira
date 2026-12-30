"""The G1 joystick task, one world at a time: follow a velocity command, walking
like a person. Observations, reward, clock, ending, and their derivatives.

After NablaPO's `tasks/joystick/env.py` (github.com/sailab-ai/NablaPO at e5ff5c1,
Apache-2.0), with the weights of its `configs/demos/joystick_early.toml`.
`tests/envs/test_g1_joystick_task.mojo` holds every number and every derivative
below against that code's own.

One control step is 20 ms, four of the engine's. In the order things happen:

    setpoint    of the servos, once, from the state before the step
    (physics)
    proprio     joins the history BEFORE the push
    advance     push, new command, clock, velocity over the last stride
    reward      of the state after the push, for the NEW command
    critic_obs  of the same state

These are bodies of kernels: they cannot raise, allocate nothing, and take
pointers. `q` is qpos (36, the quaternion w first), `v` qvel (35, the root's
angular velocity in its own axes). A cotangent of `q` is by QPOS (36):
`adjoint/integrate.qpos_to_tangent` takes it to the dofs. A `_vjp` ADDS to what
it is given.
"""

from std.math import abs, cos, exp, sin, sqrt

from noeira.envs.robots.unitree_g1_mjlab_pd import (
    g1m_action_scale, g1m_default_pos, g1m_dof_name, g1m_effort, g1m_kd, g1m_kp,
)
from noeira.physics3d.constants import GEOM_CAPSULE, GEOM_SPHERE
from noeira.physics3d.fields import DimsLike, Model
from noeira.physics3d.gpu.constants import (
    GEOM_IDX_BODY, GEOM_IDX_CONTYPE, GEOM_IDX_HALF_LENGTH, GEOM_IDX_POS_X,
    GEOM_IDX_POS_Y, GEOM_IDX_POS_Z, GEOM_IDX_QUAT_W, GEOM_IDX_QUAT_X,
    GEOM_IDX_QUAT_Y, GEOM_IDX_QUAT_Z, GEOM_IDX_RADIUS, GEOM_IDX_TYPE,
    JOINT_IDX_AXIS_Y, JOINT_IDX_RANGE_MAX, JOINT_IDX_RANGE_MIN, MODEL_GEOM_SIZE,
    MODEL_JOINT_SIZE,
)
from noeira.physics3d.kinematics.tree_fk import (
    FP, Q4, fk_table, qapply, qapply_vjp, tree_fk, tree_fk_vjp,
)

from .gait import (
    foot_phase, gait_of, is_walking, sigmoid, stance_of, swing_of,
)

comptime JOY_NQ: Int = 36
comptime JOY_NV: Int = 35
comptime JOY_NU: Int = 29
comptime JOY_NB: Int = 30  # without the world
comptime JOY_DT: Float64 = 0.02

comptime JOY_HIST: Int = 10  # frames of proprioception the policy sees
comptime JOY_PROPRIO: Int = 93
comptime JOY_GOAL: Int = 8
comptime JOY_CONTEXT: Int = 63
comptime JOY_CRITIC: Int = JOY_PROPRIO + JOY_GOAL + 4 + JOY_CONTEXT + 2
comptime JOY_PATH: Int = 96
"""Positions of the pelvis kept, more than the longest stride's steps."""

# Bodies, as records of the tree (MuJoCo's id - 1)
comptime _PELVIS: Int = 0
comptime _TORSO: Int = 15


@always_inline
def _foot(side: Int) -> Int:  # ankle roll link
    return 6 if side == 0 else 12


@always_inline
def foot_body(side: Int) -> Int:
    """MuJoCo's id of the left (0) or the right (1) foot."""
    return _foot(side) + 1


comptime TORSO_BODY: Int = _TORSO + 1


@always_inline
def _hand(side: Int) -> Int:  # wrist yaw link
    return 22 if side == 0 else 29


# Joints, by their place in the action
comptime _HIP_PITCH: Int = 0  # the right side's is 6 further
comptime _SHOULDER_PITCH: Int = 15  # the right side's is 7 further
comptime _ELBOW: Int = 18
comptime _N_LEG: Int = 12  # the first ones

# ── the table: what the task reads of the robot, the same for every world ──
comptime TAB_Q0: Int = 0  # the pose of action 0
comptime TAB_KP: Int = TAB_Q0 + JOY_NU
comptime TAB_KD: Int = TAB_KP + JOY_NU
comptime TAB_EFFORT: Int = TAB_KD + JOY_NU
comptime TAB_SCALE: Int = TAB_EFFORT + JOY_NU
comptime TAB_LO: Int = TAB_SCALE + JOY_NU  # of a setpoint
comptime TAB_HI: Int = TAB_LO + JOY_NU
comptime TAB_SOFT_LO: Int = TAB_HI + JOY_NU  # nine tenths of the joint's range
comptime TAB_SOFT_HI: Int = TAB_SOFT_LO + JOY_NU
comptime TAB_SERVO_END: Int = TAB_SOFT_HI + JOY_NU  # what `servo_rows` writes
comptime TAB_PERM: Int = TAB_SERVO_END  # the joint on the other side
comptime TAB_SIGN: Int = TAB_PERM + JOY_NU
comptime TAB_STAND_Z: Int = TAB_SIGN + JOY_NU
comptime TAB_FOOT_Z: Int = TAB_STAND_Z + 1
comptime SOLE_POINTS: Int = 14  # the ends of seven capsules
comptime TAB_SOLE: Int = TAB_FOOT_Z + 1  # [2, SOLE_POINTS, (x, y, z, radius)]
comptime N_ARM: Int = 6  # left forearm, wrist, hand, then the right's
comptime N_TRUNK: Int = 5  # pelvis, hips, thighs
comptime TAB_CAPS: Int = TAB_SOLE + 2 * SOLE_POINTS * 4
comptime CAP_REC: Int = 8  # body, one end (3), the other (3), radius
comptime TAB_WEIGHT: Int = TAB_CAPS + (N_ARM + N_TRUNK) * CAP_REC
comptime JOY_TAB: Int = TAB_WEIGHT + JOY_TERMS

# ── the reward's terms ──
comptime R_LIN: Int = 0  # planar velocity
comptime R_LIN_FINE: Int = 1  # the same, narrow; over a stride once steady
comptime R_YAW: Int = 2
comptime R_YAW_FINE: Int = 3
comptime R_UPRIGHT: Int = 4  # the torso
comptime R_HEIGHT: Int = 5
comptime R_POSE_UPPER: Int = 6  # standing only
comptime R_POSE_LEG: Int = 7
comptime R_SLIP: Int = 8
comptime R_CLEAR: Int = 9  # a low foot that moves
comptime R_FLIGHT: Int = 10
comptime R_IMPACT: Int = 11
comptime R_GAIT: Int = 12  # feet down when the clock says
comptime R_SWING: Int = 13  # feet as high as the clock says
comptime R_SEP: Int = 14  # ankles too close
comptime R_ARM_BODY: Int = 15  # arms too close to the body
comptime R_ARM_WIDE: Int = 16  # hands too far out
comptime R_ARM_LATERAL: Int = 17
comptime R_ARM_SWING: Int = 18
comptime R_ARM_ELBOW: Int = 19
comptime R_TORQUE: Int = 20  # past eight tenths of the limit
comptime R_RATE: Int = 21
comptime R_LIMIT: Int = 22
comptime R_ENDING: Int = 23  # near the bounds that end an episode
comptime JOY_TERMS: Int = 24


def joy_term_name(i: Int) -> String:
    var names: List[String] = [
        "v_lin", "v_lin_fine", "v_yaw", "v_yaw_fine", "v_upright", "v_height",
        "v_pose_upper", "v_pose_leg", "v_slip", "v_clear", "v_flight",
        "v_impact", "v_gait", "v_swing_h", "v_sep", "v_arm_body", "v_arm_env",
        "v_arm_latcm", "v_arm_swing", "v_arm_elbow", "sat", "action_rate",
        "joint_limit", "term_pen",
    ]
    return names[i]


def joy_weight(i: Int, arms: Float64 = 1) -> Float64:
    """A term's weight, before the step's 0.02. `arms`: the part of the four arm
    terms that is on (the original brings them in from update 2000 to 6000)."""
    var w: List[Float64] = [
        1.5, 0.5, 0.75, 0.25, 0.5, 0.25, 0.5, 0.5, -1.0, -20.0, -1.0, -2.0, 1.0,
        0.5, -100.0, -2.0, -0.8, -1.0, -0.4, -2.0, -2.0, -0.1, -2.0, -2.0,
    ]
    return w[i] * (arms if i >= R_ARM_WIDE and i <= R_ARM_ELBOW else 1)


comptime TERM_HEIGHT: Float64 = 0.25  # m from standing: the episode ends
comptime TERM_TILT: Float64 = 0.8  # 1 - cos of the pelvis's lean
comptime _SAFE_HEIGHT: Float64 = 0.08  # no penalty below
comptime _SAFE_TILT: Float64 = 0.1
comptime MAX_SPEED: Float64 = 100.0  # of any dof: the episode ends

# ── a world's task state ──
comptime T_FRICTION: Int = 0  # drawn at a reset: the feet's friction,
comptime T_COM: Int = 1  # the torso's centre of mass (3),
comptime T_DELAY: Int = 4  # 1: the actions come a step late,
comptime T_KP: Int = 5  # the servos' stiffness (29),
comptime T_BIAS: Int = T_KP + JOY_NU  # the encoders' error (29)
comptime T_CMD: Int = T_BIAS + JOY_NU
comptime T_MULT: Int = T_CMD + 3
comptime T_PHASE: Int = T_MULT + 3
comptime T_SINCE: Int = T_PHASE + 1  # steps the command has been held
comptime T_NEXT_CMD: Int = T_SINCE + 1  # steps until the next command
comptime T_NEXT_PUSH: Int = T_NEXT_CMD + 1
comptime T_COUNT: Int = T_NEXT_PUSH + 1  # positions in the path before the last
comptime T_HEAD: Int = T_COUNT + 1  # the path's last position
comptime T_VAVG: Int = T_HEAD + 1  # (2) over the last stride, heading frame
comptime T_LAG: Int = T_VAVG + 2  # how many steps back that looked
comptime T_PUSH: Int = T_LAG + 1  # (3) this step's: world vx, vy, yaw rate
comptime JOY_TASK: Int = T_PUSH + 3

# ── scratch of one world, for the reward ──
comptime _W_POS: Int = 0
comptime _W_QUAT: Int = _W_POS + JOY_NB * 3
comptime _W_LIN: Int = _W_QUAT + JOY_NB * 4
comptime _W_ANG: Int = _W_LIN + JOY_NB * 3
comptime _W_GPOS: Int = _W_ANG + JOY_NB * 3
comptime _W_GQUAT: Int = _W_GPOS + JOY_NB * 3
comptime _W_GLIN: Int = _W_GQUAT + JOY_NB * 4
comptime _W_GANG: Int = _W_GLIN + JOY_NB * 3
comptime _W_GQ: Int = _W_GANG + JOY_NB * 3
comptime _W_GV: Int = _W_GQ + JOY_NQ
comptime _W_ENDS: Int = _W_GV + JOY_NV
comptime _W_GENDS: Int = _W_ENDS + (N_ARM + N_TRUNK) * 6
comptime JOY_WORK: Int = _W_GENDS + (N_ARM + N_TRUNK) * 6


# ── the table ───────────────────────────────────────────────────────────────


def _other_side(name: String) -> String:
    if name.startswith("left_"):
        return "right_" + name.removeprefix("left_")
    if name.startswith("right_"):
        return "left_" + name.removeprefix("right_")
    return name


def capsule_ends[
    SRC: DType, D: DimsLike
](mf: Model[SRC, D], g: Int) -> Tuple[Q4[DType.float64], Q4[DType.float64], Float64]:
    """A capsule's two ends in its body and its radius; a sphere is one of no
    length."""
    var o = g * MODEL_GEOM_SIZE

    def at(i: Int) {imm mf, imm o} -> Float64:
        return Float64(mf.geoms.data[o + i])

    var half = at(GEOM_IDX_HALF_LENGTH) if Int(
        at(GEOM_IDX_TYPE)
    ) == GEOM_CAPSULE else 0.0
    var q = Q4[DType.float64](
        at(GEOM_IDX_QUAT_W), at(GEOM_IDX_QUAT_X), at(GEOM_IDX_QUAT_Y),
        at(GEOM_IDX_QUAT_Z),
    )
    var p = Q4[DType.float64](
        at(GEOM_IDX_POS_X), at(GEOM_IDX_POS_Y), at(GEOM_IDX_POS_Z), 0
    )
    var axis = qapply(q, Q4[DType.float64](0, 0, half, 0))
    return (p - axis, p + axis, at(GEOM_IDX_RADIUS))

def collision_shapes[
    SRC: DType, D: DimsLike
](mf: Model[SRC, D], body: Int) -> List[Int]:
    """The shapes of a body (a tree record) that collide."""
    var out = List[Int]()
    for g in range(mf.dims.get_ngeom()):
        var o = g * MODEL_GEOM_SIZE
        var kind = Int(mf.geoms.data[o + GEOM_IDX_TYPE])
        if (
            Int(mf.geoms.data[o + GEOM_IDX_BODY]) == body + 1
            and mf.geoms.data[o + GEOM_IDX_CONTYPE] != 0
            and (kind == GEOM_CAPSULE or kind == GEOM_SPHERE)
        ):
            out.append(g)
    return out^


def servo_rows[
    SRC: DType, D: DimsLike
](mut mf: Model[SRC, D], mut t: List[Float64]):
    """The servos' rows of a table, `TAB_Q0` to `TAB_SOFT_HI`: what every task
    of this robot reads of its motors. The model's first joint is the free
    root and the next 29 are the motors', whatever comes after."""
    for j in range(JOY_NU):
        var r = (j + 1) * MODEL_JOINT_SIZE
        var lo = Float64(mf.joints.data[r + JOINT_IDX_RANGE_MIN])
        var hi = Float64(mf.joints.data[r + JOINT_IDX_RANGE_MAX])
        t[TAB_Q0 + j] = g1m_default_pos(j)
        t[TAB_KP + j] = g1m_kp(j)
        t[TAB_KD + j] = g1m_kd(j)
        t[TAB_EFFORT + j] = g1m_effort(j)
        t[TAB_SCALE + j] = g1m_action_scale(j)
        # a setpoint may pass the joint's range by what full effort is worth
        t[TAB_LO + j] = lo - g1m_effort(j) / g1m_kp(j)
        t[TAB_HI + j] = hi + g1m_effort(j) / g1m_kp(j)
        t[TAB_SOFT_LO + j] = (lo + hi) / 2 - 0.45 * (hi - lo)
        t[TAB_SOFT_HI + j] = (lo + hi) / 2 + 0.45 * (hi - lo)


def joy_table[
    dt: DType, SRC: DType, D: DimsLike
](mut mf: Model[SRC, D], arms: Float64 = 0) raises -> List[Scalar[dt]]:
    """`JOY_TAB` numbers from the robot's model and its servo table."""
    if (
        mf.dims.get_nq() != JOY_NQ or mf.dims.get_nv() != JOY_NV
        or mf.dims.get_nbody() != JOY_NB + 1
    ):
        raise Error("joy_table: not the 29-motor G1")
    var t = List[Float64](length=JOY_TAB, fill=0)
    servo_rows(mf, t)
    for j in range(JOY_NU):
        var r = (j + 1) * MODEL_JOINT_SIZE
        var other = _other_side(String(g1m_dof_name(j)))
        var at = -1
        for k in range(JOY_NU):
            if String(g1m_dof_name(k)) == other:
                at = k
        if at < 0:
            raise Error("joy_table: no joint " + other)
        t[TAB_PERM + j] = Float64(at)
        var pitch = abs(Float64(mf.joints.data[r + JOINT_IDX_AXIS_Y])) > 0.5
        t[TAB_SIGN + j] = 1.0 if pitch else -1.0

    for side in range(2):
        var found = collision_shapes(mf, _foot(side))
        if len(found) * 2 != SOLE_POINTS:
            raise Error("joy_table: a foot without its seven capsules")
        for i in range(len(found)):
            var e = capsule_ends(mf, found[i])
            for k in range(2):
                var p = e[0] if k == 0 else e[1]
                var o = TAB_SOLE + (side * SOLE_POINTS + 2 * i + k) * 4
                for c in range(3):
                    t[o + c] = p[c]
                t[o + 3] = e[2]
    # left elbow, wrist pitch, wrist yaw, the right's; pelvis, the hips' roll
    # links, their yaw links (the thighs)
    var bodies: List[Int] = [19, 21, 22, 26, 28, 29, _PELVIS, 2, 8, 3, 9]
    for i in range(len(bodies)):
        var found = collision_shapes(mf, bodies[i])
        if len(found) != 1:
            raise Error(
                "joy_table: body " + String(bodies[i] + 1) + " has "
                + String(len(found)) + " collision shapes, not one"
            )
        var e = capsule_ends(mf, found[0])
        var o = TAB_CAPS + i * CAP_REC
        t[o] = Float64(bodies[i])
        for c in range(3):
            t[o + 1 + c] = e[0][c]
            t[o + 4 + c] = e[1][c]
        t[o + 7] = e[2]
    for i in range(JOY_TERMS):
        t[TAB_WEIGHT + i] = JOY_DT * joy_weight(i, arms)

    # standing: the pose of action 0, the lowest point of the soles on the floor
    var tree = fk_table[DType.float64](
        JOY_NB, JOY_NU + 1, mf.bodies.data, mf.joints.data
    )
    var q = List[Float64](length=JOY_NQ, fill=0)
    var v = List[Float64](length=JOY_NV, fill=0)
    q[3] = 1
    for j in range(JOY_NU):
        q[7 + j] = t[TAB_Q0 + j]
    var w = List[Float64](length=JOY_WORK, fill=0)
    var wp = w.unsafe_ptr().as_unsafe_any_origin()
    _bodies(
        tree.unsafe_ptr().as_unsafe_any_origin(),
        q.unsafe_ptr().as_unsafe_any_origin(),
        v.unsafe_ptr().as_unsafe_any_origin(), wp,
    )
    var tp = t.unsafe_ptr().as_unsafe_any_origin()
    var low = min(_sole_low(tp, wp, 0)[0], _sole_low(tp, wp, 1)[0])
    t[TAB_STAND_Z] = -low
    t[TAB_FOOT_Z] = w[_W_POS + _foot(0) * 3 + 2] - low
    var out = List[Scalar[dt]](capacity=JOY_TAB)
    for i in range(JOY_TAB):
        out.append(Scalar[dt](t[i]))
    return out^


# ── small things ────────────────────────────────────────────────────────────


@always_inline
def near_end[dt: DType](
    k: Scalar[dt], dz: Scalar[dt], tilt: Scalar[dt]
) -> Tuple[Scalar[dt], Scalar[dt], Scalar[dt]]:
    """`k` times how near a height error and a tilt error are to the bounds
    that end an episode (each counts 0 up to its safe value and 1 at its bound,
    squared), and its derivative by each error."""
    comptime S = Scalar[dt]
    var ez = max(abs(dz) - S(_SAFE_HEIGHT), S(0)) / S(
        TERM_HEIGHT - _SAFE_HEIGHT
    )
    var et = max(abs(tilt) - S(_SAFE_TILT), S(0)) / S(TERM_TILT - _SAFE_TILT)
    var gz = 2 * k * ez / S(TERM_HEIGHT - _SAFE_HEIGHT)
    var gt = 2 * k * et / S(TERM_TILT - _SAFE_TILT)
    return (
        k * (ez * ez + et * et), gz if dz > 0 else -gz,
        gt if tilt > 0 else -gt,
    )


@always_inline
def _quat[dt: DType](q: FP[dt]) -> Q4[dt]:
    """Of the root."""
    return Q4[dt](
        q[unsafe_offset=3], q[unsafe_offset=4], q[unsafe_offset=5],
        q[unsafe_offset=6],
    )


@always_inline
def _add_quat[dt: DType](g_q: FP[dt], g: Q4[dt]):
    for i in range(4):
        g_q[unsafe_offset=3 + i] += g[i]


@always_inline
def _vec[dt: DType](p: FP[dt], i: Int) -> Q4[dt]:
    return Q4[dt](
        p[unsafe_offset=i], p[unsafe_offset=i + 1], p[unsafe_offset=i + 2], 0
    )


@always_inline
def _add_vec[dt: DType](p: FP[dt], i: Int, g: Q4[dt]):
    for k in range(3):
        p[unsafe_offset=i + k] += g[k]


@always_inline
def gravity[dt: DType](q: Q4[dt]) -> Q4[dt]:
    """The direction of gravity in the axes of `q`."""
    return Q4[dt](
        (q[0] * q[2] - q[1] * q[3]) * 2, -(q[2] * q[3] + q[0] * q[1]) * 2,
        (q[1] * q[1] + q[2] * q[2]) * 2 - 1, 0,
    )


@always_inline
def gravity_vjp[dt: DType](q: Q4[dt], g: Q4[dt]) -> Q4[dt]:
    var a = 2 * g[0]
    var b = 2 * g[1]
    var c = 4 * g[2]
    return Q4[dt](
        a * q[2] - b * q[1], -a * q[3] - b * q[0] + c * q[1],
        a * q[0] - b * q[3] + c * q[2], -a * q[1] - b * q[2],
    )


@fieldwise_init
struct Heading[dt: DType](ImplicitlyCopyable, Movable):
    """The frame turned with the pelvis about the vertical."""

    var c: Scalar[Self.dt]
    var s: Scalar[Self.dt]

    @always_inline
    def along(self, x: Scalar[Self.dt], y: Scalar[Self.dt]) -> Scalar[Self.dt]:
        return self.c * x + self.s * y

    @always_inline
    def across(self, x: Scalar[Self.dt], y: Scalar[Self.dt]) -> Scalar[Self.dt]:
        return self.c * y - self.s * x


@always_inline
def heading[dt: DType](q: Q4[dt]) -> Heading[dt] where dt.is_floating_point():
    var x = Scalar[dt](1) - (q[2] * q[2] + q[3] * q[3]) * 2
    var y = (q[0] * q[3] + q[1] * q[2]) * 2
    var r = sqrt(x * x + y * y)
    if r == 0:
        return Heading[dt](1, 0)
    return Heading[dt](x / r, y / r)


@always_inline
def yaw_vjp[dt: DType](q: Q4[dt], g: Scalar[dt]) -> Q4[dt]:
    """From the cotangent of the yaw angle (turning the frame by `d` changes
    `along` by `d * across` and `across` by `-d * along`)."""
    var x = Scalar[dt](1) - (q[2] * q[2] + q[3] * q[3]) * 2
    var y = (q[0] * q[3] + q[1] * q[2]) * 2
    var rr = x * x + y * y
    if rr == 0:
        return Q4[dt](0)
    var gy = 2 * g * x / rr
    var gx = 4 * g * y / rr
    return Q4[dt](
        gy * q[3], gy * q[2], gy * q[1] + gx * q[2], gy * q[0] + gx * q[3]
    )


# ── the servos ──────────────────────────────────────────────────────────────


@always_inline
def setpoint[dt: DType](
    tab: FP[dt], j: Int, q: Scalar[dt], k: Scalar[dt], action: Scalar[dt]
) -> Scalar[dt]:
    """Of joint `j`, at `q` when the step begins. `k` scales the servo's
    stiffness: the setpoint moves to where the unscaled one pulls as much."""
    var lo = tab[unsafe_offset=TAB_LO + j]
    var hi = tab[unsafe_offset=TAB_HI + j]
    var u = tab[unsafe_offset=TAB_Q0 + j] + (
        tab[unsafe_offset=TAB_SCALE + j] * action
    )
    u = max(lo, min(hi, u))
    return max(lo, min(hi, q + k * (u - q)))


@always_inline
def setpoint_vjp[dt: DType](
    tab: FP[dt], j: Int, q: Scalar[dt], k: Scalar[dt], action: Scalar[dt],
    g: Scalar[dt],
) -> Tuple[Scalar[dt], Scalar[dt]]:
    """`(g_q, g_action)`."""
    var lo = tab[unsafe_offset=TAB_LO + j]
    var hi = tab[unsafe_offset=TAB_HI + j]
    var scale = tab[unsafe_offset=TAB_SCALE + j]
    var raw = tab[unsafe_offset=TAB_Q0 + j] + scale * action
    var u = max(lo, min(hi, raw))
    var c = q + k * (u - q)
    if c < lo or c > hi:
        return (Scalar[dt](0), Scalar[dt](0))
    var inside = raw >= lo and raw <= hi
    return ((1 - k) * g, k * scale * g if inside else Scalar[dt](0))


# ── observations ────────────────────────────────────────────────────────────


@always_inline
def sensed[dt: DType](
    tab: FP[dt], q: FP[dt], v: FP[dt], pelvis: Q4[dt], action: FP[dt],
    obs: FP[dt],
):
    """What perfect sensors say and the action taken (93): the joints from
    their pose of action 0, their velocities / 5, the pelvis's angular velocity
    / 2, gravity in the pelvis's axes (`pelvis`: its quaternion), the action.
    Every task of this robot reads its sensors through this."""
    for j in range(JOY_NU):
        obs[unsafe_offset=j] = (
            q[unsafe_offset=7 + j] - tab[unsafe_offset=TAB_Q0 + j]
        )
        obs[unsafe_offset=JOY_NU + j] = v[unsafe_offset=6 + j] * Scalar[dt](0.2)
        obs[unsafe_offset=2 * JOY_NU + 6 + j] = action[unsafe_offset=j]
    var g = gravity(pelvis)
    for i in range(3):
        obs[unsafe_offset=2 * JOY_NU + i] = v[unsafe_offset=3 + i] / 2
        obs[unsafe_offset=2 * JOY_NU + 3 + i] = g[i]


@always_inline
def sensed_vjp[dt: DType](
    pelvis: Q4[dt], g: FP[dt], g_q: FP[dt], g_v: FP[dt], g_action: FP[dt]
) -> Q4[dt]:
    """Adds to the last three; returns what `pelvis` gets."""
    for j in range(JOY_NU):
        g_q[unsafe_offset=7 + j] += g[unsafe_offset=j]
        g_v[unsafe_offset=6 + j] += g[unsafe_offset=JOY_NU + j] * Scalar[dt](
            0.2
        )
        g_action[unsafe_offset=j] += g[unsafe_offset=2 * JOY_NU + 6 + j]
    for i in range(3):
        g_v[unsafe_offset=3 + i] += g[unsafe_offset=2 * JOY_NU + i] / 2
    return gravity_vjp(pelvis, _vec(g, 2 * JOY_NU + 3))


@always_inline
def proprio[dt: DType](
    tab: FP[dt], q: FP[dt], v: FP[dt], task: FP[dt], action: FP[dt], obs: FP[dt]
):
    """What the robot's sensors say and the action it took (93), no noise."""
    sensed(tab, q, v, _quat(q), action, obs)
    for j in range(JOY_NU):
        obs[unsafe_offset=j] += task[unsafe_offset=T_BIAS + j]


@always_inline
def proprio_noise[dt: DType](i: Int) -> Scalar[dt]:
    """The largest error of reading `i`."""
    if i < JOY_NU:
        return 0.01
    if i < 2 * JOY_NU:
        return 0.1
    if i < 2 * JOY_NU + 3:
        return 0.1
    if i < 2 * JOY_NU + 6:
        return 0.05
    return 0


@always_inline
def proprio_vjp[dt: DType](
    q: FP[dt], g: FP[dt], g_q: FP[dt], g_v: FP[dt], g_action: FP[dt]
):
    _add_quat(g_q, sensed_vjp(_quat(q), g, g_q, g_v, g_action))


@always_inline
def goal[dt: DType](task: FP[dt], obs: FP[dt]) where dt.is_floating_point():
    """The command, the clock and the gait it asks for (8). All zero at rest."""
    var cmd = task.unsafe_offset(T_CMD)
    for i in range(JOY_GOAL):
        obs[unsafe_offset=i] = 0
    if not is_walking(cmd):
        return
    obs[unsafe_offset=0] = cmd[unsafe_offset=0]
    obs[unsafe_offset=1] = cmd[unsafe_offset=1] * 2
    obs[unsafe_offset=2] = cmd[unsafe_offset=2]
    var angle = Scalar[dt](6.283185307179586) * task[unsafe_offset=T_PHASE]
    obs[unsafe_offset=3] = sin(angle)
    obs[unsafe_offset=4] = cos(angle)
    var gait = gait_of(cmd, task.unsafe_offset(T_MULT))
    obs[unsafe_offset=5] = (gait.cadence - Scalar[dt](1.9)) / Scalar[dt](0.3)
    obs[unsafe_offset=6] = (gait.lift - Scalar[dt](0.07)) / Scalar[dt](0.03)
    obs[unsafe_offset=7] = (gait.double - Scalar[dt](0.15)) / Scalar[dt](0.1)


comptime _C_ROOT: Int = JOY_PROPRIO + JOY_GOAL
comptime _C_CONTEXT: Int = _C_ROOT + 4
comptime _C_VAVG: Int = _C_CONTEXT + JOY_CONTEXT


@always_inline
def critic_obs[dt: DType](
    tab: FP[dt], q: FP[dt], v: FP[dt], task: FP[dt], prev: FP[dt], obs: FP[dt]
) where dt.is_floating_point():
    """What the critic is told (170): more than the robot knows, and clean.
    `prev` is the last action taken."""
    proprio(tab, q, v, task, prev, obs)
    goal(task, obs.unsafe_offset(JOY_PROPRIO))
    var h = heading(_quat(q))
    obs[unsafe_offset=_C_ROOT] = (
        q[unsafe_offset=2] - tab[unsafe_offset=TAB_STAND_Z]
    )
    obs[unsafe_offset=_C_ROOT + 1] = h.along(
        v[unsafe_offset=0], v[unsafe_offset=1]
    )
    obs[unsafe_offset=_C_ROOT + 2] = h.across(
        v[unsafe_offset=0], v[unsafe_offset=1]
    )
    obs[unsafe_offset=_C_ROOT + 3] = v[unsafe_offset=2]
    var c = obs.unsafe_offset(_C_CONTEXT)
    c[unsafe_offset=0] = (
        task[unsafe_offset=T_FRICTION] - Scalar[dt](0.75)
    ) / Scalar[dt](0.45)
    for j in range(JOY_NU):
        c[unsafe_offset=1 + j] = task[unsafe_offset=T_BIAS + j] * 100
        c[unsafe_offset=4 + JOY_NU + j] = (
            task[unsafe_offset=T_KP + j] - 1
        ) * 5
    for i in range(3):
        c[unsafe_offset=1 + JOY_NU + i] = task[unsafe_offset=T_COM + i] * 20
    c[unsafe_offset=4 + 2 * JOY_NU] = task[unsafe_offset=T_DELAY]
    obs[unsafe_offset=_C_VAVG] = task[unsafe_offset=T_VAVG]
    obs[unsafe_offset=_C_VAVG + 1] = task[unsafe_offset=T_VAVG + 1]


@always_inline
def critic_obs_vjp[dt: DType](
    q: FP[dt], v: FP[dt], task: FP[dt], g: FP[dt],
    g_q: FP[dt], g_v: FP[dt], g_prev: FP[dt], g_lag: FP[dt],
) where dt.is_floating_point():
    """`g_lag` (2): of the position `T_LAG` steps back."""
    proprio_vjp(q, g, g_q, g_v, g_prev)
    g_q[unsafe_offset=2] += g[unsafe_offset=_C_ROOT]
    g_v[unsafe_offset=2] += g[unsafe_offset=_C_ROOT + 3]
    _planar_vjp(
        q, v, g[unsafe_offset=_C_ROOT + 1], g[unsafe_offset=_C_ROOT + 2], g_q,
        g_v,
    )
    _vavg_vjp(
        q, task, g[unsafe_offset=_C_VAVG], g[unsafe_offset=_C_VAVG + 1], g_q,
        g_lag,
    )


@always_inline
def _planar_vjp[dt: DType](
    q: FP[dt], v: FP[dt], g0: Scalar[dt], g1: Scalar[dt], g_q: FP[dt],
    g_v: FP[dt],
) where dt.is_floating_point():
    """Of the planar velocity in the heading frame."""
    _add_quat(
        g_q, yaw_vjp(_quat(q), planar_back(heading(_quat(q)), v, g0, g1, g_v))
    )


@always_inline
def planar_back[dt: DType](
    h: Heading[dt], v: FP[dt], g0: Scalar[dt], g1: Scalar[dt], g_v: FP[dt]
) -> Scalar[dt]:
    """From the planar velocity along and across `h`: adds to `g_v`, returns
    what the heading's angle gets."""
    var x = v[unsafe_offset=0]
    var y = v[unsafe_offset=1]
    g_v[unsafe_offset=0] += h.c * g0 - h.s * g1
    g_v[unsafe_offset=1] += h.s * g0 + h.c * g1
    return g0 * h.across(x, y) - g1 * h.along(x, y)


# ── between two steps ───────────────────────────────────────────────────────


@always_inline
def advance[dt: DType](
    q: FP[dt], v: FP[dt], push: FP[dt], cmd: FP[dt], mult: FP[dt],
    task: FP[dt], path: FP[dt],
) where dt.is_floating_point():
    """After the physics: the push (world vx, vy, yaw rate; zeros for none) goes
    into `v`, the command held from now on is `cmd` with the gait `mult`, the
    clock moves, and so does the path (`[JOY_PATH, 2]`, a ring)."""
    v[unsafe_offset=0] += push[unsafe_offset=0]
    v[unsafe_offset=1] += push[unsafe_offset=1]
    var down = gravity(_quat(q))
    for i in range(3):
        v[unsafe_offset=3 + i] -= push[unsafe_offset=2] * down[i]
        task[unsafe_offset=T_PUSH + i] = push[unsafe_offset=i]
    var held = True
    for i in range(3):
        if abs(
            cmd[unsafe_offset=i] - task[unsafe_offset=T_CMD + i]
        ) > Scalar[dt](1e-6):
            held = False
    for i in range(3):
        task[unsafe_offset=T_CMD + i] = cmd[unsafe_offset=i]
        task[unsafe_offset=T_MULT + i] = mult[unsafe_offset=i]
    task[unsafe_offset=T_SINCE] = (
        task[unsafe_offset=T_SINCE] + 1 if held else Scalar[dt](0)
    )
    var period = gait_of(cmd, mult).period()
    var phase = Scalar[dt](0)
    if is_walking(cmd):
        phase = task[unsafe_offset=T_PHASE] + Scalar[dt](JOY_DT) / period
        if phase >= 1:
            phase -= 1
    task[unsafe_offset=T_PHASE] = phase

    var head = (Int(task[unsafe_offset=T_HEAD]) + 1) % JOY_PATH
    path[unsafe_offset=head * 2] = q[unsafe_offset=0]
    path[unsafe_offset=head * 2 + 1] = q[unsafe_offset=1]
    var count = min(Int(task[unsafe_offset=T_COUNT]) + 1, JOY_PATH - 1)
    # a stride back, or as far as the episode goes. A stride is 0.77 s to
    # 1.54 s long, so this is between 38 and 77 steps
    var lag = min(Int(period / Scalar[dt](JOY_DT) + Scalar[dt](0.5)), count)
    var then = (head - lag + JOY_PATH) % JOY_PATH
    var by = Scalar[dt](1) / (Scalar[dt](lag) * Scalar[dt](JOY_DT))
    var dx = (q[unsafe_offset=0] - path[unsafe_offset=then * 2]) * by
    var dy = (q[unsafe_offset=1] - path[unsafe_offset=then * 2 + 1]) * by
    var h = heading(_quat(q))
    task[unsafe_offset=T_HEAD] = Scalar[dt](head)
    task[unsafe_offset=T_COUNT] = Scalar[dt](count)
    task[unsafe_offset=T_LAG] = Scalar[dt](lag)
    task[unsafe_offset=T_VAVG] = h.along(dx, dy)
    task[unsafe_offset=T_VAVG + 1] = h.across(dx, dy)


@always_inline
def push_vjp[dt: DType](q: FP[dt], task: FP[dt], g_q: FP[dt], g_v: FP[dt]):
    """From the cotangent of the state after the push to the one before it: the
    velocity's is the same, the pelvis's turn gets what the yaw push did."""
    var by = -task[unsafe_offset=T_PUSH + 2]
    _add_quat(g_q, gravity_vjp(_quat(q), _vec(g_v, 3) * by))


@always_inline
def _vavg_vjp[dt: DType](
    q: FP[dt], task: FP[dt], g0: Scalar[dt], g1: Scalar[dt], g_q: FP[dt],
    g_lag: FP[dt],
) where dt.is_floating_point():
    var h = heading(_quat(q))
    var by = Scalar[dt](1) / (task[unsafe_offset=T_LAG] * Scalar[dt](JOY_DT))
    var x = (h.c * g0 - h.s * g1) * by
    var y = (h.s * g0 + h.c * g1) * by
    g_q[unsafe_offset=0] += x
    g_q[unsafe_offset=1] += y
    g_lag[unsafe_offset=0] -= x
    g_lag[unsafe_offset=1] -= y
    _add_quat(
        g_q,
        yaw_vjp(
            _quat(q),
            g0 * task[unsafe_offset=T_VAVG + 1]
            - g1 * task[unsafe_offset=T_VAVG],
        ),
    )


@always_inline
def is_steady[dt: DType](task: FP[dt]) -> Bool where dt.is_floating_point():
    """Walking, and for a stride or more on the same command."""
    var cmd = task.unsafe_offset(T_CMD)
    return is_walking(cmd) and task[unsafe_offset=T_SINCE] * Scalar[dt](
        JOY_DT
    ) >= gait_of(cmd, task.unsafe_offset(T_MULT)).period()


@always_inline
def has_ended[dt: DType](tab: FP[dt], q: FP[dt], v: FP[dt]) -> Bool:
    """Fallen, or thrown. A state that is not a number has ended too."""
    var dz = abs(q[unsafe_offset=2] - tab[unsafe_offset=TAB_STAND_Z])
    var lean = abs(gravity(_quat(q))[2] + 1)
    if not (dz <= Scalar[dt](TERM_HEIGHT) and lean <= Scalar[dt](TERM_TILT)):
        return True
    for i in range(JOY_NV):
        if not (abs(v[unsafe_offset=i]) <= Scalar[dt](MAX_SPEED)):
            return True
    for i in range(JOY_NQ):
        if not (abs(q[unsafe_offset=i]) < Scalar[dt](1e30)):
            return True
    return False


# ── the bodies ──────────────────────────────────────────────────────────────


@always_inline
def _bodies[dt: DType](
    tree: FP[dt], q: FP[dt], v: FP[dt], work: FP[dt]
) where dt.is_floating_point():
    tree_fk[dt, JOY_NB](
        tree, q, v, work.unsafe_offset(_W_POS), work.unsafe_offset(_W_QUAT),
        work.unsafe_offset(_W_LIN), work.unsafe_offset(_W_ANG),
    )


@always_inline
def _body_quat[dt: DType](work: FP[dt], body: Int) -> Q4[dt]:
    var p = work.unsafe_offset(_W_QUAT + body * 4)
    return Q4[dt](
        p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2],
        p[unsafe_offset=3],
    )


@always_inline
def _add_body_quat[dt: DType](work: FP[dt], body: Int, g: Q4[dt]):
    for i in range(4):
        work[unsafe_offset=_W_GQUAT + body * 4 + i] += g[i]


@always_inline
def _on_body[dt: DType](work: FP[dt], body: Int, p: Q4[dt]) -> Q4[dt]:
    """A point of a body, in the world."""
    return _vec(work, _W_POS + body * 3) + qapply(_body_quat(work, body), p)


@always_inline
def _on_body_vjp[dt: DType](work: FP[dt], body: Int, p: Q4[dt], g: Q4[dt]):
    _add_vec(work, _W_GPOS + body * 3, g)
    _add_body_quat(work, body, qapply_vjp(_body_quat(work, body), p, g)[0])


@always_inline
def _sole_low[dt: DType](
    tab: FP[dt], work: FP[dt], side: Int
) -> Tuple[Scalar[dt], Int]:
    """The height of the sole's lowest point, and which of its points it is."""
    var low = Scalar[dt](1e30)
    var at = 0
    for i in range(SOLE_POINTS):
        var p = tab.unsafe_offset(TAB_SOLE + (side * SOLE_POINTS + i) * 4)
        var z = _on_body(work, _foot(side), _vec(p, 0))[2] - p[unsafe_offset=3]
        if z < low:
            low = z
            at = i
    return (low, at)


@always_inline
def _nearest[dt: DType](
    p1: Q4[dt], q1: Q4[dt], p2: Q4[dt], q2: Q4[dt]
) -> Tuple[Scalar[dt], Scalar[dt]]:
    """Where two segments are nearest, as parts of their lengths (Ericson,
    Real-Time Collision Detection 5.1.9)."""
    var d1 = q1 - p1
    var d2 = q2 - p2
    var r = p1 - p2
    var a = (d1 * d1).reduce_add() + Scalar[dt](1e-9)
    var e = (d2 * d2).reduce_add() + Scalar[dt](1e-9)
    var b = (d1 * d2).reduce_add()
    var c = (d1 * r).reduce_add()
    var f = (d2 * r).reduce_add()

    def unit(x: Scalar[dt]) -> Scalar[dt]:
        return max(Scalar[dt](0), min(Scalar[dt](1), x))

    if e < Scalar[dt](1e-8):  # a sphere
        return (unit(-c / a), Scalar[dt](0))
    var s = unit((b * f - c * e) / max(a * e - b * b, Scalar[dt](1e-6) * a * e))
    var t = (b * s + f) / e
    if t < 0:
        return (unit(-c / a), Scalar[dt](0))
    if t > 1:
        return (unit((b - c) / a), Scalar[dt](1))
    return (s, t)


# ── the reward ──────────────────────────────────────────────────────────────


def reward[
    dt: DType, GRAD: Bool
](
    tab: FP[dt], tree: FP[dt], q: FP[dt], v: FP[dt], action: FP[dt],
    prev: FP[dt], task: FP[dt], terms: FP[dt], work: FP[dt],
    g_q: FP[dt], g_v: FP[dt], g_action: FP[dt], g_prev: FP[dt], g_lag: FP[dt],
) -> Scalar[dt] where dt.is_floating_point():
    """Of reaching `(q, v)` with `action` after `prev`, `task` being the state
    that `advance` left. `terms` (`JOY_TERMS`) gets each term with its weight.

    With GRAD, its gradient is ADDED to the last five (`g_lag` as in
    `critic_obs_vjp`); without, they are not touched. Value and gradient are one
    function so that neither can change alone. `work`: `JOY_WORK` numbers.

    The four arm terms keep the original's stopped gradients: the hips are not
    pulled by the arms' swing, nor the shoulders by the elbows'."""
    comptime S = Scalar[dt]
    var w = tab.unsafe_offset(TAB_WEIGHT)
    var cmd = task.unsafe_offset(T_CMD)
    var walk = is_walking(cmd)
    var gait = gait_of(cmd, task.unsafe_offset(T_MULT))
    var rq = _quat(q)
    var h = heading(rq)
    var down = gravity(rq)
    _bodies(tree, q, v, work)
    comptime if GRAD:
        for i in range(_W_GPOS, _W_GQ):
            work[unsafe_offset=i] = 0
        for i in range(_W_GENDS, JOY_WORK):
            work[unsafe_offset=i] = 0
    for i in range(JOY_TERMS):
        terms[unsafe_offset=i] = 0
    var g_yaw = S(0)  # of everything seen in the heading frame
    var g_down = Q4[dt](0)  # of gravity in the pelvis

    # velocity against the command
    var along = h.along(v[unsafe_offset=0], v[unsafe_offset=1])
    var across = h.across(v[unsafe_offset=0], v[unsafe_offset=1])
    var ex = cmd[unsafe_offset=0] - along
    var ey = cmd[unsafe_offset=1] - across
    var e_v = ex * ex + ey * ey
    var speed = sqrt(
        cmd[unsafe_offset=0] * cmd[unsafe_offset=0]
        + cmd[unsafe_offset=1] * cmd[unsafe_offset=1]
    )
    var turn = abs(cmd[unsafe_offset=2])
    var t_lin = w[unsafe_offset=R_LIN] * exp(-e_v / S(0.0625))
    terms[unsafe_offset=R_LIN] = t_lin
    var width = min(S(0.03) + S(0.25) * speed, S(0.08))
    width = width * width
    var steady = is_steady(task)
    var mx = cmd[unsafe_offset=0] - task[unsafe_offset=T_VAVG]
    var my = cmd[unsafe_offset=1] - task[unsafe_offset=T_VAVG + 1]
    var t_fine = w[unsafe_offset=R_LIN_FINE] * exp(
        -(mx * mx + my * my if steady else e_v) / width
    )
    terms[unsafe_offset=R_LIN_FINE] = t_fine
    # the yaw rate about the vertical: minus gravity times the body's own rate
    var rate = _vec(v, 3)
    var ew = cmd[unsafe_offset=2] + (down * rate).reduce_add()
    var t_yaw = w[unsafe_offset=R_YAW] * exp(-ew * ew / S(0.09))
    terms[unsafe_offset=R_YAW] = t_yaw
    var narrow = min(S(0.05) + S(0.25) * turn, S(0.1))
    narrow = narrow * narrow
    var t_yaw_fine = w[unsafe_offset=R_YAW_FINE] * exp(-ew * ew / narrow)
    terms[unsafe_offset=R_YAW_FINE] = t_yaw_fine
    comptime if GRAD:
        # d(term)/d(along) = term * 2 e / width
        var by = 2 * t_lin / S(0.0625)
        if steady:
            var m = 2 * t_fine / width
            _vavg_vjp(q, task, m * mx, m * my, g_q, g_lag)
        else:
            by += 2 * t_fine / width
        _planar_vjp(q, v, by * ex, by * ey, g_q, g_v)
        var gw = -2 * ew * (t_yaw / S(0.09) + t_yaw_fine / narrow)
        g_down += rate * gw
        _add_vec(g_v, 3, down * gw)

    # posture
    var torso = _body_quat(work, _TORSO)
    var lean = gravity(torso)
    var t_up = w[unsafe_offset=R_UPRIGHT] * exp(
        -(lean[0] * lean[0] + lean[1] * lean[1]) / S(0.0225)
    )
    terms[unsafe_offset=R_UPRIGHT] = t_up
    var dz = q[unsafe_offset=2] - tab[unsafe_offset=TAB_STAND_Z]
    var t_height = w[unsafe_offset=R_HEIGHT] * exp(-dz * dz / S(0.0064))
    terms[unsafe_offset=R_HEIGHT] = t_height
    var e_leg = S(0)
    var e_upper = S(0)
    for j in range(JOY_NU):
        var e = q[unsafe_offset=7 + j] - tab[unsafe_offset=TAB_Q0 + j]
        if j < _N_LEG:
            e_leg += e * e
        else:
            e_upper += e * e
    var k_upper = S(1) / (S(JOY_NU - _N_LEG) * S(0.0625))
    var k_leg = S(1) / (S(_N_LEG) * (S(0.25) if walk else S(0.0225)))
    var t_upper = S(0) if walk else (
        w[unsafe_offset=R_POSE_UPPER] * exp(-e_upper * k_upper)
    )
    var t_leg = w[unsafe_offset=R_POSE_LEG] * exp(-e_leg * k_leg)
    terms[unsafe_offset=R_POSE_UPPER] = t_upper
    terms[unsafe_offset=R_POSE_LEG] = t_leg
    comptime if GRAD:
        var by = -2 * t_up / S(0.0225)
        _add_body_quat(
            work, _TORSO,
            gravity_vjp(torso, Q4[dt](lean[0] * by, lean[1] * by, 0, 0)),
        )
        g_q[unsafe_offset=2] -= 2 * t_height * dz / S(0.0064)
        for j in range(JOY_NU):
            var e = q[unsafe_offset=7 + j] - tab[unsafe_offset=TAB_Q0 + j]
            g_q[unsafe_offset=7 + j] -= 2 * e * (
                t_leg * k_leg if j < _N_LEG else t_upper * k_upper
            )

    # feet
    var share = gait.stance()
    var up = S(1)  # both feet off the floor
    var other = S(1)  # the part of it of the foot before
    var need = min(speed / S(0.3) + turn / S(0.6), S(1)) if walk else S(0)
    for side in range(2):
        var b = _foot(side)
        var z = work[unsafe_offset=_W_POS + b * 3 + 2] - (
            tab[unsafe_offset=TAB_FOOT_Z]
        )
        var vel = _vec(work, _W_LIN + b * 3)
        var ss = vel[0] * vel[0] + vel[1] * vel[1]
        var sole = _sole_low(tab, work, side)
        var touch = sigmoid((S(0.01) - sole[0]) / S(0.003))
        var g_touch = S(0)
        var g_ss = S(0)
        var g_z = S(0)
        # sliding
        terms[unsafe_offset=R_SLIP] += w[unsafe_offset=R_SLIP] * touch * ss
        g_touch += w[unsafe_offset=R_SLIP] * ss
        g_ss += w[unsafe_offset=R_SLIP] * touch
        # moving while lower than the clock's lift
        var miss = max(gait.lift - z, S(0))
        var pace = sqrt(ss + S(1e-6))
        var k = w[unsafe_offset=R_CLEAR] * need
        terms[unsafe_offset=R_CLEAR] += k * miss * miss * pace
        g_z -= 2 * k * miss * pace
        g_ss += k * miss * miss / (2 * pace)
        # striking the floor
        var near = sigmoid((S(0.04) - z) / S(0.01))
        var fall = max(-vel[2], S(0))
        k = w[unsafe_offset=R_IMPACT]
        terms[unsafe_offset=R_IMPACT] += k * near * fall * fall
        g_z -= k * near * (1 - near) / S(0.01) * fall * fall
        # with the clock
        if walk:
            var p = foot_phase(task[unsafe_offset=T_PHASE], side)
            var stand = stance_of(p, share)
            k = w[unsafe_offset=R_GAIT] / 2
            terms[unsafe_offset=R_GAIT] += k * (
                stand * touch + (1 - stand) * (1 - touch)
            )
            g_touch += k * (2 * stand - 1)
            var e = z - gait.lift * sin(S(3.141592653589793) * swing_of(p, share))
            var t = w[unsafe_offset=R_SWING] / 2 * (1 - stand) * exp(
                -e * e / S(0.0004)
            )
            terms[unsafe_offset=R_SWING] += t
            g_z -= 2 * t * e / S(0.0004)
        up *= 1 - touch
        comptime if GRAD:
            # both feet off the floor: the product's derivative needs the other
            # foot, which for the first one is read again
            if side == 0:
                other = 1 - sigmoid(
                    (S(0.01) - _sole_low(tab, work, 1)[0]) / S(0.003)
                )
            g_touch -= w[unsafe_offset=R_FLIGHT] * other
            other = 1 - touch
            work[unsafe_offset=_W_GPOS + b * 3 + 2] += g_z
            _add_vec(
                work, _W_GLIN + b * 3,
                Q4[dt](
                    2 * g_ss * vel[0], 2 * g_ss * vel[1],
                    -2 * w[unsafe_offset=R_IMPACT] * near * fall, 0,
                ),
            )
            var p = tab.unsafe_offset(
                TAB_SOLE + (side * SOLE_POINTS + sole[1]) * 4
            )
            _on_body_vjp(
                work, b, _vec(p, 0),
                Q4[dt](0, 0, -g_touch * touch * (1 - touch) / S(0.003), 0),
            )
    terms[unsafe_offset=R_FLIGHT] = w[unsafe_offset=R_FLIGHT] * up
    var apart = _vec(work, _W_POS + _foot(0) * 3) - (
        _vec(work, _W_POS + _foot(1) * 3)
    )
    var close = max(S(0.13) - h.across(apart[0], apart[1]), S(0))
    terms[unsafe_offset=R_SEP] = w[unsafe_offset=R_SEP] * close * close
    comptime if GRAD:
        var g = -2 * w[unsafe_offset=R_SEP] * close
        var by = Q4[dt](-h.s * g, h.c * g, 0, 0)
        _add_vec(work, _W_GPOS + _foot(0) * 3, by)
        _add_vec(work, _W_GPOS + _foot(1) * 3, -by)
        g_yaw -= g * h.along(apart[0], apart[1])

    # arms against the body
    for i in range(N_ARM + N_TRUNK):
        var cap = tab.unsafe_offset(TAB_CAPS + i * CAP_REC)
        var b = Int(cap[unsafe_offset=0])
        for k in range(2):
            var p = _on_body(work, b, _vec(cap, 1 + 3 * k))
            for c in range(3):
                work[unsafe_offset=_W_ENDS + i * 6 + 3 * k + c] = p[c]
    for i in range(N_ARM):
        var p1 = _vec(work, _W_ENDS + i * 6)
        var q1 = _vec(work, _W_ENDS + i * 6 + 3)
        for m in range(N_ARM, N_ARM + N_TRUNK):
            var p2 = _vec(work, _W_ENDS + m * 6)
            var q2 = _vec(work, _W_ENDS + m * 6 + 3)
            var st = _nearest(p1, q1, p2, q2)
            var s = st[0]
            var t = st[1]
            var gap = p1 + (q1 - p1) * s - p2 - (q2 - p2) * t
            var far = sqrt((gap * gap).reduce_add() + S(1e-10))
            var radii = tab[unsafe_offset=TAB_CAPS + i * CAP_REC + 7] + (
                tab[unsafe_offset=TAB_CAPS + m * CAP_REC + 7]
            )
            var deep = (S(0.04) - (far - radii)) / S(0.04)
            if deep <= 0:
                continue
            var held = min(deep, S(2))
            terms[unsafe_offset=R_ARM_BODY] += (
                w[unsafe_offset=R_ARM_BODY] * held * held
            )
            comptime if GRAD:
                if deep < 2:
                    # where they are nearest does not move to first order
                    var g = gap * (
                        -2 * w[unsafe_offset=R_ARM_BODY] * held
                        / (S(0.04) * far)
                    )
                    _add_vec(work, _W_GENDS + i * 6, g * (1 - s))
                    _add_vec(work, _W_GENDS + i * 6 + 3, g * s)
                    _add_vec(work, _W_GENDS + m * 6, g * (t - 1))
                    _add_vec(work, _W_GENDS + m * 6 + 3, g * (-t))
    comptime if GRAD:
        for i in range(N_ARM + N_TRUNK):
            var cap = tab.unsafe_offset(TAB_CAPS + i * CAP_REC)
            for k in range(2):
                _on_body_vjp(
                    work, Int(cap[unsafe_offset=0]), _vec(cap, 1 + 3 * k),
                    _vec(work, _W_GENDS + i * 6 + 3 * k),
                )

    # arms, the four that come in late
    var drift = S(0)
    var pelvis = _vec(work, _W_POS)
    var pelvis_v = _vec(work, _W_LIN)
    for side in range(2):
        var b = _hand(side)
        var sign = S(1) if side == 0 else S(-1)
        var d = _vec(work, _W_POS + b * 3) - pelvis
        var out = max(sign * h.across(d[0], d[1]) - S(0.26), S(0)) * 10
        terms[unsafe_offset=R_ARM_WIDE] += w[unsafe_offset=R_ARM_WIDE] * (
            out * out
        )
        var dv = _vec(work, _W_LIN + b * 3) - pelvis_v
        drift += h.across(dv[0], dv[1]) / 2
        comptime if GRAD:
            var g = 20 * w[unsafe_offset=R_ARM_WIDE] * out * sign
            var by = Q4[dt](-h.s * g, h.c * g, 0, 0)
            _add_vec(work, _W_GPOS + b * 3, by)
            _add_vec(work, _W_GPOS, -by)
            g_yaw -= g * h.along(d[0], d[1])
    if walk:
        var kl = w[unsafe_offset=R_ARM_LATERAL]
        terms[unsafe_offset=R_ARM_LATERAL] = kl * drift * drift
        comptime J = 7
        var arms = q[unsafe_offset=J + _SHOULDER_PITCH] - (
            q[unsafe_offset=J + _SHOULDER_PITCH + 7]
        )
        var hips = q[unsafe_offset=J + _HIP_PITCH] - (
            q[unsafe_offset=J + _HIP_PITCH + 6]
        )
        var ks = w[unsafe_offset=R_ARM_SWING]
        var es = (arms + S(0.7) * hips) / S(0.5)
        var xs = exp(-es * es)
        terms[unsafe_offset=R_ARM_SWING] = ks * (1 - xs)
        var elbows = q[unsafe_offset=J + _ELBOW] - (
            q[unsafe_offset=J + _ELBOW + 7]
        )
        var bend = (
            q[unsafe_offset=J + _ELBOW] + q[unsafe_offset=J + _ELBOW + 7]
        ) / 2
        var lead = v[unsafe_offset=6 + _SHOULDER_PITCH] - (
            v[unsafe_offset=6 + _SHOULDER_PITCH + 7]
        )
        var ke = w[unsafe_offset=R_ARM_ELBOW] / 2
        var ed = (elbows - (S(0.5) * arms - S(0.03) * lead)) / S(0.5)
        var em = (bend - S(0.68)) / S(0.3)
        var xd = exp(-ed * ed)
        var xm = exp(-em * em)
        terms[unsafe_offset=R_ARM_ELBOW] = ke * (2 - xd - xm)
        comptime if GRAD:
            for side in range(2):
                var b = _hand(side)
                var dv = _vec(work, _W_LIN + b * 3) - pelvis_v
                var g = kl * drift  # 2 drift, times a half for each hand
                var by = Q4[dt](-h.s * g, h.c * g, 0, 0)
                _add_vec(work, _W_GLIN + b * 3, by)
                _add_vec(work, _W_GLIN, -by)
                g_yaw -= g * h.along(dv[0], dv[1])
            var gs = ks * xs * 2 * es / S(0.5)
            g_q[unsafe_offset=J + _SHOULDER_PITCH] += gs
            g_q[unsafe_offset=J + _SHOULDER_PITCH + 7] -= gs
            var gd = ke * xd * 2 * ed / S(0.5)
            var gm = ke * xm * em / S(0.3)
            g_q[unsafe_offset=J + _ELBOW] += gd + gm
            g_q[unsafe_offset=J + _ELBOW + 7] += gm - gd

    # motors
    for j in range(JOY_NU):
        var qj = q[unsafe_offset=7 + j]
        var vj = v[unsafe_offset=6 + j]
        var kp = tab[unsafe_offset=TAB_KP + j]
        var kd = tab[unsafe_offset=TAB_KD + j]
        var most = tab[unsafe_offset=TAB_EFFORT + j]
        var stiff = task[unsafe_offset=T_KP + j]
        var a = action[unsafe_offset=j]
        # the torque that this action would ask for here, late or not
        var tau = kp * (setpoint(tab, j, qj, stiff, a) - qj) - kd * vj
        var over = max(abs(tau) / most - S(0.8), S(0))
        terms[unsafe_offset=R_TORQUE] += w[unsafe_offset=R_TORQUE] * over * over
        var da = a - prev[unsafe_offset=j]
        terms[unsafe_offset=R_RATE] += w[unsafe_offset=R_RATE] * da * da
        var past = max(qj - tab[unsafe_offset=TAB_SOFT_HI + j], S(0))
        var under = max(tab[unsafe_offset=TAB_SOFT_LO + j] - qj, S(0))
        terms[unsafe_offset=R_LIMIT] += w[unsafe_offset=R_LIMIT] * (
            past + under
        )
        comptime if GRAD:
            var g = 2 * w[unsafe_offset=R_TORQUE] * over / most
            if tau < 0:
                g = -g
            var back = setpoint_vjp(tab, j, qj, stiff, a, kp * g)
            g_q[unsafe_offset=7 + j] += back[0] - kp * g
            g_v[unsafe_offset=6 + j] -= kd * g
            g_action[unsafe_offset=j] += back[1]
            var r = 2 * w[unsafe_offset=R_RATE] * da
            g_action[unsafe_offset=j] += r
            g_prev[unsafe_offset=j] -= r
            if past > 0:
                g_q[unsafe_offset=7 + j] += w[unsafe_offset=R_LIMIT]
            if under > 0:
                g_q[unsafe_offset=7 + j] -= w[unsafe_offset=R_LIMIT]

    # near the bounds that end the episode
    var near = near_end(w[unsafe_offset=R_ENDING], dz, down[2] + 1)
    terms[unsafe_offset=R_ENDING] = near[0]
    comptime if GRAD:
        g_q[unsafe_offset=2] += near[1]
        g_down += Q4[dt](0, 0, near[2], 0)
        _add_quat(g_q, gravity_vjp(rq, g_down))
        _add_quat(g_q, yaw_vjp(rq, g_yaw))
        var bq = work.unsafe_offset(_W_GQ)
        var bv = work.unsafe_offset(_W_GV)
        tree_fk_vjp[dt, JOY_NB, JOY_NQ, JOY_NV](
            tree, q, v, work.unsafe_offset(_W_POS),
            work.unsafe_offset(_W_QUAT), work.unsafe_offset(_W_ANG),
            work.unsafe_offset(_W_GPOS), work.unsafe_offset(_W_GQUAT),
            work.unsafe_offset(_W_GLIN), work.unsafe_offset(_W_GANG), bq, bv,
        )
        for i in range(JOY_NQ):
            g_q[unsafe_offset=i] += bq[unsafe_offset=i]
        for i in range(JOY_NV):
            g_v[unsafe_offset=i] += bv[unsafe_offset=i]

    var total = S(0)
    for i in range(JOY_TERMS):
        total += terms[unsafe_offset=i]
    return total


# ── left and right ──────────────────────────────────────────────────────────


@always_inline
def mirror_joints[dt: DType](tab: FP[dt], x: FP[dt], image: FP[dt]):
    for j in range(JOY_NU):
        image[unsafe_offset=j] = tab[unsafe_offset=TAB_SIGN + j] * x[
            unsafe_offset=Int(tab[unsafe_offset=TAB_PERM + j])
        ]


@always_inline
def mirror_proprio[dt: DType](tab: FP[dt], x: FP[dt], image: FP[dt]):
    """What a robot that is this one's image in a mirror would read."""
    mirror_joints(tab, x, image)
    mirror_joints(tab, x.unsafe_offset(JOY_NU), image.unsafe_offset(JOY_NU))
    for i in range(3):
        var s = Scalar[dt](1) if i == 1 else Scalar[dt](-1)
        var at = 2 * JOY_NU + i
        image[unsafe_offset=at] = s * x[unsafe_offset=at]
        image[unsafe_offset=at + 3] = -s * x[unsafe_offset=at + 3]
    mirror_joints(
        tab, x.unsafe_offset(2 * JOY_NU + 6), image.unsafe_offset(2 * JOY_NU + 6)
    )


@always_inline
def mirror_goal[dt: DType](x: FP[dt], image: FP[dt]):
    for i in range(JOY_GOAL):
        var s = Scalar[dt](-1) if i >= 1 and i <= 4 else Scalar[dt](1)
        image[unsafe_offset=i] = s * x[unsafe_offset=i]
