"""The G1 and a box along a clip of the two: what one world observes, what it
is paid, when it ends, and the derivatives of all three.

After NablaPO's "hoi" task (`tasks/hoi/env.py`, `blocks.py`, `geometry.py`;
github.com/sailab-ai/NablaPO at e5ff5c1, Apache-2.0), with the options of its
demo `configs/demos/hoi_box.toml`: the robot walks to a 2 kg box, lifts it and
carries it, following OmniRetarget's `sub12_largebox_036_original`. Held
against that code by `tests/envs/test_g1_hoi_task.mojo`.

A world's state is `(qpos, qvel)` of the scene (`unitree_g1_mjlab_hoi.xml`: the
robot, then the box's free joint), the frame of the clip it is at, the action
it took last AS APPLIED, and what its last step's contacts were. Nothing here
steps the physics.

- An ACTION moves the setpoints around the NEXT frame's joints (`hoi_base`,
  `hoi_ctrl`), by a quarter of what full effort is worth; what was applied
  (`hoi_applied`) differs from the action where a setpoint met its bound, and
  it is the applied one that the robot is told and that the rate term counts.
- `hoi_derive` is called once on a state, and fills `work`: the bodies, and
  the distance of each of the eleven arm and trunk shapes to the box. Every
  other function here reads `work`.
- The observations: `sensed` (the joystick's, 93) with a history that the
  environment keeps; `hoi_actor` (27: the box in the torso's frame, its
  velocity, the distances, the hands' force on it); `hoi_goal` (786: ten
  frames of the reference, the torso's reference orientation, the box's
  reference at five frames, the reference's contacts at five); `hoi_critic`
  (918: all of it clean, and `hoi_state`).
- `hoi_reward`: twelve terms (`R_*`), with their weights and the step.
- `hoi_ended`, `hoi_over`, `hoi_miss`.

DERIVATIVES. Each `_vjp` ADDS: what goes straight to `qpos`, `qvel` or an
action into the `g_*` it is given, what goes through a body or the box into
`work`. Then ONE `hoi_pull` brings `work`'s part to `g_q` and `g_v`:

    hoi_clear(work)
    hoi_reward[dt, True](...); hoi_actor_vjp(...); ...
    hoi_pull(tab, tree, q, v, work, g_q, g_v)     # and `work` is to be cleared

`g_q` is by `qpos` (43): the environment turns it to the dofs' directions.

NO DERIVATIVE, as in the original: whether a pair is in contact (a step of the
distance, so the contact term pays for a state and does not pull towards it),
the force in the observation (the engine's contact output), and where on a
capsule's axis the box is nearest (held while the distance is differentiated).

The original's smooth stand-in for the ending (`survival`) is not here: only
its `fail_penalty` reads it, and the demo does not use it.
"""

from std.math import abs, atan2, exp, sqrt

from noeira.envs.g1_joystick.task import (
    CAP_REC, Heading, JOY_DT, JOY_HIST, JOY_NB, JOY_NQ, JOY_NU, JOY_NV,
    JOY_PROPRIO, TAB_HI, TAB_LO, TAB_Q0, TAB_SCALE, TAB_SERVO_END, TAB_SOFT_HI,
    TAB_SOFT_LO, TERM_HEIGHT, TERM_TILT, capsule_ends, gravity, gravity_vjp,
    heading, near_end, planar_back, sensed, sensed_vjp, servo_rows, yaw_vjp,
)
from noeira.envs.robots.unitree_g1_mjlab_hoi_xml import (
    G1H_BOX_BODY, G1H_BOX_QPOS, G1H_BOX_QVEL,
)
from noeira.physics3d.constants import GEOM_BOX, GEOM_CAPSULE, GEOM_SPHERE
from noeira.physics3d.fields import DimsLike, Model
from noeira.physics3d.gpu.constants import (
    GEOM_IDX_BODY, GEOM_IDX_CONTYPE, GEOM_IDX_HALF_X, GEOM_IDX_POS_X,
    GEOM_IDX_QUAT_W, GEOM_IDX_QUAT_X, GEOM_IDX_QUAT_Y, GEOM_IDX_QUAT_Z,
    GEOM_IDX_TYPE, MODEL_GEOM_SIZE,
)
from noeira.physics3d.kinematics.tree_fk import (
    FP, Q4, dot3, fk_table, qapply, qapply_vjp, tree_fk, tree_fk_vjp,
)

from .clip import CLIP_NQ, CLIP_NV, HoiClip

comptime HOI_NQ: Int = 43
comptime HOI_NV: Int = 41
comptime HOI_DT: Float64 = JOY_DT
comptime HOI_BODIES: Int = 14  # that the reward follows
comptime HOI_ANCHOR: Int = 7  # of them, the torso
comptime HOI_PAIRS: Int = 11  # shapes of the robot whose distance to the box counts
comptime HOI_FUT: Int = 10  # frames of the reference in the goal
comptime HOI_AHEAD: Int = 5  # frames of the box's reference: 0, 2, 4, 8, 16 on
comptime HOI_FRAME_GOAL: Int = 68
comptime HOI_ACTOR: Int = 15 + HOI_PAIRS + 1
comptime HOI_GOAL: Int = (
    HOI_FUT * HOI_FRAME_GOAL + 6 + HOI_AHEAD * 9 + HOI_AHEAD * HOI_PAIRS
)
comptime HOI_STATE: Int = 12
comptime HOI_CRITIC: Int = JOY_PROPRIO + HOI_GOAL + HOI_ACTOR + HOI_STATE
comptime HOI_HIST: Int = JOY_HIST

comptime LABEL_DIST: Float64 = 0.03  # a pair nearer than this is in contact
comptime TERM_BOX: Float64 = 0.5  # m from its reference: the episode ends
comptime TERM_BOX_TILT: Float64 = 0.7853981633974483  # 45 degrees
comptime MAX_REACH: Float64 = 1e3  # m or rad: a step that ends farther is refused (ours)
comptime MAX_SPEED: Float64 = 1e3  # of any dof: the step is refused
comptime RESET_MIN_DIST: Float64 = 0.005  # a start frame is clear of the box
comptime _DIST_LO: Float64 = -0.05  # what the policy is told of a distance
comptime _DIST_HI: Float64 = 0.3
comptime _PI: Float64 = 3.141592653589793

# ── the reward's terms ──────────────────────────────────────────────────────
comptime R_BODY_POS: Int = 0  # the bodies about the torso, turned to its heading
comptime R_BODY_ORI: Int = 1
comptime R_BODY_LIN: Int = 2
comptime R_BODY_ANG: Int = 3
comptime R_ROOT_POS: Int = 4  # the torso
comptime R_ROOT_ORI: Int = 5
comptime R_RATE: Int = 6  # of the action as applied
comptime R_LIMIT: Int = 7
comptime R_CONTACT: Int = 8  # the pairs in contact are the reference's
comptime R_OBJECT_POS: Int = 9
comptime R_OBJECT_ORI: Int = 10
comptime R_ENDING: Int = 11  # near the bounds that end an episode
comptime HOI_TERMS: Int = 12


def hoi_term_name(i: Int) -> String:
    var names: List[String] = [
        "body_pos", "body_ori", "body_lin_vel", "body_ang_vel", "root_pos",
        "root_ori", "action_rate", "joint_limit", "contact", "object_pos",
        "object_ori", "ending",
    ]
    return names[i]


def hoi_weight(i: Int) -> Float64:
    """Of a term, a second. The last is the original's `termination_penalty`
    technique (weight 2, offsets 0.08 m and 0.1)."""
    var w: List[Float64] = [
        1.0, 1.0, 1.0, 1.0, 0.5, 0.5, -0.1, -2.0, 0.5, 1.0, 0.5, -2.0,
    ]
    return w[i]


def hoi_max_reward() -> Float64:
    """What a step can pay at most."""
    var total = 0.0
    for i in range(HOI_TERMS):
        total += HOI_DT * max(hoi_weight(i), 0.0)
    return total


@always_inline
def _std2[dt: DType](i: Int) -> Scalar[dt]:
    """The square of a tracking term's width."""
    if i == R_BODY_POS or i == R_ROOT_POS:
        return 0.09
    if i == R_BODY_ORI or i == R_ROOT_ORI:
        return 0.16
    if i == R_BODY_LIN:
        return 1.0
    return 3.14 * 3.14


comptime _OBJECT_STD2: Float64 = 0.15 * 0.15
comptime _OBJECT_ORI_STD2: Float64 = 0.4 * 0.4

# ── the table of the robot and the box ──────────────────────────────────────
comptime H_BOX_HALF: Int = TAB_SERVO_END  # after the servos' rows
comptime H_BOX_CENTER: Int = H_BOX_HALF + 3  # in the box's body
comptime H_BOX_ROT: Int = H_BOX_CENTER + 3  # (9) the box's axes in its body
comptime H_BODY: Int = H_BOX_ROT + 9  # (14) the tree records that are followed
comptime H_CAPS: Int = H_BODY + HOI_BODIES  # [11, CAP_REC]
comptime H_PAIR_W: Int = H_CAPS + HOI_PAIRS * CAP_REC  # in the contact term
comptime H_FORCE: Int = H_PAIR_W + HOI_PAIRS  # 1: its force is told
comptime H_REQ: Int = H_FORCE + HOI_PAIRS  # 1: a pair that a hold needs
comptime H_WEIGHT: Int = H_REQ + HOI_PAIRS  # (12) a step's
comptime H_FRAMES: Int = H_WEIGHT + HOI_TERMS  # how many the clip has
comptime HOI_TAB: Int = H_FRAMES + 1

# ── a frame of the reference ────────────────────────────────────────────────
comptime F_QPOS: Int = 0
comptime F_QVEL: Int = F_QPOS + HOI_NQ
comptime F_POS: Int = F_QVEL + HOI_NV  # the followed bodies, world
comptime F_ROT: Int = F_POS + HOI_BODIES * 3  # (9 each, by rows)
comptime F_LIN: Int = F_ROT + HOI_BODIES * 9
comptime F_ANG: Int = F_LIN + HOI_BODIES * 3
comptime F_BOX_ROT: Int = F_ANG + HOI_BODIES * 3
comptime F_PELVIS_ROT: Int = F_BOX_ROT + 9
comptime F_GOAL: Int = F_PELVIS_ROT + 9  # (68) what the policy is told of it
comptime F_LABEL: Int = F_GOAL + HOI_FRAME_GOAL  # (11) 1: the pair is in contact
comptime F_REC: Int = F_LABEL + HOI_PAIRS

# ── a world's scratch ───────────────────────────────────────────────────────
comptime _W_POS: Int = 0  # the robot's bodies (a tree record each)
comptime _W_QUAT: Int = _W_POS + JOY_NB * 3
comptime _W_LIN: Int = _W_QUAT + JOY_NB * 4
comptime _W_ANG: Int = _W_LIN + JOY_NB * 3
comptime _W_DIST: Int = _W_ANG + JOY_NB * 3  # (11) surface to surface
comptime _W_T: Int = _W_DIST + HOI_PAIRS  # where on the capsule's axis
comptime _W_NLOC: Int = _W_T + HOI_PAIRS  # (3 each) out of the box, its axes
comptime _W_GRAD: Int = _W_NLOC + HOI_PAIRS * 3  # from here: what `hoi_clear` zeroes
comptime _W_GPOS: Int = _W_GRAD
comptime _W_GQUAT: Int = _W_GPOS + JOY_NB * 3
comptime _W_GLIN: Int = _W_GQUAT + JOY_NB * 4
comptime _W_GANG: Int = _W_GLIN + JOY_NB * 3
comptime _W_GDIST: Int = _W_GANG + JOY_NB * 3
comptime _W_GBOX_P: Int = _W_GDIST + HOI_PAIRS  # the box's position,
comptime _W_GBOX_R: Int = _W_GBOX_P + 3  # its rotation (9),
comptime _W_GBOX_W: Int = _W_GBOX_R + 9  # its angular velocity in the world
comptime _W_GQ: Int = _W_GBOX_W + 3  # the tree's own
comptime _W_GV: Int = _W_GQ + JOY_NQ
comptime HOI_WORK: Int = _W_GV + JOY_NV


# ── 3 × 3 matrices ──────────────────────────────────────────────────────────


@fieldwise_init
struct M3[dt: DType](ImplicitlyCopyable, Movable):
    """By its rows (vectors: the fourth number is 0)."""

    var x: Q4[Self.dt]
    var y: Q4[Self.dt]
    var z: Q4[Self.dt]


@always_inline
def _zero3[dt: DType]() -> M3[dt]:
    return M3[dt](Q4[dt](0), Q4[dt](0), Q4[dt](0))


@always_inline
def _col[dt: DType](m: M3[dt], j: Int) -> Q4[dt]:
    return Q4[dt](m.x[j], m.y[j], m.z[j], 0)


@always_inline
def _from_cols[dt: DType](a: Q4[dt], b: Q4[dt], c: Q4[dt]) -> M3[dt]:
    return M3[dt](
        Q4[dt](a[0], b[0], c[0], 0), Q4[dt](a[1], b[1], c[1], 0),
        Q4[dt](a[2], b[2], c[2], 0),
    )


@always_inline
def _mat[dt: DType](q: Q4[dt]) -> M3[dt]:
    """Of a quaternion: its columns are where the axes go (`qapply`)."""
    return _from_cols(
        qapply(q, Q4[dt](1, 0, 0, 0)), qapply(q, Q4[dt](0, 1, 0, 0)),
        qapply(q, Q4[dt](0, 0, 1, 0)),
    )


@always_inline
def _mat_vjp[dt: DType](q: Q4[dt], g: M3[dt]) -> Q4[dt]:
    return (
        qapply_vjp(q, Q4[dt](1, 0, 0, 0), _col(g, 0))[0]
        + qapply_vjp(q, Q4[dt](0, 1, 0, 0), _col(g, 1))[0]
        + qapply_vjp(q, Q4[dt](0, 0, 1, 0), _col(g, 2))[0]
    )


@always_inline
def _mul[dt: DType](a: M3[dt], b: M3[dt]) -> M3[dt]:
    return M3[dt](
        b.x * a.x[0] + b.y * a.x[1] + b.z * a.x[2],
        b.x * a.y[0] + b.y * a.y[1] + b.z * a.y[2],
        b.x * a.z[0] + b.y * a.z[1] + b.z * a.z[2],
    )


@always_inline
def _tmul[dt: DType](a: M3[dt], b: M3[dt]) -> M3[dt]:
    """a' b"""
    return M3[dt](
        b.x * a.x[0] + b.y * a.y[0] + b.z * a.z[0],
        b.x * a.x[1] + b.y * a.y[1] + b.z * a.z[1],
        b.x * a.x[2] + b.y * a.y[2] + b.z * a.z[2],
    )


@always_inline
def _mult[dt: DType](a: M3[dt], b: M3[dt]) -> M3[dt]:
    """a b'"""
    return M3[dt](
        Q4[dt](dot3(a.x, b.x), dot3(a.x, b.y), dot3(a.x, b.z), 0),
        Q4[dt](dot3(a.y, b.x), dot3(a.y, b.y), dot3(a.y, b.z), 0),
        Q4[dt](dot3(a.z, b.x), dot3(a.z, b.y), dot3(a.z, b.z), 0),
    )


@always_inline
def _app[dt: DType](m: M3[dt], v: Q4[dt]) -> Q4[dt]:
    return Q4[dt](dot3(m.x, v), dot3(m.y, v), dot3(m.z, v), 0)


@always_inline
def _tapp[dt: DType](m: M3[dt], v: Q4[dt]) -> Q4[dt]:
    """m' v"""
    return m.x * v[0] + m.y * v[1] + m.z * v[2]


@always_inline
def _outer[dt: DType](u: Q4[dt], v: Q4[dt]) -> M3[dt]:
    """u v'"""
    return M3[dt](v * u[0], v * u[1], v * u[2])


@always_inline
def _plus[dt: DType](a: M3[dt], b: M3[dt]) -> M3[dt]:
    return M3[dt](a.x + b.x, a.y + b.y, a.z + b.z)


@always_inline
def _minus[dt: DType](a: M3[dt], b: M3[dt]) -> M3[dt]:
    return M3[dt](a.x - b.x, a.y - b.y, a.z - b.z)


@always_inline
def _times[dt: DType](a: M3[dt], k: Scalar[dt]) -> M3[dt]:
    return M3[dt](a.x * k, a.y * k, a.z * k)


@always_inline
def _inner[dt: DType](a: M3[dt], b: M3[dt]) -> Scalar[dt]:
    return dot3(a.x, b.x) + dot3(a.y, b.y) + dot3(a.z, b.z)


# ── reading and writing ─────────────────────────────────────────────────────


@always_inline
def _v[dt: DType](p: FP[dt], i: Int) -> Q4[dt]:
    return Q4[dt](
        p[unsafe_offset=i], p[unsafe_offset=i + 1], p[unsafe_offset=i + 2], 0
    )


@always_inline
def _q[dt: DType](p: FP[dt], i: Int) -> Q4[dt]:
    return Q4[dt](
        p[unsafe_offset=i], p[unsafe_offset=i + 1], p[unsafe_offset=i + 2],
        p[unsafe_offset=i + 3],
    )


@always_inline
def _m[dt: DType](p: FP[dt], i: Int) -> M3[dt]:
    return M3[dt](_v(p, i), _v(p, i + 3), _v(p, i + 6))


@always_inline
def _put_v[dt: DType](p: FP[dt], i: Int, v: Q4[dt]):
    for k in range(3):
        p[unsafe_offset=i + k] = v[k]


@always_inline
def _add_v[dt: DType](p: FP[dt], i: Int, v: Q4[dt]):
    for k in range(3):
        p[unsafe_offset=i + k] += v[k]


@always_inline
def _add_q[dt: DType](p: FP[dt], i: Int, v: Q4[dt]):
    for k in range(4):
        p[unsafe_offset=i + k] += v[k]


@always_inline
def _add_m[dt: DType](p: FP[dt], i: Int, m: M3[dt]):
    _add_v(p, i, m.x)
    _add_v(p, i + 3, m.y)
    _add_v(p, i + 6, m.z)


@always_inline
def _body_quat[dt: DType](work: FP[dt], b: Int) -> Q4[dt]:
    return _q(work, _W_QUAT + b * 4)


@always_inline
def _body_rot[dt: DType](work: FP[dt], b: Int) -> M3[dt]:
    return _mat(_body_quat(work, b))


@always_inline
def _body_pos[dt: DType](work: FP[dt], b: Int) -> Q4[dt]:
    return _v(work, _W_POS + b * 3)


@always_inline
def _add_body_rot[dt: DType](work: FP[dt], b: Int, g: M3[dt]):
    _add_q(work, _W_GQUAT + b * 4, _mat_vjp(_body_quat(work, b), g))


@always_inline
def _on_body[dt: DType](work: FP[dt], b: Int, p: Q4[dt]) -> Q4[dt]:
    """A point of a body, in the world."""
    return _body_pos(work, b) + qapply(_body_quat(work, b), p)


@always_inline
def _on_body_vjp[dt: DType](work: FP[dt], b: Int, p: Q4[dt], g: Q4[dt]):
    _add_v(work, _W_GPOS + b * 3, g)
    _add_q(work, _W_GQUAT + b * 4, qapply_vjp(_body_quat(work, b), p, g)[0])


@always_inline
def _anchor[dt: DType](tab: FP[dt]) -> Int:
    return Int(tab[unsafe_offset=H_BODY + HOI_ANCHOR])


@always_inline
def _last[dt: DType](tab: FP[dt]) -> Int:
    """The clip's last frame."""
    return Int(tab[unsafe_offset=H_FRAMES]) - 1


@always_inline
def _ahead(k: Int) -> Int:
    """How many frames on the box's k-th reference is: 0, 2, 4, 8, 16."""
    return 0 if k == 0 else 1 << k


# ── the box ─────────────────────────────────────────────────────────────────


@fieldwise_init
struct Box[dt: DType](ImplicitlyCopyable, Movable):
    var p: Q4[Self.dt]
    var q: Q4[Self.dt]  # of length 1
    var norm: Scalar[Self.dt]  # of the state's own
    var rot: M3[Self.dt]


@always_inline
def box_of[dt: DType](q: FP[dt]) -> Box[dt] where dt.is_floating_point():
    var x = _q(q, G1H_BOX_QPOS + 3)
    var n = max(sqrt((x * x).reduce_add()), Scalar[dt](1e-8))
    var u = x / n
    return Box[dt](_v(q, G1H_BOX_QPOS), u, n, _mat(u))


# ── distances ───────────────────────────────────────────────────────────────


@always_inline
def _sdf[dt: DType](
    x: Q4[dt], h: Q4[dt]
) -> Scalar[dt] where dt.is_floating_point():
    """From a point to the box of half sizes `h`, in its axes: under 0 inside."""
    comptime S = Scalar[dt]
    var a = abs(x[0]) - h[0]
    var b = abs(x[1]) - h[1]
    var c = abs(x[2]) - h[2]
    var pa = max(a, S(0))
    var pb = max(b, S(0))
    var pc = max(c, S(0))
    var out = sqrt(pa * pa + pb * pb + pc * pc + S(1e-20))
    if a <= 0 and b <= 0 and c <= 0:
        out = 0
    return out + min(max(a, max(b, c)), S(0))


@always_inline
def _segment_box[dt: DType](
    a: Q4[dt], b: Q4[dt], h: Q4[dt]
) -> Tuple[Scalar[dt], Scalar[dt], Q4[dt]] where dt.is_floating_point():
    """A segment against the box, in its axes: (the distance of the nearest
    point of the segment, where it is from `a` (0) to `b` (1), the direction
    out of the box there). The distance along a segment has one minimum, which
    forty thirds find."""
    comptime S = Scalar[dt]
    var ab = b - a
    var lo = S(0)
    var hi = S(1)
    for _ in range(40):
        var m1 = lo + (hi - lo) / 3
        var m2 = hi - (hi - lo) / 3
        if _sdf(a + ab * m1, h) < _sdf(a + ab * m2, h):
            hi = m2
        else:
            lo = m1
    var t = (lo + hi) * S(0.5)
    if _sdf(a, h) <= _sdf(a + ab * t, h):
        t = 0
    if _sdf(a + ab, h) < _sdf(a + ab * t, h):
        t = 1
    var x = a + ab * t
    var e = Q4[dt](abs(x[0]) - h[0], abs(x[1]) - h[1], abs(x[2]) - h[2], 0)
    var n = Q4[dt](0)
    if e[0] <= 0 and e[1] <= 0 and e[2] <= 0:
        var k = 0
        if e[1] > e[0]:
            k = 1
        if e[2] > e[k]:
            k = 2
        n[k] = S(1) if x[k] >= 0 else S(-1)
    else:
        for i in range(3):
            n[i] = x[i] - max(-h[i], min(h[i], x[i]))
        n = n / sqrt(dot3(n, n) + S(1e-20))
    return (_sdf(x, h), t, n)


def hoi_derive[dt: DType](
    tab: FP[dt], tree: FP[dt], q: FP[dt], v: FP[dt], work: FP[dt]
) where dt.is_floating_point():
    """The bodies of `(q, v)` and their distances to the box, into `work`
    (`HOI_WORK` numbers; its derivatives' part is not touched)."""
    tree_fk[dt, JOY_NB](
        tree, q, v, work.unsafe_offset(_W_POS), work.unsafe_offset(_W_QUAT),
        work.unsafe_offset(_W_LIN), work.unsafe_offset(_W_ANG),
    )
    var box = box_of(q)
    var c = box.p + _app(box.rot, _v(tab, H_BOX_CENTER))
    var axes = _mul(box.rot, _m(tab, H_BOX_ROT))
    var h = _v(tab, H_BOX_HALF)
    for p in range(HOI_PAIRS):
        var rec = tab.unsafe_offset(H_CAPS + p * CAP_REC)
        var b = Int(rec[unsafe_offset=0])
        var found = _segment_box(
            _tapp(axes, _on_body(work, b, _v(rec, 1)) - c),
            _tapp(axes, _on_body(work, b, _v(rec, 4)) - c), h,
        )
        work[unsafe_offset=_W_DIST + p] = found[0] - rec[unsafe_offset=7]
        work[unsafe_offset=_W_T + p] = found[1]
        _put_v(work, _W_NLOC + p * 3, found[2])


@always_inline
def hoi_dist[dt: DType](work: FP[dt], p: Int) -> Scalar[dt]:
    """Of pair `p`, surface to surface: under 0 inside the box."""
    return work[unsafe_offset=_W_DIST + p]


@always_inline
def hoi_touches[dt: DType](work: FP[dt], p: Int) -> Bool:
    return work[unsafe_offset=_W_DIST + p] < Scalar[dt](LABEL_DIST)


def hoi_normal[dt: DType](
    tab: FP[dt], q: FP[dt], work: FP[dt], p: Int
) -> Q4[dt] where dt.is_floating_point():
    """From the box to the shape of pair `p`, in the world."""
    return _app(
        _mul(box_of(q).rot, _m(tab, H_BOX_ROT)), _v(work, _W_NLOC + p * 3)
    )


def hoi_axis_point[dt: DType](
    tab: FP[dt], q: FP[dt], work: FP[dt], p: Int
) -> Q4[dt] where dt.is_floating_point():
    """The point of the axis of pair `p`'s shape that is nearest the box, in
    the box's axes from its centre.

    ⚠ When it is INSIDE the box and not an end of the axis, it is where two
    faces are equally near (the depth along a segment is lowest at such a
    crossing), and which of the two the normal and the distance's derivative
    take is decided by the last bit. Both are derivatives of the distance
    there."""
    var box = box_of(q)
    var rec = tab.unsafe_offset(H_CAPS + p * CAP_REC)
    var b = Int(rec[unsafe_offset=0])
    var aw = _on_body(work, b, _v(rec, 1))
    var bw = _on_body(work, b, _v(rec, 4))
    return _tapp(
        _mul(box.rot, _m(tab, H_BOX_ROT)),
        aw + (bw - aw) * work[unsafe_offset=_W_T + p]
        - box.p - _app(box.rot, _v(tab, H_BOX_CENTER)),
    )


def hoi_clear[dt: DType](work: FP[dt]):
    """Before the first `_vjp` of a state."""
    for i in range(_W_GRAD, _W_GQ):
        work[unsafe_offset=i] = 0


def hoi_pull[dt: DType](
    tab: FP[dt], tree: FP[dt], q: FP[dt], v: FP[dt], work: FP[dt],
    g_q: FP[dt], g_v: FP[dt],
) where dt.is_floating_point():
    """What the `_vjp`s since `hoi_clear` left in `work`, ADDED to `g_q` (43)
    and `g_v` (41). `work` is as `hoi_derive` left it for `(q, v)`; its
    derivatives' part is used up."""
    var box = box_of(q)
    var center = _v(tab, H_BOX_CENTER)
    var own = _m(tab, H_BOX_ROT)
    var c = box.p + _app(box.rot, center)
    var axes = _mul(box.rot, own)
    var gp = _v(work, _W_GBOX_P)
    var gr = _m(work, _W_GBOX_R)
    var gw = _v(work, _W_GBOX_W)
    for p in range(HOI_PAIRS):
        var g = work[unsafe_offset=_W_GDIST + p]
        if g != 0:
            var rec = tab.unsafe_offset(H_CAPS + p * CAP_REC)
            var b = Int(rec[unsafe_offset=0])
            var t = work[unsafe_offset=_W_T + p]
            var aw = _on_body(work, b, _v(rec, 1))
            var bw = _on_body(work, b, _v(rec, 4))
            # by the nearest point of the axis: in the box's axes, in the world
            var gx = _v(work, _W_NLOC + p * 3) * g
            var gxw = _app(axes, gx)
            _on_body_vjp(work, b, _v(rec, 1), gxw * (1 - t))
            _on_body_vjp(work, b, _v(rec, 4), gxw * t)
            # the box's frame: its centre, and its axes = the body's × its own
            gp -= gxw
            gr = _plus(gr, _mult(_outer(aw + (bw - aw) * t - c, gx), own))
            gr = _minus(gr, _outer(gxw, center))
    # its angular velocity in the world = its rotation × the state's
    var spin = _v(v, G1H_BOX_QVEL + 3)
    _add_v(g_v, G1H_BOX_QVEL + 3, _tapp(box.rot, gw))
    gr = _plus(gr, _outer(gw, spin))
    var gq = _mat_vjp(box.q, gr)
    gq = (gq - box.q * (box.q * gq).reduce_add()) / box.norm
    _add_q(g_q, G1H_BOX_QPOS + 3, gq)
    _add_v(g_q, G1H_BOX_QPOS, gp)
    var bq = work.unsafe_offset(_W_GQ)
    var bv = work.unsafe_offset(_W_GV)
    tree_fk_vjp[dt, JOY_NB, JOY_NQ, JOY_NV](
        tree, q, v, work.unsafe_offset(_W_POS), work.unsafe_offset(_W_QUAT),
        work.unsafe_offset(_W_ANG), work.unsafe_offset(_W_GPOS),
        work.unsafe_offset(_W_GQUAT), work.unsafe_offset(_W_GLIN),
        work.unsafe_offset(_W_GANG), bq, bv,
    )
    for i in range(JOY_NQ):
        g_q[unsafe_offset=i] += bq[unsafe_offset=i]
    for i in range(JOY_NV):
        g_v[unsafe_offset=i] += bv[unsafe_offset=i]


# ── the servos ──────────────────────────────────────────────────────────────


@always_inline
def hoi_next[dt: DType](tab: FP[dt], frame: Int) -> Int:
    """The frame that a step from `frame` ends at: the clip's last stays."""
    return min(frame + 1, _last(tab))


@always_inline
def hoi_base[dt: DType](
    tab: FP[dt], frames: FP[dt], frame: Int, j: Int
) -> Scalar[dt]:
    """What action 0 asks of joint `j` in the step that leaves `frame`: the
    next frame's angle."""
    return frames[unsafe_offset=hoi_next(tab, frame) * F_REC + F_QPOS + 7 + j]


@always_inline
def hoi_ctrl[dt: DType](
    tab: FP[dt], j: Int, base: Scalar[dt], action: Scalar[dt]
) -> Scalar[dt]:
    """The setpoint of joint `j`."""
    return max(
        tab[unsafe_offset=TAB_LO + j],
        min(
            tab[unsafe_offset=TAB_HI + j],
            base + tab[unsafe_offset=TAB_SCALE + j] * action,
        ),
    )


@always_inline
def hoi_applied[dt: DType](
    tab: FP[dt], j: Int, base: Scalar[dt], action: Scalar[dt]
) -> Scalar[dt]:
    """The action that the setpoint is: `action`, unless a bound was met."""
    return (hoi_ctrl(tab, j, base, action) - base) / tab[
        unsafe_offset=TAB_SCALE + j
    ]


@always_inline
def hoi_ctrl_vjp[dt: DType](
    tab: FP[dt], j: Int, base: Scalar[dt], action: Scalar[dt],
    g_ctrl: Scalar[dt], g_applied: Scalar[dt],
) -> Scalar[dt]:
    """What the action gets from its setpoint and from itself as applied."""
    var scale = tab[unsafe_offset=TAB_SCALE + j]
    var raw = base + scale * action
    if (
        raw < tab[unsafe_offset=TAB_LO + j]
        or raw > tab[unsafe_offset=TAB_HI + j]
    ):
        return 0
    return scale * g_ctrl + g_applied


# ── observations ────────────────────────────────────────────────────────────


@always_inline
def hoi_proprio[dt: DType](
    tab: FP[dt], q: FP[dt], v: FP[dt], work: FP[dt], applied: FP[dt],
    obs: FP[dt],
):
    """What the robot's sensors say and the action it took, as applied (93)."""
    sensed(tab, q, v, _body_quat(work, 0), applied, obs)


@always_inline
def hoi_proprio_vjp[dt: DType](
    work: FP[dt], g: FP[dt], g_q: FP[dt], g_v: FP[dt], g_applied: FP[dt]
):
    _add_q(
        work, _W_GQUAT, sensed_vjp(_body_quat(work, 0), g, g_q, g_v, g_applied)
    )


def hoi_actor[dt: DType](
    tab: FP[dt], q: FP[dt], v: FP[dt], work: FP[dt], force: FP[dt],
    obs: FP[dt],
) where dt.is_floating_point():
    """What the policy is told of the box now (27): its position and the first
    two columns of its rotation in the torso's frame, its two velocities there,
    the eleven distances (cut to [-0.05, 0.3] m), and the force of the hands,
    wrists and elbows on it in the last step (`force`, a pair each, N) / 100."""
    comptime S = Scalar[dt]
    var k = _anchor(tab)
    var ra = _body_rot(work, k)
    var box = box_of(q)
    _put_v(obs, 0, _tapp(ra, box.p - _body_pos(work, k)))
    var rel = _tmul(ra, box.rot)
    _put_v(obs, 3, _col(rel, 0))
    _put_v(obs, 6, _col(rel, 1))
    _put_v(obs, 9, _tapp(ra, _v(v, G1H_BOX_QVEL)))
    _put_v(obs, 12, _tapp(ra, _app(box.rot, _v(v, G1H_BOX_QVEL + 3))))
    var total = S(0)
    for p in range(HOI_PAIRS):
        obs[unsafe_offset=15 + p] = max(
            S(_DIST_LO), min(S(_DIST_HI), work[unsafe_offset=_W_DIST + p])
        )
        total += tab[unsafe_offset=H_FORCE + p] * force[unsafe_offset=p]
    obs[unsafe_offset=15 + HOI_PAIRS] = total / 100


def hoi_actor_vjp[dt: DType](
    tab: FP[dt], q: FP[dt], v: FP[dt], work: FP[dt], g: FP[dt], g_v: FP[dt]
) where dt.is_floating_point():
    comptime S = Scalar[dt]
    var k = _anchor(tab)
    var ra = _body_rot(work, k)
    var box = box_of(q)
    var g0 = _v(g, 0)
    var back = _app(ra, g0)
    _add_v(work, _W_GBOX_P, back)
    _add_v(work, _W_GPOS + k * 3, -back)
    var gra = _outer(box.p - _body_pos(work, k), g0)
    var gc = _from_cols(_v(g, 3), _v(g, 6), Q4[dt](0))
    gra = _plus(gra, _mult(box.rot, gc))
    _add_m(work, _W_GBOX_R, _mul(ra, gc))
    var g3 = _v(g, 9)
    _add_v(g_v, G1H_BOX_QVEL, _app(ra, g3))
    gra = _plus(gra, _outer(_v(v, G1H_BOX_QVEL), g3))
    var g4 = _v(g, 12)
    _add_v(work, _W_GBOX_W, _app(ra, g4))
    gra = _plus(
        gra, _outer(_app(box.rot, _v(v, G1H_BOX_QVEL + 3)), g4)
    )
    _add_body_rot(work, k, gra)
    for p in range(HOI_PAIRS):
        var d = work[unsafe_offset=_W_DIST + p]
        if d > S(_DIST_LO) and d < S(_DIST_HI):
            work[unsafe_offset=_W_GDIST + p] += g[unsafe_offset=15 + p]


comptime _G_ANCHOR: Int = HOI_FUT * HOI_FRAME_GOAL
comptime _G_BOX: Int = _G_ANCHOR + 6
comptime _G_LABEL: Int = _G_BOX + HOI_AHEAD * 9


def hoi_goal[dt: DType](
    tab: FP[dt], frames: FP[dt], frame: Int, work: FP[dt], obs: FP[dt]
) where dt.is_floating_point():
    """What the policy is told of the reference at `frame` (786): ten frames
    from it on (joints, their velocities, gravity in the pelvis, its angular
    velocity, its velocity along its heading, its height), the torso's
    reference orientation in the torso's frame (two columns), the box's
    reference there at five frames, and the reference's contacts at those."""
    var last = _last(tab)
    for i in range(HOI_FUT):
        var r = frames.unsafe_offset(min(frame + i, last) * F_REC + F_GOAL)
        for c in range(HOI_FRAME_GOAL):
            obs[unsafe_offset=i * HOI_FRAME_GOAL + c] = r[unsafe_offset=c]
    var k = _anchor(tab)
    var pa = _body_pos(work, k)
    var ra = _body_rot(work, k)
    var here = frames.unsafe_offset(frame * F_REC)
    var ao = _tmul(ra, _m(here, F_ROT + HOI_ANCHOR * 9))
    _put_v(obs, _G_ANCHOR, _col(ao, 0))
    _put_v(obs, _G_ANCHOR + 3, _col(ao, 1))
    for i in range(HOI_AHEAD):
        var r = frames.unsafe_offset(min(frame + _ahead(i), last) * F_REC)
        var o = _G_BOX + i * 9
        _put_v(obs, o, _tapp(ra, _v(r, F_QPOS + G1H_BOX_QPOS) - pa))
        var rr = _tmul(ra, _m(r, F_BOX_ROT))
        _put_v(obs, o + 3, _col(rr, 0))
        _put_v(obs, o + 6, _col(rr, 1))
        for p in range(HOI_PAIRS):
            obs[unsafe_offset=_G_LABEL + i * HOI_PAIRS + p] = r[
                unsafe_offset=F_LABEL + p
            ]


def hoi_goal_vjp[dt: DType](
    tab: FP[dt], frames: FP[dt], frame: Int, work: FP[dt], g: FP[dt]
) where dt.is_floating_point():
    var last = _last(tab)
    var k = _anchor(tab)
    var pa = _body_pos(work, k)
    var ra = _body_rot(work, k)
    var here = frames.unsafe_offset(frame * F_REC)
    var gra = _mult(
        _m(here, F_ROT + HOI_ANCHOR * 9),
        _from_cols(_v(g, _G_ANCHOR), _v(g, _G_ANCHOR + 3), Q4[dt](0)),
    )
    for i in range(HOI_AHEAD):
        var r = frames.unsafe_offset(min(frame + _ahead(i), last) * F_REC)
        var o = _G_BOX + i * 9
        var g0 = _v(g, o)
        _add_v(work, _W_GPOS + k * 3, -_app(ra, g0))
        gra = _plus(gra, _outer(_v(r, F_QPOS + G1H_BOX_QPOS) - pa, g0))
        gra = _plus(
            gra,
            _mult(
                _m(r, F_BOX_ROT),
                _from_cols(_v(g, o + 3), _v(g, o + 6), Q4[dt](0)),
            ),
        )
    _add_body_rot(work, k, gra)


def hoi_state[dt: DType](
    tab: FP[dt], here: FP[dt], frame: Int, q: FP[dt], v: FP[dt], work: FP[dt],
    touch: FP[dt], miss: Scalar[dt], obs: FP[dt],
) where dt.is_floating_point():
    """What only the critic is told (12): whether the robot touched the box
    and the box the floor in the last step (`touch`, 2), the pelvis's height
    over the reference's (`here`: the frame's record), its velocity along its
    heading, the box from its reference, how far its orientation is from it,
    `miss`, and how far into the clip the frame is."""
    comptime S = Scalar[dt]
    obs[unsafe_offset=0] = touch[unsafe_offset=0]
    obs[unsafe_offset=1] = touch[unsafe_offset=1]
    obs[unsafe_offset=2] = q[unsafe_offset=2] - here[unsafe_offset=F_QPOS + 2]
    var h = heading(_body_quat(work, 0))
    obs[unsafe_offset=3] = h.along(v[unsafe_offset=0], v[unsafe_offset=1])
    obs[unsafe_offset=4] = h.across(v[unsafe_offset=0], v[unsafe_offset=1])
    obs[unsafe_offset=5] = v[unsafe_offset=2]
    var box = box_of(q)
    _put_v(obs, 6, box.p - _v(here, F_QPOS + G1H_BOX_QPOS))
    var d = _minus(box.rot, _m(here, F_BOX_ROT))
    obs[unsafe_offset=9] = _inner(d, d) * S(0.5)
    obs[unsafe_offset=10] = miss
    obs[unsafe_offset=11] = S(frame) / tab[unsafe_offset=H_FRAMES]


def hoi_state_vjp[dt: DType](
    here: FP[dt], q: FP[dt], v: FP[dt], work: FP[dt], g: FP[dt], g_q: FP[dt],
    g_v: FP[dt],
) where dt.is_floating_point():
    g_q[unsafe_offset=2] += g[unsafe_offset=2]
    g_v[unsafe_offset=2] += g[unsafe_offset=5]
    var pelvis = _body_quat(work, 0)
    _add_q(
        work, _W_GQUAT,
        yaw_vjp(
            pelvis,
            planar_back(
                heading(pelvis), v, g[unsafe_offset=3], g[unsafe_offset=4], g_v
            ),
        ),
    )
    _add_v(work, _W_GBOX_P, _v(g, 6))
    _add_m(
        work, _W_GBOX_R,
        _times(_minus(box_of(q).rot, _m(here, F_BOX_ROT)), g[unsafe_offset=9]),
    )


comptime _C_GOAL: Int = JOY_PROPRIO
comptime _C_ACTOR: Int = _C_GOAL + HOI_GOAL
comptime _C_STATE: Int = _C_ACTOR + HOI_ACTOR


def hoi_critic[dt: DType](
    tab: FP[dt], frames: FP[dt], frame: Int, q: FP[dt], v: FP[dt],
    work: FP[dt], applied: FP[dt], force: FP[dt], touch: FP[dt],
    miss: Scalar[dt], obs: FP[dt],
) where dt.is_floating_point():
    """What the critic is told (918): the sensors without noise, the goal, the
    box, and `hoi_state`."""
    hoi_proprio(tab, q, v, work, applied, obs)
    hoi_goal(tab, frames, frame, work, obs.unsafe_offset(_C_GOAL))
    hoi_actor(tab, q, v, work, force, obs.unsafe_offset(_C_ACTOR))
    hoi_state(
        tab, frames.unsafe_offset(frame * F_REC), frame, q, v, work, touch,
        miss, obs.unsafe_offset(_C_STATE),
    )


def hoi_critic_vjp[dt: DType](
    tab: FP[dt], frames: FP[dt], frame: Int, q: FP[dt], v: FP[dt],
    work: FP[dt], g: FP[dt], g_q: FP[dt], g_v: FP[dt], g_applied: FP[dt],
) where dt.is_floating_point():
    hoi_proprio_vjp(work, g, g_q, g_v, g_applied)
    hoi_goal_vjp(tab, frames, frame, work, g.unsafe_offset(_C_GOAL))
    hoi_actor_vjp(tab, q, v, work, g.unsafe_offset(_C_ACTOR), g_v)
    hoi_state_vjp(
        frames.unsafe_offset(frame * F_REC), q, v, work,
        g.unsafe_offset(_C_STATE), g_q, g_v,
    )


# ── the reward ──────────────────────────────────────────────────────────────


@always_inline
def _angle[dt: DType](
    r: M3[dt], goal: M3[dt]
) -> Scalar[dt] where dt.is_floating_point():
    """Between two rotations, smooth where they are one."""
    comptime S = Scalar[dt]
    var m = _tmul(goal, r)
    var c = (m.x[0] + m.y[1] + m.z[2] - 1) * S(0.5)
    var s = Q4[dt](m.z[1] - m.y[2], m.x[2] - m.z[0], m.y[0] - m.x[1], 0) * S(0.5)
    return atan2(sqrt(dot3(s, s) + S(1e-8)), c)


@always_inline
def _angle_vjp[dt: DType](
    r: M3[dt], goal: M3[dt], g: Scalar[dt]
) -> M3[dt] where dt.is_floating_point():
    """What `r` gets."""
    comptime S = Scalar[dt]
    var m = _tmul(goal, r)
    var c = (m.x[0] + m.y[1] + m.z[2] - 1) * S(0.5)
    var s = Q4[dt](m.z[1] - m.y[2], m.x[2] - m.z[0], m.y[0] - m.x[1], 0) * S(0.5)
    var size = sqrt(dot3(s, s) + S(1e-8))
    var den = size * size + c * c
    var gc = -g * size / den * S(0.5)
    var gs = s * (g * c / den / size * S(0.5))
    return _mul(
        goal,
        M3[dt](
            Q4[dt](gc, -gs[2], gs[1], 0), Q4[dt](gs[2], gc, -gs[0], 0),
            Q4[dt](-gs[1], gs[0], gc, 0),
        ),
    )


@always_inline
def _tilt[dt: DType](
    r: M3[dt], goal: M3[dt]
) -> Scalar[dt] where dt.is_floating_point():
    """Between the direction that the reference holds up and the vertical."""
    comptime S = Scalar[dt]
    var z = dot3(r.z, goal.z)
    return atan2(sqrt(max(1 - z * z, S(0)) + S(1e-8)), z)


def hoi_reward[
    dt: DType, GRAD: Bool
](
    tab: FP[dt], here: FP[dt], q: FP[dt], applied: FP[dt], before: FP[dt],
    terms: FP[dt], work: FP[dt], g_q: FP[dt], g_applied: FP[dt],
    g_before: FP[dt],
) -> Scalar[dt] where dt.is_floating_point():
    """Of being at `q` (`work`: its `hoi_derive`) at the frame of record `here`,
    having applied `applied` after `before`. `terms` (`HOI_TERMS`) gets each
    term with its weight.

    With GRAD its gradient is ADDED to `work` and to the last three; without,
    they are not touched. Value and gradient are one function so that neither
    can change alone."""
    comptime S = Scalar[dt]
    var w = tab.unsafe_offset(H_WEIGHT)
    var k = _anchor(tab)
    var ra_p = _body_pos(work, k)
    var ra_r = _body_rot(work, k)
    var ma_p = _v(here, F_POS + HOI_ANCHOR * 3)
    var ma_r = _m(here, F_ROT + HOI_ANCHOR * 9)

    # the reference's bodies, about its torso, are set about the robot's: at
    # its place on the floor, at the reference's height, turned by the heading
    # that the robot's torso has more than the reference's
    var m00 = dot3(ra_r.x, ma_r.x)
    var m10 = dot3(ra_r.y, ma_r.x)
    var den = m00 * m00 + m10 * m10
    var c = S(1)
    var s = S(0)
    if den > 0:
        c = m00 / sqrt(den)
        s = m10 / sqrt(den)
    var nb = S(HOI_BODIES)
    var e_pos = S(0)
    var e_ori = S(0)
    var e_lin = S(0)
    var e_ang = S(0)
    for i in range(HOI_BODIES):
        var b = Int(tab[unsafe_offset=H_BODY + i])
        var d = _v(here, F_POS + i * 3) - ma_p
        var dp = Q4[dt](
            ra_p[0] + c * d[0] - s * d[1], ra_p[1] + s * d[0] + c * d[1],
            ma_p[2] + d[2], 0,
        ) - _body_pos(work, b)
        e_pos += dot3(dp, dp)
        var rr = _m(here, F_ROT + i * 9)
        var dr = _minus(
            M3[dt](rr.x * c - rr.y * s, rr.x * s + rr.y * c, rr.z),
            _body_rot(work, b),
        )
        e_ori += _inner(dr, dr) * S(0.5)
        var dl = _v(here, F_LIN + i * 3) - _v(work, _W_LIN + b * 3)
        e_lin += dot3(dl, dl)
        var da = _v(here, F_ANG + i * 3) - _v(work, _W_ANG + b * 3)
        e_ang += dot3(da, da)
    var root_p = ma_p - ra_p
    var root_r = _minus(ma_r, ra_r)
    var t_pos = w[unsafe_offset=R_BODY_POS] * exp(
        -e_pos / nb / _std2[dt](R_BODY_POS)
    )
    var t_ori = w[unsafe_offset=R_BODY_ORI] * exp(
        -e_ori / nb / _std2[dt](R_BODY_ORI)
    )
    var t_lin = w[unsafe_offset=R_BODY_LIN] * exp(
        -e_lin / nb / _std2[dt](R_BODY_LIN)
    )
    var t_ang = w[unsafe_offset=R_BODY_ANG] * exp(
        -e_ang / nb / _std2[dt](R_BODY_ANG)
    )
    var t_root_p = w[unsafe_offset=R_ROOT_POS] * exp(
        -dot3(root_p, root_p) / _std2[dt](R_ROOT_POS)
    )
    var t_root_r = w[unsafe_offset=R_ROOT_ORI] * exp(
        -_inner(root_r, root_r) * S(0.5) / _std2[dt](R_ROOT_ORI)
    )
    terms[unsafe_offset=R_BODY_POS] = t_pos
    terms[unsafe_offset=R_BODY_ORI] = t_ori
    terms[unsafe_offset=R_BODY_LIN] = t_lin
    terms[unsafe_offset=R_BODY_ANG] = t_ang
    terms[unsafe_offset=R_ROOT_POS] = t_root_p
    terms[unsafe_offset=R_ROOT_ORI] = t_root_r
    comptime if GRAD:
        # by each error, a body's share
        var ge_pos = -t_pos / nb / _std2[dt](R_BODY_POS)
        var ge_ori = -t_ori / nb / _std2[dt](R_BODY_ORI)
        var ge_lin = -t_lin / nb / _std2[dt](R_BODY_LIN)
        var ge_ang = -t_ang / nb / _std2[dt](R_BODY_ANG)
        var g_yaw = S(0)
        var g_ra = Q4[dt](0)
        for i in range(HOI_BODIES):
            var b = Int(tab[unsafe_offset=H_BODY + i])
            var d = _v(here, F_POS + i * 3) - ma_p
            var dp = Q4[dt](
                ra_p[0] + c * d[0] - s * d[1], ra_p[1] + s * d[0] + c * d[1],
                ma_p[2] + d[2], 0,
            ) - _body_pos(work, b)
            var gp = dp * (2 * ge_pos)
            _add_v(work, _W_GPOS + b * 3, -gp)
            g_ra += Q4[dt](gp[0], gp[1], 0, 0)
            g_yaw += gp[0] * (-s * d[0] - c * d[1]) + gp[1] * (
                c * d[0] - s * d[1]
            )
            var rr = _m(here, F_ROT + i * 9)
            var gd = _times(
                _minus(
                    M3[dt](rr.x * c - rr.y * s, rr.x * s + rr.y * c, rr.z),
                    _body_rot(work, b),
                ),
                ge_ori,
            )
            _add_body_rot(work, b, _times(gd, S(-1)))
            g_yaw += dot3(gd.x, rr.x * (-s) - rr.y * c) + dot3(
                gd.y, rr.x * c - rr.y * s
            )
            _add_v(
                work, _W_GLIN + b * 3,
                (_v(here, F_LIN + i * 3) - _v(work, _W_LIN + b * 3))
                * (-2 * ge_lin),
            )
            _add_v(
                work, _W_GANG + b * 3,
                (_v(here, F_ANG + i * 3) - _v(work, _W_ANG + b * 3))
                * (-2 * ge_ang),
            )
        _add_v(
            work, _W_GPOS + k * 3,
            g_ra + root_p * (2 * t_root_p / _std2[dt](R_ROOT_POS)),
        )
        var gk = _times(root_r, t_root_r / _std2[dt](R_ROOT_ORI))
        if den > 0:
            gk.y += ma_r.x * (g_yaw * m00 / den)
            gk.x -= ma_r.x * (g_yaw * m10 / den)
        _add_body_rot(work, k, gk)

    # the action as applied, and the joints past nine tenths of their range
    var rate = S(0)
    var past = S(0)
    for j in range(JOY_NU):
        var da = applied[unsafe_offset=j] - before[unsafe_offset=j]
        rate += da * da
        var angle = q[unsafe_offset=7 + j]
        var over = angle - tab[unsafe_offset=TAB_SOFT_HI + j]
        var under = tab[unsafe_offset=TAB_SOFT_LO + j] - angle
        past += max(over, S(0)) + max(under, S(0))
        comptime if GRAD:
            var r = 2 * w[unsafe_offset=R_RATE] * da
            g_applied[unsafe_offset=j] += r
            g_before[unsafe_offset=j] -= r
            if over > 0:
                g_q[unsafe_offset=7 + j] += w[unsafe_offset=R_LIMIT]
            if under > 0:
                g_q[unsafe_offset=7 + j] -= w[unsafe_offset=R_LIMIT]
    terms[unsafe_offset=R_RATE] = w[unsafe_offset=R_RATE] * rate
    terms[unsafe_offset=R_LIMIT] = w[unsafe_offset=R_LIMIT] * past

    # the pairs in contact are the reference's
    var same = S(0)
    var pairs = S(0)
    for p in range(HOI_PAIRS):
        var wp = tab[unsafe_offset=H_PAIR_W + p]
        var e = (S(1) if hoi_touches(work, p) else S(0)) - here[
            unsafe_offset=F_LABEL + p
        ]
        same += wp * (1 - e * e)
        pairs += wp
    terms[unsafe_offset=R_CONTACT] = (
        w[unsafe_offset=R_CONTACT] * same / max(pairs, S(1))
    )

    # the box
    var box = box_of(q)
    var off = box.p - _v(here, F_QPOS + G1H_BOX_QPOS)
    var t_box = w[unsafe_offset=R_OBJECT_POS] * exp(
        -dot3(off, off) / S(_OBJECT_STD2)
    )
    terms[unsafe_offset=R_OBJECT_POS] = t_box
    var box_ref = _m(here, F_BOX_ROT)
    var turn = _minus(box.rot, box_ref)
    var peak = exp(-_inner(turn, turn) * S(0.5) / S(_OBJECT_ORI_STD2))
    terms[unsafe_offset=R_OBJECT_ORI] = (
        w[unsafe_offset=R_OBJECT_ORI] * S(0.5)
        * (peak + 1 - _angle(box.rot, box_ref) / S(_PI))
    )
    comptime if GRAD:
        _add_v(work, _W_GBOX_P, off * (-2 * t_box / S(_OBJECT_STD2)))
        var half = w[unsafe_offset=R_OBJECT_ORI] * S(0.5)
        _add_m(work, _W_GBOX_R, _times(turn, -half * peak / S(_OBJECT_ORI_STD2)))
        _add_m(work, _W_GBOX_R, _angle_vjp(box.rot, box_ref, -half / S(_PI)))

    # near the bounds that end the episode
    var pelvis = _body_quat(work, 0)
    var near = near_end(
        w[unsafe_offset=R_ENDING],
        q[unsafe_offset=2] - here[unsafe_offset=F_QPOS + 2],
        gravity(pelvis)[2] + here[unsafe_offset=F_PELVIS_ROT + 8],
    )
    terms[unsafe_offset=R_ENDING] = near[0]
    comptime if GRAD:
        g_q[unsafe_offset=2] += near[1]
        _add_q(work, _W_GQUAT, gravity_vjp(pelvis, Q4[dt](0, 0, near[2], 0)))

    var total = S(0)
    for i in range(HOI_TERMS):
        total += terms[unsafe_offset=i]
    return total


# ── endings ─────────────────────────────────────────────────────────────────


def hoi_errors[dt: DType](
    here: FP[dt], q: FP[dt]
) -> Tuple[Scalar[dt], Scalar[dt], Scalar[dt]] where dt.is_floating_point():
    """Of the box against the frame of record `here`: (m from its place, the
    angle from its orientation, the angle from its upright)."""
    var box = box_of(q)
    var off = box.p - _v(here, F_QPOS + G1H_BOX_QPOS) + Q4[dt](1e-12)
    var r = _m(here, F_BOX_ROT)
    return (sqrt(dot3(off, off)), _angle(box.rot, r), _tilt(box.rot, r))


def hoi_ended[dt: DType](
    here: FP[dt], q: FP[dt], work: FP[dt]
) -> Bool where dt.is_floating_point():
    """The robot is too far from the reference's height or lean, or the box
    from its place or its upright. A refused step ends an episode too: that is
    the environment's to say."""
    comptime S = Scalar[dt]
    var dz = abs(q[unsafe_offset=2] - here[unsafe_offset=F_QPOS + 2])
    var lean = abs(
        gravity(_body_quat(work, 0))[2] + here[unsafe_offset=F_PELVIS_ROT + 8]
    )
    var e = hoi_errors(here, q)
    return (
        dz > S(TERM_HEIGHT) or lean > S(TERM_TILT) or e[0] > S(TERM_BOX)
        or e[2] > S(TERM_BOX_TILT)
    )


@always_inline
def hoi_over[dt: DType](tab: FP[dt], frame: Int) -> Bool:
    """The clip has no frame after this one."""
    return frame >= _last(tab)


def hoi_miss[dt: DType](
    tab: FP[dt], here: FP[dt], work: FP[dt], miss: Scalar[dt]
) -> Scalar[dt]:
    """Steps in a row, this one counted, in which the reference holds the box
    (a hand or a wrist in contact) and the robot does not."""
    var have = False
    var expect = False
    for p in range(HOI_PAIRS):
        if tab[unsafe_offset=H_REQ + p] > 0:
            have = have or hoi_touches(work, p)
            expect = expect or here[unsafe_offset=F_LABEL + p] > Scalar[dt](0.5)
    return miss + 1 if expect and not have else Scalar[dt](0)


# ── the tables ──────────────────────────────────────────────────────────────


struct HoiTables(Movable):
    """What the task reads, in float64: `tab` (`HOI_TAB`), the tree (the
    robot's 30 bodies), the clip's frames (`[frames, F_REC]`), and for each
    frame the reference's smallest distance of a shape to the box."""

    var tab: List[Float64]
    var tree: List[Float64]
    var frames: List[Float64]
    var nearest: List[Float64]
    var n: Int

    def __init__(
        out self, var tab: List[Float64], var tree: List[Float64],
        var frames: List[Float64], var nearest: List[Float64],
    ):
        self.n = len(nearest)
        self.tab = tab^
        self.tree = tree^
        self.frames = frames^
        self.nearest = nearest^

    def clear_start(self, frame: Int) -> Bool:
        """A frame to start from with nothing touching the box: not one of
        the clip's last two."""
        return (
            self.nearest[frame] >= RESET_MIN_DIST and frame < self.n - 2
        )


def _shape[
    SRC: DType, D: DimsLike
](mf: Model[SRC, D], body: Int, kind: Int) raises -> Int:
    """The one shape of this kind on a body (a tree record) that collides."""
    var at = -1
    for g in range(mf.dims.get_ngeom()):
        var o = g * MODEL_GEOM_SIZE
        if (
            Int(mf.geoms.data[o + GEOM_IDX_BODY]) == body + 1
            and Int(mf.geoms.data[o + GEOM_IDX_TYPE]) == kind
            and mf.geoms.data[o + GEOM_IDX_CONTYPE] != 0
        ):
            if at >= 0:
                raise Error(
                    "hoi_tables: body " + String(body + 1)
                    + " has two shapes of kind " + String(kind)
                )
            at = g
    if at < 0:
        raise Error(
            "hoi_tables: body " + String(body + 1) + " has no shape of kind "
            + String(kind)
        )
    return at


def hoi_tables[
    SRC: DType, D: DimsLike
](mut mf: Model[SRC, D], clip: HoiClip) raises -> HoiTables:
    """From the scene's model (`UnitreeG1MjlabHoiModel`) and the clip."""
    comptime F = DType.float64
    if (
        mf.dims.get_nq() != HOI_NQ or mf.dims.get_nv() != HOI_NV
        or mf.dims.get_nbody() != JOY_NB + 2 or CLIP_NQ != HOI_NQ
        or CLIP_NV != HOI_NV
    ):
        raise Error("hoi_tables: not the 29-motor G1 and a box")
    if clip.frames < 3:
        raise Error("hoi_tables: a clip of fewer than three frames")
    var t = List[Float64](length=HOI_TAB, fill=0)
    servo_rows(mf, t)

    # the box: half sizes, centre, axes in its body
    var g = _shape(mf, G1H_BOX_BODY - 1, GEOM_BOX) * MODEL_GEOM_SIZE
    var own = _mat(
        Q4[F](
            Float64(mf.geoms.data[g + GEOM_IDX_QUAT_W]),
            Float64(mf.geoms.data[g + GEOM_IDX_QUAT_X]),
            Float64(mf.geoms.data[g + GEOM_IDX_QUAT_Y]),
            Float64(mf.geoms.data[g + GEOM_IDX_QUAT_Z]),
        )
    )
    for i in range(3):
        t[H_BOX_HALF + i] = Float64(mf.geoms.data[g + GEOM_IDX_HALF_X + i])
        t[H_BOX_CENTER + i] = Float64(mf.geoms.data[g + GEOM_IDX_POS_X + i])
        t[H_BOX_ROT + i] = own.x[i]
        t[H_BOX_ROT + 3 + i] = own.y[i]
        t[H_BOX_ROT + 6 + i] = own.z[i]

    # pelvis, hips' roll links, knees, ankles' roll links; torso; shoulders'
    # roll links, elbows, wrists' yaw links (tree records: MuJoCo's id - 1)
    var followed: List[Int] = [0, 2, 4, 6, 8, 10, 12, 15, 17, 19, 22, 24, 26, 29]
    for i in range(HOI_BODIES):
        t[H_BODY + i] = Float64(followed[i])

    # the shapes whose distance to the box counts, a side then the other:
    # hands, wrists, elbows, upper arms; then torso, head, pelvis
    var bodies: List[Int] = [22, 29, 21, 28, 19, 26, 18, 25, 15, 15, 0]
    for p in range(HOI_PAIRS):
        var kind = GEOM_SPHERE if p >= 9 else GEOM_CAPSULE
        var e = capsule_ends(mf, _shape(mf, bodies[p], kind))
        var o = H_CAPS + p * CAP_REC
        t[o] = Float64(bodies[p])
        for c in range(3):
            t[o + 1 + c] = e[0][c]
            t[o + 4 + c] = e[1][c]
        t[o + 7] = e[2]
        t[H_FORCE + p] = 1.0 if p < 6 else 0.0
        t[H_REQ + p] = 1.0 if p < 4 else 0.0
    for i in range(HOI_TERMS):
        t[H_WEIGHT + i] = HOI_DT * hoi_weight(i)
    t[H_FRAMES] = Float64(clip.frames)

    var tree = fk_table[F](
        JOY_NB, JOY_NU + 1, mf.bodies.data, mf.joints.data
    )
    var frames = List[Float64](length=clip.frames * F_REC, fill=0)
    var nearest = List[Float64](length=clip.frames, fill=0)
    var work = List[Float64](length=HOI_WORK, fill=0)
    var wp = work.unsafe_ptr().as_unsafe_any_origin()
    var tp = t.unsafe_ptr().as_unsafe_any_origin()
    var labelled = List[Bool](length=HOI_PAIRS, fill=False)
    var state = List[Float64](length=HOI_NQ + HOI_NV, fill=0)
    var q = state.unsafe_ptr().as_unsafe_any_origin()
    var v = q.unsafe_offset(HOI_NQ)
    for f in range(clip.frames):
        for i in range(HOI_NQ):
            state[i] = clip.qpos[f * HOI_NQ + i]
        for i in range(HOI_NV):
            state[HOI_NQ + i] = clip.qvel[f * HOI_NV + i]
        hoi_derive[F](
            tp, tree.unsafe_ptr().as_unsafe_any_origin(), q, v, wp
        )
        var r = f * F_REC
        for i in range(HOI_NQ):
            frames[r + F_QPOS + i] = q[unsafe_offset=i]
        for i in range(HOI_NV):
            frames[r + F_QVEL + i] = v[unsafe_offset=i]
        for i in range(HOI_BODIES):
            var b = followed[i]
            var rot = _body_rot(wp, b)
            for c in range(3):
                frames[r + F_POS + i * 3 + c] = work[_W_POS + b * 3 + c]
                frames[r + F_LIN + i * 3 + c] = work[_W_LIN + b * 3 + c]
                frames[r + F_ANG + i * 3 + c] = work[_W_ANG + b * 3 + c]
                frames[r + F_ROT + i * 9 + c] = rot.x[c]
                frames[r + F_ROT + i * 9 + 3 + c] = rot.y[c]
                frames[r + F_ROT + i * 9 + 6 + c] = rot.z[c]
        var box = box_of(q)
        var pelvis = _body_quat(wp, 0)
        var pr = _mat(pelvis)
        for c in range(3):
            frames[r + F_BOX_ROT + c] = box.rot.x[c]
            frames[r + F_BOX_ROT + 3 + c] = box.rot.y[c]
            frames[r + F_BOX_ROT + 6 + c] = box.rot.z[c]
            frames[r + F_PELVIS_ROT + c] = pr.x[c]
            frames[r + F_PELVIS_ROT + 3 + c] = pr.y[c]
            frames[r + F_PELVIS_ROT + 6 + c] = pr.z[c]
        # what the policy is told of a frame
        var o = r + F_GOAL
        for j in range(JOY_NU):
            frames[o + j] = q[unsafe_offset=7 + j] - t[TAB_Q0 + j]
            frames[o + JOY_NU + j] = v[unsafe_offset=6 + j] * 0.2
        var down = gravity(pelvis)
        var h = heading(pelvis)
        for c in range(3):
            frames[o + 2 * JOY_NU + c] = down[c]
            frames[o + 2 * JOY_NU + 3 + c] = v[unsafe_offset=3 + c] * 0.5
        frames[o + 2 * JOY_NU + 6] = h.along(
            v[unsafe_offset=0], v[unsafe_offset=1]
        )
        frames[o + 2 * JOY_NU + 7] = h.across(
            v[unsafe_offset=0], v[unsafe_offset=1]
        )
        frames[o + 2 * JOY_NU + 8] = v[unsafe_offset=2]
        frames[o + 2 * JOY_NU + 9] = q[unsafe_offset=2]
        var low = 1e30
        for p in range(HOI_PAIRS):
            var touching = hoi_touches(wp, p)
            frames[r + F_LABEL + p] = 1.0 if touching else 0.0
            labelled[p] = labelled[p] or touching
            low = min(low, work[_W_DIST + p])
        nearest[f] = low
    # the contact term counts the pairs that a hold needs, and those that the
    # clip ever has in contact
    for p in range(HOI_PAIRS):
        t[H_PAIR_W + p] = 1.0 if labelled[p] or t[H_REQ + p] > 0 else 0.0
    return HoiTables(t^, tree^, frames^, nearest^)
