"""The rows of a step as `rows.mojo` wants them, from what the model and the
collision kernels leave: a joint's record gives a `JointLimit`, a contact's
record a `Contact`, and the two geoms that touch its nearest points.

Both targets call these. The host finds a contact's geoms by trying them all;
the device is told (`warp_pairs`, `KEEP_PAIR`).
"""

from std.math import sqrt

from ..collision.collision_primitives import seg_weights
from ..collision.contact_frame import contact_tangent_frame
from ..constants import GEOM_PLANE, GEOM_SPHERE, GEOM_CAPSULE
from ..gpu.constants import (
    MJ_MINMU, MODEL_GEOM_SIZE, GEOM_IDX_TYPE, GEOM_IDX_BODY, GEOM_IDX_POS_X,
    GEOM_IDX_POS_Y, GEOM_IDX_POS_Z, GEOM_IDX_QUAT_X, GEOM_IDX_RADIUS,
    GEOM_IDX_HALF_LENGTH,
    CONTACT_SPEC_MARGIN_TEST, CONTACT_IDX_BODY_A,
    CONTACT_IDX_BODY_B, CONTACT_IDX_POS_X, CONTACT_IDX_NX, CONTACT_IDX_DIST,
    CONTACT_IDX_INCLUDEMARGIN, CONTACT_IDX_FRICTION, CONTACT_IDX_CONDIM,
    CONTACT_IDX_FRAME_T1_X, CONTACT_IDX_SOLREF_0, CONTACT_IDX_SOLIMP_0,
    MODEL_META_IDX_IMPRATIO, MODEL_META_IDX_SOLREF_LIMIT_0,
    MODEL_META_IDX_SOLREF_LIMIT_1, MODEL_META_IDX_SOLIMP_LIMIT_0,
    MODEL_META_IDX_TIMESTEP,
    JOINT_IDX_TYPE, JOINT_IDX_RANGE_MIN, JOINT_IDX_RANGE_MAX, JOINT_IDX_MARGIN,
    JOINT_IDX_SOLREF_LIMIT_0, JOINT_IDX_SOLREF_LIMIT_1,
    JOINT_IDX_SOLIMP_LIMIT_0,
)
from ..joint_types import JNT_HINGE, JNT_SLIDE
from ..kinematics.quat_math import gpu_quat_rotate
from .rows import Contact, RowLaw, row_law
from .spatial import Ptr, V3, dot3


@always_inline
def _at3[DTYPE: DType](p: Ptr[DTYPE], i: Int) -> V3[DTYPE]:
    return V3[DTYPE](
        p[unsafe_offset=i], p[unsafe_offset=i + 1], p[unsafe_offset=i + 2])


# ── joint limits ────────────────────────────────────────────────────────────


@fieldwise_init
struct JointLimit[DTYPE: DType](ImplicitlyCopyable, Movable):
    """One side of a joint's range."""

    var on: Bool  # past it, margin included: there is a row
    var sign: Scalar[Self.DTYPE]  # +1 the lower one, -1 the upper
    var inv_diag: Scalar[Self.DTYPE]
    var law: RowLaw[Self.DTYPE]

    @always_inline
    def residual(
        self, v: Scalar[Self.DTYPE], a: Scalar[Self.DTYPE]
    ) -> Scalar[Self.DTYPE]:
        """The row's `r`: it pushes when this is negative."""
        return self.sign * a + self.law.b * self.sign * v + self.law.spring


@always_inline
def joint_limit[
    DTYPE: DType
](
    joint: Ptr[DTYPE],  # its record
    side: Int,  # 0 the lower limit, 1 the upper
    q: Scalar[DTYPE], invweight: Scalar[DTYPE],  # `dof_invweight0`
    meta: Ptr[DTYPE],
) -> JointLimit[DTYPE] where DTYPE.is_floating_point():
    """`newton_warp`'s limit rows."""
    comptime S = Scalar[DTYPE]
    var s = S(1) if side == 0 else S(-1)
    var off = JointLimit[DTYPE](False, s, 0, RowLaw[DTYPE](0, 0, 0, 0, 0))
    var jt = Int(joint[unsafe_offset=JOINT_IDX_TYPE])
    if jt != JNT_HINGE and jt != JNT_SLIDE:
        return off
    var lo = joint[unsafe_offset=JOINT_IDX_RANGE_MIN]
    var hi = joint[unsafe_offset=JOINT_IDX_RANGE_MAX]
    if lo < S(-1e9) or hi > S(1e9):
        return off
    var p = (q - lo if side == 0 else hi - q) - joint[
        unsafe_offset=JOINT_IDX_MARGIN
    ]
    if p >= 0:
        return off
    var tc = joint[unsafe_offset=JOINT_IDX_SOLREF_LIMIT_0]
    var dr = joint[unsafe_offset=JOINT_IDX_SOLREF_LIMIT_1]
    if tc == 0:
        tc = meta[unsafe_offset=MODEL_META_IDX_SOLREF_LIMIT_0]
    if dr == 0:
        dr = meta[unsafe_offset=MODEL_META_IDX_SOLREF_LIMIT_1]
    var i = JOINT_IDX_SOLIMP_LIMIT_0
    var imp = joint
    if (
        joint[unsafe_offset=i + 1] <= 0 and joint[unsafe_offset=i + 2] <= 0
    ):  # none of its own
        i = MODEL_META_IDX_SOLIMP_LIMIT_0
        imp = meta
    return JointLimit[DTYPE](
        True, s, 1 / invweight,
        row_law[DTYPE](
            p, tc, dr, imp[unsafe_offset=i], imp[unsafe_offset=i + 1],
            imp[unsafe_offset=i + 2], imp[unsafe_offset=i + 3],
            imp[unsafe_offset=i + 4], meta[unsafe_offset=MODEL_META_IDX_TIMESTEP],
        ),
    )


# ── contacts ────────────────────────────────────────────────────────────────

# What `contact_kind` says of a record.
comptime CONTACT_APART = 0  # no row: the gap is over its margin
comptime CONTACT_ROWS = 1
comptime CONTACT_SPECULATIVE = 2  # and what has no derivative here
comptime CONTACT_CONDIM = 3
comptime CONTACT_ELLIPTIC = 4


@always_inline
def contact_kind[
    DTYPE: DType
](c: Ptr[DTYPE], elliptic: Bool) -> Int:
    var margin = c[unsafe_offset=CONTACT_IDX_INCLUDEMARGIN]
    if margin >= Scalar[DTYPE](CONTACT_SPEC_MARGIN_TEST):
        return CONTACT_SPECULATIVE
    if c[unsafe_offset=CONTACT_IDX_DIST] >= margin:
        return CONTACT_APART
    var condim = Int(c[unsafe_offset=CONTACT_IDX_CONDIM])
    if condim != 1 and condim != 3:
        return CONTACT_CONDIM
    if condim > 1 and elliptic:
        return CONTACT_ELLIPTIC
    return CONTACT_ROWS


@always_inline
def contact_body[DTYPE: DType](c: Ptr[DTYPE], side: Int) -> Int:
    """A record's first or second body, 0 for the world."""
    return max(
        0,
        Int(
            c[
                unsafe_offset=CONTACT_IDX_BODY_A if side
                == 0 else CONTACT_IDX_BODY_B
            ]
        ),
    )


@always_inline
def contact_from_record[
    DTYPE: DType
](
    c: Ptr[DTYPE],
    # the centres of mass of the two bodies' trees
    com_a: V3[DTYPE], com_b: V3[DTYPE],
    body_invweight0: Ptr[DTYPE], meta: Ptr[DTYPE],
) -> Contact[DTYPE] where DTYPE.is_floating_point():
    """A `CONTACT_ROWS` record, without its active rows (`find_active`) nor its
    nearest points (`contact_geometry`)."""
    comptime O = V3[DTYPE](0)
    var ba = contact_body(c, 0)
    var bb = contact_body(c, 1)
    var condim = Int(c[unsafe_offset=CONTACT_IDX_CONDIM])
    var x = _at3(c, CONTACT_IDX_POS_X)
    var n = _at3(c, CONTACT_IDX_NX)
    var hint = _at3(c, CONTACT_IDX_FRAME_T1_X)
    var f = contact_tangent_frame[DTYPE](
        n[0], n[1], n[2], hint[0], hint[1], hint[2]
    )
    var mu = max(
        Scalar[DTYPE](MJ_MINMU), c[unsafe_offset=CONTACT_IDX_FRICTION]
    )
    var diag = Scalar[DTYPE](0)
    if ba > 0:
        diag += body_invweight0[unsafe_offset=ba * 2]
    if bb > 0:
        diag += body_invweight0[unsafe_offset=bb * 2]
    if condim > 1:
        var impratio = meta[unsafe_offset=MODEL_META_IDX_IMPRATIO]
        if impratio < Scalar[DTYPE](1e-6):
            impratio = 1
        diag *= 2 * mu * mu / impratio * (1 + mu * mu)
    var i = CONTACT_IDX_SOLIMP_0
    return Contact[DTYPE](
        ba, bb, 1 if condim == 1 else 4, 0, x - com_a, x - com_b,
        n, V3[DTYPE](f[0], f[1], f[2]), V3[DTYPE](f[3], f[4], f[5]),
        mu, 1 / diag,
        row_law[DTYPE](
            c[unsafe_offset=CONTACT_IDX_DIST]
            - c[unsafe_offset=CONTACT_IDX_INCLUDEMARGIN],
            c[unsafe_offset=CONTACT_IDX_SOLREF_0],
            c[unsafe_offset=CONTACT_IDX_SOLREF_0 + 1],
            c[unsafe_offset=i], c[unsafe_offset=i + 1],
            c[unsafe_offset=i + 2], c[unsafe_offset=i + 3],
            c[unsafe_offset=i + 4],
            meta[unsafe_offset=MODEL_META_IDX_TIMESTEP],
        ),
        hint, False, O, O, O, O, 0, 0,
    )


@fieldwise_init
struct GeomPose[DTYPE: DType](ImplicitlyCopyable, Movable):
    var type: Int
    var x: V3[Self.DTYPE]  # its centre, in the world
    var z: V3[Self.DTYPE]  # its axis (a plane's normal)
    var radius: Scalar[Self.DTYPE]
    var half: Scalar[Self.DTYPE]  # half of a capsule's segment, 0 for a sphere

    @always_inline
    def round(self) -> Bool:
        return self.type == GEOM_SPHERE or self.type == GEOM_CAPSULE


@always_inline
def geom_body[DTYPE: DType](g: Int, geoms: Ptr[DTYPE]) -> Int:
    return max(0, Int(geoms[unsafe_offset=g * MODEL_GEOM_SIZE + GEOM_IDX_BODY]))


@always_inline
def geom_pose[
    DTYPE: DType
](
    g: Int, geoms: Ptr[DTYPE], xpos: Ptr[DTYPE], xquat: Ptr[DTYPE]
) -> GeomPose[DTYPE] where DTYPE.is_floating_point():
    var r = g * MODEL_GEOM_SIZE
    var type = Int(geoms[unsafe_offset=r + GEOM_IDX_TYPE])
    var z = gpu_quat_rotate(
        geoms[unsafe_offset=r + GEOM_IDX_QUAT_X],
        geoms[unsafe_offset=r + GEOM_IDX_QUAT_X + 1],
        geoms[unsafe_offset=r + GEOM_IDX_QUAT_X + 2],
        geoms[unsafe_offset=r + GEOM_IDX_QUAT_X + 3],
        Scalar[DTYPE](0), Scalar[DTYPE](0), Scalar[DTYPE](1),
    )
    var o = GeomPose[DTYPE](
        type,
        V3[DTYPE](
            geoms[unsafe_offset=r + GEOM_IDX_POS_X],
            geoms[unsafe_offset=r + GEOM_IDX_POS_Y],
            geoms[unsafe_offset=r + GEOM_IDX_POS_Z],
        ),
        V3[DTYPE](z[0], z[1], z[2]),
        geoms[unsafe_offset=r + GEOM_IDX_RADIUS],
        geoms[unsafe_offset=r + GEOM_IDX_HALF_LENGTH] if type
        == GEOM_CAPSULE else Scalar[DTYPE](0),
    )
    var b = geom_body(g, geoms)
    if b > 0:
        var qx = xquat[unsafe_offset=b * 4]
        var qy = xquat[unsafe_offset=b * 4 + 1]
        var qz = xquat[unsafe_offset=b * 4 + 2]
        var qw = xquat[unsafe_offset=b * 4 + 3]
        var w = gpu_quat_rotate(qx, qy, qz, qw, o.x[0], o.x[1], o.x[2])
        var u = gpu_quat_rotate(qx, qy, qz, qw, o.z[0], o.z[1], o.z[2])
        o.x = _at3(xpos, b * 3) + V3[DTYPE](w[0], w[1], w[2])
        o.z = V3[DTYPE](u[0], u[1], u[2])
    return o


@always_inline
def contact_geometry[
    DTYPE: DType
](
    mut con: Contact[DTYPE], c: Ptr[DTYPE], A: GeomPose[DTYPE],
    B: GeomPose[DTYPE],
) -> Bool where DTYPE.is_floating_point():
    """The two nearest points of `con`, from its record and its two geoms, `A`
    on its first body. False, and nothing written, when those geoms do not
    give this contact."""
    comptime NEAR = 1e-9 if DTYPE == DType.float64 else 1e-4
    comptime O = V3[DTYPE](0)
    var x = _at3(c, CONTACT_IDX_POS_X)
    var dist = c[unsafe_offset=CONTACT_IDX_DIST]
    if not A.round():
        return False
    var ha = A.z * A.half
    if B.type == GEOM_PLANE and con.b == 0:
        for side in range(2):
            var end = A.x + (ha if side == 0 else -ha)
            var off = end - x - con.n * (A.radius + dist / 2)
            if (
                dot3(off, off) + dot3(B.z - con.n, B.z - con.n)
            ) >= Scalar[DTYPE](NEAR * NEAR):
                continue
            con.plane = True
            con.ra = end - x
            # a sphere's tangents do not move; nor, here, do those of a capsule
            # that stands straight up, where they are not defined
            var along = dot3(con.hint, con.t1)
            if A.type == GEOM_CAPSULE and along > Scalar[DTYPE](1e-6):
                con.hint = con.hint / along
            else:
                con.hint = O
            return True
        return False
    if not B.round():
        return False
    var hb = B.z * B.half
    var a0 = A.x - ha
    var a1 = A.x + ha
    var b0 = B.x - hb
    var b1 = B.x + hb
    var w = Array[Scalar[DTYPE], 4](fill=0)
    var np = seg_weights[DTYPE](
        w, a0[0], a0[1], a0[2], a1[0], a1[1], a1[2],
        b0[0], b0[1], b0[2], b1[0], b1[1], b1[2],
    )
    for i in range(np):
        var s = w[2 * i]
        var t = w[2 * i + 1]
        var xa = a0 + ha * (2 * s)
        var xb = b0 + hb * (2 * t)
        var gap = xa - xb
        var length = sqrt(dot3(gap, gap))
        var half = (B.radius - A.radius) / 2
        var off = (xa + xb) / 2 + con.n * half - x
        var turn = gap - con.n * length
        var err = length - A.radius - B.radius - dist
        if length < Scalar[DTYPE](1e-9) or (
            dot3(off, off) + dot3(turn, turn) + err * err
        ) >= Scalar[DTYPE](NEAR * NEAR):
            continue
        con.ra = xa - x
        con.rb = xb - x
        con.ua = A.z if s > 0 and s < 1 else O
        con.ub = B.z if t > 0 and t < 1 else O
        con.length = length
        con.half = half
        # MuJoCo's default axis, as `contact_tangent_frame` has it
        var u = V3[DTYPE](0, 1, 0) if abs(
            con.n[1]
        ) < 0.5 else V3[DTYPE](0, 0, 1)
        con.hint = u / dot3(u, con.t1)
        return True
    return False
