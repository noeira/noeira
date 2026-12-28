"""The rows of a step as `rows.mojo` wants them, from what the model and the
collision kernels leave: a joint's record gives a `JointLimit`, a contact's
record a `Contact`, and the two geoms that touch its nearest points.

Both targets call these. The host finds a contact's geoms by trying them all;
the device is told (`warp_pairs`, `KEEP_PAIR`).

A RECORD DOES NOT SAY WHAT IT IS ON. `contact_geometry` makes the contact again
from the two geoms and keeps what gives the record's point, normal and
distance: so nothing here can differ from the collision routines without the
contact being refused. For a capsule on a box the place along the axis is the
collision routines' own (`capsule_box_slides` calls them); what is found again
is which of their rules gave it, by its value. So is the way a capsule whose
axis is in the box is moved out of it (`capsule_box_exit`): the contact is made
again where it was found, and compared with the record moved there.
"""

from std.math import sqrt

from ..collision.collision_primitives import (
    seg_weights, segment_box_depth, _capsule_box_best_segment_pos,
    _capsule_box_second_pos,
)
from ..collision.contact_frame import contact_tangent_frame
from ..constants import GEOM_PLANE, GEOM_SPHERE, GEOM_CAPSULE, GEOM_BOX
from ..gpu.constants import (
    MJ_MINMU, MODEL_GEOM_SIZE, GEOM_IDX_TYPE, GEOM_IDX_BODY, GEOM_IDX_POS_X,
    GEOM_IDX_POS_Y, GEOM_IDX_POS_Z, GEOM_IDX_QUAT_X, GEOM_IDX_RADIUS,
    GEOM_IDX_HALF_LENGTH, GEOM_IDX_HALF_X,
    CONTACT_SPEC_MARGIN_TEST, CONTACT_IDX_BODY_A,
    CONTACT_IDX_BODY_B, CONTACT_IDX_POS_X, CONTACT_IDX_NX, CONTACT_IDX_DIST,
    CONTACT_IDX_INCLUDEMARGIN, CONTACT_IDX_FRICTION, CONTACT_IDX_FRICTION_SPIN,
    CONTACT_IDX_CONDIM,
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
from .rows import (
    Contact, Exit, RowLaw, row_law, FEATURE_NONE, FEATURE_FACE, FEATURE_EDGE,
    FEATURE_CORNER, FEATURE_INSIDE, FEATURE_ON_PLANE, RULE_NONE, RULE_END,
    RULE_NEAR_EDGE, RULE_NEAR_CORNER, RULE_WIDTH, RULE_ALONG, RULE_CROSS,
)
from .spatial import Ptr, V3, dot3, cross3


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
    if condim != 1 and condim != 3 and not (condim == 4 and elliptic):
        return CONTACT_CONDIM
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
    elliptic: Bool,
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
    var rows = 1
    var cone = False
    var s_n = Scalar[DTYPE](1)
    var mu_spin = Scalar[DTYPE](0)
    if condim > 1:
        var impratio = meta[unsafe_offset=MODEL_META_IDX_IMPRATIO]
        if impratio < Scalar[DTYPE](1e-6):
            impratio = 1
        if elliptic:
            # `newton_warp._contact_params`: `D_n / s_n^2`, which is `D_t /
            # mu^2` and `D_spin / mu_spin^2` too
            cone = True
            rows = condim
            s_n = mu / sqrt(impratio)
            diag *= s_n * s_n
            if condim > 3:
                mu_spin = max(
                    Scalar[DTYPE](0), c[unsafe_offset=CONTACT_IDX_FRICTION_SPIN]
                )
        else:
            rows = 4
            diag *= 2 * mu * mu / impratio * (1 + mu * mu)
    var i = CONTACT_IDX_SOLIMP_0
    return Contact[DTYPE](
        ba, bb, rows, 0, x - com_a, x - com_b,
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
        False, O, O, O, Exit[DTYPE].none(), FEATURE_NONE, RULE_NONE, cone, s_n, mu_spin,
    )


@fieldwise_init
struct GeomPose[DTYPE: DType](ImplicitlyCopyable, Movable):
    var type: Int
    var x: V3[Self.DTYPE]  # its centre, in the world
    var z: V3[Self.DTYPE]  # its axis (a plane's normal)
    var radius: Scalar[Self.DTYPE]
    var half: Scalar[Self.DTYPE]  # half of a capsule's segment, 0 for a sphere
    # a box: its two other axes and its half sizes; 0 for the rest
    var ex: V3[Self.DTYPE]
    var ey: V3[Self.DTYPE]
    var size: V3[Self.DTYPE]

    @always_inline
    def round(self) -> Bool:
        return self.type == GEOM_SPHERE or self.type == GEOM_CAPSULE

    @always_inline
    def local(self, p: V3[Self.DTYPE]) -> V3[Self.DTYPE]:
        """A vector of the world, in a box's axes."""
        return V3[Self.DTYPE](
            dot3(p, self.ex), dot3(p, self.ey), dot3(p, self.z)
        )

    @always_inline
    def world(self, l: V3[Self.DTYPE]) -> V3[Self.DTYPE]:
        return self.ex * l[0] + self.ey * l[1] + self.z * l[2]


@always_inline
def geom_body[DTYPE: DType](g: Int, geoms: Ptr[DTYPE]) -> Int:
    return max(0, Int(geoms[unsafe_offset=g * MODEL_GEOM_SIZE + GEOM_IDX_BODY]))


@always_inline
def geom_pose[
    DTYPE: DType,
    # False: a box's axes and sizes are not read (the device's kernel for a
    # model whose list of pairs has no box)
    BOXES: Bool = True,
](
    g: Int, geoms: Ptr[DTYPE], xpos: Ptr[DTYPE], xquat: Ptr[DTYPE]
) -> GeomPose[DTYPE] where DTYPE.is_floating_point():
    comptime S = Scalar[DTYPE]
    comptime O = V3[DTYPE](0)
    var r = g * MODEL_GEOM_SIZE
    var type = Int(geoms[unsafe_offset=r + GEOM_IDX_TYPE])
    var gx = geoms[unsafe_offset=r + GEOM_IDX_QUAT_X]
    var gy = geoms[unsafe_offset=r + GEOM_IDX_QUAT_X + 1]
    var gz = geoms[unsafe_offset=r + GEOM_IDX_QUAT_X + 2]
    var gw = geoms[unsafe_offset=r + GEOM_IDX_QUAT_X + 3]
    var z = gpu_quat_rotate(gx, gy, gz, gw, S(0), S(0), S(1))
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
        == GEOM_CAPSULE else S(0),
        O, O, O,
    )
    comptime if BOXES:
        if type == GEOM_BOX:
            var ex = gpu_quat_rotate(gx, gy, gz, gw, S(1), S(0), S(0))
            var ey = gpu_quat_rotate(gx, gy, gz, gw, S(0), S(1), S(0))
            o.ex = V3[DTYPE](ex[0], ex[1], ex[2])
            o.ey = V3[DTYPE](ey[0], ey[1], ey[2])
            o.size = V3[DTYPE](
                geoms[unsafe_offset=r + GEOM_IDX_HALF_X],
                geoms[unsafe_offset=r + GEOM_IDX_HALF_X + 1],
                geoms[unsafe_offset=r + GEOM_IDX_HALF_X + 2],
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
        comptime if BOXES:
            if type == GEOM_BOX:
                var ux = gpu_quat_rotate(
                    qx, qy, qz, qw, o.ex[0], o.ex[1], o.ex[2]
                )
                var uy = gpu_quat_rotate(
                    qx, qy, qz, qw, o.ey[0], o.ey[1], o.ey[2]
                )
                o.ex = V3[DTYPE](ux[0], ux[1], ux[2])
                o.ey = V3[DTYPE](uy[0], uy[1], uy[2])
    return o


# ── a box ───────────────────────────────────────────────────────────────────


@always_inline
def _unit[DTYPE: DType](i: Int) -> V3[DTYPE]:
    comptime S = Scalar[DTYPE]
    return V3[DTYPE](
        S(1) if i == 0 else S(0), S(1) if i == 1 else S(0),
        S(1) if i == 2 else S(0),
    )


@always_inline
def _corner[DTYPE: DType](i: Int, s: V3[DTYPE]) -> V3[DTYPE]:
    """Corner `i` of a box, MuJoCo's numbering: a bit an axis."""
    return V3[DTYPE](
        s[0] if i & 1 != 0 else -s[0], s[1] if i & 2 != 0 else -s[1],
        s[2] if i & 4 != 0 else -s[2],
    )


@always_inline
def _default_hint[DTYPE: DType](con: Contact[DTYPE]) -> V3[DTYPE]:
    """MuJoCo's default axis, as `contact_tangent_frame` has it, over the first
    tangent's length across the normal."""
    var u = V3[DTYPE](0, 1, 0) if abs(con.n[1]) < 0.5 else V3[DTYPE](0, 0, 1)
    return u / dot3(u, con.t1)


@fieldwise_init
struct CapsuleSlides[DTYPE: DType](ImplicitlyCopyable, Movable):
    """Where MuJoCo puts a capsule's one or two points on a box: `t` along the
    axis, -1 to 1; the rule that gave it (`RULE_*`; -1: none that is known
    here); and t's derivative in the capsule's centre (`dp`) and half axis
    (`dh`), all in the box's axes."""

    var n: Int
    var t0: Scalar[Self.DTYPE]
    var rule0: Int
    var dp0: V3[Self.DTYPE]
    var dh0: V3[Self.DTYPE]
    var t1: Scalar[Self.DTYPE]
    var rule1: Int
    var dp1: V3[Self.DTYPE]
    var dh1: V3[Self.DTYPE]


@always_inline
def capsule_box_slides[
    DTYPE: DType
](
    pos: V3[DTYPE], hax: V3[DTYPE],  # the capsule, in the box's axes
    s: V3[DTYPE], radius: Scalar[DTYPE], margin: Scalar[DTYPE],
) -> CapsuleSlides[DTYPE] where DTYPE.is_floating_point():
    """`box_capsule_manifold`'s two places, by its own two functions, and how
    each moves with the capsule.

    THE FIRST is an end of the axis, or the nearest of the axis to an edge's
    line (across the edge) or to a corner: a projection, whose derivative is
    written here and whose value is checked against the one returned.

    THE SECOND is an end, or the first moved by a length that one of MuJoCo's
    rules gives. Which rule is not returned, so each one's value is made again
    and the one that gives the place is kept:

        RULE_WIDTH   t0 +- 2 s[i] / |hax[i]|       the box's width, across
        RULE_ALONG   t0 +- s[j] (1 +- x1) / |hax[j]|   to the end of the edge
                     the first is on, at `x1` along it
        RULE_CROSS   (+-s[i] - pos[i]) / hax[i]    the plane of a side
    """
    comptime S = Scalar[DTYPE]
    comptime O = V3[DTYPE](0)
    comptime TOL = 1e-9 if DTYPE == DType.float64 else 1e-4
    var out = CapsuleSlides[DTYPE](0, 0, RULE_END, O, O, 0, RULE_END, O, O)
    var cltype = -4
    var clface = -1
    var clcorner = 0
    var cledge = 0
    var x1 = S(0)
    var t = _capsule_box_best_segment_pos[DTYPE](
        pos[0], pos[1], pos[2], hax[0], hax[1], hax[2], s[0], s[1], s[2],
        radius, margin, cltype, clface, clcorner, cledge, x1,
    )
    if cltype == -4:
        return out
    out.n = 1
    out.t0 = t
    var j = cledge
    var ej = _unit[DTYPE](j)
    # of `x1`, where on its edge the first point is
    var dx1p = O
    var dx1h = O
    if cltype >= 0:
        if cltype % 3 == 1:
            var w = _corner(clcorner, s) - pos
            var h = hax
            var line = cltype // 3 == 1
            if line:
                w = w - ej * w[j]
                h = h - ej * h[j]
            var q = dot3(h, h)
            var tt = dot3(h, w) / q
            out.rule0 = RULE_NEAR_EDGE if line else RULE_NEAR_CORNER
            out.dp0 = -(h / q)
            out.dh0 = (w - h * (2 * tt)) / q
            if not (abs(tt - t) < S(TOL)):
                out.rule0 = -1
        if cltype // 3 == 1:
            dx1p = (ej + out.dp0 * hax[j]) / s[j]
            dx1h = (ej * t + out.dh0 * hax[j]) / s[j]

    var sec = _capsule_box_second_pos[DTYPE](
        pos[0], pos[1], pos[2], hax[0], hax[1], hax[2], s[0], s[1], s[2],
        t, x1, cltype, clface, clcorner, cledge,
    )
    if not (sec > S(-3)):
        return out
    var t2 = t + sec
    out.n = 2
    out.t1 = t2
    if abs(abs(t2) - 1) < S(TOL):
        return out
    out.rule1 = -1
    if cltype < 0:
        for i in range(3):
            if i == clface:
                continue
            for side in range(2):
                var e = s[i] if side == 0 else -s[i]
                if abs((e - pos[i]) / hax[i] - t2) < S(TOL):
                    out.rule1 = RULE_CROSS
                    out.dp1 = -(_unit[DTYPE](i) / hax[i])
                    out.dh1 = -(_unit[DTYPE](i) * (t2 / hax[i]))
        return out
    if out.rule0 < 0:
        return out
    for i in range(3):
        for side in range(2):
            var sg = S(1) if side == 0 else S(-1)
            var w = 2 * s[i] / abs(hax[i])
            if abs(t + sg * w - t2) < S(TOL):
                out.rule1 = RULE_WIDTH
                out.dp1 = out.dp0
                out.dh1 = out.dh0 - _unit[DTYPE](i) * (sg * w / hax[i])
    if cltype // 3 == 1 and abs((pos[j] + hax[j] * t) / s[j] - x1) < S(TOL):
        for side in range(4):
            var sg = S(1) if side < 2 else S(-1)
            var es = S(1) if side % 2 == 0 else S(-1)
            var k = sg * s[j] / abs(hax[j])
            var w = k * (1 + es * x1)
            if abs(t + w - t2) < S(TOL):
                out.rule1 = RULE_ALONG
                out.dp1 = out.dp0 + dx1p * (k * es)
                out.dh1 = out.dh0 + dx1h * (k * es) - ej * (w / hax[j])
    return out


@always_inline
def capsule_box_exit[
    DTYPE: DType
](
    pos: V3[DTYPE], hax: V3[DTYPE],  # the capsule, in the box's axes
    s: V3[DTYPE], radius: Scalar[DTYPE],
) -> Exit[DTYPE] where DTYPE.is_floating_point():
    """How `box_capsule_manifold` moves the capsule out of the box first, by
    its own function, and how that changes with the pose; in the box's axes,
    and without `centre`.

    With `o` the way out, the depth is `sum s[i] |o[i]| + |o . hax| - o . pos`:
    its derivative in `pos` is `-o`. Across an edge, `o . hax` is 0. By a face,
    the contacts' normals are `o`: what the depth does cancels in them."""
    comptime S = Scalar[DTYPE]
    comptime O = V3[DTYPE](0)
    var x = S(0)
    var y = S(0)
    var z = S(0)
    var k = 0
    var depth = segment_box_depth[DTYPE](
        pos[0], pos[1], pos[2], hax[0], hax[1], hax[2], s[0], s[1], s[2],
        x, y, z, k,
    )
    var e = Exit[DTYPE].none()
    if not (depth > S(0)):
        return e
    e.shift = depth + radius
    e.out = V3[DTYPE](x, y, z)
    e.h = hax
    if k < 3:
        return e
    e.turns = True
    var c = cross3(_unit[DTYPE](k - 3), hax)
    e.across = _unit[DTYPE](k - 3) / dot3(c, e.out)
    e.reach = V3[DTYPE](
        s[0] if x > S(0) else (-s[0] if x < S(0) else S(0)),
        s[1] if y > S(0) else (-s[1] if y < S(0) else S(0)),
        s[2] if z > S(0) else (-s[2] if z < S(0) else S(0)),
    ) - pos
    return e


@always_inline
def _point_on_box[
    DTYPE: DType
](
    mut con: Contact[DTYPE],
    x: V3[DTYPE], dist: Scalar[DTYPE],  # the record's
    F: GeomPose[DTYPE], xp: V3[DTYPE], radius: Scalar[DTYPE],
) -> Bool where DTYPE.is_floating_point():
    """`box_sphere` for a sphere at `xp`, of `con`'s first body, on the box `F`
    of its second, as `con`'s nearest points. False, and nothing written, when
    it is not the record's."""
    comptime S = Scalar[DTYPE]
    comptime NEAR = 1e-9 if DTYPE == DType.float64 else 1e-4
    comptime O = V3[DTYPE](0)
    var l = F.local(xp - F.x)
    var cl = V3[DTYPE](
        max(-F.size[0], min(F.size[0], l[0])),
        max(-F.size[1], min(F.size[1], l[1])),
        max(-F.size[2], min(F.size[2], l[2])),
    )
    var d = l - cl
    var length = sqrt(dot3(d, d))
    var nclamp = 0
    var free = 0  # the axis an edge runs along
    var held = 0  # the one a face is across
    for i in range(3):
        if d[i] != 0:
            nclamp += 1
            held = i
        else:
            free = i
    # the record's normal is the one out of the box
    var outside = length > S(1e-10)
    if outside and nclamp > 1:
        var xb = F.x + F.world(cl)
        var half = -radius / 2
        var off = (xp + xb) / 2 + con.n * half - x
        var turn = xp - xb - con.n * length
        var err = length - radius - dist
        if (
            dot3(off, off) + dot3(turn, turn) + err * err
        ) >= Scalar[DTYPE](NEAR * NEAR):
            return False
        var along = F.world(_unit[DTYPE](free)) if nclamp == 2 else O
        con.ra = xp - x
        con.rb = xb - x
        con.ua = O
        con.ub = along
        con.length = length
        con.half = half
        con.feature = FEATURE_EDGE if nclamp == 2 else FEATURE_CORNER
    else:
        # a face: `g` from its plane to the centre, negative in the box, where
        # it is the nearest one (`box_sphere`'s order when two are as near)
        var g = length
        if not outside:
            var fx = F.size[0] - abs(l[0])
            var fy = F.size[1] - abs(l[1])
            var fz = F.size[2] - abs(l[2])
            held = 0 if fx <= fy and fx <= fz else (1 if fy <= fz else 2)
            g = -(F.size[held] - abs(l[held]))
        var m = F.world(_unit[DTYPE](held)) * (S(1) if l[held] >= 0 else S(-1))
        var off = xp - m * ((g + radius) / 2) - x
        var turn = m - con.n
        var err = g - radius - dist
        if (
            dot3(off, off) + dot3(turn, turn) + err * err
        ) >= Scalar[DTYPE](NEAR * NEAR):
            return False
        con.ra = xp - x
        con.rb = xp - x
        con.face = True
        con.feature = FEATURE_FACE if outside else FEATURE_INSIDE
    con.hint = _default_hint(con)
    return True


@always_inline
def _box_geometry[
    DTYPE: DType
](
    mut con: Contact[DTYPE], c: Ptr[DTYPE], A: GeomPose[DTYPE],
    B: GeomPose[DTYPE],
) -> Bool where DTYPE.is_floating_point():
    """`contact_geometry` when one of the two is a box: on the world's plane, or
    against a sphere or a capsule."""
    comptime NEAR = 1e-9 if DTYPE == DType.float64 else 1e-4
    comptime O = V3[DTYPE](0)
    var x = _at3(c, CONTACT_IDX_POS_X)
    var dist = c[unsafe_offset=CONTACT_IDX_DIST]
    if A.type == GEOM_BOX and B.type == GEOM_PLANE:
        if con.b != 0:
            return False
        for i in range(8):
            var corner = A.x + A.world(_corner(i, A.size))
            var off = corner - x - con.n * (dist / 2)
            var err = dot3(corner - B.x, B.z) - dist
            if (
                dot3(off, off) + dot3(B.z - con.n, B.z - con.n) + err * err
            ) >= Scalar[DTYPE](NEAR * NEAR):
                continue
            con.plane = True
            con.ra = corner - x
            con.hint = O
            con.feature = FEATURE_ON_PLANE
            return True
        return False
    # a sphere or a capsule comes first: the forward pass names a pair's geoms
    # by type, as MuJoCo does
    if B.type != GEOM_BOX or not A.round():
        return False
    if A.type == GEOM_SPHERE:
        return _point_on_box(con, x, dist, B, A.x, A.radius)
    var hp = A.z * A.half
    var p = B.local(A.x - B.x)
    var h = B.local(hp)
    var e = capsule_box_exit[DTYPE](p, h, B.size, A.radius)
    p = p + e.out * e.shift
    e.out = B.world(e.out)
    var way = e.out * e.shift
    var ax = A.x + way
    var cx = x + way / 2
    var sl = capsule_box_slides[DTYPE](
        p, h, B.size, A.radius,
        c[unsafe_offset=CONTACT_IDX_INCLUDEMARGIN] + e.shift,
    )
    for k in range(sl.n):
        var t = sl.t0 if k == 0 else sl.t1
        if not _point_on_box(
            con, cx, dist + e.shift, B, ax + hp * t, A.radius
        ):
            continue
        con.rule = sl.rule0 if k == 0 else sl.rule1
        if con.rule < 0:
            return False
        if con.rule > RULE_END:
            var a = B.world(sl.dp0 if k == 0 else sl.dp1)
            var b = B.world(sl.dh0 if k == 0 else sl.dh1)
            con.sh = hp
            con.sf = a
            con.st = cross3(hp, b - a * t)
        if e.shift > 0:
            e.h = hp
            e.across = B.world(e.across)
            e.reach = B.world(e.reach)
            e.centre = ax - cx
            con.exit = e
        return True
    return False


@always_inline
def contact_geometry[
    DTYPE: DType,
    BOXES: Bool = True,  # as `geom_pose`'s
    # True: `A` and `B` are the pair the contact came from (the device keeps
    # it). False: they are being tried (the host looks for them)
    KNOWN_PAIR: Bool = False,
](
    mut con: Contact[DTYPE], c: Ptr[DTYPE], A: GeomPose[DTYPE],
    B: GeomPose[DTYPE],
) -> Bool where DTYPE.is_floating_point():
    """The two nearest points of `con`, from its record and its two geoms, `A`
    on its first body. False when those geoms do not give this contact, or
    give it by a rule that has no derivative here."""
    comptime NEAR = 1e-9 if DTYPE == DType.float64 else 1e-4
    comptime O = V3[DTYPE](0)
    comptime if BOXES:
        if A.type == GEOM_BOX or B.type == GEOM_BOX:
            return _box_geometry(con, c, A, B)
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
            comptime if not KNOWN_PAIR:
                # a box's face may lie along the plane's direction: which of
                # the two the contact is on is told by the distance
                var err = dot3(end - B.x, B.z) - A.radius - dist
                if err * err >= Scalar[DTYPE](NEAR * NEAR):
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
        con.hint = _default_hint(con)
        return True
    return False
