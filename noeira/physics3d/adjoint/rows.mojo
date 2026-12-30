"""Constraint rows, backward: joint limits, and spheres and capsules on a plane
that does not move or on one another, and a box on that plane or against one of
them.

An active row, one whose `r = J a + b J v + k imp(p) p` is negative (`p` its
distance, margin taken off), adds `D(p) r (J lam)` to `psi`. `D` goes as
`imp / (1 - imp)`.

A LIMIT reads one joint: `limit_vjp`.

A CONTACT reads the motion of its two bodies at a point, which `smooth.mojo` has
as the sums of `lam`, `v` and `a` over the dofs above each. With `f` the
contact's force on one of those sums (`d psi / d sum`, `-f` on the other body)
and `Z` the sum itself, moving dof `j` under which a body hangs changes
psi by

    - f.(s_j x Z-)  +  s_j.( Z x* f )  +  s_j.g

The first term is the one the dynamics have too, and joins them. The second has
no `j` but `s_j`, so it is summed up the tree. `g` is the same for what the
contact's GEOMETRY does to psi when the body moves and the sums do not: the
distance, the point and the normal depend on the two nearest points, one on
each body's segment (a sphere's is its centre), and the tangents on the normal.

THE NEAREST POINTS SLIDE. With `D` from one to the other, `a . D = 0` for a
segment (axis `a`) whose nearest point is not one of its ends; its derivative
is a system of one or two unknowns, solved here backward.

On a plane the normal does not move, and a capsule's tangents follow its axis
(MuJoCo takes it as the first tangent, for planes only).

A BOX gives one of its features to a sphere, or to the point of a capsule's
axis that MuJoCo takes for a sphere (`records.capsule_box_slides`):

    a corner on the plane   a point of the box: the plane's case, radius 0
    a FACE                  the normal is the face's and turns with the box;
                            the point is under the sphere's centre. The same
                            when the centre is inside the box
    an edge, a corner       two nearest points, the edge's sliding along it

A CAPSULE'S POINT IS WHERE A RULE PUTS IT, at `t` along the axis, and the rule
is not always "the nearest": the second point of a capsule lying on a face is
its other end, or where its axis leaves the box. So the point is first taken
as fixed in the capsule, which leaves a force along the axis; times `dt`, the
rule's derivative in the capsule's pose seen from the box, that force is a
push on both bodies, equal and opposite (`sh`, `sf`, `st`).

A CAPSULE WHOSE AXIS IS IN THE BOX is moved out of it the short way, collided
there, and its contacts are put back (`segment_box_depth`). All of the above
is then about the capsule where it was moved to, and the way it was moved,
which changes with the pose too, gives three more terms (`Exit`).

ON THE ELLIPTIC CONE a contact is not rows that push or do not, but one cost
of all its rows together. With each row times its own scale (`ell_round`:
the normal's, the tangents', the spin's), `u` those rows' `r`, and `s` the
cost for a stiffness of one, the contact adds

    D(p) s'(u) . (scaled J lam)

to `psi`: `D r (J lam)` again, with the slope `s'` for `r`. What a row's force
moves by is then the curvature `s''` on the other rows', and the geometry is
the same. At condim 4 the fourth row is the spin, the bodies' angular
velocities along the normal: a moment along it, beside the force. `s` has a
corner where a contact goes from sticking to slipping, and from slipping to
letting go: no derivative there, as where a row starts to push.
"""

from std.math import sqrt, pow

from ..constraints.constraint_data import solref_spring_damper
from ..solver.elliptic_cone import ELL_SATISFIED, ELL_CONE
from ..solver.ell_round import ell_round_force, ell_round_hess
from .spatial import Sp, V3, dot3, cross3

comptime _MINIMP = 0.0001
comptime _MAXIMP = 0.9999

# What of a box a contact is on (`Contact.feature`).
comptime FEATURE_NONE = 0
comptime FEATURE_FACE = 1
comptime FEATURE_EDGE = 2
comptime FEATURE_CORNER = 3
comptime FEATURE_INSIDE = 4  # the other geom's centre is in the box
comptime FEATURE_ON_PLANE = 5  # a corner, on the plane
comptime FEATURES = 6

# The rule that puts a capsule's point along its axis (`Contact.rule`), in
# MuJoCo's `mjraw_CapsuleBox`.
comptime RULE_NONE = 0  # no capsule
comptime RULE_END = 1  # an end of the axis: it does not slide
comptime RULE_NEAR_EDGE = 2  # the nearest to an edge's line
comptime RULE_NEAR_CORNER = 3  # the nearest to a corner
comptime RULE_WIDTH = 4  # the first point, moved by the box's width across
comptime RULE_ALONG = 5  # the first point, moved to the end of its edge
comptime RULE_CROSS = 6  # where the axis leaves the box, by a side's plane
comptime RULES = 7


@fieldwise_init
struct RowLaw[DTYPE: DType](ImplicitlyCopyable, Movable):
    """What a row's distance gives: `r = J a + b J v + spring`."""

    var weight: Scalar[Self.DTYPE]  # D, times the row's constant diagonal
    var d_weight: Scalar[Self.DTYPE]  # its derivative in p
    var spring: Scalar[Self.DTYPE]  # k imp p
    var d_spring: Scalar[Self.DTYPE]
    var b: Scalar[Self.DTYPE]


@always_inline
def _clamp_imp[DTYPE: DType](v: Scalar[DTYPE]) -> Scalar[DTYPE]:
    return max(Scalar[DTYPE](_MINIMP), min(Scalar[DTYPE](_MAXIMP), v))


@always_inline
def row_law[
    DTYPE: DType
](
    p: Scalar[DTYPE],  # distance - margin, negative
    tc: Scalar[DTYPE], dr: Scalar[DTYPE],  # solref
    dmin_raw: Scalar[DTYPE], dmax_raw: Scalar[DTYPE],  # solimp
    width_raw: Scalar[DTYPE], mid: Scalar[DTYPE], power_raw: Scalar[DTYPE],
    h: Scalar[DTYPE],
) -> RowLaw[DTYPE] where DTYPE.is_floating_point():
    """`newton_warp._impedance_w` and `solref_spring_damper` with their
    derivatives: `weight = imp / (1 - imp)`."""
    var dmin = _clamp_imp(dmin_raw)
    var dmax = _clamp_imp(dmax_raw)
    var width = max(Scalar[DTYPE](1e-6), width_raw)
    var power = max(Scalar[DTYPE](1), power_raw)
    var x = -p / width
    var y = Scalar[DTYPE](0)
    var dy = Scalar[DTYPE](0)  # in x
    if x >= 1:
        y = 1
    elif x > 0:
        if power == 1:
            y = x
            dy = 1
        elif x <= mid:
            var a = 1 / pow(mid, power - 1)
            y = a * pow(x, power)
            dy = a * power * pow(x, power - 1)
        else:
            var c = 1 / pow(1 - mid, power - 1)
            y = 1 - c * pow(1 - x, power)
            dy = c * power * pow(1 - x, power - 1)
    var imp = dmin + y * (dmax - dmin)
    var d_imp = -dy * (dmax - dmin) / width
    var kb = solref_spring_damper[DTYPE, REFSAFE=True](tc, dr, dmax, h)
    return RowLaw[DTYPE](
        imp / (1 - imp), d_imp / ((1 - imp) * (1 - imp)),
        kb[0] * imp * p, kb[0] * (d_imp * p + imp), kb[1],
    )


@always_inline
def limit_vjp[
    DTYPE: DType
](
    s: Scalar[DTYPE],  # +1 the lower limit, -1 the upper
    law: RowLaw[DTYPE], inv_diag: Scalar[DTYPE],
    lam: Scalar[DTYPE], v: Scalar[DTYPE], a: Scalar[DTYPE],
) -> Tuple[Scalar[DTYPE], Scalar[DTYPE]]:
    """An ACTIVE limit's `(dpsi/dq, dpsi/dv)` on its joint."""
    var l = s * lam
    var r = s * a + law.b * s * v + law.spring
    return (
        s * inv_diag * l * (law.d_weight * r + law.weight * law.d_spring),
        s * inv_diag * l * law.weight * law.b,
    )


@fieldwise_init
struct Pushes[DTYPE: DType](ImplicitlyCopyable, Movable):
    """A contact's forces on one body's sums of `lam`, `v` and `a`, and the one
    on the moving dof's own axis."""

    var p: Sp[Self.DTYPE]
    var v: Sp[Self.DTYPE]
    var a: Sp[Self.DTYPE]
    var k: Sp[Self.DTYPE]


@fieldwise_init
struct Four[DTYPE: DType](ImplicitlyCopyable, Movable):
    """A number for each row of a contact on the elliptic cone: the normal, the
    two tangents, the spin (0 but at condim 4)."""

    var n: Scalar[Self.DTYPE]
    var x: Scalar[Self.DTYPE]
    var y: Scalar[Self.DTYPE]
    var s: Scalar[Self.DTYPE]

    @always_inline
    def dot(self, o: Self) -> Scalar[Self.DTYPE]:
        return self.n * o.n + self.x * o.x + self.y * o.y + self.s * o.s

    @always_inline
    def __mul__(self, k: Scalar[Self.DTYPE]) -> Self:
        return Self(self.n * k, self.x * k, self.y * k, self.s * k)


struct Cone[DTYPE: DType](ImplicitlyCopyable, Movable):
    """A contact's cost at `u`, its scaled rows' residuals, for a stiffness of
    one: the slope and the curvature, both the forward solver's own
    (`ell_round_force`, `ell_round_hess`)."""

    var zone: Int  # `ELL_*`
    var slope: Four[Self.DTYPE]
    # `ell_round_hess`'s rows: `c_n n + c_h q` and `c_t (t - h q)`, `q = h . t`
    var c_n: Scalar[Self.DTYPE]
    var c_h: Scalar[Self.DTYPE]
    var c_t: Scalar[Self.DTYPE]
    var h1: Scalar[Self.DTYPE]
    var h2: Scalar[Self.DTYPE]
    var h3: Scalar[Self.DTYPE]

    @always_inline
    def __init__(out self, u: Four[Self.DTYPE], mu: Scalar[Self.DTYPE]):
        comptime S = Scalar[Self.DTYPE]
        var g0 = S(0)
        var g1 = S(0)
        var g2 = S(0)
        var g3 = S(0)
        self.zone = ell_round_force[Self.DTYPE, 3](
            u.n, u.x, u.y, u.s, mu, S(1), g0, g1, g2, g3
        )
        self.slope = Four[Self.DTYPE](-g0, -g1, -g2, -g3)
        self.c_n = 0
        self.c_h = 0
        self.c_t = 0
        self.h1 = 0
        self.h2 = 0
        self.h3 = 0
        ell_round_hess[Self.DTYPE, 3](
            u.n, u.x, u.y, u.s, mu, S(1), self.c_n, self.c_h, self.c_t,
            self.h1, self.h2, self.h3,
        )

    @always_inline
    def curve(self, v: Four[Self.DTYPE]) -> Four[Self.DTYPE]:
        """What the slope moves by when `u` does by `v`."""
        var q = self.h1 * v.x + self.h2 * v.y + self.h3 * v.s
        var z = self.c_n * v.n + self.c_h * q
        var k = self.c_t * self.c_t
        var t = self.c_h * z - k * q
        return Four[Self.DTYPE](
            self.c_n * z, k * v.x + t * self.h1, k * v.y + t * self.h2,
            k * v.s + t * self.h3,
        )


@fieldwise_init
struct Curvature[DTYPE: DType](ImplicitlyCopyable, Movable):
    """A symmetric matrix on the motion at a contact: of the point (`d`: xx,
    yy, zz; `o`: xy, xz, yz), with the spin about the normal (`c`), and of the
    spin (`e`)."""

    var d: V3[Self.DTYPE]
    var o: V3[Self.DTYPE]
    var c: V3[Self.DTYPE]
    var e: Scalar[Self.DTYPE]


@fieldwise_init
struct Exit[DTYPE: DType](ImplicitlyCopyable, Movable):
    """How a capsule was moved out of a box before it was collided: by `out *
    shift`, out being a unit vector. The contact's distance is then the one
    found there less `shift`, and its point is half the way back.

    `out` is one of the box's axes; or the cross product of one of them, `e`,
    with the capsule's half axis `h`, which turns with both."""

    comptime V = V3[Self.DTYPE]

    var shift: Scalar[Self.DTYPE]  # 0: it was not moved
    var out: Self.V
    var turns: Bool  # `out` is a cross product
    # if `out` turns: e over the signed length of the product, so that
    # d out = across x dh, across out; and `shift`'s derivative in `out`
    var across: Self.V
    var reach: Self.V
    var centre: Self.V  # the capsule's, from the contact point, both moved
    var h: Self.V

    @staticmethod
    @always_inline
    def none() -> Self:
        comptime O = Self.V(0)
        return Self(0, O, False, O, O, O, O)


@fieldwise_init
struct Contact[DTYPE: DType](ImplicitlyCopyable, Movable):
    """A contact between body `a` and body `b`, 0 for one that does not move.
    The normal goes from `b` to `a`.

    The methods' `CONE=False` leaves out what is for the elliptic cone, for a
    kernel whose model has the other one."""

    comptime V = V3[Self.DTYPE]

    var a: Int
    var b: Int
    var rows: Int  # 1, the pyramid's 4, or the cone's 3 or 4
    var active: Int  # a bit a row; on the cone, its zone (`ELL_*`)
    # the contact point, from the centre of mass of each body's tree
    var xa: Self.V
    var xb: Self.V
    var n: Self.V
    var t1: Self.V
    var t2: Self.V
    var mu: Scalar[Self.DTYPE]
    var inv_diag: Scalar[Self.DTYPE]
    var law: RowLaw[Self.DTYPE]
    # what the first tangent is drawn from, over its length across the normal;
    # on a plane, 0 unless it is a capsule's axis
    var hint: Self.V
    var plane: Bool
    # the two nearest points, from the contact point (on a plane, `ra` only),
    # and the axes they slide along: 0 for a centre or an end
    var ra: Self.V
    var rb: Self.V
    var ua: Self.V
    var ub: Self.V
    var length: Scalar[Self.DTYPE]  # between them
    var half: Scalar[Self.DTYPE]  # half of b's radius less a's
    # a box's face (the box is `b`'s geom: the forward pass names a pair's
    # geoms by type, a sphere or a capsule before a box, as MuJoCo does); `ra`
    # and `rb` are both the other geom's centre
    var face: Bool
    # a capsule's point on a box: what it moves by as the rule's `t` does (half
    # the axis), and t's derivative as a force and a moment at the point, on
    # the capsule's body. The box's body has the opposite
    var sh: Self.V
    var sf: Self.V
    var st: Self.V
    # and if the capsule was moved out of the box first. `ra` and `rb` are
    # then those of the moved capsule, from the moved point
    var exit: Exit[Self.DTYPE]
    # what `records` found, for a test to count: `FEATURE_*`, `RULE_*`
    var feature: Int
    var rule: Int
    # on the elliptic cone: the scales of the normal and of the spin (`mu` is
    # the tangents'), and `inv_diag` is one stiffness for all the scaled rows
    var cone: Bool
    var s_n: Scalar[Self.DTYPE]
    var mu_spin: Scalar[Self.DTYPE]

    @always_inline
    def along(self, x: Self.V, w: Self.V) -> Four[Self.DTYPE]:
        """The cone's scaled rows of a motion: the point's and the angular."""
        return Four[Self.DTYPE](
            self.s_n * dot3(self.n, x), self.mu * dot3(self.t1, x),
            self.mu * dot3(self.t2, x), self.mu_spin * dot3(self.n, w),
        )

    @always_inline
    def force(self, f: Four[Self.DTYPE]) -> Self.V:
        """The force at the point of forces on the cone's scaled rows; the
        moment is `mu_spin f.s` along the normal."""
        return (
            self.n * (self.s_n * f.n) + self.t1 * (self.mu * f.x)
            + self.t2 * (self.mu * f.y)
        )

    @always_inline
    def cone_at(
        self, v: Self.V, a: Self.V, vw: Self.V, aw: Self.V
    ) -> Cone[Self.DTYPE]:
        """The cone, from `v` and `a` at the point and the angular ones, `a`'s
        less `b`'s."""
        var u = self.along(a + v * self.law.b, aw + vw * self.law.b)
        u.n += self.s_n * self.law.spring
        return Cone[Self.DTYPE](u, self.s_n)

    @always_inline
    def slips(self) -> Bool:
        return self.cone and self.active == ELL_CONE

    @always_inline
    def edge(self, k: Int) -> Self.V:
        """Row `k`'s direction, `n`, `n +- mu t1`, `n +- mu t2` in the solver's
        order."""
        if self.rows == 1:
            return self.n
        var m = self.mu if k % 2 == 0 else -self.mu
        return self.n + (self.t1 if k < 2 else self.t2) * m

    @always_inline
    def residual(self, k: Int, v: Self.V, a: Self.V) -> Scalar[Self.DTYPE]:
        """Row `k`'s `r`, from `v` and `a` at the point, `a`'s less `b`'s."""
        var d = self.edge(k)
        return dot3(d, a) + self.law.b * dot3(d, v) + self.law.spring

    @always_inline
    def find_active[
        CONE: Bool = True
    ](
        mut self, v: Self.V, a: Self.V, vw: Self.V, aw: Self.V
    ) -> Scalar[Self.DTYPE]:
        """Marks the rows that push, `v`, `a`, `vw` and `aw` as in `cone_at`.
        Returns the largest of their forces."""
        var w = self.law.weight * self.inv_diag
        comptime if CONE:
            if self.cone:
                var c = self.cone_at(v, a, vw, aw)
                self.active = 0 if c.zone == ELL_SATISFIED else c.zone
                return w * max(
                    self.s_n * abs(c.slope.n),
                    self.mu * max(abs(c.slope.x), abs(c.slope.y)),
                )
        var big = Scalar[Self.DTYPE](0)
        self.active = 0
        for k in range(self.rows):
            var r = self.residual(k, v, a)
            if r < 0:
                self.active |= 1 << k
                big = max(big, -w * r)
        return big

    @always_inline
    def curvature[
        CONE: Bool = True
    ](
        self, v: Self.V, a: Self.V, vw: Self.V, aw: Self.V
    ) -> Curvature[Self.DTYPE]:
        """The active rows' `sum of D e e'`; on the cone, `D` times the cost's
        curvature there."""
        var w = self.law.weight * self.inv_diag
        comptime if CONE:
            if self.cone:
                # a column an axis, and the spin's
                comptime O = Self.V(0)
                var c = self.cone_at(v, a, vw, aw)
                var fx = c.curve(self.along(Self.V(1, 0, 0), O)) * w
                var fy = c.curve(self.along(Self.V(0, 1, 0), O)) * w
                var fz = c.curve(self.along(Self.V(0, 0, 1), O)) * w
                var fs = c.curve(Four[Self.DTYPE](0, 0, 0, self.mu_spin)) * w
                var x = self.force(fx)
                var y = self.force(fy)
                return Curvature[Self.DTYPE](
                    Self.V(x[0], y[1], self.force(fz)[2]),
                    Self.V(x[1], x[2], y[2]), self.force(fs),
                    self.mu_spin * fs.s,
                )
        var d = Self.V(0)
        var o = Self.V(0)
        for k in range(self.rows):
            if (self.active >> k) & 1 == 0:
                continue
            var e = self.edge(k)
            d += Self.V(e[0] * e[0], e[1] * e[1], e[2] * e[2])
            o += Self.V(e[0] * e[1], e[0] * e[2], e[1] * e[2])
        return Curvature[Self.DTYPE](d * w, o * w, Self.V(0), 0)

    @always_inline
    def vjp[
        CONE: Bool = True
    ](
        self,
        pa: Sp[Self.DTYPE], va: Sp[Self.DTYPE], aa: Sp[Self.DTYPE],
        pb: Sp[Self.DTYPE], vb: Sp[Self.DTYPE], ab: Sp[Self.DTYPE],
    ) -> Tuple[Pushes[Self.DTYPE], Pushes[Self.DTYPE]]:
        """The active rows' forces on each body, from its sums of `lam` (`p`),
        `v` and `a`."""
        comptime S = Scalar[Self.DTYPE]
        var l = pa.at(self.xa) - pb.at(self.xb)
        var v = va.at(self.xa) - vb.at(self.xb)
        var a = aa.at(self.xa) - ab.at(self.xb)
        var gp = Self.V(0)
        var ga = Self.V(0)
        # of psi: in the distance, the normal, the two tangents
        var d_p = S(0)
        var h_n = Self.V(0)
        var h_1 = Self.V(0)
        var h_2 = Self.V(0)
        # the spin's moments, beside `gp` and `ga`
        var mp = Self.V(0)
        var ma = Self.V(0)
        var w = self.law.weight * self.inv_diag
        var rows = self.rows
        comptime if CONE:
            if self.cone:
                rows = 0
                var lw = pa.w() - pb.w()
                var vw = va.w() - vb.w()
                var aw = aa.w() - ab.w()
                var c = self.cone_at(v, a, vw, aw)
                var row = self.along(l, lw)
                var p = c.slope * w
                var q = c.curve(row) * w
                gp = self.force(p)
                ga = self.force(q)
                mp = self.n * (self.mu_spin * p.s)
                ma = self.n * (self.mu_spin * q.s)
                d_p = (
                    self.inv_diag * self.law.d_weight * c.slope.dot(row)
                    + self.law.d_spring * self.s_n * q.n
                )
                var u = a + v * self.law.b
                h_n = (
                    l * (self.s_n * p.n) + u * (self.s_n * q.n)
                    + lw * (self.mu_spin * p.s)
                    + (aw + vw * self.law.b) * (self.mu_spin * q.s)
                )
                h_1 = (l * p.x + u * q.x) * self.mu
                h_2 = (l * p.y + u * q.y) * self.mu
        for k in range(rows):
            if (self.active >> k) & 1 == 0:
                continue
            var e = self.edge(k)
            var el = dot3(e, l)
            var r = self.residual(k, v, a)
            gp += e * (w * r)
            ga += e * (w * el)
            d_p += self.inv_diag * el * (
                self.law.d_weight * r + self.law.weight * self.law.d_spring
            )
            var h = l * (w * r) + (a + v * self.law.b) * (w * el)
            h_n += h
            if self.rows > 1:
                var m = self.mu if k % 2 == 0 else -self.mu
                if k < 2:
                    h_1 += h * m
                else:
                    h_2 += h * m
        var gv = ga * self.law.b
        var mv = ma * self.law.b

        # ── the geometry ────────────────────────────────────────────────────
        # in the point, the bodies' motions fixed
        var g_x = (
            cross3(gp, pa.w() - pb.w()) + cross3(gv, va.w() - vb.w())
            + cross3(ga, aa.w() - ab.w())
        )
        # in a turn of the tangents about the normal
        var turn = dot3(h_1, self.t2) - dot3(h_2, self.t1)
        var n = self.n
        var fa: Self.V  # on each nearest point
        var fb = Self.V(0)
        var ta: Self.V  # and the moments
        var tb = Self.V(0)
        if self.plane:
            fa = n * d_p + g_x - n * (dot3(n, g_x) / 2)
            ta = cross3(self.hint, self.t2) * turn
        elif self.face:
            # the normal is the face's, out of the box. With `c` the other
            # geom's centre and `g = n.(c - face)`: the distance is g less the
            # radius, the point c - n (g + radius) / 2
            var g_n = (
                h_n - self.t1 * dot3(h_1, n) - self.t2 * dot3(h_2, n)
                - self.t2 * (turn * dot3(n, self.hint))
            )
            var k = d_p - dot3(g_x, n) / 2
            fa = g_x + n * k
            ta = Self.V(0)
            fb = -(n * k)
            tb = cross3(n, g_n - g_x * dot3(n, self.ra))
        else:
            var g_n = (
                h_n - self.t1 * dot3(h_1, n) - self.t2 * dot3(h_2, n)
                - self.t2 * (turn * dot3(n, self.hint)) + g_x * self.half
            )
            var across = (g_n - n * dot3(n, g_n)) / self.length + n * d_p
            fa = g_x / 2 + across
            fb = g_x / 2 - across
            # the slides
            var sa = dot3(fa, self.ua)
            var sb = dot3(fb, self.ub)
            var c = dot3(self.ua, self.ub)
            var x = cross3(self.ua, self.ub)
            var det = S(1)
            if dot3(self.ua, self.ua) > 0.5 and dot3(self.ub, self.ub) > 0.5:
                det = dot3(x, x)
            var za = (sa + c * sb) / det
            var zb = (sb + c * sa) / det
            var slide = self.ub * zb - self.ua * za
            fa += slide
            fb -= slide
            var gap = n * self.length
            ta = cross3(self.ua, gap) * -za
            tb = cross3(self.ub, gap) * zb
        if self.rule > RULE_END:
            # the capsule's point along its axis: the box's body is pushed at
            # that point too, which is not where `rb` is
            var z = dot3(fa, self.sh)
            var f = self.sf * z
            fa += f
            ta += self.st * z
            fb -= f
            tb -= self.st * z + cross3(self.ra - self.rb, f)
        if self.exit.shift > 0:
            # `fa` is what a move of the capsule does, so what one of the way
            # out does, but for the point, which goes half as far (all the
            # way out, then half of it back), and the distance, less `shift`
            ref e = self.exit
            var back = e.out * (e.shift / 2)
            var on_way = fa - g_x / 2
            var on_shift = dot3(on_way, e.out) - d_p
            # on the half axis, by the way's turn
            var on_h = Self.V(0)
            if e.turns:
                var y = e.reach * on_shift + on_way * e.shift
                on_h = cross3(y - e.out * dot3(e.out, y), e.across)
            var f = -(e.out * on_shift)
            var at = e.centre - back
            var t = cross3(e.h, on_h)
            # the levers below are from the moved point: the bodies' own are
            # half the way back, the capsule's, and out, the box's
            ta += t + cross3(at - self.ra, f) - cross3(back, fa)
            tb += (
                cross3(back, fb) - t - cross3(at - self.rb, f)
                + cross3(back * 2, on_way)  # the way turns with the box
            )
            fa += f
            fb -= f
        ta += (
            cross3(self.ra, fa) + cross3(pa.at(self.xa), gp)
            + cross3(va.at(self.xa), gv) + cross3(aa.at(self.xa), ga)
        )
        fa += cross3(pa.w(), gp) + cross3(va.w(), gv) + cross3(aa.w(), ga)
        tb += (
            cross3(self.rb, fb) - cross3(pb.at(self.xb), gp)
            - cross3(vb.at(self.xb), gv) - cross3(ab.at(self.xb), ga)
        )
        fb -= cross3(pb.w(), gp) + cross3(vb.w(), gv) + cross3(ab.w(), ga)
        comptime if CONE:
            ta += (
                cross3(pa.w(), mp) + cross3(va.w(), mv) + cross3(aa.w(), ma)
            )
            tb -= (
                cross3(pb.w(), mp) + cross3(vb.w(), mv) + cross3(ab.w(), ma)
            )
        comptime F = Sp[Self.DTYPE].force
        return (
            Pushes[Self.DTYPE](
                F(mp, gp, self.xa), F(mv, gv, self.xa), F(ma, ga, self.xa),
                F(ta, fa, self.xa),
            ),
            Pushes[Self.DTYPE](
                F(-mp, -gp, self.xb), F(-mv, -gv, self.xb),
                F(-ma, -ga, self.xb), F(tb, fb, self.xb),
            ),
        )
