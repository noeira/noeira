"""Constraint rows, backward: joint limits, and spheres and capsules on a plane
that does not move.

An active row, one whose `r = J a + b J v + k imp(p) p` is negative (`p` its
distance, margin taken off), adds `D(p) r (J lam)` to `psi`. `D` goes as
`imp / (1 - imp)`.

A LIMIT reads one joint: `limit_vjp`.

A CONTACT reads the motion of its body at a point, which `smooth.mojo` has as
the sums of `lam`, `v` and `a` over the dofs above. Were the contact carried by
the body like a part of it, "moving everything together changes nothing" would
hold as it does for the body's own terms, and the forces on the three sums
would do. It is not, in three ways, all linear in the moving dof's axis, so
they are ONE more force vector, `kappa` below, paired with the axis itself:

    the normal and the tangents stay where they are (the plane does not move);
    the point stays half way between the surfaces: it follows the ball along
    the plane, and half of the way towards it;
    a capsule's tangents turn with its axis, about the normal.
"""

from std.math import sqrt, pow

from ..constraints.constraint_data import solref_spring_damper
from .spatial import Ptr, Sp

comptime _MINIMP = 0.0001
comptime _MAXIMP = 0.9999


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
struct PlaneContact[DTYPE: DType](ImplicitlyCopyable, Movable):
    """A sphere, or an end of a capsule, on a fixed plane."""

    var body: Int
    var rows: Int  # 1, or the pyramid's 4
    var active: Int  # a bit a row
    # the contact point, from the centre of mass of the body's tree
    var x: Scalar[Self.DTYPE]
    var y: Scalar[Self.DTYPE]
    var z: Scalar[Self.DTYPE]
    var n: Sp[Self.DTYPE]  # angular half: the normal; linear: first tangent
    var t2: Sp[Self.DTYPE]  # angular half: second tangent; linear: the
    # capsule's axis over its length along the plane, or 0 for a sphere
    var mu: Scalar[Self.DTYPE]
    var rho: Scalar[Self.DTYPE]  # from the point to the ball's centre
    var inv_diag: Scalar[Self.DTYPE]
    var law: RowLaw[Self.DTYPE]

    @always_inline
    def edge(self, k: Int) -> Sp[Self.DTYPE]:
        """Row `k`'s direction (linear half), `n`, `n +- mu t1`, `n +- mu t2`
        in the solver's order, as the force vector of a unit push there."""
        var dx = self.n.a0
        var dy = self.n.a1
        var dz = self.n.a2
        if self.rows > 1:
            var m = self.mu if k % 2 == 0 else -self.mu
            if k < 2:
                dx += m * self.n.l0
                dy += m * self.n.l1
                dz += m * self.n.l2
            else:
                dx += m * self.t2.a0
                dy += m * self.t2.a1
                dz += m * self.t2.a2
        return self._push(dx, dy, dz)

    @always_inline
    def _push(
        self, fx: Scalar[Self.DTYPE], fy: Scalar[Self.DTYPE],
        fz: Scalar[Self.DTYPE],
    ) -> Sp[Self.DTYPE]:
        return Sp[Self.DTYPE](
            self.y * fz - self.z * fy, self.z * fx - self.x * fz,
            self.x * fy - self.y * fx, fx, fy, fz,
        )

    @always_inline
    def residual(
        self, k: Int, v: Sp[Self.DTYPE], a: Sp[Self.DTYPE]
    ) -> Scalar[Self.DTYPE]:
        """Row `k`'s `r`, from its body's sums of `v` and of `a`."""
        var d = self.edge(k)
        return d.dot(a) + self.law.b * d.dot(v) + self.law.spring

    @always_inline
    def add_vjp(
        self, p: Sp[Self.DTYPE], v: Sp[Self.DTYPE], a: Sp[Self.DTYPE],
        mut f_p: Sp[Self.DTYPE], mut f_v: Sp[Self.DTYPE],
        mut f_a: Sp[Self.DTYPE], mut kappa: Sp[Self.DTYPE],
    ):
        """Adds the active rows' forces on the sums of `lam` (`p`), `v` and
        `a`, and the one on the moving dof's own axis."""
        comptime S = Sp[Self.DTYPE]
        var gp = S.zero()
        var gv = S.zero()
        var ga = S.zero()
        var d_p = Scalar[Self.DTYPE](0)  # of psi in the distance
        var d_turn = Scalar[Self.DTYPE](0)  # in a turn about the normal
        var D = self.law.weight * self.inv_diag
        for k in range(self.rows):
            if (self.active >> k) & 1 == 0:
                continue
            var e = self.edge(k)
            var l = e.dot(p)
            var r = self.residual(k, v, a)
            gp = gp + e * (D * r)
            ga = ga + e * (D * l)
            gv = gv + e * (D * l * self.law.b)
            d_p += self.inv_diag * l * (
                self.law.d_weight * r + self.law.weight * self.law.d_spring
            )
            # n x the row's direction
            var t = self._push(
                self.n.a1 * e.l2 - self.n.a2 * e.l1,
                self.n.a2 * e.l0 - self.n.a0 * e.l2,
                self.n.a0 * e.l1 - self.n.a1 * e.l0,
            )
            d_turn += D * (r * t.dot(p) + l * (t.dot(a) + self.law.b * t.dot(v)))
        f_p = f_p + gp
        f_v = f_v + gv
        f_a = f_a + ga
        # g x w over the three sums, and g x (velocity of the point)
        var c0 = Scalar[Self.DTYPE](0)
        var c1 = Scalar[Self.DTYPE](0)
        var c2 = Scalar[Self.DTYPE](0)
        var q0 = Scalar[Self.DTYPE](0)
        var q1 = Scalar[Self.DTYPE](0)
        var q2 = Scalar[Self.DTYPE](0)
        for i in range(3):
            var g = gp if i == 0 else (gv if i == 1 else ga)
            var m = p if i == 0 else (v if i == 1 else a)
            c0 += g.l1 * m.a2 - g.l2 * m.a1
            c1 += g.l2 * m.a0 - g.l0 * m.a2
            c2 += g.l0 * m.a1 - g.l1 * m.a0
            var u0 = m.l0 + (m.a1 * self.z - m.a2 * self.y)
            var u1 = m.l1 + (m.a2 * self.x - m.a0 * self.z)
            var u2 = m.l2 + (m.a0 * self.y - m.a1 * self.x)
            q0 += g.l1 * u2 - g.l2 * u1
            q1 += g.l2 * u0 - g.l0 * u2
            q2 += g.l0 * u1 - g.l1 * u0
        var push = d_p - (c0 * self.n.a0 + c1 * self.n.a1 + c2 * self.n.a2) / 2
        var out = self._push(
            push * self.n.a0, push * self.n.a1, push * self.n.a2
        )
        # the axis turns the tangents: torque d_turn (axis x t2) / its length
        out.a0 += (
            self.rho * (self.n.a1 * c2 - self.n.a2 * c1) - q0
            + d_turn * (self.t2.l1 * self.t2.a2 - self.t2.l2 * self.t2.a1)
        )
        out.a1 += (
            self.rho * (self.n.a2 * c0 - self.n.a0 * c2) - q1
            + d_turn * (self.t2.l2 * self.t2.a0 - self.t2.l0 * self.t2.a2)
        )
        out.a2 += (
            self.rho * (self.n.a0 * c1 - self.n.a1 * c0) - q2
            + d_turn * (self.t2.l0 * self.t2.a1 - self.t2.l1 * self.t2.a0)
        )
        kappa = kappa + out
