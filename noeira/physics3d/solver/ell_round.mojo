"""An elliptic contact in the space where its cone is round.

`elliptic_cone.mojo` keeps a contact's rows raw and carries, a contact, the
normal's `D_n`, each tangential row's `D_t` and friction `fr_t`, and the
regularized `mu`. Here the ROWS are scaled when they are built, the normal by
`mu` and tangential row `t` by `fr_t`, so their `jar` is MuJoCo's `U` itself:

    U_0 = mu * jar_n        N = U_0
    U_t = fr_t * jar_t      T = |U_1..|

and one stiffness is left for the whole contact. `R_t = R_t0 fr_0^2 / fr_t^2`
and `R_t0 = R_n / impratio` (engine_core_constraint.c, `mj_makeImpedance`)
make `D_t / fr_t^2` the same number for every tangential row, and `mu =
fr_0 / sqrt(impratio)` makes it the normal's `D_n / mu^2` too. Call it `D`:

    top      N >= mu T            no force
    bottom   mu N + T <= 0        cost 1/2 D (N^2 + T^2)
    middle                        cost 1/2 D / (1 + mu^2) (N - mu T)^2

So a contact is its scaled rows, `mu` and `D`, and what depends on the
direction (the spin friction of a condim 4 contact, 45 times smaller than the
sliding one on the G1's box) is in the rows.

THE MIDDLE ZONE'S HESSIAN IS `1 + NT` SCALED ROWS, WITH NO FACTOR. With `h`
the unit tangent `U_t / T` and `Dm = D / (1 + mu^2)`, the block is

    Dm [ v v' + mu (mu - N / T) (I - h h') ],   v = (1, -mu h)

(`I - h h'` on the tangential rows), and `N < mu T` in the middle zone, so
both terms are positive semidefinite: the rows are `sqrt(Dm) v . J` and, for
each `t`, `sqrt(Dm mu (mu - N / T)) (J_t - h_t (h . J))`, a projection being
its own square. MuJoCo reaches the same matrix through a Cholesky factor whose
pivots are clamped, which only guards the rounding; `ell_hessian_block` writes
its entries out.

A frictionless contact (condim 1) has zero tangential rows and a normal row
scaled by 1: `T` is 0, the two outer zones meet, and `D` is `D_n`.

Everything is in scalars, `NT` (2 or 3) tangential rows: the callers are GPU
kernels, where a small array a thread is the shape Metal has miscompiled. With
`NT == 2` the third tangential argument is not read. Used by `newton_warp`;
the gate is `tests/physics3d/test_ell_round.mojo`, against `elliptic_cone`.
"""

from std.math import sqrt

from .elliptic_cone import ELL_SATISFIED, ELL_QUADRATIC, ELL_CONE


@always_inline
def ell_round_dot[
    DTYPE: DType, NT: Int
](
    a1: Scalar[DTYPE],
    a2: Scalar[DTYPE],
    a3: Scalar[DTYPE],
    b1: Scalar[DTYPE],
    b2: Scalar[DTYPE],
    b3: Scalar[DTYPE],
) -> Scalar[DTYPE]:
    """The dot product of two contacts' tangential parts."""
    comptime assert NT == 2 or NT == 3, "two or three tangential rows"
    var s = a1 * b1 + a2 * b2
    comptime if NT == 3:
        s += a3 * b3
    return s


@always_inline
def ell_round_zone[
    DTYPE: DType
](N: Scalar[DTYPE], T: Scalar[DTYPE], mu: Scalar[DTYPE]) -> Int:
    """`ell_state_force`'s zone. `ELL_CONE` implies `T > 0`."""
    comptime ZERO = Scalar[DTYPE](0)
    if T <= ZERO:
        return ELL_QUADRATIC if N < ZERO else ELL_SATISFIED
    if N >= mu * T:
        return ELL_SATISFIED
    if mu * N + T <= ZERO:
        return ELL_QUADRATIC
    return ELL_CONE


@always_inline
def ell_round_force[
    DTYPE: DType, NT: Int
](
    N: Scalar[DTYPE],
    u1: Scalar[DTYPE],
    u2: Scalar[DTYPE],
    u3: Scalar[DTYPE],
    mu: Scalar[DTYPE],
    D: Scalar[DTYPE],
    mut g0: Scalar[DTYPE],
    mut g1: Scalar[DTYPE],
    mut g2: Scalar[DTYPE],
    mut g3: Scalar[DTYPE],
) -> Int:
    """The zone, and the forces ON THE SCALED ROWS (`J' f` is their product
    with those rows). The contact's own forces are `g_0 mu` and `g_t fr_t`."""
    comptime ZERO = Scalar[DTYPE](0)
    comptime ONE = Scalar[DTYPE](1)
    var T = sqrt(ell_round_dot[DTYPE, NT](u1, u2, u3, u1, u2, u3))
    var zone = ell_round_zone[DTYPE](N, T, mu)
    g0 = ZERO
    g1 = ZERO
    g2 = ZERO
    g3 = ZERO
    if zone == ELL_QUADRATIC:
        g0 = -D * N
        g1 = -D * u1
        g2 = -D * u2
        comptime if NT == 3:
            g3 = -D * u3
    elif zone == ELL_CONE:
        g0 = -D / (ONE + mu * mu) * (N - mu * T)
        var s = -g0 * mu / T
        g1 = s * u1
        g2 = s * u2
        comptime if NT == 3:
            g3 = s * u3
    return zone


@always_inline
def ell_round_cost[
    DTYPE: DType, NT: Int
](
    N: Scalar[DTYPE],
    u1: Scalar[DTYPE],
    u2: Scalar[DTYPE],
    u3: Scalar[DTYPE],
    mu: Scalar[DTYPE],
    D: Scalar[DTYPE],
) -> Scalar[DTYPE]:
    """The contact's cost (`ell_row_cost`)."""
    comptime ONE = Scalar[DTYPE](1)
    comptime HALF = Scalar[DTYPE](0.5)
    var TT = ell_round_dot[DTYPE, NT](u1, u2, u3, u1, u2, u3)
    var T = sqrt(TT)
    var zone = ell_round_zone[DTYPE](N, T, mu)
    if zone == ELL_QUADRATIC:
        return HALF * D * (N * N + TT)
    if zone == ELL_CONE:
        var r = N - mu * T
        return HALF * D / (ONE + mu * mu) * r * r
    return Scalar[DTYPE](0)


@always_inline
def ell_round_hess[
    DTYPE: DType, NT: Int
](
    N: Scalar[DTYPE],
    u1: Scalar[DTYPE],
    u2: Scalar[DTYPE],
    u3: Scalar[DTYPE],
    mu: Scalar[DTYPE],
    D: Scalar[DTYPE],
    mut c_n: Scalar[DTYPE],
    mut c_h: Scalar[DTYPE],
    mut c_t: Scalar[DTYPE],
    mut h1: Scalar[DTYPE],
    mut h2: Scalar[DTYPE],
    mut h3: Scalar[DTYPE],
):
    """The Hessian rows, as the coefficients of the contact's scaled rows
    `J_n, J_t`.

    With `q = h . J_t`,

        row 0 = c_n J_n + c_h q        row t = c_t (J_t - h_t q)

    and the contact's Hessian is the sum of their squares. All zero in the top
    zone; `h = 0` in the bottom one."""
    comptime ZERO = Scalar[DTYPE](0)
    comptime ONE = Scalar[DTYPE](1)
    var T = sqrt(ell_round_dot[DTYPE, NT](u1, u2, u3, u1, u2, u3))
    var zone = ell_round_zone[DTYPE](N, T, mu)
    c_n = ZERO
    c_h = ZERO
    c_t = ZERO
    h1 = ZERO
    h2 = ZERO
    h3 = ZERO
    if zone == ELL_QUADRATIC:
        c_n = sqrt(D)
        c_t = c_n
    elif zone == ELL_CONE:
        var i_T = ONE / T
        h1 = u1 * i_T
        h2 = u2 * i_T
        comptime if NT == 3:
            h3 = u3 * i_T
        c_n = sqrt(D / (ONE + mu * mu))
        c_h = -mu * c_n
        var k = mu * (mu - N * i_T)
        # positive in this zone, zero at its top edge up to a rounding
        if k > ZERO:
            c_t = c_n * sqrt(k)


@always_inline
def ell_round_line[
    DTYPE: DType, NT: Int
](
    a: Scalar[DTYPE],
    N0: Scalar[DTYPE],
    u1: Scalar[DTYPE],
    u2: Scalar[DTYPE],
    u3: Scalar[DTYPE],
    V0: Scalar[DTYPE],
    v1: Scalar[DTYPE],
    v2: Scalar[DTYPE],
    v3: Scalar[DTYPE],
    mu: Scalar[DTYPE],
    D: Scalar[DTYPE],
    mut cost: Scalar[DTYPE],
    mut d0: Scalar[DTYPE],
    mut d1: Scalar[DTYPE],
):
    """Add the contact's cost at `a` along the line MINUS its cost at 0, and
    its two derivatives at `a`: `ell_line_eval` (`PrimalEval`'s elliptic
    branch), whose notes say why the cost is a table over the pair of zones
    and why the tangent at `a` is formed row by row before it is squared."""
    comptime ZERO = Scalar[DTYPE](0)
    comptime ONE = Scalar[DTYPE](1)
    comptime TWO = Scalar[DTYPE](2)
    comptime HALF = Scalar[DTYPE](0.5)

    var w1 = u1 + a * v1
    var w2 = u2 + a * v2
    var w3 = ZERO
    comptime if NT == 3:
        w3 = u3 + a * v3
    var UU = ell_round_dot[DTYPE, NT](u1, u2, u3, u1, u2, u3)
    var UV = ell_round_dot[DTYPE, NT](u1, u2, u3, v1, v2, v3)
    var VV = ell_round_dot[DTYPE, NT](v1, v2, v3, v1, v2, v3)
    var WW = ell_round_dot[DTYPE, NT](w1, w2, w3, w1, w2, w3)
    var WV = ell_round_dot[DTYPE, NT](w1, w2, w3, v1, v2, v3)
    var T0 = sqrt(UU)
    var T = sqrt(WW)
    var N = N0 + a * V0
    var z0 = ell_round_zone[DTYPE](N0, T0, mu)
    var za = ell_round_zone[DTYPE](N, T, mu)
    var Dm = D / (ONE + mu * mu)

    # the bottom zone's quadratic along the line: its value at 0, its change
    var q0 = HALF * D * (N0 * N0 + UU)
    var dq = a * D * ((N0 * V0 + UV) + HALF * a * (V0 * V0 + VV))

    # ── the cost: `ellipticCostDif`, case for case ───────────────────────
    if z0 == ELL_SATISFIED:
        if za == ELL_QUADRATIC:
            cost += dq + q0
        elif za == ELL_CONE:
            var r = N - mu * T
            cost += HALF * Dm * r * r
    elif z0 == ELL_QUADRATIC:
        if za == ELL_QUADRATIC:
            cost += dq
        elif za == ELL_CONE:
            var b = mu * N + T
            cost += dq - HALF * Dm * b * b
        else:
            cost -= q0
    else:
        if za == ELL_CONE:
            # rationalized: no difference of two near-equal costs
            var T_delta = a * (UV + WV) / (T + T0)
            var r_delta = a * V0 - mu * T_delta
            cost += HALF * Dm * r_delta * (TWO * (N0 - mu * T0) + r_delta)
        elif za == ELL_QUADRATIC:
            var b0 = mu * N0 + T0
            cost += dq + HALF * Dm * b0 * b0
        else:
            var r0 = N0 - mu * T0
            cost -= HALF * Dm * r0 * r0

    # ── the derivatives ──────────────────────────────────────────────────
    if za == ELL_QUADRATIC:
        d0 += D * (N * V0 + WV)
        d1 += D * (V0 * V0 + VV)
    elif za == ELL_CONE:
        # `det`: the squared area of the unit tangent and `V`, a sum of
        # squares, so the curvature cannot go negative
        var i_T = ONE / T
        var x1 = w1 * i_T
        var x2 = w2 * i_T
        var c12 = x1 * v2 - x2 * v1
        var det = c12 * c12
        comptime if NT == 3:
            var x3 = w3 * i_T
            var c13 = x1 * v3 - x3 * v1
            var c23 = x2 * v3 - x3 * v2
            det += c13 * c13 + c23 * c23
        var dr = V0 - mu * (WV * i_T)
        d0 += Dm * (N - mu * T) * dr
        d1 += Dm * (dr * dr + mu * (mu - N * i_T) * det)
