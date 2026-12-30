"""The elliptic contact on scaled rows (`solver/ell_round`) against
`solver/elliptic_cone`, the form MuJoCo's parity tests gate.

`ell_round` scales a contact's rows by their friction when they are built, so
that one stiffness is left, and writes the Hessian as a sum of squares in
place of a factored block. Here both forms take the same random contacts in
float64, condim 1, 3 and 4, with the G1 box's friction among the values
(sliding 0.9, spin 0.02, `impratio` 3), and must give the same zone, forces,
cost, Hessian block, and line search terms.

`elliptic_cone`'s Hessian block is then held in FLOAT32 to its own float64
value, on contacts that slide along their first tangent among others.

What makes it bite, counted and required: every zone, and each of the NINE
pairs (zone at 0, zone along the line) that the line cost has a case for.

CPU only, no model.

Run: pixi run mojo run -I . tests/physics3d/test_ell_round.mojo
"""

from std.math import abs, sqrt
from std.collections import Array

from noeira.physics3d.fields.scratch import Scratch
from noeira.physics3d.solver.elliptic_cone import (
    ELL_CONE,
    ell_hessian_block,
    ell_line_eval,
    ell_row_cost,
    ell_state_force,
)
from noeira.physics3d.solver.ell_round import (
    ell_round_cost,
    ell_round_force,
    ell_round_hess,
    ell_round_line,
)

comptime F = DType.float64
comptime CASES: Int = 40000
comptime TOL: Float64 = 1e-9


struct _Rng:
    """A 64-bit linear congruential generator: the same cases on every run."""

    var s: UInt64

    def __init__(out self, seed: UInt64):
        self.s = seed

    def u(mut self) -> Float64:
        self.s = self.s * 6364136223846793005 + 1442695040888963407
        return Float64(Int(self.s >> 33)) / 2147483648.0

    def r(mut self, lo: Float64, hi: Float64) -> Float64:
        return lo + (hi - lo) * self.u()


def _close(what: String, got: Float64, want: Float64, scale: Float64) raises:
    if not (abs(got - want) <= TOL * (1.0 + abs(scale))):
        raise Error(
            what + ": " + String(got) + " against " + String(want)
        )


def _run[NT: Int](seed: UInt64) raises:
    comptime DIM = NT + 1
    var rng = _Rng(seed)
    var zones = Array[Int, 3](fill=0)
    var pairs = Array[Int, 9](fill=0)
    for case_i in range(CASES):
        var nt = NT
        if case_i % 8 == 0:
            nt = 0  # frictionless
        # the box's numbers on a case in four, drawn ones on the others
        var slide = 0.9
        var spin = 0.02
        var impratio = 3.0
        if case_i % 4 != 1:
            slide = rng.r(0.05, 1.8)
            spin = rng.r(0.001, 0.5)
            impratio = rng.r(0.5, 12.0)
        var R_n = rng.r(1e-3, 2.0)
        # the row builder's arithmetic (`_precompute_contact_friction`)
        var D_n = 1.0 / R_n
        var R_t0 = R_n / impratio
        var mu = slide * sqrt(R_t0 / R_n)
        var fr = Scratch[Scalar[F], NT](NT, fill=0)
        var D_t = Scratch[Scalar[F], NT](NT, fill=0)
        var jar_t = Scratch[Scalar[F], NT](NT, fill=0)
        var js_t = Scratch[Scalar[F], NT](NT, fill=0)
        var f_t = Scratch[Scalar[F], NT](NT, fill=0)
        for t in range(nt):
            fr[t] = slide if t < 2 else spin
            D_t[t] = fr[t] * fr[t] / (R_t0 * slide * slide)
            jar_t[t] = rng.r(-1.0, 1.0) / fr[t]
            js_t[t] = rng.r(-1.0, 1.0) / fr[t]
        var jar_n = rng.r(-2.5, 2.0) / mu
        var js_n = rng.r(-2.5, 2.5) / mu
        var a = rng.r(0.0, 2.0)

        # the scaled contact, as `newton_warp` builds it
        var s_n = mu if nt > 0 else 1.0
        var D = 1.0 / (R_t0 * slide * slide) if nt > 0 else D_n
        var N = jar_n * s_n
        var V = js_n * s_n
        var u = Array[Float64, 3](fill=0.0)
        var v = Array[Float64, 3](fill=0.0)
        for t in range(nt):
            u[t] = jar_t[t] * fr[t]
            v[t] = js_t[t] * fr[t]

        # ── zone and forces ──────────────────────────────────────────────
        var f_n: Scalar[F] = 0
        var z = ell_state_force[F, NT, NT](
            nt, 0, jar_n, jar_t, mu, D_n, D_t, fr, f_n, f_t
        )
        var g0: Scalar[F] = 0
        var g1: Scalar[F] = 0
        var g2: Scalar[F] = 0
        var g3: Scalar[F] = 0
        var zr = ell_round_force[F, NT](
            N, u[0], u[1], u[2], s_n, D, g0, g1, g2, g3
        )
        if z != zr:
            raise Error("zone " + String(zr) + " against " + String(z))
        zones[z] += 1
        _close("normal force", g0 * s_n, f_n, f_n)
        var g = Array[Float64, 3](fill=0.0)
        g[0] = g1
        g[1] = g2
        g[2] = g3
        for t in range(nt):
            _close("tangential force", g[t] * fr[t], f_t[t], f_n)

        # ── cost ─────────────────────────────────────────────────────────
        var c_ref = ell_row_cost[F, NT, NT](
            z, nt, 0, jar_n, jar_t, mu, D_n, D_t, fr
        )
        _close(
            "cost",
            ell_round_cost[F, NT](N, u[0], u[1], u[2], s_n, D), c_ref, c_ref,
        )

        # ── the Hessian block, on the RAW rows: the scaled rows' squares
        # with the scaling put back ──────────────────────────────────────
        var Hb = Array[Scalar[F], DIM * DIM](fill=0)
        ell_hessian_block[F, NT, NT, DIM * DIM](
            z, nt, 0, jar_n, jar_t, mu, D_n, D_t, fr, Hb
        )
        var c_n: Scalar[F] = 0
        var c_h: Scalar[F] = 0
        var c_t: Scalar[F] = 0
        var h = Array[Float64, 3](fill=0.0)
        var h1: Scalar[F] = 0
        var h2: Scalar[F] = 0
        var h3: Scalar[F] = 0
        ell_round_hess[F, NT](
            N, u[0], u[1], u[2], s_n, D, c_n, c_h, c_t, h1, h2, h3
        )
        h[0] = h1
        h[1] = h2
        h[2] = h3
        # W[r][k]: scaled Hessian row `r` on raw contact row `k`
        var W = Array[Float64, DIM * DIM](fill=0.0)
        W[0] = c_n * s_n
        for k in range(nt):
            W[k + 1] = c_h * h[k] * fr[k]
            for r in range(nt):
                var delta = 1.0 if r == k else 0.0
                W[(r + 1) * DIM + k + 1] = c_t * (delta - h[r] * h[k]) * fr[k]
        var big = 0.0
        for i in range(DIM * DIM):
            if abs(Hb[i]) > big:
                big = abs(Hb[i])
        for i in range(nt + 1):
            for j in range(nt + 1):
                var s = 0.0
                for r in range(DIM):
                    s += W[r * DIM + i] * W[r * DIM + j]
                _close("Hessian", s, Hb[i * DIM + j], big)
                if z == ELL_CONE:
                    # `mj_constraintUpdate_impl`'s block, entry by entry
                    var T = sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2])
                    var e = 1.0 if i == 0 and j == 0 else 0.0
                    if i > 0 and j > 0:
                        e = mu * N / T * u[i - 1] * u[j - 1] / (T * T)
                        if i == j:
                            e += mu * mu - mu * N / T
                    elif i + j > 0:
                        e = -mu * u[i + j - 1] / T
                    var si = mu if i == 0 else fr[i - 1]
                    var sj = mu if j == 0 else fr[j - 1]
                    _close(
                        "Hessian, middle zone", s,
                        e * si * sj * D_n / (mu * mu * (1.0 + mu * mu)), big,
                    )

        # ── the line search's three sums ─────────────────────────────────
        var c1: Scalar[F] = 0
        var d1: Scalar[F] = 0
        var e1: Scalar[F] = 0
        ell_line_eval[F, NT, NT](
            nt, 0, a, jar_n, jar_t, js_n, js_t, mu, D_n, D_t, fr, c1, d1, e1
        )
        var c2: Scalar[F] = 0
        var d2: Scalar[F] = 0
        var e2: Scalar[F] = 0
        ell_round_line[F, NT](
            a, N, u[0], u[1], u[2], V, v[0], v[1], v[2], s_n, D, c2, d2, e2
        )
        var size = abs(c_ref) + D * (V * V + 3.0)
        _close("line cost", c2, c1, size)
        _close("line slope", d2, d1, size)
        _close("line curvature", e2, e1, size)
        # and against the cost itself at the two ends
        var at_a = ell_round_cost[F, NT](
            N + a * V, u[0] + a * v[0], u[1] + a * v[1], u[2] + a * v[2],
            s_n, D,
        )
        _close("line cost against the two ends", c2, at_a - c_ref, size)
        var ga: Scalar[F] = 0
        var gb: Scalar[F] = 0
        var gc: Scalar[F] = 0
        var gd: Scalar[F] = 0
        var za = ell_round_force[F, NT](
            N + a * V, u[0] + a * v[0], u[1] + a * v[1], u[2] + a * v[2],
            s_n, D, ga, gb, gc, gd,
        )
        pairs[z * 3 + za] += 1

    var line = String("  condim ") + String(NT + 1) + ": zones"
    for i in range(3):
        line += " " + String(zones[i])
        if zones[i] < 100:
            raise Error("zone " + String(i) + " is hardly drawn")
    line += ", pairs"
    for i in range(9):
        line += " " + String(pairs[i])
        if pairs[i] < 100:
            raise Error("pair of zones " + String(i) + " is hardly drawn")
    print(line)


def _hess_f32[NT: Int](seed: UInt64, spread: Float64) raises:
    """`ell_hessian_block` in FLOAT32 against itself in float64, in the middle
    zone, the tangents past the first scaled by `spread`: 0.01 and 0 are a
    contact sliding along its first tangent, where a factored block (what the
    function was until 15 Dec 2026) came out 1e9 times too large."""
    comptime S = DType.float32
    comptime DIM = NT + 1
    var rng = _Rng(seed)
    var worst = 0.0
    for _ in range(CASES):
        var slide = rng.r(0.3, 1.2)
        var mu = slide / sqrt(rng.r(1.0, 20.0))
        var D_n = rng.r(1.0, 1e5)
        var jt = Scratch[Scalar[F], NT](NT, fill=0)
        var fr = Scratch[Scalar[F], NT](NT, fill=0)
        var Dt = Scratch[Scalar[F], NT](NT, fill=0)
        var jt4 = Scratch[Scalar[S], NT](NT, fill=0)
        var fr4 = Scratch[Scalar[S], NT](NT, fill=0)
        var Dt4 = Scratch[Scalar[S], NT](NT, fill=0)
        var T = 0.0
        for t in range(NT):
            # through float32 first, so both types are given the same contact
            fr4[t] = Scalar[S](slide if t < 2 else slide * rng.r(0.01, 0.3))
            fr[t] = Float64(fr4[t])
            var m = 1.0 if t == 0 else spread
            jt4[t] = Scalar[S](m * rng.r(-1.0, 1.0)) / fr4[t]
            jt[t] = Float64(jt4[t])
            T += (jt[t] * fr[t]) ** 2
        T = sqrt(T)
        if T < 1e-3:
            continue
        # N inside the middle zone: -T / mu < N < mu T
        var N = -T / mu + (mu * T + T / mu) * rng.r(0.001, 0.999)
        var mu4 = Scalar[S](mu)
        var Dn4 = Scalar[S](D_n)
        var jn4 = Scalar[S](N / mu)
        var H = Array[Scalar[F], DIM * DIM](fill=0)
        var H4 = Array[Scalar[S], DIM * DIM](fill=0)
        ell_hessian_block[F, NT, NT, DIM * DIM](
            ELL_CONE, NT, 0, Float64(jn4), jt, Float64(mu4), Float64(Dn4),
            Dt, fr, H,
        )
        ell_hessian_block[S, NT, NT, DIM * DIM](
            ELL_CONE, NT, 0, jn4, jt4, mu4, Dn4, Dt4, fr4, H4
        )
        var big = 0.0
        var off = 0.0
        for i in range(DIM * DIM):
            big = max(big, abs(H[i]))
            var e = abs(Float64(H4[i]) - H[i])
            if not (e <= off):  # a NaN too
                off = e
        if not (off <= worst * big):
            worst = off / big
    print("  condim", NT + 1, "in float32, other tangents x", spread,
          ": the block's worst relative error", worst)
    if not (worst <= 1e-5):
        raise Error("the float32 cone Hessian is wrong")


def main() raises:
    _run[2](UInt64(11))
    _run[3](UInt64(12))
    for spread in [1.0, 0.01, 0.0]:
        _hess_f32[2](UInt64(13), spread)
        _hess_f32[3](UInt64(14), spread)
        _hess_f32[5](UInt64(15), spread)
    print("test_ell_round: ALL PASS")
