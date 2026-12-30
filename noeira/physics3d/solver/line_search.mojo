"""MuJoCo's primal line search, once, for every solver that has one.

`PrimalSearch` (`engine_solver.c`, 4.1 on: `41d0a5211`). The search does not know
what a constraint row is. It asks for a step length and is handed the line's cost
and two derivatives there, so a caller is its own evaluation and a loop:

    var ls = PrimalSearch[DTYPE](gtol, budget)
    while ls.running:
        evaluate(ls.alpha, c, d0, d1)       # cost(alpha) - cost(0), d/da, d2/da2
        ls.take(c, d0, d1)
    # ls.alpha: the step, 0 when nothing improves;  ls.cost: the cost there;
    # ls.evals: `LSiter`, the points evaluated, alpha = 0 included

Until 4.0 the search bracketed over three candidates (a Newton step off each end
and the midpoint), evaluating up to three points a turn, some of them outside the
bracket. That body was written out five times here, each around its own evaluator.

THE SEARCH NOW
  1. the line at 0, then one Newton step, always;
  2. Newton steps on one side. When the first step overshot, at most two of them,
     and only while they stay inside `(0, alpha)`;
  3. a bracket, ONE evaluation a turn, the point chosen by tier: an untried Newton
     step of an end if it falls inside, else a secant step whose stalled end counts
     half (Illinois), else the midpoint. A turn that halves the bracket goes back
     to Newton, one that does not goes up a tier. A slope that is not between the
     two ends' is rounding: one more try at the midpoint, then stop.

A point is taken only if it IMPROVES the cost (`cost < 0`), or is `alpha == 0`.

ON THE DEVICE every thread of a warp runs its own copy on the same three numbers
(a reduction, broadcast), so no two can take different branches. The code has no
`return` inside a branch: Metal has dropped work after one.
"""

from std.math import abs


# ⚠⚠ MuJoCo'S LINE-SEARCH THRESHOLD IS BELOW FLOAT32'S RESOLUTION. `gtol` is
# `tolerance * ls_tolerance * snorm / scale`; at the float32 tolerance floor
# (1e-6, `NEWTON_TOL_GPU`) that is ~1e-8 of the slope, while a `d0` summed in
# float32 carries rounding near 1e-7 of its terms. So `|d0| < gtol` is often
# unreachable and the search brackets until the interval stops moving or the
# budget runs out.
#
# MEASURED 2026-09-26, so101_tower (elliptic, impratio 10), 1024 lanes, RTX
# 5090: 31.2 evaluations per solve at 2.0 iterations (15.6 per iteration)
# against CPU MuJoCo 3.12's 3.2 per iteration on the same protocol. With the
# threshold floored at `LS_SLOPE_DROP_F32 * |d0(0)|`: 9.4 per solve, iterations
# unchanged (2.01), the blocked Newton launch 3778 -> 2605 us and the control
# step 99.2 -> 79.4 ms. 1e-4 bought 1.5% more; 1e-5 is the conservative one.
#
# ⚠ RELATIVE TO THE SLOPE AT alpha=0, NOT ABSOLUTE. MuJoCo Warp floors the same
# threshold at an absolute 1e-6 (`solver.py:1023`), but it forms `snorm * scale`
# where MuJoCo and this tree form `snorm / scale`, so the number does not
# transplant: on the tower it cut only 8% and moved the dynamics (collision
# +13% at the same contact count). A slope ratio has no units to get wrong.
#
# ⚠ FLOAT64 IS UNTOUCHED — the same scoping as `NEWTON_TOL_GPU`, so every
# MuJoCo-parity gate (all float64) is bit-identical across this.
comptime LS_SLOPE_DROP_F32: Float64 = 1e-5


@always_inline
def ls_gtol_dtype_floor[
    DTYPE: DType
](gtol: Scalar[DTYPE], d0_at_zero: Scalar[DTYPE]) -> Scalar[DTYPE]:
    """The line search's derivative threshold, floored where the dtype cannot
    resolve MuJoCo's. Call it once, after the alpha=0 `PrimalEval`, at every
    line search (`PrimalSearch` does)."""
    comptime if DTYPE == DType.float64:
        return gtol
    else:
        return max(gtol, Scalar[DTYPE](LS_SLOPE_DROP_F32) * abs(d0_at_zero))


# What the next evaluation is.
comptime LS_ZERO: Int = 0  # the line at alpha = 0
comptime LS_FIRST: Int = 1  # the first Newton step
comptime LS_SIDE: Int = 2  # a Newton step on one side
comptime LS_BRACKET: Int = 3  # a point inside the bracket

# How a point inside the bracket is chosen.
comptime _NEWTON: Int = 0
comptime _SECANT: Int = 1
comptime _MIDPOINT: Int = 2


struct PrimalSearch[DTYPE: DType](Copyable, Movable):
    """One line search. See the module."""

    comptime S = Scalar[Self.DTYPE]
    comptime MINVAL = Scalar[Self.DTYPE](1e-15)

    # While running: the point to evaluate. After: the answer.
    var alpha: Self.S
    # After: `cost(alpha) - cost(0)` of the answer, 0 when there is none.
    var cost: Self.S
    var running: Bool
    var evals: Int
    # Of the last evaluation asked for: how far the search went.
    var phase: Int

    var gtol: Self.S
    var budget: Int

    # `p1`, `p2`: step, cost, slope, curvature. In the bracket they are its left
    # and right ends.
    var a1: Self.S
    var c1: Self.S
    var g1: Self.S
    var h1: Self.S
    var a2: Self.S
    var c2: Self.S
    var g2: Self.S
    var h2: Self.S
    # `p0`
    var g0: Self.S
    var h0: Self.S

    var dir: Self.S
    var overshot: Bool
    var nstep: Int

    var tried1: Bool
    var tried2: Bool
    var w1: Self.S
    var w2: Self.S
    var tier: Int
    var streak: Int
    # of the point being evaluated
    var used_mid: Bool
    var used_newton: Bool
    var from_left: Bool
    var prev_slope: Self.S

    @always_inline
    def __init__(out self, gtol: Scalar[Self.DTYPE], budget: Int):
        """`gtol`: `tolerance * ls_tolerance * |search| / scale`; `budget`:
        `ls_iterations`, a count of evaluations."""
        comptime Z = Scalar[Self.DTYPE](0)
        self.alpha = Z
        self.cost = Z
        self.running = True
        self.evals = 0
        self.phase = LS_ZERO
        self.gtol = gtol
        self.budget = budget
        self.a1 = Z
        self.c1 = Z
        self.g1 = Z
        self.h1 = Z
        self.a2 = Z
        self.c2 = Z
        self.g2 = Z
        self.h2 = Z
        self.g0 = Z
        self.h0 = Z
        self.dir = Z
        self.overshot = False
        self.nstep = 0
        self.tried1 = False
        self.tried2 = False
        self.w1 = Scalar[Self.DTYPE](1)
        self.w2 = Scalar[Self.DTYPE](1)
        self.tier = _NEWTON
        self.streak = 0
        self.used_mid = False
        self.used_newton = False
        self.from_left = False
        self.prev_slope = Z

    @always_inline
    def take(
        mut self,
        c: Scalar[Self.DTYPE],
        g: Scalar[Self.DTYPE],
        h: Scalar[Self.DTYPE],
    ):
        """The line at `self.alpha`: its cost from 0, its slope, its curvature
        (positive). Sets the next point, or the answer."""
        comptime Z = Scalar[Self.DTYPE](0)
        self.evals += 1
        # 1: a Newton step on one side comes next; 2: a point in the bracket
        var then = 0
        if self.phase == LS_ZERO:
            self.g0 = g
            self.h0 = h
            self.gtol = ls_gtol_dtype_floor[Self.DTYPE](self.gtol, g)
            self.alpha = -g / h
            self.phase = LS_FIRST
        elif self.phase == LS_FIRST:
            self.a1 = self.alpha
            self.c1 = c
            self.g1 = g
            self.h1 = h
            if abs(g) < self.gtol and (self.alpha == Z or c < Z):
                self._stop(self.alpha, c)
            else:
                self.dir = Scalar[Self.DTYPE](1) if g < Z else Scalar[
                    Self.DTYPE
                ](-1)
                self.overshot = (self.g0 < Z and g > Z) or (
                    self.g0 > Z and g < Z
                )
                self._second_is_zero()
                then = 1
        elif self.phase == LS_SIDE:
            self.a1 = self.alpha
            self.c1 = c
            self.g1 = g
            self.h1 = h
            if abs(g) < self.gtol and c < Z:
                self._stop(self.alpha, c)
            else:
                then = 1
        else:
            if self._bracket_take(c, g, h):
                then = 2

        if then == 1:
            if self._side_next():
                then = 2
        if then == 2:
            self._bracket_next()

    @always_inline
    def _stop(mut self, a: Scalar[Self.DTYPE], c: Scalar[Self.DTYPE]):
        self.alpha = a
        self.cost = c
        self.running = False

    @always_inline
    def _second_is_zero(mut self):
        comptime Z = Scalar[Self.DTYPE](0)
        self.a2 = Z
        self.c2 = Z
        self.g2 = self.g0
        self.h2 = self.h0

    @always_inline
    def _stop_at_better_end(mut self):
        """The end with the lower cost if it improves (LSresult 4), else no step
        (LSresult 5)."""
        comptime Z = Scalar[Self.DTYPE](0)
        var first = self.c1 < self.c2 or (
            self.c1 == self.c2 and abs(self.g1) <= abs(self.g2)
        )
        var a = self.a1 if first else self.a2
        var c = self.c1 if first else self.c2
        if c < Z:
            self._stop(a, c)
        else:
            self._stop(Z, Z)

    @always_inline
    def _side_next(mut self) -> Bool:
        """The next Newton step on this side, or the bracket: True when the
        bracket has its two ends."""
        comptime Z = Scalar[Self.DTYPE](0)
        var go = self.g1 * self.dir <= -self.gtol and self.evals < self.budget
        var step = self.a1 - self.g1 / self.h1
        if go and self.overshot:
            var inside = (
                step > Z and step < self.a1
            ) if self.a1 > Z else (step < Z and step > self.a1)
            go = inside and self.nstep < 2
        var bracket = False
        if go:
            self.a2 = self.a1
            self.c2 = self.c1
            self.g2 = self.g1
            self.h2 = self.h1
            self.nstep += 1
            self.alpha = step
            self.phase = LS_SIDE
        else:
            var same_side = self.g1 * self.dir < Z
            if self.overshot and same_side:
                self._second_is_zero()
            if not self.overshot and same_side and self.evals >= self.budget:
                # LSresult 3: could not bracket. The step is taken all the same.
                self._stop(self.a1, self.c1)
            else:
                bracket = self._bracket_enter()
        return bracket

    @always_inline
    def _bracket_enter(mut self) -> Bool:
        comptime Z = Scalar[Self.DTYPE](0)
        var opposite = (self.g1 < Z and self.g2 > Z) or (
            self.g1 > Z and self.g2 < Z
        )
        if not opposite:
            self._stop_at_better_end()
        else:
            # `p1` came from `p2`'s Newton step, so `p2`'s is already tried.
            self.tried1 = False
            self.tried2 = True
            if self.a1 >= self.a2:
                swap(self.a1, self.a2)
                swap(self.c1, self.c2)
                swap(self.g1, self.g2)
                swap(self.h1, self.h2)
                self.tried1 = True
                self.tried2 = False
            self.phase = LS_BRACKET
        return opposite

    @always_inline
    def _bracket_next(mut self):
        """Choose the next point inside `(a1, a2)`, or stop."""
        comptime Z = Scalar[Self.DTYPE](0)
        comptime ONE = Scalar[Self.DTYPE](1)
        var lo = self.a1
        var hi = self.a2
        var mid = (lo + hi) / Scalar[Self.DTYPE](2)
        if self.evals >= self.budget:
            self._stop_at_better_end()
        elif hi - lo <= Z or mid <= lo or mid >= hi:
            # no number left between the ends
            self._stop_at_better_end()
        else:
            self.alpha = mid
            self.used_mid = False
            self.used_newton = False
            self.from_left = False
            self.prev_slope = Z
            if self.tier == _NEWTON:
                var al = lo - self.g1 / self.h1
                var ar = hi - self.g2 / self.h2
                var ok_l = not self.tried1 and al > lo and al < hi
                var ok_r = not self.tried2 and ar > lo and ar < hi
                if ok_l and (not ok_r or -self.g1 <= self.g2):
                    self.alpha = al
                    self.tried1 = True
                    self.used_newton = True
                    self.from_left = True
                    self.prev_slope = -self.g1
                elif ok_r:
                    self.alpha = ar
                    self.tried2 = True
                    self.used_newton = True
                    self.prev_slope = self.g2
                else:
                    self.tier = _SECANT
            if self.tier == _SECANT:
                var gl = self.w1 * self.g1
                var denom = self.w2 * self.g2 - gl
                self.used_mid = True
                if denom > Self.MINVAL:
                    var t = -gl / denom
                    if t < Scalar[Self.DTYPE](0.1):
                        t = Scalar[Self.DTYPE](0.1)
                    if t > Scalar[Self.DTYPE](0.9):
                        t = Scalar[Self.DTYPE](0.9)
                    var cand = lo + t * (hi - lo)
                    if cand > lo and cand < hi:
                        self.alpha = cand
                        self.used_mid = False
            elif self.tier == _MIDPOINT:
                self.used_mid = True

    @always_inline
    def _bracket_take(
        mut self,
        c: Scalar[Self.DTYPE],
        g: Scalar[Self.DTYPE],
        h: Scalar[Self.DTYPE],
    ) -> Bool:
        """The point inside the bracket: the answer, or a new end. True when the
        search goes on."""
        comptime Z = Scalar[Self.DTYPE](0)
        comptime TWO = Scalar[Self.DTYPE](2)
        var a = self.alpha
        var on = True
        if abs(g) < self.gtol or g == Z:
            on = False
        elif g <= self.g1 or g >= self.g2:
            # A convex line's slope only grows: this is rounding.
            if self.used_mid or a == (self.a1 + self.a2) / TWO:
                on = False
            else:
                self.tier = _MIDPOINT
        else:
            var width = self.a2 - self.a1
            if g < Z:
                self.a1 = a
                self.c1 = c
                self.g1 = g
                self.h1 = h
                self.tried1 = False
                self.w1 = Scalar[Self.DTYPE](1)
                if self.w2 > Self.MINVAL:
                    self.w2 /= TWO
            else:
                self.a2 = a
                self.c2 = c
                self.g2 = g
                self.h2 = h
                self.tried2 = False
                self.w2 = Scalar[Self.DTYPE](1)
                if self.w1 > Self.MINVAL:
                    self.w1 /= TWO
            if self.used_mid or self.a2 - self.a1 <= width / TWO:
                self.tier = _NEWTON
                self.streak = 0
            elif self.used_newton:
                self.streak += 1
                var flipped = g > Z if self.from_left else g < Z
                var fast = flipped or abs(g) <= self.prev_slope / TWO
                if not fast or self.streak >= 3:
                    self.tier = _SECANT
            else:
                self.tier = _MIDPOINT
        if not on:
            # LSresult 0, or 7: at the limit of the numbers, and no better
            if c < Z:
                self._stop(a, c)
            else:
                self._stop(Z, Z)
        return on
