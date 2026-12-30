"""`SparseMetric.mul` (`solver/sparse_metric.mojo`) against the scatter form.

`mul` sums `M`'s entries by output, in registers. Each output must see its
terms in the order the scatter over the entries added them (entry by
entry, the off-diagonal ones to both of their outputs), so the product is
the scatter's bit for bit. The gates against MuJoCo would not see a
different order: it moves the result by round-off only.

The fixture is shaped like a flex's metric: a diagonal mass, then cliques
of 3 to 6 dofs whose lower entries are appended one element at a time
(the same pair repeats, the diagonal too), values over seven decades so
that the order of the sums shows in the last bits; plus a few rows
`D J'J`.

- `test_the_product_is_the_scatter_bit_for_bit`: three vectors. The
  fixture is checked to be order-sensitive: the same terms summed in the
  reverse order differ from the scatter on some output.
- `test_new_values_on_the_same_pattern`: `prepare` with the same indices
  and new values (the by-output values are refilled).
- `test_a_new_pattern`: `prepare` with other indices (the by-output lists
  are rebuilt).

Run with:
    pixi run mojo run -I . tests/physics3d/test_sparse_metric_mul.mojo
"""

from std.math import sin, cos
from std.testing import assert_true, TestSuite

from noeira.physics3d.solver.sparse_metric import SparseMetric

comptime N = 60


struct _Fixture(Movable):
    var mi: List[Int]
    var mj: List[Int]
    var mv: List[Float64]
    var rp: List[Int]
    var ri: List[Int]
    var rv: List[Float64]
    var rd: List[Float64]

    def __init__(out self, seed: Int, ncliques: Int):
        self.mi = List[Int]()
        self.mj = List[Int]()
        self.mv = List[Float64]()
        # ⚠ Set before the loops: Mojo 1.3 destroys an unset field when a nested loop in
        # `__init__` touches `self`, which frees garbage (noeira-docs
        # MOJO_1_3_MAX_26_8_UPGRADE.md §1).
        self.rp = List[Int]()
        self.ri = List[Int]()
        self.rv = List[Float64]()
        self.rd = List[Float64]()
        for i in range(N):
            self.mi.append(i)
            self.mj.append(i)
            self.mv.append(1.0 + 0.1 * Float64((i * 7 + seed) % 11))
        for e in range(ncliques):
            var k = 3 + (e * 5 + seed) % 4
            var base = (e * 13 + seed * 3) % (N - k)
            for a in range(k):
                for b in range(a + 1):
                    var i = base + (a * 3 + e) % k
                    var j = base + (b * 3 + e) % k
                    if i < j:
                        var t = i
                        i = j
                        j = t
                    var decade = Float64(((a + 2 * b + e + seed) % 7) - 3)
                    self.mi.append(i)
                    self.mj.append(j)
                    self.mv.append(
                        sin(0.7 * Float64(e * 31 + a * 5 + b) + Float64(seed))
                        * (10.0 ** decade)
                    )
        self.rp.append(0)
        for r in range(4):
            for a in range(4):
                self.ri.append((r * 11 + a * 3 + seed) % N)
                self.rv.append(cos(1.3 * Float64(r * 4 + a) + Float64(seed)))
            self.rd.append(0.5 + 0.25 * Float64(r))
            self.rp.append(len(self.ri))

    def metric(self) raises -> SparseMetric:
        var s = SparseMetric()
        self.prepare(s)
        return s^

    def prepare(self, mut s: SparseMetric) raises:
        s.prepare(
            N, self.mi.copy(), self.mj.copy(), self.mv.copy(),
            self.rp.copy(), self.ri.copy(), self.rv.copy(), self.rd.copy(),
        )

    def scatter(self, v: List[Float64]) -> List[Float64]:
        """The product as the scatter over the entries, then the rows."""
        var out = List[Float64](length=N, fill=0.0)
        for k in range(len(self.mi)):
            var i = self.mi[k]
            var j = self.mj[k]
            out[i] = out[i] + self.mv[k] * v[j]
            if i != j:
                out[j] = out[j] + self.mv[k] * v[i]
        self._rows(v, out)
        return out^

    def reversed(self, v: List[Float64]) -> List[Float64]:
        """The same terms, the entries taken last first."""
        var out = List[Float64](length=N, fill=0.0)
        for kk in range(len(self.mi)):
            var k = len(self.mi) - 1 - kk
            var i = self.mi[k]
            var j = self.mj[k]
            out[i] = out[i] + self.mv[k] * v[j]
            if i != j:
                out[j] = out[j] + self.mv[k] * v[i]
        self._rows(v, out)
        return out^

    def _rows(self, v: List[Float64], mut out: List[Float64]):
        for r in range(len(self.rp) - 1):
            var jv = 0.0
            for a in range(self.rp[r], self.rp[r + 1]):
                jv = jv + self.rv[a] * v[self.ri[a]]
            var dj = self.rd[r] * jv
            for a in range(self.rp[r], self.rp[r + 1]):
                out[self.ri[a]] = out[self.ri[a]] + dj * self.rv[a]


def _vector(seed: Int) -> List[Float64]:
    var v = List[Float64]()
    for i in range(N):
        v.append(sin(0.37 * Float64(i) + 0.9 * Float64(seed)) * (1.0 + Float64(i % 5)))
    return v^


def _differing(a: List[Float64], b: List[Float64]) -> Int:
    var n = 0
    for i in range(len(a)):
        if a[i] != b[i]:
            n += 1
    return n


def test_the_product_is_the_scatter_bit_for_bit() raises:
    var fx = _Fixture(1, 40)
    var s = fx.metric()
    var sensitive = 0
    for t in range(3):
        var v = _vector(t)
        var got = List[Float64]()
        s.mul(v, got)
        var ref_ = fx.scatter(v)
        sensitive += _differing(fx.reversed(v), ref_)
        print("  vector", t, "outputs differing from the scatter:", _differing(got, ref_))
        assert_true(_differing(got, ref_) == 0, "mul is not the scatter bit for bit")
    print("  outputs the reverse order changes:", sensitive)
    assert_true(sensitive > 0, "the fixture must be sensitive to the order")


def test_new_values_on_the_same_pattern() raises:
    var fx = _Fixture(2, 40)
    var s = fx.metric()
    for k in range(len(fx.mv)):
        fx.mv[k] = fx.mv[k] * (1.5 + 0.01 * Float64(k % 3))
    fx.prepare(s)
    var v = _vector(5)
    var got = List[Float64]()
    s.mul(v, got)
    assert_true(_differing(got, fx.scatter(v)) == 0, "stale values after a new prepare")


def test_a_new_pattern() raises:
    var fx = _Fixture(3, 40)
    var s = fx.metric()
    var fx2 = _Fixture(4, 55)
    fx2.prepare(s)
    var v = _vector(6)
    var got = List[Float64]()
    s.mul(v, got)
    assert_true(_differing(got, fx2.scatter(v)) == 0, "stale lists after a new pattern")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
