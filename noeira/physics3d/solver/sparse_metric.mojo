"""The `discrete` metric of a model with a flex, sparse, on the host:

    Mtilde = M + sum_r D_r J_r' J_r

(`M` the mass matrix, the rows those of the provider: a flex's stiffness,
`flex/metric.mojo`), with the operations the Newton solve needs from it:
`Mtilde v`, and the factor of `Mtilde + extra` where `extra` is the
iteration's constraint Hessian (contacts, limits, ...).

The pattern of `Mtilde` is fixed within a model (the mass matrix's and the
cells' couplings), so it is ANALYSED ONCE (`SparseCholesky.analyze`, the
expensive part) and re-analysed only when it changes: a signature of the
pattern is kept. An `extra` entry outside the pattern (a contact coupling a
rigid body's dofs to a flex node, say) re-analyses with the union.

Gate: `tests/physics3d/test_flex_discrete_vs_mujoco.mojo` through the
Newton solve (`newton_solve`, under `DISCRETE` with an active provider).
"""

from .sparse_chol import SparseCholesky


struct SparseMetric(Movable):
    var sc: SparseCholesky
    var n: Int
    # M's lower non-zeros (diagonal included)
    var mi: List[Int]
    var mj: List[Int]
    var mv: List[Float64]
    # the rows: row r is idx/val[rp[r] : rp[r+1]], weight rd[r]
    var rp: List[Int]
    var ri: List[Int]
    var rv: List[Float64]
    var rd: List[Float64]
    # the analysed pattern: off-diagonal neighbours per dof (original)
    var pattern: List[List[Int]]
    var sig: Int
    # the values of Mtilde in the factor's slots
    var base: List[Float64]
    # where each M entry and each row pair lands in the factor's values,
    # valid while the pattern's signature holds
    var mslot: List[Int]
    var rslot: List[Int]
    # the factor holds `Mtilde` alone (no extra since the last base fill)
    var factored_base: Bool

    def __init__(out self):
        self.sc = SparseCholesky()
        self.n = 0
        self.mi = List[Int]()
        self.mj = List[Int]()
        self.mv = List[Float64]()
        self.rp = List[Int]()
        self.ri = List[Int]()
        self.rv = List[Float64]()
        self.rd = List[Float64]()
        self.pattern = List[List[Int]]()
        self.sig = -1
        self.base = List[Float64]()
        self.mslot = List[Int]()
        self.rslot = List[Int]()
        self.factored_base = False

    def _signature(self) -> Int:
        var h = self.n * 1000003 + len(self.mi) * 7919 + len(self.ri) * 104729
        for k in range(len(self.mi)):
            h = (h * 31 + self.mi[k] * 131 + self.mj[k]) % 2305843009213693951
        for r in range(len(self.rp) - 1):
            h = (h * 37 + self.rp[r + 1] - self.rp[r]) % 2305843009213693951
            for k in range(self.rp[r], self.rp[r + 1]):
                h = (h * 41 + self.ri[k]) % 2305843009213693951
        return h

    def _add_pair(mut self, i: Int, j: Int):
        if i == j:
            return
        self.pattern[i].append(j)
        self.pattern[j].append(i)

    def _analyse(mut self) raises:
        # the pattern lists may repeat entries: `analyze` makes them sets
        self.sc.analyze(self.n, self.pattern)

    def _slots(mut self) raises:
        """The slot of every M entry and of every row pair, in fill order."""
        self.mslot = List[Int](capacity=len(self.mi))
        for k in range(len(self.mi)):
            var sl = self.sc.slot(self.mi[k], self.mj[k])
            if sl < 0:
                raise Error("SparseMetric: an M entry outside the pattern")
            self.mslot.append(sl)
        self.rslot = List[Int]()
        for r in range(len(self.rp) - 1):
            for a in range(self.rp[r], self.rp[r + 1]):
                for b in range(self.rp[r], a + 1):
                    var sl = self.sc.slot(self.ri[a], self.ri[b])
                    if sl < 0:
                        raise Error("SparseMetric: a row pair outside the pattern")
                    self.rslot.append(sl)

    def _fill_base(mut self) raises:
        """`Mtilde`'s values into the factor's slots, through the slots
        computed at the analysis (the same additions in the same order as
        `add` would make)."""
        for p in range(len(self.sc.Cx)):
            self.sc.Cx[p] = 0.0
        for k in range(len(self.mi)):
            self.sc.Cx[self.mslot[k]] += self.mv[k]
        var q = 0
        for r in range(len(self.rp) - 1):
            var d = self.rd[r]
            for a in range(self.rp[r], self.rp[r + 1]):
                var va = d * self.rv[a]
                for b in range(self.rp[r], a + 1):
                    self.sc.Cx[self.rslot[q]] += va * self.rv[b]
                    q += 1
        self.base = self.sc.Cx.copy()
        self.factored_base = False

    def prepare(
        mut self,
        n: Int,
        var mi: List[Int],
        var mj: List[Int],
        var mv: List[Float64],
        var rp: List[Int],
        var ri: List[Int],
        var rv: List[Float64],
        var rd: List[Float64],
    ) raises:
        """Take this step's `M` (lower non-zeros) and rows, analyse if the
        pattern changed, and assemble the values of `Mtilde`."""
        self.n = n
        self.mi = mi^
        self.mj = mj^
        self.mv = mv^
        self.rp = rp^
        self.ri = ri^
        self.rv = rv^
        self.rd = rd^
        var sig = self._signature()
        if sig != self.sig or not self.sc.analyzed or self.sc.n != n:
            self.pattern = List[List[Int]]()
            for _i in range(n):
                self.pattern.append(List[Int]())
            for k in range(len(self.mi)):
                self._add_pair(self.mi[k], self.mj[k])
            for r in range(len(self.rp) - 1):
                for a in range(self.rp[r], self.rp[r + 1]):
                    for b in range(self.rp[r], a):
                        self._add_pair(self.ri[a], self.ri[b])
            self._analyse()
            self._slots()
            self.sig = sig
        self._fill_base()

    def mul(self, v: List[Float64], mut out: List[Float64]):
        """`out = Mtilde v`."""
        out.clear()
        out.resize(self.n, 0.0)
        for k in range(len(self.mi)):
            var i = self.mi[k]
            var j = self.mj[k]
            out[i] += self.mv[k] * v[j]
            if i != j:
                out[j] += self.mv[k] * v[i]
        for r in range(len(self.rp) - 1):
            var jv = 0.0
            for a in range(self.rp[r], self.rp[r + 1]):
                jv += self.rv[a] * v[self.ri[a]]
            var dj = self.rd[r] * jv
            for a in range(self.rp[r], self.rp[r + 1]):
                out[self.ri[a]] += dj * self.rv[a]

    def factor(
        mut self, ei: List[Int], ej: List[Int], ev: List[Float64]
    ) raises -> Bool:
        """Factor `Mtilde + extra`, `extra` given by its lower entries
        (repeats add up). Re-analyses with the union if an entry falls
        outside the pattern."""
        var outside = False
        for k in range(len(ei)):
            if self.sc.slot(ei[k], ej[k]) < 0:
                outside = True
                break
        if outside:
            for k in range(len(ei)):
                if self.sc.slot(ei[k], ej[k]) < 0:
                    self._add_pair(ei[k], ej[k])
            self._analyse()
            self._slots()
            self.sig = -1
            self._fill_base()
        # `Mtilde` alone, already factored: the same factor (the smooth
        # start's, then a Hessian with no constraint row active)
        if len(ei) == 0 and self.factored_base:
            return self.sc.rank_ok
        for p in range(len(self.base)):
            self.sc.Cx[p] = self.base[p]
        for k in range(len(ei)):
            self.sc.add(ei[k], ej[k], ev[k])
        var ok = self.sc.factor()
        self.factored_base = len(ei) == 0
        return ok

    def solve(self, b: List[Float64], mut x: List[Float64]):
        self.sc.solve(b, x)
