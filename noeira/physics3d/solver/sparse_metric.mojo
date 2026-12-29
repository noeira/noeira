"""The `discrete` metric of a model with a flex, sparse, on the host.

    Mtilde = M + sum_r D_r J_r' J_r

(`M` the mass matrix, the rows those of the provider: a flex's stiffness,
`flex/metric.mojo`), with the operations the Newton solve needs from it:
`Mtilde v`, and the factor of `Mtilde + extra` where `extra` is the
iteration's constraint Hessian (contacts, limits, ...).

The pattern of `Mtilde` is fixed within a model (the mass matrix's and the
cells' couplings), so it is ANALYSED ONCE (`SparseCholesky.analyze`, the
expensive part) and re-analysed only when it changes: the index arrays of
the last `prepare` are kept and compared. An `extra` entry outside the
pattern (a contact coupling a rigid body's dofs to a flex node, say)
re-analyses with the union, which is then kept.

Its VALUES may not change either: nodes on slides have a constant `M`, and
a flex's rows (corotated, `flex/metric.mojo`) are bit for bit the last
step's while no cell turns (a body in free fall or in translation). Then
nothing is refilled, and when the factor still holds `Mtilde` alone (no
constraint row since), it is not redone. In contact the rows change every
step and this saves nothing.

THE SMOOTH ACCELERATION (`solve_smooth`, `Mtilde x = b` once a step) is
MuJoCo's `mj_effSolve` when the provider gives a cover (`set_cover`: the
vertices of 1D and 2D flexes, their stiffness pairs, their edges) and the
metric has no rows. It is a PCG to the solver's tolerance, preconditioned by
MuJoCo's per-step blocked factor (`eff_chol.mojo`). Otherwise it is the
exact factor and solve. The PCG leaves the factor (`sc`) as it was.

Gate: `tests/physics3d/test_flex_discrete_vs_mujoco.mojo` through the
Newton solve (`newton_solve`, under `DISCRETE` with an active provider);
`tests/physics3d/test_eff_chol_vs_mujoco.mojo` for the smooth solve.
"""

from .sparse_chol import SparseCholesky
from .eff_chol import EffChol, MJ_MINVAL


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
    # the values of Mtilde in the factor's slots
    var base: List[Float64]
    # where each M entry and each row pair lands in the factor's values,
    # valid while the pattern holds
    var mslot: List[Int]
    var rslot: List[Int]
    # consecutive rows on the same dofs (a cell's modes) form a group, whose
    # sum D J'J is accumulated dense and scattered once: group g is rows
    # gp[g] .. gp[g+1]-1, `rslot` its lower pairs in (a, b <= a) order
    var gp: List[Int]
    var blk: List[Float64]
    # the factor (`sc`) holds `Mtilde` alone
    var factored_base: Bool
    # `mul` by output: output i's terms are q in op[i] .. op[i+1]-1, the
    # value of M entry ok[q] times v[oc[q]], in the order the entries list
    # them (`ov` the values, refilled with `mv`)
    var op: List[Int]
    var ok: List[Int]
    var oc: List[Int32]
    var ov: List[Float64]
    # the smooth solve's cover, as the provider gave it (`set_cover`, under
    # its `cover_version`), and MuJoCo's per-step factor of it: analysed
    # (`eff_on`) with the pattern, factored (`eff_fact`, `eff_ok`) once
    # for each set of values
    var eff: EffChol
    var eff_dof0: List[Int]
    var eff_ka: List[Int]
    var eff_kb: List[Int]
    var eff_ea: List[Int]
    var eff_eb: List[Int]
    var cover_version: Int
    var eff_dirty: Bool
    var eff_on: Bool
    var eff_fact: Bool
    var eff_ok: Bool
    # the smooth solves, their PCG iterations, and those solved exactly
    var smooth_solves: Int
    var smooth_iters: Int
    var smooth_exact: Int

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
        self.base = List[Float64]()
        self.mslot = List[Int]()
        self.rslot = List[Int]()
        self.gp = List[Int]()
        self.blk = List[Float64]()
        self.factored_base = False
        self.op = List[Int]()
        self.ok = List[Int]()
        self.oc = List[Int32]()
        self.ov = List[Float64]()
        self.eff = EffChol()
        self.eff_dof0 = List[Int]()
        self.eff_ka = List[Int]()
        self.eff_kb = List[Int]()
        self.eff_ea = List[Int]()
        self.eff_eb = List[Int]()
        self.cover_version = 0
        self.eff_dirty = False
        self.eff_on = False
        self.eff_fact = False
        self.eff_ok = False
        self.smooth_solves = 0
        self.smooth_iters = 0
        self.smooth_exact = 0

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
        self.gp = List[Int]()
        var nr = len(self.rp) - 1
        for r in range(nr):
            if r > 0 and self._same_dofs(r - 1, r):
                continue
            self.gp.append(r)
            for a in range(self.rp[r], self.rp[r + 1]):
                for b in range(self.rp[r], a + 1):
                    var sl = self.sc.slot(self.ri[a], self.ri[b])
                    if sl < 0:
                        raise Error("SparseMetric: a row pair outside the pattern")
                    self.rslot.append(sl)
        self.gp.append(nr)

    def _same_dofs(self, r0: Int, r1: Int) -> Bool:
        var k = self.rp[r0 + 1] - self.rp[r0]
        if self.rp[r1 + 1] - self.rp[r1] != k:
            return False
        for a in range(k):
            if self.ri[self.rp[r0] + a] != self.ri[self.rp[r1] + a]:
                return False
        return True

    def _fill_base(mut self) raises:
        """`Mtilde`'s values into the factor's slots, through the slots
        computed at the analysis (the same additions in the same order as
        `add` would make)."""
        # through raw pointers: the scatter's `+=` on `List`s was a load
        # and a store per entry the compiler could not keep apart
        var cx = self.sc.Cx.unsafe_ptr()
        for p in range(len(self.sc.Cx)):
            cx[unsafe_offset=p] = 0.0
        var msp = self.mslot.unsafe_ptr()
        var mvp = self.mv.unsafe_ptr()
        for k in range(len(self.mi)):
            cx[unsafe_offset=msp[unsafe_offset=k]] += mvp[unsafe_offset=k]
        var q = 0
        for g in range(len(self.gp) - 1):
            var r0 = self.gp[g]
            var k = self.rp[r0 + 1] - self.rp[r0]
            if len(self.blk) < k * k:
                self.blk.resize(k * k, 0.0)
            var bp = self.blk.unsafe_ptr()
            for t in range(k * k):
                bp[unsafe_offset=t] = 0.0
            var vp = self.rv.unsafe_ptr()
            for r in range(r0, self.gp[g + 1]):
                var d = self.rd[r]
                var o = self.rp[r]
                for a in range(k):
                    var va = d * vp[unsafe_offset=o + a]
                    for b in range(a + 1):
                        bp[unsafe_offset=a * k + b] += va * vp[unsafe_offset=o + b]
            for a in range(k):
                for b in range(a + 1):
                    self.sc.Cx[self.rslot[q]] += bp[unsafe_offset=a * k + b]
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
        pattern changed, and assemble the values of `Mtilde` if they
        changed."""
        var same_pattern = (
            self.sc.analyzed and self.n == n
            and _same(self.mi, mi) and _same(self.mj, mj)
            and _same(self.rp, rp) and _same(self.ri, ri)
        )
        if (
            same_pattern and _same(self.mv, mv) and _same(self.rv, rv)
            and _same(self.rd, rd) and not self.eff_dirty
        ):
            return
        self.n = n
        self.mi = mi^
        self.mj = mj^
        self.mv = mv^
        self.rp = rp^
        self.ri = ri^
        self.rv = rv^
        self.rd = rd^
        if not same_pattern:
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
            self._by_output()
        self._fill_base()
        var ovp = self.ov.unsafe_ptr()
        var okp = self.ok.unsafe_ptr()
        var mvp = self.mv.unsafe_ptr()
        for q in range(len(self.ok)):
            ovp[unsafe_offset=q] = mvp[unsafe_offset=okp[unsafe_offset=q]]
        if self.eff_dirty or not same_pattern:
            self.eff_dirty = False
            self.eff_on = False
            if len(self.eff_dof0) > 0 and len(self.rp) == 1:
                self.eff_on = self.eff.analyse(
                    n, self.eff_dof0, self.eff_ka, self.eff_kb, self.eff_ea,
                    self.eff_eb, self.mi, self.mj,
                )
        self.eff_fact = False

    def set_cover(
        mut self, version: Int, dof0: List[Int], ka: List[Int], kb: List[Int],
        ea: List[Int], eb: List[Int],
    ):
        """The smooth solve's cover (see `EffChol.analyse`), analysed at
        the next `prepare`. An empty `dof0`: no cover, the exact solve."""
        self.cover_version = version
        self.eff_dof0 = dof0.copy()
        self.eff_ka = ka.copy()
        self.eff_kb = kb.copy()
        self.eff_ea = ea.copy()
        self.eff_eb = eb.copy()
        self.eff_dirty = True

    def solve_smooth(
        mut self, b: List[Float64], mut x: List[Float64], tol: Float64, cap: Int
    ) raises -> Int:
        """`x = Mtilde^-1 b` for the smooth acceleration: MuJoCo's
        `mj_effSolve` (PCG from 0 to the relative residual `tol`, within
        `cap` iterations, preconditioned by the per-step factor) when the
        cover is analysed and its factor full-rank; else the exact factor
        and solve. Returns the PCG's iterations (0 when exact)."""
        self.smooth_solves += 1
        if self.eff_on and not self.eff_fact:
            self.eff_ok = self.eff.factor(self.mv)
            self.eff_fact = True
        if not (self.eff_on and self.eff_ok):
            self.smooth_exact += 1
            _ = self.factor(List[Int](), List[Int](), List[Float64]())
            self.sc.solve(b, x)
            return 0
        var n = self.n
        var r = b.copy()
        x = List[Float64](length=n, fill=0.0)
        var bn = _dot(r, r)
        if bn <= MJ_MINVAL:
            return 0
        # a double cannot resolve a relative residual under ~1e-16: without the
        # floor (4.1, `6c5d58cf9`) a tolerance of 0 runs every solve to `cap`
        var tl = max(tol, 1e-15) * max(tol, 1e-15) * bn
        var z = List[Float64](length=n, fill=0.0)
        self.eff.apply(r, z)
        var p = z.copy()
        var rz = _dot(r, z)
        var ap = List[Float64]()
        var it = 0
        while it < cap:
            it += 1
            self.mul(p, ap)
            var pap = _dot(p, ap)
            # no curvature along p: x is the best there is (not a failure)
            if pap <= 0.0:
                break
            var alpha = rz / pap
            # the updates through raw pointers, element by element as before
            var xp = x.unsafe_ptr()
            var rp = r.unsafe_ptr()
            var pp = p.unsafe_ptr()
            var app = ap.unsafe_ptr()
            for i in range(n):
                xp[unsafe_offset=i] += alpha * pp[unsafe_offset=i]
                rp[unsafe_offset=i] -= alpha * app[unsafe_offset=i]
            if _dot(r, r) < tl:
                break
            self.eff.apply(r, z)
            var rznew = _dot(r, z)
            # the residual is exhausted: the next direction would be 0 / 0
            if rznew <= 0.0:
                break
            var beta = rznew / rz
            var zp = z.unsafe_ptr()
            pp = p.unsafe_ptr()
            for i in range(n):
                pp[unsafe_offset=i] = zp[unsafe_offset=i] + pp[unsafe_offset=i] * beta
            rz = rznew
        self.smooth_iters += it
        return it

    def _by_output(mut self):
        """`op`, `ok`, `oc` from `mi`, `mj`: the scatter form adds entry k
        to output `mi[k]` (times `v[mj[k]]`) and, off the diagonal, to
        output `mj[k]` (times `v[mi[k]]`), k ascending."""
        var n = self.n
        var cnt = List[Int](length=n + 1, fill=0)
        for k in range(len(self.mi)):
            cnt[self.mi[k] + 1] += 1
            if self.mi[k] != self.mj[k]:
                cnt[self.mj[k] + 1] += 1
        for i in range(n):
            cnt[i + 1] += cnt[i]
        var tot = cnt[n]
        self.op = cnt.copy()
        self.ok = List[Int](length=tot, fill=0)
        self.oc = List[Int32](length=tot, fill=0)
        self.ov = List[Float64](length=tot, fill=0.0)
        for k in range(len(self.mi)):
            var i = self.mi[k]
            var j = self.mj[k]
            self.ok[cnt[i]] = k
            self.oc[cnt[i]] = Int32(j)
            cnt[i] += 1
            if i != j:
                self.ok[cnt[j]] = k
                self.oc[cnt[j]] = Int32(i)
                cnt[j] += 1

    def mul(self, v: List[Float64], mut out: List[Float64]):
        """`out = Mtilde v`, through raw pointers.

        `M`'s entries by output (`op`, `oc`, `ov`): each output sums its
        terms in a register, in the order the scatter over the entries
        added them to memory, so the result is the scatter's bit for bit
        (41 us a product on D0's 12.6k entries as a scatter, 12 by
        output). The rows' part is unchanged."""
        out.clear()
        out.resize(self.n, 0.0)
        var op = out.unsafe_ptr()
        var vp = v.unsafe_ptr()
        var opp = self.op.unsafe_ptr()
        var ocp = self.oc.unsafe_ptr()
        var ovp = self.ov.unsafe_ptr()
        for i in range(self.n):
            var t = op[unsafe_offset=i]
            for q in range(opp[unsafe_offset=i], opp[unsafe_offset=i + 1]):
                t = t + ovp[unsafe_offset=q] * vp[unsafe_offset=Int(ocp[unsafe_offset=q])]
            op[unsafe_offset=i] = t
        var rpp = self.rp.unsafe_ptr()
        var rip = self.ri.unsafe_ptr()
        var rvp = self.rv.unsafe_ptr()
        var rdp = self.rd.unsafe_ptr()
        for r in range(len(self.rp) - 1):
            var a0 = rpp[unsafe_offset=r]
            var a1 = rpp[unsafe_offset=r + 1]
            var jv = 0.0
            for a in range(a0, a1):
                jv = jv + rvp[unsafe_offset=a] * vp[unsafe_offset=rip[unsafe_offset=a]]
            var dj = rdp[unsafe_offset=r] * jv
            for a in range(a0, a1):
                var i = rip[unsafe_offset=a]
                op[unsafe_offset=i] = op[unsafe_offset=i] + dj * rvp[unsafe_offset=a]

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
            self._fill_base()
        # `Mtilde` alone, already factored: the same factor (the smooth
        # start's, then a Hessian with no constraint row active; or the
        # last step's, when the values did not change)
        if len(ei) == 0 and self.factored_base:
            return self.sc.rank_ok
        for p in range(len(self.base)):
            self.sc.Cx[p] = self.base[p]
        for k in range(len(ei)):
            self.sc.add(ei[k], ej[k], ev[k])
        var ok = self.sc.factor()
        self.factored_base = len(ei) == 0
        return ok

    def update(mut self, idx: List[Int], val: List[Float64], plus: Bool) -> Int:
        """The factor of the last `factor` plus (`plus`) or minus `x x'`
        (`SparseCholesky.update`, its return)."""
        var r = self.sc.update(idx, val, plus)
        if r >= 0:
            self.factored_base = False
        return r

    def update_cost(self, idx: List[Int]) -> Int:
        return self.sc.update_cost(idx)

    def lflops(self) -> Int:
        return self.sc.lflops

    def solve(self, b: List[Float64], mut x: List[Float64]):
        self.sc.solve(b, x)


def _dot(a: List[Float64], b: List[Float64]) -> Float64:
    """The sum in index order, in a register."""
    var s = 0.0
    var ap = a.unsafe_ptr()
    var bp = b.unsafe_ptr()
    for i in range(len(a)):
        s += ap[unsafe_offset=i] * bp[unsafe_offset=i]
    return s


def _same[T: Copyable & Equatable](a: List[T], b: List[T]) -> Bool:
    if len(a) != len(b):
        return False
    for k in range(len(a)):
        if a[k] != b[k]:
            return False
    return True
