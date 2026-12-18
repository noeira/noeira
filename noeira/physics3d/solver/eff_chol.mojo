"""MuJoCo 4.0.1's per-step factor of a flex metric (`engine_metric.c`,
`effChol*`), the preconditioner of its smooth solve (`mj_effSolve`).

MuJoCo does not factor `Mtilde = M + K` for `qacc_smooth`. It solves it by
PCG to `opt.tolerance` (relative residual), preconditioned block-diagonally:
- the dofs no vertex covers (an arm's) by the backbone factor `qH`;
- the vertices of the 1D and 2D flexes, three dofs each, by a factor of
  their block of `M + K` in 3 x 3 blocks, on a pattern of its own.

That pattern is the flex's EDGE graph, filled under a minimum-degree order
of its stiffness graph. A stiffness block between two vertices that the
pattern does not hold (a bending stencil's opposite corners, say) is
dropped, and its absolute row and column sums are added to the two
vertices' diagonals ("lumped"): the factored matrix stays positive
definite and at least `M + K`.

On D0 (the SO-101 folding a towel, 225 vertices) the pattern holds 25.7k
entries against 37.9k for the exact factor of `Mtilde`. One PCG iteration
reaches MuJoCo's tolerance, and the smooth solve costs about half the exact
factor and solve.

What is ported, by MuJoCo's name:
- `mju_minDegree` (`eff_min_degree`): the order, once a pattern;
- `effCholBegin` with `order=0`, `effPairCSR` and
  `mju_cholFactorSymbolicBlocked` (`EffChol.analyse`): the blocked pattern;
- `effCholFill` (`EffChol.factor`): exact on the pattern, lumped off it;
- `effCholNumericBlocked`, `effCholSolveBlocked`, `effCholApply`.

One difference, and where it applies:
- The uncovered dofs are factored from their own block of this engine's
  `Mtilde`, by `SparseCholesky`. MuJoCo's `qH` holds `M` plus the
  metric's diagonals: a tendon or actuator coupling two uncovered dofs
  enters `qH` as diagonals only, and the block here in full.
- An arm's position actuators each act on one dof, so on D0 the two
  blocks are the same.

`analyse` takes the cover from the provider (`FlexWorld`):
- the first dof of each covered vertex, ascending;
- the vertex pairs of the stiffness stencils;
- the flex edges.
"""

from std.math import sqrt, abs
from std.bit import pop_count, count_trailing_zeros

from .sparse_chol import SparseCholesky

comptime EFF_CHOL_PIVOT: Float64 = 1e-12
"""MuJoCo's pivot floor, relative to the largest diagonal."""
comptime MJ_MINVAL: Float64 = 1e-15


def eff_min_degree(nb: Int, pa: List[Int], pb: List[Int]) -> List[Int]:
    """`mju_minDegree` (without the flop accounting) on the undirected graph
    of the pairs `(pa[i], pb[i])` over `nb` vertices: the block permutation,
    `perm[v]` its position (the first vertex eliminated goes last)."""
    var words = (nb + 63) // 64
    var adj = List[UInt64](length=nb * words, fill=0)
    for i in range(len(pa)):
        var k = pa[i]
        var q = pb[i]
        adj[k * words + (q >> 6)] |= UInt64(1) << UInt64(q & 63)
        adj[q * words + (k >> 6)] |= UInt64(1) << UInt64(k & 63)
    var deg = List[Int](length=nb, fill=0)
    var head = List[Int](length=nb + 1, fill=-1)
    var next = List[Int](length=nb, fill=-1)
    var prev = List[Int](length=nb, fill=-1)
    var nbr = List[Int](length=nb, fill=0)
    var nz_w = List[Int](length=words, fill=0)
    var nz_bits = List[UInt64](length=words, fill=0)
    var perm = List[Int](length=nb, fill=0)
    # degrees, into buckets in descending k so that bucket heads ascend
    var mindeg = nb
    for kk in range(nb):
        var k = nb - 1 - kk
        adj[k * words + (k >> 6)] &= ~(UInt64(1) << UInt64(k & 63))
        var dg = 0
        for w in range(words):
            dg += Int(pop_count(adj[k * words + w]))
        deg[k] = dg
        var h = head[dg]
        prev[k] = -1
        next[k] = h
        if h >= 0:
            prev[h] = k
        head[dg] = k
        if dg < mindeg:
            mindeg = dg
    for step in range(nb):
        while head[mindeg] < 0:
            mindeg += 1
        var v = head[mindeg]
        var nxt = next[v]
        head[mindeg] = nxt
        if nxt >= 0:
            prev[nxt] = -1
        deg[v] = -1
        # v's live neighbours
        var nw = 0
        var nnbr = 0
        for w in range(words):
            var bits = adj[v * words + w]
            if bits != 0:
                nz_w[nw] = w
                nz_bits[nw] = bits
                nw += 1
                while bits != 0:
                    nbr[nnbr] = (w << 6) + Int(count_trailing_zeros(bits))
                    nnbr += 1
                    bits &= bits - 1
        perm[v] = nb - 1 - step
        # v out of its neighbours' rows, and the fill clique among them
        var vw = v >> 6
        var vmask = ~(UInt64(1) << UInt64(v & 63))
        for idx in range(nnbr):
            var u = nbr[idx]
            var old_dg = deg[u]
            var p = prev[u]
            var n = next[u]
            if p >= 0:
                next[p] = n
            else:
                head[old_dg] = n
            if n >= 0:
                prev[n] = p
            adj[u * words + vw] &= vmask
            var dg = old_dg - 1
            var uw = u >> 6
            var ubit = UInt64(1) << UInt64(u & 63)
            for i in range(nw):
                var w = nz_w[i]
                var add = nz_bits[i] & ~adj[u * words + w]
                if w == uw:
                    add &= ~ubit
                if add != 0:
                    adj[u * words + w] |= add
                    dg += Int(pop_count(add))
            deg[u] = dg
            var h = head[dg]
            prev[u] = -1
            next[u] = h
            if h >= 0:
                prev[h] = u
            head[dg] = u
            if dg < mindeg:
                mindeg = dg
    return perm^


def _upper_start(colind: List[Int], start: Int, end: Int, r: Int) -> Int:
    """The first index in `[start, end)` whose (sorted) column exceeds `r`."""
    var j = start
    while j < end and colind[j] <= r:
        j += 1
    return j


struct EffChol(Movable):
    """The blocked factor of a metric's covered vertices, and the factor of
    its other dofs; `apply` is MuJoCo's `effBlockApply` for a model whose
    flexes are all 1D or 2D."""

    var nv: Int
    var nb: Int
    # covered vertex k: dofs dof0[k] .. dof0[k]+2; blk[dof] = k, or -1
    var dof0: List[Int]
    var blk: List[Int]
    # vertex k at position perm[k]; its dofs are rows 3*perm[k] + a
    var perm: List[Int]
    # the blocked pattern (MuJoCo's L by rows, positions ascending; a row's
    # columns ascending, its diagonal last) and the block transpose
    var rownnz: List[Int]
    var rowadr: List[Int]
    var colind: List[Int]
    var btadr: List[Int]
    var btrow: List[Int]
    var btoff: List[Int]
    # where each metric entry goes (`analyse`): kind 0 a slot of H
    # (`eslot`), 1 a lumped pair (`eslot` its index), 2 the uncovered
    # factor (`eslot` its local row, `eslot2` its local column), 3 nowhere
    # (between a covered and an uncovered dof: the preconditioner is block
    # diagonal)
    var ekind: List[Int]
    var eslot: List[Int]
    var eslot2: List[Int]
    # lumped pair q: the diagonal slots of its two rows, its summed value
    var lump_a: List[Int]
    var lump_b: List[Int]
    var lump_v: List[Float64]
    var L: List[Float64]
    var dense: List[Float64]
    # the uncovered dofs, their local index, their factor
    var unc: List[Int]
    var uloc: List[Int]
    var usc: SparseCholesky
    var bc: List[Float64]
    var xc: List[Float64]
    var ub: List[Float64]
    var ux: List[Float64]
    var ready: Bool

    def __init__(out self):
        self.nv = 0
        self.nb = 0
        self.dof0 = List[Int]()
        self.blk = List[Int]()
        self.perm = List[Int]()
        self.rownnz = List[Int]()
        self.rowadr = List[Int]()
        self.colind = List[Int]()
        self.btadr = List[Int]()
        self.btrow = List[Int]()
        self.btoff = List[Int]()
        self.ekind = List[Int]()
        self.eslot = List[Int]()
        self.eslot2 = List[Int]()
        self.lump_a = List[Int]()
        self.lump_b = List[Int]()
        self.lump_v = List[Float64]()
        self.L = List[Float64]()
        self.dense = List[Float64]()
        self.unc = List[Int]()
        self.uloc = List[Int]()
        self.usc = SparseCholesky()
        self.bc = List[Float64]()
        self.xc = List[Float64]()
        self.ub = List[Float64]()
        self.ux = List[Float64]()
        self.ready = False

    def row_of(self, dof: Int) -> Int:
        var k = self.blk[dof]
        return 3 * self.perm[k] + (dof - self.dof0[k])

    def analyse(
        mut self, nv: Int, dof0: List[Int], ka: List[Int], kb: List[Int],
        ea: List[Int], eb: List[Int], mi: List[Int], mj: List[Int],
    ) raises -> Bool:
        """The order (`eff_min_degree` on the stiffness pairs `ka, kb` and
        the edges `ea, eb`, vertex indices into `dof0`), the blocked
        pattern of the edges, and where each metric entry `(mi, mj)` goes.
        False (and not ready) when MuJoCo would not use the factor: no
        vertex, more than 8192, or no edge."""
        self.ready = False
        self.nv = nv
        var nb = len(dof0)
        self.nb = nb
        if nb == 0 or nb > 8192 or len(ea) == 0:
            return False
        self.dof0 = dof0.copy()
        self.blk = List[Int](length=nv, fill=-1)
        for k in range(nb):
            for a in range(3):
                self.blk[dof0[k] + a] = k
        # the order: the stiffness graph and the edges (`effCholMinDegree`)
        var pa = ka.copy()
        var pb = kb.copy()
        for i in range(len(ea)):
            pa.append(ea[i])
            pb.append(eb[i])
        self.perm = eff_min_degree(nb, pa, pb)
        # the edges as a sorted, deduplicated symmetric CSR (`effPairCSR`);
        # every edge is a stiffness pair, so the allowed stiffness
        # neighbours of a vertex are its edge neighbours
        var eadr = List[Int](length=nb + 1, fill=0)
        for i in range(len(ea)):
            eadr[ea[i] + 1] += 1
            eadr[eb[i] + 1] += 1
        for k in range(nb):
            eadr[k + 1] += eadr[k]
        var enbr = List[Int](length=eadr[nb], fill=0)
        var cur = List[Int](length=nb, fill=0)
        for k in range(nb):
            cur[k] = eadr[k]
        for i in range(len(ea)):
            enbr[cur[ea[i]]] = eb[i]
            cur[ea[i]] += 1
            enbr[cur[eb[i]]] = ea[i]
            cur[eb[i]] += 1
        # the pattern by position: row perm[k] holds perm of k's neighbours
        var rownnz_b = List[Int](length=nb, fill=0)
        var rows = List[List[Int]]()
        for _k in range(nb):
            rows.append(List[Int]())
        for k in range(nb):
            var row = List[Int]()
            for j in range(eadr[k], eadr[k + 1]):
                var v = self.perm[enbr[j]]
                var seen = False
                for t in range(len(row)):
                    if row[t] == v:
                        seen = True
                        break
                if not seen:
                    row.append(v)
            sort(row)
            rownnz_b[self.perm[k]] = len(row)
            rows[self.perm[k]] = row^
        var rowadr_b = List[Int](length=nb, fill=0)
        var colind_b = List[Int]()
        for p in range(nb):
            rowadr_b[p] = len(colind_b)
            for t in range(len(rows[p])):
                colind_b.append(rows[p][t])
        self._symbolic(nb, rownnz_b, rowadr_b, colind_b)
        # where each entry goes
        var n = 3 * nb
        self.ekind = List[Int](length=len(mi), fill=3)
        self.eslot = List[Int](length=len(mi), fill=-1)
        self.eslot2 = List[Int](length=len(mi), fill=-1)
        self.lump_a = List[Int]()
        self.lump_b = List[Int]()
        var lump_of = Dict[Int, Int]()
        self.unc = List[Int]()
        self.uloc = List[Int](length=nv, fill=-1)
        for d in range(nv):
            if self.blk[d] < 0:
                self.uloc[d] = len(self.unc)
                self.unc.append(d)
        var upat = List[List[Int]]()
        for _u in range(len(self.unc)):
            upat.append(List[Int]())
        for e in range(len(mi)):
            var i = mi[e]
            var j = mj[e]
            var ci = self.blk[i] >= 0
            var cj = self.blk[j] >= 0
            if ci and cj:
                var ri = self.row_of(i)
                var rj = self.row_of(j)
                var R = max(ri, rj)
                var C = min(ri, rj)
                var a0 = self.rowadr[R]
                var slot = -1
                for t in range(self.rownnz[R]):
                    if self.colind[a0 + t] == C:
                        slot = a0 + t
                        break
                if slot >= 0:
                    self.ekind[e] = 0
                    self.eslot[e] = slot
                else:
                    var key = R * n + C
                    var q = lump_of.get(key, -1)
                    if q < 0:
                        q = len(self.lump_a)
                        lump_of[key] = q
                        self.lump_a.append(self.rowadr[ri] + self.rownnz[ri] - 1)
                        self.lump_b.append(self.rowadr[rj] + self.rownnz[rj] - 1)
                    self.ekind[e] = 1
                    self.eslot[e] = q
            elif not ci and not cj:
                self.ekind[e] = 2
                self.eslot[e] = self.uloc[i]
                self.eslot2[e] = self.uloc[j]
                if i != j:
                    upat[self.uloc[i]].append(self.uloc[j])
                    upat[self.uloc[j]].append(self.uloc[i])
        self.lump_v = List[Float64](length=len(self.lump_a), fill=0.0)
        if len(self.unc) > 0:
            self.usc = SparseCholesky()
            self.usc.analyze(len(self.unc), upat)
        self.L = List[Float64](length=len(self.colind), fill=0.0)
        self.dense = List[Float64](length=3 * n, fill=0.0)
        self.bc = List[Float64](length=n, fill=0.0)
        self.xc = List[Float64](length=n, fill=0.0)
        self.ub = List[Float64](length=len(self.unc), fill=0.0)
        self.ux = List[Float64]()
        return True

    def _symbolic(
        mut self, nb: Int, rownnz: List[Int], rowadr: List[Int], colind: List[Int]
    ):
        """`mju_cholFactorSymbolicBlocked` with 3 x 3 blocks: the counting
        phase, then the filling phase."""
        comptime bs = 3
        var n = bs * nb
        var parent = List[Int](length=nb, fill=-1)
        var flag = List[Int](length=nb, fill=0)
        var count = List[Int](length=nb, fill=0)
        self.rownnz = List[Int](length=n, fill=0)
        self.rowadr = List[Int](length=n, fill=0)
        self.btadr = List[Int](length=nb + 1, fill=0)
        for qq in range(nb):
            var q = nb - 1 - qq
            parent[q] = -1
            flag[q] = q
            count[q] = 0
            var ncol = 0
            var end = rowadr[q] + rownnz[q]
            for j in range(_upper_start(colind, rowadr[q], end, q), end):
                var p = colind[j]
                while flag[p] != q:
                    flag[p] = q
                    count[p] += 1
                    ncol += 1
                    var par = parent[p]
                    if par == -1:
                        parent[p] = q
                        break
                    p = par
            self.btadr[q] = ncol
        var nnz = 0
        var nnzT = 0
        for p in range(nb):
            var ncol = self.btadr[p]
            self.btadr[p] = nnzT
            nnzT += ncol
            for a in range(bs):
                var r = bs * p + a
                self.rownnz[r] = bs * count[p] + a + 1
                self.rowadr[r] = nnz
                nnz += self.rownnz[r]
        self.btadr[nb] = nnzT
        self.colind = List[Int](length=nnz, fill=0)
        self.btrow = List[Int](length=nnzT, fill=0)
        self.btoff = List[Int](length=nnzT, fill=0)
        for qq in range(nb):
            var q = nb - 1 - qq
            var x = self.btadr[q]
            parent[q] = -1
            flag[q] = q
            count[q] = (self.rownnz[bs * q] - 1) // bs
            var off = bs * count[q]
            for c in range(bs):
                for b in range(c + 1):
                    self.colind[self.rowadr[bs * q + c] + off + b] = bs * q + b
            var end = rowadr[q] + rownnz[q]
            for j in range(_upper_start(colind, rowadr[q], end, q), end):
                var p = colind[j]
                while flag[p] != q:
                    flag[p] = q
                    count[p] -= 1
                    var ip = count[p]
                    for c in range(bs):
                        var o = self.rowadr[bs * p + c] + bs * ip
                        for b in range(bs):
                            self.colind[o + b] = bs * q + b
                    self.btrow[x] = p
                    self.btoff[x] = bs * ip
                    x += 1
                    var par = parent[p]
                    if par == -1:
                        parent[p] = q
                        break
                    p = par

    def factor(mut self, mv: List[Float64]) raises -> Bool:
        """Assemble the covered block of the metric (values `mv`, in the
        entries' order given to `analyse`), exact on the pattern and lumped
        off it (`effCholFill`), factor it (`effCholNumericBlocked`), and
        factor the uncovered block. False when either is rank-deficient
        (MuJoCo then does not use the factor)."""
        self.ready = False
        # every loop through raw pointers: `List` indexing after a store
        # through a pointer reloads the list's data pointer (D0: 12.6k
        # entries, 31 us assembled by index, the lumping 11). Each slot
        # sums its entries in the entries' order, as before.
        var H = self.L.unsafe_ptr()
        for q in range(len(self.L)):
            H[unsafe_offset=q] = 0.0
        var nl = len(self.lump_v)
        var lv = self.lump_v.unsafe_ptr()
        for q in range(nl):
            lv[unsafe_offset=q] = 0.0
        if len(self.unc) > 0:
            self.usc.begin()
        var kp = self.ekind.unsafe_ptr()
        var sp = self.eslot.unsafe_ptr()
        var mp = mv.unsafe_ptr()
        for e in range(len(mv)):
            var kind = kp[unsafe_offset=e]
            if kind == 0:
                H[unsafe_offset=sp[unsafe_offset=e]] += mp[unsafe_offset=e]
            elif kind == 1:
                lv[unsafe_offset=sp[unsafe_offset=e]] += mp[unsafe_offset=e]
            elif kind == 2:
                self.usc.add(self.eslot[e], self.eslot2[e], mv[e])
        var la = self.lump_a.unsafe_ptr()
        var lb = self.lump_b.unsafe_ptr()
        for q in range(nl):
            var av = abs(lv[unsafe_offset=q])
            H[unsafe_offset=la[unsafe_offset=q]] += av
            H[unsafe_offset=lb[unsafe_offset=q]] += av
        var n = 3 * self.nb
        var maxdiag = 0.0
        var ra = self.rowadr.unsafe_ptr()
        var rn = self.rownnz.unsafe_ptr()
        for r in range(n):
            maxdiag = max(maxdiag, H[unsafe_offset=ra[unsafe_offset=r] + rn[unsafe_offset=r] - 1])
        var rank = self._numeric(max(MJ_MINVAL, EFF_CHOL_PIVOT * maxdiag))
        if rank != n:
            return False
        if len(self.unc) > 0:
            if not self.usc.factor():
                return False
        self.ready = True
        return True

    def _numeric(mut self, mindiag: Float64) -> Int:
        """`effCholNumericBlocked`: H = L'L in place, the last vertex first."""
        var nb = self.nb
        var rank = 3 * nb
        var Lp = self.L.unsafe_ptr()
        var dn = self.dense.unsafe_ptr()
        var ra = self.rowadr.unsafe_ptr()
        var rn = self.rownnz.unsafe_ptr()
        var ci = self.colind.unsafe_ptr()
        var bta = self.btadr.unsafe_ptr()
        var btr = self.btrow.unsafe_ptr()
        var bto = self.btoff.unsafe_ptr()
        for pp in range(nb):
            var p = nb - 1 - pp
            var r0 = 3 * p
            var nob = rn[unsafe_offset=r0] - 1
            var used_dense = False
            var c0 = ra[unsafe_offset=r0]
            var o0 = ra[unsafe_offset=r0]
            var o1 = ra[unsafe_offset=r0 + 1]
            var o2 = ra[unsafe_offset=r0 + 2]
            var d00 = Lp[unsafe_offset=o0 + nob]
            var d10 = Lp[unsafe_offset=o1 + nob]
            var d11 = Lp[unsafe_offset=o1 + nob + 1]
            var d20 = Lp[unsafe_offset=o2 + nob]
            var d21 = Lp[unsafe_offset=o2 + nob + 1]
            var d22 = Lp[unsafe_offset=o2 + nob + 2]
            for k in range(bta[unsafe_offset=p], bta[unsafe_offset=p + 1]):
                var qrow = 3 * btr[unsafe_offset=k]
                var off = bto[unsafe_offset=k]
                var q0 = ra[unsafe_offset=qrow]
                var q1 = ra[unsafe_offset=qrow + 1]
                var q2 = ra[unsafe_offset=qrow + 2]
                var l00 = Lp[unsafe_offset=q0 + off]
                var l01 = Lp[unsafe_offset=q0 + off + 1]
                var l02 = Lp[unsafe_offset=q0 + off + 2]
                var l10 = Lp[unsafe_offset=q1 + off]
                var l11 = Lp[unsafe_offset=q1 + off + 1]
                var l12 = Lp[unsafe_offset=q1 + off + 2]
                var l20 = Lp[unsafe_offset=q2 + off]
                var l21 = Lp[unsafe_offset=q2 + off + 1]
                var l22 = Lp[unsafe_offset=q2 + off + 2]
                if not used_dense and (
                    off == 0 or ci[unsafe_offset=q0] == ci[unsafe_offset=c0 + nob - off]
                ):
                    var dd = nob - off
                    for i in range(off):
                        var y0 = Lp[unsafe_offset=q0 + i]
                        var y1 = Lp[unsafe_offset=q1 + i]
                        var y2 = Lp[unsafe_offset=q2 + i]
                        Lp[unsafe_offset=o0 + dd + i] -= l00 * y0 + l10 * y1 + l20 * y2
                        Lp[unsafe_offset=o1 + dd + i] -= l01 * y0 + l11 * y1 + l21 * y2
                        Lp[unsafe_offset=o2 + dd + i] -= l02 * y0 + l12 * y1 + l22 * y2
                else:
                    if not used_dense:
                        used_dense = True
                        for i in range(nob):
                            var t = 3 * ci[unsafe_offset=c0 + i]
                            dn[unsafe_offset=t] = Lp[unsafe_offset=o0 + i]
                            dn[unsafe_offset=t + 1] = Lp[unsafe_offset=o1 + i]
                            dn[unsafe_offset=t + 2] = Lp[unsafe_offset=o2 + i]
                    for i in range(off):
                        var y0 = Lp[unsafe_offset=q0 + i]
                        var y1 = Lp[unsafe_offset=q1 + i]
                        var y2 = Lp[unsafe_offset=q2 + i]
                        var t = 3 * ci[unsafe_offset=q0 + i]
                        dn[unsafe_offset=t] -= l00 * y0 + l10 * y1 + l20 * y2
                        dn[unsafe_offset=t + 1] -= l01 * y0 + l11 * y1 + l21 * y2
                        dn[unsafe_offset=t + 2] -= l02 * y0 + l12 * y1 + l22 * y2
                d00 -= l00 * l00 + l10 * l10 + l20 * l20
                d10 -= l01 * l00 + l11 * l10 + l21 * l20
                d20 -= l02 * l00 + l12 * l10 + l22 * l20
                d11 -= l01 * l01 + l11 * l11 + l21 * l21
                d21 -= l02 * l01 + l12 * l11 + l22 * l21
                d22 -= l02 * l02 + l12 * l12 + l22 * l22
            if used_dense:
                for i in range(nob):
                    var t = 3 * ci[unsafe_offset=c0 + i]
                    Lp[unsafe_offset=o0 + i] = dn[unsafe_offset=t]
                    Lp[unsafe_offset=o1 + i] = dn[unsafe_offset=t + 1]
                    Lp[unsafe_offset=o2 + i] = dn[unsafe_offset=t + 2]
                    dn[unsafe_offset=t] = 0.0
                    dn[unsafe_offset=t + 1] = 0.0
                    dn[unsafe_offset=t + 2] = 0.0
            Lp[unsafe_offset=o0 + nob] = d00
            Lp[unsafe_offset=o1 + nob] = d10
            Lp[unsafe_offset=o1 + nob + 1] = d11
            Lp[unsafe_offset=o2 + nob] = d20
            Lp[unsafe_offset=o2 + nob + 1] = d21
            Lp[unsafe_offset=o2 + nob + 2] = d22
            for aa in range(3):
                var a = 2 - aa
                var oa = ra[unsafe_offset=r0 + a]
                var diag = Lp[unsafe_offset=oa + nob + a]
                var deficient = diag < mindiag
                if deficient:
                    diag = mindiag
                    rank -= 1
                var Lrr = sqrt(diag)
                var inv = 1.0 / Lrr
                if deficient:
                    for i in range(nob + a):
                        Lp[unsafe_offset=oa + i] = 0.0
                else:
                    for i in range(nob + a):
                        Lp[unsafe_offset=oa + i] *= inv
                Lp[unsafe_offset=oa + nob + a] = Lrr
                for e in range(a):
                    var le = Lp[unsafe_offset=oa + nob + e]
                    if le == 0.0:
                        continue
                    var oe = ra[unsafe_offset=r0 + e]
                    for i in range(nob + e + 1):
                        Lp[unsafe_offset=oe + i] -= le * Lp[unsafe_offset=oa + i]
        return rank

    def apply(mut self, b: List[Float64], mut x: List[Float64]):
        """`x = P^-1 b` (`effBlockApply`): the uncovered dofs by their
        factor, the covered ones by the blocked factor."""
        if len(x) != self.nv:
            x = List[Float64](length=self.nv, fill=0.0)
        if len(self.unc) > 0:
            for u in range(len(self.unc)):
                self.ub[u] = b[self.unc[u]]
            self.usc.solve(self.ub, self.ux)
            for u in range(len(self.unc)):
                x[self.unc[u]] = self.ux[u]
        # the covered dofs' gather and scatter through raw pointers
        var pp = self.perm.unsafe_ptr()
        var dp = self.dof0.unsafe_ptr()
        var bp = b.unsafe_ptr()
        var bcp = self.bc.unsafe_ptr()
        for k in range(self.nb):
            var r = 3 * pp[unsafe_offset=k]
            var d0 = dp[unsafe_offset=k]
            for a in range(3):
                bcp[unsafe_offset=r + a] = bp[unsafe_offset=d0 + a]
        self._solve()
        # `_solve` takes `mut self`: re-take the pointers into `self`.
        pp = self.perm.unsafe_ptr()
        dp = self.dof0.unsafe_ptr()
        var xp = x.unsafe_ptr()
        var xcp = self.xc.unsafe_ptr()
        for k in range(self.nb):
            var r = 3 * pp[unsafe_offset=k]
            var d0 = dp[unsafe_offset=k]
            for a in range(3):
                xp[unsafe_offset=d0 + a] = xcp[unsafe_offset=r + a]

    def _solve(mut self):
        """`effCholSolveBlocked`: xc = H^-1 bc, in the factor's order."""
        var nb = self.nb
        var Lp = self.L.unsafe_ptr()
        var rs = self.xc.unsafe_ptr()
        var ra = self.rowadr.unsafe_ptr()
        var rn = self.rownnz.unsafe_ptr()
        var ci = self.colind.unsafe_ptr()
        var bcp = self.bc.unsafe_ptr()
        for i in range(3 * nb):
            rs[unsafe_offset=i] = bcp[unsafe_offset=i]
        for pp in range(nb):
            var p = nb - 1 - pp
            var nob = rn[unsafe_offset=3 * p] - 1
            var o0 = ra[unsafe_offset=3 * p]
            var o1 = ra[unsafe_offset=3 * p + 1]
            var o2 = ra[unsafe_offset=3 * p + 2]
            var x2 = rs[unsafe_offset=3 * p + 2] / Lp[unsafe_offset=o2 + nob + 2]
            var x1 = (rs[unsafe_offset=3 * p + 1] - Lp[unsafe_offset=o2 + nob + 1] * x2) / Lp[unsafe_offset=o1 + nob + 1]
            var x0 = (
                rs[unsafe_offset=3 * p] - Lp[unsafe_offset=o2 + nob] * x2
                - Lp[unsafe_offset=o1 + nob] * x1
            ) / Lp[unsafe_offset=o0 + nob]
            rs[unsafe_offset=3 * p] = x0
            rs[unsafe_offset=3 * p + 1] = x1
            rs[unsafe_offset=3 * p + 2] = x2
            var j = 0
            while j < nob:
                var q = ci[unsafe_offset=o0 + j]
                rs[unsafe_offset=q] -= (
                    Lp[unsafe_offset=o0 + j] * x0 + Lp[unsafe_offset=o1 + j] * x1
                    + Lp[unsafe_offset=o2 + j] * x2
                )
                rs[unsafe_offset=q + 1] -= (
                    Lp[unsafe_offset=o0 + j + 1] * x0 + Lp[unsafe_offset=o1 + j + 1] * x1
                    + Lp[unsafe_offset=o2 + j + 1] * x2
                )
                rs[unsafe_offset=q + 2] -= (
                    Lp[unsafe_offset=o0 + j + 2] * x0 + Lp[unsafe_offset=o1 + j + 2] * x1
                    + Lp[unsafe_offset=o2 + j + 2] * x2
                )
                j += 3
        for p in range(nb):
            var nob = rn[unsafe_offset=3 * p] - 1
            var o0 = ra[unsafe_offset=3 * p]
            var o1 = ra[unsafe_offset=3 * p + 1]
            var o2 = ra[unsafe_offset=3 * p + 2]
            var s0 = 0.0
            var s1 = 0.0
            var s2 = 0.0
            var j = 0
            while j < nob:
                var q = ci[unsafe_offset=o0 + j]
                var y0 = rs[unsafe_offset=q]
                var y1 = rs[unsafe_offset=q + 1]
                var y2 = rs[unsafe_offset=q + 2]
                s0 += Lp[unsafe_offset=o0 + j] * y0 + Lp[unsafe_offset=o0 + j + 1] * y1 + Lp[unsafe_offset=o0 + j + 2] * y2
                s1 += Lp[unsafe_offset=o1 + j] * y0 + Lp[unsafe_offset=o1 + j + 1] * y1 + Lp[unsafe_offset=o1 + j + 2] * y2
                s2 += Lp[unsafe_offset=o2 + j] * y0 + Lp[unsafe_offset=o2 + j + 1] * y1 + Lp[unsafe_offset=o2 + j + 2] * y2
                j += 3
            var x0 = (rs[unsafe_offset=3 * p] - s0) / Lp[unsafe_offset=o0 + nob]
            var x1 = (rs[unsafe_offset=3 * p + 1] - s1 - Lp[unsafe_offset=o1 + nob] * x0) / Lp[unsafe_offset=o1 + nob + 1]
            var x2 = (
                rs[unsafe_offset=3 * p + 2] - s2 - Lp[unsafe_offset=o2 + nob] * x0
                - Lp[unsafe_offset=o2 + nob + 1] * x1
            ) / Lp[unsafe_offset=o2 + nob + 2]
            rs[unsafe_offset=3 * p] = x0
            rs[unsafe_offset=3 * p + 1] = x1
            rs[unsafe_offset=3 * p + 2] = x2
