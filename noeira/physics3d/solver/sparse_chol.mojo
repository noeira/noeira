"""A sparse Cholesky factor of a symmetric positive definite matrix, on the
host: `P A P' = L L'`, with `P` a fill-reducing order.

WHY. The Newton Hessian `H = M + sum D J'J` of a model with a flex has as
many dofs as the flex has nodes times three, and each row couples a few of
them (a cell's stiffness, a contact on a cell); the dense factor
(`cholesky.chol_factor_seg`) costs `nv^3 / 3` where this costs about
`nnz(L)` times a row's width. Measured before this existed, a grid flex of
64 cells (375 dofs) spent 7 ms of a 28 ms step in the dense factor and as
much again in the dense solve of the smooth start; at 648 dofs the step was
142 ms against MuJoCo's 2.6.

HOW, in the order of use, after CSparse (Davis, "Direct Methods for Sparse
Linear Systems", ch. 4):

- `analyze(n, pattern)`: a MINIMUM DEGREE order on the graph of `A`
  (eliminate the vertex of least degree, join its neighbours into a
  clique, repeat; ties to the lowest index), the ELIMINATION TREE of the
  permuted matrix, and the pattern of `L` by row reaches, column by
  column. The pattern of `A` depends on which dofs the rows couple, not on
  their values: a caller re-analyses only when it changes.
- `begin()`, `add(i, j, v)`, then `factor()`: values of `A` by their
  ORIGINAL indices (either triangle; an entry and its mirror are one
  entry), then the up-looking factor (`cs_chol`): row `k` of `L` by a
  sparse triangular solve over the reach of column `k`.
- `solve(b)`: `x = A^-1 b`, by the two triangular solves in the permuted
  order.

THE PIVOT RULE IS THE DENSE FACTOR'S: a pivot below `mjMINVAL` (1e-15) is
floored to it and the factor reports itself rank-deficient, as
`mju_cholFactor` with `mindiag = mjMINVAL` does for MuJoCo's Newton solver.
With the order changed, WHICH pivot is floored on a singular matrix can
differ from the dense factor's; on a positive definite one the two agree to
rounding.

Gate: `tests/physics3d/test_sparse_chol.mojo`.
"""

from std.math import sqrt

comptime SPARSE_CHOL_MINDIAG: Float64 = 1e-15
"""`mjMINVAL`, the pivot floor of MuJoCo's Newton factor."""


def _insert_sorted(mut v: List[Int], x: Int) -> Bool:
    """Insert `x` into the ascending list `v` unless present; True if
    inserted."""
    var lo = 0
    var hi = len(v)
    while lo < hi:
        var mid = (lo + hi) // 2
        if v[mid] < x:
            lo = mid + 1
        else:
            hi = mid
    if lo < len(v) and v[lo] == x:
        return False
    v.append(0)
    var i = len(v) - 1
    while i > lo:
        v[i] = v[i - 1]
        i -= 1
    v[lo] = x
    return True


def _merge_sorted(a: List[Int], b: List[Int], skip1: Int, skip2: Int) -> List[Int]:
    """The sorted union of two ascending lists, without `skip1`, `skip2`."""
    var out = List[Int](capacity=len(a) + len(b))
    var p = 0
    var q = 0
    while p < len(a) or q < len(b):
        var x: Int
        if q >= len(b) or (p < len(a) and a[p] < b[q]):
            x = a[p]
            p += 1
        elif p >= len(a) or b[q] < a[p]:
            x = b[q]
            q += 1
        else:
            x = a[p]
            p += 1
            q += 1
        if x != skip1 and x != skip2:
            out.append(x)
    return out^


def minimum_degree_order(n: Int, pattern: List[List[Int]]) raises -> List[Int]:
    """The elimination order: `order[k]` is the original index of the k-th
    pivot. `pattern[i]` lists the columns `j != i` with `A[i, j] != 0` (the
    graph is made symmetric here).

    SUPERVARIABLES FIRST: dofs whose closed neighbourhoods are identical
    (the three dofs of a flex node, coupled by every row that touches the
    node) are one vertex of weight 3, eliminated together, consecutively.
    That divides the graph by three and makes the columns of a node one
    block of `L` with one pattern. The degree of a vertex is the summed
    weight of its neighbours; ties go to the lowest index."""
    var adj = List[List[Int]]()
    for i in range(n):
        adj.append(List[Int]())
    for i in range(n):
        for j in pattern[i]:
            if j != i and j >= 0 and j < n:
                _ = _insert_sorted(adj[i], j)
                _ = _insert_sorted(adj[j], i)
    # ── supervariables: equal closed neighbourhoods ─────────────────────
    var group = List[Int](length=n, fill=-1)
    var members = List[List[Int]]()
    var by_hash = Dict[Int, List[Int]]()
    for i in range(n):
        var closed = adj[i].copy()
        _ = _insert_sorted(closed, i)
        var h = len(closed)
        for x in closed:
            h = (h * 1000003 + x + 1) % 2305843009213693951
        var found = -1
        if h in by_hash:
            for g in by_hash[h]:
                var r = members[g][0]
                var other = adj[r].copy()
                _ = _insert_sorted(other, r)
                if len(other) == len(closed):
                    var same = True
                    for t in range(len(closed)):
                        if other[t] != closed[t]:
                            same = False
                            break
                    if same:
                        found = g
                        break
        if found < 0:
            found = len(members)
            members.append(List[Int]())
            if h in by_hash:
                by_hash[h].append(found)
            else:
                by_hash[h] = [found]
        members[found].append(i)
        group[i] = found
    var ng = len(members)
    var w = List[Int](length=ng, fill=0)
    var gadj = List[List[Int]]()
    for g in range(ng):
        w[g] = len(members[g])
        gadj.append(List[Int]())
    for i in range(n):
        for j in adj[i]:
            if group[j] != group[i]:
                _ = _insert_sorted(gadj[group[i]], group[j])
    # ── minimum degree on the quotient graph ────────────────────────────
    var done = List[Bool](length=ng, fill=False)
    var order = List[Int](capacity=n)
    for _k in range(ng):
        var best = -1
        var bdeg = n + 1
        for g in range(ng):
            if not done[g]:
                var deg = 0
                for x in gadj[g]:
                    deg += w[x]
                if deg < bdeg:
                    bdeg = deg
                    best = g
        done[best] = True
        for i in members[best]:
            order.append(i)
        # the neighbours of `best` become a clique; `best` leaves the graph
        var nb = gadj[best].copy()
        for a in nb:
            gadj[a] = _merge_sorted(gadj[a], nb, best, a)
        gadj[best].clear()
    return order^


comptime _SW = 8


@always_inline
def _axpy[
    YO: MutOrigin, XO: MutOrigin, //
](
    y: Pointer[Float64, YO],
    x: Pointer[Float64, XO],
    a: Float64,
    n: Int,
):
    """`y[i] += x[i] * a` for `i < n`, SIMD (the same products and sums,
    element by element, as the scalar loop it replaces)."""
    var i = 0
    while i + _SW <= n:
        y.unsafe_store(i, y.unsafe_load[width=_SW](i) + x.unsafe_load[width=_SW](i) * a)
        i += _SW
    while i < n:
        y[unsafe_offset=i] += x[unsafe_offset=i] * a
        i += 1



@always_inline
def _syrk4[
    TO: MutOrigin, XO: MutOrigin, //
](
    t: Pointer[Float64, TO],
    x: Pointer[Float64, XO],
    o: Int,
    md: Int,
    wd: Int,
    len0: Int,
    nb: Int,
):
    """`t[q*len0 + i] = sum_c x[o + c*md + i] * x[o + c*md + q]` for
    `q < nb <= 4`, `i < len0`: four columns of a descendant's update at
    once, a block of rows in registers across all its columns (each column
    of `x` loaded once for the four). The sum runs over `c` in order, as
    the one-column loop's did. Rows `i < q` of column `q` are computed and
    not used (the caller scatters from row `q`)."""
    var i0 = 0
    while i0 + _SW <= len0:
        var a0 = SIMD[DType.float64, _SW](0)
        var a1 = SIMD[DType.float64, _SW](0)
        var a2 = SIMD[DType.float64, _SW](0)
        var a3 = SIMD[DType.float64, _SW](0)
        for c in range(wd):
            var cp = o + c * md
            var xv = x.unsafe_load[width=_SW](cp + i0)
            a0 += xv * x[unsafe_offset=cp]
            if nb > 1:
                a1 += xv * x[unsafe_offset=cp + 1]
            if nb > 2:
                a2 += xv * x[unsafe_offset=cp + 2]
            if nb > 3:
                a3 += xv * x[unsafe_offset=cp + 3]
        t.unsafe_store(i0, a0)
        if nb > 1:
            t.unsafe_store(len0 + i0, a1)
        if nb > 2:
            t.unsafe_store(2 * len0 + i0, a2)
        if nb > 3:
            t.unsafe_store(3 * len0 + i0, a3)
        i0 += _SW
    while i0 < len0:
        for q in range(nb):
            var a = 0.0
            for c in range(wd):
                var cp = o + c * md
                a += x[unsafe_offset=cp + i0] * x[unsafe_offset=cp + q]
            t[unsafe_offset=q * len0 + i0] = a
        i0 += 1


@always_inline
def _axpy_in[
    PO: MutOrigin, //
](p: Pointer[Float64, PO], yo: Int, xo: Int, a: Float64, n: Int):
    """`_axpy` within one array: `p[yo + i] += p[xo + i] * a` (the two
    ranges do not overlap)."""
    var i = 0
    while i + _SW <= n:
        p.unsafe_store(yo + i, p.unsafe_load[width=_SW](yo + i) + p.unsafe_load[width=_SW](xo + i) * a)
        i += _SW
    while i < n:
        p[unsafe_offset=yo + i] += p[unsafe_offset=xo + i] * a
        i += 1


struct SparseCholesky(Movable):
    """`P A P' = L L'`, `L` stored by columns (diagonal first in each)."""

    var n: Int
    # order[k] = original index of pivot k; pos[i] = pivot of original i
    var order: List[Int]
    var pos: List[Int]
    var parent: List[Int]
    # C = P A P', upper triangle by columns (row index <= column), sorted
    var Cp: List[Int]
    var Ci: List[Int]
    var Cx: List[Float64]
    # L by columns
    var Lp: List[Int]
    var Li: List[Int]
    var Lx: List[Float64]
    # scratch of the analysis
    var _s: List[Int]
    var _w: List[Int]
    # SUPERNODES: consecutive columns with one pattern (a flex node's three
    # at least). Supernode `s` holds columns `sn_start[s] .. sn_start[s+1]`
    # and the rows `Li[Lp[f] : Lp[f+1]]` of its first column `f`, as a
    # dense block, COLUMN-major: `X[sn_off[s] + c * m + r]` (`m` rows), so
    # that the inner loops of the update and of the solves run down a
    # contiguous column.
    var sn_start: List[Int]
    var sn_of: List[Int]
    var sn_off: List[Int]
    var X: List[Float64]
    # A's lower entries by permuted column: rows and their slots in Cx
    var alow_p: List[Int]
    var alow_i: List[Int]
    var alow_slot: List[Int]
    var rank_ok: Bool
    var analyzed: Bool

    def __init__(out self):
        self.n = 0
        self.order = List[Int]()
        self.pos = List[Int]()
        self.parent = List[Int]()
        self.Cp = List[Int]()
        self.Ci = List[Int]()
        self.Cx = List[Float64]()
        self.Lp = List[Int]()
        self.Li = List[Int]()
        self.Lx = List[Float64]()
        self._s = List[Int]()
        self._w = List[Int]()
        self.sn_start = List[Int]()
        self.sn_of = List[Int]()
        self.sn_off = List[Int]()
        self.X = List[Float64]()
        self.alow_p = List[Int]()
        self.alow_i = List[Int]()
        self.alow_slot = List[Int]()
        self.rank_ok = True
        self.analyzed = False

    def nnz_l(self) -> Int:
        return len(self.Li)

    def supernode_count(self) -> Int:
        return len(self.sn_start) - 1

    def analyze(mut self, n: Int, pattern: List[List[Int]]) raises:
        """Order, elimination tree and the pattern of `L` for a matrix whose
        off-diagonal non-zeros are `pattern[i]` (original indices; the
        diagonal is always present)."""
        self.n = n
        self.order = minimum_degree_order(n, pattern)
        self.pos = List[Int](length=n, fill=0)
        for k in range(n):
            self.pos[self.order[k]] = k
        # the upper pattern of C, by columns
        var cols = List[List[Int]]()
        for _k in range(n):
            cols.append(List[Int]())
        for i in range(n):
            _ = _insert_sorted(cols[self.pos[i]], self.pos[i])
            for j in pattern[i]:
                if j >= 0 and j < n and j != i:
                    var a = self.pos[i]
                    var b = self.pos[j]
                    if a < b:
                        _ = _insert_sorted(cols[b], a)
                    else:
                        _ = _insert_sorted(cols[a], b)
        self.Cp = List[Int](length=n + 1, fill=0)
        self.Ci = List[Int]()
        for k in range(n):
            self.Cp[k] = len(self.Ci)
            for r in cols[k]:
                self.Ci.append(r)
        self.Cp[n] = len(self.Ci)
        self.Cx = List[Float64](length=len(self.Ci), fill=0.0)
        # the elimination tree (`cs_etree`, symmetric)
        self.parent = List[Int](length=n, fill=-1)
        var ancestor = List[Int](length=n, fill=-1)
        for k in range(n):
            for p in range(self.Cp[k], self.Cp[k + 1]):
                var i = self.Ci[p]
                while i != -1 and i < k:
                    var inext = ancestor[i]
                    ancestor[i] = k
                    if inext == -1:
                        self.parent[i] = k
                    i = inext
        # column counts of L: row k of L is the reach of column k in the tree
        var count = List[Int](length=n, fill=1)
        self._s = List[Int](length=n, fill=0)
        self._w = List[Int](length=n, fill=-1)
        for k in range(n):
            var top = self._ereach(k)
            for t in range(top, n):
                count[self._s[t]] += 1
        self.Lp = List[Int](length=n + 1, fill=0)
        for k in range(n):
            self.Lp[k + 1] = self.Lp[k] + count[k]
        # the pattern of L: column j holds j, then the rows k whose reach
        # contains j, ascending (k increases)
        self.Li = List[Int](length=self.Lp[n], fill=0)
        var fillp = List[Int](length=n, fill=0)
        for k in range(n):
            self.Li[self.Lp[k]] = k
            fillp[k] = self.Lp[k] + 1
            self._w[k] = -1
        for k in range(n):
            var top = self._ereach(k)
            for t in range(top, n):
                var j = self._s[t]
                self.Li[fillp[j]] = k
                fillp[j] += 1
        self.Lx = List[Float64]()
        # fundamental supernodes: j joins j-1's when j is j-1's parent and
        # column j-1 is column j plus its own diagonal
        self.sn_start = [0]
        for j in range(1, n):
            if not (self.parent[j - 1] == j and count[j - 1] == count[j] + 1):
                self.sn_start.append(j)
        self.sn_start.append(n)
        var ns = len(self.sn_start) - 1
        self.sn_of = List[Int](length=n, fill=0)
        self.sn_off = List[Int](length=ns + 1, fill=0)
        for s2 in range(ns):
            var f = self.sn_start[s2]
            var w = self.sn_start[s2 + 1] - f
            for c in range(w):
                self.sn_of[f + c] = s2
            self.sn_off[s2 + 1] = self.sn_off[s2] + count[f] * w
        self.X = List[Float64](length=self.sn_off[ns], fill=0.0)
        # A's lower entries by column: C's column i row r <= i is A[i][r]
        var acount = List[Int](length=n + 1, fill=0)
        for i in range(n):
            for p in range(self.Cp[i], self.Cp[i + 1]):
                acount[self.Ci[p] + 1] += 1
        for k in range(n):
            acount[k + 1] += acount[k]
        self.alow_p = acount.copy()
        self.alow_i = List[Int](length=acount[n], fill=0)
        self.alow_slot = List[Int](length=acount[n], fill=0)
        var put = acount.copy()
        for i in range(n):
            for p in range(self.Cp[i], self.Cp[i + 1]):
                var r = self.Ci[p]
                self.alow_i[put[r]] = i
                self.alow_slot[put[r]] = p
                put[r] += 1
        self.analyzed = True

    def _ereach(mut self, k: Int) -> Int:
        """`cs_ereach`: the pattern of row `k` of `L` (columns < k) into
        `_s[top:n]`, in topological order. `_w` marks with `k`."""
        var n = self.n
        var top = n
        self._w[k] = k
        for p in range(self.Cp[k], self.Cp[k + 1]):
            var i = self.Ci[p]
            if i < k:
                var length = 0
                # walk up from i until a node already marked for k
                while self._w[i] != k:
                    self._s[length] = i
                    length += 1
                    self._w[i] = k
                    i = self.parent[i]
                # push the path onto the stack, in order
                while length > 0:
                    length -= 1
                    top -= 1
                    # the stack and the path share `_s`: path at the front,
                    # stack at the back, and the path is never longer than
                    # the room left above it
                    self._s[top] = self._s[length]
        return top

    def begin(mut self):
        """Clear the values of A."""
        for p in range(len(self.Cx)):
            self.Cx[p] = 0.0

    def slot(self, i: Int, j: Int) -> Int:
        """Where `A[i, j]` (original indices) lives in `Cx`, or -1 if it is
        not in the analysed pattern."""
        var a = self.pos[i]
        var b = self.pos[j]
        var r = a
        var c = b
        if a > b:
            r = b
            c = a
        var lo = self.Cp[c]
        var hi = self.Cp[c + 1]
        while lo < hi:
            var mid = (lo + hi) // 2
            if self.Ci[mid] < r:
                lo = mid + 1
            else:
                hi = mid
        if lo < self.Cp[c + 1] and self.Ci[lo] == r:
            return lo
        return -1

    def add(mut self, i: Int, j: Int, v: Float64) raises:
        """`A[i, j] += v` (and its mirror: one entry)."""
        var s = self.slot(i, j)
        if s < 0:
            raise Error("SparseCholesky.add: an entry outside the analysed pattern")
        self.Cx[s] += v

    def factor(mut self) raises -> Bool:
        """Left-looking SUPERNODAL factor, with MuJoCo's pivot floor.
        Returns False when a pivot was floored.

        For each supernode in order: its block takes A's columns, then the
        update of every earlier supernode whose rows reach it (each such
        supernode waits in a list under the supernode of its next row, as
        in CHOLMOD's left-looking form), then a dense factor of its own
        columns."""
        if not self.analyzed:
            raise Error("SparseCholesky.factor before analyze")
        var n = self.n
        var ns = len(self.sn_start) - 1
        self.rank_ok = True
        var head = List[Int](length=ns, fill=-1)
        var nxt = List[Int](length=ns, fill=-1)
        var dptr = List[Int](length=ns, fill=0)
        var relmap = List[Int](length=n, fill=-1)
        var rel = List[Int](length=n, fill=0)
        var tmp = List[Float64](length=4 * n, fill=0.0)
        for s2 in range(ns):
            var f = self.sn_start[s2]
            var w = self.sn_start[s2 + 1] - f
            var r0 = self.Lp[f]
            var m = self.Lp[f + 1] - r0
            var off = self.sn_off[s2]
            for r in range(m):
                relmap[self.Li[r0 + r]] = r
            for t in range(m * w):
                self.X[off + t] = 0.0
            # A's columns
            for c in range(w):
                var k = f + c
                for q in range(self.alow_p[k], self.alow_p[k + 1]):
                    self.X[off + c * m + relmap[self.alow_i[q]]] += self.Cx[self.alow_slot[q]]
            # the updates of the supernodes waiting here
            var d = head[s2]
            head[s2] = -1
            while d != -1:
                var dn = nxt[d]
                var fd = self.sn_start[d]
                var wd = self.sn_start[d + 1] - fd
                var rd0 = self.Lp[fd]
                var md = self.Lp[fd + 1] - rd0
                var offd = self.sn_off[d]
                var p = dptr[d]
                var p2 = p
                while p2 < md and self.Li[rd0 + p2] < f + w:
                    p2 += 1
                # where each of d's rows lands in this block, once
                for i in range(p, md):
                    rel[i - p] = relmap[self.Li[rd0 + i]]
                var xp = self.X.unsafe_ptr()
                var rp = rel.unsafe_ptr()
                var tp = tmp.unsafe_ptr()
                # up to four target columns at a time: tmp[:, q] =
                # L_d[jj:, :] L_d[jj + q, :]' (`_syrk4`), then column q
                # scattered from its own row `jj + q` down
                var jj = p
                while jj < p2:
                    var nb = min(4, p2 - jj)
                    var len0 = md - jj
                    _syrk4(tp, xp, offd + jj, md, wd, len0, nb)
                    for q in range(nb):
                        var tcol = off + (self.Li[rd0 + jj + q] - f) * m
                        var tq = q * len0
                        for i in range(q, len0):
                            xp[tcol + rp[jj - p + i]] -= tp[tq + i]
                    jj += nb
                dptr[d] = p2
                if p2 < md:
                    var t2 = self.sn_of[self.Li[rd0 + p2]]
                    nxt[d] = head[t2]
                    head[t2] = d
                d = dn
            # the dense factor of the supernode's own columns
            var xq = self.X.unsafe_ptr()
            for c in range(w):
                var cc = off + c * m
                for k in range(c):
                    var ck = off + k * m
                    var lck = xq[ck + c]
                    if lck != 0.0:
                        _axpy_in(xq, cc + c, ck + c, -lck, m - c)
                var dv = xq[cc + c]
                if dv < SPARSE_CHOL_MINDIAG:
                    self.rank_ok = False
                    dv = SPARSE_CHOL_MINDIAG
                var lcc = sqrt(dv)
                xq[cc + c] = lcc
                var inv = 1.0 / lcc
                for r in range(c + 1, m):
                    xq[cc + r] *= inv
            for r in range(m):
                relmap[self.Li[r0 + r]] = -1
            if m > w:
                var t2 = self.sn_of[self.Li[r0 + w]]
                dptr[s2] = w
                nxt[s2] = head[t2]
                head[t2] = s2
        return self.rank_ok

    def solve(self, b: List[Float64], mut x: List[Float64]):
        """`x = A^-1 b` (original indices).

        Through raw pointers: the operations and their order are the
        indexed form's, without a bounds check per term (178 us a solve
        on D0's 681 dofs, 38.8k entries of `L`, before)."""
        var n = self.n
        var ns = len(self.sn_start) - 1
        var y = List[Float64](length=n, fill=0.0)
        var yp = y.unsafe_ptr()
        var bp = b.unsafe_ptr()
        var odp = self.order.unsafe_ptr()
        var lx = self.X.unsafe_ptr()
        var lip = self.Li.unsafe_ptr()
        var lpp = self.Lp.unsafe_ptr()
        var ssp = self.sn_start.unsafe_ptr()
        var sop = self.sn_off.unsafe_ptr()
        for k in range(n):
            yp[unsafe_offset=k] = bp[unsafe_offset=odp[unsafe_offset=k]]
        # L y = b
        for s2 in range(ns):
            var f = ssp[unsafe_offset=s2]
            var w = ssp[unsafe_offset=s2 + 1] - f
            var r0 = lpp[unsafe_offset=f]
            var m = lpp[unsafe_offset=f + 1] - r0
            var off = sop[unsafe_offset=s2]
            for c in range(w):
                var col = off + c * m
                var yc = yp[unsafe_offset=f + c] / lx[unsafe_offset=col + c]
                yp[unsafe_offset=f + c] = yc
                for r in range(c + 1, m):
                    var ri = lip[unsafe_offset=r0 + r]
                    yp[unsafe_offset=ri] = yp[unsafe_offset=ri] - lx[unsafe_offset=col + r] * yc
        # L' x = y
        for ss in range(ns):
            var s2 = ns - 1 - ss
            var f = ssp[unsafe_offset=s2]
            var w = ssp[unsafe_offset=s2 + 1] - f
            var r0 = lpp[unsafe_offset=f]
            var m = lpp[unsafe_offset=f + 1] - r0
            var off = sop[unsafe_offset=s2]
            for cc in range(w):
                var c = w - 1 - cc
                var col = off + c * m
                var t = yp[unsafe_offset=f + c]
                for r in range(c + 1, m):
                    t = t - lx[unsafe_offset=col + r] * yp[unsafe_offset=lip[unsafe_offset=r0 + r]]
                yp[unsafe_offset=f + c] = t / lx[unsafe_offset=col + c]
        x.clear()
        x.resize(n, 0.0)
        var xp = x.unsafe_ptr()
        for k in range(n):
            xp[unsafe_offset=odp[unsafe_offset=k]] = yp[unsafe_offset=k]
        _ = y^
