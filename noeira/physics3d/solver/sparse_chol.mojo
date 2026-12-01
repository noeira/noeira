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


def minimum_degree_order(n: Int, pattern: List[List[Int]]) -> List[Int]:
    """The elimination order: `order[k]` is the original index of the k-th
    pivot. `pattern[i]` lists the columns `j != i` with `A[i, j] != 0` (the
    graph is made symmetric here). Ties go to the lowest index."""
    var adj = List[List[Int]]()
    for i in range(n):
        adj.append(List[Int]())
    for i in range(n):
        for j in pattern[i]:
            if j != i and j >= 0 and j < n:
                _ = _insert_sorted(adj[i], j)
                _ = _insert_sorted(adj[j], i)
    var done = List[Bool](length=n, fill=False)
    var order = List[Int](capacity=n)
    for _k in range(n):
        var best = -1
        var bdeg = n + 1
        for i in range(n):
            if not done[i] and len(adj[i]) < bdeg:
                bdeg = len(adj[i])
                best = i
        done[best] = True
        order.append(best)
        # the neighbours of `best` become a clique; `best` leaves the graph.
        # Each neighbour's list becomes the sorted union of its own (less
        # `best`) and the others: one merge of two sorted lists, `deg` long.
        var nb = adj[best].copy()
        for a in nb:
            var old = adj[a].copy()
            var merged = List[Int](capacity=len(old) + len(nb))
            var p = 0
            var q = 0
            while p < len(old) or q < len(nb):
                var x: Int
                if q >= len(nb) or (p < len(old) and old[p] < nb[q]):
                    x = old[p]
                    p += 1
                elif p >= len(old) or nb[q] < old[p]:
                    x = nb[q]
                    q += 1
                else:
                    x = old[p]
                    p += 1
                    q += 1
                if x != best and x != a:
                    merged.append(x)
            adj[a] = merged^
        adj[best].clear()
    return order^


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
    # scratch of the numeric factor
    var _x: List[Float64]
    var _s: List[Int]
    var _w: List[Int]
    var _c: List[Int]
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
        self._x = List[Float64]()
        self._s = List[Int]()
        self._w = List[Int]()
        self._c = List[Int]()
        self.rank_ok = True
        self.analyzed = False

    def nnz_l(self) -> Int:
        return len(self.Li)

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
        self.Li = List[Int](length=self.Lp[n], fill=0)
        self.Lx = List[Float64](length=self.Lp[n], fill=0.0)
        self._x = List[Float64](length=n, fill=0.0)
        self._c = List[Int](length=n, fill=0)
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
        """`cs_chol`, up-looking, with MuJoCo's pivot floor. Returns False
        when a pivot was floored."""
        if not self.analyzed:
            raise Error("SparseCholesky.factor before analyze")
        var n = self.n
        self.rank_ok = True
        for k in range(n):
            self._c[k] = self.Lp[k]
            self._w[k] = -1
        for k in range(n):
            var top = self._ereach(k)
            self._x[k] = 0.0
            for p in range(self.Cp[k], self.Cp[k + 1]):
                var i = self.Ci[p]
                if i <= k:
                    self._x[i] = self.Cx[p]
            var d = self._x[k]
            self._x[k] = 0.0
            for t in range(top, n):
                var i = self._s[t]
                var lki = self._x[i] / self.Lx[self.Lp[i]]
                self._x[i] = 0.0
                for p in range(self.Lp[i] + 1, self._c[i]):
                    self._x[self.Li[p]] -= self.Lx[p] * lki
                d -= lki * lki
                var q = self._c[i]
                self._c[i] += 1
                self.Li[q] = k
                self.Lx[q] = lki
            if d < SPARSE_CHOL_MINDIAG:
                self.rank_ok = False
                d = SPARSE_CHOL_MINDIAG
            var q = self._c[k]
            self._c[k] += 1
            self.Li[q] = k
            self.Lx[q] = sqrt(d)
        return self.rank_ok

    def solve(self, b: List[Float64], mut x: List[Float64]):
        """`x = A^-1 b` (original indices)."""
        var n = self.n
        var y = List[Float64](length=n, fill=0.0)
        for k in range(n):
            y[k] = b[self.order[k]]
        # L y = b
        for j in range(n):
            y[j] = y[j] / self.Lx[self.Lp[j]]
            for p in range(self.Lp[j] + 1, self.Lp[j + 1]):
                y[self.Li[p]] -= self.Lx[p] * y[j]
        # L' x = y
        for jj in range(n):
            var j = n - 1 - jj
            var s = y[j]
            for p in range(self.Lp[j] + 1, self.Lp[j + 1]):
                s -= self.Lx[p] * y[self.Li[p]]
            y[j] = s / self.Lx[self.Lp[j]]
        x.clear()
        x.resize(n, 0.0)
        for k in range(n):
            x[self.order[k]] = y[k]
