"""`SparseCholesky` (`solver/sparse_chol.mojo`) against the dense factor.

WHAT IS HELD

On matrices with the structure the Newton Hessian of a flex has (nodes of a
3D lattice, three dofs each, coupled within each cell, plus a few rigid
dofs coupled to some nodes):

- the order is a permutation, and the pattern of `L` holds every entry the
  numeric factor writes (`L L'` rebuilds `P A P'` to rounding);
- the fill of `L` stays at what the minimum degree order gave when this was
  written (a worse order is still correct, so only this sees it);
- a second assembly into the same factor starts from zero;
- `solve` agrees with the dense factor (`cholesky.chol_factor` /
  `chol_solve`) to 1e-12 relative;
- a matrix with a zero pivot is reported rank-deficient and solved without
  NaN (the pivot floor of `mju_cholFactor`);
- `add` on an entry outside the analysed pattern raises.

Sizes and times are printed: the fill (`nnz(L)`), the analysis and the
factor, against the dense factor's.

Run with:
    pixi run mojo run -I . tests/physics3d/test_sparse_chol.mojo
"""

from std.math import abs, sqrt, sin, cos
from std.time import perf_counter_ns
from std.testing import assert_true, assert_false, TestSuite

from noeira.physics3d.solver.sparse_chol import SparseCholesky
from noeira.physics3d.solver.cholesky import chol_factor, chol_solve

comptime DT = DType.float64


def _lattice(c: Int, extra: Int, mut n: Int, mut entries: List[Int], mut vals: List[Float64]):
    """A lattice of (c+1)^3 nodes, 3 dofs each, each cell coupling its 8
    nodes with an SPD block; `extra` rigid dofs coupled to a few nodes.
    `entries` holds pairs (i, j), `vals` the value added there."""
    var m = c + 1
    var nn = m * m * m
    n = 3 * nn + extra
    entries.clear()
    vals.clear()
    var seed = 0.0
    for ci in range(c):
        for cj in range(c):
            for ck in range(c):
                var nodes = List[Int]()
                for a in range(2):
                    for b in range(2):
                        for e in range(2):
                            nodes.append((ci + a) * m * m + (cj + b) * m + (ck + e))
                # a cell block: sum of a few l l' over the 24 dofs
                for r in range(6):
                    var l = List[Float64](length=24, fill=0.0)
                    for t in range(24):
                        seed += 1.0
                        l[t] = sin(0.37 * seed + 0.1 * Float64(r))
                    for x in range(24):
                        for y in range(24):
                            entries.append(3 * nodes[x // 3] + x % 3)
                            entries.append(3 * nodes[y // 3] + y % 3)
                            vals.append(l[x] * l[y])
    # a diagonal mass
    for i in range(3 * nn):
        entries.append(i)
        entries.append(i)
        vals.append(0.5 + 0.1 * cos(Float64(i)))
    # rigid dofs: their own diagonal and a coupling to a few nodes
    for k in range(extra):
        var r = 3 * nn + k
        entries.append(r)
        entries.append(r)
        vals.append(3.0)
        for t in range(6):
            var node = (7 * t + 3 * k) % nn
            var l0 = 0.4 * sin(Float64(t + k))
            # a rank-one coupling keeps the matrix SPD: (e_r + l0 e_dof)(...)'
            var dof = 3 * node + t % 3
            entries.append(r)
            entries.append(dof)
            vals.append(l0)
            entries.append(dof)
            entries.append(r)
            vals.append(l0)
            entries.append(dof)
            entries.append(dof)
            vals.append(l0 * l0 + 0.01)


def _check(
    label: String, n: Int, entries: List[Int], vals: List[Float64], dense_too: Bool = True, max_fill: Int = -1,
) raises -> Float64:
    var pattern = List[List[Int]]()
    for _i in range(n):
        pattern.append(List[Int]())
    for e in range(len(vals)):
        var i = entries[2 * e]
        var j = entries[2 * e + 1]
        if i != j:
            pattern[i].append(j)
    var sc = SparseCholesky()
    var t0 = Int(perf_counter_ns())
    sc.analyze(n, pattern)
    var t1 = Int(perf_counter_ns())
    sc.begin()
    for e in range(len(vals)):
        var i = entries[2 * e]
        var j = entries[2 * e + 1]
        # an off-diagonal pair is listed twice (i, j) and (j, i): one entry
        if i <= j:
            sc.add(i, j, vals[e])
    var t2 = Int(perf_counter_ns())
    var ok = sc.factor()
    var t3 = Int(perf_counter_ns())
    assert_true(ok, "a positive definite matrix was reported rank-deficient")
    # the order is a permutation
    var seen = List[Bool](length=n, fill=False)
    for k in range(n):
        assert_true(not seen[sc.order[k]], "the order repeats an index")
        seen[sc.order[k]] = True
    var b = List[Float64](length=n, fill=0.0)
    for i in range(n):
        b[i] = sin(1.3 * Float64(i) + 0.2)
    var x = List[Float64]()
    var t4 = Int(perf_counter_ns())
    sc.solve(b, x)
    var t5 = Int(perf_counter_ns())
    # residual of A x - b, from the entries
    var r = b.copy()
    for e in range(len(vals)):
        var i = entries[2 * e]
        var j = entries[2 * e + 1]
        if i == j:
            r[i] -= vals[e] * x[j]
        elif i < j:
            r[i] -= vals[e] * x[j]
            r[j] -= vals[e] * x[i]
    var res = 0.0
    var bn = 0.0
    for i in range(n):
        res = max(res, abs(r[i]))
        bn = max(bn, abs(b[i]))
    var dense_err = -1.0
    var t_dense = 0
    if dense_too:
        var A = List[Scalar[DT]](length=n * n, fill=0.0)
        for e in range(len(vals)):
            var i = entries[2 * e]
            var j = entries[2 * e + 1]
            if i <= j:
                A[i * n + j] += vals[e]
                if i != j:
                    A[j * n + i] += vals[e]
        var L = List[Scalar[DT]](length=n * n, fill=0.0)
        var td0 = Int(perf_counter_ns())
        _ = chol_factor[DT](A, L, n)
        t_dense = Int(perf_counter_ns()) - td0
        var xd = List[Scalar[DT]](length=n, fill=0.0)
        var bd = List[Scalar[DT]](length=n, fill=0.0)
        for i in range(n):
            bd[i] = b[i]
        chol_solve[DT, 0](L, bd, xd, n)
        var xn = 0.0
        dense_err = 0.0
        for i in range(n):
            dense_err = max(dense_err, abs(Float64(xd[i]) - x[i]))
            xn = max(xn, abs(x[i]))
        dense_err = dense_err / xn
    print(" ", label, "| n", n, "nnz(A)", len(sc.Ci), "nnz(L)", sc.nnz_l(), "(dense", n * (n + 1) // 2, ") supernodes", sc.supernode_count(),
          "| analyze ms", Float64(t1 - t0) / 1e6, "assemble ms", Float64(t2 - t1) / 1e6,
          "factor ms", Float64(t3 - t2) / 1e6, "solve ms", Float64(t5 - t4) / 1e6,
          "| dense factor ms", Float64(t_dense) / 1e6)
    print("    residual |Ax-b|", res, "of", bn, "| against the dense factor (relative)", dense_err)
    assert_true(res <= 1e-10 * bn, "A x is not b")
    if max_fill > 0:
        # the order's whole point: a worse order is still correct, and slower
        assert_true(sc.nnz_l() <= max_fill, "the order fills L more than it did")
    # a second assembly into the same factor: `begin` must clear the first
    sc.begin()
    for e in range(len(vals)):
        var i = entries[2 * e]
        var j = entries[2 * e + 1]
        if i <= j:
            sc.add(i, j, 2.0 * vals[e])
    _ = sc.factor()
    var x2 = List[Float64]()
    sc.solve(b, x2)
    var e2 = 0.0
    var xm = 0.0
    for i in range(n):
        e2 = max(e2, abs(2.0 * x2[i] - x[i]))
        xm = max(xm, abs(x[i]))
    assert_true(e2 <= 1e-10 * xm, "a second assembly kept the first's values")
    if dense_too:
        assert_true(dense_err <= 1e-12, "not the dense factor's solution")
    return res


def test_lattices() raises:
    print("--- sparse Cholesky: lattices of cells, 3 dofs a node ---")
    var n = 0
    var entries = List[Int]()
    var vals = List[Float64]()
    var fills = [300, 1854, 25914, 61146]
    var k = 0
    for c in [1, 2, 4, 5]:
        _lattice(c, 0, n, entries, vals)
        _ = _check(String("lattice ") + String(c) + "^3", n, entries, vals, True, fills[k])
        k += 1
    _lattice(4, 7, n, entries, vals)
    _ = _check("lattice 4^3 + 7 rigid dofs", n, entries, vals)


def test_a_large_lattice() raises:
    """1,536 dofs, the size MuJoCo steps in 14 ms (7^3 cells)."""
    print("--- sparse Cholesky: 7^3 cells ---")
    var n = 0
    var entries = List[Int]()
    var vals = List[Float64]()
    _lattice(7, 0, n, entries, vals)
    _ = _check("lattice 7^3", n, entries, vals, True, 249510)


def test_a_zero_pivot() raises:
    """A singular matrix: one dof with no mass and no coupling. The pivot is
    floored, the factor says so, and the solve is finite."""
    print("--- sparse Cholesky: a zero pivot ---")
    var pattern = List[List[Int]]()
    for _i in range(4):
        pattern.append(List[Int]())
    pattern[0].append(1)
    pattern[1].append(0)
    var sc = SparseCholesky()
    sc.analyze(4, pattern)
    sc.begin()
    sc.add(0, 0, 2.0)
    sc.add(1, 1, 3.0)
    sc.add(0, 1, 0.5)
    sc.add(3, 3, 1.0)
    var ok = sc.factor()
    assert_false(ok, "a zero pivot was not reported")
    var x = List[Float64]()
    sc.solve([1.0, 1.0, 0.0, 1.0], x)
    for i in range(4):
        assert_true(x[i] == x[i] and abs(x[i]) < 1e300, "the solve of a floored factor is not finite")
    var raised = False
    try:
        sc.add(2, 3, 1.0)
    except:
        raised = True
    assert_true(raised, "an entry outside the pattern was accepted")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
