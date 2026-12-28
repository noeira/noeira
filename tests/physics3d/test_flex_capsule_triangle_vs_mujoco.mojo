"""A capsule against the triangles of a 2D flex, vs MuJoCo 4.1.0 (host).

1,400 patches of one to four triangles, folded at random (one of six flat, the
capsule level over it: every tie at once), and a capsule about them, through
them, lying on them, along an edge or across one, or sunk with an end just past
a border. `capsule_triangle` on each
triangle, with its neighbours from `FlexShell`'s own table, against the
contacts MuJoCo's whole collision pass gives: the same number on each
triangle, and each one's distance, position and normal.

Until 4.0.1 MuJoCo, and we with it, looked at the capsule's two ends and the
triangle's three vertices only: a capsule fell through a cloth between its
vertices. The numbers are 4.1.0's, from `tests/fixtures/physics3d/` when
another release is installed (`capsule_triangle_ref.py` says why 4.2's are
others).

MEASURED (28 Dec 2026), 5,924 contacts, no patch with another set of them in
either precision; the worst distance, position and normal:

    float64   1.9e-17  2.7e-15  9.0e-13
    float32   7.6e-9   1.2e-6   4.0e-4

Seven errors planted in the routine (the neighbour's side, the border, the 5 %
the normal is preferred by, the flat case, the edges, the vertices) are caught.

Run with:
    pixi run mojo run -I . tests/physics3d/test_flex_capsule_triangle_vs_mujoco.mojo
"""

from std.math import abs
from std.python import Python, PythonObject
from std.testing import assert_true, TestSuite

from noeira.physics3d.flex.collide import FlexContact
from noeira.physics3d.flex.shell import _neighbours
from noeira.physics3d.flex.tri import capsule_triangle

comptime R = 0.008
comptime HALF = 0.03
comptime RT = 0.002
comptime MARGIN = 0.001


def _rows() raises -> List[Float64]:
    var sys = Python.import_module("sys")
    sys.path.insert(0, "tests/physics3d")
    var out = List[Float64]()
    for v in Python.import_module("capsule_triangle_ref").reference():
        out.append(Float64(py=v))
    return out^


def _case[DT: DType](rows: List[Float64], tol: Float64, may_differ: Int) raises:
    """`may_differ`: how many patches may have another set of contacts, float32
    being on the other side of a threshold."""
    comptime S = Scalar[DT]
    comptime V = Array[S, 3]
    var tri: List[Int] = [0, 1, 2, 2, 1, 3, 0, 2, 4, 1, 0, 5]
    var at = 0
    var cases = 0
    var contacts = 0
    var by_kind = List[Int](length=7, fill=0)
    var on_many = 0
    var inside = 0
    var apart = 0
    var first = -1
    var worst = [0.0, 0.0, 0.0]
    while at < len(rows):
        var elem = List[Int]()
        var ids = List[Int]()
        for t in range(4):
            if rows[at + t] > 0.5:
                ids.append(t)
                for k in range(3):
                    elem.append(tri[3 * t + k])
        var x = at + 4
        var pos = V(fill=0)
        var mat = Array[S, 9](fill=0)
        for r in range(3):
            pos[r] = S(rows[at + 22 + r])
            mat[3 * r + 2] = S(rows[at + 25 + r])
        var n = Int(rows[at + 28])
        var c = at + 29
        at = c + 8 * n
        var nbr = _neighbours(elem, 6)
        var bad = False
        var most = 0
        for t in range(len(ids)):
            var tv = Array[V, 3](fill=V(fill=0))
            var has = Array[Bool, 3](fill=False)
            var nb = Array[S, 9](fill=0)
            for i in range(3):
                var v = nbr[3 * t + i]
                has[i] = v >= 0
                for r in range(3):
                    tv[i][r] = S(rows[x + 3 * elem[3 * t + i] + r])
                    if v >= 0:
                        nb[3 * i + r] = S(rows[x + 3 * v + r])
            var got = List[FlexContact[DT]]()
            var m = capsule_triangle[DT](
                t, S(MARGIN), pos, mat, S(R), S(HALF), tv[0], tv[1], tv[2],
                S(RT), has, nb, got,
            )
            # MuJoCo's of this triangle, in its order
            var want = List[Int]()
            for i in range(n):
                if Int(rows[c + 8 * i]) == ids[t]:
                    want.append(c + 8 * i)
            most = max(most, len(want))
            if m != len(want) or m != len(got):
                bad = True
                continue
            for i in range(m):
                var w = want[i]
                if rows[w + 1] < -(R + RT):
                    inside += 1
                ref g = got[i]
                var e = [0.0, 0.0, 0.0]
                e[0] = abs(Float64(g.dist) - rows[w + 1])
                e[1] = max(
                    abs(Float64(g.px) - rows[w + 2]),
                    max(abs(Float64(g.py) - rows[w + 3]),
                        abs(Float64(g.pz) - rows[w + 4])),
                )
                e[2] = max(
                    abs(Float64(g.nx) - rows[w + 5]),
                    max(abs(Float64(g.ny) - rows[w + 6]),
                        abs(Float64(g.nz) - rows[w + 7])),
                )
                if max(e[0], max(e[1], e[2] * 1e-2)) > tol:
                    bad = True
                else:
                    for j in range(3):
                        worst[j] = max(worst[j], e[j])
        contacts += n
        by_kind[cases % 6 if cases < 1200 else 6] += n
        on_many += 1 if most > 2 else 0
        if bad:
            apart += 1
            if first < 0:
                first = cases
        cases += 1
    print("  ", cases, "patches,", contacts, "contacts; by kind", by_kind[0],
          by_kind[1], by_kind[2], by_kind[3], by_kind[4], by_kind[5], by_kind[6],
          "; the axis past the surface in", inside,
          "; over two on one triangle in", on_many)
    print("     patches with other contacts:", apart, "first", first,
          "| worst of the rest: dist", worst[0], "pos", worst[1], "normal",
          worst[2])
    assert_true(cases == 1400 and inside > 200 and on_many > 100,
                "the cases do not reach the branches")
    for k in by_kind:
        assert_true(k > 200, "a kind of case with hardly a contact")
    assert_true(apart <= may_differ, "contacts that are not MuJoCo's")


def test_capsule_triangle() raises:
    var rows = _rows()
    print("--- float64")
    _case[DType.float64](rows, 1e-11, 0)
    print("--- float32")
    _case[DType.float32](rows, 1e-5, 6)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
