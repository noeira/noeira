"""A box, a capsule and a triangle against one triangle of a 2D flex, and a
box against a tetrahedron of a 3D one, vs MuJoCo 4.2.0.

`box_triangle` and `capsule_triangle` (`flex/tri.mojo`) and
`triangle_triangle_contact` (`flex/tritri.mojo`) against what `boxTriangle`,
`capsuleTriangle` and `triangleTriangle` answer, call for call: the same contacts in
the same order, and each one's distance, position and normal. MuJoCo's numbers
are from its own source file, compiled apart (`flex_colliders_ref.py`): since
4.2 a collision pass merges the contacts of neighbouring triangles, and no
longer shows what one gives.

Eight kinds of case each: about the triangle, through it, lying on it, a corner
or an edge in it, along or across a border, sunk with an end just past one, and
level on a flat triangle, every tie at once. Each edge has a neighbour or not.
For two triangles: about each other, through each other, one on the other,
beside each other in a plane, edge over edge, two of one grid, a needle (which
MuJoCo may leave to its convex routine), and sizes far from a metre. For a
tetrahedron (`box_tetrahedron`, `flex/boxtet.mojo`): about the box, a vertex,
an edge or a face of it at a face of the box, the box's corner, edge or face at
one of its, edge over edge, nearly flat, and level with the axes.

Run with:
    pixi run mojo run -I . tests/physics3d/test_flex_triangle_colliders_vs_mujoco42.mojo
"""

from std.math import abs
from std.python import Python
from std.testing import assert_true, TestSuite

from noeira.physics3d.flex.boxtet import box_tetrahedron
from noeira.physics3d.flex.collide import FlexContact
from noeira.physics3d.flex.dedup import dedup_flex_contacts
from noeira.physics3d.flex.tri import box_triangle, capsule_triangle, CONTACT_REC
from noeira.physics3d.flex.tritri import triangle_triangle_contact

comptime RT = 0.002
comptime MARGIN = 0.001


def _rows(name: String) raises -> List[Float64]:
    var sys = Python.import_module("sys")
    sys.path.insert(0, "tests/physics3d")
    var out = List[Float64]()
    for v in Python.import_module("flex_colliders_ref").reference(name):
        out.append(Float64(py=v))
    return out^


def _case[DT: DType, BOX: Bool](rows: List[Float64], tol: Float64, may_differ: Int) raises:
    """`may_differ`: how many cases may have another set of contacts, float32
    being on the other side of a threshold."""
    comptime S = Scalar[DT]
    comptime V = Array[S, 3]
    var nin = Int(rows[0])
    var at = 1
    var cases = 0
    var contacts = 0
    var apart = 0
    var ties = 0
    var inside = 0
    var first = -1
    var by_kind = List[Int](length=8, fill=0)
    var off_kind = List[Int](length=8, fill=0)
    var worst = [0.0, 0.0, 0.0]
    while at < len(rows):
        var loose = rows[at] > 0.5
        var x = at + 1
        var n = Int(rows[x + nin])
        var c = x + nin + 1
        at = c + 7 * n
        var pos = V(fill=0)
        var size = V(fill=0)
        var mat = Array[S, 9](fill=0)
        var tv = Array[V, 3](fill=V(fill=0))
        var nbr = Array[S, 9](fill=0)
        var has = Array[Bool, 3](fill=False)
        for r in range(3):
            pos[r] = S(rows[x + r])
            size[r] = S(rows[x + 12 + r])
            has[r] = rows[x + 33 + r] > 0.5
            for k in range(3):
                tv[r][k] = S(rows[x + 15 + 3 * r + k])
        for r in range(9):
            mat[r] = S(rows[x + 3 + r])
            nbr[r] = S(rows[x + 24 + r])
        var got = List[FlexContact[DT]]()
        comptime if BOX:
            _ = box_triangle[DT](
                0, S(MARGIN), pos, mat, size, tv[0], tv[1], tv[2], S(RT), has,
                nbr, got,
            )
        else:
            var active = Array[Bool, 3](fill=False)
            var own = Array[Bool, 3](fill=False)
            for r in range(3):
                active[r] = rows[x + 36 + r] > 0.5
                own[r] = rows[x + 39 + r] > 0.5
            _ = capsule_triangle[DT](
                0, S(MARGIN), pos, mat, size[0], size[1], tv[0], tv[1], tv[2],
                S(RT), has, nbr, active, own, got,
            )
        var bad = len(got) != n
        for i in range(0 if bad else n):
            var w = c + 7 * i
            ref g = got[i]
            var e = [0.0, 0.0, 0.0]
            e[0] = abs(Float64(g.dist) - rows[w])
            e[1] = max(
                abs(Float64(g.px) - rows[w + 1]),
                max(abs(Float64(g.py) - rows[w + 2]),
                    abs(Float64(g.pz) - rows[w + 3])),
            )
            e[2] = max(
                abs(Float64(g.nx) - rows[w + 4]),
                max(abs(Float64(g.ny) - rows[w + 5]),
                    abs(Float64(g.nz) - rows[w + 6])),
            )
            if max(e[0], max(e[1], e[2] * 1e-2)) > tol:
                bad = True
            else:
                for j in range(3):
                    worst[j] = max(worst[j], e[j])
            if rows[w] < -RT - (0.0 if BOX else rows[x + 12]):
                inside += 1
        contacts += n
        by_kind[cases % 8] += n
        if loose:
            ties += 1
        elif bad:
            apart += 1
            off_kind[cases % 8] += 1
            if first < 0:
                first = cases
                print("     case", cases, "ours", len(got), "MuJoCo", n)
                for i in range(len(got)):
                    ref g = got[i]
                    print("       ours  ", g.dist, g.px, g.py, g.pz, g.nx, g.ny, g.nz)
                for i in range(n):
                    var w = c + 7 * i
                    print("       MuJoCo", rows[w], rows[w + 1], rows[w + 2],
                          rows[w + 3], rows[w + 4], rows[w + 5], rows[w + 6])
        cases += 1
    var kinds = String()
    var offs = String()
    for k in range(8):
        kinds += " " + String(by_kind[k])
        offs += " " + String(off_kind[k])
    print("  ", cases, "cases,", contacts, "contacts; by kind", kinds,
          "; the cores overlap in", inside, "; MuJoCo's own ties", ties)
    print("     other contacts:", apart, "by kind", offs,
          "| worst of the rest: dist", worst[0], "pos", worst[1], "normal", worst[2])
    assert_true(cases >= 1000 and inside * 8 > contacts, "the cases do not reach the branches")
    for k in by_kind:
        assert_true(k > 100, "a kind of case with hardly a contact")
    assert_true(ties * 100 <= cases, "too many cases left out as ties")
    assert_true(apart <= may_differ, "contacts that are not MuJoCo's")


def test_box_triangle() raises:
    var rows = _rows("box")
    print("--- box, float64")
    _case[DType.float64, True](rows, 1e-11, 0)
    print("--- box, float32")
    _case[DType.float32, True](rows, 1e-5, 6)


def test_capsule_triangle() raises:
    var rows = _rows("capsule")
    print("--- capsule, float64")
    _case[DType.float64, False](rows, 1e-11, 0)
    print("--- capsule, float32")
    _case[DType.float32, False](rows, 1e-5, 6)


def _triangles[DT: DType](rows: List[Float64], tol: Float64, may_differ: Int) raises:
    """`tol` is relative to the triangles' size. `may_differ`: how many may be
    as deep but at another point, nearly parallel triangles choosing between
    their corners on a float32 rounding."""
    comptime S = Scalar[DT]
    comptime V = Array[S, 3]
    var nin = Int(rows[0])
    var at = 1
    var cases = 0
    var ties = 0
    var tie_off = 0
    var given_up = 0
    var elsewhere = 0
    var apart = 0
    var count = [0, 0, 0]
    var hits = List[Int](length=8, fill=0)
    var off_kind = List[Int](length=8, fill=0)
    var tie_kind = List[Int](length=8, fill=0)
    var inside = 0
    var worst = [0.0, 0.0, 0.0]
    var printed = 0
    while at < len(rows):
        var loose = rows[at] > 0.5
        var x = at + 1
        var n = Int(rows[x + nin])
        var w = x + nin + 1
        at = w + 7 * max(n, 0)
        var a = Array[V, 3](fill=V(fill=0))
        var b = Array[V, 3](fill=V(fill=0))
        var size = 0.0
        for i in range(9):
            a[i // 3][i % 3] = S(rows[x + i])
            b[i // 3][i % 3] = S(rows[x + 9 + i])
            size = max(size, max(abs(rows[x + i]), abs(rows[x + 9 + i])))
        var con = Array[S, CONTACT_REC](fill=0)
        var m = triangle_triangle_contact[DT](
            S(rows[x + 20]), a, S(rows[x + 18]), b, S(rows[x + 19]), con
        )
        var bad = m != n
        # float32's own bound on a triangle without an area, as in MuJoCo's
        # single precision
        if DT == DType.float32 and cases % 8 == 6 and m == -1:
            given_up += 1
            bad = False
        if m == 1 and n == 1:
            var e = [0.0, 0.0, 0.0]
            for j in range(7):
                var g = 0 if j == 0 else (1 if j < 4 else 2)
                var d = abs(Float64(con[j]) - rows[w + j]) / (1.0 if g == 2 else size)
                e[g] = max(e[g], d)
            if max(e[0], max(e[1], e[2] * 1e-2)) > tol:
                bad = True
                # as deep, at another point or along another way out
                if e[0] <= tol and not loose:
                    elsewhere += 1
            elif not loose:
                for j in range(3):
                    worst[j] = max(worst[j], e[j])
            if rows[w] < -rows[x + 18] - rows[x + 19]:
                inside += 1
        count[n + 1] += 1
        if n > 0:
            hits[cases % 8] += 1
        if loose:
            ties += 1
            tie_kind[cases % 8] += 1
            if bad:
                tie_off += 1
        elif bad:
            apart += 1
            off_kind[cases % 8] += 1
            if printed < 4:
                printed += 1
                print("     case", cases, "ours", m, con[0], con[1], con[2], con[3], con[4], con[5], con[6])
                if n > 0:
                    print("         MuJoCo", n, rows[w], rows[w + 1], rows[w + 2],
                          rows[w + 3], rows[w + 4], rows[w + 5], rows[w + 6])
        cases += 1
    var kinds = String()
    var offs = String()
    var tk = String()
    for k in range(8):
        kinds += " " + String(hits[k])
        offs += " " + String(off_kind[k])
        tk += " " + String(tie_kind[k])
    print("  ", cases, "pairs,", count[2], "contacts, by kind", kinds, ";", count[0],
          "for the convex routine; through each other", inside, "; MuJoCo's own ties", ties, "by kind", tk,
          ", answered otherwise", tie_off)
    print("     another answer:", apart, "of which as deep", elsewhere, "; needles given up", given_up, ";", "by kind", offs,
          "| worst of the rest: dist", worst[0], "pos", worst[1], "normal", worst[2])
    assert_true(count[2] > cases // 3 and count[0] > 10 and inside * 8 > count[2],
                "the cases do not reach the branches")
    assert_true(ties * 30 <= cases, "too many cases left out as ties")
    assert_true(apart == elsewhere, "contacts that are not MuJoCo's")
    assert_true(elsewhere <= may_differ, "contacts at another point than MuJoCo's")


def test_triangle_triangle() raises:
    var rows = _rows("triangle")
    print("--- two triangles, float64")
    # nearly parallel planes multiply a rounding: 5e-11 of the size at the worst
    _triangles[DType.float64](rows, 1e-10, 0)
    print("--- two triangles, float32")
    _triangles[DType.float32](rows, 1e-5, 20)


def _tetrahedra[DT: DType](rows: List[Float64], tol: Float64, may_differ: Int) raises:
    """`may_differ`: how many may be as deep but at another point: in float32 an
    edge and a face made parallel are not any more, and the end of the edge
    answers for its middle."""
    comptime S = Scalar[DT]
    var nin = Int(rows[0])
    var at = 1
    var cases = 0
    var ties = 0
    var tie_off = 0
    var apart = 0
    var elsewhere = 0
    var flat = 0
    var inside = 0
    var hits = List[Int](length=8, fill=0)
    var off_kind = List[Int](length=8, fill=0)
    var worst = [0.0, 0.0, 0.0]
    var printed = 0
    while at < len(rows):
        var loose = rows[at] > 0.5
        var x = at + 1
        var n = Int(rows[x + nin])
        var w = x + nin + 1
        at = w + 7 * max(n, 0)
        var pos = Array[S, 3](fill=0)
        var size = Array[S, 3](fill=0)
        var mat = Array[S, 9](fill=0)
        var vert = Array[S, 12](fill=0)
        for i in range(3):
            pos[i] = S(rows[x + i])
            size[i] = S(rows[x + 12 + i])
        for i in range(9):
            mat[i] = S(rows[x + 3 + i])
        for i in range(12):
            vert[i] = S(rows[x + 15 + i])
        var con = FlexContact[DT](0, S(0), S(0), S(0), S(0), S(0), S(0), S(0))
        var m = box_tetrahedron[DT](pos, mat, size, vert, S(RT), S(MARGIN), con)
        var got: List[Scalar[DT]] = [con.dist, con.px, con.py, con.pz, con.nx, con.ny, con.nz]
        var bad = m != n
        # a nearly flat one is given up on or not, by a float32 rounding
        if DT == DType.float32 and cases % 8 == 5 and (m == -1) != (n == -1):
            bad = False
        var deep = False
        if m == 1 and n == 1:
            var e = [0.0, 0.0, 0.0]
            for j in range(7):
                var g = 0 if j == 0 else (1 if j < 4 else 2)
                e[g] = max(e[g], abs(Float64(got[j]) - rows[w + j]))
            if max(e[0], max(e[1], e[2] * 1e-2)) > tol:
                bad = True
                deep = e[0] <= tol
            elif not loose:
                for j in range(3):
                    worst[j] = max(worst[j], e[j])
            if rows[w] < -RT:
                inside += 1
        if n > 0:
            hits[cases % 8] += 1
        if n < 0:
            flat += 1
        if loose:
            ties += 1
            if bad:
                tie_off += 1
        elif bad:
            apart += 1
            if deep:
                elsewhere += 1
            off_kind[cases % 8] += 1
            if printed < 4:
                printed += 1
                print("     case", cases, "ours", m, got[0], got[1], got[2], got[3], got[4], got[5], got[6])
                if n > 0:
                    print("         MuJoCo", n, rows[w], rows[w + 1], rows[w + 2],
                          rows[w + 3], rows[w + 4], rows[w + 5], rows[w + 6])
        cases += 1
    var kinds = String()
    var offs = String()
    for k in range(8):
        kinds += " " + String(hits[k])
        offs += " " + String(off_kind[k])
    print("  ", cases, "pairs, contacts by kind", kinds, "; flat", flat, "; the cores overlap in", inside,
          "; MuJoCo's own ties", ties, ", answered otherwise", tie_off)
    print("     another answer:", apart, "of which as deep", elsewhere, "; by kind", offs,
          "| worst of the rest: dist", worst[0], "pos", worst[1], "normal", worst[2])
    assert_true(flat > 10 and inside * 8 > cases, "the cases do not reach the branches")
    for k in hits:
        assert_true(k > 40, "a kind of case with hardly a contact")
    assert_true(ties * 8 <= cases, "too many cases left out as ties")
    assert_true(apart == elsewhere, "contacts that are not MuJoCo's")
    assert_true(elsewhere <= may_differ, "contacts at another point than MuJoCo's")


def test_box_tetrahedron() raises:
    var rows = _rows("tet")
    print("--- box and tetrahedron, float64")
    _tetrahedra[DType.float64](rows, 1e-11, 0)
    print("--- box and tetrahedron, float32")
    _tetrahedra[DType.float32](rows, 1e-5, 100)


def _merged(dists: List[Float64], along: List[Float64], elems: List[Int]) -> String:
    """Which of contacts on the edge two triangles share stay (`1`)."""
    comptime D = DType.float64
    var x: List[Float64] = [0, 0, 0, 0.01, 0, 0, 0, 0.01, 0, 0.01, -0.01, 0]
    var tri: List[Int] = [0, 1, 2, 0, 1, 3]
    var cons = List[FlexContact[D]]()
    for c in range(len(dists)):
        var d = dists[c]
        cons.append(FlexContact[D](elems[c], d, along[c], 0, -(RT + 0.5 * d), 0, 0, 1))
    var keep = List[Bool]()
    _ = dedup_flex_contacts[D](
        cons, elems, tri, 3, x, RT, List[Int](), List[Int](), 3, List[Float64](),
        0, False, False, True, 0, -1, keep,
    )
    var out = String()
    for k in keep:
        out += "1" if k else "0"
    return out


def test_two_contacts_of_one_triangle_at_a_shared_place() raises:
    """A box's edge may end 0.5 nanometres before a triangle's: two contacts of
    one triangle at one place, and the neighbour's at one of the two points. As
    `dedupFlexPreContacts` has it: the neighbour's takes away the one it is
    deeper than, and depths that differ by the point are not a tie."""
    comptime P = 0.004
    comptime Q = 0.004 + 4.5e-10
    comptime D = -8.6e-4
    comptime E = D + 5.6e-16
    # as found (a towel over a box, 69 contacts for MuJoCo): the neighbour's at
    # the deeper point, its depth another by the last bit
    assert_true(_merged([E, D, D - 3e-19], [Q, P, P], [0, 0, 1]) == "010")
    assert_true(_merged([D - 3e-19, D, E], [P, P, Q], [1, 0, 0]) == "010")
    assert_true(_merged([E, D, D], [Q, P, P], [0, 0, 1]) == "010")
    # the neighbour's at the shallower point: the first triangle keeps both, the
    # second is left with one
    assert_true(_merged([D, E, E], [P, Q, Q], [0, 0, 1]) == "110")
    assert_true(_merged([D, E, E], [P, Q, Q], [1, 1, 0]) == "100")
    # both triangles have both
    assert_true(_merged([D, E, D, E], [P, Q, P, Q], [0, 0, 1, 1]) == "1000")
    # no neighbour there: nobody takes a triangle's own contact away
    assert_true(_merged([E, D], [Q, P], [0, 0]) == "11")
    assert_true(_merged([E, D, D], [Q, P, 0.006], [0, 0, 1]) == "111")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
