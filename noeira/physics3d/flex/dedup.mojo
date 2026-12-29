"""One contact for the elements that share it (`dedupFlexPreContacts`, MuJoCo
4.2, `385bd8a54`).

Each element of a flex is collided alone, so a geom at a vertex of a cloth
touches the six triangles round it, at one point, with one normal: six
contacts for one. This pass keeps one of them.

WHAT IS THE SAME. The point of the element's surface a contact is at (its
middle moved by the radius and half the distance along the normal) lies on a
vertex, inside an edge, inside a face of a tetrahedron, or inside the element,
as its barycentric weights are zero or not. Two contacts of DIFFERENT elements
at the same vertex, edge or face, their normals within a cone, and (but for a
vertex) their points within a tolerance, are one. A contact inside its element
is nobody else's.

WHICH STAYS. The deepest; of two as deep, the smaller by the elements' sorted
vertices, then by position and normal, then the first found. Every contact is
compared with all of its like, those that go included, so that the answer does
not depend on the order.

⚠ AS DEEP IS TO ROUNDING HERE (`flex_dedup_tie`), to the bit in MuJoCo. Two
triangles find the point of their shared edge by the same sums in another
order, and a fused multiply-add makes of an exact tie of MuJoCo's a difference
of one bit: another triangle, other weights, and a velocity 6e-5 away after a
step (a towel on a sphere, where 200 kicks of 1e-16 do not move MuJoCo). Within
the rounding the elements' order decides, on every machine and in float32 too.
Where MuJoCo's own bits decide, this is one of its answers.

ONLY AT ONE POINT, THOUGH (`flex_dedup_point`). One triangle can have two
contacts at one place, half a nanometre apart (a box's edge ends just before
the triangle's), and their depths differ by a few bits because the points do.
The neighbour has one of the two. At the deeper one it takes the other away; at
the other, the order decides whether that one stays. With a tie from one point
to the next, a towel over a box had 70 contacts for MuJoCo's 69. Float32 cannot
tell such points apart: there every place is one point.

The tolerances are those of the collider: a closed form is right to rounding
(`analytic`), GJK and EPA to the root of `ccd_tolerance`, and their normals at
a vertex's cap are looser still.

It comes before the reduction to 50 contacts (`collide.reduce_flex_contacts`)
and after every element of the pair of a geom and a flex, or of two flexes.
Contacts of vertices (a plane's) do not pass here.

MuJoCo's own is not callable apart: the gates are those that hold a flex's
contacts against MuJoCo's, one for one (`test_flex_shell_pair_vs_mujoco`,
`test_flex_shell_self_vs_mujoco`, `test_flex_elem_contacts_vs_mujoco`).
"""

from std.math import abs, sqrt

from .collide import FlexContact
from .elem import _add_scl, _dot, _sub, simplex_weights4, tri_weights

comptime FEATURE_VERTEX: Int = 0
comptime FEATURE_EDGE: Int = 2
comptime FEATURE_FACE: Int = 3
comptime FEATURE_INSIDE: Int = 4


struct _Feature[DTYPE: DType](Copyable, Movable):
    """What of its element a contact is on."""

    var kind: Int
    # its vertices in order, -1 after; the element's if inside
    var v: Array[Int, 4]
    # the element's vertices in order
    var elem: Array[Int, 4]
    var length: Scalar[Self.DTYPE]
    # the point
    var q: Array[Scalar[Self.DTYPE], 3]

    def __init__(out self):
        self.kind = FEATURE_INSIDE
        self.v = Array[Int, 4](fill=-1)
        self.elem = Array[Int, 4](fill=-1)
        self.length = 0
        self.q = Array[Scalar[Self.DTYPE], 3](fill=0)


@always_inline
def _sorted_insert(mut v: Array[Int, 4], n: Int, x: Int):
    var j = n
    while j > 0 and v[j - 1] > x:
        v[j] = v[j - 1]
        j -= 1
    v[j] = x


def _compare(a: Array[Int, 4], b: Array[Int, 4]) -> Int:
    for k in range(4):
        if a[k] != b[k]:
            return -1 if a[k] < b[k] else 1
    return 0


def _compare_features[
    DTYPE: DType
](a: _Feature[DTYPE], b: _Feature[DTYPE]) -> Int:
    if a.kind != b.kind:
        return -1 if a.kind < b.kind else 1
    return _compare(a.v, b.v)


def _feature[
    DTYPE: DType
](
    elem: List[Int], npe: Int, e: Int, xpos: List[Scalar[DTYPE]],
    q: Array[Scalar[DTYPE], 3], eps: Scalar[DTYPE],
) -> _Feature[DTYPE]:
    """`classifyFlexFeature`, for elements of `npe` vertices, 3 or 4."""
    comptime S = Scalar[DTYPE]
    comptime V = Array[S, 3]
    var f = _Feature[DTYPE]()
    f.q = q.copy()
    var x = Array[S, 12](fill=S(0))
    for i in range(npe):
        for k in range(3):
            x[3 * i + k] = xpos[3 * elem[npe * e + i] + k]
    var w = Array[S, 4](fill=S(0))
    if npe == 4:
        w = simplex_weights4[DTYPE](q, x)
    else:
        var t = Array[V, 3](fill=V(fill=S(0)))
        for i in range(3):
            for k in range(3):
                t[i][k] = x[3 * i + k]
        var w3 = tri_weights[DTYPE](q, t[0], t[1], t[2])
        for i in range(3):
            w[i] = w3[i]
    var n = 0
    for i in range(npe):
        var v = elem[npe * e + i]
        _sorted_insert(f.elem, i, v)
        if w[i] > eps:
            _sorted_insert(f.v, n, v)
            n += 1

    @always_inline
    def apart(a: Int, b: Int) {imm xpos} -> S:
        var d2 = S(0)
        for k in range(3):
            var d = xpos[3 * a + k] - xpos[3 * b + k]
            d2 += d * d
        return sqrt(d2)

    if n == 1:
        f.kind = FEATURE_VERTEX
    elif n == 2:
        f.kind = FEATURE_EDGE
        f.length = apart(f.v[0], f.v[1])
    elif n == 3 and npe == 4:
        f.kind = FEATURE_FACE
        f.length = max(
            apart(f.v[0], f.v[1]),
            max(apart(f.v[1], f.v[2]), apart(f.v[2], f.v[0])),
        )
    else:
        f.kind = FEATURE_INSIDE
        f.v = f.elem.copy()
    return f^


def _same_place[
    DTYPE: DType
](
    a: _Feature[DTYPE], b: _Feature[DTYPE], eps: Scalar[DTYPE],
    least: Scalar[DTYPE],
) -> Bool:
    """`flexFeatPosMatch`."""
    if a.kind == FEATURE_VERTEX or a.kind == FEATURE_INSIDE:
        return True
    var tol = max(eps * max(a.length, b.length), least)
    var d = _sub[DTYPE](a.q, b.q)
    return _dot[DTYPE](d, d) <= tol * tol


def _one_point[DTYPE: DType](a: _Feature[DTYPE], b: _Feature[DTYPE]) -> Bool:
    if a.kind == FEATURE_VERTEX or a.kind == FEATURE_INSIDE:
        return True
    var d = _sub[DTYPE](a.q, b.q)
    comptime P = flex_dedup_point[DTYPE]()
    return max(abs(d[0]), max(abs(d[1]), abs(d[2]))) <= P


def flex_dedup_eps[
    DTYPE: DType
](analytic: Bool, ccd_tol: Scalar[DTYPE]) -> Scalar[DTYPE]:
    comptime S = Scalar[DTYPE]
    if analytic:
        return S(1e-10) if DTYPE == DType.float64 else S(3e-6)
    return min(S(1e-2), S(2) * sqrt(ccd_tol))


@always_inline
def flex_dedup_least[DTYPE: DType]() -> Scalar[DTYPE]:
    """Two contacts on one edge or face this near (metres) are at one place,
    whatever its length.

    ⚠ FLOAT32'S, AND ITS WEIGHT IN `flex_dedup_eps`, ARE NOT MuJoCo'S (1e-5
    both, in a build with `mjUSESINGLE`), but its rounding. Two triangles of a
    folded cloth touch a box along their shared edge at points 0.1 to 2
    micrometres apart: two contacts in float64, which 1e-5 takes for one, and
    a towel's reward was 4e-5 from the float64 one's after a control step."""
    return Scalar[DTYPE](1e-9 if DTYPE == DType.float64 else 1e-7)


@always_inline
def flex_dedup_tie[DTYPE: DType]() -> Scalar[DTYPE]:
    """Two contacts whose distances differ by less (metres) are as deep.

    Float32's is its rounding: a distance is right to 2.5e-8 against a cloth
    and to 9e-8 against a soft body (`test_towel_capsule_contacts`,
    `test_towel_volume_contacts`). A band ten times wider takes for a tie what
    MuJoCo tells apart, and keeps another contact."""
    return Scalar[DTYPE](1e-13 if DTYPE == DType.float64 else 1e-7)


@always_inline
def flex_dedup_point[DTYPE: DType]() -> Scalar[DTYPE]:
    """Two contacts of a closed form this near (metres) are at one point, and
    their depths differ by rounding alone."""
    return Scalar[DTYPE](1e-12 if DTYPE == DType.float64 else 1e30)


def dedup_flex_contacts[
    DTYPE: DType
](
    cons: List[FlexContact[DTYPE]],
    # side 1: of each contact its element, and the flex
    e1: List[Int],
    elem1: List[Int],
    npe1: Int,
    xpos1: List[Scalar[DTYPE]],
    r1: Scalar[DTYPE],
    # side 0, when it is a flex too (`two_sided`): the normal points from it
    # to side 1
    e0: List[Int],
    elem0: List[Int],
    npe0: Int,
    xpos0: List[Scalar[DTYPE]],
    r0: Scalar[DTYPE],
    two_sided: Bool,
    # both sides are one flex
    same_flex: Bool,
    analytic: Bool,
    ccd_tol: Scalar[DTYPE],
    # a sphere's or a capsule's radius, negative for another geom: of a centre
    # line ON the flex the normal means nothing
    round_radius: Scalar[DTYPE],
    mut keep: List[Bool],
) -> Int:
    """Which of `cons` stay, in `keep`; returns how many go."""
    comptime S = Scalar[DTYPE]
    comptime V = Array[S, 3]
    comptime LEAST = flex_dedup_least[DTYPE]()
    comptime TIE = flex_dedup_tie[DTYPE]()
    var n = len(cons)
    keep.clear()
    for _ in range(n):
        keep.append(True)
    if n < 2:
        return 0
    var eps = flex_dedup_eps[DTYPE](analytic, ccd_tol)

    var fa = List[_Feature[DTYPE]](capacity=n)
    var fb = List[_Feature[DTYPE]](capacity=n)
    var nrm = List[V](capacity=n)
    var nbucket = 16
    while nbucket < 2 * n:
        nbucket *= 2
    var head = List[Int](length=nbucket, fill=-1)
    var link = List[Int](length=n, fill=-1)
    var key = List[Int](length=n, fill=-1)
    for c in range(n):
        ref con = cons[c]
        var p = V(fill=S(0))
        p[0] = con.px
        p[1] = con.py
        p[2] = con.pz
        var m = V(fill=S(0))
        m[0] = con.nx
        m[1] = con.ny
        m[2] = con.nz
        var a = _feature[DTYPE](
            elem1, npe1, e1[c], xpos1,
            _add_scl[DTYPE](p, m, r1 + S(0.5) * con.dist), eps,
        )
        var b = _Feature[DTYPE]()
        var alone = a.kind == FEATURE_INSIDE
        if two_sided:
            b = _feature[DTYPE](
                elem0, npe0, e0[c], xpos0,
                _add_scl[DTYPE](p, m, -(r0 + S(0.5) * con.dist)), eps,
            )
            alone = alone and b.kind == FEATURE_INSIDE
            # `a` is MuJoCo's first side from here: element 0's, or in one
            # flex the lesser of the two
            if not same_flex or _compare_features[DTYPE](a, b) >= 0:
                var t = a^
                a = b^
                b = t^
            else:
                for k in range(3):
                    m[k] = -m[k]
        if not alone:
            var h = a.kind * 5 + b.kind
            for k in range(4):
                h = (h * 1000003) ^ (a.v[k] + 1)
                h = (h * 1000003) ^ (b.v[k] + 1)
            h ^= h >> 17
            var bucket = h & (nbucket - 1)
            key[c] = bucket
            link[c] = head[bucket]
            head[bucket] = c
        fa.append(a^)
        fb.append(b^)
        nrm.append(m^)

    var on_line = S(-1e30)
    if round_radius >= S(0):
        on_line = LEAST - round_radius - r1
    var gone = 0
    for i in range(n):
        if key[i] < 0:
            continue
        ref a0 = fa[i]
        ref a1 = fb[i]
        var vertex = a0.kind == FEATURE_VERTEX and (
            not two_sided or a1.kind == FEATURE_VERTEX
        )
        var min_cos = S(0.9) if vertex and not analytic else S(0.99)
        # the depth of the deepest of its like, then the first of those as deep
        var least = cons[i].dist
        for look in range(2):
            if look == 1 and cons[i].dist > least + TIE:
                keep[i] = False
                gone += 1
            var j = head[key[i]]
            while j >= 0 and keep[i]:
                var o = j
                j = link[j]
                if o == i or cons[o].dist > (cons[i].dist if look == 0 else least + TIE):
                    continue
                if two_sided:
                    if (e0[o] == e0[i] and e1[o] == e1[i]) or (
                        same_flex and e0[o] == e1[i] and e1[o] == e0[i]
                    ):
                        continue
                elif e1[o] == e1[i]:
                    continue
                ref o0 = fa[o]
                ref o1 = fb[o]
                if _compare_features[DTYPE](o0, a0) != 0 or (
                    two_sided and _compare_features[DTYPE](o1, a1) != 0
                ):
                    continue
                if not (
                    cons[o].dist <= on_line and cons[i].dist <= on_line
                ) and _dot[DTYPE](nrm[o], nrm[i]) <= min_cos:
                    continue
                if not _same_place[DTYPE](o0, a0, eps, LEAST) or (
                    two_sided and not _same_place[DTYPE](o1, a1, eps, LEAST)
                ):
                    continue
                var one_point = not analytic or (
                    _one_point[DTYPE](o0, a0)
                    and (not two_sided or _one_point[DTYPE](o1, a1))
                )
                if look == 0:
                    if one_point:
                        least = min(least, cons[o].dist)
                        continue
                    if cons[o].dist < cons[i].dist:
                        keep[i] = False
                        gone += 1
                        continue
                    # (as deep to the bit at another point: the order)
                elif not one_point:
                    continue
                var cmp = _compare(o0.elem, a0.elem)
                if cmp == 0 and two_sided:
                    cmp = _compare(o1.elem, a1.elem)
                if cmp == 0:
                    var x: List[S] = [
                        cons[o].px - cons[i].px, cons[o].py - cons[i].py,
                        cons[o].pz - cons[i].pz, nrm[o][0] - nrm[i][0],
                        nrm[o][1] - nrm[i][1], nrm[o][2] - nrm[i][2],
                    ]
                    for k in range(6):
                        if cmp == 0 and x[k] != S(0):
                            cmp = -1 if x[k] < S(0) else 1
                if cmp < 0 or (cmp == 0 and o < i):
                    keep[i] = False
                    gone += 1
    return gone


def keep_flex_contacts[
    DTYPE: DType
](mut cons: List[FlexContact[DTYPE]], keep: List[Bool]):
    var n = 0
    for i in range(len(cons)):
        if keep[i]:
            if n != i:
                cons[n] = cons[i]
            n += 1
    cons.shrink(n)
