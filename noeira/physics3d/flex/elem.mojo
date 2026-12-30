"""A sphere or a capsule against a tetrahedron of a flex, on the host.

Against a plane a flex is its vertices (`collide.mojo`). Against any other
geom it is its ELEMENTS: for a solid flex, tetrahedra whose four vertices are
flex vertices, inflated by the flex's `radius`. MuJoCo tests the geom
against every ACTIVE element (the outer layers: `flex_elemlayer <
flex_activelayers`), makes at most one contact per element, in increasing
element order, and then reduces them like the plane's (`reduce_flex_contacts`).

`capsule_tetrahedron` is MuJoCo's `capsuleTetrahedron`
(engine_collision_flex.c) with `tetFaces`, `segTriangle` and `tetSepAxis`: the
capsule is its axis segment (a point for a sphere) with a radius.

  * the segment is clipped to the tetrahedron by the four face planes;
  * nothing left: the two are apart. The closest points between the segment
    and the faces it is outside of give the distance, and the normal is the
    face's when the closest point is inside a face, the cross product of the
    segment and an edge when it is inside an edge and inside the segment, and
    otherwise the direction between the closest points (or, when those
    coincide to rounding, the separating axis of largest separation);
  * something left: they intersect. The smallest translation out over the
    separating axes (four face normals, six segment-cross-edge) is the depth
    and the normal.

It returns -1 on a (nearly) flat tetrahedron, for which MuJoCo falls back to
its general convex routine (`convex.mojo`); a box has its own
(`boxtet.mojo`).

`simplex_weights4` and `flex_point_weights` are the weights of an element
contact (`mj_elemVertWeight`, `mj_contactBodyWeight`): the barycentric
weights of the closest point of the tetrahedron to the contact point, the
vertices' rest coordinates blended by them, and the cell's shape functions
there, zero weights dropped.

⚠ COINCIDENT CONTACTS. Tetrahedra that share a face, an edge or a vertex give
contacts at one and the same point (measured: 250 ordered pairs among 135
candidates of a capsule through a flex), and when the capsule's axis is INSIDE
two neighbours their normals are opposite. `dedup.mojo` keeps one of those
whose normals agree, before the reduction; opposite ones both stay.

Gate: `tests/physics3d/test_flex_elem_contacts_vs_mujoco.mojo`; 22
mutations, 19 red. The three that pass: a closest point inside a face not
recognised as such, and the faces the segment is inside of searched too
(both give the same normal to rounding: the direction between the closest
points IS the face normal there); two closest pairs of near-parallel
segments not averaged (a band of 0.006 degrees no state of the gate enters:
NOT HELD).
"""

from std.math import sqrt

from ..collision.collision_primitives import seg_weights
from .interp import flex_active_cell, flex_cell_lookup, flex_basis, FLEX_MINVAL
from .collide import FlexContact

comptime _MAXVAL: Float64 = 1e10
"""`mjMAXVAL`."""


@always_inline
def _abs[DTYPE: DType](x: Scalar[DTYPE]) -> Scalar[DTYPE]:
    if x < Scalar[DTYPE](0):
        return -x
    return x


@always_inline
def _dot[DTYPE: DType](
    a: Array[Scalar[DTYPE], 3], b: Array[Scalar[DTYPE], 3]
) -> Scalar[DTYPE]:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


@always_inline
def _sub[DTYPE: DType](
    a: Array[Scalar[DTYPE], 3], b: Array[Scalar[DTYPE], 3]
) -> Array[Scalar[DTYPE], 3]:
    var r = Array[Scalar[DTYPE], 3](fill=Scalar[DTYPE](0))
    r[0] = a[0] - b[0]
    r[1] = a[1] - b[1]
    r[2] = a[2] - b[2]
    return r^


@always_inline
def _cross[DTYPE: DType](
    a: Array[Scalar[DTYPE], 3], b: Array[Scalar[DTYPE], 3]
) -> Array[Scalar[DTYPE], 3]:
    var r = Array[Scalar[DTYPE], 3](fill=Scalar[DTYPE](0))
    r[0] = a[1] * b[2] - a[2] * b[1]
    r[1] = a[2] * b[0] - a[0] * b[2]
    r[2] = a[0] * b[1] - a[1] * b[0]
    return r^


@always_inline
def _add_scl[DTYPE: DType](
    a: Array[Scalar[DTYPE], 3], b: Array[Scalar[DTYPE], 3], s: Scalar[DTYPE]
) -> Array[Scalar[DTYPE], 3]:
    var r = Array[Scalar[DTYPE], 3](fill=Scalar[DTYPE](0))
    r[0] = a[0] + b[0] * s
    r[1] = a[1] + b[1] * s
    r[2] = a[2] + b[2] * s
    return r^


def _normalize[DTYPE: DType](mut v: Array[Scalar[DTYPE], 3]) -> Scalar[DTYPE]:
    """`mju_normalize3`: a vector below `mjMINVAL` becomes (1, 0, 0)."""
    var n = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if n < Scalar[DTYPE](FLEX_MINVAL):
        v[0] = Scalar[DTYPE](1)
        v[1] = Scalar[DTYPE](0)
        v[2] = Scalar[DTYPE](0)
    else:
        var inv = Scalar[DTYPE](1) / n
        v[0] = v[0] * inv
        v[1] = v[1] * inv
        v[2] = v[2] * inv
    return n


@always_inline
def _pt[DTYPE: DType](
    v: Array[Scalar[DTYPE], 12], i: Int
) -> Array[Scalar[DTYPE], 3]:
    var r = Array[Scalar[DTYPE], 3](fill=Scalar[DTYPE](0))
    r[0] = v[3 * i]
    r[1] = v[3 * i + 1]
    r[2] = v[3 * i + 2]
    return r^


def tri_weights[DTYPE: DType](
    p: Array[Scalar[DTYPE], 3],
    a: Array[Scalar[DTYPE], 3],
    b: Array[Scalar[DTYPE], 3],
    c: Array[Scalar[DTYPE], 3],
) -> Array[Scalar[DTYPE], 3]:
    """`mjc_triWeights`: the barycentric weights of the point of triangle ABC
    closest to `p`, by Voronoi regions (Ericson 5.1.5)."""
    comptime ZERO = Scalar[DTYPE](0)
    comptime ONE = Scalar[DTYPE](1)
    var w = Array[Scalar[DTYPE], 3](fill=ZERO)
    var ab = _sub[DTYPE](b, a)
    var ac = _sub[DTYPE](c, a)
    var ap = _sub[DTYPE](p, a)
    var bp = _sub[DTYPE](p, b)
    var cp = _sub[DTYPE](p, c)
    var dot1 = _dot[DTYPE](ab, ap)
    var dot2 = _dot[DTYPE](ac, ap)
    var dot3 = _dot[DTYPE](ab, bp)
    var dot4 = _dot[DTYPE](ac, bp)
    var dot5 = _dot[DTYPE](ab, cp)
    var dot6 = _dot[DTYPE](ac, cp)
    var va = dot3 * dot6 - dot5 * dot4
    var vb = dot5 * dot2 - dot1 * dot6
    var vc = dot1 * dot4 - dot3 * dot2
    if dot1 <= ZERO and dot2 <= ZERO:
        w[0] = ONE
    elif dot3 >= ZERO and dot4 <= dot3:
        w[1] = ONE
    elif dot6 >= ZERO and dot5 <= dot6:
        w[2] = ONE
    elif vc <= ZERO and dot1 >= ZERO and dot3 <= ZERO and dot1 > dot3:
        var t = dot1 / (dot1 - dot3)
        w[0] = ONE - t
        w[1] = t
    elif vb <= ZERO and dot2 >= ZERO and dot6 <= ZERO and dot2 > dot6:
        var t = dot2 / (dot2 - dot6)
        w[0] = ONE - t
        w[2] = t
    elif (
        va <= ZERO and (dot4 - dot3) >= ZERO and (dot5 - dot6) >= ZERO
        and (dot4 - dot3) + (dot5 - dot6) > ZERO
    ):
        var t = (dot4 - dot3) / ((dot4 - dot3) + (dot5 - dot6))
        w[1] = ONE - t
        w[2] = t
    else:
        var denom = va + vb + vc
        var bc = _sub[DTYPE](c, b)
        var nrm = _cross[DTYPE](ab, ac)
        var ab2 = _dot[DTYPE](ab, ab)
        var ac2 = _dot[DTYPE](ac, ac)
        var bc2 = _dot[DTYPE](bc, bc)
        var longest = max(ab2, max(ac2, bc2))
        comptime PAREPS = Scalar[DTYPE](1e-11 if DTYPE == DType.float64 else 1e-5)
        if denom <= ZERO or _dot[DTYPE](nrm, nrm) <= PAREPS * longest * longest:
            # a needle, or no triangle: the areas are rounding, and the point
            # is on the longest edge (MuJoCo 4.2, `4f663c945`)
            if ab2 >= ac2 and ab2 >= bc2:
                var s = max(ZERO, min(ONE, dot1 / ab2)) if ab2 > ZERO else ZERO
                w[0] = ONE - s
                w[1] = s
            elif ac2 >= bc2:
                var s = max(ZERO, min(ONE, dot2 / ac2))
                w[0] = ONE - s
                w[2] = s
            else:
                var s = max(ZERO, min(ONE, (dot4 - dot3) / bc2))
                w[1] = ONE - s
                w[2] = s
        else:
            var d = ONE / denom
            var t = vb * d
            var u = vc * d
            w[0] = ONE - t - u
            w[1] = t
            w[2] = u
    return w^


def _tet_faces[DTYPE: DType](
    v: Array[Scalar[DTYPE], 12],
    mut nrm: Array[Scalar[DTYPE], 12],
    mut off: Array[Scalar[DTYPE], 4],
) -> Bool:
    """`tetFaces`: outward unit normals and offsets of the four faces (face
    `i` is opposite vertex `i`); False on a (nearly) flat tetrahedron."""
    var e1 = _sub[DTYPE](_pt[DTYPE](v, 1), _pt[DTYPE](v, 0))
    var e2 = _sub[DTYPE](_pt[DTYPE](v, 2), _pt[DTYPE](v, 0))
    var e3 = _sub[DTYPE](_pt[DTYPE](v, 3), _pt[DTYPE](v, 0))
    var e12 = _cross[DTYPE](e1, e2)
    var vol6 = _dot[DTYPE](e12, e3)
    var n1 = sqrt(_dot[DTYPE](e1, e1))
    var n2 = sqrt(_dot[DTYPE](e2, e2))
    var n3 = sqrt(_dot[DTYPE](e3, e3))
    var flat = _abs[DTYPE](vol6) <= Scalar[DTYPE](1e-6) * n1 * n2 * n3
    if not flat:
        for i in range(4):
            var a = _pt[DTYPE](v, (i + 1) % 4)
            var ab = _sub[DTYPE](_pt[DTYPE](v, (i + 2) % 4), a)
            var ac = _sub[DTYPE](_pt[DTYPE](v, (i + 3) % 4), a)
            var ai = _sub[DTYPE](_pt[DTYPE](v, i), a)
            var n = _cross[DTYPE](ab, ac)
            _ = _normalize[DTYPE](n)
            if _dot[DTYPE](n, ai) > Scalar[DTYPE](0):
                n[0] = -n[0]
                n[1] = -n[1]
                n[2] = -n[2]
            nrm[3 * i] = n[0]
            nrm[3 * i + 1] = n[1]
            nrm[3 * i + 2] = n[2]
            off[i] = _dot[DTYPE](n, a)
    return not flat


def _seg_triangle[DTYPE: DType](
    mut p: Array[Scalar[DTYPE], 3],
    mut q: Array[Scalar[DTYPE], 3],
    mut feature: Int,
    a: Array[Scalar[DTYPE], 3],
    b: Array[Scalar[DTYPE], 3],
    t0: Array[Scalar[DTYPE], 3],
    t1: Array[Scalar[DTYPE], 3],
    t2: Array[Scalar[DTYPE], 3],
) -> Scalar[DTYPE]:
    """`segTriangle`: the closest points `p` on segment AB and `q` on the
    triangle, assuming AB does not cross it; returns the squared distance.
    `feature`: 1 when `q` is inside the triangle, `2 + i` when it is inside
    edge `i` (and `p` inside the segment), 0 otherwise."""
    comptime ZERO = Scalar[DTYPE](0)
    comptime ONE = Scalar[DTYPE](1)
    var best = Scalar[DTYPE](_MAXVAL)
    var ab = _sub[DTYPE](b, a)
    feature = 0
    var point = ab[0] == ZERO and ab[1] == ZERO and ab[2] == ZERO
    var nend = 2
    if point:
        nend = 1
    for i in range(nend):
        var e = a.copy()
        if i == 1:
            e = b.copy()
        var w = tri_weights[DTYPE](e, t0, t1, t2)
        var y = Array[Scalar[DTYPE], 3](fill=ZERO)
        for k in range(3):
            y[k] = w[0] * t0[k] + w[1] * t1[k] + w[2] * t2[k]
        var dif = _sub[DTYPE](y, e)
        var d2 = _dot[DTYPE](dif, dif)
        if d2 < best:
            best = d2
            p = e.copy()
            q = y.copy()
            if w[0] > ZERO and w[1] > ZERO and w[2] > ZERO:
                feature = 1
            else:
                feature = 0
    if not point:
        for i in range(3):
            var c = t0.copy()
            var e = t1.copy()
            if i == 1:
                c = t1.copy()
                e = t2.copy()
            elif i == 2:
                c = t2.copy()
                e = t0.copy()
            var w = Array[Scalar[DTYPE], 4](fill=ZERO)
            var n = seg_weights[DTYPE](
                w, a[0], a[1], a[2], b[0], b[1], b[2],
                c[0], c[1], c[2], e[0], e[1], e[2],
            )
            for j in range(n):
                var x = _add_scl[DTYPE](a, ab, w[2 * j])
                var y = Array[Scalar[DTYPE], 3](fill=ZERO)
                for k in range(3):
                    y[k] = c[k] + w[2 * j + 1] * (e[k] - c[k])
                var dif = _sub[DTYPE](y, x)
                var d2 = _dot[DTYPE](dif, dif)
                if d2 < best:
                    best = d2
                    p = x.copy()
                    q = y.copy()
                    var interior = (
                        n == 1
                        and w[0] > ZERO
                        and w[0] < ONE
                        and w[1] > ZERO
                        and w[1] < ONE
                    )
                    if interior:
                        feature = 2 + i
                    else:
                        feature = 0
    return best


@always_inline
def _tet_edge(k: Int, side: Int) -> Int:
    """`tetEdge`: {0,1}, {0,2}, {0,3}, {1,2}, {1,3}, {2,3}."""
    if side == 0:
        if k < 3:
            return 0
        if k < 5:
            return 1
        return 2
    if k == 0:
        return 1
    if k == 1 or k == 3:
        return 2
    return 3


def _tet_sep_axis[DTYPE: DType](
    mut nrm: Array[Scalar[DTYPE], 3],
    mut edge: Int,
    a: Array[Scalar[DTYPE], 3],
    b: Array[Scalar[DTYPE], 3],
    v: Array[Scalar[DTYPE], 12],
    fnrm: Array[Scalar[DTYPE], 12],
    sa: Array[Scalar[DTYPE], 4],
    sb: Array[Scalar[DTYPE], 4],
) -> Scalar[DTYPE]:
    """`tetSepAxis`: the smallest translation of segment AB out of the
    tetrahedron over the separating axes; returns the depth (negative when
    apart), the axis from the segment to the tetrahedron in `nrm`, and in
    `edge` the edge of a cross-product axis or -1 for a face normal."""
    var depth = Scalar[DTYPE](_MAXVAL)
    var ab = _sub[DTYPE](b, a)
    edge = -1
    for i in range(4):
        var m = sa[i]
        if sb[i] < m:
            m = sb[i]
        var depth_i = -m
        if depth_i < depth:
            depth = depth_i
            nrm[0] = -fnrm[3 * i]
            nrm[1] = -fnrm[3 * i + 1]
            nrm[2] = -fnrm[3 * i + 2]
    for k in range(6):
        var e = _sub[DTYPE](
            _pt[DTYPE](v, _tet_edge(k, 1)), _pt[DTYPE](v, _tet_edge(k, 0))
        )
        var axis = _cross[DTYPE](ab, e)
        var norm2 = _dot[DTYPE](axis, axis)
        if not (
            norm2
            <= Scalar[DTYPE](FLEX_MINVAL) * _dot[DTYPE](ab, ab) * _dot[DTYPE](e, e)
        ):
            var inv = Scalar[DTYPE](1) / sqrt(norm2)
            axis[0] = axis[0] * inv
            axis[1] = axis[1] * inv
            axis[2] = axis[2] * inv
            var proja = _dot[DTYPE](axis, a)
            var projb = _dot[DTYPE](axis, b)
            var smin = proja
            var smax = projb
            if projb < proja:
                smin = projb
                smax = proja
            var tmin = Scalar[DTYPE](_MAXVAL)
            var tmax = Scalar[DTYPE](-_MAXVAL)
            for i in range(4):
                var proj = _dot[DTYPE](axis, _pt[DTYPE](v, i))
                if proj < tmin:
                    tmin = proj
                if proj > tmax:
                    tmax = proj
            if tmax - smin < depth:
                depth = tmax - smin
                nrm[0] = -axis[0]
                nrm[1] = -axis[1]
                nrm[2] = -axis[2]
                edge = k
            if smax - tmin < depth:
                depth = smax - tmin
                nrm = axis.copy()
                edge = k
    return depth


def capsule_tetrahedron[DTYPE: DType](
    pa: Array[Scalar[DTYPE], 3],
    pb: Array[Scalar[DTYPE], 3],
    r: Scalar[DTYPE],
    vert: Array[Scalar[DTYPE], 12],
    rt: Scalar[DTYPE],
    margin: Scalar[DTYPE],
    mut con: FlexContact[DTYPE],
) -> Int:
    """`capsuleTetrahedron`: a capsule (axis segment `pa pb`, radius `r`; a
    sphere when the two ends are one point) against the tetrahedron `vert`
    inflated by `rt`. Returns 1 and fills `con` (distance, position, normal
    from the capsule to the tetrahedron; `con.vert` is left alone), 0 for no
    contact within `margin`, -1 for a flat tetrahedron."""
    comptime ZERO = Scalar[DTYPE](0)
    comptime ONE = Scalar[DTYPE](1)
    comptime HALF = Scalar[DTYPE](0.5)
    var touch = Scalar[DTYPE](1e-12)
    comptime if DTYPE == DType.float32:
        touch = Scalar[DTYPE](1e-6)

    # relative to the first vertex
    var v = Array[Scalar[DTYPE], 12](fill=ZERO)
    for i in range(4):
        for k in range(3):
            v[3 * i + k] = vert[3 * i + k] - vert[k]
    var v0 = _pt[DTYPE](vert, 0)
    var a = _sub[DTYPE](pa, v0)
    var b = _sub[DTYPE](pb, v0)

    var fnrm = Array[Scalar[DTYPE], 12](fill=ZERO)
    var foff = Array[Scalar[DTYPE], 4](fill=ZERO)
    var result = -1
    if _tet_faces[DTYPE](v, fnrm, foff):
        var sa = Array[Scalar[DTYPE], 4](fill=ZERO)
        var sb = Array[Scalar[DTYPE], 4](fill=ZERO)
        var t0 = ZERO
        var t1 = ONE
        for i in range(4):
            var fi = _pt[DTYPE](fnrm, i)
            sa[i] = _dot[DTYPE](fi, a) - foff[i]
            sb[i] = _dot[DTYPE](fi, b) - foff[i]
            if sa[i] > ZERO and sb[i] > ZERO:
                t0 = ONE
                t1 = ZERO
            elif sa[i] > ZERO:
                var t = sa[i] / (sa[i] - sb[i])
                if t > t0:
                    t0 = t
            elif sb[i] > ZERO:
                var t = sa[i] / (sa[i] - sb[i])
                if t < t1:
                    t1 = t

        var dist: Scalar[DTYPE]
        var nrm = Array[Scalar[DTYPE], 3](fill=ZERO)
        var p = a.copy()
        var ab = _sub[DTYPE](b, a)
        if t0 > t1:
            # apart: the closest points between the segment and the faces it
            # is outside of
            var dist2 = Scalar[DTYPE](_MAXVAL)
            var q = Array[Scalar[DTYPE], 3](fill=ZERO)
            var face = 0
            var feature = 0
            for i in range(4):
                if not (sa[i] <= ZERO and sb[i] <= ZERO):
                    var pi = Array[Scalar[DTYPE], 3](fill=ZERO)
                    var qi = Array[Scalar[DTYPE], 3](fill=ZERO)
                    var fi = 0
                    var di2 = _seg_triangle[DTYPE](
                        pi, qi, fi, a, b,
                        _pt[DTYPE](v, (i + 1) % 4),
                        _pt[DTYPE](v, (i + 2) % 4),
                        _pt[DTYPE](v, (i + 3) % 4),
                    )
                    if di2 < dist2:
                        dist2 = di2
                        face = i
                        feature = fi
                        p = pi.copy()
                        q = qi.copy()
            dist = sqrt(dist2)
            if feature == 1:
                nrm[0] = -fnrm[3 * face]
                nrm[1] = -fnrm[3 * face + 1]
                nrm[2] = -fnrm[3 * face + 2]
            elif feature > 1:
                var j = feature - 2
                var c = _pt[DTYPE](v, (face + 1 + j) % 4)
                var e = _pt[DTYPE](v, (face + 1 + (j + 1) % 3) % 4)
                var ce = _sub[DTYPE](e, c)
                nrm = _cross[DTYPE](ab, ce)
                _ = _normalize[DTYPE](nrm)
                var cen = Array[Scalar[DTYPE], 3](fill=ZERO)
                for k in range(3):
                    cen[k] = (
                        Scalar[DTYPE](0.25) * (v[k] + v[3 + k] + v[6 + k] + v[9 + k])
                        - q[k]
                    )
                if _dot[DTYPE](nrm, cen) < ZERO:
                    nrm[0] = -nrm[0]
                    nrm[1] = -nrm[1]
                    nrm[2] = -nrm[2]
            else:
                var scale2 = _dot[DTYPE](_pt[DTYPE](v, 1), _pt[DTYPE](v, 1))
                var s2 = _dot[DTYPE](_pt[DTYPE](v, 2), _pt[DTYPE](v, 2))
                if s2 > scale2:
                    scale2 = s2
                s2 = _dot[DTYPE](_pt[DTYPE](v, 3), _pt[DTYPE](v, 3))
                if s2 > scale2:
                    scale2 = s2
                s2 = _dot[DTYPE](a, a)
                if s2 > scale2:
                    scale2 = s2
                s2 = _dot[DTYPE](b, b)
                if s2 > scale2:
                    scale2 = s2
                if dist2 > touch * touch * scale2:
                    nrm = _sub[DTYPE](q, p)
                    var inv = ONE / dist
                    nrm[0] = nrm[0] * inv
                    nrm[1] = nrm[1] * inv
                    nrm[2] = nrm[2] * inv
                else:
                    var edge = -1
                    _ = _tet_sep_axis[DTYPE](nrm, edge, a, b, v, fnrm, sa, sb)
        else:
            # intersecting: the smallest translation out
            var edge = -1
            dist = -_tet_sep_axis[DTYPE](nrm, edge, a, b, v, fnrm, sa, sb)
            if edge >= 0:
                var w = Array[Scalar[DTYPE], 4](fill=ZERO)
                var c = _pt[DTYPE](v, _tet_edge(edge, 0))
                var e = _pt[DTYPE](v, _tet_edge(edge, 1))
                var n = seg_weights[DTYPE](
                    w, a[0], a[1], a[2], b[0], b[1], b[2],
                    c[0], c[1], c[2], e[0], e[1], e[2],
                )
                var s = w[0]
                if n == 2:
                    s = HALF * (w[0] + w[2])
                p = _add_scl[DTYPE](a, ab, s)
            else:
                var da = _dot[DTYPE](nrm, a)
                var db = _dot[DTYPE](nrm, b)
                if da > db:
                    p = a.copy()
                elif db > da:
                    p = b.copy()
                else:
                    p = _add_scl[DTYPE](a, ab, HALF * (t0 + t1))

        var cdist = dist - r - rt
        if cdist >= margin:
            result = 0
        else:
            var pos = _add_scl[DTYPE](p, nrm, r + HALF * cdist)
            con.dist = cdist
            con.px = pos[0] + vert[0]
            con.py = pos[1] + vert[1]
            con.pz = pos[2] + vert[2]
            con.nx = nrm[0]
            con.ny = nrm[1]
            con.nz = nrm[2]
            result = 1
    return result


def simplex_weights4[DTYPE: DType](
    p: Array[Scalar[DTYPE], 3], x: Array[Scalar[DTYPE], 12]
) -> Array[Scalar[DTYPE], 4]:
    """`simplexWeights` for a tetrahedron: the barycentric weights of the
    point of the tetrahedron closest to `p`. Inside, by Cramer's rule;
    outside, the closest point over the four faces."""
    comptime ZERO = Scalar[DTYPE](0)
    var w = Array[Scalar[DTYPE], 4](fill=ZERO)
    var x0 = _pt[DTYPE](x, 0)
    var e1 = _sub[DTYPE](_pt[DTYPE](x, 1), x0)
    var e2 = _sub[DTYPE](_pt[DTYPE](x, 2), x0)
    var e3 = _sub[DTYPE](_pt[DTYPE](x, 3), x0)
    var ep = _sub[DTYPE](p, x0)
    var c = _cross[DTYPE](e2, e3)
    var det = _dot[DTYPE](e1, c)
    var inside = False
    if _abs[DTYPE](det) > Scalar[DTYPE](FLEX_MINVAL):
        w[1] = _dot[DTYPE](ep, c) / det
        c = _cross[DTYPE](ep, e3)
        w[2] = _dot[DTYPE](e1, c) / det
        c = _cross[DTYPE](e2, ep)
        w[3] = _dot[DTYPE](e1, c) / det
        w[0] = Scalar[DTYPE](1) - w[1] - w[2] - w[3]
        inside = w[0] >= ZERO and w[1] >= ZERO and w[2] >= ZERO and w[3] >= ZERO
    if not inside:
        var mindist = Scalar[DTYPE](_MAXVAL)
        for i in range(4):
            w[i] = Scalar[DTYPE](0.25)
        for i in range(4):
            # face i is opposite vertex i: its vertices in increasing order
            var f0 = 0
            var f1 = 1
            var f2 = 2
            if i == 0:
                f0 = 1
                f1 = 2
                f2 = 3
            elif i == 1:
                f1 = 2
                f2 = 3
            elif i == 2:
                f2 = 3
            var a = _pt[DTYPE](x, f0)
            var b = _pt[DTYPE](x, f1)
            var cc = _pt[DTYPE](x, f2)
            var wf = tri_weights[DTYPE](p, a, b, cc)
            var cp = Array[Scalar[DTYPE], 3](fill=ZERO)
            for k in range(3):
                cp[k] = a[k] * wf[0] + b[k] * wf[1] + cc[k] * wf[2]
            var dif = _sub[DTYPE](cp, p)
            var dist = sqrt(_dot[DTYPE](dif, dif))
            if dist < mindist:
                mindist = dist
                w[i] = ZERO
                w[f0] = wf[0]
                w[f1] = wf[1]
                w[f2] = wf[2]
    return w^


def flex_point_weights[DTYPE: DType](
    order: Int,
    cx: Int,
    cy: Int,
    cz: Int,
    coord: Array[Scalar[DTYPE], 3],
    mut node: List[Int],
    mut weight: List[Scalar[DTYPE]],
    empty: List[Bool] = List[Bool](),
):
    """The lattice nodes that carry the flex point of rest coordinates
    `coord` and their weights (`mj_flexInterpWeights`), in its active cell
    (`empty`: the flex's empty cells, if any), zero weights dropped. `node`
    and `weight` are cleared first."""
    comptime ZERO = Scalar[DTYPE](0)
    var npe = (order + 1) * (order + 1) * (order + 1)
    var idx = List[Int](length=npe, fill=0)
    var basis = List[Scalar[DTYPE]](length=npe, fill=ZERO)
    var local = Array[Scalar[DTYPE], 3](fill=ZERO)
    var cell = flex_active_cell[DTYPE](coord, cx, cy, cz, empty)
    flex_cell_lookup[DTYPE](coord, cx, cy, cz, order, cell, local, idx)
    flex_basis[DTYPE](local, order, basis)
    node.clear()
    weight.clear()
    for j in range(npe):
        if basis[j] != ZERO:
            node.append(idx[j])
            weight.append(basis[j])


def flex_elem_weights[DTYPE: DType](
    order: Int,
    cx: Int,
    cy: Int,
    cz: Int,
    vert0: List[Scalar[DTYPE]],
    vert_xpos: List[Scalar[DTYPE]],
    v0: Int,
    v1: Int,
    v2: Int,
    v3: Int,
    px: Scalar[DTYPE],
    py: Scalar[DTYPE],
    pz: Scalar[DTYPE],
    mut node: List[Int],
    mut weight: List[Scalar[DTYPE]],
    empty: List[Bool] = List[Bool](),
):
    """The nodes and weights of a contact at world point `(px, py, pz)` on
    the tetrahedron of vertices `v0..v3` (`mj_contactBodyWeight` for an
    element of an interpolated flex): the point's barycentric weights in the
    tetrahedron as it is NOW, the vertices' rest coordinates blended by
    them (kept in the vertices' own box: a rounding past the cell face they
    lie on would weight the nodes of a cell the element misses), and the
    shape functions there."""
    comptime ZERO = Scalar[DTYPE](0)
    var x = Array[Scalar[DTYPE], 12](fill=ZERO)
    var vid = Array[Int, 4](fill=0)
    vid[0] = v0
    vid[1] = v1
    vid[2] = v2
    vid[3] = v3
    for i in range(4):
        for k in range(3):
            x[3 * i + k] = vert_xpos[3 * vid[i] + k]
    var p = Array[Scalar[DTYPE], 3](fill=ZERO)
    p[0] = px
    p[1] = py
    p[2] = pz
    var w = simplex_weights4[DTYPE](p, x)
    var coord = Array[Scalar[DTYPE], 3](fill=ZERO)
    for i in range(4):
        for k in range(3):
            coord[k] += vert0[3 * vid[i] + k] * w[i]
    for k in range(3):
        var lo = vert0[3 * vid[0] + k]
        var hi = lo
        for i in range(1, 4):
            lo = min(lo, vert0[3 * vid[i] + k])
            hi = max(hi, vert0[3 * vid[i] + k])
        coord[k] = max(lo, min(hi, coord[k]))
    flex_point_weights[DTYPE](order, cx, cy, cz, coord, node, weight, empty)
