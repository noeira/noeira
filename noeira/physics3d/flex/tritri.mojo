"""Two triangles of 2D flexes, each with its flex's radius, in closed form.

`triangle_triangle_contact` is `triangleTriangle` of MuJoCo 4.2
(`engine_collision_flex.c`, `8e6784d76`): one contact at the most, or -1 for a
triangle without an area, which goes to the convex routine as every pair did
until 4.1 (`flex/convex.convex_elem_elem`). For the host and for the towel's
kernels.

APART. A separating axis among the two normals, the edges' normals in each
plane and the nine cross products of edges. By a normal, when the vertices
nearest to the other triangle are over it, the distance is along that normal
and the point is the middle of what is over it: that is every pair of cloths
lying on each other. Otherwise the closest pair of points, over the six
vertices and the nine pairs of edges.

THROUGH EACH OTHER. The smallest translation out: by a normal, or by two edges
if that is better by more than a rounding.

`touch` (1e-12 of the size in float64, 1e-6 in float32) is what counts as one
place; coordinates are taken from a vertex of the first triangle, and the two
are put in an order of their own first, so that (1, 2) and (2, 1) give the same
bits.

Gate: `tests/physics3d/test_flex_triangle_colliders_vs_mujoco42.mojo`.
"""

from std.math import abs, sqrt

from .elem import _dot, _sub, _cross, _add_scl
from .tri import CONTACT_REC, POLY_MAX, _clip, _rec


@always_inline
def _scaled[
    DTYPE: DType
](v: Array[Scalar[DTYPE], 3], s: Scalar[DTYPE]) -> Array[Scalar[DTYPE], 3]:
    var r = Array[Scalar[DTYPE], 3](fill=Scalar[DTYPE](0))
    for k in range(3):
        r[k] = v[k] * s
    return r^


@always_inline
def _clip01[DTYPE: DType](x: Scalar[DTYPE]) -> Scalar[DTYPE]:
    return max(Scalar[DTYPE](0), min(Scalar[DTYPE](1), x))


@always_inline
def _finite[DTYPE: DType](x: Scalar[DTYPE]) -> Bool:
    return x - x == Scalar[DTYPE](0)


@always_inline
def _min3[
    DTYPE: DType
](a: Scalar[DTYPE], b: Scalar[DTYPE], c: Scalar[DTYPE]) -> Scalar[DTYPE]:
    return min(a, min(b, c))


@always_inline
def _max3[
    DTYPE: DType
](a: Scalar[DTYPE], b: Scalar[DTYPE], c: Scalar[DTYPE]) -> Scalar[DTYPE]:
    return max(a, max(b, c))


def _segment_over[
    DTYPE: DType
](
    mut out: Array[Scalar[DTYPE], 3],
    u: Array[Scalar[DTYPE], 3], v: Array[Scalar[DTYPE], 3],
    tv: Array[Array[Scalar[DTYPE], 3], 3],
    te: Array[Array[Scalar[DTYPE], 3], 3],
    nunit: Array[Scalar[DTYPE], 3],
    touch: Scalar[DTYPE], pareps: Scalar[DTYPE],
) -> Bool:
    """`clipSegTriPrism`: the middle of the part of a segment over a
    triangle, if there is one."""
    comptime S = Scalar[DTYPE]
    var dir = _sub[DTYPE](v, u)
    var dir2 = _dot[DTYPE](dir, dir)
    var t0 = S(0)
    var t1 = S(1)
    for k in range(3):
        if t0 > t1:
            continue
        var en = _cross[DTYPE](te[k], nunit)
        var en2 = _dot[DTYPE](en, en)
        var num = touch * sqrt(en2) - _dot[DTYPE](en, _sub[DTYPE](u, tv[k]))
        var den = _dot[DTYPE](en, dir)
        if den * den <= pareps * en2 * dir2:
            if num < S(0):
                t0 = S(1)
                t1 = S(0)
        elif den > S(0):
            t1 = min(t1, num / den)
        else:
            t0 = max(t0, num / den)
    if t0 > t1:
        return False
    out = _add_scl[DTYPE](u, dir, (t0 + t1) * S(0.5))
    return True


def _triangle_over[
    DTYPE: DType
](
    mut out: Array[Scalar[DTYPE], 3],
    sv: Array[Array[Scalar[DTYPE], 3], 3],
    tv: Array[Array[Scalar[DTYPE], 3], 3],
    te: Array[Array[Scalar[DTYPE], 3], 3],
    nunit: Array[Scalar[DTYPE], 3],
    touch: Scalar[DTYPE], scale: Scalar[DTYPE],
) -> Bool:
    """`clipTriTriPrism`: the centroid of the part of triangle `sv` over
    triangle `tv`, if there is one; of a part without an area, the middle of
    its two farthest points."""
    comptime S = Scalar[DTYPE]
    comptime V = Array[S, 3]
    var poly = Array[S, 3 * POLY_MAX](fill=S(0))
    for i in range(3):
        for c in range(3):
            poly[3 * i + c] = sv[i][c]
    var n = 3
    for k in range(3):
        var en = _cross[DTYPE](te[k], nunit)
        var slack = touch * sqrt(_dot[DTYPE](en, en))
        var d = Array[S, POLY_MAX](fill=S(0))
        for i in range(n):
            var x = V(fill=S(0))
            for c in range(3):
                x[c] = poly[3 * i + c] - tv[k][c]
            d[i] = _dot[DTYPE](en, x) - slack
        n = _clip[DTYPE](poly, n, d)
    if n <= 0:
        return False
    if n == 1:
        for c in range(3):
            out[c] = poly[c]
        return True
    if n == 2:
        for c in range(3):
            out[c] = (poly[c] + poly[3 + c]) * S(0.5)
        return True

    # triangles about the vertices' mean
    var mid = V(fill=S(0))
    for i in range(n):
        for c in range(3):
            mid[c] = mid[c] + poly[3 * i + c]
    mid = _scaled[DTYPE](mid, S(1) / S(n))
    var area = S(0)
    var cen = V(fill=S(0))
    for i in range(n):
        var j = 0 if i + 1 == n else i + 1
        var a = V(fill=S(0))
        var b = V(fill=S(0))
        for c in range(3):
            a[c] = poly[3 * i + c] - mid[c]
            b[c] = poly[3 * j + c] - mid[c]
        var w = abs(_dot[DTYPE](_cross[DTYPE](a, b), nunit))
        area += w
        for c in range(3):
            cen[c] = cen[c] + w * (mid[c] + poly[3 * i + c] + poly[3 * j + c])
    # an edge two triangles share is a part of width `touch`: no area
    if area > S(16) * scale * touch:
        out = _scaled[DTYPE](cen, S(1) / (S(3) * area))
        return True
    var far = S(-1)
    var ia = 0
    var ib = 0
    for i in range(n):
        for j in range(i + 1, n):
            var d2 = S(0)
            for c in range(3):
                var x = poly[3 * j + c] - poly[3 * i + c]
                d2 += x * x
            if d2 > far:
                far = d2
                ia = i
                ib = j
    for c in range(3):
        out[c] = (poly[3 * ia + c] + poly[3 * ib + c]) * S(0.5)
    return True


def _support_over[
    DTYPE: DType
](
    mut out: Array[Scalar[DTYPE], 3], nrm: Array[Scalar[DTYPE], 3],
    want_max: Bool,
    iv: Array[Array[Scalar[DTYPE], 3], 3],
    rv: Array[Array[Scalar[DTYPE], 3], 3],
    re: Array[Array[Scalar[DTYPE], 3], 3],
    rnunit: Array[Scalar[DTYPE], 3],
    touch: Scalar[DTYPE], pareps: Scalar[DTYPE], scale: Scalar[DTYPE],
) -> Int:
    """`faceSupportWitness`: the point of triangle `iv` farthest along `nrm`
    (or least far) if it is over triangle `rv`; of an edge or a face as far,
    the middle of what is over it. 1, or 0 if none is, or -1 for a number
    that is not finite."""
    comptime S = Scalar[DTYPE]
    var d = Array[S, 3](fill=S(0))
    for i in range(3):
        d[i] = _dot[DTYPE](iv[i], nrm)
    var tie = Array[Int, 3](fill=0)
    var n = 0
    var top = _max3[DTYPE](d[0], d[1], d[2])
    var low = _min3[DTYPE](d[0], d[1], d[2])
    for i in range(3):
        if (want_max and d[i] >= top - touch) or (
            not want_max and d[i] <= low + touch
        ):
            tie[n] = i
            n += 1
    if n == 0:
        return -1
    if n == 1:
        for k in range(3):
            var en = _cross[DTYPE](re[k], rnunit)
            var val = _dot[DTYPE](en, _sub[DTYPE](iv[tie[0]], rv[k]))
            if val > S(0) and val * val > touch * touch * _dot[DTYPE](en, en):
                return 0
        out = iv[tie[0]].copy()
        return 1
    if n == 2:
        return 1 if _segment_over[DTYPE](
            out, iv[tie[0]], iv[tie[1]], rv, re, rnunit, touch, pareps
        ) else 0
    return 1 if _triangle_over[DTYPE](
        out, iv, rv, re, rnunit, touch, scale
    ) else 0


def _segments_closest[
    DTYPE: DType
](
    mut p1: Array[Scalar[DTYPE], 3], mut p2: Array[Scalar[DTYPE], 3],
    pa: Array[Scalar[DTYPE], 3], ea: Array[Scalar[DTYPE], 3], a: Scalar[DTYPE],
    qc: Array[Scalar[DTYPE], 3], ec: Array[Scalar[DTYPE], 3], c: Scalar[DTYPE],
    cross_eps: Scalar[DTYPE],
):
    """`segSegClosest`: the closest points of the segments (pa, pa + ea) and
    (qc, qc + ec); of parallel ones, the middle of where they face."""
    comptime S = Scalar[DTYPE]
    var w0 = _sub[DTYPE](pa, qc)
    var cr = _cross[DTYPE](ea, ec)
    var det = _dot[DTYPE](cr, cr)
    var b = _dot[DTYPE](ea, ec)
    var dd = _dot[DTYPE](ea, w0)
    var ee = _dot[DTYPE](ec, w0)
    var s: S
    var t: S
    if det > cross_eps * a * c:
        s = _clip01[DTYPE](_dot[DTYPE](cr, _cross[DTYPE](ec, w0)) / det)
        t = (b * s + ee) / c
        if t < S(0):
            t = S(0)
            s = _clip01[DTYPE](-dd / a)
        elif t > S(1):
            t = S(1)
            s = _clip01[DTYPE]((b - dd) / a)
    else:
        var s0 = -dd / a
        var s1 = (b - dd) / a
        var lo = max(S(0), min(s0, s1))
        var hi = min(S(1), max(s0, s1))
        if lo <= hi:
            s = (lo + hi) * S(0.5)
        else:
            s = S(0) if s0 < S(0) and s1 < S(0) else S(1)
        t = _clip01[DTYPE]((b * s + ee) / c)
    p1 = _add_scl[DTYPE](pa, ea, s)
    p2 = _add_scl[DTYPE](qc, ec, t)


def _closest_on[
    DTYPE: DType
](
    x: Array[Scalar[DTYPE], 3],
    v: Array[Array[Scalar[DTYPE], 3], 3],
    e: Array[Array[Scalar[DTYPE], 3], 3],
    e2: Array[Scalar[DTYPE], 3], nu: Array[Scalar[DTYPE], 3],
    h: Scalar[DTYPE],
) -> Array[Scalar[DTYPE], 3]:
    """`triClosestWithNormal`: the point of the triangle closest to `x`, `h`
    above its plane."""
    comptime S = Scalar[DTYPE]
    var xp = _add_scl[DTYPE](x, nu, -h)
    var pt = xp.copy()
    var inside = True
    var best = S(0)
    for k in range(3):
        var rel = _sub[DTYPE](xp, v[k])
        if _dot[DTYPE](_cross[DTYPE](e[k], nu), rel) > S(0):
            var cand = _add_scl[DTYPE](
                v[k], e[k], _clip01[DTYPE](_dot[DTYPE](e[k], rel) / e2[k])
            )
            var dif = _sub[DTYPE](xp, cand)
            var d2 = _dot[DTYPE](dif, dif)
            if inside or d2 < best:
                best = d2
                pt = cand.copy()
                inside = False
    return pt^


def _closest_pair[
    DTYPE: DType
](
    mut p1: Array[Scalar[DTYPE], 3], mut p2: Array[Scalar[DTYPE], 3],
    mut out_d2: Scalar[DTYPE],
    p: Array[Array[Scalar[DTYPE], 3], 3],
    e1: Array[Array[Scalar[DTYPE], 3], 3], e1_2: Array[Scalar[DTYPE], 3],
    d_n1: Array[Scalar[DTYPE], 3], n1_2: Scalar[DTYPE],
    n1u: Array[Scalar[DTYPE], 3], inv_n1: Scalar[DTYPE],
    q: Array[Array[Scalar[DTYPE], 3], 3],
    e2: Array[Array[Scalar[DTYPE], 3], 3], e2_2: Array[Scalar[DTYPE], 3],
    g_n2: Array[Scalar[DTYPE], 3], n2_2: Scalar[DTYPE],
    n2u: Array[Scalar[DTYPE], 3], inv_n2: Scalar[DTYPE],
    use_bound: Bool, max_d2: Scalar[DTYPE], cross_eps: Scalar[DTYPE],
) -> Bool:
    """`triTriClosestPair`: the closest pair of points, below `max_d2` if
    `use_bound`."""
    comptime S = Scalar[DTYPE]
    var best = max_d2
    var have = False
    for j in range(3):
        if (use_bound or have) and d_n1[j] * d_n1[j] >= best * n1_2:
            continue
        var pt = _closest_on[DTYPE](q[j], p, e1, e1_2, n1u, d_n1[j] * inv_n1)
        var dif = _sub[DTYPE](q[j], pt)
        var d2 = _dot[DTYPE](dif, dif)
        if (not use_bound and not have) or d2 < best:
            best = d2
            p1 = pt.copy()
            p2 = q[j].copy()
            have = True
    for i in range(3):
        if (use_bound or have) and g_n2[i] * g_n2[i] >= best * n2_2:
            continue
        var qt = _closest_on[DTYPE](p[i], q, e2, e2_2, n2u, g_n2[i] * inv_n2)
        var dif = _sub[DTYPE](qt, p[i])
        var d2 = _dot[DTYPE](dif, dif)
        if (not use_bound and not have) or d2 < best:
            best = d2
            p1 = p[i].copy()
            p2 = qt.copy()
            have = True
    # the insides of the edges: their ends are vertices, done above
    for i in range(3):
        for j in range(3):
            var cr = _cross[DTYPE](e1[i], e2[j])
            var det = _dot[DTYPE](cr, cr)
            if det <= cross_eps * e1_2[i] * e2_2[j]:
                continue
            var w0 = _sub[DTYPE](p[i], q[j])
            var snum = _dot[DTYPE](cr, _cross[DTYPE](e2[j], w0))
            if not (snum > S(0) and snum < det):
                continue
            var s = snum / det
            var t = (
                _dot[DTYPE](e1[i], e2[j]) * s + _dot[DTYPE](e2[j], w0)
            ) / e2_2[j]
            if not (t > S(0) and t < S(1)):
                continue
            var pt = _add_scl[DTYPE](p[i], e1[i], s)
            var qt = _add_scl[DTYPE](q[j], e2[j], t)
            var dif = _sub[DTYPE](qt, pt)
            var d2 = _dot[DTYPE](dif, dif)
            if (not use_bound and not have) or d2 < best:
                best = d2
                p1 = pt.copy()
                p2 = qt.copy()
                have = True
    out_d2 = best
    return have


@always_inline
def _less[
    DTYPE: DType
](
    a: Array[Array[Scalar[DTYPE], 3], 3], r1: Scalar[DTYPE],
    b: Array[Array[Scalar[DTYPE], 3], 3], r2: Scalar[DTYPE],
) -> Bool:
    """`triLess`: by coordinates in order, then by radius."""
    var less = r1 < r2
    var found = False
    for k in range(9):
        var x = a[k // 3][k % 3]
        var y = b[k // 3][k % 3]
        if not found and x != y:
            found = True
            less = x < y
    return less


@always_inline
def _normal_of[
    DTYPE: DType
](
    e: Array[Array[Scalar[DTYPE], 3], 3], l2: Array[Scalar[DTYPE], 3],
    mut longest: Scalar[DTYPE],
) -> Array[Scalar[DTYPE], 3]:
    """The normal from the two shorter edges: a needle's own."""
    var k = 2
    if l2[0] >= l2[1] and l2[0] >= l2[2]:
        k = 0
    elif l2[1] >= l2[2]:
        k = 1
    longest = l2[k]
    return _cross[DTYPE](e[(k + 1) % 3], e[(k + 2) % 3])


def triangle_triangle_contact[
    DTYPE: DType
](
    margin_in: Scalar[DTYPE],
    ta: Array[Array[Scalar[DTYPE], 3], 3],
    ra: Scalar[DTYPE],
    tb: Array[Array[Scalar[DTYPE], 3], 3],
    rb: Scalar[DTYPE],
    mut con: Array[Scalar[DTYPE], CONTACT_REC],
) -> Int:
    """1 and the contact (distance, position, normal from `ta` to `tb`), 0, or
    -1 when the convex routine has to answer."""
    comptime S = Scalar[DTYPE]
    comptime V = Array[S, 3]
    comptime T = Array[V, 3]
    comptime F64 = DTYPE == DType.float64
    comptime TOUCH = S(1e-12) if F64 else S(1e-6)
    comptime PAREPS = S(1e-16) if F64 else S(1e-7)
    comptime CROSSEPS = S(1e-26) if F64 else S(1e-12)
    # how far from the axis' gap a distance of a few `touch` may be: the
    # rounding of float32
    comptime SEPSLACK = S(0) if F64 else S(0.25)
    comptime EDGEBIAS = S(1e-6)
    comptime ZERO = S(0)
    comptime ONE = S(1)
    if (
        not (ra >= ZERO and rb >= ZERO) or not _finite[DTYPE](ra)
        or not _finite[DTYPE](rb) or not _finite[DTYPE](margin_in)
    ):
        return -1

    var swapped = _less[DTYPE](tb, rb, ta, ra)
    var a0 = tb[0].copy() if swapped else ta[0].copy()
    var r1 = rb if swapped else ra
    var r2 = ra if swapped else rb
    var margin = margin_in
    var pad = r1 + r2 + margin

    # from the first vertex; and out of a size where a sixth power of it
    # leaves the format, by a power of two
    var p = T(fill=V(fill=ZERO))
    var q = T(fill=V(fill=ZERO))
    var scale = pad if pad > ZERO else ZERO
    var nan = False
    for i in range(3):
        for k in range(3):
            if i > 0:
                p[i][k] = (tb[i][k] if swapped else ta[i][k]) - a0[k]
            q[i][k] = (ta[i][k] if swapped else tb[i][k]) - a0[k]
            nan = nan or p[i][k] != p[i][k] or q[i][k] != q[i][k]
            scale = max(scale, max(abs(p[i][k]), abs(q[i][k])))
    if nan or not (scale > ZERO) or not _finite[DTYPE](scale):
        return -1
    var s_back = ONE
    if scale > (S(1e4) if F64 else S(1e2)) or scale < (S(1e-4) if F64 else S(1e-2)):
        var inv_s = ONE
        for _ in range(900 if F64 else 120):
            if scale * inv_s >= ONE:
                inv_s *= S(0.5)
            elif scale * inv_s < S(0.5):
                inv_s *= S(2)
        s_back = ONE / inv_s
        for i in range(3):
            p[i] = _scaled[DTYPE](p[i], inv_s)
            q[i] = _scaled[DTYPE](q[i], inv_s)
        r1 *= inv_s
        r2 *= inv_s
        margin *= inv_s
        pad = r1 + r2 + margin
        scale *= inv_s
    var rsum = r1 + r2
    var pad2 = pad * pad if pad > ZERO else ZERO

    # the axis between the centres: most pairs end here
    var cd = V(fill=ZERO)
    for k in range(3):
        cd[k] = q[0][k] + q[1][k] + q[2][k] - p[1][k] - p[2][k]
    var cd2 = _dot[DTYPE](cd, cd)
    if cd2 > ZERO:
        var g = _min3[DTYPE](
            _dot[DTYPE](q[0], cd), _dot[DTYPE](q[1], cd), _dot[DTYPE](q[2], cd)
        ) - _max3[DTYPE](ZERO, _dot[DTYPE](p[1], cd), _dot[DTYPE](p[2], cd))
        if g > ZERO and g * g >= pad2 * cd2:
            return 0

    var e1 = T(fill=V(fill=ZERO))
    var e2 = T(fill=V(fill=ZERO))
    var e1_2 = V(fill=ZERO)
    var e2_2 = V(fill=ZERO)
    for i in range(3):
        e1[i] = _sub[DTYPE](p[(i + 1) % 3], p[i])
        e2[i] = _sub[DTYPE](q[(i + 1) % 3], q[i])
        e1_2[i] = _dot[DTYPE](e1[i], e1[i])
        e2_2[i] = _dot[DTYPE](e2[i], e2[i])
    var long1 = ZERO
    var long2 = ZERO
    var n1 = _normal_of[DTYPE](e1, e1_2, long1)
    var n1_2 = _dot[DTYPE](n1, n1)
    if not (n1_2 > PAREPS * long1 * long1):
        return -1
    var n2 = _normal_of[DTYPE](e2, e2_2, long2)
    var n2_2 = _dot[DTYPE](n2, n2)
    if not (n2_2 > PAREPS * long2 * long2):
        return -1

    # the two planes
    var d_n1 = V(fill=ZERO)
    for j in range(3):
        d_n1[j] = _dot[DTYPE](q[j], n1)
    var d1_min = _min3[DTYPE](d_n1[0], d_n1[1], d_n1[2])
    var d1_max = _max3[DTYPE](d_n1[0], d_n1[1], d_n1[2])
    if d1_min > ZERO and d1_min * d1_min >= pad2 * n1_2:
        return 0
    if d1_max < ZERO and d1_max * d1_max >= pad2 * n1_2:
        return 0
    var c2 = _dot[DTYPE](q[0], n2)
    var g_n2 = V(fill=-c2)
    g_n2[1] = _dot[DTYPE](p[1], n2) - c2
    g_n2[2] = _dot[DTYPE](p[2], n2) - c2
    var g2_min = _min3[DTYPE](g_n2[0], g_n2[1], g_n2[2])
    var g2_max = _max3[DTYPE](g_n2[0], g_n2[1], g_n2[2])
    if g2_max < ZERO and g2_max * g2_max >= pad2 * n2_2:
        return 0
    if g2_min > ZERO and g2_min * g2_min >= pad2 * n2_2:
        return 0

    var touch = TOUCH * scale
    var touch2 = touch * touch
    var inv_n1 = ONE / sqrt(n1_2)
    var inv_n2 = ONE / sqrt(n2_2)
    var n1u = _scaled[DTYPE](n1, inv_n1)
    var n2u = _scaled[DTYPE](n2, inv_n2)

    # the best way out so far; kind 0 by the first normal, 1 by the second, 2
    # by two edges
    var best_gap = d1_min * inv_n1
    var best = n1u.copy()
    var kind = 0
    if -d1_max * inv_n1 > best_gap:
        best_gap = -d1_max * inv_n1
        best = _scaled[DTYPE](n1u, S(-1))
    if -g2_max * inv_n2 > best_gap:
        best_gap = -g2_max * inv_n2
        best = n2u.copy()
        kind = 1
    if g2_min * inv_n2 > best_gap:
        best_gap = g2_min * inv_n2
        best = _scaled[DTYPE](n2u, S(-1))
        kind = 1
    if best_gap >= pad:
        return 0

    var p1 = V(fill=ZERO)
    var p2 = V(fill=ZERO)
    var nrm = best.copy()
    var dist = ZERO
    var separated = best_gap > touch
    var done = False
    if separated:
        # over each other
        var wit = V(fill=ZERO)
        var over = _support_over[DTYPE](
            wit, best, False, q, p, e1, n1u, touch, PAREPS, scale
        ) if kind == 0 else _support_over[DTYPE](
            wit, best, True, p, q, e2, n2u, touch, PAREPS, scale
        )
        if over > 0:
            var h: S
            if kind == 0:
                p2 = wit.copy()
                h = _dot[DTYPE](p2, best)
                p1 = _add_scl[DTYPE](p2, best, -h)
            else:
                p1 = wit.copy()
                h = _dot[DTYPE](q[0], best) - _dot[DTYPE](p1, best)
                p2 = _add_scl[DTYPE](p1, best, h)
            dist = h - rsum
            if dist >= margin:
                return 0
            done = True

    if not done:
        var face_gap = best_gap
        var ee_gap = face_gap - touch
        var ee_nrm = V(fill=ZERO)
        var ee_p1 = V(fill=ZERO)
        var ee_p2 = V(fill=ZERO)
        var have_ee = False
        var best_p1 = V(fill=ZERO)
        var best_p2 = V(fill=ZERO)
        var sep_gap = best_gap
        var sep_nrm = best.copy()

        # beside each other, in the plane of one: across its edges
        for m in range(6):
            if separated:
                continue
            var k = m % 3
            var en: V
            var g: S
            var l2: S
            if m < 3:
                en = _cross[DTYPE](e1[k], n1u)
                g = _min3[DTYPE](
                    _dot[DTYPE](en, q[0]), _dot[DTYPE](en, q[1]),
                    _dot[DTYPE](en, q[2]),
                ) - _dot[DTYPE](en, p[k])
                l2 = e1_2[k]
            else:
                en = _cross[DTYPE](e2[k], n2u)
                g = _min3[DTYPE](
                    _dot[DTYPE](en, p[0]), _dot[DTYPE](en, p[1]),
                    _dot[DTYPE](en, p[2]),
                ) - _dot[DTYPE](en, q[k])
                l2 = e2_2[k]
            if g > ZERO:
                if g * g >= pad2 * l2:
                    return 0
                if g * g > touch2 * l2:
                    var inv = ONE / sqrt(l2)
                    separated = True
                    sep_gap = g * inv
                    sep_nrm = _scaled[DTYPE](en, inv if m < 3 else -inv)

        # two edges
        var face_bias = face_gap + EDGEBIAS * max(-face_gap, ZERO) + touch
        for ij in range(9):
            var i = ij // 3
            var j = ij % 3
            var ax = _cross[DTYPE](e1[i], e2[j])
            var ax2 = _dot[DTYPE](ax, ax)
            var parallel = ax2 <= CROSSEPS * e1_2[i] * e2_2[j]
            if parallel:
                # the way from one edge to the other: to separate only
                if separated or not (e1_2[i] > ZERO):
                    continue
                var diff = _sub[DTYPE](q[j], p[i])
                ax = _add_scl[DTYPE](
                    diff, e1[i], -_dot[DTYPE](diff, e1[i]) / e1_2[i]
                )
                ax2 = _dot[DTYPE](ax, ax)
                if not (ax2 > touch2):
                    continue
            var a_0 = _dot[DTYPE](ax, p[i])
            var a_1 = _dot[DTYPE](ax, p[(i + 1) % 3])
            var a_o = _dot[DTYPE](ax, p[(i + 2) % 3])
            var b_0 = _dot[DTYPE](ax, q[j])
            var b_1 = _dot[DTYPE](ax, q[(j + 1) % 3])
            var b_o = _dot[DTYPE](ax, q[(j + 2) % 3])
            var ae_min = min(a_0, a_1)
            var ae_max = max(a_0, a_1)
            var be_min = min(b_0, b_1)
            var be_max = max(b_0, b_1)
            var gpos_raw = min(b_o, be_min) - max(a_o, ae_max)
            var gneg_raw = min(a_o, ae_min) - max(b_o, be_max)
            var gmax = max(gpos_raw, gneg_raw)
            if gmax > ZERO:
                if gmax * gmax >= pad2 * ax2:
                    return 0
                if gmax * gmax > touch2 * ax2 and (
                    not separated or gmax * gmax > sep_gap * sep_gap * ax2
                ):
                    var inv = ONE / sqrt(ax2)
                    separated = True
                    sep_gap = gmax * inv
                    sep_nrm = _scaled[DTYPE](
                        ax, inv if gpos_raw >= gneg_raw else -inv
                    )
            if separated or parallel:
                continue

            var thresh = face_bias if kind != 2 else best_gap
            var gate = min(thresh, ee_gap)
            if gate > ZERO:
                if gmax <= ZERO or gmax * gmax <= gate * gate * ax2:
                    continue
            elif gmax < ZERO and gmax * gmax >= gate * gate * ax2:
                continue
            var inv = ONE / sqrt(ax2)
            var gpos = gpos_raw * inv
            var gneg = gneg_raw * inv
            if gpos >= pad or gneg >= pad:
                return 0
            # is each edge the end of its triangle along the axis, one way and
            # the other
            var x1 = (ae_min - a_o) * inv
            var x2 = (b_o - be_max) * inv
            var pos_ee = x1 >= -touch and x2 >= -touch and gpos > ee_gap
            var pos_best = x1 > touch and x2 > touch and gpos > thresh
            x1 = (a_o - ae_max) * inv
            x2 = (be_min - b_o) * inv
            var neg_ee = x1 >= -touch and x2 >= -touch and gneg > ee_gap
            var neg_best = x1 > touch and x2 > touch and gneg > thresh
            if not (pos_ee or pos_best or neg_ee or neg_best):
                continue
            # and do they cross, seen along it
            var c1 = V(fill=ZERO)
            var c2_ = V(fill=ZERO)
            _segments_closest[DTYPE](
                c1, c2_, p[i], e1[i], e1_2[i], q[j], e2[j], e2_2[j], CROSSEPS
            )
            var nu = _scaled[DTYPE](ax, inv)
            var ed = _sub[DTYPE](c2_, c1)
            var et = _add_scl[DTYPE](ed, nu, -_dot[DTYPE](ed, nu))
            if _dot[DTYPE](et, et) > S(16) * touch2:
                continue
            if pos_ee:
                ee_gap = gpos
                ee_nrm = nu.copy()
                ee_p1 = c1.copy()
                ee_p2 = c2_.copy()
                have_ee = True
            if pos_best:
                best_gap = gpos
                best = nu.copy()
                best_p1 = c1.copy()
                best_p2 = c2_.copy()
                kind = 2
                thresh = best_gap
            if neg_ee and gneg > ee_gap:
                ee_gap = gneg
                ee_nrm = _scaled[DTYPE](nu, S(-1))
                ee_p1 = c1.copy()
                ee_p2 = c2_.copy()
                have_ee = True
            if neg_best and gneg > thresh:
                best_gap = gneg
                best = _scaled[DTYPE](nu, S(-1))
                best_p1 = c1.copy()
                best_p2 = c2_.copy()
                kind = 2

        if separated:
            var d2 = ZERO
            if not _closest_pair[DTYPE](
                p1, p2, d2, p, e1, e1_2, d_n1, n1_2, n1u, inv_n1,
                q, e2, e2_2, g_n2, n2_2, n2u, inv_n2, True, pad2, CROSSEPS,
            ):
                return 0
            var dst = sqrt(d2)
            dist = dst - rsum
            if dist >= margin:
                return 0
            if dst > touch and not (
                dst <= S(10) * touch
                and dst - sep_gap <= S(1e-2) * dst + SEPSLACK * touch
            ):
                nrm = _scaled[DTYPE](_sub[DTYPE](p2, p1), ONE / dst)
            else:
                nrm = sep_nrm.copy()
        else:
            dist = best_gap - rsum
            if dist >= margin:
                return 0
            nrm = best.copy()
            if kind == 2:
                p1 = best_p1.copy()
                p2 = best_p2.copy()
            else:
                var wit = V(fill=ZERO)
                var over = _support_over[DTYPE](
                    wit, nrm, False, q, p, e1, n1u, touch, PAREPS, scale
                ) if kind == 0 else _support_over[DTYPE](
                    wit, nrm, True, p, q, e2, n2u, touch, PAREPS, scale
                )
                if over < 0:
                    return -1
                if over > 0:
                    if kind == 0:
                        p2 = wit.copy()
                        p1 = _add_scl[DTYPE](p2, nrm, -_dot[DTYPE](p2, nrm))
                    else:
                        p1 = wit.copy()
                        var h = _dot[DTYPE](q[0], nrm) - _dot[DTYPE](p1, nrm)
                        p2 = _add_scl[DTYPE](p1, nrm, h)
                elif have_ee:
                    dist = ee_gap - rsum
                    if dist >= margin:
                        return 0
                    nrm = ee_nrm.copy()
                    p1 = ee_p1.copy()
                    p2 = ee_p2.copy()
                else:
                    var d2 = ZERO
                    _ = _closest_pair[DTYPE](
                        p1, p2, d2, p, e1, e1_2, d_n1, n1_2, n1u, inv_n1,
                        q, e2, e2_2, g_n2, n2_2, n2u, inv_n2, False, ZERO,
                        CROSSEPS,
                    )

    var at = V(fill=ZERO)
    for k in range(3):
        at[k] = a0[k] + s_back * (p1[k] + p2[k] + (r1 - r2) * nrm[k]) * S(0.5)
    if swapped:
        nrm = _scaled[DTYPE](nrm, S(-1))
    _rec(con, 0, dist * s_back, at, nrm)
    return 1
