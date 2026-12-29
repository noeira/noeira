"""A box against one tetrahedron of a soft body, in closed form.

`box_tetrahedron` is `boxTetrahedron` of MuJoCo 4.2
(`engine_collision_flex.c`, `b1f9d2216`): one contact at the most, or -1 for a
flat tetrahedron, which goes to the convex routine as every pair did until 4.1
(`flex/convex.convex_tetrahedron`).

Everything is in the box's frame. The axes that may separate the two are the
box's three, the tetrahedron's four faces' and the eighteen of an edge of one
and an edge of the other. Apart, the answer is the closest pair of points:
tried first where it usually is (a vertex over the box, a corner over a face),
then over the box's edges and the faces. Through each other, it is the axis of
least overlap, a face's rather than two edges' unless the edges' is better by
more than a rounding, and the point is the middle of what lies on the other
along it.

Gate: `tests/physics3d/test_flex_triangle_colliders_vs_mujoco42.mojo`.
"""

from std.math import abs, sqrt

from ..collision.collision_primitives import seg_weights
from .collide import FlexContact
from .elem import (
    _add_scl,
    _cross,
    _dot,
    _pt,
    _seg_triangle,
    _sub,
    _tet_edge,
    _tet_faces,
    tri_weights,
)
from .interp import FLEX_MINVAL
from .tri import POLY_MAX, _clip


@always_inline
def _within[
    DTYPE: DType
](x: Scalar[DTYPE], s: Scalar[DTYPE]) -> Scalar[DTYPE]:
    return max(-s, min(s, x))


@always_inline
def _side[DTYPE: DType](n: Scalar[DTYPE], s: Scalar[DTYPE]) -> Scalar[DTYPE]:
    return s if n >= Scalar[DTYPE](0) else -s


@always_inline
def _cut[
    DTYPE: DType
](
    mut t0: Scalar[DTYPE], mut t1: Scalar[DTYPE],
    num: Scalar[DTYPE], den: Scalar[DTYPE],
):
    """Keep of a segment the part where `t den <= num`; none is t0 > t1."""
    if t0 > t1:
        return
    if abs(den) <= Scalar[DTYPE](FLEX_MINVAL):
        if num < Scalar[DTYPE](0):
            t0 = Scalar[DTYPE](1)
            t1 = Scalar[DTYPE](0)
    elif den > Scalar[DTYPE](0):
        t1 = min(t1, num / den)
    else:
        t0 = max(t0, num / den)


def _over_rectangle[
    DTYPE: DType
](
    mut out: Array[Scalar[DTYPE], 2], tied: Array[Scalar[DTYPE], 8], n_in: Int,
    sa: Scalar[DTYPE], sb: Scalar[DTYPE],
) -> Bool:
    """`clipPolyRect2D`: the mean of the corners of the part of a polygon
    inside a rectangle, if there is one."""
    comptime S = Scalar[DTYPE]
    var buf = Array[S, 16](fill=S(0))
    for i in range(2 * n_in):
        buf[i] = tied[i]
    var n = n_in
    for side in range(4):
        var ax = side // 2
        var s = S(-1) if side % 2 == 0 else S(1)
        var lim = sa if ax == 0 else sb
        var nxt = Array[S, 16](fill=S(0))
        var m = 0
        for i in range(n):
            if m >= 8:
                continue
            var j = (i + 1) % n
            var d0 = s * buf[2 * i + ax] - lim
            var d1 = s * buf[2 * j + ax] - lim
            if d0 <= S(0):
                nxt[2 * m] = buf[2 * i]
                nxt[2 * m + 1] = buf[2 * i + 1]
                m += 1
            if ((d0 < S(0) and d1 > S(0)) or (d0 > S(0) and d1 < S(0))) and m < 8:
                var t = d0 / (d0 - d1)
                for c in range(2):
                    nxt[2 * m + c] = buf[2 * i + c] + t * (
                        buf[2 * j + c] - buf[2 * i + c]
                    )
                m += 1
        buf = nxt.copy()
        n = m
    if n <= 0:
        return False
    out[0] = S(0)
    out[1] = S(0)
    for i in range(n):
        out[0] = out[0] + buf[2 * i]
        out[1] = out[1] + buf[2 * i + 1]
    out[0] = out[0] / S(n)
    out[1] = out[1] / S(n)
    return True


def _segment_in_rectangle[
    DTYPE: DType
](
    mut t0: Scalar[DTYPE], mut t1: Scalar[DTYPE], tied: Array[Scalar[DTYPE], 8],
    sa: Scalar[DTYPE], sb: Scalar[DTYPE],
):
    comptime S = Scalar[DTYPE]
    t0 = S(0)
    t1 = S(1)
    for side in range(4):
        var ax = side // 2
        var s = S(-1) if side % 2 == 0 else S(1)
        _cut[DTYPE](
            t0, t1, (sa if ax == 0 else sb) - s * tied[ax],
            s * (tied[2 + ax] - tied[ax]),
        )


def _side_plane[
    DTYPE: DType
](
    a: Array[Scalar[DTYPE], 3], b: Array[Scalar[DTYPE], 3],
    opposite: Array[Scalar[DTYPE], 3], nrm: Array[Scalar[DTYPE], 3],
) -> Array[Scalar[DTYPE], 3]:
    """The normal, out of the face, of the plane through its edge (a, b) and
    along the face's own normal."""
    var edge = _sub[DTYPE](b, a)
    var side = _cross[DTYPE](edge, nrm)
    if _dot[DTYPE](side, _sub[DTYPE](opposite, a)) > Scalar[DTYPE](0):
        side = _cross[DTYPE](nrm, edge)
    return side^


def box_tetrahedron[
    DTYPE: DType
](
    pos: Array[Scalar[DTYPE], 3],
    mat: Array[Scalar[DTYPE], 9],
    size: Array[Scalar[DTYPE], 3],
    vert: Array[Scalar[DTYPE], 12],
    rt: Scalar[DTYPE],
    margin: Scalar[DTYPE],
    mut con: FlexContact[DTYPE],
) -> Int:
    """1 and the contact in `con` (`vert` untouched), its normal from the box
    to the tetrahedron, 0, or -1 when the convex routine has to answer. `rt`
    is the flex's radius; `mat` is row-major."""
    comptime S = Scalar[DTYPE]
    comptime V = Array[S, 3]
    comptime F64 = DTYPE == DType.float64
    comptime TOUCH = S(1e-12) if F64 else S(1e-6)
    comptime PAREPS = S(1e-16) if F64 else S(1e-7)
    comptime EDGEBIAS = S(1e-6)
    comptime ZERO = S(0)
    var pad = margin + rt

    @always_inline
    def emit(
        mut con: FlexContact[DTYPE], dist: S, nloc: V, ploc: V
    ) {imm pos, imm mat} -> Int:
        con.dist = dist
        con.nx = mat[0] * nloc[0] + mat[1] * nloc[1] + mat[2] * nloc[2]
        con.ny = mat[3] * nloc[0] + mat[4] * nloc[1] + mat[5] * nloc[2]
        con.nz = mat[6] * nloc[0] + mat[7] * nloc[1] + mat[8] * nloc[2]
        con.px = mat[0] * ploc[0] + mat[1] * ploc[1] + mat[2] * ploc[2] + pos[0]
        con.py = mat[3] * ploc[0] + mat[4] * ploc[1] + mat[5] * ploc[2] + pos[1]
        con.pz = mat[6] * ploc[0] + mat[7] * ploc[1] + mat[8] * ploc[2] + pos[2]
        return 1

    var vloc = Array[S, 12](fill=ZERO)
    for i in range(4):
        var dp = _sub[DTYPE](_pt[DTYPE](vert, i), pos)
        for j in range(3):
            vloc[3 * i + j] = mat[j] * dp[0] + mat[3 + j] * dp[1] + mat[6 + j] * dp[2]

    # 1. the box's axes
    var best_gap = S(-1e10)
    var best = V(fill=ZERO)
    var kind = 0
    var best_vi = 0
    var best_fi = 0
    var best_j = 0
    var best_k = 0
    var tmin = V(fill=ZERO)
    var tmax = V(fill=ZERO)
    for j in range(3):
        var imin = 0
        var imax = 0
        for i in range(1, 4):
            if vloc[3 * i + j] < vloc[3 * imin + j]:
                imin = i
            if vloc[3 * i + j] > vloc[3 * imax + j]:
                imax = i
        tmin[j] = vloc[3 * imin + j]
        tmax[j] = vloc[3 * imax + j]
        var gpos = tmin[j] - size[j]
        var gneg = -tmax[j] - size[j]
        if gpos >= pad or gneg >= pad:
            return 0
        if gpos > best_gap:
            best_gap = gpos
            best = V(fill=ZERO)
            best[j] = S(1)
            best_j = j
            best_vi = imin
        if gneg > best_gap:
            best_gap = gneg
            best = V(fill=ZERO)
            best[j] = S(-1)
            best_j = j
            best_vi = imax

    var scale2 = _dot[DTYPE](size, size)
    for i in range(4):
        var x = _pt[DTYPE](vloc, i)
        scale2 = max(scale2, _dot[DTYPE](x, x))
    var touch = TOUCH * sqrt(scale2)

    # 2. the vertex closest to the box, if the rest is behind it
    var vi = -1
    var vd2_best = S(1e10)
    var vp = V(fill=ZERO)
    var vd2 = Array[S, 4](fill=ZERO)
    var any_inside = False
    for i in range(4):
        var x = _pt[DTYPE](vloc, i)
        var p = V(fill=ZERO)
        for c in range(3):
            p[c] = _within[DTYPE](x[c], size[c])
        var dif = _sub[DTYPE](x, p)
        vd2[i] = _dot[DTYPE](dif, dif)
        if vd2[i] <= touch * touch:
            any_inside = True
        if vd2[i] < vd2_best:
            vd2_best = vd2[i]
            vi = i
            vp = p.copy()
    if not any_inside and vi >= 0:
        var x = _pt[DTYPE](vloc, vi)
        var dif = _sub[DTYPE](x, vp)
        var d = sqrt(vd2_best)
        var behind = True
        for i in range(4):
            if i != vi and _dot[DTYPE](
                _sub[DTYPE](_pt[DTYPE](vloc, i), x), dif
            ) < -(touch * d):
                behind = False
        if behind:
            var dist = d - rt
            if dist >= margin:
                return 0
            var nloc = V(fill=ZERO)
            for c in range(3):
                nloc[c] = dif[c] / d
            # an edge or a face as close: its middle
            var n = 1
            for i in range(4):
                if i != vi and vd2[i] - vd2_best <= touch * (S(2) * d + touch):
                    for c in range(3):
                        vp[c] = vp[c] + _within[DTYPE](vloc[3 * i + c], size[c])
                    n += 1
            if n > 1:
                var inv = S(1) / S(n)
                for c in range(3):
                    vp[c] = vp[c] * inv
            return emit(con, dist, nloc, _add_scl[DTYPE](vp, nloc, dist / S(2)))

    # 3. the tetrahedron's faces
    var fnrm = Array[S, 12](fill=ZERO)
    var foff = Array[S, 4](fill=ZERO)
    var rbox = Array[S, 4](fill=ZERO)
    if not _tet_faces[DTYPE](vloc, fnrm, foff):
        return -1
    for i in range(4):
        rbox[i] = (
            abs(fnrm[3 * i]) * size[0] + abs(fnrm[3 * i + 1]) * size[1]
            + abs(fnrm[3 * i + 2]) * size[2]
        )
        var gap = -foff[i] - rbox[i]
        if gap >= pad:
            return 0
        # a face flat on the box's is as good as the box's axis: MuJoCo keeps
        # the axis, and in float32 the rounding must not take the other
        if gap > best_gap + (ZERO if F64 else touch):
            best_gap = gap
            for c in range(3):
                best[c] = -fnrm[3 * i + c]
            kind = 1
            best_fi = i
    var face_gap = best_gap

    # 4. two edges
    for k in range(6):
        var e = _sub[DTYPE](
            _pt[DTYPE](vloc, _tet_edge(k, 1)), _pt[DTYPE](vloc, _tet_edge(k, 0))
        )
        var e2 = _dot[DTYPE](e, e)
        for j in range(3):
            var a = (j + 1) % 3
            var b = (j + 2) % 3
            var axa = -e[b]
            var axb = e[a]
            var n2 = axa * axa + axb * axb
            if n2 <= PAREPS * e2:
                continue
            var rb = abs(axa) * size[a] + abs(axb) * size[b]
            var lo = axa * vloc[a] + axb * vloc[b]
            var hi = lo
            for i in range(1, 4):
                var proj = axa * vloc[3 * i + a] + axb * vloc[3 * i + b]
                lo = min(lo, proj)
                hi = max(hi, proj)
            var gpos_raw = lo - rb
            var gneg_raw = -hi - rb
            var gmax = max(gpos_raw, gneg_raw)
            var thresh = best_gap
            if kind != 2 and face_gap < ZERO:
                thresh = best_gap + EDGEBIAS * (-face_gap)
            var check = min(thresh, pad)
            if check > ZERO:
                if gmax <= ZERO or gmax * gmax < check * check * n2:
                    continue
            elif gmax < ZERO and gmax * gmax > check * check * n2:
                continue
            var inv = S(1) / sqrt(n2)
            var gpos = gpos_raw * inv
            var gneg = gneg_raw * inv
            if gpos >= pad or gneg >= pad:
                return 0
            if gpos > thresh:
                best_gap = gpos
                best[j] = ZERO
                best[a] = axa * inv
                best[b] = axb * inv
                kind = 2
                best_j = j
                best_k = k
                thresh = best_gap
            if gneg > thresh:
                best_gap = gneg
                best[j] = ZERO
                best[a] = -axa * inv
                best[b] = -axb * inv
                kind = 2
                best_j = j
                best_k = k

    # the tetrahedron's corners as far along the box's axis as the farthest
    var a = (best_j + 1) % 3
    var b = (best_j + 2) % 3
    var s = best[best_j]
    var low = s * vloc[3 * best_vi + best_j]
    var tied = Array[S, 8](fill=ZERO)
    var ntie = 0
    if kind == 0:
        for i in range(4):
            if s * vloc[3 * i + best_j] <= low + touch:
                tied[2 * ntie] = vloc[3 * i + a]
                tied[2 * ntie + 1] = vloc[3 * i + b]
                ntie += 1

    if best_gap > ZERO:
        # 5. apart
        if kind == 0:
            var cen = Array[S, 2](fill=ZERO)
            var over = False
            if ntie == 1 or ntie == 4:
                cen[0] = vloc[3 * best_vi + a]
                cen[1] = vloc[3 * best_vi + b]
                over = abs(cen[0]) <= size[a] and abs(cen[1]) <= size[b]
            elif ntie == 2:
                var t0 = ZERO
                var t1 = S(1)
                _segment_in_rectangle[DTYPE](t0, t1, tied, size[a], size[b])
                if t0 <= t1:
                    var tm = (t0 + t1) / S(2)
                    cen[0] = tied[0] + tm * (tied[2] - tied[0])
                    cen[1] = tied[1] + tm * (tied[3] - tied[1])
                    over = True
            elif ntie == 3:
                over = _over_rectangle[DTYPE](cen, tied, 3, size[a], size[b])
            if over:
                var dist = best_gap - rt
                if dist >= margin:
                    return 0
                var pb = V(fill=ZERO)
                pb[best_j] = s * size[best_j]
                pb[a] = cen[0]
                pb[b] = cen[1]
                return emit(con, dist, best, _add_scl[DTYPE](pb, best, dist / S(2)))

        var pad2 = pad * pad
        var have = vi >= 0 and vd2_best < pad2
        var best_d2 = vd2_best if have else pad2
        var pbest = vp.copy()
        var qbest = V(fill=ZERO)
        if have:
            qbest = _pt[DTYPE](vloc, vi)

        # the box's deepest corner against each face
        var found = False
        for i in range(4):
            if found or rbox[i] <= foff[i] - touch:
                continue
            var corner = V(fill=ZERO)
            for c in range(3):
                corner[c] = -_side[DTYPE](fnrm[3 * i + c], size[c])
            var t0 = _pt[DTYPE](vloc, (i + 1) % 4)
            var t1 = _pt[DTYPE](vloc, (i + 2) % 4)
            var t2 = _pt[DTYPE](vloc, (i + 3) % 4)
            var w = tri_weights[DTYPE](corner, t0, t1, t2)
            var q = V(fill=ZERO)
            for c in range(3):
                q[c] = w[0] * t0[c] + w[1] * t1[c] + w[2] * t2[c]
            var dif = _sub[DTYPE](q, corner)
            var d2 = _dot[DTYPE](dif, dif)
            if d2 < best_d2:
                best_d2 = d2
                have = True
                pbest = corner.copy()
                qbest = q.copy()
            if d2 > touch * touch:
                var d = sqrt(d2)
                var ok = True
                for c in range(3):
                    if not (dif[c] * corner[c] >= -(TOUCH * d) * size[c]):
                        ok = False
                for m in range(4):
                    if _dot[DTYPE](
                        _sub[DTYPE](_pt[DTYPE](vloc, m), q), dif
                    ) < -(touch * d):
                        ok = False
                if ok:
                    if d2 >= pad2:
                        return 0
                    best_d2 = d2
                    have = True
                    pbest = corner.copy()
                    qbest = q.copy()
                    found = True

        # every edge of the box against the faces it is out of
        if not found:
            for i in range(4):
                if rbox[i] <= foff[i] - touch:
                    continue
                var fn_ = _pt[DTYPE](fnrm, i)
                var t0 = _pt[DTYPE](vloc, (i + 1) % 4)
                var t1 = _pt[DTYPE](vloc, (i + 2) % 4)
                var t2 = _pt[DTYPE](vloc, (i + 3) % 4)
                for m in range(12):
                    var ax = m // 4
                    var a1 = (ax + 1) % 3
                    var b1 = (ax + 2) % 3
                    var ea = size[a1] if (m // 2) % 2 == 1 else -size[a1]
                    var eb = size[b1] if m % 2 == 1 else -size[b1]
                    var ga = max(ZERO, max(tmin[a1] - ea, ea - tmax[a1]))
                    var gb = max(ZERO, max(tmin[b1] - eb, eb - tmax[b1]))
                    if ga * ga + gb * gb >= best_d2:
                        continue
                    var e0 = V(fill=ZERO)
                    e0[a1] = ea
                    e0[b1] = eb
                    var e1 = e0.copy()
                    e0[ax] = -size[ax]
                    e1[ax] = size[ax]
                    var d0 = _dot[DTYPE](fn_, e0) - foff[i]
                    var d1 = _dot[DTYPE](fn_, e1) - foff[i]
                    if d0 <= ZERO and d1 <= ZERO:
                        continue
                    var dmin = min(d0, d1)
                    if dmin > ZERO and dmin * dmin >= best_d2:
                        continue
                    var pi = V(fill=ZERO)
                    var qi = V(fill=ZERO)
                    var feature = 0
                    var d2 = _seg_triangle[DTYPE](
                        pi, qi, feature, e0, e1, t0, t1, t2
                    )
                    if d2 < best_d2:
                        best_d2 = d2
                        have = True
                        pbest = pi.copy()
                        qbest = qi.copy()
        if not have:
            return 0
        var d = sqrt(best_d2)
        var dist = d - rt
        if dist >= margin:
            return 0
        var nloc = best.copy()
        if d > touch:
            var inv = S(1) / d
            for c in range(3):
                nloc[c] = (qbest[c] - pbest[c]) * inv
        return emit(con, dist, nloc, _add_scl[DTYPE](pbest, nloc, dist / S(2)))

    # 6. through each other
    var dist = best_gap - rt
    if dist >= margin:
        return 0
    if kind == 0:
        var p = V(fill=ZERO)
        p[best_j] = vloc[3 * best_vi + best_j]
        p[a] = _within[DTYPE](vloc[3 * best_vi + a], size[a])
        p[b] = _within[DTYPE](vloc[3 * best_vi + b], size[b])
        if ntie > 1:
            p[best_j] = s * low
        if ntie == 2:
            var t0 = ZERO
            var t1 = S(1)
            _segment_in_rectangle[DTYPE](t0, t1, tied, size[a], size[b])
            var tm = (t0 + t1) / S(2) if t0 <= t1 else S(0.5)
            p[a] = _within[DTYPE](tied[0] + tm * (tied[2] - tied[0]), size[a])
            p[b] = _within[DTYPE](tied[1] + tm * (tied[3] - tied[1]), size[b])
        elif ntie == 3:
            var cen = Array[S, 2](fill=ZERO)
            if _over_rectangle[DTYPE](cen, tied, 3, size[a], size[b]):
                p[a] = cen[0]
                p[b] = cen[1]
        return emit(con, dist, best, _add_scl[DTYPE](p, best, -(rt + dist / S(2))))
    if kind == 2:
        var e0 = V(fill=ZERO)
        e0[a] = _side[DTYPE](best[a], size[a])
        e0[b] = _side[DTYPE](best[b], size[b])
        var e1 = e0.copy()
        e0[best_j] = -size[best_j]
        e1[best_j] = size[best_j]
        var c0 = _pt[DTYPE](vloc, _tet_edge(best_k, 0))
        var c1 = _pt[DTYPE](vloc, _tet_edge(best_k, 1))
        var w = Array[S, 4](fill=ZERO)
        var nw = seg_weights[DTYPE](
            w, e0[0], e0[1], e0[2], e1[0], e1[1], e1[2],
            c0[0], c0[1], c0[2], c1[0], c1[1], c1[2],
        )
        var t = (w[0] + w[2]) / S(2) if nw == 2 else w[0]
        e0[best_j] = e0[best_j] + t * (e1[best_j] - e0[best_j])
        return emit(con, dist, best, _add_scl[DTYPE](e0, best, dist / S(2)))

    # a face of the tetrahedron: the box's corner, edge or face against it
    var corner = V(fill=ZERO)
    var nzero = 0
    for c in range(3):
        corner[c] = _side[DTYPE](best[c], size[c])
        if abs(best[c]) <= TOUCH:
            nzero += 1
    if nzero > 0:
        var tri = Array[V, 3](fill=V(fill=ZERO))
        for k in range(3):
            tri[k] = _pt[DTYPE](vloc, (best_fi + 1 + k) % 4)
        if nzero == 1:
            var z = 2
            if abs(best[0]) <= TOUCH:
                z = 0
            elif abs(best[1]) <= TOUCH:
                z = 1
            var e0 = corner.copy()
            e0[z] = -size[z]
            var ed = V(fill=ZERO)
            ed[z] = size[z] - e0[z]
            var t0 = ZERO
            var t1 = S(1)
            for k in range(3):
                ref o = tri[(k + 1) % 3]
                var side = _side_plane[DTYPE](o, tri[(k + 2) % 3], tri[k], best)
                _cut[DTYPE](
                    t0, t1, -_dot[DTYPE](side, _sub[DTYPE](e0, o)),
                    _dot[DTYPE](side, ed),
                )
            var tm = (t0 + t1) / S(2) if t0 <= t1 else S(0.5)
            corner = _add_scl[DTYPE](e0, ed, tm)
        else:
            var f = 2
            if abs(best[0]) > TOUCH:
                f = 0
            elif abs(best[1]) > TOUCH:
                f = 1
            var fa = (f + 1) % 3
            var fb = (f + 2) % 3
            var poly = Array[S, 3 * POLY_MAX](fill=ZERO)
            for i in range(4):
                poly[3 * i + f] = corner[f]
                poly[3 * i + fa] = size[fa] if i == 1 or i == 2 else -size[fa]
                poly[3 * i + fb] = size[fb] if i >= 2 else -size[fb]
            var n = 4
            for k in range(3):
                ref o = tri[(k + 1) % 3]
                var side = _side_plane[DTYPE](o, tri[(k + 2) % 3], tri[k], best)
                var d = Array[S, POLY_MAX](fill=ZERO)
                for i in range(n):
                    var x = V(fill=ZERO)
                    for c in range(3):
                        x[c] = poly[3 * i + c] - o[c]
                    d[i] = _dot[DTYPE](side, x)
                n = _clip[DTYPE](poly, n, d)
            if n > 0:
                corner = V(fill=ZERO)
                for i in range(n):
                    for c in range(3):
                        corner[c] = corner[c] + poly[3 * i + c]
                var inv = S(1) / S(n)
                for c in range(3):
                    corner[c] = corner[c] * inv
    return emit(con, dist, best, _add_scl[DTYPE](corner, best, dist / S(2)))
