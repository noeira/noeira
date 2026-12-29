"""A geom against one triangle of a 2D flex (a shell): `engine_collision_flex.c`.

The triangle has the flex's radius (a thick triangle); the geom is a sphere,
a box or a capsule. Each routine APPENDS its contacts to `out`, `normal`
from the geom to the flex, `vert` the triangle's index:

  * `sphere_triangle` (`sphereTriangle`): the point of the triangle closest
    to the centre (`mjc_triWeights`), one contact;
  * `box_triangle` (`boxTriangle`) and `capsule_triangle`
    (`capsuleTriangle`), as of MuJoCo 4.2: every pair of closest features
    while the two are apart, the smallest way out when they are not
    (`box_triangle_contacts`, `capsule_triangle_contacts`).

Neighbouring triangles give the same contact on a vertex or an edge they
share; `flex/dedup.mojo` keeps one.

`mat` is the geom's rotation, ROW-major (`geom_xmat`). Gates:
`tests/physics3d/test_flex_triangle_colliders_vs_mujoco42.mojo` for the box and
the capsule, `test_flex_shell_step_vs_mujoco.mojo` for the three, in steps.
"""

from std.math import abs, sqrt

from .collide import FlexContact
from .elem import tri_weights, _dot, _sub, _cross, _add_scl
from ..collision.collision_primitives import seg_weights

comptime _MINVAL: Float64 = 1e-15


@always_inline
def _normalize[DTYPE: DType](mut v: Array[Scalar[DTYPE], 3]) -> Scalar[DTYPE]:
    """`mju_normalize3`: the norm, and `v` made unit ((1, 0, 0) below
    `mjMINVAL`)."""
    comptime S = Scalar[DTYPE]
    var norm = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if norm < S(_MINVAL):
        v[0] = S(1)
        v[1] = S(0)
        v[2] = S(0)
    else:
        var inv = S(1) / norm
        v[0] *= inv
        v[1] *= inv
        v[2] *= inv
    return norm


def sphere_triangle[
    DTYPE: DType
](
    elem: Int,
    margin: Scalar[DTYPE],
    s: Array[Scalar[DTYPE], 3],
    rs: Scalar[DTYPE],
    t1: Array[Scalar[DTYPE], 3],
    t2: Array[Scalar[DTYPE], 3],
    t3: Array[Scalar[DTYPE], 3],
    rt: Scalar[DTYPE],
    mut out: List[FlexContact[DTYPE]],
) -> Int:
    comptime S = Scalar[DTYPE]
    var rbound = margin + rs + rt
    var w = tri_weights[DTYPE](s, t1, t2, t3)
    var nrm = Array[S, 3](fill=S(0))
    for k in range(3):
        nrm[k] = w[0] * t1[k] + w[1] * t2[k] + w[2] * t3[k]
    for k in range(3):
        nrm[k] = nrm[k] - s[k]
    var dst = _normalize[DTYPE](nrm)
    if dst > rbound:
        return 0
    var dist = dst - rs - rt
    var k = rs + dist / S(2)
    out.append(
        FlexContact[DTYPE](
            elem, dist, s[0] + nrm[0] * k, s[1] + nrm[1] * k, s[2] + nrm[2] * k,
            nrm[0], nrm[1], nrm[2],
        )
    )
    return 1


comptime POLY_MAX = 12  # `mjBOXBOX_MAXVERT`
# three vertices, eight corners, nine edge pairs of which the box may have two
# edges as good: more than MuJoCo ever gives, and under its 50
comptime BOX_TRIANGLE_MAX = 3 + 8 + 18
comptime CONTACT_REC = 7  # distance, position, normal


@always_inline
def _rec[
    DTYPE: DType, N: Int, //
](
    mut con: Array[Scalar[DTYPE], N], cnt: Int, dist: Scalar[DTYPE],
    p: Array[Scalar[DTYPE], 3], nrm: Array[Scalar[DTYPE], 3],
):
    """Contact `cnt`, as it is."""
    var b = CONTACT_REC * cnt
    con[b] = dist
    for k in range(3):
        con[b + 1 + k] = p[k]
        con[b + 4 + k] = nrm[k]


@always_inline
def _rot[
    DTYPE: DType
](
    mat: Array[Scalar[DTYPE], 9], v: Array[Scalar[DTYPE], 3]
) -> Array[Scalar[DTYPE], 3]:
    """`mju_mulMatVec3`."""
    var r = Array[Scalar[DTYPE], 3](fill=Scalar[DTYPE](0))
    for i in range(3):
        r[i] = mat[3 * i] * v[0] + mat[3 * i + 1] * v[1] + mat[3 * i + 2] * v[2]
    return r^


@always_inline
def _rot_t[
    DTYPE: DType
](
    mat: Array[Scalar[DTYPE], 9], v: Array[Scalar[DTYPE], 3]
) -> Array[Scalar[DTYPE], 3]:
    """`mju_mulMatTVec3`."""
    var r = Array[Scalar[DTYPE], 3](fill=Scalar[DTYPE](0))
    for i in range(3):
        r[i] = mat[i] * v[0] + mat[3 + i] * v[1] + mat[6 + i] * v[2]
    return r^


@always_inline
def _corner[
    DTYPE: DType
](i: Int, size: Array[Scalar[DTYPE], 3]) -> Array[Scalar[DTYPE], 3]:
    """Corner `i` of a box: bit k set is the positive side along k."""
    var c = Array[Scalar[DTYPE], 3](fill=Scalar[DTYPE](0))
    c[0] = size[0] if (i & 1) != 0 else -size[0]
    c[1] = size[1] if (i & 2) != 0 else -size[1]
    c[2] = size[2] if (i & 4) != 0 else -size[2]
    return c^


@always_inline
def _on_triangle[
    DTYPE: DType
](
    p: Array[Scalar[DTYPE], 3], v: Array[Array[Scalar[DTYPE], 3], 3]
) -> Array[Scalar[DTYPE], 3]:
    """The point of the triangle closest to `p`."""
    var w = tri_weights[DTYPE](p, v[0], v[1], v[2])
    var q = Array[Scalar[DTYPE], 3](fill=Scalar[DTYPE](0))
    for j in range(3):
        q[j] = w[0] * v[0][j] + w[1] * v[1][j] + w[2] * v[2][j]
    return q^


def _append[
    DTYPE: DType, N: Int, //
](
    elem: Int, con: Array[Scalar[DTYPE], N], n: Int,
    mut out: List[FlexContact[DTYPE]],
):
    for i in range(n):
        var b = CONTACT_REC * i
        out.append(
            FlexContact[DTYPE](
                elem, con[b], con[b + 1], con[b + 2], con[b + 3],
                con[b + 4], con[b + 5], con[b + 6],
            )
        )


def _clip[
    DTYPE: DType
](
    mut poly: Array[Scalar[DTYPE], 3 * POLY_MAX], n: Int,
    d: Array[Scalar[DTYPE], POLY_MAX],
) -> Int:
    """The part of a convex polygon where `d`, given at its `n` vertices and
    linear between them, is not positive (`mjc_clipHalfPlane`, `clipPlane`).
    Returns its number of vertices."""
    comptime ZERO = Scalar[DTYPE](0)
    var out = Array[Scalar[DTYPE], 3 * POLY_MAX](fill=ZERO)
    var m = 0
    for k in range(n):
        var k1 = 0 if k + 1 == n else k + 1
        if d[k] <= ZERO and m < POLY_MAX:
            for j in range(3):
                out[3 * m + j] = poly[3 * k + j]
            m += 1
        if (
            (d[k] < ZERO and d[k1] > ZERO) or (d[k] > ZERO and d[k1] < ZERO)
        ) and m < POLY_MAX:
            var t = d[k] / (d[k] - d[k1])
            for j in range(3):
                out[3 * m + j] = (
                    poly[3 * k + j] + (poly[3 * k1 + j] - poly[3 * k + j]) * t
                )
            m += 1
    for i in range(3 * m):
        poly[i] = out[i]
    return m


def _clip_to_prism[
    DTYPE: DType
](
    v: Array[Array[Scalar[DTYPE], 3], 3], size: Array[Scalar[DTYPE], 3],
    j: Int, mut poly: Array[Scalar[DTYPE], 3 * POLY_MAX],
) -> Int:
    """The triangle inside the prism of the box's faces along axis `j`: the
    four sides only."""
    for i in range(3):
        for k in range(3):
            poly[3 * i + k] = v[i][k]
    var n = 3
    for side in range(4):
        var c = (j + 1 + side // 2) % 3
        var s = Scalar[DTYPE](1 if side % 2 == 0 else -1)
        var d = Array[Scalar[DTYPE], POLY_MAX](fill=Scalar[DTYPE](0))
        for k in range(n):
            d[k] = s * poly[3 * k + c] - size[c]
        n = _clip[DTYPE](poly, n, d)
    return n


def box_triangle_contacts[
    DTYPE: DType
](
    margin: Scalar[DTYPE],
    pos: Array[Scalar[DTYPE], 3],
    mat: Array[Scalar[DTYPE], 9],
    size: Array[Scalar[DTYPE], 3],
    t1: Array[Scalar[DTYPE], 3],
    t2: Array[Scalar[DTYPE], 3],
    t3: Array[Scalar[DTYPE], 3],
    rt: Scalar[DTYPE],
    # as in `capsule_triangle_contacts`
    has_nbr: Array[Bool, 3],
    nbr: Array[Scalar[DTYPE], 9],
    mut con: Array[Scalar[DTYPE], BOX_TRIANGLE_MAX * CONTACT_REC],
) -> Int:
    """MuJoCo 4.2's `boxTriangle` (`d00092529`), for the host and for the
    towel's kernels: the number of contacts, each `CONTACT_REC` numbers of
    `con`, the normal from the box to the triangle.

    APART (some axis separates the box from the triangle without its radius):
    each vertex with the box, each corner with the triangle, each pair of
    edges that face each other.

    TOUCHING: the smallest translation out, among the box's faces, the
    triangle's normal and the pairs of a box edge and a BOUNDARY edge of the
    triangle (through a shared one the box would only enter the next
    triangle). By a face, the contacts are the triangle's outline in the
    face's prism; by the normal, the corners under the triangle, and the
    deepest point if no corner is; by an edge, one point.

    (Until 4.1 a vertex in the box grown by the margin was pushed out by the
    nearest face, whatever the triangle did, and no edge met an edge.)
    """
    comptime S = Scalar[DTYPE]
    comptime V = Array[S, 3]
    comptime F64 = DTYPE == DType.float64
    comptime TOUCH = S(1e-12) if F64 else S(1e-6)
    comptime PAREPS = S(1e-16) if F64 else S(1e-7)
    comptime SGNEPS = S(1e-9) if F64 else S(1e-5)
    comptime DUPEPS = S(1e-14) if F64 else S(1e-10)
    comptime EDGEBIAS = S(1e-6)
    comptime MINVAL = S(_MINVAL)
    comptime BIG = S(1e10)
    comptime ZERO = S(0)
    comptime HALF = S(0.5)
    var rbound = rt + margin

    # the triangle in the box's frame
    var v = Array[V, 3](fill=V(fill=ZERO))
    var scale = max(size[0], max(size[1], size[2]))
    for i in range(3):
        var t = t1.copy() if i == 0 else (t2.copy() if i == 1 else t3.copy())
        v[i] = _rot_t[DTYPE](mat, _sub[DTYPE](t, pos))
        for j in range(3):
            scale = max(scale, abs(v[i][j]))
    var touch = TOUCH * scale

    # Thirteen axes. `maxgap` is over all; the best one is the way out: a face
    # (kind 0), the normal (1), or a pair of edges (2) if it may be one
    var maxgap = -BIG
    var best_gap = -BIG
    var best = V(fill=ZERO)
    best[0] = S(-1)
    var kind = 0
    var best_j = 0
    var best_s = S(-1)
    var best_imin = 0
    var best_a = 0
    var best_k = 0
    for j in range(3):
        for si in range(2):
            var s = S(-1 if si == 0 else 1)
            var imin = 0
            var gmin = s * v[0][j]
            for i in range(1, 3):
                var val = s * v[i][j]
                if val < gmin:
                    gmin = val
                    imin = i
            var gap = gmin - size[j]
            maxgap = max(maxgap, gap)
            if gap > best_gap:
                best_gap = gap
                best = V(fill=ZERO)
                best[j] = s
                best_j = j
                best_s = s
                best_imin = imin
    if maxgap > rbound:
        return 0

    var e1 = _sub[DTYPE](v[1], v[0])
    var e2 = _sub[DTYPE](v[2], v[0])
    var nh = _cross[DTYPE](e1, e2)
    var n2 = _dot[DTYPE](nh, nh)
    var valid = n2 > PAREPS * _dot[DTYPE](e1, e1) * _dot[DTYPE](e2, e2)
    var straddles = False
    if valid:
        var inv = S(1) / sqrt(n2)
        for j in range(3):
            nh[j] = nh[j] * inv
        var rho = size[0] * abs(nh[0]) + size[1] * abs(nh[1]) + size[2] * abs(nh[2])
        var p0 = _dot[DTYPE](nh, v[0])
        var p1 = _dot[DTYPE](nh, v[1])
        var p2 = _dot[DTYPE](nh, v[2])
        var pmin = min(p0, min(p1, p2))
        var pmax = max(p0, max(p1, p2))
        straddles = pmin <= rho and pmax >= -rho
        for si in range(2):
            var gap = -pmax - rho if si == 0 else pmin - rho
            maxgap = max(maxgap, gap)
            # a box level on a flat triangle is a tie, the face's in MuJoCo:
            # float32 must not give it to the normal on a rounding (measured
            # on CUDA, whose fused multiply-adds did: one contact for four)
            if gap > best_gap + (ZERO if F64 else touch):
                best_gap = gap
                for j in range(3):
                    best[j] = -nh[j] if si == 0 else nh[j]
                kind = 1
    if maxgap > rbound:
        return 0
    var face_gap = best_gap
    var face_axis = best.copy()
    var face_kind = kind

    for ak in range(9):
        var a = ak // 3
        var k = ak % 3
        var b = (a + 1) % 3
        var c = (a + 2) % 3
        var f = _sub[DTYPE](v[(k + 2) % 3], v[(k + 1) % 3])
        var axb = -f[c]
        var axc = f[b]
        var ax2 = axb * axb + axc * axc
        if ax2 <= PAREPS * _dot[DTYPE](f, f):
            continue
        var inv = S(1) / sqrt(ax2)
        axb *= inv
        axc *= inv
        var rho = size[b] * abs(axb) + size[c] * abs(axc)
        var pe0 = axb * v[(k + 1) % 3][b] + axc * v[(k + 1) % 3][c]
        var pe1 = axb * v[(k + 2) % 3][b] + axc * v[(k + 2) % 3][c]
        var peo = axb * v[k][b] + axc * v[k][c]
        var pmin = min(peo, min(pe0, pe1))
        var pmax = max(peo, max(pe0, pe1))
        for si in range(2):
            var s = S(-1 if si == 0 else 1)
            var gap = -pmax - rho if si == 0 else pmin - rho
            maxgap = max(maxgap, gap)
            # the edge, not the vertex across from it, must be what the box
            # meets; an edge shared with a neighbour can only separate
            if (not has_nbr[k] or gap > ZERO) and s * (peo - pe0) >= -touch:
                var thresh = best_gap
                if kind != 2 and face_gap < ZERO:
                    thresh = best_gap + EDGEBIAS * (-face_gap)
                if gap > thresh:
                    best_gap = gap
                    best = V(fill=ZERO)
                    best[b] = axb * s
                    best[c] = axc * s
                    kind = 2
                    best_a = a
                    best_k = k
    if maxgap > rbound:
        return 0

    # a face (or the normal) rather than an edge axis next to parallel to it,
    # unless the edge is better by 5 %
    if (
        kind == 2 and _dot[DTYPE](best, face_axis) > S(0.99)
        and best_gap < face_gap + S(0.05) * abs(face_gap) + MINVAL
    ):
        kind = face_kind
        best_gap = face_gap
        best = face_axis.copy()

    var cnt = 0
    if maxgap > touch:
        # apart: the vertices
        for i in range(3):
            var vec = V(fill=ZERO)
            for j in range(3):
                vec[j] = v[i][j] - max(-size[j], min(size[j], v[i][j]))
            var dst = _normalize[DTYPE](vec)
            if dst <= MINVAL or dst > rbound:
                continue
            var dist = dst - rt
            var nrm = _rot[DTYPE](mat, vec)
            var t = t1.copy() if i == 0 else (t2.copy() if i == 1 else t3.copy())
            _rec(con, cnt, dist, _add_scl[DTYPE](t, nrm, -(rt + dist * HALF)), nrm)
            cnt += 1
        # the corners
        for i in range(8):
            var corner = _corner[DTYPE](i, size)
            var dif = _sub[DTYPE](_on_triangle[DTYPE](corner, v), corner)
            var dst = _normalize[DTYPE](dif)
            if dst > rbound:
                continue
            var dist = dst - rt
            var p = _rot[DTYPE](mat, _add_scl[DTYPE](corner, dif, dist * HALF))
            for j in range(3):
                p[j] = p[j] + pos[j]
            _rec(con, cnt, dist, p, _rot[DTYPE](mat, dif))
            cnt += 1
        # the edges, each with the box edge that faces it: both of two when
        # the axis does not say which
        for akbc in range(36):
            var a = akbc // 12
            var k = (akbc // 4) % 3
            var sb = S(1 if (akbc & 2) != 0 else -1)
            var sc = S(1 if (akbc & 1) != 0 else -1)
            var b = (a + 1) % 3
            var c = (a + 2) % 3
            ref te0 = v[(k + 1) % 3]
            ref te1 = v[(k + 2) % 3]
            var f = _sub[DTYPE](te1, te0)
            var axb = -f[c]
            var axc = f[b]
            var ax2 = axb * axb + axc * axc
            if ax2 <= PAREPS * _dot[DTYPE](f, f):
                continue
            var inv = S(1) / sqrt(ax2)
            axb *= inv
            axc *= inv
            if axb * te0[b] + axc * te0[c] < ZERO:
                axb = -axb
                axc = -axc
            if abs(axb) > SGNEPS and (axb > ZERO) != (sb > ZERO):
                continue
            if abs(axc) > SGNEPS and (axc > ZERO) != (sc > ZERO):
                continue
            var be0 = V(fill=ZERO)
            be0[a] = -size[a]
            be0[b] = sb * size[b]
            be0[c] = sc * size[c]
            var be1 = be0.copy()
            be1[a] = size[a]
            var w = Array[S, 4](fill=ZERO)
            var nseg = seg_weights[DTYPE](
                w, be0[0], be0[1], be0[2], be1[0], be1[1], be1[2],
                te0[0], te0[1], te0[2], te1[0], te1[1], te1[2],
            )
            if (
                nseg != 1 or w[0] <= MINVAL or w[0] >= S(1) - MINVAL
                or w[1] <= MINVAL or w[1] >= S(1) - MINVAL
            ):
                continue
            var p = _add_scl[DTYPE](be0, _sub[DTYPE](be1, be0), w[0])
            var q = _add_scl[DTYPE](te0, f, w[1])
            var vec = _sub[DTYPE](q, p)
            if vec[b] * sb < -touch or vec[c] * sc < -touch:
                continue  # not away from this box edge
            var dst = _normalize[DTYPE](vec)
            if dst <= MINVAL or dst > rbound:
                continue
            if has_nbr[k] and valid and straddles:
                # from the neighbour's side: its contact, not this one's
                var other = V(fill=ZERO)
                for j in range(3):
                    other[j] = nbr[3 * k + j] - pos[j]
                other = _sub[DTYPE](_rot_t[DTYPE](mat, other), q)
                if _dot[DTYPE](vec, other) < ZERO:
                    continue
            var dist = dst - rt
            var at = _rot[DTYPE](mat, _add_scl[DTYPE](q, vec, -(rt + dist * HALF)))
            for j in range(3):
                at[j] = at[j] + pos[j]
            _rec(con, cnt, dist, at, _rot[DTYPE](mat, vec))
            cnt += 1
        return cnt

    # touching. A face only has to clear the part of the triangle in its
    # prism, the rest slides past the box: its depth again, and the shallowest
    # against the way out found above
    var poly = Array[S, 3 * POLY_MAX](fill=ZERO)
    var sat_gap = best_gap
    var sat_kind = kind
    var sat_axis = best.copy()
    for j in range(3):
        var n = _clip_to_prism[DTYPE](v, size, j, poly)
        for si in range(2 if n > 0 else 0):
            var s = S(-1 if si == 0 else 1)
            var gmin = s * poly[j]
            for m in range(1, n):
                gmin = min(gmin, s * poly[3 * m + j])
            var gap = gmin - size[j]
            if gap > touch:
                continue
            var prefer = (
                sat_kind == 2 and s * sat_axis[j] > S(0.99)
                and sat_gap < gap + S(0.05) * abs(gap) + MINVAL
            )
            if gap > max(best_gap, sat_gap) or (prefer and best_gap <= sat_gap):
                best_gap = gap
                best = V(fill=ZERO)
                best[j] = s
                kind = 0
                best_j = j
                best_s = s

    var nrm = _rot[DTYPE](mat, best)
    if kind == 0:
        var ax = (best_j + 1) % 3
        var ay = (best_j + 2) % 3
        var n = _clip_to_prism[DTYPE](v, size, best_j, poly)
        var dupe2 = DUPEPS * (size[ax] * size[ax] + size[ay] * size[ay]) + touch * touch
        var kept = Array[Int, POLY_MAX](fill=0)
        for m in range(n):
            var dist = best_s * poly[3 * m + best_j] - size[best_j] - rt
            if dist > margin:
                continue
            # of two above each other, the deepest
            var idx = cnt
            for q in range(cnt):
                var dx = poly[3 * m + ax] - poly[3 * kept[q] + ax]
                var dy = poly[3 * m + ay] - poly[3 * kept[q] + ay]
                if idx == cnt and dx * dx + dy * dy <= dupe2:
                    idx = q
            if idx < cnt:
                if dist >= con[CONTACT_REC * idx]:
                    continue
            else:
                kept[cnt] = m
                cnt += 1
            var p = V(fill=ZERO)
            for k in range(3):
                p[k] = poly[3 * m + k]
            p = _rot[DTYPE](mat, p)
            for k in range(3):
                p[k] = p[k] + pos[k] + nrm[k] * -(rt + dist * HALF)
            _rec(con, idx, dist, p, nrm)
        if cnt == 0 and best_gap - rt <= margin:
            var dist = best_gap - rt
            var t = t1.copy() if best_imin == 0 else (
                t2.copy() if best_imin == 1 else t3.copy()
            )
            _rec(con, 0, dist, _add_scl[DTYPE](t, nrm, -(rt + dist * HALF)), nrm)
            cnt = 1
        return cnt

    if kind == 1:
        var plane = min(
            _dot[DTYPE](best, v[0]),
            min(_dot[DTYPE](best, v[1]), _dot[DTYPE](best, v[2])),
        )
        var hmin = BIG
        for i in range(8):
            var corner = _corner[DTYPE](i, size)
            var h = plane - _dot[DTYPE](best, corner)
            var dist = h - rt
            if dist > margin:
                continue
            var on = _add_scl[DTYPE](corner, best, h)
            var dif = _sub[DTYPE](on, _on_triangle[DTYPE](on, v))
            if _dot[DTYPE](dif, dif) <= touch * touch:
                hmin = min(hmin, h)
                var p = _rot[DTYPE](mat, _add_scl[DTYPE](corner, best, dist * HALF))
                for j in range(3):
                    p[j] = p[j] + pos[j]
                _rec(con, cnt, dist, p, nrm)
                cnt += 1
        if not (cnt == 0 or hmin > best_gap + touch):
            return cnt

        # a box edge or face goes deeper under the triangle than those
        # corners: the deepest point of the faces the normal leaves by, cut to
        # the prism of the triangle; the middle of several as deep
        var side = Array[V, 3](fill=V(fill=ZERO))
        for k in range(3):
            var edge = _sub[DTYPE](v[(k + 2) % 3], v[(k + 1) % 3])
            var opp = _sub[DTYPE](v[k], v[(k + 1) % 3])
            side[k] = _cross[DTYPE](edge, best)
            if _dot[DTYPE](side[k], opp) > ZERO:
                side[k] = _cross[DTYPE](best, edge)
        var fj = 1 if abs(best[1]) > abs(best[0]) + SGNEPS else 0
        if abs(best[2]) > abs(best[fj]) + SGNEPS:
            fj = 2
        var hdeep = BIG
        var deep = V(fill=ZERO)
        var ndeep = 0
        for jj in range(3):
            var j = (fj + jj) % 3
            if abs(best[j]) <= SGNEPS:
                continue
            var ja = (j + 1) % 3
            var jb = (j + 2) % 3
            for i in range(4):
                poly[3 * i + j] = size[j] if best[j] > ZERO else -size[j]
                poly[3 * i + ja] = size[ja] if i == 1 or i == 2 else -size[ja]
                poly[3 * i + jb] = size[jb] if i >= 2 else -size[jb]
            var n = 4
            for k in range(3):
                var d = Array[S, POLY_MAX](fill=ZERO)
                for m in range(n):
                    var sum = ZERO
                    for r in range(3):
                        sum += side[k][r] * (poly[3 * m + r] - v[(k + 1) % 3][r])
                    d[m] = sum
                n = _clip[DTYPE](poly, n, d)
            var h = Array[S, POLY_MAX](fill=ZERO)
            var hface = BIG
            for m in range(n):
                h[m] = plane - (
                    best[0] * poly[3 * m] + best[1] * poly[3 * m + 1]
                    + best[2] * poly[3 * m + 2]
                )
                hface = min(hface, h[m])
            if hface >= hdeep - touch:
                continue
            hdeep = hface
            ndeep = 0
            deep = V(fill=ZERO)
            for m in range(n):
                if h[m] <= hdeep + touch:
                    for r in range(3):
                        deep[r] = deep[r] + poly[3 * m + r]
                    ndeep += 1
        if ndeep > 0 and hdeep < hmin - touch and hdeep - rt <= margin:
            var scl = S(1) / S(ndeep)
            var dist = hdeep - rt
            for r in range(3):
                deep[r] = deep[r] * scl + best[r] * (dist * HALF)
            var p = _rot[DTYPE](mat, deep)
            for j in range(3):
                p[j] = p[j] + pos[j]
            _rec(con, cnt, dist, p, nrm)
            cnt += 1
        elif cnt == 0 and best_gap - rt <= margin:
            var far = V(fill=ZERO)
            for j in range(3):
                far[j] = size[j] if best[j] >= ZERO else -size[j]
            var dist = best_gap - rt
            var p = _rot[DTYPE](mat, _on_triangle[DTYPE](far, v))
            for j in range(3):
                p[j] = p[j] + pos[j] + nrm[j] * -(rt + dist * HALF)
            _rec(con, 0, dist, p, nrm)
            cnt = 1
        return cnt

    # by an edge
    var dist = best_gap - rt
    if dist <= margin:
        var b = (best_a + 1) % 3
        var c = (best_a + 2) % 3
        var be0 = V(fill=ZERO)
        be0[best_a] = -size[best_a]
        be0[b] = size[b] if best[b] >= ZERO else -size[b]
        be0[c] = size[c] if best[c] >= ZERO else -size[c]
        var be1 = be0.copy()
        be1[best_a] = size[best_a]
        ref te0 = v[(best_k + 1) % 3]
        ref te1 = v[(best_k + 2) % 3]
        var w = Array[S, 4](fill=ZERO)
        var nseg = seg_weights[DTYPE](
            w, be0[0], be0[1], be0[2], be1[0], be1[1], be1[2],
            te0[0], te0[1], te0[2], te1[0], te1[1], te1[2],
        )
        var ts = (w[1] + w[3]) * HALF if nseg == 2 else w[1]
        var p = _rot[DTYPE](
            mat, _add_scl[DTYPE](te0, _sub[DTYPE](te1, te0), ts)
        )
        for j in range(3):
            p[j] = p[j] + pos[j] + nrm[j] * -(rt + dist * HALF)
        _rec(con, 0, dist, p, nrm)
        cnt = 1
    return cnt


def box_triangle[
    DTYPE: DType
](
    elem: Int,
    margin: Scalar[DTYPE],
    pos: Array[Scalar[DTYPE], 3],
    mat: Array[Scalar[DTYPE], 9],
    size: Array[Scalar[DTYPE], 3],
    t1: Array[Scalar[DTYPE], 3],
    t2: Array[Scalar[DTYPE], 3],
    t3: Array[Scalar[DTYPE], 3],
    rt: Scalar[DTYPE],
    has_nbr: Array[Bool, 3],
    nbr: Array[Scalar[DTYPE], 9],
    mut out: List[FlexContact[DTYPE]],
) -> Int:
    """`box_triangle_contacts`, appended to `out`."""
    var con = Array[Scalar[DTYPE], BOX_TRIANGLE_MAX * CONTACT_REC](
        fill=Scalar[DTYPE](0)
    )
    var n = box_triangle_contacts[DTYPE](
        margin, pos, mat, size, t1, t2, t3, rt, has_nbr, nbr, con
    )
    _append(elem, con, n, out)
    return n


comptime CAPSULE_TRIANGLE_MAX = 8  # two ends, three vertices, three edges
comptime CAPSULE_TRIANGLE_REC = CONTACT_REC


@always_inline
def _put[
    DTYPE: DType
](
    mut con: Array[Scalar[DTYPE], CAPSULE_TRIANGLE_MAX * CAPSULE_TRIANGLE_REC],
    cnt: Int, dist: Scalar[DTYPE], p: Array[Scalar[DTYPE], 3],
    nrm: Array[Scalar[DTYPE], 3], radius: Scalar[DTYPE],
    t1: Array[Scalar[DTYPE], 3],
):
    """`capsuleContact`: at point `p` of the axis, given from `t1`."""
    var b = CAPSULE_TRIANGLE_REC * cnt
    con[b] = dist
    for k in range(3):
        con[b + 1 + k] = (
            p[k] + nrm[k] * (radius + Scalar[DTYPE](0.5) * dist) + t1[k]
        )
        con[b + 4 + k] = nrm[k]


@always_inline
def _put_between[
    DTYPE: DType
](
    mut con: Array[Scalar[DTYPE], CAPSULE_TRIANGLE_MAX * CAPSULE_TRIANGLE_REC],
    cnt: Int, dst: Scalar[DTYPE], p: Array[Scalar[DTYPE], 3],
    q: Array[Scalar[DTYPE], 3], nrm: Array[Scalar[DTYPE], 3],
    radius: Scalar[DTYPE], rt: Scalar[DTYPE], t1: Array[Scalar[DTYPE], 3],
):
    """Between `p` of the axis and `q` of the triangle, `dst` apart."""
    var b = CAPSULE_TRIANGLE_REC * cnt
    con[b] = dst - radius - rt
    for k in range(3):
        con[b + 1 + k] = (
            (p[k] + q[k] + nrm[k] * (radius - rt)) * Scalar[DTYPE](0.5) + t1[k]
        )
        con[b + 4 + k] = nrm[k]


@always_inline
def _closest[
    DTYPE: DType
](
    p: Array[Scalar[DTYPE], 3], u1: Array[Scalar[DTYPE], 3],
    u2: Array[Scalar[DTYPE], 3],
) -> Array[Scalar[DTYPE], 3]:
    """`triClosest`: the closest point to `p` of the triangle (0, u1, u2)."""
    var u0 = Array[Scalar[DTYPE], 3](fill=Scalar[DTYPE](0))
    var w = tri_weights[DTYPE](p, u0, u1, u2)
    var q = Array[Scalar[DTYPE], 3](fill=Scalar[DTYPE](0))
    for j in range(3):
        q[j] = w[1] * u1[j] + w[2] * u2[j]
    return q^


def _seg_touches_triangle[
    DTYPE: DType
](
    a: Array[Scalar[DTYPE], 3], b: Array[Scalar[DTYPE], 3],
    c: Array[Scalar[DTYPE], 3], e: Array[Scalar[DTYPE], 3],
    v: Array[Scalar[DTYPE], 3], edge_dst: Scalar[DTYPE],
    touch_rel: Scalar[DTYPE], pareps: Scalar[DTYPE],
) -> Bool:
    """`segTouchesTri`: does the segment (a, b) touch the triangle (c, e, v),
    to the rounding `capsule_triangle_contacts` counts as touching;
    `edge_dst` is how far it is from the edge (c, e)."""
    comptime S = Scalar[DTYPE]
    comptime V = Array[S, 3]
    var u1 = _sub[DTYPE](e, c)
    var u2 = _sub[DTYPE](v, c)
    var ends = Array[V, 2](fill=_sub[DTYPE](a, c))
    ends[1] = _sub[DTYPE](b, c)
    var ab = _sub[DTYPE](b, a)
    var uu1 = _dot[DTYPE](u1, u1)
    var uu2 = _dot[DTYPE](u2, u2)
    var nh = _cross[DTYPE](u1, u2)
    var n2 = _dot[DTYPE](nh, nh)
    if n2 <= pareps * uu1 * uu2:
        return False
    var touch = touch_rel * sqrt(
        max(
            max(uu1, uu2),
            max(_dot[DTYPE](ends[0], ends[0]), _dot[DTYPE](ends[1], ends[1])),
        )
    )
    if edge_dst <= touch:
        return True
    var inv = S(1) / sqrt(n2)
    for j in range(3):
        nh[j] = nh[j] * inv
    var d = Array[S, 2](fill=_dot[DTYPE](nh, ends[0]))
    d[1] = _dot[DTYPE](nh, ends[1])
    if min(d[0], d[1]) > touch or max(d[0], d[1]) < -touch:
        return False
    var touch2 = touch * touch
    var hit = False
    # through its inside
    if d[0] * d[1] < S(0):
        var x = _add_scl[DTYPE](ends[0], ab, d[0] / (d[0] - d[1]))
        var dx = _sub[DTYPE](x, _closest[DTYPE](x, u1, u2))
        hit = _dot[DTYPE](dx, dx) <= touch2
    # an end on it
    for i in range(2):
        if not hit and abs(d[i]) <= touch:
            var dif = _sub[DTYPE](_closest[DTYPE](ends[i], u1, u2), ends[i])
            hit = _dot[DTYPE](dif, dif) <= touch2
    # across one of its two other edges
    for i in range(2):
        if hit:
            continue
        var c0 = V(fill=S(0))
        if i == 1:
            c0 = u1.copy()
        var w = Array[S, 4](fill=S(0))
        var n = seg_weights[DTYPE](
            w, ends[0][0], ends[0][1], ends[0][2],
            ends[1][0], ends[1][1], ends[1][2],
            c0[0], c0[1], c0[2], u2[0], u2[1], u2[2],
        )
        for r in range(n):
            var p = _add_scl[DTYPE](ends[0], ab, w[2 * r])
            var q = _add_scl[DTYPE](c0, _sub[DTYPE](u2, c0), w[2 * r + 1])
            var dif = _sub[DTYPE](q, p)
            hit = hit or _dot[DTYPE](dif, dif) <= touch2
    return hit


def capsule_triangle_contacts[
    DTYPE: DType
](
    margin: Scalar[DTYPE],
    pos: Array[Scalar[DTYPE], 3],
    axis: Array[Scalar[DTYPE], 3],
    radius: Scalar[DTYPE],
    half_length: Scalar[DTYPE],
    t1: Array[Scalar[DTYPE], 3],
    t2: Array[Scalar[DTYPE], 3],
    t3: Array[Scalar[DTYPE], 3],
    rt: Scalar[DTYPE],
    # per edge (t2 t3), (t3 t1), (t1 t2): is there a triangle on the other
    # side of it, and where that one's third vertex is
    has_nbr: Array[Bool, 3],
    nbr: Array[Scalar[DTYPE], 9],
    # per edge: is that triangle one this capsule may touch, and if so is
    # this one the first of the two (`FlexShell.own`)
    active: Array[Bool, 3],
    own: Array[Bool, 3],
    mut con: Array[Scalar[DTYPE], CAPSULE_TRIANGLE_MAX * CAPSULE_TRIANGLE_REC],
) -> Int:
    """MuJoCo 4.2's `capsuleTriangle` (`630212fbb` in 4.1, `779336de3`), for
    the host and for the towel's kernels: the number of contacts, each `CAPSULE_TRIANGLE_REC`
    numbers of `con`, the normal from the capsule to the triangle.

    APART: every closest feature pair, that is each end of the axis with the
    triangle, each vertex and each edge with the inside of the axis. (Until
    4.0.1 the edges were missing: a capsule fell through a cloth between its
    vertices.) An edge shared with a neighbour gives one contact, the first
    triangle's, and none if the axis goes through the neighbour. (4.1 gave one
    on each side.)

    TOUCHING, the axis through the triangle: the smallest translation out,
    along the triangle's normal or across one of its BOUNDARY edges; through a
    shared one the capsule would only enter the next triangle.

    Coordinates are taken from `t1`, and what counts as touching is relative
    to their size, looser in float32 (MuJoCo's own `mjUSESINGLE` values).
    """
    comptime S = Scalar[DTYPE]
    comptime V = Array[S, 3]
    comptime TOUCH = S(1e-12) if DTYPE == DType.float64 else S(1e-6)
    comptime PAREPS = S(1e-16) if DTYPE == DType.float64 else S(1e-7)
    comptime MINVAL = S(_MINVAL)
    var rbound = radius + rt + margin
    var rel = _sub[DTYPE](pos, t1)
    var a = _add_scl[DTYPE](rel, axis, -half_length)
    var b = _add_scl[DTYPE](rel, axis, half_length)
    var ab = _sub[DTYPE](b, a)
    var u1 = _sub[DTYPE](t2, t1)
    var u2 = _sub[DTYPE](t3, t1)
    var vert = Array[V, 3](fill=V(fill=S(0)))
    for j in range(3):
        vert[1][j] = u1[j]
        vert[2][j] = u2[j]
    var ends = Array[V, 2](fill=V(fill=S(0)))
    for j in range(3):
        ends[0][j] = a[j]
        ends[1][j] = b[j]

    var uu1 = _dot[DTYPE](u1, u1)
    var uu2 = _dot[DTYPE](u2, u2)
    var scale2 = max(max(uu1, uu2), max(_dot[DTYPE](a, a), _dot[DTYPE](b, b)))
    var touch = TOUCH * sqrt(scale2)

    # the triangle's normal, and out if the axis is beyond its slab
    var nh = _cross[DTYPE](u1, u2)
    var n2 = _dot[DTYPE](nh, nh)
    var valid = n2 > PAREPS * uu1 * uu2
    var d1 = S(0)
    var d2 = S(0)
    if valid:
        var inv = S(1) / sqrt(n2)
        for j in range(3):
            nh[j] = nh[j] * inv
        d1 = _dot[DTYPE](nh, a)
        d2 = _dot[DTYPE](nh, b)
        if min(d1, d2) > rbound or max(d1, d2) < -rbound:
            return 0

    var ab2 = _dot[DTYPE](ab, ab)
    var is_seg = ab2 > MINVAL
    var nends = 2 if is_seg else 1

    # does the axis cross the triangle's inside
    var through = False
    var p_touch = a.copy()
    if valid and is_seg and d1 * d2 < S(0):
        var x = _add_scl[DTYPE](a, ab, d1 / (d1 - d2))
        var dx = _sub[DTYPE](x, _closest[DTYPE](x, u1, u2))
        if _dot[DTYPE](dx, dx) <= touch * touch:
            through = True
            p_touch = x.copy()

    # apart. The first feature found to touch, within rounding, has no
    # direction of its own: it sends to the second part, and is its witness
    var cnt = 0
    var apart = not through
    var range_ = max(rbound, touch)
    var range2 = range_ * range_
    if apart:
        for i in range(nends):
            if through:
                continue
            var dif = _sub[DTYPE](_closest[DTYPE](ends[i], u1, u2), ends[i])
            if _dot[DTYPE](dif, dif) > range2:
                continue
            var dst = _normalize[DTYPE](dif)
            if dst <= touch and valid:
                through = True
                p_touch = ends[i].copy()
                continue
            if dst <= rbound:
                _put[DTYPE](
                    con, cnt, dst - radius - rt, ends[i], dif, radius, t1
                )
                cnt += 1
        for i in range(3 if is_seg else 0):
            if through:
                continue
            var t = _dot[DTYPE](_sub[DTYPE](vert[i], a), ab) / ab2
            if t <= MINVAL or t >= S(1) - MINVAL:
                continue
            var p = _add_scl[DTYPE](a, ab, t)
            var dif = _sub[DTYPE](vert[i], p)
            if _dot[DTYPE](dif, dif) > range2:
                continue
            var dst = _normalize[DTYPE](dif)
            if dst <= touch and valid:
                through = True
                p_touch = p.copy()
                continue
            if dst <= rbound:
                _put_between[DTYPE](con, cnt, dst, p, vert[i], dif, radius, rt, t1)
                cnt += 1
        for k in range(3 if is_seg else 0):
            if through:
                continue
            var c = vert[(k + 1) % 3].copy()
            var e = vert[(k + 2) % 3].copy()
            var w = Array[S, 4](fill=S(0))
            var n = seg_weights[DTYPE](
                w, a[0], a[1], a[2], b[0], b[1], b[2],
                c[0], c[1], c[2], e[0], e[1], e[2],
            )
            if (
                n != 1 or w[0] <= MINVAL or w[0] >= S(1) - MINVAL
                or w[1] <= MINVAL or w[1] >= S(1) - MINVAL
            ):
                continue
            var p = _add_scl[DTYPE](a, ab, w[0])
            var q = _add_scl[DTYPE](c, _sub[DTYPE](e, c), w[1])
            var dif = _sub[DTYPE](q, p)
            if _dot[DTYPE](dif, dif) > range2:
                continue
            var dst = _normalize[DTYPE](dif)
            if dst <= touch and valid:
                through = True
                p_touch = p.copy()
                continue
            if dst <= rbound:
                if has_nbr[k] and active[k]:
                    if not own[k]:
                        continue
                    var vn = V(fill=S(0))
                    for j in range(3):
                        vn[j] = nbr[3 * k + j] - t1[j]
                    if _seg_touches_triangle[DTYPE](
                        a, b, c, e, vn, dst, TOUCH, PAREPS
                    ):
                        continue
                _put_between[DTYPE](con, cnt, dst, p, q, dif, radius, rt, t1)
                cnt += 1
        if not through:
            return cnt
        cnt = 0

    # touching: out along the normal, to one side or the other
    var depth_pos = max(d1, d2)
    var depth_neg = -min(d1, d2)
    var best = depth_pos
    var nrm = nh.copy()
    var near_a = d1 >= d2
    if depth_neg <= depth_pos:
        best = depth_neg
        for j in range(3):
            nrm[j] = -nh[j]
        near_a = d1 <= d2
    # or across a boundary edge, which must do better by a bias: the normal
    # keeps both ends of the capsule
    var win = -1
    var face_depth = best
    for k in range(3 if is_seg else 0):
        if has_nbr[k]:
            continue
        var c = vert[(k + 1) % 3].copy()
        var ed = _sub[DTYPE](vert[(k + 2) % 3], c)
        var ax = _cross[DTYPE](ab, ed)
        var ax2 = _dot[DTYPE](ax, ax)
        if ax2 <= PAREPS * ab2 * _dot[DTYPE](ed, ed):
            continue
        var inv = S(1) / sqrt(ax2)
        for j in range(3):
            ax[j] = ax[j] * inv
        if _dot[DTYPE](ax, _sub[DTYPE](vert[k], c)) < S(0):
            for j in range(3):
                ax[j] = -ax[j]
        var s_max = max(_dot[DTYPE](ax, a), _dot[DTYPE](ax, b))
        var t_min = min(
            _dot[DTYPE](ax, vert[0]),
            min(_dot[DTYPE](ax, u1), _dot[DTYPE](ax, u2)),
        )
        var dk = s_max - t_min
        var bias = S(0.05) if abs(_dot[DTYPE](ax, nh)) > S(0.99) else S(1e-6)
        if dk < face_depth - max(bias * abs(face_depth), touch) and dk < best:
            best = dk
            nrm = ax.copy()
            win = k

    var dist = -best - radius - rt
    if win < 0 and abs(d1 - d2) <= touch:
        # flat on the triangle: the ends that are over it, or where it touches
        if dist <= margin:
            for i in range(nends):
                var dif = _sub[DTYPE](_closest[DTYPE](ends[i], u1, u2), ends[i])
                dif = _add_scl[DTYPE](dif, nh, -_dot[DTYPE](dif, nh))
                if _dot[DTYPE](dif, dif) <= touch * touch:
                    _put[DTYPE](con, cnt, dist, ends[i], nrm, radius, t1)
                    cnt += 1
            if cnt == 0:
                _put[DTYPE](con, cnt, dist, p_touch, nrm, radius, t1)
                cnt += 1
        return cnt

    var p = a.copy() if near_a else b.copy()
    if win >= 0:
        var c = vert[(win + 1) % 3].copy()
        var e = vert[(win + 2) % 3].copy()
        var w = Array[S, 4](fill=S(0))
        var n = seg_weights[DTYPE](
            w, a[0], a[1], a[2], b[0], b[1], b[2],
            c[0], c[1], c[2], e[0], e[1], e[2],
        )
        p = _add_scl[DTYPE](a, ab, S(0.5) * (w[0] + w[2]) if n == 2 else w[0])
    if dist <= margin:
        _put[DTYPE](con, cnt, dist, p, nrm, radius, t1)
        cnt += 1
    if win < 0 and is_seg:
        # and the other end, if it is on the side the capsule leaves by
        var other = b.copy() if near_a else a.copy()
        var dif = _sub[DTYPE](_closest[DTYPE](other, u1, u2), other)
        var dst = _normalize[DTYPE](dif)
        if dst <= touch:
            dif = nrm.copy()
        if dst <= rbound and _dot[DTYPE](dif, nrm) > S(0):
            _put[DTYPE](con, cnt, dst - radius - rt, other, dif, radius, t1)
            cnt += 1
    return cnt


def capsule_triangle[
    DTYPE: DType
](
    elem: Int,
    margin: Scalar[DTYPE],
    pos: Array[Scalar[DTYPE], 3],
    mat: Array[Scalar[DTYPE], 9],
    radius: Scalar[DTYPE],
    half_length: Scalar[DTYPE],
    t1: Array[Scalar[DTYPE], 3],
    t2: Array[Scalar[DTYPE], 3],
    t3: Array[Scalar[DTYPE], 3],
    rt: Scalar[DTYPE],
    has_nbr: Array[Bool, 3],
    nbr: Array[Scalar[DTYPE], 9],
    active: Array[Bool, 3],
    own: Array[Bool, 3],
    mut out: List[FlexContact[DTYPE]],
) -> Int:
    """`capsule_triangle_contacts`, appended to `out`."""
    comptime S = Scalar[DTYPE]
    var axis = Array[S, 3](fill=S(0))
    for r in range(3):
        axis[r] = mat[3 * r + 2]
    var con = Array[S, CAPSULE_TRIANGLE_MAX * CAPSULE_TRIANGLE_REC](fill=S(0))
    var n = capsule_triangle_contacts[DTYPE](
        margin, pos, axis, radius, half_length, t1, t2, t3, rt, has_nbr, nbr,
        active, own, con,
    )
    _append(elem, con, n, out)
    return n
