"""A geom against one triangle of a 2D flex (a shell): `engine_collision_flex.c`.

The triangle has the flex's radius (a thick triangle); the geom is a sphere,
a box or a capsule. Each routine APPENDS its contacts to `out`, `normal`
from the geom to the flex, `vert` the triangle's index:

  * `sphere_triangle` (`sphereTriangle`): the point of the triangle closest
    to the centre (`mjc_triWeights`), one contact;
  * `box_triangle` (`boxTriangle`): each triangle vertex inside the box
    grown by the margin and the radius, on the face of least penetration;
    then each box corner as a sphere of radius 0 against the triangle;
  * `capsule_triangle` (`capsuleTriangle`, as of MuJoCo 4.1): every pair of
    closest features while the axis is off the triangle, the smallest way
    out when it goes through (`capsule_triangle_contacts`).

`mat` is the geom's rotation, ROW-major (`geom_xmat`). Gates:
`tests/physics3d/test_flex_capsule_triangle_vs_mujoco.mojo` for the capsule;
`test_flex_shell_step_vs_mujoco.mojo` for the three, in steps.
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
    mut out: List[FlexContact[DTYPE]],
) -> Int:
    comptime S = Scalar[DTYPE]
    var cnt = 0
    for i in range(3):
        var v = Array[S, 3](fill=S(0))
        for k in range(3):
            v[k] = t1[k] if i == 0 else (t2[k] if i == 1 else t3[k])
        var diff = Array[S, 3](fill=S(0))
        for k in range(3):
            diff[k] = v[k] - pos[k]
        # `mju_mulMatTVec3`: local[c] = sum_r mat[3 r + c] diff[r]
        var local = Array[S, 3](fill=S(0))
        for c in range(3):
            local[c] = mat[c] * diff[0] + mat[3 + c] * diff[1] + mat[6 + c] * diff[2]
        var maxaxis = 0
        var maxval = abs(local[0]) - size[0]
        for j in range(1, 3):
            var val = abs(local[j]) - size[j]
            if val > maxval:
                maxval = val
                maxaxis = j
        if maxval - rt > margin:
            continue
        var inside = True
        for j in range(3):
            if abs(local[j]) > size[j] + margin + rt:
                inside = False
                break
        if not inside:
            continue
        var nl = Array[S, 3](fill=S(0))
        nl[maxaxis] = S(1) if local[maxaxis] > S(0) else S(-1)
        var nrm = Array[S, 3](fill=S(0))
        for r in range(3):
            nrm[r] = mat[3 * r] * nl[0] + mat[3 * r + 1] * nl[1] + mat[3 * r + 2] * nl[2]
        var dist = maxval - rt
        var offset = rt + dist * S(0.5)
        out.append(
            FlexContact[DTYPE](
                elem, dist, v[0] - nrm[0] * offset, v[1] - nrm[1] * offset,
                v[2] - nrm[2] * offset, nrm[0], nrm[1], nrm[2],
            )
        )
        cnt += 1
    for i in range(8):
        var vec = Array[S, 3](fill=S(0))
        vec[0] = size[0] if (i & 1) != 0 else -size[0]
        vec[1] = size[1] if (i & 2) != 0 else -size[1]
        vec[2] = size[2] if (i & 4) != 0 else -size[2]
        var corner = Array[S, 3](fill=S(0))
        for r in range(3):
            corner[r] = mat[3 * r] * vec[0] + mat[3 * r + 1] * vec[1] + mat[3 * r + 2] * vec[2]
        for r in range(3):
            corner[r] += pos[r]
        cnt += sphere_triangle[DTYPE](elem, margin, corner, S(0), t1, t2, t3, rt, out)
    return cnt


comptime CAPSULE_TRIANGLE_MAX = 8  # two ends, three vertices, three edges
comptime CAPSULE_TRIANGLE_REC = 7  # distance, position, normal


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
    mut con: Array[Scalar[DTYPE], CAPSULE_TRIANGLE_MAX * CAPSULE_TRIANGLE_REC],
) -> Int:
    """MuJoCo 4.1's `capsuleTriangle` (`630212fbb`), for the host and for the
    towel's kernels: the number of contacts, each `CAPSULE_TRIANGLE_REC`
    numbers of `con`, the normal from the capsule to the triangle.

    APART: every closest feature pair, that is each end of the axis with the
    triangle, each vertex and each edge with the inside of the axis. (Until
    4.0.1 the edges were missing: a capsule fell through a cloth between its
    vertices.) An edge shared with a neighbour is left to that one when it
    would push the capsule from the neighbour's side.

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
            if dst > touch and has_nbr[k] and valid and d1 * d2 <= S(0):
                # from the neighbour's side: its contact, not this one's
                var side = S(0)
                for j in range(3):
                    side += dif[j] * (nbr[3 * k + j] - t1[j] - q[j])
                if side < S(0):
                    continue
            if dst <= touch and valid:
                through = True
                p_touch = p.copy()
                continue
            if dst <= rbound:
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
        con,
    )
    for i in range(n):
        var b = CAPSULE_TRIANGLE_REC * i
        out.append(
            FlexContact[DTYPE](
                elem, con[b], con[b + 1], con[b + 2], con[b + 3],
                con[b + 4], con[b + 5], con[b + 6],
            )
        )
    return n
