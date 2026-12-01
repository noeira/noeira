"""A geom against one triangle of a 2D flex (a shell): `engine_collision_flex.c`.

The triangle has the flex's radius (a thick triangle); the geom is a sphere,
a box or a capsule. Each routine APPENDS its contacts to `out` (at most
five), `normal` from the geom to the flex, `vert` the triangle's index:

  * `sphere_triangle` (`sphereTriangle`): the point of the triangle closest
    to the centre (`mjc_triWeights`), one contact;
  * `box_triangle` (`boxTriangle`): each triangle vertex inside the box
    grown by the margin and the radius, on the face of least penetration;
    then each box corner as a sphere of radius 0 against the triangle;
  * `capsule_triangle` (`capsuleTriangle`): both end spheres against the
    triangle; then each triangle vertex against the axis, inside the
    segment.

`mat` is the geom's rotation, ROW-major (`geom_xmat`). Gate:
`tests/physics3d/test_flex_shell_contact_vs_mujoco.mojo`.
"""

from std.math import abs, sqrt

from .collide import FlexContact
from .elem import tri_weights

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
    mut out: List[FlexContact[DTYPE]],
) -> Int:
    comptime S = Scalar[DTYPE]
    var len_ = half_length
    var p1 = Array[S, 3](fill=S(0))
    var p2 = Array[S, 3](fill=S(0))
    p1[0] = pos[0] + mat[2] * -len_
    p1[1] = pos[1] + mat[5] * -len_
    p1[2] = pos[2] + mat[8] * -len_
    p2[0] = pos[0] + mat[2] * len_
    p2[1] = pos[1] + mat[5] * len_
    p2[2] = pos[2] + mat[8] * len_
    var cnt = 0
    cnt += sphere_triangle[DTYPE](elem, margin, p1, radius, t1, t2, t3, rt, out)
    cnt += sphere_triangle[DTYPE](elem, margin, p2, radius, t1, t2, t3, rt, out)
    var ab = Array[S, 3](fill=S(0))
    for k in range(3):
        ab[k] = p2[k] - p1[k]
    for i in range(3):
        var v = Array[S, 3](fill=S(0))
        for k in range(3):
            v[k] = t1[k] if i == 0 else (t2[k] if i == 1 else t3[k])
        var vec = Array[S, 3](fill=S(0))
        for k in range(3):
            vec[k] = v[k] - p1[k]
        var t = (vec[0] * ab[0] + vec[1] * ab[1] + vec[2] * ab[2]) / (S(4) * len_ * len_)
        if t <= S(_MINVAL) or t >= S(1) - S(_MINVAL):
            continue
        var closest = Array[S, 3](fill=S(0))
        for k in range(3):
            closest[k] = p1[k] + ab[k] * t
        for k in range(3):
            vec[k] = v[k] - closest[k]
        var dist = _normalize[DTYPE](vec)
        if dist > radius + rt + margin:
            continue
        var cpos = Array[S, 3](fill=S(0))
        for k in range(3):
            cpos[k] = closest[k] + v[k]
        for k in range(3):
            cpos[k] += vec[k] * (radius - rt)
        for k in range(3):
            cpos[k] = cpos[k] * S(0.5)
        out.append(
            FlexContact[DTYPE](
                elem, dist - radius - rt, cpos[0], cpos[1], cpos[2], vec[0], vec[1], vec[2],
            )
        )
        cnt += 1
    return cnt
