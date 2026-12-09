"""A shell's self-collision candidates, on the host: MuJoCo's midphase for a
flex against itself (`mj_collision`'s "flex self-collisions",
engine_collision_driver.c, MuJoCo 4.0.1), for a 2D flex that is not
interpolated.

WHICH PATH. `selfcollide="auto"` (the default) on a 2D flex with a BVH,
which the compiler gives every non-interpolated flex, is the SAP path
(`mj_collideFlexSAPPairs`), as is `"sap"`; `"narrow"` (and any mode with the
midphase disabled) is the direct path, every pair `e1 < e2` in order. `"bvh"`
is a tree walk whose pairs are sorted, not built here.

THE SAP (`mj_SAP`), and what decides the order of the contacts:

- Each element's box is `flexelem_aabb`: the middle of its vertices'
  extremes per axis, and half their spread plus the flex's radius.
- The sweep axis is the largest of the flex's BVH root box (`bvh_aabb_dyn`
  of the flex's first node), ties to the later axis (`>` twice).
- ⚠ THE SWEEP SORTS ON `float` VALUES: `(float)x_min`, `(float)x_max`. At
  equal values a box's start comes before any box's end, so two boxes that
  touch along the sweep axis overlap; the sort is stable (`mjSORT`, a merge
  of insertion-sorted runs), so equal keys keep the elements' order.
- An element entering the sweep pairs with every element in the active list,
  in the list's order, unless the two boxes are apart on one of the other
  two axes (strictly, in double). The pair is (active one, entering one):
  MuJoCo's `e1 = elid[hi], e2 = elid[lo]`, element 1 being object 1 of the
  convex routine and side 0 of the contact.
- An element leaving the sweep is removed from the active list keeping the
  others' order (`memmove`).

THE ROOT BOX here is the union of the elements' boxes, computed directly;
MuJoCo's is the same union reduced through its tree as centres and half
sizes, which can differ in the last bit. Only a tie between two axes of the
root box could tell them apart (an exactly square sheet lying in a
coordinate plane), and that ordering changes no contact, only their order.

THE NARROW PHASE'S OWN FILTERS (`mjc_ElemElem`), applied to every candidate:
the two boxes must overlap (`filterBox`, margin 0 for a self-collision, and
not strictly apart on any axis), and no vertex of one may be on the body of a
vertex of the other: triangles that share a vertex never collide, and
neither do two triangles each with a pinned vertex (both on the world).
`sap_pairs` applies them as it sweeps and keeps only the pairs that pass
them, in the sweep's order: a filter is a test of the pair alone, so this
is the order MuJoCo reaches the convex routine in. On D0's towel 336 of the
SAP's 2469 candidates pass; filtering them afterwards cost about 60 us a
step. The direct path filters with `elem_pair_kept`.

Gate: `tests/physics3d/test_flex_shell_self_vs_mujoco.mojo`.
"""


from std.math import abs

comptime SELF_NONE: Int = 0
comptime SELF_NARROW: Int = 1
comptime SELF_BVH: Int = 2
comptime SELF_SAP: Int = 3
comptime SELF_AUTO: Int = 4
"""`mjtFlexSelf`, as `flex_selfcollide` holds it."""


def elem_aabbs[
    DTYPE: DType
](
    elem: List[Int],
    nelem: Int,
    xpos: List[Scalar[DTYPE]],
    radius: Scalar[DTYPE],
    mut aabb: List[Scalar[DTYPE]],
):
    """`flexelem_aabb` of each triangle: centre, then half size + radius,
    six numbers each."""
    comptime S = Scalar[DTYPE]
    aabb = List[S](length=6 * nelem, fill=S(0))
    for e in range(nelem):
        var v0 = elem[3 * e]
        for j in range(3):
            var lo = xpos[3 * v0 + j]
            var hi = lo
            for i in range(1, 3):
                var x = xpos[3 * elem[3 * e + i] + j]
                # `mju_min(xmin, value)`, `mju_max(xmax, value)`
                lo = lo if lo < x else x
                hi = hi if hi > x else x
            aabb[6 * e + j] = S(0.5) * (hi + lo)
            aabb[6 * e + 3 + j] = S(0.5) * (hi - lo) + radius


def sap_axis[DTYPE: DType](aabb: List[Scalar[DTYPE]], nelem: Int) -> Int:
    """The largest axis of the elements' union box, as `mj_collideFlexSAPPairs`
    picks it from the root's half sizes."""
    comptime S = Scalar[DTYPE]
    var sz = Array[S, 3](fill=S(0))
    for j in range(3):
        var lo = aabb[j] - aabb[3 + j]
        var hi = aabb[j] + aabb[3 + j]
        for e in range(1, nelem):
            var a = aabb[6 * e + j] - aabb[6 * e + 3 + j]
            var b = aabb[6 * e + j] + aabb[6 * e + 3 + j]
            lo = lo if lo < a else a
            hi = hi if hi > b else b
        sz[j] = S(0.5) * (hi - lo)
    if sz[0] > sz[1] and sz[0] > sz[2]:
        return 0
    return 1 if sz[1] > sz[2] else 2


@always_inline
def _key_less(va: Float32, ma: Int, ia: Int, vb: Float32, mb: Int, ib: Int) -> Bool:
    """`SAPcmp` made total by the position (what a stable sort keeps)."""
    if va < vb:
        return True
    if va > vb:
        return False
    if ma != mb:
        return ma < mb
    return ia < ib


def elem_bodies(elem: List[Int], nelem: Int, vert_body: List[Int], mut ebody: List[Int]):
    """Each element's three vertex bodies, contiguous (`3 e + i`)."""
    ebody.resize(3 * nelem, 0)
    var ep = elem.unsafe_ptr()
    var vp = vert_body.unsafe_ptr()
    var bp = ebody.unsafe_ptr()
    for k in range(3 * nelem):
        bp[unsafe_offset=k] = vp[unsafe_offset=ep[unsafe_offset=k]]


def sap_pairs[
    DTYPE: DType
](
    aabb: List[Scalar[DTYPE]],
    nelem: Int,
    axis: Int,
    # `elem_bodies`
    ebody: List[Int],
    mut pairs: List[Int],
    mut order: List[Int],
    # scratch: the elements' bounds, the active list
    mut box: List[Scalar[DTYPE]],
    mut active: List[Int],
):
    """`mj_SAP` on the elements' boxes along `axis`, then `mjc_ElemElem`'s
    filters (`elem_pair_kept`'s): the pairs that reach the convex routine,
    in MuJoCo's order, as `(e1, e2)` flattened into `pairs` (cleared first).

    `order` holds the last call's sorted bounds ON THIS AXIS (the caller
    keeps one per axis) and gets this call's. The
    key (`_key_less`: value, start before end, then position) is a strict
    total order, so the sorted sequence is unique and does not depend on
    the algorithm. An insertion sort from the last order finds it in about
    one pass when the sheet moved little (a merge sort from scratch cost
    75 us a step on D0's 392 triangles). Any other `order` (the first call,
    another element count) starts from the identity."""
    pairs.clear()
    if nelem < 2:
        return
    # entry k: element k // 2, its start (even k) or its end (odd k)
    var n2 = 2 * nelem
    var ap6 = aabb.unsafe_ptr()
    var val = List[Float32](length=n2, fill=Float32(0))
    var vp = val.unsafe_ptr()
    for e in range(nelem):
        var c = ap6[unsafe_offset=6 * e + axis]
        var h = ap6[unsafe_offset=6 * e + 3 + axis]
        vp[unsafe_offset=2 * e] = Float32(Float64(c - h))
        vp[unsafe_offset=2 * e + 1] = Float32(Float64(c + h))
    if len(order) != n2:
        order = List[Int](length=n2, fill=0)
        for k in range(n2):
            order[k] = k
    var op = order.unsafe_ptr()
    for q in range(1, n2):
        var k = op[unsafe_offset=q]
        var vk = vp[unsafe_offset=k]
        var j = q
        while j > 0:
            var a = op[unsafe_offset=j - 1]
            if not _key_less(vk, k % 2, k, vp[unsafe_offset=a], a % 2, a):
                break
            op[unsafe_offset=j] = a
            j -= 1
        op[unsafe_offset=j] = k
    # each element's bounds, low x y z then high x y z: the expressions the
    # sweep and `filterBox` read
    comptime S = Scalar[DTYPE]
    box.resize(6 * nelem, S(0))
    var bp = box.unsafe_ptr()
    for e in range(nelem):
        for j in range(3):
            bp[unsafe_offset=6 * e + j] = ap6[unsafe_offset=6 * e + j] - ap6[unsafe_offset=6 * e + 3 + j]
            bp[unsafe_offset=6 * e + 3 + j] = ap6[unsafe_offset=6 * e + j] + ap6[unsafe_offset=6 * e + 3 + j]
    var ay = 1 if axis == 0 else 0
    var az = 1 if axis == 2 else 2
    var ebp = ebody.unsafe_ptr()
    active.resize(nelem, 0)
    var acp = active.unsafe_ptr()
    var na = 0
    for q in range(n2):
        var k = op[unsafe_offset=q]
        var e = k // 2
        if k % 2 == 0:
            var le = bp.unsafe_offset(6 * e)
            var ly = le[unsafe_offset=ay]
            var hy = le[unsafe_offset=3 + ay]
            var lz = le[unsafe_offset=az]
            var hz = le[unsafe_offset=3 + az]
            for j in range(na):
                var a = acp[unsafe_offset=j]
                var la = bp.unsafe_offset(6 * a)
                # the sweep: apart on one of the other two axes (strictly)
                if la[unsafe_offset=ay] > hy or ly > la[unsafe_offset=3 + ay] or la[unsafe_offset=az] > hz or lz > la[unsafe_offset=3 + az]:
                    continue
                # `filterBox`: strictly apart on an axis
                if (
                    la[unsafe_offset=3] < le[unsafe_offset=0] or le[unsafe_offset=3] < la[unsafe_offset=0]
                    or la[unsafe_offset=4] < le[unsafe_offset=1] or le[unsafe_offset=4] < la[unsafe_offset=1]
                    or la[unsafe_offset=5] < le[unsafe_offset=2] or le[unsafe_offset=5] < la[unsafe_offset=2]
                ):
                    continue
                # a vertex of one on a vertex body of the other
                var shared = False
                for i1 in range(3):
                    var b1 = ebp[unsafe_offset=3 * a + i1]
                    if b1 >= 0 and (
                        b1 == ebp[unsafe_offset=3 * e] or b1 == ebp[unsafe_offset=3 * e + 1] or b1 == ebp[unsafe_offset=3 * e + 2]
                    ):
                        shared = True
                if shared:
                    continue
                pairs.append(a)
                pairs.append(e)
            acp[unsafe_offset=na] = e
            na += 1
        else:
            # removed keeping the others' order (`memmove`)
            for j in range(na):
                if acp[unsafe_offset=j] == e:
                    for r in range(j, na - 1):
                        acp[unsafe_offset=r] = acp[unsafe_offset=r + 1]
                    na -= 1
                    break


def direct_pairs(nelem: Int, mut pairs: List[Int]):
    """The direct path: every pair `e1 < e2`, in order."""
    pairs.clear()
    for e1 in range(nelem):
        for e2 in range(e1 + 1, nelem):
            pairs.append(e1)
            pairs.append(e2)


def elem_pair_kept[
    DTYPE: DType
](
    aabb: List[Scalar[DTYPE]],
    elem: List[Int],
    vert_body: List[Int],
    e1: Int,
    e2: Int,
) -> Bool:
    """`mjc_ElemElem`'s filters for a self-collision: the boxes overlap
    (`filterBox` at margin 0) and no vertex of one is on a vertex body of the
    other. The direct path's; `sap_pairs` applies the same tests inline."""
    for j in range(3):
        if aabb[6 * e1 + j] + aabb[6 * e1 + 3 + j] < aabb[6 * e2 + j] - aabb[6 * e2 + 3 + j]:
            return False
        if aabb[6 * e2 + j] + aabb[6 * e2 + 3 + j] < aabb[6 * e1 + j] - aabb[6 * e1 + 3 + j]:
            return False
    for i1 in range(3):
        var b1 = vert_body[elem[3 * e1 + i1]]
        for i2 in range(3):
            if b1 >= 0 and b1 == vert_body[elem[3 * e2 + i2]]:
                return False
    return True


def geom_elem_leaf[
    DTYPE: DType
](
    pos: Array[Scalar[DTYPE], 3],
    # the geom's rotation, row-major (`geom_xmat`)
    mat: Array[Scalar[DTYPE], 9],
    # `geom_aabb`'s half sizes (its centre is the geom's own for a box, a
    # sphere, a capsule)
    gbox: Array[Scalar[DTYPE], 3],
    rbound: Scalar[DTYPE],
    aabb: List[Scalar[DTYPE]],
    e: Int,
    # the pair's margin + gap
    margin: Scalar[DTYPE],
    # False: the sphere test alone (`mjc_GeomElem` under
    # `<flag midphase="disable">`, with the same bound)
    obb: Bool = True,
    # `geom_aabb`'s centre in the geom's frame (a mesh's is off its origin)
    gcen: Array[Scalar[DTYPE], 3] = Array[Scalar[DTYPE], 3](fill=Scalar[DTYPE](0)),
) -> Bool:
    """`mj_collideTree`'s test of a geom leaf against an element leaf of a
    flex (engine_collision_driver.c): `filterSphereBox` of the geom's
    bounding sphere (`rbound + margin`) against the element's box, then
    `mj_collideOBB` of the geom's box (in its frame) against the element's
    (in the world's), on the six face normals. False: the pair never reaches
    the narrow phase. ⚠ The tree's inner nodes are not tested here; they can
    only cull pairs these two tests already keep in a corner case of the
    separating axes."""
    comptime S = Scalar[DTYPE]
    var o = 6 * e
    var bound = rbound + margin
    for j in range(3):
        if pos[j] + bound < aabb[o + j] - aabb[o + 3 + j]:
            return False
    for j in range(3):
        if pos[j] - bound > aabb[o + j] + aabb[o + 3 + j]:
            return False
    if not obb:
        return True
    # `mj_collideOBB(geom_aabb, elem_aabb, geom_xpos, geom_xmat, NULL, NULL)`:
    # centres (the geom's: `xmat * 0 + xpos`), normals (box 0's are the
    # columns of its matrix, box 1's the world's axes)
    var c0 = Array[S, 3](fill=S(0))
    var c1 = Array[S, 3](fill=S(0))
    for k in range(3):
        c0[k] = (mat[3 * k] * gcen[0] + mat[3 * k + 1] * gcen[1] + mat[3 * k + 2] * gcen[2]) + pos[k]
        c1[k] = aabb[o + k]
    for jb in range(2):
        for k in range(3):
            # normal[jb][k]
            var n = Array[S, 3](fill=S(0))
            for w in range(3):
                if jb == 0:
                    n[w] = mat[3 * w + k]
                else:
                    n[w] = S(1) if w == k else S(0)
            var p0 = c0[0] * n[0] + c0[1] * n[1] + c0[2] * n[2]
            var p1 = c1[0] * n[0] + c1[1] * n[1] + c1[2] * n[2]
            # radius[0]: the geom's half sizes on its own axes
            var r0 = S(0)
            for a in range(3):
                var dt = mat[a] * n[0] + mat[3 + a] * n[1] + mat[6 + a] * n[2]
                r0 += abs(gbox[a] * dt)
            # radius[1]: the element's half sizes on the world's axes
            var r1 = S(0)
            for a in range(3):
                var dt = (S(1) if a == 0 else S(0)) * n[0] + (S(1) if a == 1 else S(0)) * n[1] + (S(1) if a == 2 else S(0)) * n[2]
                r1 += abs(aabb[o + 3 + a] * dt)
            if r0 + r1 + margin < abs(p1 - p0):
                return False
    return True
