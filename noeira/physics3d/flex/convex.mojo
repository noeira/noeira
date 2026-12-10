"""A convex geom against a tetrahedron of a flex, on the host: MuJoCo's
`mjc_ConvexElem` (engine_collision_convex.c, 4.0.1).

`mjc_GeomElem` sends here every geom that has no closed form against a
tetrahedron: a BOX, a CYLINDER, an ELLIPSOID, a mesh. The element becomes a
convex object of its own, its four vertices swept by the flex's radius
(`mjc_flexSupport`), and the pair goes through the convex routine every other
pair goes through (`collision/gjk.mojo`), asked for ONE contact.

WHAT THE REFERENCE DOES, and what this passes on:

- The geom is object 1 and the element object 2. The order is the
  reference's and is kept: GJK starts from the difference of the two centres
  and EPA's seed depends on which side a support came from.
- The element's centre is its bounding box's (`flexelem_aabb`, the middle of
  the vertices' extremes on each axis), not its centroid.
- With a margin, the geom is inflated by margin/2 and the element by
  `radius + margin/2`, and GJK and EPA run ONCE on the inflated pair. A pair
  of geoms with a margin is measured on the bare shapes first since MuJoCo
  3.17; a flex element is not a geom and never takes that phase
  (`gjk.FLEX_NPRISM`).
- The contact is the EPA witness pair: `pos` their middle, `normal` from the
  element's witness to the geom's (it points from the geom into the flex),
  `dist` = margin + the inflated pair's (negative) distance.

⚠ THE ELEMENT IS A SMOOTH SHAPE (a radius), SO EPA STOPS AT `ccd_tolerance`
(1e-6 by default), here as in MuJoCo. Two runs agree far below that only
because they take the same path; the true depth is within the tolerance.

A SPHERE OR A CAPSULE COMES HERE TOO, for a FLAT tetrahedron only:
`capsuleTetrahedron` gives up on one (`flex/elem.mojo` returns -1) and
`mjc_GeomElem` falls back to this routine. The convex routine then takes its
first phase as for any sphere or capsule, the geom shrunk to its point or
segment and its radius and half margin added back, against the element at
its full size (`radius + margin/2`: the element is not shrunk, not being a
geom); only when the point or the segment is inside the swept element does
EPA run, on the full shapes.

TWO ELEMENTS (`convex_elem_elem`): `mjc_ElemElem` sends two triangles of
one shell here (a flex's self-collision), both as convex objects of their
own, `gjk.FLEX2_NPRISM`. MuJoCo then calls `mjc_fixNormal` for a 2D flex,
which does nothing when neither object is a geom.

A MESH (`convex_tetrahedron_mesh`) takes the model's hull tables, as the
rigid detection passes them to the same routine: its vertices, and the
hill-climbing graph MuJoCo uses past `mjMESH_HILLCLIMB_MIN` vertices
(`mjc_initCCDObjSupport`). The rest is the box's path.

NOT HERE: a geom against a 2D element, whose normal MuJoCo then fixes
(`mjc_fixNormal`).

Gate: `tests/physics3d/test_flex_convex_contacts_vs_mujoco.mojo`.
"""

from layout import TileTensor, TensorLayout
from noeira.core.tiles import tile
from ..collision.ccd_workspace import CCD_WS_SIZE
from ..collision.gjk import gjk_epa, FLEX_NPRISM, FLEX2_NPRISM
from ..constants import (
    GEOM_MESH,
    GEOM_BOX,
    GEOM_CYLINDER,
    GEOM_ELLIPSOID,
    GEOM_FLEXELEM,
)
from .collide import FlexContact


def convex_elem_supported(gtype: Int) -> Bool:
    """The geoms `mjc_GeomElem` sends straight to `convex_tetrahedron`, of
    those it takes (a sphere and a capsule come by the fallback only)."""
    return gtype == GEOM_BOX or gtype == GEOM_CYLINDER or gtype == GEOM_ELLIPSOID


struct ConvexScratch[DTYPE: DType](Movable):
    """What the convex routine writes in: EPA's polytope (one workspace row),
    and the three mesh tables it takes and does not read without a mesh."""

    var ws: List[Scalar[Self.DTYPE]]
    var mv: List[Scalar[Self.DTYPE]]
    var ma: List[Scalar[Self.DTYPE]]
    var me: List[Scalar[Self.DTYPE]]

    def __init__(out self):
        self.ws = List[Scalar[Self.DTYPE]](
            length=CCD_WS_SIZE, fill=Scalar[Self.DTYPE](0)
        )
        self.mv = List[Scalar[Self.DTYPE]](length=3, fill=Scalar[Self.DTYPE](0))
        self.ma = List[Scalar[Self.DTYPE]](length=1, fill=Scalar[Self.DTYPE](-1))
        self.me = List[Scalar[Self.DTYPE]](length=1, fill=Scalar[Self.DTYPE](-1))


def convex_tetrahedron[
    DTYPE: DType
](
    gtype: Int,
    pos: Array[Scalar[DTYPE], 3],
    quat: Array[Scalar[DTYPE], 4],
    radius: Scalar[DTYPE],
    half_length: Scalar[DTYPE],
    hx: Scalar[DTYPE],
    hy: Scalar[DTYPE],
    hz: Scalar[DTYPE],
    vert: Array[Scalar[DTYPE], 12],
    rt: Scalar[DTYPE],
    margin: Scalar[DTYPE],
    ccd_tol: Scalar[DTYPE],
    ccd_iter: Int,
    mut scratch: ConvexScratch[DTYPE],
    mut con: FlexContact[DTYPE],
) -> Int:
    """A primitive geom against a tetrahedron: `_convex_tetrahedron` with
    the scratch's empty mesh tables. 1 and the contact in `con`, or 0."""
    var mv = tile[1, 3](
        scratch.mv.unsafe_ptr().as_unsafe_any_origin().unsafe_mut_cast[True]()
    )
    var ma = tile[1](
        scratch.ma.unsafe_ptr().as_unsafe_any_origin().unsafe_mut_cast[True]()
    )
    var me = tile[1](
        scratch.me.unsafe_ptr().as_unsafe_any_origin().unsafe_mut_cast[True]()
    )
    return _convex_tetrahedron[DTYPE](
        gtype, pos, quat, radius, half_length, hx, hy, hz, mv, ma, me, 0, 0,
        vert, rt, margin, ccd_tol, ccd_iter, scratch, con,
    )


def convex_tetrahedron_mesh[
    DTYPE: DType,
    L_MESH_VERTS: TensorLayout,
    L_MESH_VERT_EDGEADR: TensorLayout,
    L_MESH_EDGES: TensorLayout,
](
    pos: Array[Scalar[DTYPE], 3],
    quat: Array[Scalar[DTYPE], 4],
    # the model's hull tables, as the rigid detection passes them
    mesh_verts: TileTensor[DTYPE, L_MESH_VERTS, MutAnyOrigin],
    mesh_vert_edgeadr: TileTensor[DTYPE, L_MESH_VERT_EDGEADR, MutAnyOrigin],
    mesh_edges: TileTensor[DTYPE, L_MESH_EDGES, MutAnyOrigin],
    # the mesh's first vertex and vertex count (`mesh_vertadr`, `mesh_vertnum`)
    vert_adr: Int,
    nvert: Int,
    vert: Array[Scalar[DTYPE], 12],
    rt: Scalar[DTYPE],
    margin: Scalar[DTYPE],
    ccd_tol: Scalar[DTYPE],
    ccd_iter: Int,
    mut scratch: ConvexScratch[DTYPE],
    mut con: FlexContact[DTYPE],
) -> Int:
    """A mesh geom against a tetrahedron (`mjc_ConvexElem` with a mesh as
    object 1). 1 and the contact in `con`, or 0."""
    comptime S = Scalar[DTYPE]
    return _convex_tetrahedron[DTYPE](
        GEOM_MESH, pos, quat, S(0), S(0), S(0), S(0), S(0),
        mesh_verts, mesh_vert_edgeadr, mesh_edges, vert_adr, nvert,
        vert, rt, margin, ccd_tol, ccd_iter, scratch, con,
    )


def _convex_tetrahedron[
    DTYPE: DType,
    L_MESH_VERTS: TensorLayout,
    L_MESH_VERT_EDGEADR: TensorLayout,
    L_MESH_EDGES: TensorLayout,
](
    gtype: Int,
    pos: Array[Scalar[DTYPE], 3],
    # the geom's world orientation, (x, y, z, w)
    quat: Array[Scalar[DTYPE], 4],
    # a sphere's radius, a cylinder's or a capsule's radius and half length;
    # a box's or an ellipsoid's half sizes
    radius: Scalar[DTYPE],
    half_length: Scalar[DTYPE],
    hx: Scalar[DTYPE],
    hy: Scalar[DTYPE],
    hz: Scalar[DTYPE],
    mesh_verts: TileTensor[DTYPE, L_MESH_VERTS, MutAnyOrigin],
    mesh_vert_edgeadr: TileTensor[DTYPE, L_MESH_VERT_EDGEADR, MutAnyOrigin],
    mesh_edges: TileTensor[DTYPE, L_MESH_EDGES, MutAnyOrigin],
    va: Int,
    mnv: Int,
    # the four vertices, in the element's order
    vert: Array[Scalar[DTYPE], 12],
    # the flex's radius
    rt: Scalar[DTYPE],
    margin: Scalar[DTYPE],
    ccd_tol: Scalar[DTYPE],
    ccd_iter: Int,
    mut scratch: ConvexScratch[DTYPE],
    mut con: FlexContact[DTYPE],
) -> Int:
    """1 and the contact in `con` (`vert` untouched), or 0."""
    comptime S = Scalar[DTYPE]
    # `flexelem_aabb`'s centre (`mj_flex`, engine_core_smooth.c)
    var c = Array[S, 3](fill=S(0))
    for j in range(3):
        var lo = vert[j]
        var hi = vert[j]
        for i in range(1, 4):
            var v = vert[3 * i + j]
            if v < lo:
                lo = v
            if v > hi:
                hi = v
        c[j] = S(0.5) * (hi + lo)
    var el = Array[S, FLEX_NPRISM](fill=S(0))
    for i in range(12):
        el[i] = vert[i]
    # `flex_radius + 0.5 * obj->margin`, the reference's own sum
    el[12] = rt + S(0.5) * margin
    var ws = tile[1, CCD_WS_SIZE](
        scratch.ws.unsafe_ptr().as_unsafe_any_origin().unsafe_mut_cast[True]()
    )
    var res = gjk_epa[DTYPE, NPRISM=FLEX_NPRISM](
        gtype,
        pos[0], pos[1], pos[2],
        quat[0], quat[1], quat[2], quat[3],
        radius, half_length,
        hx, hy, hz,
        mesh_verts, mesh_vert_edgeadr, mesh_edges, va, mnv,
        GEOM_FLEXELEM,
        c[0], c[1], c[2],
        S(0), S(0), S(0), S(1),
        S(0), S(0),
        S(0), S(0), S(0),
        0, 0,
        ws, 0,
        ccd_tol, ccd_iter, margin,
        el,
        # the convex routine stops as soon as the inflated pair is shown
        # apart, as `mjc_penetration` asks (`dist_cutoff = 0`)
        margin,
    )
    # `if (mjc_ccd(...) < 0)`: the inflated shapes overlap
    if res[0] < margin:
        con.dist = res[0]
        con.px = res[1]
        con.py = res[2]
        con.pz = res[3]
        con.nx = res[4]
        con.ny = res[5]
        con.nz = res[6]
        return 1
    return 0


def _aabb_center[
    DTYPE: DType
](vert: Array[Scalar[DTYPE], 12]) -> Array[Scalar[DTYPE], 3]:
    """`flexelem_aabb`'s centre (`mj_flex`): the middle of the vertices'
    extremes on each axis. A triangle's fourth slot repeats its first vertex,
    which moves no extreme."""
    comptime S = Scalar[DTYPE]
    var c = Array[S, 3](fill=S(0))
    for j in range(3):
        var lo = vert[j]
        var hi = vert[j]
        for i in range(1, 4):
            var v = vert[3 * i + j]
            if v < lo:
                lo = v
            if v > hi:
                hi = v
        c[j] = S(0.5) * (hi + lo)
    return c^


def convex_elem_elem[
    DTYPE: DType
](
    # each element's vertices in its order, a triangle's first vertex
    # repeated in the fourth slot (`support_flex_elem` keeps the first of
    # equal projections, so the repeat is never chosen over it)
    vert1: Array[Scalar[DTYPE], 12],
    vert2: Array[Scalar[DTYPE], 12],
    # each flex's radius
    rt1: Scalar[DTYPE],
    rt2: Scalar[DTYPE],
    # 0 for a self-collision (`mjc_ElemElem` ignores margin and gap there)
    margin: Scalar[DTYPE],
    ccd_tol: Scalar[DTYPE],
    ccd_iter: Int,
    mut scratch: ConvexScratch[DTYPE],
    mut con: FlexContact[DTYPE],
) -> Int:
    """`mjc_ConvexElem(m, d, con, -1, f1, e1, -1, f2, e2, margin)`: element 1
    is object 1, element 2 object 2, each swept by its flex's radius and half
    the margin. 1 and the contact in `con` (`vert` untouched), or 0. The
    normal points from element 2's witness to element 1's (`x1 - x2`), the
    position is their middle, `dist` margin + the inflated pair's distance."""
    comptime S = Scalar[DTYPE]
    var c1 = _aabb_center[DTYPE](vert1)
    var c2 = _aabb_center[DTYPE](vert2)
    var el = Array[S, FLEX2_NPRISM](fill=S(0))
    for i in range(12):
        el[i] = vert1[i]
        el[FLEX_NPRISM + i] = vert2[i]
    # `flex_radius + 0.5 * obj->margin` on each side, the reference's sums
    el[12] = rt1 + S(0.5) * margin
    el[FLEX_NPRISM + 12] = rt2 + S(0.5) * margin
    var ws = tile[1, CCD_WS_SIZE](
        scratch.ws.unsafe_ptr().as_unsafe_any_origin().unsafe_mut_cast[True]()
    )
    var mv = tile[1, 3](
        scratch.mv.unsafe_ptr().as_unsafe_any_origin().unsafe_mut_cast[True]()
    )
    var ma = tile[1](
        scratch.ma.unsafe_ptr().as_unsafe_any_origin().unsafe_mut_cast[True]()
    )
    var me = tile[1](
        scratch.me.unsafe_ptr().as_unsafe_any_origin().unsafe_mut_cast[True]()
    )
    var res = gjk_epa[DTYPE, NPRISM=FLEX2_NPRISM](
        GEOM_FLEXELEM,
        c1[0], c1[1], c1[2],
        S(0), S(0), S(0), S(1),
        S(0), S(0),
        S(0), S(0), S(0),
        mv, ma, me, 0, 0,
        GEOM_FLEXELEM,
        c2[0], c2[1], c2[2],
        S(0), S(0), S(0), S(1),
        S(0), S(0),
        S(0), S(0), S(0),
        0, 0,
        ws, 0,
        ccd_tol, ccd_iter, margin,
        el,
        # `mjc_penetration`'s `dist_cutoff = 0` on the inflated pair
        margin,
    )
    if res[0] < margin:
        con.dist = res[0]
        con.px = res[1]
        con.py = res[2]
        con.pz = res[3]
        con.nx = res[4]
        con.ny = res[5]
        con.nz = res[6]
        return 1
    return 0
