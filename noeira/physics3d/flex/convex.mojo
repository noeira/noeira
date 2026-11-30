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

NOT HERE: a mesh (it needs the model's hull tables), 2D elements, whose
normal MuJoCo then fixes (`mjc_fixNormal`).

Gate: `tests/physics3d/test_flex_convex_contacts_vs_mujoco.mojo`.
"""

from noeira.core.tiles import tile
from ..collision.ccd_workspace import CCD_WS_SIZE
from ..collision.gjk import gjk_epa, FLEX_NPRISM
from ..constants import (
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
    # the geom's world orientation, (x, y, z, w)
    quat: Array[Scalar[DTYPE], 4],
    # a sphere's radius, a cylinder's or a capsule's radius and half length;
    # a box's or an ellipsoid's half sizes
    radius: Scalar[DTYPE],
    half_length: Scalar[DTYPE],
    hx: Scalar[DTYPE],
    hy: Scalar[DTYPE],
    hz: Scalar[DTYPE],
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
    var mv = tile[1, 3](
        scratch.mv.unsafe_ptr().as_unsafe_any_origin().unsafe_mut_cast[True]()
    )
    var ma = tile[1](
        scratch.ma.unsafe_ptr().as_unsafe_any_origin().unsafe_mut_cast[True]()
    )
    var me = tile[1](
        scratch.me.unsafe_ptr().as_unsafe_any_origin().unsafe_mut_cast[True]()
    )
    var res = gjk_epa[DTYPE, NPRISM=FLEX_NPRISM](
        gtype,
        pos[0], pos[1], pos[2],
        quat[0], quat[1], quat[2], quat[3],
        radius, half_length,
        hx, hy, hz,
        mv, ma, me, 0, 0,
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
