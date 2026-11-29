"""Merge a convex hull's triangles into POLYGONS — MuJoCo's `mjCMesh::MakePolygons`.

WHY THIS EXISTS. `mjc_Convex`'s native multi-contact path (`multicontact()`,
`engine_collision_gjk.c:2111`) does not perturb and requery the way
`collision/multi_ccd.mojo` does. It reads the EPA witness face, asks each geom
which of ITS faces that witness came from, and clips one face polygon against
the other. For a box the face is recovered analytically from a corner bitmask;
for a mesh it has to come from stored topology. That topology is what this
builds: `mesh_polyvert` / `mesh_polynormal` / `mesh_polymap`, the same three
arrays MuJoCo's compiler produces.

A TRIANGULATION IS NOT ENOUGH, which is the whole point. The hull of a cube is
12 triangles; clipping a TRIANGLE against the opposing face gives a three-point
manifold on a square face, and the box it rests on tips about the missing
corner. MuJoCo merges the two coplanar triangles into one quad first. So the
merge is not a compression of the same information — it is the information.

Ported from `references/mujoco-3.11.0/src/user/user_mesh.cc:2904`
(`MakePolygons`), with `MeshPolygon::InsertFace` (:2768) and
`MeshPolygon::Paths` (:2840) inlined. The grouping key is
`MeshPolygonKey` (:2702).

⚠ GROUPING IS BY QUANTISED NORMAL DIRECTION, NOT BY ADJACENCY. Every triangle
whose normal rounds to the same (theta, phi) bucket at `kAngleTol = 0.01` rad
joins one group, even if it sits on the far side of the mesh. MuJoCo then splits
the group into ISLANDS by connectivity while inserting, and emits one polygon
per island. Merging by "coplanar AND edge-adjacent" instead would agree on
almost every mesh and then disagree on the ones with two parallel faces sharing
no edge — the common case, e.g. the top and bottom of any prism.

⚠ MuJoCo'S POLYGON ORDER IS AN `unordered_map` ITERATION ORDER, so it is a hash
artefact and cannot be reproduced by any port — MEASURED, see the emission loop.
`test_mesh_polygons_vs_mujoco` therefore compares polygon SETS, matched by
normal, not index by index. Where a tie-break in `multicontact()` reads polygon
order (two coplanar candidate faces for one edge) the two engines may pick
differently; we emit in REVERSE first-seen order because that agrees with the
reference ~70% of the time against ~30% forward.

⚠ THE PATH WINDING IS CCW AS SEEN FROM OUTSIDE — `cross(p1-p0, p2-p0)` points
ALONG the stored normal. Both `meshFace` and `boxFace` in the reference hand
`polygonClip` the REVERSED order, so consumers must reverse; the storage
convention here matches `m.mesh_polyvert` exactly and is verified against it.
"""

from std.math import sqrt, atan2, acos, cos, sin, abs, round

from ..constants import MESH_POLY_ANGLE_TOL
from .qhull_native import poly_order, qhull_shim_available


# `mjEPS` (`user_util.h:31`) — the compiler-side "this is zero" threshold that
# `mjuu_makenormal` tests the CROSS PRODUCT LENGTH against. Ours used to test
# `norm <= 0`, which is a different question: a cross product of 1e-20 passes
# it and yields a normalised direction made entirely of rounding noise.
comptime _MJEPS: Float64 = 1e-14


@always_inline
def polygon_normal[
    DTYPE: DType
](
    verts: List[Scalar[DTYPE]],
    vert_float_offset: Int,
    poly_vert: List[Int],
    adr: Int,
    num: Int,
    first_three: Bool = False,
) -> Tuple[Scalar[DTYPE], Scalar[DTYPE], Scalar[DTYPE]]:
    """`MakePolygonNormals` + `mjuu_makenormal`, with ONE deliberate extension.

    MuJoCo takes the first THREE path vertices (`user_mesh.cc:2660`) and hands
    them to `mjuu_makenormal` (`user_util.cc:366`), which substitutes `(1, 0, 0)`
    when the cross product is shorter than `mjEPS`. The first iteration here is
    exactly that call, so on every polygon where the reference's answer is
    defined this is BIT-IDENTICAL to it.

    ⚠⚠ THE EXTENSION IS THE `k` LOOP, AND IT EXISTS BECAUSE THE REFERENCE'S
    FALLBACK IS ACTIVELY WRONG WHEN OUR PARTITION REACHES IT. `(1, 0, 0)` is a
    PLACEHOLDER — a unit vector so nothing downstream divides by zero — not the
    polygon's plane. A polygon whose first three path vertices happen to be
    collinear still has a perfectly good plane, and handing `alignedFaces` a
    normal that is not it is worse than handing it nothing: the pair can now
    MATCH a face it is not parallel to, and the manifold gets clipped against
    the wrong plane. Advancing to the first non-collinear third vertex returns
    the polygon's ACTUAL normal. Only a polygon with no valid triple at all —
    genuinely degenerate — reaches the reference's `(1, 0, 0)`.

    ⚠⚠ PUBLIC, AND THAT IS THE POINT. This rule was written out TWICE — here
    and again in `convex_hull.load_mesh_hull`, which recomputes every normal
    after the principal-frame transform and so is the copy that actually
    SURVIVES. Fixing the discarded one changes nothing measurable, which is
    exactly what the first attempt at this defect did.
    """
    # ⚠⚠ AREA-WEIGHTED (NEWELL) — AND SINCE MuJoCo 3.17 THIS IS THE
    # REFERENCE'S OWN RULE (commit 9f035384d, issue 3691: "Compute mesh polygon
    # normals with Newell's method"). It was a deliberate divergence here
    # first, for the reasons below, which are kept because they are the
    # measurements; `MakePolygonNormals` read three of N vertices until 3.16.
    # The sum further down is now written in MuJoCo's own form.
    #
    # The reference's rule leaves the direction less determined than the test
    # that consumes it. `alignedFaces` wants two normals anti-parallel within
    # `MC_FACE_TOL` = 0.09167 deg; measured over Menagerie's merged polygons
    # with four or more vertices, EXCLUDING cycle starts whose triangle is a
    # sliver, **3 464 of 22 534 (15.4%)** have a first-three normal that swings
    # by MORE than that depending on which vertex the stored cycle starts at.
    # On `hello_robot_stretch_3`'s 26-gon — planar to 1.1e-07 m — the swing is
    # 0.045 to 0.263 deg, 24 of the 26 starts pass `alignedFaces` and MuJoCo
    # landed on one of the 2 that do not.
    #
    # ⚠ AND WE CANNOT MATCH ITS CHOICE ANYWAY. The cycle start follows the
    # order faces were inserted, i.e. `GraphFaces()` order, i.e. qhull's;
    # `e072c62b` made our hull vertex-identical to qhull's without making it
    # face-order-identical. Given that bit-faithfulness is off the table, the
    # cyclic sum is the better answer: it is the polygon's exact vector area,
    # independent of where the cycle starts, and MEASURED CLOSER TO MuJoCo'S
    # OWN STORED NORMALS than our first-three sample was — over 52 meshes and
    # 24 475 matched polygons, 721 land beyond `MC_FACE_TOL` of MuJoCo's answer
    # against 849, and it is strictly closer on 6 564 against 5 412.
    #
    # Costs one board scene: `unitree_g1/scene_with_hands` 2.170e-07 ->
    # 2.749e-07. The other 84 are bit-identical and csweep does not move.
    # ⚠⚠ `first_three` IS MuJoCo'S RULE AND IT IS ONLY CORRECT WITH qhull's
    # CYCLE START. `MakePolygonNormals` reads the first three PATH vertices;
    # which three those are depends on where `MeshPolygon::Paths` started the
    # cycle, which depends on the order `MakePolygons` inserted faces, which is
    # qhull's facet order. With that order (the `qhull_native` shim) this
    # reproduces `mesh_polynormal` to ~1e-3 deg. WITHOUT it, our own face order
    # puts the start somewhere else and first-three is measurably WORSE than
    # the cyclic sum below — 260 of 2574 polygon normals beyond `MC_FACE_TOL`
    # against 227. That is why this is a parameter and not a rewrite.
    if first_three:
        return _first_three_normal[DTYPE](
            verts, vert_float_offset, poly_vert, adr, num, True
        )

    var gx = Float64(0)
    var gy = Float64(0)
    var gz = Float64(0)
    for k in range(num):
        var i0 = vert_float_offset + poly_vert[adr + k] * 3
        var i1 = vert_float_offset + poly_vert[adr + (k + 1) % num] * 3
        var p0x = Float64(verts[i0 + 0])
        var p0y = Float64(verts[i0 + 1])
        var p0z = Float64(verts[i0 + 2])
        var p1x = Float64(verts[i1 + 0])
        var p1y = Float64(verts[i1 + 1])
        var p1z = Float64(verts[i1 + 2])
        # Newell's terms, as `MakePolygonNormals` writes them. The same
        # vector area as `sum p0 x p1` (what this was), from differences and
        # sums of coordinates: it does not lose digits to the polygon's
        # distance from the origin.
        gx += (p0y - p1y) * (p0z + p1z)
        gy += (p0z - p1z) * (p0x + p1x)
        gz += (p0x - p1x) * (p0y + p1y)
    var gl = sqrt(gx * gx + gy * gy + gz * gz)
    if gl >= _MJEPS:
        return (
            Scalar[DTYPE](gx / gl),
            Scalar[DTYPE](gy / gl),
            Scalar[DTYPE](gz / gl),
        )

    # A polygon with no area at all falls through to the reference's own rule
    # and then to its `(1, 0, 0)`: see below.
    return _first_three_normal[DTYPE](
        verts, vert_float_offset, poly_vert, adr, num
    )


def _first_three_normal[
    DTYPE: DType
](
    verts: List[Scalar[DTYPE]],
    vert_float_offset: Int,
    poly_vert: List[Int],
    adr: Int,
    num: Int,
    faithful: Bool = False,
) -> Tuple[Scalar[DTYPE], Scalar[DTYPE], Scalar[DTYPE]]:
    """`MakePolygonNormals` -> `mjuu_makenormal(path[0], path[1], path[2])`.

    ⚠ WITH ONE DELIBERATE EXTENSION, kept from the version this was lifted
    out of: `mjuu_makenormal` substitutes `(1, 0, 0)` when its cross product is
    shorter than `mjEPS`, and `(1, 0, 0)` is a PLACEHOLDER, not the polygon's
    plane. A polygon whose first three path vertices are collinear still has a
    perfectly good plane, and handing `alignedFaces` a normal that is not it is
    worse than handing it nothing — the pair can MATCH a face it is not
    parallel to. Advancing to the first non-collinear third vertex returns the
    polygon's actual normal; only a polygon with no valid triple at all reaches
    the reference's `(1, 0, 0)`.
    """
    var a = vert_float_offset + poly_vert[adr + 0] * 3
    var b = vert_float_offset + poly_vert[adr + 1] * 3
    # ⚠⚠ `faithful` STOPS AT THE REFERENCE'S OWN ANSWER, PLACEHOLDER AND ALL.
    # `mjuu_makenormal` substitutes `(1, 0, 0)` the moment its FIRST cross
    # product is degenerate, and it really does end up in the model: 88
    # polygons across 37 Menagerie scenes carry exactly that normal in
    # `mesh_polynormal` (aloha's extrusions, crazyflie's collision hull). Once
    # the cycle start is qhull's we are reproducing `MakePolygonNormals`, and
    # `alignedFaces` compares against the reference's stored value — so
    # "improving" on the placeholder puts us further from MuJoCo, not closer.
    # The advancing loop below stays for the NON-qhull path, where the start is
    # ours and there is nothing to be faithful to.
    var kmax = 3 if faithful else num
    for k in range(2, kmax):
        var c = vert_float_offset + poly_vert[adr + k] * 3
        var ux = verts[b + 0] - verts[a + 0]
        var uy = verts[b + 1] - verts[a + 1]
        var uz = verts[b + 2] - verts[a + 2]
        var vx = verts[c + 0] - verts[a + 0]
        var vy = verts[c + 1] - verts[a + 1]
        var vz = verts[c + 2] - verts[a + 2]
        var cx = uy * vz - uz * vy
        var cy = uz * vx - ux * vz
        var cz = ux * vy - uy * vx
        var nrm = sqrt(cx * cx + cy * cy + cz * cz)
        if Float64(nrm) >= _MJEPS:
            return (cx / nrm, cy / nrm, cz / nrm)
    # `mjuu_makenormal`'s own answer for a triangle with no area.
    return (Scalar[DTYPE](1), Scalar[DTYPE](0), Scalar[DTYPE](0))


def _polygon_key[
    DTYPE: DType
](
    v1x: Scalar[DTYPE], v1y: Scalar[DTYPE], v1z: Scalar[DTYPE],
    v2x: Scalar[DTYPE], v2y: Scalar[DTYPE], v2z: Scalar[DTYPE],
    v3x: Scalar[DTYPE], v3y: Scalar[DTYPE], v3z: Scalar[DTYPE],
) -> Tuple[Bool, Float64, Float64]:
    """`MeshPolygonKey` — the rounded (theta, phi) bucket of a face normal.

    Returns `(ok, rtheta, rphi)`; `ok` is False for a degenerate triangle,
    which MuJoCo skips entirely rather than assigning to a bucket.

    ⚠ THE POLE IS A SPECIAL CASE AND IT IS NOT AN OPTIMISATION. Near
    `|n_z| = 1`, `atan2(n_y, n_x)` is numerically meaningless — the azimuth of a
    vector that has essentially no horizontal part — so two faces of the SAME
    flat top would land in different buckets and never merge. MuJoCo collapses
    the whole cap to `theta = 0` with `phi` either 0 or `round(pi/tol)`. The
    cube's top and bottom faces both take this branch.
    """
    var d12x = v2x - v1x
    var d12y = v2y - v1y
    var d12z = v2z - v1z
    var d13x = v3x - v1x
    var d13y = v3y - v1y
    var d13z = v3z - v1z
    var nx = d12y * d13z - d12z * d13y
    var ny = d12z * d13x - d12x * d13z
    var nz = d12x * d13y - d12y * d13x
    var nrm = sqrt(nx * nx + ny * ny + nz * nz)
    # `mjMINVAL`, as MuJoCo's own guard writes it.
    if nrm < Scalar[DTYPE](1e-15):
        return (False, Float64(0), Float64(0))
    # ⚠ `+ 0.0` IS NOT A NO-OP, IT IS THE REFERENCE'S OWN LINE. MuJoCo writes
    # `normal[k] = (normal[k] / norm) + 0.0;` with the comment "atan2 is
    # sensitive to sign of 0.0". A face whose normal has `ny == -0.0` and
    # `nx < 0` gives `atan2(-0.0, -1) = -pi` where its `+0.0` twin gives
    # `+pi`, so the two land in buckets -314 and +314 and never merge. On
    # `toddlerbot`'s ankle collision mesh that split ONE polygon in two: 48
    # against the reference's 47.
    var ux = Float64(nx / nrm) + 0.0
    var uy = Float64(ny / nrm) + 0.0
    var uz = Float64(nz / nrm) + 0.0

    var tol = MESH_POLY_ANGLE_TOL
    if abs(uz) > 1.0 - 1e-7:
        var rphi = Float64(0)
        if uz < 0.0:
            rphi = round(3.141592653589793 / tol)
        return (True, Float64(0), rphi)
    return (True, round(atan2(uy, ux) / tol), round(acos(uz) / tol))


struct _PolyGroup(Copyable, Movable):
    """One quantised-normal bucket: its boundary edges and their islands.

    `edges` is a flat list of (from, to) pairs. `InsertFace` cancels an edge
    against its REVERSE — that is what deletes the shared edge between two
    coplanar triangles and leaves the outline of their union.
    """

    var rtheta: Float64
    var rphi: Float64
    var edges: List[Int]  # flat pairs: [from0, to0, from1, to1, ...]
    var islands: List[Int]  # one per edge
    var nisland: Int

    def __init__(out self, rtheta: Float64, rphi: Float64):
        self.rtheta = rtheta
        self.rphi = rphi
        self.edges = List[Int]()
        self.islands = List[Int]()
        self.nisland = 0

    def seed(mut self, v1: Int, v2: Int, v3: Int):
        self.edges = List[Int]()
        self.edges.append(v1)
        self.edges.append(v2)
        self.edges.append(v2)
        self.edges.append(v3)
        self.edges.append(v3)
        self.edges.append(v1)
        self.islands = List[Int]()
        self.islands.append(0)
        self.islands.append(0)
        self.islands.append(0)
        self.nisland = 1

    def _erase(mut self, i: Int):
        var ne = len(self.islands)
        for k in range(i, ne - 1):
            self.edges[k * 2 + 0] = self.edges[(k + 1) * 2 + 0]
            self.edges[k * 2 + 1] = self.edges[(k + 1) * 2 + 1]
            self.islands[k] = self.islands[k + 1]
        _ = self.edges.pop()
        _ = self.edges.pop()
        _ = self.islands.pop()

    def _combine(mut self, mut island1: Int, mut island2: Int):
        """`CombineIslands` — merge, then RENUMBER every island above the loser.

        The renumbering is what keeps island ids a dense 0..nisland-1 range, so
        `Paths` can loop over `i in range(nisland)` and find each one.
        """
        if island2 < island1:
            var tmp = island1
            island1 = island2
            island2 = tmp
        for k in range(len(self.islands)):
            if self.islands[k] == island2:
                self.islands[k] = island1
            elif self.islands[k] > island2:
                self.islands[k] -= 1

    def _find_reverse(self, a: Int, b: Int) -> Int:
        """Index of the edge (a -> b), or -1. Callers pass the REVERSE pair."""
        for i in range(len(self.islands)):
            if self.edges[i * 2 + 0] == a and self.edges[i * 2 + 1] == b:
                return i
        return -1

    def insert_face(mut self, v1: Int, v2: Int, v3: Int):
        """`MeshPolygon::InsertFace`, edge for edge."""
        var add1 = True
        var add2 = True
        var add3 = True
        var island = -1

        var i1 = self._find_reverse(v2, v1)
        if i1 >= 0:
            add1 = False
            island = self.islands[i1]
            self._erase(i1)

        var i2 = self._find_reverse(v3, v2)
        if i2 >= 0:
            var island2 = self.islands[i2]
            if island == -1:
                island = island2
            elif island2 != island:
                self.nisland -= 1
                self._combine(island, island2)
            add2 = False
            self._erase(i2)

        var i3 = self._find_reverse(v1, v3)
        if i3 >= 0:
            var island3 = self.islands[i3]
            if island == -1:
                island = island3
            elif island3 != island:
                self.nisland -= 1
                self._combine(island, island3)
            add3 = False
            self._erase(i3)

        if island == -1:
            island = self.nisland
            self.nisland += 1

        if add1:
            self.edges.append(v1)
            self.edges.append(v2)
            self.islands.append(island)
        if add2:
            self.edges.append(v2)
            self.edges.append(v3)
            self.islands.append(island)
        if add3:
            self.edges.append(v3)
            self.edges.append(v1)
            self.islands.append(island)

    def paths(self) -> List[List[Int]]:
        """`MeshPolygon::Paths` — trace each island's boundary into a cycle."""
        var out = List[List[Int]]()
        var nedge = len(self.islands)

        # A group that never grew past its seed triangle IS the triangle.
        if nedge == 3:
            var tri = List[Int]()
            tri.append(self.edges[0])
            tri.append(self.edges[2])
            tri.append(self.edges[4])
            out.append(tri^)
            return out^

        for i in range(self.nisland):
            var path = List[Int]()
            for j in range(nedge):
                if self.islands[j] == i:
                    path.append(self.edges[j * 2 + 0])
                    path.append(self.edges[j * 2 + 1])
                    break
            if len(path) == 0:
                continue

            var next = path[len(path) - 1]
            for _l in range(nedge):
                var finished = False
                # ⚠ `k` STARTS AT 1, as the reference writes it: edge 0 is the
                # one the path was seeded from, and revisiting it would close
                # the loop after a single step.
                for k in range(1, nedge):
                    if self.islands[k] == i and self.edges[k * 2 + 0] == next:
                        next = self.edges[k * 2 + 1]
                        if next == path[0]:
                            out.append(path.copy())
                            finished = True
                            break
                        path.append(next)
                        break
                if finished:
                    break
        return out^


def build_mesh_polygons[
    DTYPE: DType,
](
    verts: List[Scalar[DTYPE]],
    vert_float_offset: Int,
    num_verts: Int,
    faces: List[Int],
    mut poly_vert: List[Int],
    mut poly_vertadr: List[Int],
    mut poly_vertnum: List[Int],
    mut poly_normal: List[Scalar[DTYPE]],
    mut polymap: List[Int],
    mut polymap_adr: List[Int],
    mut polymap_num: List[Int],
) -> Int:
    """Build one mesh's polygons. Returns the polygon count.

    `verts` is the FLAT vertex list this mesh's block starts at
    `vert_float_offset` within; `faces` holds triangles as indices LOCAL to the
    mesh (0 .. num_verts-1), and every index written to `poly_vert` / `polymap`
    is local too, matching MuJoCo's `mesh_polyvert` which is relative to
    `mesh_vertadr`.

    `poly_vertadr` / `polymap_adr` are absolute offsets into the caller's
    running `poly_vert` / `polymap` lists, so several meshes accumulate into
    one pair of arrays exactly as `mesh_polyvert` does.
    """
    var groups = List[_PolyGroup]()
    var nface = len(faces) // 3

    for f in range(nface):
        var i1 = faces[f * 3 + 0]
        var i2 = faces[f * 3 + 1]
        var i3 = faces[f * 3 + 2]
        var o1 = vert_float_offset + i1 * 3
        var o2 = vert_float_offset + i2 * 3
        var o3 = vert_float_offset + i3 * 3
        var key = _polygon_key[DTYPE](
            verts[o1 + 0], verts[o1 + 1], verts[o1 + 2],
            verts[o2 + 0], verts[o2 + 1], verts[o2 + 2],
            verts[o3 + 0], verts[o3 + 1], verts[o3 + 2],
        )
        if not key[0]:
            continue
        var rtheta = key[1]
        var rphi = key[2]

        var found = -1
        for g in range(len(groups)):
            if groups[g].rtheta == rtheta and groups[g].rphi == rphi:
                found = g
                break
        if found < 0:
            var grp = _PolyGroup(rtheta, rphi)
            grp.seed(i1, i2, i3)
            groups.append(grp^)
        else:
            groups[found].insert_face(i1, i2, i3)

    var npoly = 0
    # ⚠⚠ THE EMISSION ORDER IS libc++'S `unordered_map` ITERATION ORDER, AND
    # IT IS FETCHED FROM THE SHIM RATHER THAN INVENTED.
    #
    # `MakePolygons` emits `for (const auto& pair : mesh_polygons)`. That order
    # is OBSERVABLE: where `multicontact()` breaks a tie between two coplanar
    # candidate faces for one edge it takes the FIRST in polygon order, so the
    # choice lands in the contact POSITION — `hello_robot_stretch_3` and
    # `shadow_dexee` each placed a manifold point millimetres off with the
    # depth and the normal EXACT.
    #
    # ⚠ IT IS REPRODUCIBLE, AND THAT WAS MEASURED. An instrumented build of
    # MuJoCo 3.10.0 dumping the real key order shows it is exactly
    # bucket-contiguous at the map's own `bucket_count` (ratio 1.000 on every
    # mesh), i.e. it IS a libc++ iteration; and a local build agrees with the
    # pixi wheel on 84 of 85 `stretch_3` meshes, i.e. it is stable across
    # builds. So the faithful port is a CALL — the same argument that makes
    # the hull a call to qhull. See `native/nra_polyorder.cc`.
    #
    # ⚠ THE KEYS GO IN FIRST-SEEN ORDER, which is `groups`' own order, which is
    # the hull-face walk order — `MakePolygons` inserts as it walks
    # `GraphFaces()`. And they are computed on the RAW FILE vertices, because
    # `MakePolygons` runs before `ApplyTransformations` and before `Process()`
    # bakes the principal frame; that is already the array `verts` is.
    var order = List[Int]()
    var got_order = False
    if len(groups) > 0:
        # ⚠ `try` IS A SCOPE in Mojo, so `order`/`got_order` are declared
        # above it and only ASSIGNED inside. `build_mesh_polygons` cannot
        # raise (its callers are non-raising), which is why this is a `try`
        # rather than a propagated error.
        try:
            if qhull_shim_available():
                var kbuf = List[Float64](capacity=2 * len(groups))
                for g in range(len(groups)):
                    kbuf.append(groups[g].rtheta)
                    kbuf.append(groups[g].rphi)
                var obuf = List[Int32](length=len(groups), fill=Int32(0))
                var nw = poly_order(
                    Pointer(to=kbuf[0]), len(groups), Pointer(to=obuf[0])
                )
                if nw == len(groups):
                    for k in range(nw):
                        order.append(Int(obuf[k]))
                    got_order = True
        except e:
            # ⚠⚠ LOUD, NOT SWALLOWED. Falling back here silently swaps the
            # REFERENCE'S order for a 70% approximation, and the only symptom
            # is a contact a few millimetres off on two Menagerie scenes —
            # nothing that fails a build or a smoke test. A bare `except` in
            # this file's neighbourhood once left four legs on the wrong hull.
            print(
                "mesh_polygons: nra_poly_order failed (", e, ") — falling back"
                " to REVERSE first-seen order, which agrees with MuJoCo ~70%"
                " of the time. Rebuild the shim with `pixi run build-qhull`."
            )
            order = List[Int]()
            got_order = False
    if not got_order:
        # ⚠ FALLBACK, AND IT IS AN APPROXIMATION — NOT THE REFERENCE'S ORDER.
        # Without the shim the best available is REVERSE first-seen order,
        # which is what front-insertion into a hash bucket looks like and which
        # agrees with the reference 68.7-73.8% of the time against 26.7-31.5%
        # forward (measured over 5 meshes of 2 scenes). A model whose contacts
        # never hit the tie is unaffected either way.
        for g in range(len(groups) - 1, -1, -1):
            order.append(g)

    for oi in range(len(order)):
        var g = order[oi]
        var paths = groups[g].paths()
        for p in range(len(paths)):
            var path = paths[p].copy()
            if len(path) < 3:
                continue
            poly_vertadr.append(len(poly_vert))
            poly_vertnum.append(len(path))
            for k in range(len(path)):
                poly_vert.append(path[k])
            # `MakePolygonNormals`: from the PATH's vertices, not the bucket's
            # quantised direction. The bucket is only a grouping key — rounding
            # it to 0.01 rad would put a visible error into every non-axis-
            # aligned face normal. Measured on the hex fixture: the exact side
            # normal is (0.9333, 0.3592, 0) and the quantised one is
            # (0.9323, 0.3616, 0).
            var n = polygon_normal[DTYPE](
                verts, vert_float_offset, poly_vert,
                poly_vertadr[len(poly_vertadr) - 1], len(path),
            )
            poly_normal.append(n[0])
            poly_normal.append(n[1])
            poly_normal.append(n[2])
            npoly += 1

    # Vertex -> polygon map. Built by scanning polygons in order, so each
    # vertex's list comes out ASCENDING, which is what `m.mesh_polymap` holds
    # and what `intersect` in `multicontact` walks.
    var map_base = len(polymap)
    for v in range(num_verts):
        polymap_adr.append(len(polymap))
        var cnt = 0
        for p in range(npoly):
            var adr = poly_vertadr[len(poly_vertadr) - npoly + p]
            var num = poly_vertnum[len(poly_vertnum) - npoly + p]
            for k in range(num):
                if poly_vert[adr + k] == v:
                    polymap.append(p)
                    cnt += 1
                    break
        polymap_num.append(cnt)
    _ = map_base

    return npoly
