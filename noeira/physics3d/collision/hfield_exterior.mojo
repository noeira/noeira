"""The exterior of a height field, prism by prism (MuJoCo 4.2, `4801ad526`).

A height field is collided one triangular prism at a time, and a prism has walls
the field does not have: the cuts between neighbours, and the diagonal inside a
cell. A contact EPA finds on such a wall pushes sideways out of solid ground.

`hfield_check_and_project` is `mjc_hfieldCheckAndProject`. It reads the prism's
part of the contact (the vertices of the simplex GJK or EPA ended on) and:

  - keeps the contact when that feature is on the field's surface and the
    normal is one the surface has there, given the neighbouring triangles;
  - otherwise looks for the shallowest exterior face of the prism the geom is
    behind, and moves the contact there (the witnesses, depth and normal, and
    the support vertices the manifold is clipped from);
  - or rejects it: the neighbour owns the contact, or no face will do.

Faces: 0 the top, 1 the bottom, 2 to 4 the walls. Wall `2 + k` stands on edge
`k -> k + 1` of the triangle, and holds vertices k, k+1, 3+k, 3+k+1. A set of
vertices or of faces is a bit mask.

Everything is in the field's frame. The prism's position there is the identity.
"""

from std.math import abs, max, min, sqrt

from layout import TileTensor, TensorLayout

from .gjk import _support

comptime HF_ANG_TOL: Float64 = 1e-5
"""Cosine tolerance on products of unit normals."""
comptime HF_DIST_TOL: Float64 = 1e-5
"""Distance tolerance of a point in a face, and of a plane crossed."""
comptime HF_DEPTH_RATIO_MAX: Float64 = 7
"""How much deeper than EPA's a projected contact may be, in the fallbacks."""
comptime HF_PROBE_TILT: Float64 = 0.25
comptime HF_MINVAL: Float64 = 1e-15

comptime HF_VALID: Int = 0
comptime HF_PROJECT: Int = 1
comptime HF_SEAM: Int = 2


struct HFieldGrid[DTYPE: DType](TrivialRegisterPassable):
    """The field a prism was cut from, in the field's own frame: everything but
    the elevations, which go beside it (a struct cannot hold the tensor)."""

    var adr: Int
    var nrow: Int
    var ncol: Int
    var sx: Scalar[Self.DTYPE]
    var sy: Scalar[Self.DTYPE]
    var sz: Scalar[Self.DTYPE]
    var sb: Scalar[Self.DTYPE]
    var dx: Scalar[Self.DTYPE]
    var dy: Scalar[Self.DTYPE]

    @always_inline
    def __init__(
        out self,
        adr: Int, nrow: Int, ncol: Int,
        sx: Scalar[Self.DTYPE], sy: Scalar[Self.DTYPE],
        sz: Scalar[Self.DTYPE], sb: Scalar[Self.DTYPE],
    ):
        self.adr = adr
        self.nrow = nrow
        self.ncol = ncol
        self.sx = sx
        self.sy = sy
        self.sz = sz
        self.sb = sb
        self.dx = (Scalar[Self.DTYPE](2) * sx) / Scalar[Self.DTYPE](ncol - 1)
        self.dy = (Scalar[Self.DTYPE](2) * sy) / Scalar[Self.DTYPE](nrow - 1)

    @always_inline
    def top[
        L_HF_DATA: TensorLayout
    ](
        self,
        data: TileTensor[Self.DTYPE, L_HF_DATA, MutAnyOrigin],
        r: Int, c: Int, tri: Int, k: Int,
    ) -> Tuple[Scalar[Self.DTYPE], Scalar[Self.DTYPE], Scalar[Self.DTYPE]]:
        """Vertex `k` of the top triangle of prism (r, c, tri), counter-clockwise
        from +z (`mjc_hfieldTopTriangle`)."""
        var gc = c
        if k == 2 or (k == 1 and tri == 1):
            gc = c + 1
        var gr = r
        if k == 2 or (k == 0 and tri == 0):
            gr = r + 1
        return (
            self.dx * Scalar[Self.DTYPE](gc) - self.sx,
            self.dy * Scalar[Self.DTYPE](gr) - self.sy,
            rebind[Scalar[Self.DTYPE]](data[self.adr + gr * self.ncol + gc])
            * self.sz,
        )


@always_inline
def _dot[
    DTYPE: DType
](
    ax: Scalar[DTYPE], ay: Scalar[DTYPE], az: Scalar[DTYPE],
    bx: Scalar[DTYPE], by: Scalar[DTYPE], bz: Scalar[DTYPE],
) -> Scalar[DTYPE]:
    return ax * bx + ay * by + az * bz


@always_inline
def _cross[
    DTYPE: DType
](
    ax: Scalar[DTYPE], ay: Scalar[DTYPE], az: Scalar[DTYPE],
    bx: Scalar[DTYPE], by: Scalar[DTYPE], bz: Scalar[DTYPE],
) -> Tuple[Scalar[DTYPE], Scalar[DTYPE], Scalar[DTYPE]]:
    return (ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx)


@always_inline
def _unit[
    DTYPE: DType
](
    x: Scalar[DTYPE], y: Scalar[DTYPE], z: Scalar[DTYPE]
) -> Tuple[Scalar[DTYPE], Scalar[DTYPE], Scalar[DTYPE], Scalar[DTYPE]]:
    """`mju_normalize3`: the unit vector, then the length it had; +x for none."""
    var l = sqrt(x * x + y * y + z * z)
    if l < Scalar[DTYPE](HF_MINVAL):
        return (Scalar[DTYPE](1), Scalar[DTYPE](0), Scalar[DTYPE](0), l)
    return (x / l, y / l, z / l, l)


@always_inline
def _tri_normal[
    DTYPE: DType
](
    ax: Scalar[DTYPE], ay: Scalar[DTYPE], az: Scalar[DTYPE],
    bx: Scalar[DTYPE], by: Scalar[DTYPE], bz: Scalar[DTYPE],
    cx: Scalar[DTYPE], cy: Scalar[DTYPE], cz: Scalar[DTYPE],
) -> Tuple[Scalar[DTYPE], Scalar[DTYPE], Scalar[DTYPE], Scalar[DTYPE]]:
    var n = _cross[DTYPE](
        bx - ax, by - ay, bz - az, cx - ax, cy - ay, cz - az
    )
    return _unit[DTYPE](n[0], n[1], n[2])


@always_inline
def _next3(k: Int) -> Int:
    return 0 if k == 2 else k + 1


@always_inline
def _face_mask(f: Int) -> Int:
    """The vertices of face `f`, as a mask (`hfield_face_mask`)."""
    if f == 0:
        return 0x38
    if f == 1:
        return 0x07
    var e = (1 << (f - 2)) | (1 << _next3(f - 2))
    return e | (e << 3)


@always_inline
def _face_vert(f: Int, i: Int) -> Int:
    """Vertex `i` of face `f`, counter-clockwise from outside
    (`hfieldFaceVerts`); the top and the bottom have three, a wall four."""
    if f == 0:
        return 3 + i
    if f == 1:
        return 0 if i == 0 else 3 - i
    var k = f - 2
    var n = _next3(k)
    if i == 0:
        return 3 + k
    if i == 1:
        return k
    if i == 2:
        return n
    return 3 + n


@always_inline
def _face_index(mask: Int) -> Int:
    """The face of a mask with one bit set (`hfieldFaceIndex`)."""
    var f = 0
    if mask > 1:
        f += 1
    if mask > 2:
        f += 1
    if mask > 4:
        f += 1
    if mask > 8:
        f += 1
    return f


@always_inline
def _face_normal[
    DTYPE: DType
](
    tri: Int, f: Int,
    tnx: Scalar[DTYPE], tny: Scalar[DTYPE], tnz: Scalar[DTYPE],
) -> Tuple[Scalar[DTYPE], Scalar[DTYPE], Scalar[DTYPE]]:
    """The outward normal of face `f`; zero for the diagonal wall, which is
    inside its cell and never exterior (`hfieldFaceNormal`)."""
    var x = Scalar[DTYPE](0)
    var y = Scalar[DTYPE](0)
    var z = Scalar[DTYPE](0)
    if f == 0:
        x = tnx
        y = tny
        z = tnz
    elif f == 1:
        z = Scalar[DTYPE](-1)
    elif tri == 0:
        if f == 2:
            x = Scalar[DTYPE](-1)
        elif f == 4:
            y = Scalar[DTYPE](1)
    else:
        if f == 2:
            y = Scalar[DTYPE](-1)
        elif f == 3:
            x = Scalar[DTYPE](1)
    return (x, y, z)


@always_inline
def _outer_corner(r: Int, c: Int, tri: Int, nrow: Int, ncol: Int, k: Int) -> Bool:
    """Is column `k` of the prism one of the field's four corners?"""
    var vr = r
    if k == 2 or (tri == 0 and k == 0):
        vr = r + 1
    var vc = c
    if k == 2 or (tri == 1 and k == 1):
        vc = c + 1
    return (vr == 0 or vr == nrow - 1) and (vc == 0 or vc == ncol - 1)


@always_inline
def _seam_edge[
    DTYPE: DType, L_HF_DATA: TensorLayout,
](
    grid: HFieldGrid[DTYPE],
    data: TileTensor[DTYPE, L_HF_DATA, MutAnyOrigin],
    prism: Array[Scalar[DTYPE], 18],
    r: Int, c: Int, tri: Int, facemask: Int, k: Int,
    tnx: Scalar[DTYPE], tny: Scalar[DTYPE], tnz: Scalar[DTYPE],
    nx: Scalar[DTYPE], ny: Scalar[DTYPE], nz: Scalar[DTYPE],
) -> Tuple[Int, Bool]:
    """A normal at the top edge `k`: what it is, and does it lean out over the
    edge (`hfieldSeamEdgeCliff`). A ridge between two triangles has every normal
    between theirs; a flat seam, none that leans; a valley, none."""
    var a = 3 * (3 + k)
    var b = 3 * (3 + _next3(k))
    var ex = prism[b + 0] - prism[a + 0]
    var ey = prism[b + 1] - prism[a + 1]
    var ez = prism[b + 2] - prism[a + 2]
    var mo = _cross[DTYPE](ex, ey, ez, tnx, tny, tnz)
    var m = _unit[DTYPE](mo[0], mo[1], mo[2])
    var tol = Scalar[DTYPE](HF_ANG_TOL)
    var flat = m[3] < Scalar[DTYPE](HF_MINVAL)
    var leaned = flat or (
        _dot[DTYPE](nx, ny, nz, m[0], m[1], m[2]) > tol
    )
    var kind = HF_VALID
    # the neighbour across the edge: the diagonal's is in the same cell
    var nr = r
    var nc = c
    if tri == 0:
        if k == 0:
            nc = c - 1
        elif k == 2:
            nr = r + 1
    else:
        if k == 0:
            nr = r - 1
        elif k == 1:
            nc = c + 1
    var inside = (
        nr >= 0 and nr < grid.nrow - 1 and nc >= 0 and nc < grid.ncol - 1
    )
    # over the perimeter the wall below the edge is real
    var perimeter = (facemask & (1 << (2 + k))) != 0
    if leaned and not flat and not perimeter and inside:
        var v0 = grid.top(data, nr, nc, 1 - tri, 0)
        var v1 = grid.top(data, nr, nc, 1 - tri, 1)
        var v2 = grid.top(data, nr, nc, 1 - tri, 2)
        var q = _tri_normal[DTYPE](
            v0[0], v0[1], v0[2], v1[0], v1[1], v1[2], v2[0], v2[1], v2[2]
        )
        if _dot[DTYPE](q[0], q[1], q[2], m[0], m[1], m[2]) > tol:
            var mi = _cross[DTYPE](ex, ey, ez, q[0], q[1], q[2])
            var ml = sqrt(mi[0] * mi[0] + mi[1] * mi[1] + mi[2] * mi[2])
            if ml >= Scalar[DTYPE](HF_MINVAL) and (
                _dot[DTYPE](nx, ny, nz, mi[0], mi[1], mi[2]) > tol * ml
            ):
                kind = HF_PROJECT
        elif _dot[DTYPE](q[0], q[1], q[2], tnx, tny, tnz) > (
            Scalar[DTYPE](1) - tol
        ):
            kind = HF_SEAM
        else:
            kind = HF_PROJECT
    return (kind, leaned)


@always_inline
def _bottom_edge[
    DTYPE: DType
](
    prism: Array[Scalar[DTYPE], 18], facemask: Int, k: Int,
    nx: Scalar[DTYPE], ny: Scalar[DTYPE],
) -> Tuple[Bool, Bool]:
    """A normal at the bottom edge `k`: does it lean over a neighbour's bottom,
    and does it lean out at all (`hfieldBottomEdgeCliff`)."""
    var a = 3 * k
    var b = 3 * _next3(k)
    var mx = prism[b + 1] - prism[a + 1]
    var my = prism[a + 0] - prism[b + 0]
    var ml = sqrt(mx * mx + my * my)
    var leaned = ml >= Scalar[DTYPE](HF_MINVAL) and (
        mx * nx + my * ny > Scalar[DTYPE](HF_ANG_TOL) * ml
    )
    return (leaned and (facemask & (1 << (2 + k))) == 0, leaned)


@always_inline
def _classify[
    DTYPE: DType, L_HF_DATA: TensorLayout,
](
    grid: HFieldGrid[DTYPE],
    data: TileTensor[DTYPE, L_HF_DATA, MutAnyOrigin],
    prism: Array[Scalar[DTYPE], 18],
    r: Int, c: Int, tri: Int, facemask: Int, mark: Int,
    tnx: Scalar[DTYPE], tny: Scalar[DTYPE], tnz: Scalar[DTYPE],
    nx: Scalar[DTYPE], ny: Scalar[DTYPE], nz: Scalar[DTYPE],
    ccd_tol: Scalar[DTYPE],
) -> Int:
    """`hfieldClassifyFeature`: the simplex `mark` with the normal `n`."""
    var tol = Scalar[DTYPE](HF_ANG_TOL)
    var one = Scalar[DTYPE](1)
    var dim = 0
    var v0 = -1
    for v in range(6):
        if mark & (1 << v):
            if v0 < 0:
                v0 = v
            dim += 1
    var common = 0
    for f in range(5):
        if (_face_mask(f) & mark) == mark:
            common |= 1 << f
    var ext = common & facemask
    # EPA's angular error near a right angle goes as sqrt(ccd_tolerance)
    var perp_tol = max(
        tol,
        min(Scalar[DTYPE](1e-2), sqrt(max(Scalar[DTYPE](0), ccd_tol))),
    )
    var kind = HF_PROJECT
    var top = mark >> 3
    var bot = mark & 0x07
    if dim == 0:
        kind = HF_VALID
    elif dim == 3 or (dim == 2 and top != 0 and bot != 0 and top != bot):
        # a triangle, or a wall's diagonal: on an exterior face, along its normal
        if ext != 0:
            var n = _face_normal[DTYPE](tri, _face_index(ext), tnx, tny, tnz)
            if _dot[DTYPE](nx, ny, nz, n[0], n[1], n[2]) >= one - tol:
                kind = HF_VALID
    elif dim == 2:
        # an edge between the two faces in `common`
        if ext == common:
            kind = HF_VALID
        elif ext != 0:
            var f = _face_index(ext)
            var n = _face_normal[DTYPE](tri, f, tnx, tny, tnz)
            var ndn = _dot[DTYPE](nx, ny, nz, n[0], n[1], n[2])
            if ndn <= perp_tol:
                kind = HF_PROJECT
            elif ndn >= one - tol:
                kind = HF_VALID
            elif f == 0:
                var e = _seam_edge[DTYPE](
                    grid, data, prism, r, c, tri, facemask,
                    _face_index(common & 0x1C) - 2, tnx, tny, tnz, nx, ny, nz,
                )
                kind = e[0] if e[1] else HF_PROJECT
            elif f == 1:
                var e = _bottom_edge[DTYPE](
                    prism, facemask, _face_index(common & 0x1C) - 2, nx, ny
                )
                kind = HF_SEAM if e[0] else HF_PROJECT
            else:
                # a vertical edge on the perimeter: the skirt goes on into the
                # next cell, except at the field's corners
                kind = HF_VALID if _outer_corner(
                    r, c, tri, grid.nrow, grid.ncol, v0 % 3
                ) else HF_SEAM
    elif dim == 1:
        # a vertex: valid if one exterior face there has the normal
        var k = v0 % 3
        var k2 = 2 if k == 0 else k - 1
        var seam = False
        var valid = False
        for f in range(5):
            if not valid and (ext & (1 << f)) != 0:
                var n = _face_normal[DTYPE](tri, f, tnx, tny, tnz)
                var ndn = _dot[DTYPE](nx, ny, nz, n[0], n[1], n[2])
                if ndn > perp_tol:
                    if ndn >= one - tol:
                        valid = True
                    elif f >= 2:
                        var corner = _outer_corner(
                            r, c, tri, grid.nrow, grid.ncol, k
                        )
                        if not seam and (
                            corner or abs(-n[1] * nx + n[0] * ny) <= tol
                        ):
                            valid = True
                        else:
                            seam = True
                    elif f == 0:
                        var c1 = HF_VALID
                        var any_lean = False
                        for e in range(2):
                            var ce = _seam_edge[DTYPE](
                                grid, data, prism, r, c, tri, facemask,
                                k if e == 0 else k2,
                                tnx, tny, tnz, nx, ny, nz,
                            )
                            any_lean = any_lean or ce[1]
                            if ce[0] > c1:
                                c1 = ce[0]
                        if any_lean and c1 == HF_VALID:
                            valid = True
                        if any_lean and c1 == HF_SEAM:
                            seam = True
                    else:
                        var b1 = _bottom_edge[DTYPE](prism, facemask, k, nx, ny)
                        var b2 = _bottom_edge[DTYPE](prism, facemask, k2, nx, ny)
                        if b1[0] or b2[0]:
                            seam = True
                        elif b1[1] or b2[1]:
                            valid = True
        if valid:
            kind = HF_VALID
        elif seam:
            kind = HF_SEAM
    return kind


@always_inline
def _in_face[
    DTYPE: DType
](
    px: Scalar[DTYPE], py: Scalar[DTYPE], pz: Scalar[DTYPE],
    prism: Array[Scalar[DTYPE], 18], f: Int,
    nx: Scalar[DTYPE], ny: Scalar[DTYPE], nz: Scalar[DTYPE],
) -> Bool:
    """Is the point inside face `f`, seen along its normal
    (`hfieldPointInFacePrism`)?"""
    var nvert = 3 if f < 2 else 4
    var inside = True
    for i in range(nvert):
        var a = 3 * _face_vert(f, i)
        var b = 3 * _face_vert(f, 0 if i + 1 == nvert else i + 1)
        var m = _cross[DTYPE](
            prism[b + 0] - prism[a + 0],
            prism[b + 1] - prism[a + 1],
            prism[b + 2] - prism[a + 2],
            nx, ny, nz,
        )
        var ml = sqrt(m[0] * m[0] + m[1] * m[1] + m[2] * m[2])
        if ml >= Scalar[DTYPE](HF_MINVAL) and _dot[DTYPE](
            px - prism[a + 0], py - prism[a + 1], pz - prism[a + 2],
            m[0], m[1], m[2],
        ) > Scalar[DTYPE](HF_DIST_TOL) * ml:
            inside = False
    return inside


def hfield_check_and_project[
    DTYPE: DType,
    L_HF_DATA: TensorLayout,
    L_MESH_VERTS: TensorLayout,
    L_MESH_VERT_EDGEADR: TensorLayout,
    L_MESH_EDGES: TensorLayout,
](
    grid: HFieldGrid[DTYPE],
    data: TileTensor[DTYPE, L_HF_DATA, MutAnyOrigin],
    prism: Array[Scalar[DTYPE], 18],
    r: Int, c: Int, tri: Int,
    # the other geom, in the field's frame
    gtype: Int,
    px: Scalar[DTYPE], py: Scalar[DTYPE], pz: Scalar[DTYPE],
    qx: Scalar[DTYPE], qy: Scalar[DTYPE], qz: Scalar[DTYPE], qw: Scalar[DTYPE],
    rad: Scalar[DTYPE], hl: Scalar[DTYPE],
    hx: Scalar[DTYPE], hy: Scalar[DTYPE], hz: Scalar[DTYPE],
    mesh_verts: TileTensor[DTYPE, L_MESH_VERTS, MutAnyOrigin],
    mesh_vert_edgeadr: TileTensor[DTYPE, L_MESH_VERT_EDGEADR, MutAnyOrigin],
    mesh_edges: TileTensor[DTYPE, L_MESH_EDGES, MutAnyOrigin],
    va: Int, mnv: Int,
    margin: Scalar[DTYPE],
    ccd_tol: Scalar[DTYPE],
    # the contact: the support vertices (prism, then geom), the witnesses, and
    # the depth of the INFLATED shapes (negative) with the normal out of the
    # prism. Replaced when the contact is moved, untouched when it is not.
    mut wf2: Array[Scalar[DTYPE], 9],
    mut wfi: Array[Int, 6],
    mut wx: Array[Scalar[DTYPE], 6],
    mut dist: Scalar[DTYPE],
    mut nx: Scalar[DTYPE], mut ny: Scalar[DTYPE], mut nz: Scalar[DTYPE],
) -> Bool:
    """Keep, move or reject (False) the contact of one prism; see the module."""
    var zero = Scalar[DTYPE](0)
    var dtol = Scalar[DTYPE](HF_DIST_TOL)
    var depth = -dist
    if depth < Scalar[DTYPE](HF_MINVAL):
        return True

    var tn = _tri_normal[DTYPE](
        prism[9], prism[10], prism[11], prism[12], prism[13], prism[14],
        prism[15], prism[16], prism[17],
    )
    # the top and the bottom are always exterior, a wall on the perimeter only
    var facemask = 0x3
    if tri == 0:
        if c == 0:
            facemask |= 1 << 2
        if r == grid.nrow - 2:
            facemask |= 1 << 4
    else:
        if r == 0:
            facemask |= 1 << 2
        if c == grid.ncol - 2:
            facemask |= 1 << 3
    var mark = (1 << wfi[0]) | (1 << wfi[1]) | (1 << wfi[2])
    var kind = _classify[DTYPE](
        grid, data, prism, r, c, tri, facemask, mark,
        tn[0], tn[1], tn[2], nx, ny, nz, ccd_tol,
    )
    if kind == HF_VALID:
        return True

    # ---- `hfieldProjectExterior` ---------------------------------------------
    var supp_only = kind == HF_SEAM
    var mh = Scalar[DTYPE](0.5) * margin
    var margin_tol = mh + mh + dtol
    var max_depth = Scalar[DTYPE](HF_DEPTH_RATIO_MAX) * depth + margin_tol
    var cand = facemask
    if (_face_mask(0) & mark) == mark:
        cand &= 0x1
    elif (_face_mask(1) & mark) == mark:
        cand &= 0x2

    var p0x = wx[0]
    var p0y = wx[1]
    var p0z = wx[2]
    var o0x = wx[3]
    var o0y = wx[4]
    var o0z = wx[5]
    var best_f = -1
    var best_score = zero
    var best_vi = -1
    var bsx = zero
    var bsy = zero
    var bsz = zero
    var box = zero
    var boy = zero
    var boz = zero
    # the top's own two queries, which the buried case reads again
    var top_ext = zero
    var top_dist = zero
    var top_vi = -1
    var tsx = zero
    var tsy = zero
    var tsz = zero
    var warm = -1

    for f in range(5):
        if (cand & (1 << f)) != 0:
            var n = _face_normal[DTYPE](tri, f, tn[0], tn[1], tn[2])
            var a = 3 * _face_vert(f, 0)
            var ax = prism[a + 0]
            var ay = prism[a + 1]
            var az = prism[a + 2]
            # how far the geom reaches along +n, then its deepest point along
            # -n, then (a wide geom, below) a point tilted to the face's middle
            var reach = zero
            var score = zero
            var sx = zero
            var sy = zero
            var sz = zero
            var svi = -1
            var tx = zero
            var ty = zero
            var tz = zero
            var tlen = zero
            var ox = zero
            var oy = zero
            var oz = zero
            var fcx = zero
            var fcy = zero
            var fcz = zero
            var probe = False
            var hit = False
            for q in range(3):
                # ⚠ ONE SUPPORT CALL FOR THE THREE QUERIES: a call site is an
                # inlined copy of every geom's support, the hill climb's too.
                var dx = n[0]
                var dy = n[1]
                var dz = n[2]
                if q == 1:
                    dx = -n[0]
                    dy = -n[1]
                    dz = -n[2]
                elif q == 2:
                    var t = Scalar[DTYPE](HF_PROBE_TILT)
                    var u = _unit[DTYPE](
                        -n[0] + t * tx, -n[1] + t * ty, -n[2] + t * tz
                    )
                    dx = u[0]
                    dy = u[1]
                    dz = u[2]
                if q < 2 or probe:
                    var s = _support[DTYPE, NPRISM=18](
                        gtype, px, py, pz, qx, qy, qz, qw,
                        rad, hl, hx, hy, hz,
                        mesh_verts, mesh_vert_edgeadr, mesh_edges, va, mnv,
                        dx, dy, dz, warm, prism,
                    )
                    if q == 0:
                        reach = (
                            _dot[DTYPE](
                                s[0] - ax, s[1] - ay, s[2] - az,
                                n[0], n[1], n[2],
                            ) + mh - mh
                        )
                    elif q == 1:
                        sx = s[0] + mh * dx
                        sy = s[1] + mh * dy
                        sz = s[2] + mh * dz
                        svi = warm
                        score = _dot[DTYPE](
                            sx - ax, sy - ay, sz - az, n[0], n[1], n[2]
                        ) - mh
                        if f == 0:
                            top_ext = reach
                            top_dist = score
                            top_vi = svi
                            tsx = sx
                            tsy = sy
                            tsz = sz
                        # the geom must cross the face's plane
                        if reach >= -dtol and score < zero:
                            var use = _in_face[DTYPE](
                                sx, sy, sz, prism, f, n[0], n[1], n[2]
                            ) and _dot[DTYPE](
                                sx - p0x, sy - p0y, sz - p0z, nx, ny, nz
                            ) <= margin_tol
                            if use:
                                hit = True
                                ox = sx
                                oy = sy
                                oz = sz
                            elif not supp_only and -score <= max_depth:
                                if _in_face[DTYPE](
                                    o0x, o0y, o0z, prism, f, n[0], n[1], n[2]
                                ):
                                    # EPA's own witness, if it is on the -n
                                    # side of the geom and under the face
                                    var de = _dot[DTYPE](
                                        o0x - ax, o0y - ay, o0z - az,
                                        n[0], n[1], n[2],
                                    ) - mh
                                    if _dot[DTYPE](
                                        o0x - px, o0y - py, o0z - pz,
                                        n[0], n[1], n[2],
                                    ) <= margin_tol and de < zero:
                                        hit = True
                                        score = de
                                        ox = o0x
                                        oy = o0y
                                        oz = o0z
                                else:
                                    # `hfieldStraddleProbe`: a wide geom over
                                    # the face with its deepest point far off
                                    var nvert = 3 if f < 2 else 4
                                    for i in range(nvert):
                                        var b = 3 * _face_vert(f, i)
                                        fcx += prism[b + 0]
                                        fcy += prism[b + 1]
                                        fcz += prism[b + 2]
                                    var inv = (
                                        Scalar[DTYPE](1) / Scalar[DTYPE](nvert)
                                    )
                                    fcx *= inv
                                    fcy *= inv
                                    fcz *= inv
                                    tx = fcx - sx
                                    ty = fcy - sy
                                    tz = fcz - sz
                                    var tdn = _dot[DTYPE](
                                        tx, ty, tz, n[0], n[1], n[2]
                                    )
                                    var u = _unit[DTYPE](
                                        tx - tdn * n[0],
                                        ty - tdn * n[1],
                                        tz - tdn * n[2],
                                    )
                                    tx = u[0]
                                    ty = u[1]
                                    tz = u[2]
                                    tlen = u[3]
                                    probe = tlen >= Scalar[DTYPE](HF_MINVAL)
                    else:
                        var ex = s[0] + mh * dx - sx
                        var ey = s[1] + mh * dy - sy
                        var ez = s[2] + mh * dz - sz
                        var den = _dot[DTYPE](ex, ey, ez, tx, ty, tz)
                        if den > Scalar[DTYPE](HF_MINVAL) and tlen <= den + dtol:
                            var al = min(Scalar[DTYPE](1), tlen / den)
                            var ix = sx + al * ex
                            var iy = sy + al * ey
                            var iz = sz + al * ez
                            var di = _dot[DTYPE](
                                ix - ax, iy - ay, iz - az, n[0], n[1], n[2]
                            ) - mh
                            if (
                                _dot[DTYPE](
                                    ix - px, iy - py, iz - pz,
                                    n[0], n[1], n[2],
                                ) <= margin_tol
                                and di < zero
                                and -di <= max_depth
                            ):
                                hit = True
                                score = di
                                ox = fcx + (mh + di) * n[0]
                                oy = fcy + (mh + di) * n[1]
                                oz = fcz + (mh + di) * n[2]
            if hit and (best_f < 0 or score > best_score):
                best_f = f
                best_score = score
                best_vi = svi
                bsx = sx
                bsy = sy
                bsz = sz
                box = ox
                boy = oy
                boz = oz

    # buried: the geom is centred over this prism, under its top and above its
    # bottom; it goes out through the top
    if best_f < 0 and (cand & 0x1) != 0:
        var allow = _dot[DTYPE](
            px - prism[9], py - prism[10], pz - prism[11], tn[0], tn[1], tn[2]
        ) <= margin_tol
        if supp_only:
            allow = top_ext < -dtol
        # the bottom's normal is -z, and its plane z = prism[2]
        if (
            allow
            and prism[2] - pz <= margin_tol
            and top_dist < zero
            and _in_face[DTYPE](px, py, pz, prism, 0, tn[0], tn[1], tn[2])
        ):
            best_f = 0
            best_score = top_dist
            best_vi = top_vi
            bsx = tsx
            bsy = tsy
            bsz = tsz
            box = tsx
            boy = tsy
            boz = tsz
    if best_f < 0:
        return False

    var bn = _face_normal[DTYPE](tri, best_f, tn[0], tn[1], tn[2])
    nx = bn[0]
    ny = bn[1]
    nz = bn[2]
    dist = best_score
    wx[0] = box - best_score * nx
    wx[1] = boy - best_score * ny
    wx[2] = boz - best_score * nz
    wx[3] = box
    wx[4] = boy
    wx[5] = boz
    # the manifold is clipped from the face, and from the geom's deepest vertex
    wfi[0] = _face_vert(best_f, 0)
    wfi[1] = _face_vert(best_f, 1)
    wfi[2] = _face_vert(best_f, 2)
    for i in range(3):
        wf2[3 * i + 0] = bsx
        wf2[3 * i + 1] = bsy
        wf2[3 * i + 2] = bsz
        wfi[3 + i] = best_vi
    return True
