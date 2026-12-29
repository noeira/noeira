"""`<flexcomp>` compiled here: an interpolated volume GRID, and a 2D grid
whose vertices are bodies (a shell, cloth: `parser/flexcomp_shell.mojo`).

What MuJoCo's compiler does for `<flexcomp type="grid" dim="3"
dof="trilinear">` (or `"quadratic"`), read in `user_flexcomp.cc` and
`user_mesh.cc` of 4.0.1 and written out as one routine, `compile_flex_grid`,
whose result is held array by array against MuJoCo's compiled model
(`tests/physics3d/test_flex_compile_vs_mujoco.mojo`).

WHAT A GRID FLEX IS MADE OF

- VERTICES (`GridData`, user_mesh.cc): a lattice of `count` points `spacing`
  apart, centred, then moved to `pos`; index `ix*ny*nz + iy*nz + iz`.
- ELEMENTS: six tetrahedra per lattice cube (`cube2tets`), each turned so
  that its faces look outward (`mjCFlex::Compile`: vertices 1 and 2 swapped
  when `(v1-v0) x (v2-v0) . (v3-v0) > 0`).
- NODES (`mjCFlexcomp::Make`): the corners of `cellcount` cells (one cell
  unless `cellcount` says otherwise) laid over the vertices' bounding box,
  `order` per cell side plus one; node `(i, j, k)` at index `i*ny*nz + j*nz
  + k`. Each node is a body on three slides with a share of the mass.
- MASSES (`NodeMassWeight`): per node, the sum over the cells it belongs to
  of the product of the one-dimensional weights (1/2, 1/2 for a trilinear
  cell; Simpson's 1/6, 2/3, 1/6 for a quadratic one), scaled so that the
  total is the flex's `mass`. A body's inertia is `mass * 2 inertiabox^2 /
  3` on each axis.
- REST COORDINATES (`vert0`): each vertex's position in the nodes' bounding
  box, in [0, 1]^3, and `vertcell`: the cell those coordinates fall in.
- STIFFNESS (`ComputeLinearStiffness`): one `(3 npe)^2` matrix per cell,
  MINUS the linear-elastic stiffness of the cell's shape functions, by
  Gauss-Legendre quadrature with `order + 1` points per axis. The cells of
  a grid are congruent: MuJoCo computes the first one and copies it.
- LAYERS (`CreateShell`): an element with a face no other element shares is
  in layer 0; the others, their distance to those through shared faces.
- THE SHELL: those unshared faces, the surface that is drawn.

A 2D GRID (`dim="2"`, `dof="full"`, the default): one body per vertex,
named `name_<i>`, on three slides; triangles, edges, flaps, the membrane
metric and the bending stencils compiled by `compile_shell_grid`, bit for
bit against MuJoCo (`tests/physics3d/test_flex_shell_compile_vs_mujoco.mojo`).

NOT HERE, and `read_flexcomps` refuses each by name: the other `type`s
(box, ellipsoid, cylinder, mesh), whose cells are only partly filled and
take MuJoCo's Finite Cell weights (850 lines of `ComputeCellEmpty`); a
rotated flexcomp (`quat`, `euler`); a flexcomp inside a body (its nodes
would ride that body's frame); pins on a volume grid; edge and strain equalities; a volume
grid whose every vertex is a body; an interpolated 2D grid; 1D flexes.

IN THE LOADER. `read_flexcomps` reads the `<flexcomp>` elements of an MJCF
text into `FlexcompSpec`s; `expand_flexcomps` replaces each element with the
bodies it generates (one per node, an inertial and three slides, named
`name_i_j_k` as MuJoCo names them), which is all the rest of the loader has
to see; `flex/loader.mojo` builds the flex itself from the same specs.
"""

from std.math import sqrt, pi, sin, cos

from .xml_parser import (
    _trim,
    _extract_attr,
    _parse_float,
    _parse_int_str,
    _find_tag,
)
from .flexcomp_shell import (
    ShellGrid, compile_shell_grid, ELASTIC2D_NONE, ELASTIC2D_BEND, ELASTIC2D_STRETCH,
    ELASTIC2D_BOTH,
)


struct FlexGrid[DTYPE: DType](Movable):
    """A compiled grid flex: MuJoCo's `flex_*` arrays for it, and its node
    bodies."""

    var order: Int
    var cx: Int
    var cy: Int
    var cz: Int
    # vertices (world, 3 per vertex), elements (4 vertices each), layers
    var vert: List[Scalar[Self.DTYPE]]
    var elem: List[Int]
    var elemlayer: List[Int]
    # the surface: the faces only one element has, 3 vertices each
    var shell: List[Int]
    # nodes: world positions (also `flex_node0` for a flex whose parent is
    # the world), masses, and the inertia of each node's body (one number:
    # the three axes are equal)
    var node: List[Scalar[Self.DTYPE]]
    var node_mass: List[Scalar[Self.DTYPE]]
    var node_inertia: List[Scalar[Self.DTYPE]]
    var vert0: List[Scalar[Self.DTYPE]]
    var vertcell: List[Int]
    var stiffness: List[Scalar[Self.DTYPE]]

    def __init__(out self):
        self.order = 1
        self.cx = 1
        self.cy = 1
        self.cz = 1
        self.vert = List[Scalar[Self.DTYPE]]()
        self.elem = List[Int]()
        self.elemlayer = List[Int]()
        self.shell = List[Int]()
        self.node = List[Scalar[Self.DTYPE]]()
        self.node_mass = List[Scalar[Self.DTYPE]]()
        self.node_inertia = List[Scalar[Self.DTYPE]]()
        self.vert0 = List[Scalar[Self.DTYPE]]()
        self.vertcell = List[Int]()
        self.stiffness = List[Scalar[Self.DTYPE]]()


def _phi[DTYPE: DType](s: Scalar[DTYPE], i: Int, order: Int) -> Scalar[DTYPE]:
    """`phi` of user_flexcomp.cc: the one-dimensional shape function."""
    comptime S = Scalar[DTYPE]
    if order == 1:
        return S(1) - s if i == 0 else s
    if i == 0:
        return S(2) * s * s - S(3) * s + S(1)
    if i == 1:
        return S(4) * (s - s * s)
    return S(2) * s * s - s


def _dphi[DTYPE: DType](s: Scalar[DTYPE], i: Int, order: Int) -> Scalar[DTYPE]:
    comptime S = Scalar[DTYPE]
    if order == 1:
        return S(-1) if i == 0 else S(1)
    if i == 0:
        return S(4) * s - S(3)
    if i == 1:
        return S(4) * (S(1) - S(2) * s)
    return S(4) * s - S(1)


def gauss_legendre_unit[DTYPE: DType](
    n: Int, mut points: List[Scalar[DTYPE]], mut weights: List[Scalar[DTYPE]]
) raises:
    """`quadratureGaussLegendre` on [0, 1], 2 or 3 points, in MuJoCo's
    order of points."""
    comptime assert DTYPE.is_floating_point()
    comptime S = Scalar[DTYPE]
    var p0 = (S(0) + S(1)) / S(2)
    var dpdx = (S(1) - S(0)) / S(2)
    points.clear()
    weights.clear()
    if n == 2:
        points.append(-dpdx / sqrt(S(3)) + p0)
        points.append(dpdx / sqrt(S(3)) + p0)
        weights.append(dpdx)
        weights.append(dpdx)
    elif n == 3:
        points.append(p0)
        points.append(-dpdx * sqrt(S(3) / S(5)) + p0)
        points.append(dpdx * sqrt(S(3) / S(5)) + p0)
        weights.append(S(8) / S(9) * dpdx)
        weights.append(S(5) / S(9) * dpdx)
        weights.append(S(5) / S(9) * dpdx)
    else:
        raise Error("gauss_legendre_unit: 2 or 3 points")


def linear_stiffness_cell[DTYPE: DType](
    pos: List[Scalar[DTYPE]],
    young: Scalar[DTYPE],
    poisson: Scalar[DTYPE],
    order: Int,
    mut k: List[Scalar[DTYPE]],
) raises:
    """`ComputeLinearStiffness` for a full cell: `k` (OVERWRITTEN, `(3 n)^2`
    entries, row-major) is MINUS the stiffness of the box cell whose `n =
    (order+1)^3` node positions are `pos`.

        lambda div(u) div(v) + 2 mu sym(grad u) : sym(grad v)

    integrated with `order + 1` Gauss points per axis. Written in the
    reference's order of operations: the sum over the quadrature points is
    the outer loop, and each entry takes its two terms one after the other.
    """
    comptime assert DTYPE.is_floating_point()
    comptime S = Scalar[DTYPE]
    var nbasis = order + 1
    var n = nbasis * nbasis * nbasis
    var ndof = 3 * n
    var dx = pos[3 * (n - 1)] - pos[0]
    var dy = pos[3 * (n - 1) + 1] - pos[1]
    var dz = pos[3 * (n - 1) + 2] - pos[2]
    var det_j = dx * dy * dz
    var inv_j = Array[S, 3](fill=S(0))
    inv_j[0] = S(1) / dx
    inv_j[1] = S(1) / dy
    inv_j[2] = S(1) / dz
    var la = young * poisson / (S(1) + poisson) / (S(1) - S(2) * poisson)
    var mu = young / (S(2) * (S(1) + poisson))
    k.clear()
    k.resize(ndof * ndof, S(0))
    var points = List[S]()
    var weight = List[S]()
    gauss_legendre_unit[DTYPE](nbasis, points, weight)
    var grad = List[S](length=3 * n, fill=S(0))
    for ps in range(nbasis):
        for pt in range(nbasis):
            for pu in range(nbasis):
                var s = points[ps]
                var t = points[pt]
                var u = points[pu]
                var dvol = weight[ps] * weight[pt] * weight[pu] * det_j
                var dof = 0
                for bx in range(nbasis):
                    for by in range(nbasis):
                        for bz in range(nbasis):
                            grad[3 * dof] = (
                                _dphi[DTYPE](s, bx, order) * _phi[DTYPE](t, by, order)
                                * _phi[DTYPE](u, bz, order)
                            )
                            grad[3 * dof + 1] = (
                                _phi[DTYPE](s, bx, order) * _dphi[DTYPE](t, by, order)
                                * _phi[DTYPE](u, bz, order)
                            )
                            grad[3 * dof + 2] = (
                                _phi[DTYPE](s, bx, order) * _phi[DTYPE](t, by, order)
                                * _dphi[DTYPE](u, bz, order)
                            )
                            dof += 1
                for i in range(n):
                    for j in range(n):
                        # `du` has one non-zero row, `kk`, holding the
                        # gradient of node i scaled per axis; `dv` likewise,
                        # row `l`, node j
                        var gi = Array[S, 3](fill=S(0))
                        var gj = Array[S, 3](fill=S(0))
                        for a in range(3):
                            gi[a] = inv_j[a] * grad[3 * i + a]
                            gj[a] = inv_j[a] * grad[3 * j + a]
                        for kk in range(3):
                            for l in range(3):
                                # trace(du) = du[kk][kk], trace(dv) = dv[l][l]
                                var e = ndof * (3 * i + kk) + 3 * j + l
                                k[e] -= la * gi[kk] * gj[l] * dvol
                                # trace(sym(du) sym(dv)): sym(du)[a][b] is
                                # gi[b]/2 on row kk plus gi[a]/2 on column kk
                                # (the reference sums each row of the
                                # product, then the three rows)
                                var rows = Array[S, 3](fill=S(0))
                                for a in range(3):
                                    var row = S(0)
                                    for b in range(3):
                                        var su = S(0)
                                        if a == kk:
                                            su += gi[b]
                                        if b == kk:
                                            su += gi[a]
                                        su = su / S(2)
                                        # sym(dv)[b][a]
                                        var sv = S(0)
                                        if b == l:
                                            sv += gj[a]
                                        if a == l:
                                            sv += gj[b]
                                        sv = sv / S(2)
                                        if b == 0:
                                            row = su * sv
                                        else:
                                            row += su * sv
                                    rows[a] = row
                                var tr = rows[0] + rows[1] + rows[2]
                                k[e] -= S(2) * mu * tr * dvol


def compile_flex_grid[DTYPE: DType](
    count_x: Int,
    count_y: Int,
    count_z: Int,
    spacing: Array[Scalar[DTYPE], 3],
    pos: Array[Scalar[DTYPE], 3],
    order: Int,
    cell_x: Int,
    cell_y: Int,
    cell_z: Int,
    mass: Scalar[DTYPE],
    inertiabox: Scalar[DTYPE],
    young: Scalar[DTYPE],
    poisson: Scalar[DTYPE],
) raises -> FlexGrid[DTYPE]:
    """A grid flex of `count` vertices `spacing` apart centred at `pos`,
    interpolated by `cell_x cell_y cell_z` cells of `order` 1 (trilinear)
    or 2 (quadratic)."""
    comptime assert DTYPE.is_floating_point()
    comptime S = Scalar[DTYPE]
    if count_x < 2 or count_y < 2 or count_z < 2:
        raise Error("compile_flex_grid: a volume grid needs two points per axis")
    if order != 1 and order != 2:
        raise Error("compile_flex_grid: order 1 (trilinear) or 2 (quadratic)")
    if cell_x < 1 or cell_y < 1 or cell_z < 1:
        raise Error("compile_flex_grid: cellcount must be positive")
    var g = FlexGrid[DTYPE]()
    g.order = order
    g.cx = cell_x
    g.cy = cell_y
    g.cz = cell_z
    var count = Array[Int, 3](fill=0)
    count[0] = count_x
    count[1] = count_y
    count[2] = count_z

    # ── vertices and tetrahedra (`GridData`), then the pose ──────────────
    var cube = Array[Int, 24](fill=0)
    var c2t = [0, 3, 1, 7, 0, 1, 4, 7, 1, 3, 2, 7, 1, 2, 6, 7, 1, 5, 4, 7, 1, 6, 5, 7]
    for i in range(24):
        cube[i] = c2t[i]
    var half = S(0.5)
    for ix in range(count_x):
        for iy in range(count_y):
            for iz in range(count_z):
                # (the pose is added in a second pass, below)
                g.vert.append(spacing[0] * (S(Float64(ix)) - half * S(Float64(count_x - 1))))
                g.vert.append(spacing[1] * (S(Float64(iy)) - half * S(Float64(count_y - 1))))
                g.vert.append(spacing[2] * (S(Float64(iz)) - half * S(Float64(count_z - 1))))
                if ix < count_x - 1 and iy < count_y - 1 and iz < count_z - 1:
                    var v = Array[Int, 8](fill=0)
                    v[0] = count_z * count_y * ix + count_z * iy + iz
                    v[1] = count_z * count_y * (ix + 1) + count_z * iy + iz
                    v[2] = count_z * count_y * (ix + 1) + count_z * (iy + 1) + iz
                    v[3] = count_z * count_y * ix + count_z * (iy + 1) + iz
                    v[4] = v[0] + 1
                    v[5] = v[1] + 1
                    v[6] = v[2] + 1
                    v[7] = v[3] + 1
                    for s in range(6):
                        for q in range(4):
                            g.elem.append(v[cube[4 * s + q]])
    var nvert = count_x * count_y * count_z
    var nelem = len(g.elem) // 4
    # ⚠ THE POSE IS ADDED TO THE STORED PRODUCT, NOT IN THE SAME EXPRESSION.
    # MuJoCo builds the lattice, then moves it (`mjuu_trnVecPose`): a product
    # rounded, then a sum rounded. `spacing * k + pos` in one expression is
    # fused into one rounding here, and a coordinate that cancels to nearly
    # zero then differs from MuJoCo's by the product's rounding (measured:
    # 7e-18 on a vertex at 0.04 * -2.5 + 0.1).
    for i in range(nvert):
        for r in range(3):
            g.vert[3 * i + r] = g.vert[3 * i + r] + pos[r]

    # ── the bounding box of the vertices, and the nodes over it ──────────
    var lo = Array[S, 3](fill=S(0))
    var hi = Array[S, 3](fill=S(0))
    for r in range(3):
        lo[r] = g.vert[r]
        hi[r] = g.vert[r]
    for i in range(nvert):
        for r in range(3):
            var x = g.vert[3 * i + r]
            if x < lo[r]:
                lo[r] = x
            if x > hi[r]:
                hi[r] = x
    var nx = cell_x * order + 1
    var ny = cell_y * order + 1
    var nz = cell_z * order + 1
    var nn = nx * ny * nz
    var w1 = Array[S, 3](fill=S(0))
    if order == 1:
        w1[0] = S(0.5)
        w1[1] = S(0.5)
    else:
        w1[0] = S(1) / S(6)
        w1[1] = S(2) / S(3)
        w1[2] = S(1) / S(6)
    var total = S(0)
    for gi in range(nx):
        for gj in range(ny):
            for gk in range(nz):
                var s = S(Float64(gi) / Float64(cell_x * order))
                var t = S(Float64(gj) / Float64(cell_y * order))
                var u = S(Float64(gk) / Float64(cell_z * order))
                g.node.append(lo[0] + s * (hi[0] - lo[0]))
                g.node.append(lo[1] + t * (hi[1] - lo[1]))
                g.node.append(lo[2] + u * (hi[2] - lo[2]))
                # `NodeMassWeight`, every cell full
                var ci_min = 0 if gi == 0 else (gi - 1) // order
                var ci_max = gi // order
                if ci_max > cell_x - 1:
                    ci_max = cell_x - 1
                var cj_min = 0 if gj == 0 else (gj - 1) // order
                var cj_max = gj // order
                if cj_max > cell_y - 1:
                    cj_max = cell_y - 1
                var ck_min = 0 if gk == 0 else (gk - 1) // order
                var ck_max = gk // order
                if ck_max > cell_z - 1:
                    ck_max = cell_z - 1
                var weight = S(0)
                for ci in range(ci_min, ci_max + 1):
                    for cj in range(cj_min, cj_max + 1):
                        for ck in range(ck_min, ck_max + 1):
                            weight += (
                                w1[gi - ci * order] * w1[gj - cj * order]
                                * w1[gk - ck * order]
                            )
                g.node_mass.append(weight)
                g.node_inertia.append(
                    weight * (S(2) * inertiabox * inertiabox) / S(3)
                )
                total += weight
    if total > S(0):
        var scale = mass / total
        for i in range(nn):
            g.node_mass[i] = g.node_mass[i] * scale
            g.node_inertia[i] = g.node_inertia[i] * scale

    # ── outward tetrahedra (`mjCFlex::Compile`) ───────────────────────────
    for e in range(nelem):
        var a = g.elem[4 * e]
        var b = g.elem[4 * e + 1]
        var c = g.elem[4 * e + 2]
        var d = g.elem[4 * e + 3]
        var v01 = Array[S, 3](fill=S(0))
        var v02 = Array[S, 3](fill=S(0))
        var v03 = Array[S, 3](fill=S(0))
        for r in range(3):
            v01[r] = g.vert[3 * b + r] - g.vert[3 * a + r]
            v02[r] = g.vert[3 * c + r] - g.vert[3 * a + r]
            v03[r] = g.vert[3 * d + r] - g.vert[3 * a + r]
        var n0 = v01[1] * v02[2] - v01[2] * v02[1]
        var n1 = v01[2] * v02[0] - v01[0] * v02[2]
        var n2 = v01[0] * v02[1] - v01[1] * v02[0]
        if n0 * v03[0] + n1 * v03[1] + n2 * v03[2] > S(0):
            g.elem[4 * e + 1] = c
            g.elem[4 * e + 2] = b

    # ── rest coordinates and cells (`vert0`, `vertcell`) ──────────────────
    var nlo = Array[S, 3](fill=S(1e30))
    var nhi = Array[S, 3](fill=S(-1e30))
    for i in range(nn):
        for r in range(3):
            var x = g.node[3 * i + r]
            if x < nlo[r]:
                nlo[r] = x
            if x > nhi[r]:
                nhi[r] = x
    var cells = Array[Int, 3](fill=0)
    cells[0] = cell_x
    cells[1] = cell_y
    cells[2] = cell_z
    for j in range(nvert):
        var cc = Array[Int, 3](fill=0)
        for r in range(3):
            var extent = nhi[r] - nlo[r]
            var coord = S(0.5)
            if extent > S(1e-15):
                coord = (g.vert[3 * j + r] - nlo[r]) / extent
            g.vert0.append(coord)
            # floor(coord * c), clamped
            var f = Float64(coord) * Float64(cells[r])
            var ci = Int(f)
            if Float64(ci) > f:
                ci -= 1
            if ci < 0:
                ci = 0
            if ci > cells[r] - 1:
                ci = cells[r] - 1
            cc[r] = ci
        g.vertcell.append(cc[0] * cell_y * cell_z + cc[1] * cell_z + cc[2])

    # ── the stiffness: the first cell's, copied to every cell ─────────────
    var npe = (order + 1) * (order + 1) * (order + 1)
    var nd = 3 * npe
    var cell_pos = List[S](capacity=3 * npe)
    for li in range(order + 1):
        for lj in range(order + 1):
            for lk in range(order + 1):
                var gidx = li * ny * nz + lj * nz + lk
                for r in range(3):
                    cell_pos.append(g.node[3 * gidx + r])
    var kc = List[S]()
    linear_stiffness_cell[DTYPE](cell_pos, young, poisson, order, kc)
    var ncell = cell_x * cell_y * cell_z
    g.stiffness.resize(ncell * nd * nd, S(0))
    for fe in range(ncell):
        for i in range(nd * nd):
            g.stiffness[fe * nd * nd + i] = kc[i]

    # ── layers (`CreateShell`): distance to the border through shared faces ─
    flex_elem_layers(g.elem, nvert, g.elemlayer)
    flex_shell(g.elem, nvert, g.shell)
    return g^


def flex_elem_layers(
    elem: List[Int], nvert: Int, mut layer: List[Int]
) raises:
    """`elemlayer` of tetrahedra.

    0 for an element with a face no other
    element has, else the least number of shared faces to cross to reach
    one. (MuJoCo relaxes `layer[e1] <= layer[e2] + 1` over the pairs of
    elements with a common face until nothing changes: the same distances.)
    """
    var nelem = len(elem) // 4
    # every face as a key of its three sorted vertices
    var owner = Dict[Int, Int]()
    var nb = List[Int](length=4 * nelem, fill=-1)
    var border = List[Bool](length=nelem, fill=False)
    var faces = [0, 1, 2, 0, 2, 3, 0, 3, 1, 1, 3, 2]
    for e in range(nelem):
        for f in range(4):
            var a = elem[4 * e + faces[3 * f]]
            var b = elem[4 * e + faces[3 * f + 1]]
            var c = elem[4 * e + faces[3 * f + 2]]
            if a > b:
                var t = a
                a = b
                b = t
            if b > c:
                var t = b
                b = c
                c = t
            if a > b:
                var t = a
                a = b
                b = t
            var key = (a * nvert + b) * nvert + c
            if key in owner:
                var other = owner[key]
                if other < 0:
                    raise Error("flex_elem_layers: a face shared by three elements")
                nb[4 * e + f] = other // 4
                nb[other] = e
                owner[key] = -1
            else:
                owner[key] = 4 * e + f
    layer.clear()
    layer.resize(nelem, nelem + 1)
    var queue = List[Int]()
    for e in range(nelem):
        for f in range(4):
            if nb[4 * e + f] < 0:
                border[e] = True
        if border[e]:
            layer[e] = 0
            queue.append(e)
    var head = 0
    while head < len(queue):
        var e = queue[head]
        head += 1
        for f in range(4):
            var o = nb[4 * e + f]
            if o >= 0 and layer[o] > layer[e] + 1:
                layer[o] = layer[e] + 1
                queue.append(o)


def flex_shell(elem: List[Int], nvert: Int, mut shell: List[Int]) raises:
    """`flex_shell`: the faces no other tetrahedron shares, three vertices
    each, wound as their tetrahedron has them (outward once the elements are
    turned), in MuJoCo's order: by the face's SORTED vertices
    (`CreateShell` sorts its fragments and emits the unpaired ones). It is
    the surface the viewer draws."""
    var nelem = len(elem) // 4
    # a face's key, and where it came from; -1 once a second element has it
    var owner = Dict[Int, Int]()
    # `CreateShell`'s fragments: n: (0,1,2), n+1: (0,3,1), n+2: (0,2,3), n+3: (1,3,2)
    var faces = [0, 1, 2, 0, 3, 1, 0, 2, 3, 1, 3, 2]
    for e in range(nelem):
        for f in range(4):
            var a = elem[4 * e + faces[3 * f]]
            var b = elem[4 * e + faces[3 * f + 1]]
            var c = elem[4 * e + faces[3 * f + 2]]
            if a > b:
                var t = a
                a = b
                b = t
            if b > c:
                var t = b
                b = c
                c = t
            if a > b:
                var t = a
                a = b
                b = t
            var key = (a * nvert + b) * nvert + c
            if key in owner:
                owner[key] = -1
            else:
                owner[key] = 4 * e + f
    var keys = List[Int]()
    for entry in owner.items():
        if entry.value >= 0:
            keys.append(entry.key)
    # ascending keys are the sorted triples in lexicographic order
    _sort_ints(keys)
    shell.clear()
    for i in range(len(keys)):
        var of = owner[keys[i]]
        var e = of // 4
        var f = of % 4
        for q in range(3):
            shell.append(elem[4 * e + faces[3 * f + q]])


def _sort_ints(mut a: List[Int]):
    """Ascending, in place (a bottom-up merge sort)."""
    var n = len(a)
    var b = List[Int](length=n, fill=0)
    var width = 1
    while width < n:
        var lo = 0
        while lo < n:
            var mid = lo + width
            if mid > n:
                mid = n
            var hi = lo + 2 * width
            if hi > n:
                hi = n
            var i = lo
            var j = mid
            var k = lo
            while i < mid and j < hi:
                if a[i] <= a[j]:
                    b[k] = a[i]
                    i += 1
                else:
                    b[k] = a[j]
                    j += 1
                k += 1
            while i < mid:
                b[k] = a[i]
                i += 1
                k += 1
            while j < hi:
                b[k] = a[j]
                j += 1
                k += 1
            lo = hi
        for i in range(n):
            a[i] = b[i]
        width = 2 * width


# ═══════════════════════════════════════════════════════════════════════════
# The `<flexcomp>` element
# ═══════════════════════════════════════════════════════════════════════════


struct FlexcompSpec(Copyable, Movable):
    """One `<flexcomp type="grid" dim="3" dof="trilinear|quadratic">` or
    `<flexcomp type="grid" dim="2">`, its attributes and those of its
    `<elasticity>` and `<contact>` children, with MuJoCo's defaults where the
    element is silent (`mjCFlexcomp::mjCFlexcomp`, `mjs_defaultFlex`: `dim`
    2, `thickness` -1, `elastic2d` none)."""

    var name: String
    var dim: Int
    var thickness: Float64
    var elastic2d: Int
    var count: List[Int]
    var spacing: List[Float64]
    var pos: List[Float64]
    var order: Int
    var cells: List[Int]
    var mass: Float64
    var inertiabox: Float64
    var young: Float64
    var poisson: Float64
    var damping: Float64
    var radius: Float64
    var margin: Float64
    var gap: Float64
    var condim: Int
    var priority: Int
    var contype: Int
    var conaffinity: Int
    var friction: List[Float64]
    var solref: List[Float64]
    var solimp: List[Float64]
    var activelayers: Int
    # a 2D grid's pinned vertices (`<pin>`: `id`, `range`, `grid`,
    # `gridrange`), one flag per vertex; empty when none is pinned. A pinned
    # vertex has no body: it stays where the grid puts it, on the world
    var pinned: List[Bool]
    # a 2D grid's self-collision (`<contact selfcollide>`), MuJoCo's
    # `mjtFlexSelf`: none 0, narrow 1, (bvh 2, not built), sap 3, auto 4,
    # the default; `<flag midphase="disable">` makes sap and auto narrow
    var selfcollide: Int
    # its orientation (w, x, y, z): `quat`, `euler` or `axisangle` under the
    # document's `<compiler angle eulerseq>`; a 2D grid only
    var quat: List[Float64]
    # False under `<flag midphase="disable">`: MuJoCo then pairs a geom with
    # every element in geom order and filters by its bounding sphere alone
    var midphase: Bool
    # False under `<flag island="disable">` (a model flag; the flex path
    # carries it to the solve, which builds islands on that path only)
    var island: Bool
    # where the element is in the text it was read from
    var start: Int
    var end: Int

    def __init__(out self):
        self.name = String("")
        self.dim = 2
        self.thickness = -1.0
        self.elastic2d = ELASTIC2D_NONE
        self.count = [10, 10, 10]
        self.spacing = [0.02, 0.02, 0.02]
        self.pos = [0.0, 0.0, 0.0]
        self.order = 1
        self.cells = [1, 1, 1]
        self.mass = 1.0
        self.inertiabox = 0.005
        self.young = 0.0
        self.poisson = 0.0
        self.damping = 0.0
        self.radius = 0.005
        self.margin = 0.0
        self.gap = 0.0
        self.condim = 3
        self.priority = 0
        self.contype = 1
        self.conaffinity = 1
        self.friction = [1.0, 0.005, 0.0001]
        self.solref = [0.02, 1.0]
        self.solimp = [0.9, 0.95, 0.001, 0.5, 2.0]
        self.activelayers = 1
        self.pinned = List[Bool]()
        self.selfcollide = 4
        self.quat = [1.0, 0.0, 0.0, 0.0]
        self.midphase = True
        self.island = True
        self.start = 0
        self.end = 0


def _words(s: String) -> List[String]:
    var out = List[String]()
    var cur = String("")
    for i in range(s.byte_length()):
        var ch = String(s[byte = i : i + 1])
        if ch == " " or ch == "\t" or ch == "\n" or ch == "\r" or ch == ",":
            if cur.byte_length() > 0:
                out.append(cur)
                cur = String("")
        else:
            cur += ch
    if cur.byte_length() > 0:
        out.append(cur)
    return out^


def _read_floats(tag: String, attr: String, mut into: List[Float64]):
    """Overwrite the first entries of `into` with the attribute's numbers,
    as MuJoCo's reader fills what is given and keeps the rest."""
    var w = _words(_trim(_extract_attr(tag, attr)))
    for i in range(len(w)):
        if i < len(into):
            into[i] = _parse_float(w[i])


def _read_ints(tag: String, attr: String, mut into: List[Int]) -> Bool:
    var w = _words(_trim(_extract_attr(tag, attr)))
    for i in range(len(w)):
        if i < len(into):
            into[i] = _parse_int_str(w[i])
    return len(w) > 0


def _has(tag: String, attr: String) -> Bool:
    return _trim(_extract_attr(tag, attr)).byte_length() > 0


def _open_depth(xml: String, at: Int, name: String) -> Int:
    """How many `<name>` elements are open at byte `at`."""
    var depth = 0
    var p = 0
    while True:
        var o = _find_tag(xml, "<" + name, p)
        if o == -1 or o >= at:
            break
        var e = xml.find(">", o).or_else(-1)
        if e == -1:
            break
        if String(xml[byte = e - 1 : e]) != "/":
            depth += 1
        p = e + 1
    p = 0
    var close = String("</") + name + ">"
    while True:
        var c = xml.find(close, p).or_else(-1)
        if c == -1 or c >= at:
            break
        depth -= 1
        p = c + close.byte_length()
    return depth


def flexcomp_inside(xml: String, name: String) -> Bool:
    """Whether some `<flexcomp>` of `xml` sits inside a `<name>` element."""
    var p = 0
    while True:
        var o = _find_tag(xml, "<flexcomp", p)
        if o == -1:
            return False
        if _open_depth(xml, o, name) != 0:
            return True
        p = o + 9


def _child_tag(inner: String, name: String) -> String:
    """The opening tag of the first `<name ...>` child in `inner`, or ""."""
    var o = _find_tag(inner, "<" + name, 0)
    if o == -1:
        return String("")
    var e = inner.find(">", o).or_else(-1)
    if e == -1:
        return String("")
    return String(inner[byte = o : e + 1])


def _edge_is_inert(inner: String) -> Bool:
    """Every `<edge>` child says only `equality="false"` (MuJoCo's default:
    no edge equality, no edge stiffness or damping), which compiles to
    nothing."""
    var p = 0
    while True:
        var o = _find_tag(inner, "<edge", p)
        if o == -1:
            return True
        var e = inner.find(">", o).or_else(-1)
        if e == -1:
            return False
        var tag = String(inner[byte = o : e + 1])
        p = e + 1
        if _has(tag, "equality") and _trim(_extract_attr(tag, "equality")) != "false":
            return False
        for attr in ["solref", "solimp", "stiffness", "damping"]:
            if _has(tag, attr):
                return False


def _flexcomp_quat(xml: String, tag: String) raises -> List[Float64]:
    """`mjs_resolveOrientation` for a flexcomp: `quat` as written, else
    `axisangle` or `euler` under the document's `<compiler angle>` (degree
    by default) and `eulerseq` (xyz), else the identity."""
    var deg = pi / 180.0
    var seq = String("xyz")
    var c = _find_tag(xml, "<compiler", 0)
    if c != -1:
        var ce = xml.find(">", c).or_else(-1)
        if ce != -1:
            var ct = String(xml[byte = c : ce + 1])
            if _trim(_extract_attr(ct, "angle")) == "radian":
                deg = 1.0
            var sq = _trim(_extract_attr(ct, "eulerseq"))
            if sq.byte_length() > 0:
                seq = sq
    var degree = deg != 1.0
    if _has(tag, "quat"):
        var w = _words(_trim(_extract_attr(tag, "quat")))
        if len(w) != 4:
            raise Error("physics3d: a <flexcomp> quat needs four numbers")
        return [_parse_float(w[0]), _parse_float(w[1]), _parse_float(w[2]), _parse_float(w[3])]
    if _has(tag, "axisangle"):
        var w = _words(_trim(_extract_attr(tag, "axisangle")))
        if len(w) != 4:
            raise Error("physics3d: a <flexcomp> axisangle needs four numbers")
        var ax: List[Float64] = [_parse_float(w[0]), _parse_float(w[1]), _parse_float(w[2])]
        var ang = _parse_float(w[3])
        if degree:
            ang = ang / 180.0 * pi
        if _normvec(ax) < 1e-14:
            raise Error("physics3d: a <flexcomp> axisangle too small, as MuJoCo says")
        var ang2 = ang / 2.0
        return [cos(ang2), sin(ang2) * ax[0], sin(ang2) * ax[1], sin(ang2) * ax[2]]
    if _has(tag, "euler"):
        var w = _words(_trim(_extract_attr(tag, "euler")))
        if len(w) != 3:
            raise Error("physics3d: a <flexcomp> euler needs three numbers")
        if seq.byte_length() != 3:
            raise Error("physics3d: eulerseq needs three letters")
        var q: List[Float64] = [1.0, 0.0, 0.0, 0.0]
        for i in range(3):
            var e = _parse_float(w[i])
            if degree:
                e = e / 180.0 * pi
            var qrot: List[Float64] = [cos(e / 2.0), 0.0, 0.0, 0.0]
            var sa = sin(e / 2.0)
            var c = String(seq[byte = i : i + 1])
            if c == "x" or c == "X":
                qrot[1] = sa
            elif c == "y" or c == "Y":
                qrot[2] = sa
            elif c == "z" or c == "Z":
                qrot[3] = sa
            else:
                raise Error("physics3d: euler sequence can only contain x, y, z, X, Y, Z, as MuJoCo says")
            if c == "x" or c == "y" or c == "z":
                q = _mulquat(q, qrot)
            else:
                q = _mulquat(qrot, q)
        _ = _normvec(q)
        return q^
    return [1.0, 0.0, 0.0, 0.0]


@no_inline
def _mulr(a: Float64, b: Float64) -> Float64:
    """`a * b` rounded on its own (no fusion into the sum that uses it)."""
    return a * b


def _normvec(mut v: List[Float64]) -> Float64:
    """`mjuu_normvec`: `nrm += v*v`, each square rounded (`_mulr`), nothing
    below `mjEPS`, and no division within `mjEPS` of 1."""
    var nrm = 0.0
    for i in range(len(v)):
        nrm = nrm + _mulr(v[i], v[i])
    if nrm < 1e-14:
        return 0.0
    nrm = sqrt(nrm)
    if abs(nrm - 1.0) > 1e-14:
        for i in range(len(v)):
            v[i] /= nrm
    return nrm


def _mulquat(a: List[Float64], b: List[Float64]) -> List[Float64]:
    """`mjuu_mulquat`, normalized: each product rounded on its own, as
    MuJoCo's binaries since 4.1 do (those before fused them)."""
    var t: List[Float64] = [
        _mulr(a[0], b[0]) - _mulr(a[1], b[1]) - _mulr(a[2], b[2]) - _mulr(a[3], b[3]),
        _mulr(a[0], b[1]) + _mulr(a[1], b[0]) + _mulr(a[2], b[3]) - _mulr(a[3], b[2]),
        _mulr(a[0], b[2]) - _mulr(a[1], b[3]) + _mulr(a[2], b[0]) + _mulr(a[3], b[1]),
        _mulr(a[0], b[3]) + _mulr(a[1], b[2]) - _mulr(a[2], b[1]) + _mulr(a[3], b[0]),
    ]
    _ = _normvec(t)
    return t^


def read_flexcomps(xml: String) raises -> List[FlexcompSpec]:
    """Every `<flexcomp>` of `xml`, in order. Raises on a form that is not
    built, naming it."""
    var out = List[FlexcompSpec]()
    var p = 0
    while True:
        var o = _find_tag(xml, "<flexcomp", p)
        if o == -1:
            break
        var te = xml.find(">", o).or_else(-1)
        if te == -1:
            raise Error("physics3d: an unterminated <flexcomp>")
        var tag = String(xml[byte = o : te + 1])
        var inner = String("")
        var end = te + 1
        if String(xml[byte = te - 1 : te]) != "/":
            var c = xml.find("</flexcomp>", te).or_else(-1)
            if c == -1:
                raise Error("physics3d: <flexcomp> without </flexcomp>")
            inner = String(xml[byte = te + 1 : c])
            end = c + 11
        var sp = FlexcompSpec()
        sp.start = o
        sp.end = end
        sp.name = _trim(_extract_attr(tag, "name"))
        var why = String("")
        var ty = _trim(_extract_attr(tag, "type"))
        var dof = _trim(_extract_attr(tag, "dof"))
        var dim_s = _trim(_extract_attr(tag, "dim"))
        # MuJoCo's default `dim` is 2
        var dim = 2 if dim_s.byte_length() == 0 else (3 if dim_s == "3" else (2 if dim_s == "2" else 1))
        if sp.name.byte_length() == 0:
            why = String("it has no name")
        elif ty.byte_length() > 0 and ty != "grid":
            why = String('type="') + ty + '" (only a grid is compiled here)'
        elif dim == 1:
            why = String('dim="') + dim_s + '" (only a volume grid and a 2D grid are compiled here)'
        elif dim == 3 and dof != "trilinear" and dof != "quadratic":
            why = String('dof="') + dof + '" (a volume grid is compiled "trilinear" or "quadratic" only)'
        elif dim == 2 and dof.byte_length() > 0 and dof != "full":
            why = String('dof="') + dof + '" (a 2D grid is compiled with a body per vertex, "full", only)'
        elif dim == 3 and (
            _has(tag, "quat") or _has(tag, "euler") or _has(tag, "axisangle")
            or _has(tag, "xyaxes") or _has(tag, "zaxis")
        ):
            why = String("it is rotated (a volume grid is compiled unrotated only)")
        elif _has(tag, "xyaxes") or _has(tag, "zaxis"):
            why = String('it is oriented by "xyaxes" or "zaxis" (a 2D grid is rotated by "quat", "euler" or "axisangle")')
        elif (
            _has(tag, "file") or _has(tag, "mesh") or _has(tag, "point")
            or _has(tag, "element") or _has(tag, "rigid") or _has(tag, "scale")
            or _has(tag, "origin")
        ):
            why = String("it has an attribute of another kind of flexcomp (file, mesh, point, element, rigid, scale, origin)")
        elif dim == 3 and _find_tag(inner, "<pin", 0) != -1:
            why = String("it has a <pin> (pins are built on a 2D grid only)")
        elif _find_tag(inner, "<edge", 0) != -1 and not _edge_is_inert(inner):
            why = String('it has an <edge> other than equality="false" (edge equalities, stiffness and damping are not built)')
        elif _find_tag(inner, "<plugin", 0) != -1:
            why = String("it has a <plugin>")
        elif _open_depth(xml, o, String("body")) != 0:
            why = String("it is inside a <body> (only a flexcomp of the world is built)")
        var el = _child_tag(inner, String("elasticity"))
        var co = _child_tag(inner, String("contact"))
        if why.byte_length() == 0:
            if dim == 3 and (
                _has(el, "elastic2d") or _has(el, "thickness") or _has(el, "shear")
                or _has(el, "yield") or _has(el, "section") or _has(el, "sectionsize")
            ):
                why = String("its <elasticity> has a shell, rod or plastic attribute")
            elif dim == 2 and (
                _has(el, "shear") or _has(el, "yield") or _has(el, "section")
                or _has(el, "sectionsize") or _has(el, "elastic3d")
            ):
                why = String("its <elasticity> has a rod, plastic or volume attribute")
            elif _has(co, "passive") or _has(co, "solmix"):
                why = String('its <contact> has "passive" or "solmix"')
            elif dim == 3 and _has(co, "selfcollide") and _trim(_extract_attr(co, "selfcollide")) != "none":
                why = String('its <contact> asks for self-collision (a volume flex is built with selfcollide="none" only)')
            elif dim == 3 and not _has(co, "selfcollide"):
                why = String('its <contact> does not say selfcollide="none" (a volume flex\'s self-collision is not built)')
            elif dim == 2 and _has(co, "selfcollide") and _trim(_extract_attr(co, "selfcollide")) == "bvh":
                why = String('its <contact> asks for selfcollide="bvh" (its tree walk is not built; "none", "narrow", "sap" and "auto" are)')
        if dim == 2 and why.byte_length() == 0 and _has(co, "selfcollide"):
            var sc = _trim(_extract_attr(co, "selfcollide"))
            if sc == "none":
                sp.selfcollide = 0
            elif sc == "narrow":
                sp.selfcollide = 1
            elif sc == "sap":
                sp.selfcollide = 3
            elif sc == "auto":
                sp.selfcollide = 4
            else:
                why = String('its <contact> has selfcollide="') + sc + '", which MuJoCo does not know'
        if why.byte_length() > 0:
            raise Error(
                String("physics3d: <flexcomp") + (String(' name="') + sp.name + '"' if sp.name.byte_length() > 0 else String(""))
                + "> is not supported: " + why + "."
            )
        _ = _read_ints(tag, "count", sp.count)
        _ = _read_ints(tag, "cellcount", sp.cells)
        sp.quat = _flexcomp_quat(xml, tag)
        sp.dim = dim
        if _has(el, "thickness"):
            sp.thickness = _parse_float(_trim(_extract_attr(el, "thickness")))
        var e2d = _trim(_extract_attr(el, "elastic2d"))
        if e2d == "bend":
            sp.elastic2d = ELASTIC2D_BEND
        elif e2d == "stretch":
            sp.elastic2d = ELASTIC2D_STRETCH
        elif e2d == "both":
            sp.elastic2d = ELASTIC2D_BOTH
        elif e2d.byte_length() > 0 and e2d != "none":
            raise Error(
                String('physics3d: <flexcomp name="') + sp.name + '">: elastic2d="' + e2d
                + '" is not one of none, bend, stretch, both.'
            )
        _read_floats(tag, "spacing", sp.spacing)
        _read_floats(tag, "pos", sp.pos)
        sp.order = 1 if dof == "trilinear" else 2
        if _has(tag, "mass"):
            sp.mass = _parse_float(_trim(_extract_attr(tag, "mass")))
        if _has(tag, "inertiabox"):
            sp.inertiabox = _parse_float(_trim(_extract_attr(tag, "inertiabox")))
        if _has(tag, "radius"):
            sp.radius = _parse_float(_trim(_extract_attr(tag, "radius")))
        if _has(el, "young"):
            sp.young = _parse_float(_trim(_extract_attr(el, "young")))
        if _has(el, "poisson"):
            sp.poisson = _parse_float(_trim(_extract_attr(el, "poisson")))
        if _has(el, "damping"):
            sp.damping = _parse_float(_trim(_extract_attr(el, "damping")))
        if _has(co, "margin"):
            sp.margin = _parse_float(_trim(_extract_attr(co, "margin")))
        if _has(co, "gap"):
            sp.gap = _parse_float(_trim(_extract_attr(co, "gap")))
        if _has(co, "condim"):
            sp.condim = _parse_int_str(_trim(_extract_attr(co, "condim")))
        if _has(co, "priority"):
            sp.priority = _parse_int_str(_trim(_extract_attr(co, "priority")))
        if _has(co, "contype"):
            sp.contype = _parse_int_str(_trim(_extract_attr(co, "contype")))
        if _has(co, "conaffinity"):
            sp.conaffinity = _parse_int_str(_trim(_extract_attr(co, "conaffinity")))
        if _has(co, "activelayers"):
            sp.activelayers = _parse_int_str(_trim(_extract_attr(co, "activelayers")))
        _read_floats(co, "friction", sp.friction)
        _read_floats(co, "solref", sp.solref)
        _read_floats(co, "solimp", sp.solimp)
        if dim == 3 and sp.young <= 0.0:
            raise Error(
                String('physics3d: <flexcomp name="') + sp.name
                + '"> has no <elasticity young>: an interpolated flex without stiffness is not built.'
            )
        if dim == 2:
            if sp.count[2] != 1:
                raise Error(
                    String('physics3d: <flexcomp name="') + sp.name
                    + '">: a 2D grid needs count="nx ny 1" (MuJoCo indexes its points with the third count).'
                )
            if sp.elastic2d != ELASTIC2D_NONE and sp.thickness <= 0.0:
                raise Error(
                    String('physics3d: <flexcomp name="') + sp.name
                    + '">: 2d elasticity requires a positive thickness, as MuJoCo requires.'
                )
            _read_pins(sp, inner)
        # `Spacing must be larger than geometry size` (mjCFlexcomp::Make)
        var minspace = 2.0 * sp.radius + sp.margin
        if sp.spacing[0] < minspace or sp.spacing[1] < minspace or sp.spacing[2] < minspace:
            raise Error(
                String('physics3d: <flexcomp name="') + sp.name
                + '">: spacing must be larger than 2*radius + margin, as MuJoCo requires.'
            )
        out.append(sp^)
        p = end
    # `<flag midphase="disable">`: a flex's self-collision takes the direct
    # path (`mj_collision`), every pair e1 < e2 in order
    var fo = _find_tag(xml, "<flag", 0)
    if fo != -1:
        var fe = xml.find(">", fo).or_else(-1)
        if fe != -1 and _trim(_extract_attr(String(xml[byte = fo : fe + 1]), "midphase")) == "disable":
            for i in range(len(out)):
                out[i].midphase = False
                if out[i].selfcollide == 3 or out[i].selfcollide == 4:
                    out[i].selfcollide = 1
        if fe != -1 and _trim(_extract_attr(String(xml[byte = fo : fe + 1]), "island")) == "disable":
            for i in range(len(out)):
                out[i].island = False
    return out^


def _pin_ints(tag: String, attr: String) -> List[Int]:
    var out = List[Int]()
    var w = _words(_trim(_extract_attr(tag, attr)))
    for i in range(len(w)):
        out.append(_parse_int_str(w[i]))
    return out^


def _read_pins(mut sp: FlexcompSpec, inner: String) raises:
    """A 2D grid's `<pin>` children (`mjCFlexcomp::Make`): `id` vertex
    indices, `range` inclusive pairs, `grid` (ix, iy) pairs, `gridrange`
    (ix0, iy0, ix1, iy1) boxes, the grid index `ix * count_y + iy`; every
    `<pin>` adds to the set. Every vertex pinned makes MuJoCo's flex rigid,
    which is not built."""
    var n = sp.count[0] * sp.count[1]
    var cx = sp.count[0]
    var cy = sp.count[1]
    var pinned = List[Bool](length=n, fill=False)
    var some = False
    var p = 0
    var pre = String('physics3d: <flexcomp name="') + sp.name + '">: '
    while True:
        var o = _find_tag(inner, "<pin", p)
        if o == -1:
            break
        var e = inner.find(">", o).or_else(-1)
        if e == -1:
            raise Error(pre + "an unterminated <pin>")
        var tag = String(inner[byte = o : e + 1])
        p = e + 1
        var ids = _pin_ints(tag, "id")
        for i in range(len(ids)):
            if ids[i] < 0 or ids[i] >= n:
                raise Error(pre + "pinid out of range, as MuJoCo says.")
            pinned[ids[i]] = True
            some = True
        var rg = _pin_ints(tag, "range")
        if len(rg) % 2 != 0:
            raise Error(pre + "pin range needs pairs, as MuJoCo says.")
        for i in range(0, len(rg), 2):
            if rg[i] < 0 or rg[i] >= n or rg[i + 1] < 0 or rg[i + 1] >= n:
                raise Error(pre + "pinrange out of range, as MuJoCo says.")
            for k in range(rg[i], rg[i + 1] + 1):
                pinned[k] = True
                some = True
        var gr = _pin_ints(tag, "grid")
        if len(gr) % 2 != 0:
            raise Error(pre + "pin grid needs (ix, iy) pairs on a 2D grid, as MuJoCo says.")
        for i in range(0, len(gr), 2):
            if gr[i] < 0 or gr[i] >= cx or gr[i + 1] < 0 or gr[i + 1] >= cy:
                raise Error(pre + "pingrid out of range, as MuJoCo says.")
            pinned[gr[i] * cy + gr[i + 1]] = True
            some = True
        var gb = _pin_ints(tag, "gridrange")
        if len(gb) % 4 != 0:
            raise Error(pre + "pin gridrange needs (ix0, iy0, ix1, iy1) on a 2D grid, as MuJoCo says.")
        for i in range(0, len(gb), 4):
            for k in range(4):
                var lim = cx if k % 2 == 0 else cy
                if gb[i + k] < 0 or gb[i + k] >= lim:
                    raise Error(pre + "pingridrange out of range, as MuJoCo says.")
            for ix in range(gb[i], gb[i + 2] + 1):
                for iy in range(gb[i + 1], gb[i + 3] + 1):
                    pinned[ix * cy + iy] = True
                    some = True
    if not some:
        return
    var every = True
    for i in range(n):
        if not pinned[i]:
            every = False
    if every:
        raise Error(pre + "every vertex is pinned (MuJoCo makes the flex rigid), which is not built.")
    sp.pinned = pinned^


def flexcomp_pinned(sp: FlexcompSpec, vert: Int) -> Bool:
    """Whether vertex `vert` of a 2D grid is pinned (no body of its own)."""
    return len(sp.pinned) > 0 and sp.pinned[vert]


def compile_flexcomp[DTYPE: DType](sp: FlexcompSpec) raises -> FlexGrid[DTYPE]:
    """The spec's grid, compiled."""
    comptime S = Scalar[DTYPE]
    var spacing = Array[S, 3](fill=S(0))
    var pos = Array[S, 3](fill=S(0))
    for r in range(3):
        spacing[r] = S(sp.spacing[r])
        pos[r] = S(sp.pos[r])
    return compile_flex_grid[DTYPE](
        sp.count[0], sp.count[1], sp.count[2], spacing, pos, sp.order,
        sp.cells[0], sp.cells[1], sp.cells[2], S(sp.mass), S(sp.inertiabox),
        S(sp.young), S(sp.poisson),
    )


def compile_flexcomp_shell[DTYPE: DType](sp: FlexcompSpec) raises -> ShellGrid[DTYPE]:
    """The spec's 2D grid, compiled (`sp.dim == 2`)."""
    comptime S = Scalar[DTYPE]
    var pos = Array[S, 3](fill=S(0))
    for r in range(3):
        pos[r] = S(sp.pos[r])
    return compile_shell_grid[DTYPE](
        sp.count[0], sp.count[1], S(sp.spacing[0]), S(sp.spacing[1]), pos, S(sp.mass),
        S(sp.inertiabox), S(sp.young), S(sp.poisson), S(sp.thickness), sp.elastic2d,
        S(sp.quat[0]), S(sp.quat[1]), S(sp.quat[2]), S(sp.quat[3]),
    )


def flexcomp_vertex_name(sp: FlexcompSpec, vert: Int) -> String:
    """MuJoCo's name of a 2D grid's vertex body: `name_i`."""
    return sp.name + "_" + String(vert)


def flexcomp_node_name(sp: FlexcompSpec, node: Int) -> String:
    """MuJoCo's name of node `node`'s body: `name_gi_gj_gk`."""
    var ny = sp.cells[1] * sp.order + 1
    var nz = sp.cells[2] * sp.order + 1
    var gi = node // (ny * nz)
    var gj = (node // nz) % ny
    var gk = node % nz
    return sp.name + "_" + String(gi) + "_" + String(gj) + "_" + String(gk)


def expand_flexcomps(xml: String) raises -> String:
    """`xml` with every `<flexcomp>` replaced by the bodies it generates: one
    per node, an inertial and three slides along the world's axes. The
    numbers are written with enough digits to read back exactly."""
    var specs = read_flexcomps(xml)
    if len(specs) == 0:
        return xml
    var out = String("")
    var p = 0
    for k in range(len(specs)):
        out += String(xml[byte = p : specs[k].start])
        if specs[k].dim == 2:
            var sg = compile_flexcomp_shell[DType.float64](specs[k])
            var ine = String(Float64(sg.body_inertia))
            for i in range(sg.nvert):
                if flexcomp_pinned(specs[k], i):
                    continue
                out += (
                    String('<body name="') + flexcomp_vertex_name(specs[k], i) + '" pos="'
                    + String(Float64(sg.vert[3 * i])) + " " + String(Float64(sg.vert[3 * i + 1])) + " "
                    + String(Float64(sg.vert[3 * i + 2])) + '"><inertial pos="0 0 0" mass="'
                    + String(Float64(sg.body_mass)) + '" diaginertia="' + ine + " " + ine + " " + ine
                    + '"/><joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/>'
                    + '<joint type="slide" axis="0 0 1"/></body>\n'
                )
            p = specs[k].end
            continue
        var g = compile_flexcomp[DType.float64](specs[k])
        var nn = len(g.node_mass)
        for i in range(nn):
            var ine = String(Float64(g.node_inertia[i]))
            out += (
                String('<body name="') + flexcomp_node_name(specs[k], i) + '" pos="'
                + String(Float64(g.node[3 * i])) + " " + String(Float64(g.node[3 * i + 1])) + " "
                + String(Float64(g.node[3 * i + 2])) + '"><inertial pos="0 0 0" mass="'
                + String(Float64(g.node_mass[i])) + '" diaginertia="' + ine + " " + ine + " " + ine
                + '"/><joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/>'
                + '<joint type="slide" axis="0 0 1"/></body>\n'
            )
        p = specs[k].end
    out += String(xml[byte = p : xml.byte_length()])
    return out^
