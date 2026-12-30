"""Contacts of a flex, on the host, not yet wired into a step.

TODAY: a PLANE against a flex, and the reduction MuJoCo applies to the
contacts of a flex with few degrees of freedom.

`plane_flex_contacts` is `mjc_PlaneFlex` (engine_collision_flex.c, MuJoCo
4.2) for a flex whose elements are not rods: every VERTEX is a sphere of
the flex's `radius`, and a vertex within `margin` of the plane is a contact.
The elements play no part against a plane.

`reduce_flex_contacts` is `filterPreContacts` (engine_collision_driver.c). An
interpolated flex has hundreds of vertices and 24 degrees of freedom, so
MuJoCo keeps at most `mjMAXCONPAIR` = 50 contacts per geom against it: the
deepest one, then, one at a time, the contact farthest from those already
kept (the largest distance to its nearest kept contact). The contacts kept
stay in their original order. Ties go to the earlier contact, both for the
deepest and for the farthest.

THE JACOBIAN OF A VERTEX CONTACT. A vertex is not a body: it moves with the
nodes of its cell, by the cell's shape functions at the vertex's rest
coordinates. `flex_vertex_weights` is `mj_contactBodyWeight` for a vertex of
an interpolated flex (through `mj_flexInterpWeights`): the nodes and their
weights, zero weights dropped. ⚠ The cell is the one the COORDINATES fall in,
not the one the compiler assigned the vertex (`flex_vertcell`): MuJoCo passes
-1 here, and uses the assigned cell only for the vertex's position.
`flex_contact_row` then writes, for a direction `dir`, `w * dir` on each
node's three slide dofs, which is the row of a contact whose other side does
not move (a plane, a static geom): MuJoCo's `efc_J` row for the normal or a
tangent under the elliptic cone, and the pyramid's rows are `n +- mu t`.

NOT HERE: a geom other than a plane against the flex's elements
(`mjc_GeomElem`), flex against flex, rod elements, the contact's parameters,
and its rows in a solve.

⚠ ON A SYMMETRIC FOOTPRINT THE SELECTION IS DECIDED BY THE LAST BIT. A grid
lying flat on a level plane has many pairs of contacts at "the same"
distance from those kept; which one is farther is then the rounding of the
vertices' interpolation, in MuJoCo as here, and the two keep different
contacts (measured: the first fixture of the gate's tie test failed on it).
Both selections are 50 well-spread contacts; a rollout compared with MuJoCo
step for step should not rest a flex symmetrically on more than 50 vertices.

Gate: `tests/physics3d/test_flex_plane_contacts_vs_mujoco.mojo`; 16
mutations, 15 red, one equivalent (reducing a list of 50 or fewer keeps all
of it).
"""

from .interp import flex_cell_lookup, flex_basis

comptime FLEX_MAXCONPAIR: Int = 50
"""`mjMAXCONPAIR`: the most contacts kept between one geom and a flex with
few degrees of freedom."""


struct FlexContact[DTYPE: DType](Copyable, ImplicitlyCopyable, Movable):
    """A contact of a geom with a flex vertex. `normal` points from the geom
    to the flex; `dist` is negative in penetration; `pos` is the middle of
    the two surfaces."""

    var vert: Int
    var dist: Scalar[Self.DTYPE]
    var px: Scalar[Self.DTYPE]
    var py: Scalar[Self.DTYPE]
    var pz: Scalar[Self.DTYPE]
    var nx: Scalar[Self.DTYPE]
    var ny: Scalar[Self.DTYPE]
    var nz: Scalar[Self.DTYPE]

    def __init__(
        out self,
        vert: Int,
        dist: Scalar[Self.DTYPE],
        px: Scalar[Self.DTYPE],
        py: Scalar[Self.DTYPE],
        pz: Scalar[Self.DTYPE],
        nx: Scalar[Self.DTYPE],
        ny: Scalar[Self.DTYPE],
        nz: Scalar[Self.DTYPE],
    ):
        self.vert = vert
        self.dist = dist
        self.px = px
        self.py = py
        self.pz = pz
        self.nx = nx
        self.ny = ny
        self.nz = nz


def plane_flex_contacts[DTYPE: DType](
    plane_pos: Array[Scalar[DTYPE], 3],
    plane_normal: Array[Scalar[DTYPE], 3],
    radius: Scalar[DTYPE],
    margin: Scalar[DTYPE],
    vert_xpos: List[Scalar[DTYPE]],
    mut out: List[FlexContact[DTYPE]],
):
    """`mjc_PlaneFlex`: one contact per vertex within `margin` of the plane,
    in vertex order. `plane_normal` is the plane's z axis in the world (the
    third COLUMN of its `geom_xmat`). `out` is cleared first.
    """
    comptime HALF = Scalar[DTYPE](0.5)
    out.clear()
    var nvert = len(vert_xpos) // 3
    for i in range(nvert):
        var vx = vert_xpos[3 * i]
        var vy = vert_xpos[3 * i + 1]
        var vz = vert_xpos[3 * i + 2]
        var d = (
            (vx - plane_pos[0]) * plane_normal[0]
            + (vy - plane_pos[1]) * plane_normal[1]
            + (vz - plane_pos[2]) * plane_normal[2]
        )
        if not (d > margin + radius):
            var dist = d - radius
            var k = -dist * HALF - radius
            out.append(
                FlexContact[DTYPE](
                    i,
                    dist,
                    vx + plane_normal[0] * k,
                    vy + plane_normal[1] * k,
                    vz + plane_normal[2] * k,
                    plane_normal[0],
                    plane_normal[1],
                    plane_normal[2],
                )
            )


def reduce_flex_contacts[DTYPE: DType](
    mut cons: List[FlexContact[DTYPE]],
    max_contacts: Int = FLEX_MAXCONPAIR,
):
    """`filterPreContacts`: keep at most `max_contacts`, the deepest and then
    the farthest from those kept, in their original order. A list that is
    short enough is left alone."""
    var n = len(cons)
    if n > max_contacts:
        var selected = List[Bool](length=n, fill=False)
        var min_d2 = List[Scalar[DTYPE]](length=n, fill=Scalar[DTYPE](1e30))
        # the deepest, the first of them on a tie
        var best = -1
        var best_depth = Scalar[DTYPE](-1e30)
        for i in range(n):
            var depth = -cons[i].dist
            if depth > best_depth:
                best_depth = depth
                best = i
        var nsel = 0
        while nsel < max_contacts and best >= 0:
            selected[best] = True
            var bx = cons[best].px
            var by = cons[best].py
            var bz = cons[best].pz
            var nxt = -1
            var nxt_d2 = Scalar[DTYPE](-1)
            for i in range(n):
                if not selected[i]:
                    var dx = cons[i].px - bx
                    var dy = cons[i].py - by
                    var dz = cons[i].pz - bz
                    var d2 = dx * dx + dy * dy + dz * dz
                    if d2 < min_d2[i]:
                        min_d2[i] = d2
                    if min_d2[i] > nxt_d2:
                        nxt_d2 = min_d2[i]
                        nxt = i
            nsel += 1
            best = nxt
        var kept = List[FlexContact[DTYPE]](capacity=max_contacts)
        for i in range(n):
            if selected[i]:
                kept.append(cons[i])
        cons = kept^


def flex_vertex_weights[DTYPE: DType](
    order: Int,
    cx: Int,
    cy: Int,
    cz: Int,
    vert0: List[Scalar[DTYPE]],
    vert: Int,
    mut node: List[Int],
    mut weight: List[Scalar[DTYPE]],
    cell: Int = -1,
):
    """The lattice nodes that carry vertex `vert` and their weights
    (`mj_contactBodyWeight` for a vertex: its rest coordinates in the cell
    the compiler gave it, `cell`, or in the one they fall in), zero weights
    dropped. `node` and `weight` are cleared first."""
    comptime ZERO = Scalar[DTYPE](0)
    var npe = (order + 1) * (order + 1) * (order + 1)
    var idx = List[Int](length=npe, fill=0)
    var basis = List[Scalar[DTYPE]](length=npe, fill=ZERO)
    var coord = Array[Scalar[DTYPE], 3](fill=ZERO)
    var local = Array[Scalar[DTYPE], 3](fill=ZERO)
    for a in range(3):
        coord[a] = vert0[3 * vert + a]
    flex_cell_lookup[DTYPE](coord, cx, cy, cz, order, cell, local, idx)
    flex_basis[DTYPE](local, order, basis)
    node.clear()
    weight.clear()
    for j in range(npe):
        if basis[j] != ZERO:
            node.append(idx[j])
            weight.append(basis[j])


def flex_contact_row[DTYPE: DType](
    node: List[Int],
    weight: List[Scalar[DTYPE]],
    dofadr: List[Int],
    dx: Scalar[DTYPE],
    dy: Scalar[DTYPE],
    dz: Scalar[DTYPE],
    scale: Scalar[DTYPE],
    mut row: List[Scalar[DTYPE]],
):
    """ADD `scale` times the Jacobian row of a flex point along `(dx, dy,
    dz)` to `row` (one value per dof): `w * d` on each carrying node's three
    slides. `dofadr[n]` is the address of node `n`'s x slide."""
    for q in range(len(node)):
        var a = dofadr[node[q]]
        var w = weight[q] * scale
        row[a] += w * dx
        row[a + 1] += w * dy
        row[a + 2] += w * dz
