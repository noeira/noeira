"""A volume flex's contacts with the world's geoms on the device (G6e4):
what `FlexWorld.after_detection` finds for an interpolated flex
(`<flexcomp dof="trilinear">` or `"quadratic"`), per world, in its order,
with each contact's flex side (the lattice nodes and their weights).

`vck[ORDER]`, a fixed number of blocks that take worlds from an atomic
counter (cleared before the launch), the scratch by block:
  1. the items: for each walk geom (the geoms that may collide with the
     flex, stably sorted by their bodyflex signature, as `_mujoco_order`
     leaves the host's contacts), a plane's are the VERTICES
     (`plane_flex_contacts`), any other's the ACTIVE TETRAHEDRA in element
     order (`mjc_GeomElem`: a box by its closed form, `flex/boxtet.mojo`; a
     cylinder, an ellipsoid, a mesh on its hull, and a box where that form
     declines, by the convex routine, `flex/convex.mojo`); each thread takes
     items and writes its candidate in the item's slot;
  2. each geom in turn: its hits listed in item order, those that
     neighbouring tetrahedra share merged (`flex/dedup.mojo`), reduced to 50
     (`reduce_flex_contacts`, `filterPreContacts`: the deepest, then the
     farthest from those kept, the first on ties, the kept in their order)
     by block-wide arg-max reductions, which pick what the host's
     sequential loop picks;
  3. the kept contacts' sides, one thread a contact: a vertex's nodes and
     shape functions at its rest coordinates (`flex_vertex_weights`, from a
     table built on the host by that routine), an element contact's at the
     rest coordinates its barycentric weights blend (`flex_elem_weights`:
     `simplex_weights4`, then the cell the point falls in, or the nearest
     that is not empty, and its shape functions), zero weights dropped.

A tetrahedron whose box (swept by the flex's radius) is farther than the
pair's margin from the geom's bounding sphere is not sent to the convex
routine: it could not touch. Against a box, nor is one whose extent on
one of the box's axes, swept by the radius, lies farther than the margin
past the box's half size (a separating axis). The host sends every one;
the gate holds the two to the same contacts.

NOT BUILT (a flag, `FLV_GTYPE`): a sphere, a capsule, a height field
against the flex.

Precision: the vertices and the contacts' positions are float64 in every
build, the sides' weights computed in float64, a plane's contacts too. In
the float32 build the convex routine runs in coordinates relative to the geom's position, the
differences formed in float64, as `flex_contacts.g4k` does.

Gated against the host's contacts on the SO-101 picking a soft block in
`tests/envs/towel/test_towel_volume_contacts.mojo`.
"""

from std.math import sqrt, floor
from std.atomic import Atomic
from std.memory import stack_allocation
from max.gpu import thread_idx, block_idx
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from layout import TileTensor

from noeira.core.tiles import tile, rl1, rl2
from noeira.physics3d.fields import Model, DimsLike
from noeira.physics3d.flex import FlexWorld
from noeira.physics3d.flex.interp import flex_phi
from noeira.physics3d.flex.elem import simplex_weights4
from noeira.physics3d.flex.interp import FLEX_MAX_EXTRAP
from noeira.physics3d.flex.boxtet import box_tetrahedron
from noeira.physics3d.flex.dedup import flex_dedup_eps, flex_dedup_least, flex_dedup_tie
from noeira.physics3d.flex.collide import flex_vertex_weights, FlexContact, FLEX_MAXCONPAIR
from noeira.physics3d.flex.world import bodyflex_signature
from noeira.physics3d.collision.gjk import gjk_epa, FLEX_NPRISM
from noeira.physics3d.collision.ccd_workspace import CCD_WS_SIZE
from noeira.physics3d.constants import (
    GEOM_PLANE, GEOM_BOX, GEOM_CYLINDER, GEOM_ELLIPSOID, GEOM_MESH, GEOM_FLEXELEM,
)
from noeira.physics3d.gpu.constants import (
    MODEL_GEOM_SIZE,
    GEOM_IDX_TYPE,
    GEOM_IDX_BODY,
    GEOM_IDX_RADIUS,
    GEOM_IDX_HALF_LENGTH,
    GEOM_IDX_HALF_X,
    GEOM_IDX_HALF_Y,
    GEOM_IDX_HALF_Z,
    GEOM_IDX_RBOUND,
    GEOM_IDX_CONTYPE,
    GEOM_IDX_CONAFFINITY,
    GEOM_IDX_MARGIN,
    GEOM_IDX_GAP,
    GEOM_IDX_MESH_ID,
    MODEL_MESH_META_SIZE,
    MESH_META_IDX_VERTADR,
    MESH_META_IDX_VERTNUM,
    MODEL_META_IDX_CCD_TOLERANCE,
    MODEL_META_IDX_CCD_ITERATIONS,
    MJ_CCD_TOLERANCE,
    MJ_CCD_ITERATIONS,
)
from std.sys.intrinsics import llvm_intrinsic
from .config import TOWEL_GDT, TOWEL_PROFILE

comptime GDT = TOWEL_GDT
comptime F = Scalar[GDT]
comptime P = Pointer[F, MutAnyOrigin]
comptime X = Float64
comptime PX = Pointer[X, MutAnyOrigin]
comptime PI = Pointer[Int32, MutAnyOrigin]
comptime SHX = Pointer[X, MutAnyOrigin, address_space=AddressSpace.shared]
comptime SHI = Pointer[Int32, MutAnyOrigin, address_space=AddressSpace.shared]
comptime REL = GDT == DType.float32

comptime VCTPB = 64  # a block's threads (each with an EPA workspace row)
comptime CREC = 9  # a candidate: hit, dist, pos 3, normal 3, what it is on (`_tet_feature`) (float64)
comptime GQS = 10  # a walk geom's pose a world: pos 3, quat 4 (x, y, z, w), z axis 3
comptime GSV = 7  # a walk geom's sizes: radius, half length, half sizes 3, rbound, margin + gap
comptime NFLV = 8  # a world's outputs: contacts (before the cap), over the cap, a geom not built;
# then, built with `-D NOEIRA_TOWEL_PROFILE` (`FLV_PROF`), the convex routine's misses (+ 65536 a hit),
# its cycles on the hits, the first pass's cycles (thread 0), the later passes', its cycles on the misses
comptime FLV_PROF = 3
comptime FLV_OVER = 1
comptime FLV_GTYPE = 2
comptime BOUND_SLACK = 1e-6  # the bound test's slack past the margin (m)

# VI's header
comptime V_NVERT = 0
comptime V_NG = 1
comptime V_NACT = 2
comptime V_ORDER = 3
comptime V_CX = 4
comptime V_CY = 5
comptime V_CZ = 6
comptime V_NITEM = 7
comptime V_MAXG = 8  # the most items one geom has
comptime V_CCDIT = 9
comptime V_NMV = 10  # the mesh tables' lengths: vertices, edge addresses, edges
comptime V_NMEA = 11
comptime V_NME = 12
comptime V_GTYPE = 13  # offsets: each walk geom's type
comptime V_GMVA = 14  # its mesh's first vertex and vertex count
comptime V_GMNV = 15
comptime V_ISTART = 16  # each walk geom's first item (ng + 1)
comptime V_ACT = 17  # the active tetrahedra: element id, then its four vertices
comptime V_PNODE = 18  # a vertex's NPE nodes at its rest coordinates (cell -1)
comptime V_GMODEL = 19  # each walk geom's model index
comptime VHDR = 20
# VF
comptime F_TOL = 0
comptime F_RT = 1
comptime V_FG = VHDR  # offset into VF of the walk geoms' sizes (GSV each)
comptime V_FPW = VHDR + 1  # into VF: a vertex's NPE weights at its rest coordinates
comptime V_FV0 = VHDR + 2  # into VF: the vertices' rest coordinates
comptime V_EMPTY = VHDR + 3  # the lattice's cells, 1 an empty one; 0 if none is
comptime VHDR2 = VHDR + 4
# `_tet_feature`'s vertices, 17 bits each
comptime FEAT_B = 131072


@always_inline
def rec_v(order: Int) -> Int:
    """An output record: walk geom, vertex or element, dist, pos 3, normal
    3, the side's node count, then NPE nodes and NPE weights (float64)."""
    var npe = (order + 1) * (order + 1) * (order + 1)
    return 10 + 2 * npe


@always_inline
def _vi(VI: PI, k: Int) -> Int:
    return Int(VI[unsafe_offset=k])


struct VolumeContactTables(Movable):
    """The static tables of `vck` for one flex: ints (`VI`), float64
    (`VF`), the mesh hull tables in the chain's float type, and what the
    host needs to read the output back (each walk geom's body)."""

    var vi: List[Int32]
    var vf: List[Float64]
    var mv: List[Float64]
    var mea: List[Float64]
    var me: List[Float64]
    var walk_body: List[Int]
    var walk_geom: List[Int]
    var nitem: Int
    var maxg: Int

    def __init__(out self):
        self.vi = List[Int32]()
        self.vf = List[Float64]()
        self.mv = List[Float64]()
        self.mea = List[Float64]()
        self.me = List[Float64]()
        self.walk_body = List[Int]()
        self.walk_geom = List[Int]()
        self.nitem = 0
        self.maxg = 0


def build_volume_contact_tables[
    DT: DType, D: DimsLike
](world: FlexWorld[DT], f: Int, m: Model[DT, D], nbody: Int) raises -> VolumeContactTables:
    """`vck`'s tables for interpolated flex `f` of `world` (built by
    `add_flexes` on `m`): the walk geoms as `after_detection` sees them."""
    comptime S = Scalar[DT]
    var t = VolumeContactTables()
    ref fb = world.flexes[f]
    var order = fb.nodes.flex.order
    var npe = (order + 1) * (order + 1) * (order + 1)
    var nvert = len(fb.vertcell)
    if nvert >= FEAT_B:
        raise Error("build_volume_contact_tables: a flex of 131072 vertices or more")
    var ng_model = len(m.geoms.data) // MODEL_GEOM_SIZE
    # the walk: the geoms that may collide, stably by bodyflex signature
    var walk = List[Int]()
    var keys = List[Int]()
    for g in range(ng_model):
        var go = g * MODEL_GEOM_SIZE
        var gct = Int(Float64(m.geoms.data[go + GEOM_IDX_CONTYPE]))
        var gca = Int(Float64(m.geoms.data[go + GEOM_IDX_CONAFFINITY]))
        if (gct & fb.conaffinity) == 0 and (fb.contype & gca) == 0:
            continue
        var gbody = Int(Float64(m.geoms.data[go + GEOM_IDX_BODY]))
        var key = bodyflex_signature(gbody, nbody + world.flex_mjid[f])
        var j = len(walk)
        walk.append(g)
        keys.append(key)
        while j > 0 and keys[j - 1] > key:
            walk[j] = walk[j - 1]
            keys[j] = keys[j - 1]
            j -= 1
        walk[j] = g
        keys[j] = key
    var ng = len(walk)
    var act = List[Int]()
    for e in range(len(fb.elemlayer)):
        if fb.elemlayer[e] < fb.activelayers:
            act.append(e)
    var nact = len(act)
    # the header, then the tables
    for _ in range(VHDR2):
        t.vi.append(0)
    t.vi[V_NVERT] = Int32(nvert)
    t.vi[V_NG] = Int32(ng)
    t.vi[V_NACT] = Int32(nact)
    t.vi[V_ORDER] = Int32(order)
    t.vi[V_CX] = Int32(fb.nodes.flex.cx)
    t.vi[V_CY] = Int32(fb.nodes.flex.cy)
    t.vi[V_CZ] = Int32(fb.nodes.flex.cz)
    var ccd_iter = Int(Float64(m.meta.data[MODEL_META_IDX_CCD_ITERATIONS]))
    if ccd_iter < 1:
        ccd_iter = MJ_CCD_ITERATIONS
    t.vi[V_CCDIT] = Int32(ccd_iter)
    t.vi[V_GTYPE] = Int32(len(t.vi))
    for k in range(ng):
        t.vi.append(Int32(Int(Float64(m.geoms.data[walk[k] * MODEL_GEOM_SIZE + GEOM_IDX_TYPE]))))
    t.vi[V_GMVA] = Int32(len(t.vi))
    var mva = List[Int](length=ng, fill=0)
    var mnv = List[Int](length=ng, fill=0)
    for k in range(ng):
        var go = walk[k] * MODEL_GEOM_SIZE
        if Int(Float64(m.geoms.data[go + GEOM_IDX_TYPE])) == GEOM_MESH:
            var mid = Int(Float64(m.geoms.data[go + GEOM_IDX_MESH_ID]))
            if mid < 0:
                raise Error("build_volume_contact_tables: a mesh geom without a mesh")
            var mo = mid * MODEL_MESH_META_SIZE
            mva[k] = Int(Float64(m.mesh_meta.data[mo + MESH_META_IDX_VERTADR]))
            mnv[k] = Int(Float64(m.mesh_meta.data[mo + MESH_META_IDX_VERTNUM]))
        t.vi.append(Int32(mva[k]))
    t.vi[V_GMNV] = Int32(len(t.vi))
    for k in range(ng):
        t.vi.append(Int32(mnv[k]))
    t.vi[V_ISTART] = Int32(len(t.vi))
    var it = 0
    var maxg = 0
    for k in range(ng):
        t.vi.append(Int32(it))
        var gt = Int(Float64(m.geoms.data[walk[k] * MODEL_GEOM_SIZE + GEOM_IDX_TYPE]))
        var n = nvert if gt == GEOM_PLANE else nact
        it += n
        maxg = max(maxg, n)
    t.vi.append(Int32(it))
    t.vi[V_NITEM] = Int32(it)
    t.vi[V_MAXG] = Int32(maxg)
    t.nitem = it
    t.maxg = maxg
    t.vi[V_ACT] = Int32(len(t.vi))
    for a in range(nact):
        t.vi.append(Int32(act[a]))
        for i in range(4):
            t.vi.append(Int32(fb.elem[4 * act[a] + i]))
    var any_empty = False
    for x in fb.nodes.flex.empty:
        any_empty = any_empty or x
    if any_empty:
        t.vi[V_EMPTY] = Int32(len(t.vi))
        for x in fb.nodes.flex.empty:
            t.vi.append(Int32(1) if x else Int32(0))
    # each vertex's nodes and weights at its rest coordinates, by the host's
    # routine (zeros kept: the kernel drops them as the host does)
    t.vi[V_PNODE] = Int32(len(t.vi))
    var pw = List[Float64]()
    for v in range(nvert):
        var node = List[Int]()
        var weight = List[S]()
        flex_vertex_weights[DT](order, fb.nodes.flex.cx, fb.nodes.flex.cy, fb.nodes.flex.cz, fb.vert0, v, node, weight, fb.vertcell[v])
        for j in range(npe):
            if j < len(node):
                t.vi.append(Int32(node[j]))
                pw.append(Float64(weight[j]))
            else:
                t.vi.append(-1)
                pw.append(0.0)
    t.vi[V_GMODEL] = Int32(len(t.vi))
    for k in range(ng):
        t.vi.append(Int32(walk[k]))
    # VF
    var tol = Float64(m.meta.data[MODEL_META_IDX_CCD_TOLERANCE])
    if tol <= 0:
        tol = MJ_CCD_TOLERANCE
    t.vf.append(tol)
    t.vf.append(Float64(fb.radius))
    t.vi[V_FG] = Int32(len(t.vf))
    for k in range(ng):
        var go = walk[k] * MODEL_GEOM_SIZE
        var gt = Int(Float64(m.geoms.data[go + GEOM_IDX_TYPE]))
        t.vf.append(Float64(m.geoms.data[go + GEOM_IDX_RADIUS]))
        # the host reads a half length for any geom but a sphere
        t.vf.append(Float64(m.geoms.data[go + GEOM_IDX_HALF_LENGTH]))
        t.vf.append(Float64(m.geoms.data[go + GEOM_IDX_HALF_X]))
        t.vf.append(Float64(m.geoms.data[go + GEOM_IDX_HALF_Y]))
        t.vf.append(Float64(m.geoms.data[go + GEOM_IDX_HALF_Z]))
        t.vf.append(Float64(m.geoms.data[go + GEOM_IDX_RBOUND]) if gt != GEOM_PLANE else 0.0)
        # MuJoCo adds the two margins and the two gaps, in this order
        var margin = S(Float64(m.geoms.data[go + GEOM_IDX_MARGIN])) + fb.margin
        var gap = S(Float64(m.geoms.data[go + GEOM_IDX_GAP])) + fb.gap
        t.vf.append(Float64(margin + gap))
        var gbody = Int(Float64(m.geoms.data[go + GEOM_IDX_BODY]))
        t.walk_body.append(gbody if gbody > 0 else -1)
        t.walk_geom.append(walk[k])
    t.vi[V_FPW] = Int32(len(t.vf))
    for k in range(len(pw)):
        t.vf.append(pw[k])
    t.vi[V_FV0] = Int32(len(t.vf))
    for k in range(len(fb.vert0)):
        t.vf.append(Float64(fb.vert0[k]))
    # the mesh hull tables, as `FlexWorld._build_mesh_tables` copies them
    for k in range(len(m.mesh_verts.data)):
        t.mv.append(Float64(m.mesh_verts.data[k]))
    for k in range(len(m.mesh_vert_edgeadr.data)):
        t.mea.append(Float64(m.mesh_vert_edgeadr.data[k]))
    for k in range(len(m.mesh_edges.data)):
        t.me.append(Float64(m.mesh_edges.data[k]))
    if len(t.mv) == 0:
        t.mv = [0.0, 0.0, 0.0]
    if len(t.mea) == 0:
        t.mea = [-1.0]
    if len(t.me) == 0:
        t.me = [-1.0]
    t.vi[V_NMV] = Int32(len(t.mv) // 3)
    t.vi[V_NMEA] = Int32(len(t.mea))
    t.vi[V_NME] = Int32(len(t.me))
    return t^


@always_inline
def _point_side[ORDER: Int](
    VI: PI, coord: Array[X, 3], cx: Int, cy: Int, cz: Int,
    mut idx: Array[Int, (ORDER + 1) * (ORDER + 1) * (ORDER + 1)],
    mut basis: Array[X, (ORDER + 1) * (ORDER + 1) * (ORDER + 1)],
):
    """`flex_active_cell`, `flex_cell_lookup` in it, then `flex_basis`: the
    cell the point falls in, or the nearest that is not empty, its nodes and
    their shape functions."""
    var ci = Int(floor(coord[0] * X(cx)))
    var cj = Int(floor(coord[1] * X(cy)))
    var ck = Int(floor(coord[2] * X(cz)))
    if ci > cx - 1:
        ci = cx - 1
    if ci < 0:
        ci = 0
    if cj > cy - 1:
        cj = cy - 1
    if cj < 0:
        cj = 0
    if ck > cz - 1:
        ck = cz - 1
    if ck < 0:
        ck = 0
    var lo = X(0)
    var hi = X(1)
    var em = _vi(VI, V_EMPTY)
    if em != 0 and _vi(VI, em + ci * cy * cz + cj * cz + ck) != 0:
        lo = X(-FLEX_MAX_EXTRAP)
        hi = X(1.0 + FLEX_MAX_EXTRAP)
        var u = Array[X, 3](fill=X(0))
        u[0] = coord[0] * X(cx)
        u[1] = coord[1] * X(cy)
        u[2] = coord[2] * X(cz)
        var best = X(1e10)
        for i in range(cx):
            var dx = u[0] - max(X(i), min(X(i + 1), u[0]))
            for j in range(cy):
                var dy = u[1] - max(X(j), min(X(j + 1), u[1]))
                for k in range(cz):
                    if _vi(VI, em + i * cy * cz + j * cz + k) != 0:
                        continue
                    var dz = u[2] - max(X(k), min(X(k + 1), u[2]))
                    var d2 = dx * dx + dy * dy + dz * dz
                    if d2 < best:
                        best = d2
                        ci = i
                        cj = j
                        ck = k
    var local = Array[X, 3](fill=X(0))
    local[0] = coord[0] * X(cx) - X(ci)
    local[1] = coord[1] * X(cy) - X(cj)
    local[2] = coord[2] * X(cz) - X(ck)
    for a in range(3):
        if local[a] < lo:
            local[a] = lo
        if local[a] > hi:
            local[a] = hi
    var ny = cy * ORDER + 1
    var nz = cz * ORDER + 1
    var n = 0
    comptime for li in range(ORDER + 1):
        comptime for lj in range(ORDER + 1):
            comptime for lk in range(ORDER + 1):
                idx[n] = (ci * ORDER + li) * ny * nz + (cj * ORDER + lj) * nz + (ck * ORDER + lk)
                n += 1
    n = 0
    comptime for i0 in range(ORDER + 1):
        var w0 = flex_phi[DType.float64](local[0], i0, ORDER)
        comptime for i1 in range(ORDER + 1):
            var w01 = w0 * flex_phi[DType.float64](local[1], i1, ORDER)
            comptime for i2 in range(ORDER + 1):
                basis[n] = w01 * flex_phi[DType.float64](local[2], i2, ORDER)
                n += 1


@always_inline
@always_inline
def _clock() -> Int64:
    """The SM's cycle counter (`-D NOEIRA_TOWEL_PROFILE` only)."""
    return llvm_intrinsic["llvm.nvvm.read.ptx.sreg.clock64", Int64]()


@always_inline
def _box_axes(GQ: PX, q: Int) -> Array[X, 9]:
    """A walk geom's axes in the world, one after the other: its rotation's
    columns (`gpu_quat_rotate`'s convention)."""
    var qx = GQ[unsafe_offset=q + 3]
    var qy = GQ[unsafe_offset=q + 4]
    var qz = GQ[unsafe_offset=q + 5]
    var qw = GQ[unsafe_offset=q + 6]
    var qn = qx * qx + qy * qy + qz * qz + qw * qw
    var sc = X(2) / qn
    var ax = Array[X, 9](fill=X(0))
    ax[0] = X(1) - sc * (qy * qy + qz * qz)
    ax[1] = sc * (qx * qy + qz * qw)
    ax[2] = sc * (qx * qz - qy * qw)
    ax[3] = sc * (qx * qy - qz * qw)
    ax[4] = X(1) - sc * (qx * qx + qz * qz)
    ax[5] = sc * (qy * qz + qx * qw)
    ax[6] = sc * (qx * qz + qy * qw)
    ax[7] = sc * (qy * qz - qx * qw)
    ax[8] = X(1) - sc * (qx * qx + qy * qy)
    return ax^


def _outside_box(VI: PI, VF: PX, XV: PX, GQ: PX, a: Int, xb: Int, q: Int, fg: Int) -> Bool:
    """Whether active tetrahedron `a`'s extent on one of a box geom's axes,
    swept by the flex's radius, lies farther than the pair's margin past
    the box's half size: then it could not touch (in float64; the pose
    `GQ[q ...]`, the half sizes `VF[fg + 2 ...]`)."""
    var ax = _box_axes(GQ, q)
    var pad = VF[unsafe_offset=F_RT] + VF[unsafe_offset=fg + 6] + X(BOUND_SLACK)
    for i in range(3):
        var lo = X(1e30)
        var hi = X(-1e30)
        for k in range(4):
            var vb = xb + 3 * _vi(VI, a + 1 + k)
            var t = X(0)
            for r in range(3):
                t += (XV[unsafe_offset=vb + r] - GQ[unsafe_offset=q + r]) * ax[3 * i + r]
            lo = lo if lo < t else t
            hi = hi if hi > t else t
        var hs = VF[unsafe_offset=fg + 2 + i]
        if lo > hs + pad or hi < -hs - pad:
            return True
    return False


def _candidate(
    VI: PI, VF: PX, XV: PX, GQ: PX, MV: P, MEA: P, ME: P, ws_row: P, it: Int, xb: Int, gb: Int,
    CAND: PX, cb: Int, OI: PI, w: Int,
):
    """Item `it`'s contact, or none, into its candidate slot."""
    var ng = _vi(VI, V_NG)
    var o_is = _vi(VI, V_ISTART)
    var gi = 0
    while gi + 1 < ng and _vi(VI, o_is + gi + 1) <= it:
        gi += 1
    var local = it - _vi(VI, o_is + gi)
    var gtype = _vi(VI, _vi(VI, V_GTYPE) + gi)
    var fg = _vi(VI, V_FG) + GSV * gi
    var mg = F(VF[unsafe_offset=fg + 6])
    var rt = F(VF[unsafe_offset=F_RT])
    var q = gb + GQS * gi
    var c = cb + CREC * it
    CAND[unsafe_offset=c] = X(0)
    var o = Array[X, 3](fill=X(0))
    comptime if REL:
        for r in range(3):
            o[r] = GQ[unsafe_offset=q + r]
    var pos = Array[F, 3](fill=F(0))
    for r in range(3):
        pos[r] = F(GQ[unsafe_offset=q + r] - o[r])
    if gtype == GEOM_PLANE:
        # `plane_flex_contacts`, in float64 in every build: a flex resting
        # flat on a plane has many contacts at "the same" distance from
        # those the reduction kept, and the host's last bit decides
        var v = local
        var vr = Array[X, 3](fill=X(0))
        var pp = Array[X, 3](fill=X(0))
        var nrm = Array[X, 3](fill=X(0))
        for r in range(3):
            vr[r] = XV[unsafe_offset=xb + 3 * v + r]
            pp[r] = GQ[unsafe_offset=q + r]
            nrm[r] = GQ[unsafe_offset=q + 7 + r]
        var mg64 = VF[unsafe_offset=fg + 6]
        var rt64 = VF[unsafe_offset=F_RT]
        var d = (vr[0] - pp[0]) * nrm[0] + (vr[1] - pp[1]) * nrm[1] + (vr[2] - pp[2]) * nrm[2]
        if not (d > mg64 + rt64):
            var dist = d - rt64
            var k = -dist * X(0.5) - rt64
            CAND[unsafe_offset=c] = X(1)
            CAND[unsafe_offset=c + 1] = dist
            for r in range(3):
                CAND[unsafe_offset=c + 2 + r] = vr[r] + nrm[r] * k
                CAND[unsafe_offset=c + 5 + r] = nrm[r]
        return
    if gtype != GEOM_BOX and gtype != GEOM_CYLINDER and gtype != GEOM_ELLIPSOID and gtype != GEOM_MESH:
        OI[unsafe_offset=w * NFLV + 2] = 1
        return
    var a = _vi(VI, V_ACT) + 5 * local
    # the bound: the element's box swept by the radius against the geom's
    # bounding sphere, in float64
    var rb = VF[unsafe_offset=fg + 5]
    if rb > X(0):
        var s2 = X(0)
        for j in range(3):
            var lo = XV[unsafe_offset=xb + 3 * _vi(VI, a + 1) + j]
            var hi = lo
            for i in range(1, 4):
                var x = XV[unsafe_offset=xb + 3 * _vi(VI, a + 1 + i) + j]
                lo = lo if lo < x else x
                hi = hi if hi > x else x
            var p = GQ[unsafe_offset=q + j]
            var e = X(0)
            if p < lo - VF[unsafe_offset=F_RT]:
                e = lo - VF[unsafe_offset=F_RT] - p
            elif p > hi + VF[unsafe_offset=F_RT]:
                e = p - hi - VF[unsafe_offset=F_RT]
            s2 += e * e
        if sqrt(s2) - rb > VF[unsafe_offset=fg + 6] + X(BOUND_SLACK):
            return
    if gtype == GEOM_BOX and _outside_box(VI, VF, XV, GQ, a, xb, q, fg):
        return
    var tet = Array[F, 12](fill=F(0))
    for i in range(4):
        var vi = _vi(VI, a + 1 + i)
        for k in range(3):
            tet[3 * i + k] = F(XV[unsafe_offset=xb + 3 * vi + k] - o[k])
    if gtype == GEOM_BOX:
        # the box's rotation, row-major
        var ax = _box_axes(GQ, q)
        var mat = Array[F, 9](fill=F(0))
        for i in range(3):
            for k in range(3):
                mat[3 * k + i] = F(ax[3 * i + k])
        var half = Array[F, 3](fill=F(0))
        for k in range(3):
            half[k] = F(VF[unsafe_offset=fg + 2 + k])
        var con = FlexContact[GDT](0, F(0), F(0), F(0), F(0), F(0), F(0), F(0))
        var hit = box_tetrahedron[GDT](pos, mat, half, tet, rt, mg, con)
        if hit >= 0:
            if hit == 1:
                CAND[unsafe_offset=c] = X(1)
                CAND[unsafe_offset=c + 1] = X(con.dist)
                CAND[unsafe_offset=c + 2] = X(con.px) + o[0]
                CAND[unsafe_offset=c + 3] = X(con.py) + o[1]
                CAND[unsafe_offset=c + 4] = X(con.pz) + o[2]
                CAND[unsafe_offset=c + 5] = X(con.nx)
                CAND[unsafe_offset=c + 6] = X(con.ny)
                CAND[unsafe_offset=c + 7] = X(con.nz)
            return
    # `flexelem_aabb`'s centre
    var cc = Array[F, 3](fill=F(0))
    for j in range(3):
        var lo = tet[j]
        var hi = tet[j]
        for i in range(1, 4):
            var x = tet[3 * i + j]
            if x < lo:
                lo = x
            if x > hi:
                hi = x
        cc[j] = F(0.5) * (hi + lo)
    var el = Array[F, FLEX_NPRISM](fill=F(0))
    for i in range(12):
        el[i] = tet[i]
    el[12] = rt + F(0.5) * mg
    var ws = tile[1, CCD_WS_SIZE](ws_row)
    var tv = TileTensor(ptr=MV, layout=rl2(_vi(VI, V_NMV), 3))
    var tea = TileTensor(ptr=MEA, layout=rl1(_vi(VI, V_NMEA)))
    var te = TileTensor(ptr=ME, layout=rl1(_vi(VI, V_NME)))
    var va = 0
    var mnv = 0
    if gtype == GEOM_MESH:
        va = _vi(VI, _vi(VI, V_GMVA) + gi)
        mnv = _vi(VI, _vi(VI, V_GMNV) + gi)
    var c0: Int64 = 0
    comptime if TOWEL_PROFILE:
        c0 = _clock()
    var res = gjk_epa[GDT, NPRISM=FLEX_NPRISM](
        gtype,
        pos[0], pos[1], pos[2],
        F(GQ[unsafe_offset=q + 3]), F(GQ[unsafe_offset=q + 4]), F(GQ[unsafe_offset=q + 5]), F(GQ[unsafe_offset=q + 6]),
        F(VF[unsafe_offset=fg]), F(VF[unsafe_offset=fg + 1]),
        F(VF[unsafe_offset=fg + 2]), F(VF[unsafe_offset=fg + 3]), F(VF[unsafe_offset=fg + 4]),
        tv, tea, te, va, mnv,
        GEOM_FLEXELEM,
        cc[0], cc[1], cc[2],
        F(0), F(0), F(0), F(1),
        F(0), F(0),
        F(0), F(0), F(0),
        0, 0,
        ws, 0,
        F(VF[unsafe_offset=F_TOL]), _vi(VI, V_CCDIT), mg,
        el,
        mg,
    )
    comptime if TOWEL_PROFILE:
        var dc = Int32(_clock() - c0)
        var hit = res[0] < mg
        _ = Atomic[Int32].fetch_add(OI.unsafe_offset(w * NFLV + FLV_PROF), Int32(65536) if hit else Int32(1))
        _ = Atomic[Int32].fetch_add(OI.unsafe_offset(w * NFLV + (FLV_PROF + 1 if hit else FLV_PROF + 4)), dc)
    if res[0] < mg:
        CAND[unsafe_offset=c] = X(1)
        CAND[unsafe_offset=c + 1] = X(res[0])
        comptime for r in range(3):
            CAND[unsafe_offset=c + 2 + r] = X(res[1 + r]) + o[r]
            CAND[unsafe_offset=c + 5 + r] = X(res[4 + r])


@always_inline
def _write[ORDER: Int](
    VI: PI, VF: PX, XV: PX, CAND: PX, cb: Int, it: Int, gi: Int, xb: Int, OUT: PX, ob: Int,
):
    """Record `ob` of the output: the candidate of item `it` of walk geom
    `gi`, with its side."""
    comptime NPE = (ORDER + 1) * (ORDER + 1) * (ORDER + 1)
    var o_is = _vi(VI, V_ISTART)
    var local = it - _vi(VI, o_is + gi)
    var gtype = _vi(VI, _vi(VI, V_GTYPE) + gi)
    var c = cb + CREC * it
    var rec = 10 + 2 * NPE
    var b = ob * rec
    OUT[unsafe_offset=b] = X(gi)
    for r in range(7):
        OUT[unsafe_offset=b + 2 + r] = CAND[unsafe_offset=c + 1 + r]
    var idx = Array[Int, NPE](fill=0)
    var basis = Array[X, NPE](fill=X(0))
    if gtype == GEOM_PLANE:
        OUT[unsafe_offset=b + 1] = X(local)
        var pn = _vi(VI, V_PNODE) + NPE * local
        var pw = _vi(VI, V_FPW) + NPE * local
        for j in range(NPE):
            idx[j] = _vi(VI, pn + j)
            basis[j] = VF[unsafe_offset=pw + j]
    else:
        var a = _vi(VI, V_ACT) + 5 * local
        OUT[unsafe_offset=b + 1] = X(_vi(VI, a))
        # `flex_elem_weights`
        var x = Array[X, 12](fill=X(0))
        for i in range(4):
            for k in range(3):
                x[3 * i + k] = XV[unsafe_offset=xb + 3 * _vi(VI, a + 1 + i) + k]
        var p = Array[X, 3](fill=X(0))
        for k in range(3):
            p[k] = CAND[unsafe_offset=c + 2 + k]
        var wb = simplex_weights4[DType.float64](p, x)
        var coord = Array[X, 3](fill=X(0))
        var fv0 = _vi(VI, V_FV0)
        for i in range(4):
            var vid = _vi(VI, a + 1 + i)
            for k in range(3):
                coord[k] += VF[unsafe_offset=fv0 + 3 * vid + k] * wb[i]
        # kept in the vertices' own box
        for k in range(3):
            var lo = VF[unsafe_offset=fv0 + 3 * _vi(VI, a + 1) + k]
            var hi = lo
            for i in range(1, 4):
                var v0 = VF[unsafe_offset=fv0 + 3 * _vi(VI, a + 1 + i) + k]
                lo = min(lo, v0)
                hi = max(hi, v0)
            coord[k] = max(lo, min(hi, coord[k]))
        _point_side[ORDER](VI, coord, _vi(VI, V_CX), _vi(VI, V_CY), _vi(VI, V_CZ), idx, basis)
    var n = 0
    for j in range(NPE):
        if basis[j] != X(0):
            OUT[unsafe_offset=b + 10 + n] = X(idx[j])
            OUT[unsafe_offset=b + 10 + NPE + n] = basis[j]
            n += 1
    OUT[unsafe_offset=b + 9] = X(n)


@always_inline
def _tet_feature(VI: PI, VF: PX, XV: PX, CAND: PX, c: Int, a: Int, xb: Int, eps: X) -> X:
    """What of active tetrahedron `a` candidate `c` is on (`flex/dedup.mojo`'s
    `_feature`), in one number: a vertex, an edge or a face by its vertices in
    order, -1 inside."""
    var x = Array[X, 12](fill=X(0))
    for i in range(4):
        for k in range(3):
            x[3 * i + k] = XV[unsafe_offset=xb + 3 * _vi(VI, a + 1 + i) + k]
    var p = Array[X, 3](fill=X(0))
    var k0 = VF[unsafe_offset=F_RT] + X(0.5) * CAND[unsafe_offset=c + 1]
    for k in range(3):
        p[k] = CAND[unsafe_offset=c + 2 + k] + CAND[unsafe_offset=c + 5 + k] * k0
    var w = simplex_weights4[DType.float64](p, x)
    var v = Array[Int, 4](fill=0)
    var n = 0
    for i in range(4):
        if w[i] > eps:
            var id = _vi(VI, a + 1 + i)
            var j = n
            while j > 0 and v[j - 1] > id:
                v[j] = v[j - 1]
                j -= 1
            v[j] = id
            n += 1
    if n == 1:
        return X(v[0])
    if n == 2:
        return X(68719476736.0) + X(v[0]) * X(FEAT_B) + X(v[1])  # 2^36
    if n == 3:
        return X(4503599627370496.0) + (X(v[0]) * X(FEAT_B) + X(v[1])) * X(FEAT_B) + X(v[2])  # 2^52
    return X(-1)


@always_inline
def _tet_order(VI: PI, a: Int, b: Int) -> Int:
    """Two tetrahedra by their vertices in order."""
    var x = Array[Int, 4](fill=0)
    var y = Array[Int, 4](fill=0)
    for i in range(4):
        var u = _vi(VI, a + 1 + i)
        var v = _vi(VI, b + 1 + i)
        var j = i
        while j > 0 and x[j - 1] > u:
            x[j] = x[j - 1]
            j -= 1
        x[j] = u
        j = i
        while j > 0 and y[j - 1] > v:
            y[j] = y[j - 1]
            j -= 1
        y[j] = v
    for i in range(4):
        if x[i] != y[i]:
            return -1 if x[i] < y[i] else 1
    return 0


@always_inline
def _merge_hits(
    VI: PI, VF: PX, XV: PX, CAND: PX, cb: Int, MD: PX, LS: PI, lb: Int, i0: Int, xb: Int, n: Int, part: SHI,
):
    """`dedup_flex_contacts` on a geom's `n` hits (`LS`), by the block's
    threads: of the contacts neighbouring tetrahedra share one stays, in its
    place. The number that stay goes to `part[VCTPB]`; MD is written over."""
    var tid = thread_idx.x
    var o_act = _vi(VI, V_ACT)
    var tol = VF[unsafe_offset=F_TOL]
    var eps = flex_dedup_eps[DType.float64](False, tol)
    # (LEAST is of the contacts' precision)
    comptime LEAST = X(flex_dedup_least[GDT]())
    comptime TIE = X(flex_dedup_tie[GDT]())
    # 1. what each is on
    var i = tid
    while i < n:
        var it = Int(LS[unsafe_offset=lb + i])
        var c = cb + CREC * it
        CAND[unsafe_offset=c + 8] = _tet_feature(VI, VF, XV, CAND, c, o_act + 5 * (it - i0), xb, eps)
        i += VCTPB
    barrier()
    # 2. each against its like
    i = tid
    while i < n:
        var it = Int(LS[unsafe_offset=lb + i])
        var c = cb + CREC * it
        var code = CAND[unsafe_offset=c + 8]
        var dist = CAND[unsafe_offset=c + 1]
        var is_vertex = code < X(FEAT_B)
        var min_cos = X(0.9) if is_vertex else X(0.99)
        var len2 = X(0)
        if code >= X(0) and not is_vertex:
            # an edge's length, or a face's longest side
            var v = Array[Int, 3](fill=0)
            var m = 2
            if code >= X(4503599627370496.0):
                m = 3
                var rest = Int(code - X(4503599627370496.0))
                v[2] = rest % FEAT_B
                v[1] = (rest // FEAT_B) % FEAT_B
                v[0] = rest // (FEAT_B * FEAT_B)
            else:
                var rest = Int(code - X(68719476736.0))
                v[1] = rest % FEAT_B
                v[0] = rest // FEAT_B
            for e in range(1 if m == 2 else 3):
                var l2 = X(0)
                for r in range(3):
                    var d = XV[unsafe_offset=xb + 3 * v[e] + r] - XV[unsafe_offset=xb + 3 * v[(e + 1) % m] + r]
                    l2 += d * d
                len2 = max(len2, l2)
        var near = max(eps * sqrt(len2), LEAST)
        var keep = True
        var last = n if code >= X(0) else 0
        # the depth of the deepest of its like, then the first of those as deep
        # (`flex_dedup_tie`)
        var least = dist
        for look in range(2):
            if look == 1 and dist > least + TIE:
                keep = False
            if not keep:
                break
            for j in range(last):
                if j == i:
                    continue
                var ot = Int(LS[unsafe_offset=lb + j])
                var b = cb + CREC * ot
                if CAND[unsafe_offset=b + 8] != code:
                    continue
                var od = CAND[unsafe_offset=b + 1]
                if od > (least if look == 0 else least + TIE):
                    continue
                var dot = X(0)
                for r in range(3):
                    dot += CAND[unsafe_offset=b + 5 + r] * CAND[unsafe_offset=c + 5 + r]
                if dot <= min_cos:
                    continue
                if not is_vertex:
                    var kh = VF[unsafe_offset=F_RT] + X(0.5) * dist
                    var kt = VF[unsafe_offset=F_RT] + X(0.5) * od
                    var g2 = X(0)
                    for r in range(3):
                        var g = (
                            CAND[unsafe_offset=c + 2 + r] + CAND[unsafe_offset=c + 5 + r] * kh
                        ) - (CAND[unsafe_offset=b + 2 + r] + CAND[unsafe_offset=b + 5 + r] * kt)
                        g2 += g * g
                    if not (g2 <= near * near):
                        continue
                if look == 0:
                    least = od
                    continue
                # of those as deep as the deepest: the elements in order (two never
                # have the same vertices)
                var cmp = _tet_order(VI, o_act + 5 * (ot - i0), o_act + 5 * (it - i0))
                if cmp < 0 or (cmp == 0 and j < i):
                    keep = False
                    break
        MD[unsafe_offset=lb + i] = X(1) if keep else X(0)
        i += VCTPB
    barrier()
    # 3. the new places
    var chunk = (n + VCTPB - 1) // VCTPB
    var lo = min(n, tid * chunk)
    var hi = min(n, lo + chunk)
    var cnt = 0
    for k in range(lo, hi):
        if MD[unsafe_offset=lb + k] != X(0):
            cnt += 1
    part[unsafe_offset=tid] = Int32(cnt)
    barrier()
    if tid == 0:
        var acc: Int32 = 0
        for k in range(VCTPB):
            var x = part[unsafe_offset=k]
            part[unsafe_offset=k] = acc
            acc += x
        part[unsafe_offset=VCTPB] = acc
    barrier()
    var at = Int(part[unsafe_offset=tid])
    for k in range(lo, hi):
        if MD[unsafe_offset=lb + k] != X(0):
            MD[unsafe_offset=lb + k] = X(at)
            at += 1
        else:
            MD[unsafe_offset=lb + k] = X(-1)
    barrier()
    # 4. moved, a round of VCTPB at a time: an entry only goes down, so what a
    # round writes over was read in it or before it
    for m in range(chunk):
        var k = m * VCTPB + tid
        var to = -1
        var v: Int32 = 0
        if k < n:
            to = Int(MD[unsafe_offset=lb + k])
            v = LS[unsafe_offset=lb + k]
        barrier()
        if to >= 0:
            LS[unsafe_offset=lb + to] = v
        barrier()


def _vck_world[ORDER: Int](
    w: Int, blk: Int, VI: PI, VF: PX, XV: PX, GQ: PX, MV: P, MEA: P, ME: P, WS: P, CAND: PX, MD: PX, LS: PI,
    OUT: PX, OI: PI, maxc: Int, part: SHI, rv: SHX, ri: SHI,
):
    var tid = thread_idx.x
    var nvert = _vi(VI, V_NVERT)
    var ng = _vi(VI, V_NG)
    var nitem = _vi(VI, V_NITEM)
    var maxg = _vi(VI, V_MAXG)
    var xb = w * 3 * nvert
    var gb = w * GQS * ng
    var cb = blk * nitem * CREC
    var lb = blk * maxg
    var ws_row = WS.unsafe_offset((blk * VCTPB + tid) * CCD_WS_SIZE)
    if tid < NFLV:
        OI[unsafe_offset=w * NFLV + tid] = 0
    barrier()
    # 1. the candidates
    var p0: Int64 = 0
    comptime if TOWEL_PROFILE:
        p0 = _clock()
    var it = tid
    while it < nitem:
        _candidate(VI, VF, XV, GQ, MV, MEA, ME, ws_row, it, xb, gb, CAND, cb, OI, w)
        it += VCTPB
    barrier()
    comptime if TOWEL_PROFILE:
        if tid == 0:
            var p1 = _clock()
            OI[unsafe_offset=w * NFLV + FLV_PROF + 2] = Int32(p1 - p0)
            p0 = p1
    var base = 0
    var o_is = _vi(VI, V_ISTART)
    for gi in range(ng):
        var i0 = _vi(VI, o_is + gi)
        var nig = _vi(VI, o_is + gi + 1) - i0
        # 2. the geom's hits, in item order
        var chunk = (nig + VCTPB - 1) // VCTPB
        var lo = min(nig, tid * chunk)
        var hi = min(nig, lo + chunk)
        var cnt = 0
        for k in range(lo, hi):
            if CAND[unsafe_offset=cb + CREC * (i0 + k)] != X(0):
                cnt += 1
        part[unsafe_offset=tid] = Int32(cnt)
        barrier()
        if tid == 0:
            var acc: Int32 = 0
            for k in range(VCTPB):
                var x = part[unsafe_offset=k]
                part[unsafe_offset=k] = acc
                acc += x
            part[unsafe_offset=VCTPB] = acc
        barrier()
        var at = Int(part[unsafe_offset=tid])
        for k in range(lo, hi):
            if CAND[unsafe_offset=cb + CREC * (i0 + k)] != X(0):
                LS[unsafe_offset=lb + at] = Int32(i0 + k)
                at += 1
        var n = Int(part[unsafe_offset=VCTPB])
        barrier()
        if n > 1 and _vi(VI, _vi(VI, V_GTYPE) + gi) != GEOM_PLANE:
            _merge_hits(VI, VF, XV, CAND, cb, MD, LS, lb, i0, xb, n, part)
            n = Int(part[unsafe_offset=VCTPB])
            barrier()
        # 3. `reduce_flex_contacts`: MD holds each hit's least squared
        # distance to the kept ones, -1 once kept
        if n > FLEX_MAXCONPAIR:
            var i = tid
            while i < n:
                MD[unsafe_offset=lb + i] = X(1e30)
                i += VCTPB
            # the deepest, the first on a tie
            var bv = X(-1e30)
            var bi = -1
            i = tid
            while i < n:
                var depth = -CAND[unsafe_offset=cb + CREC * Int(LS[unsafe_offset=lb + i]) + 1]
                if depth > bv:
                    bv = depth
                    bi = i
                i += VCTPB
            rv[unsafe_offset=tid] = bv
            ri[unsafe_offset=tid] = Int32(bi)
            barrier()
            if tid == 0:
                var v0 = X(-1e30)
                var b0 = -1
                for t in range(VCTPB):
                    var tv = rv[unsafe_offset=t]
                    var ti = Int(ri[unsafe_offset=t])
                    if ti >= 0 and (tv > v0 or (tv == v0 and (b0 < 0 or ti < b0))):
                        v0 = tv
                        b0 = ti
                ri[unsafe_offset=VCTPB] = Int32(b0)
            barrier()
            var best = Int(ri[unsafe_offset=VCTPB])
            var nsel = 0
            while nsel < FLEX_MAXCONPAIR and best >= 0:
                barrier()
                if tid == 0:
                    MD[unsafe_offset=lb + best] = X(-1)
                barrier()
                var bc = cb + CREC * Int(LS[unsafe_offset=lb + best])
                var bx = CAND[unsafe_offset=bc + 2]
                var by = CAND[unsafe_offset=bc + 3]
                var bz = CAND[unsafe_offset=bc + 4]
                bv = X(-1)
                bi = -1
                i = tid
                while i < n:
                    var md = MD[unsafe_offset=lb + i]
                    if md >= X(0):
                        var ic = cb + CREC * Int(LS[unsafe_offset=lb + i])
                        var dx = CAND[unsafe_offset=ic + 2] - bx
                        var dy = CAND[unsafe_offset=ic + 3] - by
                        var dz = CAND[unsafe_offset=ic + 4] - bz
                        var d2 = dx * dx + dy * dy + dz * dz
                        if d2 < md:
                            md = d2
                            MD[unsafe_offset=lb + i] = md
                        if md > bv:
                            bv = md
                            bi = i
                    i += VCTPB
                rv[unsafe_offset=tid] = bv
                ri[unsafe_offset=tid] = Int32(bi)
                barrier()
                if tid == 0:
                    var v0 = X(-1)
                    var b0 = -1
                    for t in range(VCTPB):
                        var tv = rv[unsafe_offset=t]
                        var ti = Int(ri[unsafe_offset=t])
                        if ti >= 0 and (tv > v0 or (tv == v0 and (b0 < 0 or ti < b0))):
                            v0 = tv
                            b0 = ti
                    ri[unsafe_offset=VCTPB] = Int32(b0)
                barrier()
                nsel += 1
                best = Int(ri[unsafe_offset=VCTPB])
            barrier()
            # the kept, in their order (in place: j <= i)
            if tid == 0:
                var j = 0
                for k in range(n):
                    if MD[unsafe_offset=lb + k] < X(0):
                        LS[unsafe_offset=lb + j] = LS[unsafe_offset=lb + k]
                        j += 1
                part[unsafe_offset=VCTPB] = Int32(j)
            barrier()
            n = Int(part[unsafe_offset=VCTPB])
        # 4. the kept contacts and their sides
        var k = tid
        while k < n:
            if base + k < maxc:
                _write[ORDER](VI, VF, XV, CAND, cb, Int(LS[unsafe_offset=lb + k]), gi, xb, OUT, w * maxc + base + k)
            k += VCTPB
        base += n
        barrier()
    if tid == 0:
        comptime if TOWEL_PROFILE:
            OI[unsafe_offset=w * NFLV + FLV_PROF + 3] = Int32(_clock() - p0)
        OI[unsafe_offset=w * NFLV] = Int32(base)
        if base > maxc:
            OI[unsafe_offset=w * NFLV + 1] = 1


def vck[ORDER: Int](
    VI: PI, VF: PX, XV: PX, GQ: PX, MV: P, MEA: P, ME: P, WS: P, CAND: PX, MD: PX, LS: PI,
    OUT: PX, OI: PI, CNT: PI, nw_: Int64, maxc_: Int64,
):
    """A fixed number of blocks of `VCTPB` threads; each takes worlds from
    the counter CNT (cleared before the launch) until none is left. World
    w's vertices are `XV[w * 3 nvert ...]` (`volume.vvk`), its walk geoms'
    poses `GQ[w * GQS ng ...]`; its contacts `OUT[w * maxc ...]`
    (`rec_v(ORDER)` each), its count and flags `OI[w * NFLV ...]`. Scratch
    by block: WS (`VCTPB` EPA rows), CAND (`nitem` candidates), MD and LS
    (`maxg` each)."""
    var cur = rebind[SHI](stack_allocation[1, Int32, address_space=AddressSpace.shared]())
    var part = rebind[SHI](stack_allocation[VCTPB + 1, Int32, address_space=AddressSpace.shared]())
    var rv = rebind[SHX](stack_allocation[VCTPB, X, address_space=AddressSpace.shared]())
    var ri = rebind[SHI](stack_allocation[VCTPB + 1, Int32, address_space=AddressSpace.shared]())
    var nw = Int(nw_)
    while True:
        if thread_idx.x == 0:
            cur[unsafe_offset=0] = Atomic[Int32].fetch_add(CNT, Int32(1))
        barrier()
        var w = Int(cur[unsafe_offset=0])
        barrier()
        if w >= nw:
            return
        _vck_world[ORDER](w, block_idx.x, VI, VF, XV, GQ, MV, MEA, ME, WS, CAND, MD, LS, OUT, OI, Int(maxc_), part, rv, ri)
        barrier()
