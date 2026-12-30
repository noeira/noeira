"""The towel's shell against the world's geoms and against itself on the
device, as `FlexWorld._shell_contacts` and its self-collision find them,
in the order the CPU leaves them.

`g4k`, one block per world:
  1. the vertices' positions (float64), the triangles' boxes, their union;
  2. an item is (geom, vertex) for a plane, (geom, triangle) otherwise, in
     the CPU's walk order (the geoms stably sorted by their bodyflex
     signature); each thread takes a contiguous run of items and lists
     those whose boxes touch;
  3. each thread takes a contiguous run of THAT list, so the few items of a
     gripped towel are not all one thread's, and finds their contacts;
  4. an exclusive scan of the threads' counts, and each writes its contacts
     at its offset: the CPU's order, no atomic.
  5. the contacts the triangles of one shell share are merged (`_merge`,
     `flex/dedup.mojo`'s rule), the order kept.
A mesh that passes the midphase against a triangle raises on the CPU (not
built); here it sets a flag.

`g4s_pool`, the shell against itself (the CPU's sweep and prune, then
`flex/tritri.mojo` on each kept pair, `gjk_epa` where it declines, then the
merging), and several shells against each other
(`tables._merged_shell`: one sweep over all their triangles, a pair of
two shells kept if `H_PAIR`, of one if `H_SELF`, the lower shell's
triangle first as `_shell_pair_contacts` orders it): a fixed number of blocks, each taking worlds
from an atomic counter (cleared before the launch). The sweep's keys and
ranks, the candidate pairs, their narrow-phase results and the EPA
workspaces are the block's scratch, so they do not grow with the worlds.
Each start of the sweep walks only the L entries before it (L = the
longest interval, in entries), from shared memory, and the pairs are
written in the CPU's order. A shell whose staging does not fit the
device's shared memory (`g4s_smem_bytes`) stages it in a global scratch by
block instead (`g4s_pool[AddressSpace.generic]`): the same walk, slower.

Precision: the positions are float64 in every build. In the float32 build
every routine runs in coordinates relative to the geom's position, the
differences formed in float64 (`REL`).
"""

from std.math import sqrt
from .config import TOWEL_GDT
from .params import NPW, PW_SIZE, NSHM, SH_RAD, SH_CX, rest_pos
from std.atomic import Atomic
from std.memory import stack_allocation
from std.sys import size_of
from max.gpu import thread_idx, block_idx
from max.gpu.memory import AddressSpace, external_memory
from max.gpu.sync import barrier
from max.gpu.host import DeviceContext

from noeira.physics3d.fields import Model, Data, DynDims
from noeira.physics3d.types import ConeType
from noeira.physics3d.parser.full_parser import parse_xml_full
from noeira.physics3d.parser.expander import expand_mjcf, flexcomps_of_mjcf
from noeira.physics3d.parser.runtime_load import dims_from_flat, build_model_runtime, spec_fields_runtime
from noeira.physics3d.integrator.euler import EulerIntegrator
from noeira.physics3d.dynamics.actuation import apply_actions_fields
from noeira.physics3d.flex import FlexWorld, add_flexes
from noeira.physics3d.flex.elem import tri_weights
from noeira.physics3d.flex.tri import (
    box_triangle_contacts, capsule_triangle_contacts, BOX_TRIANGLE_MAX, CAPSULE_TRIANGLE_MAX, CONTACT_REC,
)
from noeira.physics3d.flex.tritri import triangle_triangle_contact
from noeira.physics3d.flex.dedup import flex_dedup_eps, flex_dedup_least, flex_dedup_tie
from noeira.physics3d.flex.world import bodyflex_signature
from noeira.physics3d.constraints.contact_sides import side_index
from noeira.physics3d.kinematics.quat_math import quat_rotate, gpu_quat_rotate, gpu_quat_mul
from noeira.physics3d.constants import GEOM_PLANE, GEOM_SPHERE, GEOM_CAPSULE, GEOM_BOX, GEOM_MESH, GEOM_FLEXELEM
from noeira.physics3d.collision.gjk import gjk_epa, FLEX_NPRISM, FLEX2_NPRISM
from noeira.physics3d.collision.ccd_workspace import CCD_WS_SIZE
from std.sys import get_defined_int
from noeira.core.tiles import tile
from noeira.physics3d.gpu.constants import (
    MODEL_GEOM_SIZE,
    CONTACT_SIZE,
    CONTACT_IDX_BODY_A,
    CONTACT_IDX_BODY_B,
    CONTACT_IDX_POS_X,
    CONTACT_IDX_NX,
    CONTACT_IDX_DIST,
    META_IDX_NUM_CONTACTS,
    GEOM_IDX_TYPE,
    GEOM_IDX_BODY,
    GEOM_IDX_POS_X,
    GEOM_IDX_POS_Y,
    GEOM_IDX_POS_Z,
    GEOM_IDX_QUAT_X,
    GEOM_IDX_QUAT_Y,
    GEOM_IDX_QUAT_Z,
    GEOM_IDX_QUAT_W,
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
    MODEL_META_IDX_CCD_TOLERANCE,
    MODEL_META_IDX_CCD_ITERATIONS,
    MJ_CCD_TOLERANCE,
    MJ_CCD_ITERATIONS,
)

comptime DT = DType.float64
comptime S = Scalar[DT]
comptime Integ = EulerIntegrator[
    DT, DynDims, ConeType.ELLIPTIC, 1, "newton", MAX_CONDIM=3, NOSLIP_ITER=0,
    CRBA_TREEWALK=True, FLEX=FlexWorld[DT], DISCRETE=True,
]

comptime GDT = TOWEL_GDT
comptime F = Scalar[GDT]
comptime XDT = DType.float64
comptime X = Scalar[XDT]
comptime PX = Pointer[X, MutAnyOrigin]
comptime PI = Pointer[Int32, MutAnyOrigin]
comptime SHI = Pointer[Int32, MutAnyOrigin, address_space=AddressSpace.shared]
comptime REL = GDT == DType.float32
comptime TPB = 256
# geom (walk index), vertex or triangle, dist, pos 3, normal 3, weights 3, and
# `_merge`'s: the feature, the new index
comptime REC = 14
comptime NFLAG = 5  # count (merged), overflow, a mesh reached a triangle, a geom type not built, the count before the merging

# the int topology's header
comptime H_NV = 0
comptime H_NT = 1
comptime H_NG = 2
comptime H_NQ = 3
comptime H_NI = 4
comptime H_MID = 5
comptime H_ELEM = 6
comptime H_QADR = 7
comptime H_VBODY = 8
comptime H_GTYPE = 9
comptime H_GBODY = 10
comptime H_ISTART = 11
comptime H_CCDIT = 12
comptime H_SELF = 13  # the shell collides with itself (SAP path)
comptime H_PAIR = 14  # several shells (`tables._merged_shell`) collide with each other
comptime H_ESH = 15  # each triangle's shell
comptime H_VSH = 16  # each vertex's shell
comptime H_SHM = 17  # offset into the float topology: the shells' table (`params.NSHM` a shell)
comptime FT_TOL = 1
# the self kernel's threads, each with an EPA workspace row: 256, not 64,
# keeps more of the pairs' GJK / EPA in flight (RTX 5090, float32, 1024
# worlds: D0 4.0 -> 2.9 ms a step at rest, 8.8 -> 6.7 folding; D0 with a
# 9x9 towel on it 65 -> 36 ms at rest); 128 sits between. The env launches
# a quarter as many blocks (`So101TowelBatchedGpuEnv.pool4`): as fast, and
# the workspace stays 1 GB in float32
comptime TPBS = get_defined_int["NOEIRA_TOWEL_G4S_TPB", 256]()
comptime SHX = Pointer[X, MutAnyOrigin, address_space=AddressSpace.shared]
# e1, e2, dist, pos 3, normal 3, side A weights 3 (e2), side B weights 3 (e1), and
# `_merge`'s: the two features in order, whether e2's is the first, the new index
comptime REC2 = 19
comptime P = Pointer[F, MutAnyOrigin]
comptime P32 = Pointer[Float32, MutAnyOrigin]
comptime H_NBR = 18  # per triangle and edge, the vertex across it, -1 on the boundary (`FlexShell.nbr`)
comptime H_OWN = 19  # per triangle and edge, 1 if it is the first of the edge's two (`FlexShell.own`)
comptime HDR = 20


@always_inline
def g4s_smem_bytes(nt: Int) -> Int:
    """`g4s`'s dynamic shared memory for a shell of `nt` triangles: the boxes
    (6 float64), then the sweep, the ranks (2 int32 each), the vertex
    bodies (3), the counts (1) and the shells (1). Also a block's global
    scratch when it does not fit (`g4s_pool[AddressSpace.generic]`)."""
    return nt * (6 * size_of[X]() + 9 * size_of[Int32]())


# the float topology: the first shell's radius, then GS per walk geom, then
# the shells' table (`H_SHM`: a shell's radius and centre are read there)
comptime FT_RT = 0
comptime FT0 = 2
comptime GS = 13  # size 3, radius, half length, rbound, gbox 3, gcen 3, margin + gap
comptime NP = 12  # a geom's pose: pos 3, mat 9 (row-major)


@always_inline
def _ti(TI: PI, k: Int) -> Int:
    return Int(TI[unsafe_offset=k])


@always_inline
def _normalize(mut v: Array[F, 3]) -> F:
    """`mju_normalize3` (`flex/tri.mojo`'s `_normalize`)."""
    var norm = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if norm < F(1e-15):
        v[0] = F(1)
        v[1] = F(0)
        v[2] = F(0)
    else:
        var inv = F(1) / norm
        v[0] *= inv
        v[1] *= inv
        v[2] *= inv
    return norm


@always_inline
def _emit(
    OUT: PX, idx: Int, gi: Int, el: Int, dist: F, p: Array[F, 3], nrm: Array[F, 3], o: Array[X, 3],
    t1: Array[F, 3], t2: Array[F, 3], t3: Array[F, 3], tri: Bool,
):
    """Contact `idx` of the world (OUT's index already the world's): the
    flex side's weights are `_tri_side`'s for a triangle (`tri_weights` at
    the contact's position, uniform when not finite), 1 for a vertex."""
    var b = idx * REC
    OUT[unsafe_offset=b] = X(gi)
    OUT[unsafe_offset=b + 1] = X(el)
    OUT[unsafe_offset=b + 2] = X(dist)
    for r in range(3):
        OUT[unsafe_offset=b + 3 + r] = X(p[r]) + o[r]
        OUT[unsafe_offset=b + 6 + r] = X(nrm[r])
    if tri:
        var w = tri_weights[GDT](p, t1, t2, t3)
        var bad = False
        for i in range(3):
            if not (w[i] == w[i]) or abs(Float64(w[i])) > 1e300:
                bad = True
        for i in range(3):
            OUT[unsafe_offset=b + 9 + i] = X(1.0 / 3.0) if bad else X(w[i])
    else:
        OUT[unsafe_offset=b + 9] = X(1)
        OUT[unsafe_offset=b + 10] = X(0)
        OUT[unsafe_offset=b + 11] = X(0)


@always_inline
def _sph_tri(
    mut con: Array[F, ITEM_MAX * CONTACT_REC], mg: F, s: Array[F, 3], rs: F,
    t1: Array[F, 3], t2: Array[F, 3], t3: Array[F, 3], rt: F,
) -> Int:
    """`sphere_triangle` (`flex/tri.mojo`)."""
    var rbound = mg + rs + rt
    var w = tri_weights[GDT](s, t1, t2, t3)
    var nrm = Array[F, 3](fill=F(0))
    for k in range(3):
        nrm[k] = w[0] * t1[k] + w[1] * t2[k] + w[2] * t3[k]
    for k in range(3):
        nrm[k] = nrm[k] - s[k]
    var dst = _normalize(nrm)
    if dst > rbound:
        return 0
    var dist = dst - rs - rt
    var k = rs + dist / F(2)
    con[0] = dist
    for r in range(3):
        con[1 + r] = s[r] + nrm[r] * k
        con[4 + r] = nrm[r]
    return 1


@always_inline
def _leaf(
    pos: Array[F, 3], mat: Array[F, 9], gbox: Array[F, 3], rbound: F, c: Array[F, 3], h: Array[F, 3],
    margin: F, obb: Bool, gcen: Array[F, 3],
) -> Bool:
    """`geom_elem_leaf` (`flex/selfcollide.mojo`) on one element's box
    (centre `c`, half sizes `h`)."""
    var bound = rbound + margin
    for j in range(3):
        if pos[j] + bound < c[j] - h[j]:
            return False
    for j in range(3):
        if pos[j] - bound > c[j] + h[j]:
            return False
    if not obb:
        return True
    var c0 = Array[F, 3](fill=F(0))
    for k in range(3):
        c0[k] = (mat[3 * k] * gcen[0] + mat[3 * k + 1] * gcen[1] + mat[3 * k + 2] * gcen[2]) + pos[k]
    for jb in range(2):
        for k in range(3):
            var n = Array[F, 3](fill=F(0))
            for w in range(3):
                if jb == 0:
                    n[w] = mat[3 * w + k]
                else:
                    n[w] = F(1) if w == k else F(0)
            var p0 = c0[0] * n[0] + c0[1] * n[1] + c0[2] * n[2]
            var p1 = c[0] * n[0] + c[1] * n[1] + c[2] * n[2]
            var r0 = F(0)
            for a in range(3):
                var dt = mat[a] * n[0] + mat[3 + a] * n[1] + mat[6 + a] * n[2]
                r0 += abs(gbox[a] * dt)
            var r1 = F(0)
            for a in range(3):
                var dt = (F(1) if a == 0 else F(0)) * n[0] + (F(1) if a == 1 else F(0)) * n[1] + (F(1) if a == 2 else F(0)) * n[2]
                r1 += abs(h[a] * dt)
            if r0 + r1 + margin < abs(p1 - p0):
                return False
    return True


comptime ITEM_MAX = max(BOX_TRIANGLE_MAX, CAPSULE_TRIANGLE_MAX)  # an item's contacts


@fieldwise_init
struct Item(TrivialRegisterPassable):
    """Item `it` of the walk: its geom, and the vertex (a plane) or the
    triangle (any other) in it."""

    var gi: Int
    var local: Int
    var gtype: Int
    var gp: Int  # the geom's pose in GP
    var ft: Int  # its row in TF
    var rt: F  # the radius of the item's shell
    var mg: F


@always_inline
def _item_of(TI: PI, TF: PX, it: Int, snap: Int) -> Item:
    var ng = _ti(TI, H_NG)
    var o_is = _ti(TI, H_ISTART)
    var gi = 0
    while gi + 1 < ng and _ti(TI, o_is + gi + 1) <= it:
        gi += 1
    var local = it - _ti(TI, o_is + gi)
    var gtype = _ti(TI, _ti(TI, H_GTYPE) + gi)
    var ft = FT0 + GS * gi
    var shl = _ti(TI, _ti(TI, H_VSH if gtype == GEOM_PLANE else H_ESH) + local)
    var rt = F(TF[unsafe_offset=_ti(TI, H_SHM) + NSHM * shl + SH_RAD])
    return Item(gi, local, gtype, (snap * ng + gi) * NP, ft, rt, F(TF[unsafe_offset=ft + 12]))


@always_inline
def _origin_of(GP: PX, gp: Int) -> Array[X, 3]:
    """The item's origin: the geom's position (float32), 0 (float64)."""
    var o = Array[X, 3](fill=X(0))
    comptime if REL:
        for r in range(3):
            o[r] = GP[unsafe_offset=gp + r]
    return o^


@always_inline
def _plane_dist(GP: PX, XS: PX, q: Item, xb: Int) -> F:
    var o = _origin_of(GP, q.gp)
    var d = F(0)
    for r in range(3):
        var x = F(XS[unsafe_offset=xb + 3 * q.local + r] - o[r]) - F(GP[unsafe_offset=q.gp + r] - o[r])
        d += x * F(GP[unsafe_offset=q.gp + 3 + 3 * r + 2])
    return d


@always_inline
def _item_near(TI: PI, TF: PX, GP: PX, XS: PX, OI: PI, it: Int, snap: Int, xb: Int, w: Int) -> Bool:
    """The walk's tests before an item's contact routine: False if it can
    have no contact."""
    var q = _item_of(TI, TF, it, snap)
    if q.gtype == GEOM_PLANE:
        if _plane_dist(GP, XS, q, xb) > q.mg + q.rt:
            return False
        if _ti(TI, _ti(TI, H_VBODY) + q.local) == 0:
            # a pinned vertex (on the world) touching a plane: not built,
            # as `FlexWorld` raises on it (the "not built" flag)
            OI[unsafe_offset=w * NFLAG + 3] = 1
            return False
        return True
    var n = _ti(TI, H_NV)
    var XE = xb + 3 * n
    var XU = XE + 6 * _ti(TI, H_NT)
    var t = q.local
    # the shell's union box, in float64 on absolute coordinates as the CPU
    var bound = TF[unsafe_offset=q.ft + 5] + TF[unsafe_offset=q.ft + 12]
    for j in range(3):
        var gpj = GP[unsafe_offset=q.gp + j]
        if gpj + bound < XS[unsafe_offset=XU + j] or gpj - bound > XS[unsafe_offset=XU + 3 + j]:
            return False
    var o = _origin_of(GP, q.gp)
    var pos = Array[F, 3](fill=F(0))
    var c = Array[F, 3](fill=F(0))
    var h = Array[F, 3](fill=F(0))
    var gbox = Array[F, 3](fill=F(0))
    var gcen = Array[F, 3](fill=F(0))
    for j in range(3):
        pos[j] = F(GP[unsafe_offset=q.gp + j] - o[j])
        c[j] = F(XS[unsafe_offset=XE + 6 * t + j] - o[j])
        h[j] = F(XS[unsafe_offset=XE + 6 * t + 3 + j])
        gbox[j] = F(TF[unsafe_offset=q.ft + 6 + j])
        gcen[j] = F(TF[unsafe_offset=q.ft + 9 + j])
    var mat = Array[F, 9](fill=F(0))
    for k in range(9):
        mat[k] = F(GP[unsafe_offset=q.gp + 3 + k])
    if not _leaf(pos, mat, gbox, F(TF[unsafe_offset=q.ft + 5]), c, h, q.mg, _ti(TI, H_MID) != 0, gcen):
        return False
    if q.gtype == GEOM_MESH:
        OI[unsafe_offset=w * NFLAG + 2] = 1
        return False
    var gbody = _ti(TI, _ti(TI, H_GBODY) + q.gi)
    var o_el = _ti(TI, H_ELEM)
    var o_vb = _ti(TI, H_VBODY)
    for i in range(3):
        if _ti(TI, o_vb + _ti(TI, o_el + 3 * t + i)) == gbody:
            return False
    if q.gtype != GEOM_SPHERE and q.gtype != GEOM_BOX and q.gtype != GEOM_CAPSULE:
        OI[unsafe_offset=w * NFLAG + 3] = 1
        return False
    return True


@always_inline
def _item_contacts(
    TI: PI, TF: PX, GP: PX, XS: PX, q: Item, xb: Int, mut con: Array[F, ITEM_MAX * CONTACT_REC],
) -> Int:
    """The contacts of an item `_item_near` kept, into `con`; their number."""
    var o = _origin_of(GP, q.gp)
    var pos = Array[F, 3](fill=F(0))
    for r in range(3):
        pos[r] = F(GP[unsafe_offset=q.gp + r] - o[r])
    var mat = Array[F, 9](fill=F(0))
    for k in range(9):
        mat[k] = F(GP[unsafe_offset=q.gp + 3 + k])
    if q.gtype == GEOM_PLANE:
        var dist = _plane_dist(GP, XS, q, xb) - q.rt
        var k = -dist * F(0.5) - q.rt
        con[0] = dist
        for r in range(3):
            var nr = mat[3 * r + 2]
            con[1 + r] = F(XS[unsafe_offset=xb + 3 * q.local + r] - o[r]) + nr * k
            con[4 + r] = nr
        return 1
    var t = q.local
    var ft = q.ft
    var gbody = _ti(TI, _ti(TI, H_GBODY) + q.gi)
    var o_vb = _ti(TI, H_VBODY)
    var tv = _item_tri(TI, XS, xb, t, o)
    if q.gtype == GEOM_SPHERE:
        return _sph_tri(con, q.mg, pos, F(TF[unsafe_offset=ft + 3]), tv[0], tv[1], tv[2], q.rt)
    # the triangles across its edges (`FlexWorld._shell_contacts`)
    var has_nbr = Array[Bool, 3](fill=False)
    var active = Array[Bool, 3](fill=False)
    var own = Array[Bool, 3](fill=False)
    var nbr = Array[F, 9](fill=F(0))
    var o_nb = _ti(TI, H_NBR)
    var o_ow = _ti(TI, H_OWN)
    for i in range(3):
        var v = _ti(TI, o_nb + 3 * t + i)
        if v >= 0:
            has_nbr[i] = True
            active[i] = _ti(TI, o_vb + v) != gbody
            own[i] = _ti(TI, o_ow + 3 * t + i) != 0
            for k in range(3):
                nbr[3 * i + k] = F(XS[unsafe_offset=xb + 3 * v + k] - o[k])
    var cnt: Int
    if q.gtype == GEOM_BOX:
        var size = Array[F, 3](fill=F(0))
        for j in range(3):
            size[j] = F(TF[unsafe_offset=ft + j])
        var cb = Array[F, BOX_TRIANGLE_MAX * CONTACT_REC](fill=F(0))
        cnt = box_triangle_contacts[GDT](q.mg, pos, mat, size, tv[0], tv[1], tv[2], q.rt, has_nbr, nbr, cb)
        for k in range(cnt * CONTACT_REC):
            con[k] = cb[k]
    else:
        var axis = Array[F, 3](fill=F(0))
        for r in range(3):
            axis[r] = mat[3 * r + 2]
        var cc = Array[F, CAPSULE_TRIANGLE_MAX * CONTACT_REC](fill=F(0))
        cnt = capsule_triangle_contacts[GDT](
            q.mg, pos, axis, F(TF[unsafe_offset=ft + 3]), F(TF[unsafe_offset=ft + 4]), tv[0], tv[1], tv[2], q.rt,
            has_nbr, nbr, active, own, cc,
        )
        for k in range(cnt * CONTACT_REC):
            con[k] = cc[k]
    return cnt


@always_inline
def _item_tri(TI: PI, XS: PX, xb: Int, t: Int, o: Array[X, 3]) -> Array[Array[F, 3], 3]:
    var tv = Array[Array[F, 3], 3](fill=Array[F, 3](fill=F(0)))
    var o_el = _ti(TI, H_ELEM)
    for i in range(3):
        var v = _ti(TI, o_el + 3 * t + i)
        for k in range(3):
            tv[i][k] = F(XS[unsafe_offset=xb + 3 * v + k] - o[k])
    return tv^


@always_inline
def _item_write(
    TI: PI, GP: PX, XS: PX, OUT: PX, idx: Int, q: Item, xb: Int, con: Array[F, ITEM_MAX * CONTACT_REC], cnt: Int,
):
    """An item's contacts as the world's from `idx` (into OUT)."""
    var o = _origin_of(GP, q.gp)
    var tri = q.gtype != GEOM_PLANE
    var tv = _item_tri(TI, XS, xb, q.local if tri else 0, o)
    for i in range(cnt):
        var b = CONTACT_REC * i
        var p = Array[F, 3](fill=F(0))
        var nrm = Array[F, 3](fill=F(0))
        for r in range(3):
            p[r] = con[b + 1 + r]
            nrm[r] = con[b + 4 + r]
        _emit(OUT, idx + i, q.gi, q.local, con[b], p, nrm, o, tv[0], tv[1], tv[2], tri)


comptime EDGE_CODE = 1099511627776.0  # 2^40: after every vertex
comptime INSIDE_CODE = 1125899906842624.0  # 2^50: after every edge


@always_inline
def _surface(C: PX, b: Int, sgn: X, rad: X) -> Array[X, 3]:
    """The point of a flex's own surface contact `b` is at: its middle moved
    along the normal by the radius and half the distance."""
    var q = Array[X, 3](fill=X(0))
    var k = sgn * (rad + X(0.5) * C[unsafe_offset=b + 2])
    for r in range(3):
        q[r] = C[unsafe_offset=b + 3 + r] + C[unsafe_offset=b + 6 + r] * k
    return q^


@always_inline
def _radius_of(TI: PI, TF: PX, el: Int) -> X:
    return TF[unsafe_offset=_ti(TI, H_SHM) + NSHM * _ti(TI, _ti(TI, H_ESH) + el) + SH_RAD]


@always_inline
def _feature_code(TI: PI, XS: PX, xb: Int, el: Int, q: Array[X, 3], eps: F) -> X:
    """`flex/dedup.mojo`'s `_feature` in one number, ordered as
    `_compare_features` orders them: a vertex, an edge by its lower then its
    upper vertex, the inside of a triangle."""
    var o_el = _ti(TI, H_ELEM) + 3 * el
    var v0 = _ti(TI, o_el)
    var tv = Array[Array[F, 3], 3](fill=Array[F, 3](fill=F(0)))
    var qr = Array[F, 3](fill=F(0))
    for k in range(3):
        var o = XS[unsafe_offset=xb + 3 * v0 + k]
        qr[k] = F(q[k] - o)
        for i in range(1, 3):
            tv[i][k] = F(XS[unsafe_offset=xb + 3 * _ti(TI, o_el + i) + k] - o)
    var w = tri_weights[GDT](qr, tv[0], tv[1], tv[2])
    var n = 0
    var lo = 0
    var hi = 0
    for i in range(3):
        if w[i] > eps:
            var v = _ti(TI, o_el + i)
            lo = v if n == 0 else min(lo, v)
            hi = v if n == 0 else max(hi, v)
            n += 1
    if n == 1:
        return X(lo)
    if n == 2:
        return X(EDGE_CODE) + X(lo) * X(1048576) + X(hi)
    return X(INSIDE_CODE) + X(el)


@always_inline
def _elem_order(TI: PI, a: Int, b: Int) -> Int:
    """Two triangles by their vertices in order."""
    if a == b:
        return 0
    var x = Array[Int, 3](fill=0)
    var y = Array[Int, 3](fill=0)
    var o_el = _ti(TI, H_ELEM)
    for i in range(3):
        x[i] = _ti(TI, o_el + 3 * a + i)
        y[i] = _ti(TI, o_el + 3 * b + i)
    var xs = Array[Int, 3](fill=0)
    var ys = Array[Int, 3](fill=0)
    xs[0] = min(x[0], min(x[1], x[2]))
    xs[2] = max(x[0], max(x[1], x[2]))
    xs[1] = x[0] + x[1] + x[2] - xs[0] - xs[2]
    ys[0] = min(y[0], min(y[1], y[2]))
    ys[2] = max(y[0], max(y[1], y[2]))
    ys[1] = y[0] + y[1] + y[2] - ys[0] - ys[2]
    for i in range(3):
        if xs[i] != ys[i]:
            return -1 if xs[i] < ys[i] else 1
    return 0


@always_inline
def _merge[TWO: Bool, W: Int, T: Int](TI: PI, TF: PX, XS: PX, xb: Int, C: PX, n: Int, part: SHI):
    """`dedup_flex_contacts` and `keep_flex_contacts` on the `n` contacts at
    `C`, `W` numbers each, by the block's `T` threads: of the contacts that
    triangles of a shell share, one is kept, where it was. `TWO`: both sides
    are triangles (REC2's records), else one is a geom (REC's). The number
    kept goes to `part[T]`."""
    comptime A = W - 4 if TWO else W - 2  # the (first) feature
    comptime K = W - 1
    comptime EPS = flex_dedup_eps[GDT](True, F(0))
    comptime LEAST = X(flex_dedup_least[GDT]())
    comptime TIE = X(flex_dedup_tie[GDT]())
    var tid = thread_idx.x
    # 1. what each contact is on
    var i = tid
    while i < n:
        var b = W * i
        comptime if TWO:
            var e1 = Int(C[unsafe_offset=b])
            var e2 = Int(C[unsafe_offset=b + 1])
            var c1 = _feature_code(TI, XS, xb, e1, _surface(C, b, X(-1), _radius_of(TI, TF, e1)), EPS)
            var c2 = _feature_code(TI, XS, xb, e2, _surface(C, b, X(1), _radius_of(TI, TF, e2)), EPS)
            var o_sh = _ti(TI, H_ESH)
            var turn = c2 < c1 and _ti(TI, o_sh + e1) == _ti(TI, o_sh + e2)
            C[unsafe_offset=b + A] = c2 if turn else c1
            C[unsafe_offset=b + A + 1] = c1 if turn else c2
            C[unsafe_offset=b + A + 2] = X(1) if turn else X(0)
        else:
            if _ti(TI, _ti(TI, H_GTYPE) + Int(C[unsafe_offset=b])) == GEOM_PLANE:
                C[unsafe_offset=b + A] = X(INSIDE_CODE)
            else:
                var el = Int(C[unsafe_offset=b + 1])
                C[unsafe_offset=b + A] = _feature_code(
                    TI, XS, xb, el, _surface(C, b, X(1), _radius_of(TI, TF, el)), EPS
                )
        i += T
    barrier()
    # 2. each against all of its like
    i = tid
    while i < n:
        var b = W * i
        var fa = C[unsafe_offset=b + A]
        var fb = X(0)
        var turn = X(0)
        comptime if TWO:
            fb = C[unsafe_offset=b + A + 1]
            turn = C[unsafe_offset=b + A + 2]
        var ea = Int(C[unsafe_offset=b])
        var eb = Int(C[unsafe_offset=b + 1])
        var dist = C[unsafe_offset=b + 2]
        var on_line = X(-1e30)
        comptime if not TWO:
            var gt = _ti(TI, _ti(TI, H_GTYPE) + ea)
            if gt == GEOM_SPHERE or gt == GEOM_CAPSULE:
                on_line = LEAST - TF[unsafe_offset=FT0 + GS * ea + 3] - _radius_of(TI, TF, eb)
        var keep = True
        # (inside its triangle, or both of its triangles: nobody else's)
        var alone = fa >= X(INSIDE_CODE)
        comptime if TWO:
            alone = alone and fb >= X(INSIDE_CODE)
        var last = 0 if alone else n
        # the depth of the deepest of its like, then the first of those as deep
        # (`flex_dedup_tie`)
        var least = dist
        for look in range(2):
            if look == 1 and dist > least + TIE:
                keep = False
            if not keep:
                break
            for j in range(last):
                var c = W * j
                if C[unsafe_offset=c + A] != fa or j == i:
                    continue
                comptime if TWO:
                    if C[unsafe_offset=c + A + 1] != fb:
                        continue
                else:
                    if Int(C[unsafe_offset=c]) != ea:
                        continue
                var od = C[unsafe_offset=c + 2]
                if od > (least if look == 0 else least + TIE):
                    continue
                var oa = Int(C[unsafe_offset=c])
                var ob = Int(C[unsafe_offset=c + 1])
                var flip = X(1)
                comptime if TWO:
                    if (oa == ea and ob == eb) or (oa == eb and ob == ea):
                        continue
                    if C[unsafe_offset=c + A + 2] != turn:
                        flip = X(-1)
                else:
                    if ob == eb:
                        continue
                if not (od <= on_line and dist <= on_line):
                    var dot = X(0)
                    for r in range(3):
                        dot += C[unsafe_offset=b + 6 + r] * C[unsafe_offset=c + 6 + r]
                    if flip * dot <= X(0.99):
                        continue
                # at one place: along an edge
                var there = True
                for s in range(2 if TWO else 1):
                    var code = fa if s == 0 else fb
                    if code < X(EDGE_CODE) or code >= X(INSIDE_CODE):
                        continue
                    var rest = code - X(EDGE_CODE)
                    var va = Int(rest / X(1048576))
                    var vb = Int(rest - X(va) * X(1048576))
                    # which of its two sides this feature is, here and there
                    var here2 = (s == 0) == (turn != X(0)) if TWO else True
                    var that2 = here2 if flip > X(0) else not here2
                    var qh = _surface(C, b, X(1) if here2 else X(-1), _radius_of(TI, TF, eb if here2 else ea))
                    var qt = _surface(C, c, X(1) if that2 else X(-1), _radius_of(TI, TF, ob if that2 else oa))
                    var len2 = X(0)
                    var gap2 = X(0)
                    for r in range(3):
                        var l = XS[unsafe_offset=xb + 3 * va + r] - XS[unsafe_offset=xb + 3 * vb + r]
                        var g = qh[r] - qt[r]
                        len2 += l * l
                        gap2 += g * g
                    var tol = max(X(EPS) * sqrt(len2), LEAST)
                    if not (gap2 <= tol * tol):
                        there = False
                if not there:
                    continue
                if look == 0:
                    least = od
                    continue
                # of those as deep as the deepest: the elements in order, then the
                # position and the normal, then the first
                var cmp = 0
                comptime if TWO:
                    var t_h = turn != X(0)
                    var t_o = t_h if flip > X(0) else not t_h
                    if cmp == 0:
                        cmp = _elem_order(TI, ob if t_o else oa, eb if t_h else ea)
                    if cmp == 0:
                        cmp = _elem_order(TI, oa if t_o else ob, ea if t_h else eb)
                else:
                    if cmp == 0:
                        cmp = _elem_order(TI, ob, eb)
                if cmp == 0:
                    for r in range(6):
                        var d = C[unsafe_offset=c + 3 + r] * (flip if r > 2 else X(1)) - C[unsafe_offset=b + 3 + r]
                        comptime if TWO:
                            # normals from the first side
                            if r > 2 and turn != X(0):
                                d = -d
                        if cmp == 0 and d != X(0):
                            cmp = -1 if d < X(0) else 1
                if cmp < 0 or (cmp == 0 and j < i):
                    keep = False
                    break
        C[unsafe_offset=b + K] = X(1) if keep else X(0)
        i += T
    barrier()
    # 3. the new places
    var chunk = (n + T - 1) // T
    var lo = min(n, tid * chunk)
    var hi = min(n, lo + chunk)
    var c = 0
    for k in range(lo, hi):
        if C[unsafe_offset=W * k + K] != X(0):
            c += 1
    part[unsafe_offset=tid] = Int32(c)
    barrier()
    if tid == 0:
        var acc: Int32 = 0
        for k in range(T):
            var x = part[unsafe_offset=k]
            part[unsafe_offset=k] = acc
            acc += x
        part[unsafe_offset=T] = acc
    barrier()
    var at = Int(part[unsafe_offset=tid])
    for k in range(lo, hi):
        if C[unsafe_offset=W * k + K] != X(0):
            C[unsafe_offset=W * k + K] = X(at)
            at += 1
        else:
            C[unsafe_offset=W * k + K] = X(-1)
    barrier()
    # 4. moved, T at a time: a contact only goes down, so what a round writes
    # over was read in it or before it
    if Int(part[unsafe_offset=T]) == n:
        return
    var row = Array[X, W](fill=X(0))
    for m in range(chunk):
        var k = m * T + tid
        var to = -1
        if k < n:
            to = Int(C[unsafe_offset=W * k + K])
            if to >= 0:
                for r in range(W):
                    row[r] = C[unsafe_offset=W * k + r]
        barrier()
        if to >= 0:
            for r in range(W):
                C[unsafe_offset=W * to + r] = row[r]
        barrier()


@always_inline
def _scan_part(part: SHI, T: Int) -> Int32:
    """`part[0 .. T)` to its running sums, exclusive; the sum in `part[T]`."""
    var acc: Int32 = 0
    for k in range(T):
        var x = part[unsafe_offset=k]
        part[unsafe_offset=k] = acc
        acc += x
    part[unsafe_offset=T] = acc
    return acc


def g4k(TI: PI, TF: PX, ST: PX, X0: PX, GP: PX, XS: PX, CN: PI, OUT: PX, OI: PI, nsnap_: Int64, xsw_: Int64,
        maxc_: Int64, PW: PX):
    """World w's shell against the walk's geoms; its rest positions at its
    size (`params.rest_pos`)."""
    var w = block_idx.x
    var tid = thread_idx.x
    var n = _ti(TI, H_NV)
    var nt = _ti(TI, H_NT)
    var nq = _ti(TI, H_NQ)
    var ni = _ti(TI, H_NI)
    var o_el = _ti(TI, H_ELEM)
    var o_qa = _ti(TI, H_QADR)
    var snap = w % Int(nsnap_)
    var xb = w * Int(xsw_)
    var XE = xb + 3 * n
    var XU = XE + 6 * nt
    var maxc = Int(maxc_)
    var ob = w * maxc * REC
    var o_shm = _ti(TI, H_SHM)
    var o_vsh = _ti(TI, H_VSH)
    var o_esh = _ti(TI, H_ESH)
    var part = rebind[SHI](stack_allocation[TPB + 1, Int32, address_space=AddressSpace.shared]())
    var cof = rebind[SHI](stack_allocation[TPB + 1, Int32, address_space=AddressSpace.shared]())

    # 1. the vertices' positions (`ShellBody.state`), float64
    var ssz = PW[unsafe_offset=w * NPW + PW_SIZE]
    var i = tid
    while i < n:
        var qa = _ti(TI, o_qa + i)
        for r in range(3):
            var x0 = rest_pos(
                Float64(X0[unsafe_offset=3 * i + r]), TF[unsafe_offset=o_shm + NSHM * _ti(TI, o_vsh + i) + SH_CX + r], ssz
            )
            if qa < 0:
                XS[unsafe_offset=xb + 3 * i + r] = x0
            else:
                XS[unsafe_offset=xb + 3 * i + r] = x0 + ST[unsafe_offset=snap * nq + qa + r]
        i += TPB
    if tid < NFLAG:
        OI[unsafe_offset=w * NFLAG + tid] = 0
    barrier()
    # 2. the triangles' boxes (`elem_aabbs`)
    var e = tid
    while e < nt:
        var v0 = _ti(TI, o_el + 3 * e)
        var rt = TF[unsafe_offset=o_shm + NSHM * _ti(TI, o_esh + e) + SH_RAD]
        for j in range(3):
            var lo = XS[unsafe_offset=xb + 3 * v0 + j]
            var hi = lo
            for k in range(1, 3):
                var x = XS[unsafe_offset=xb + 3 * _ti(TI, o_el + 3 * e + k) + j]
                lo = lo if lo < x else x
                hi = hi if hi > x else x
            XS[unsafe_offset=XE + 6 * e + j] = X(0.5) * (hi + lo)
            XS[unsafe_offset=XE + 6 * e + 3 + j] = X(0.5) * (hi - lo) + rt
        e += TPB
    barrier()
    # 3. their union (`_shell_contacts`' `ulo`, `uhi`), one axis a thread
    if tid < 3:
        var j = tid
        var ulo = XS[unsafe_offset=XE + j] - XS[unsafe_offset=XE + 3 + j]
        var uhi = XS[unsafe_offset=XE + j] + XS[unsafe_offset=XE + 3 + j]
        for e2 in range(nt):
            var a = XS[unsafe_offset=XE + 6 * e2 + j] - XS[unsafe_offset=XE + 6 * e2 + 3 + j]
            var b = XS[unsafe_offset=XE + 6 * e2 + j] + XS[unsafe_offset=XE + 6 * e2 + 3 + j]
            ulo = ulo if ulo < a else a
            uhi = uhi if uhi > b else b
        XS[unsafe_offset=XU + j] = ulo
        XS[unsafe_offset=XU + 3 + j] = uhi
    barrier()
    # 4. the items that pass the walk's boxes: each thread lists those of a
    #    contiguous run of items, at the run's start in CN
    var chunk = (ni + TPB - 1) // TPB
    var lo_it = min(ni, tid * chunk)
    var hi_it = min(ni, lo_it + chunk)
    var cb = w * ni
    var mine = 0
    for it in range(lo_it, hi_it):
        if _item_near(TI, TF, GP, XS, OI, it, snap, xb, w):
            CN[unsafe_offset=cb + lo_it + mine] = Int32(it)
            mine += 1
    part[unsafe_offset=tid] = Int32(mine)
    barrier()
    if tid == 0:
        _ = _scan_part(part, TPB)
    barrier()
    # 5. a contiguous run of THOSE a thread: their contacts, counted; then
    #    the threads' offsets; then written, in the CPU's order. The last
    #    item's contacts are kept from the count, the others found again.
    var ns = Int(part[unsafe_offset=TPB])
    var run = (ns + TPB - 1) // TPB
    var lo_s = min(ns, tid * run)
    var hi_s = min(ns, lo_s + run)
    # where the run starts: thread `own`'s list, `at` in it
    var own = 0
    var step = TPB // 2
    while step > 0:
        if own + step < TPB and Int(part[unsafe_offset=own + step]) <= lo_s:
            own += step
        step //= 2
    var at = lo_s - Int(part[unsafe_offset=own])
    var own0 = own
    var at0 = at
    var some = lo_s < hi_s
    var con = Array[F, ITEM_MAX * CONTACT_REC](fill=F(0))
    var last = Item(0, 0, 0, 0, 0, F(0), F(0))
    var nlast = 0
    var tot = 0
    var base = 0
    for ps in range(2):
        if ps == 1:
            base = Int(cof[unsafe_offset=tid])
            if some and nlast > 0 and base + tot <= maxc:
                _item_write(TI, GP, XS, OUT, ob // REC + base + tot - nlast, last, xb, con, nlast)
        own = own0
        at = at0
        for s in range(lo_s, hi_s - ps):
            while at >= Int(part[unsafe_offset=own + 1]) - Int(part[unsafe_offset=own]):
                own += 1
                at = 0
            var q = _item_of(TI, TF, Int(CN[unsafe_offset=cb + min(ni, own * chunk) + at]), snap)
            at += 1
            var c = _item_contacts(TI, TF, GP, XS, q, xb, con)
            if ps == 0:
                tot += c
                last = q
                nlast = c
            else:
                if c > 0 and base + c <= maxc:
                    _item_write(TI, GP, XS, OUT, ob // REC + base, q, xb, con, c)
                base += c
        if ps == 0:
            cof[unsafe_offset=tid] = Int32(tot)
            barrier()
            if tid == 0:
                var acc = _scan_part(cof, TPB)
                OI[unsafe_offset=w * NFLAG] = acc
                OI[unsafe_offset=w * NFLAG + 4] = acc
                if Int(acc) > maxc:
                    OI[unsafe_offset=w * NFLAG + 1] = 1
            barrier()
    # 7. the triangles' shared contacts merged (not a world that overflowed:
    # its flag is set, and some of its contacts are not written)
    var total = Int(cof[unsafe_offset=TPB])
    barrier()
    if total > 1 and total <= maxc:
        _merge[False, REC, TPB](TI, TF, XS, xb, OUT.unsafe_offset(ob), total, part)
        barrier()
        if tid == 0:
            OI[unsafe_offset=w * NFLAG] = part[unsafe_offset=TPB]


@always_inline
def _key_less(va: Float32, ma: Int, ia: Int, vb: Float32, mb: Int, ib: Int) -> Bool:
    """`flex/selfcollide.mojo`'s `_key_less`."""
    if va < vb:
        return True
    if va > vb:
        return False
    if ma != mb:
        return ma < mb
    return ia < ib


@always_inline
def _pair_kept(TI: PI, XS: PX, XE: Int, axis: Int, a: Int, e: Int) -> Bool:
    """`sap_pairs`' tests of an active element `a` against the entering `e`:
    apart on one of the other two axes (the sweep), `filterBox`, a vertex
    body shared."""
    var ay = 1 if axis == 0 else 0
    var az = 1 if axis == 2 else 2
    var la = Array[X, 6](fill=X(0))
    var le = Array[X, 6](fill=X(0))
    for j in range(3):
        la[j] = XS[unsafe_offset=XE + 6 * a + j] - XS[unsafe_offset=XE + 6 * a + 3 + j]
        la[3 + j] = XS[unsafe_offset=XE + 6 * a + j] + XS[unsafe_offset=XE + 6 * a + 3 + j]
        le[j] = XS[unsafe_offset=XE + 6 * e + j] - XS[unsafe_offset=XE + 6 * e + 3 + j]
        le[3 + j] = XS[unsafe_offset=XE + 6 * e + j] + XS[unsafe_offset=XE + 6 * e + 3 + j]
    if la[ay] > le[3 + ay] or le[ay] > la[3 + ay] or la[az] > le[3 + az] or le[az] > la[3 + az]:
        return False
    if (
        la[3] < le[0] or le[3] < la[0]
        or la[4] < le[1] or le[4] < la[1]
        or la[5] < le[2] or le[5] < la[2]
    ):
        return False
    var o_el = _ti(TI, H_ELEM)
    var o_vb = _ti(TI, H_VBODY)
    var be0 = _ti(TI, o_vb + _ti(TI, o_el + 3 * e))
    var be1 = _ti(TI, o_vb + _ti(TI, o_el + 3 * e + 1))
    var be2 = _ti(TI, o_vb + _ti(TI, o_el + 3 * e + 2))
    for i1 in range(3):
        var b1 = _ti(TI, o_vb + _ti(TI, o_el + 3 * a + i1))
        if b1 >= 0 and (b1 == be0 or b1 == be1 or b1 == be2):
            return False
    var o_sh = _ti(TI, H_ESH)
    if _ti(TI, o_sh + a) == _ti(TI, o_sh + e):
        return _ti(TI, H_SELF) != 0
    return _ti(TI, H_PAIR) != 0


@always_inline
def _kept_sh[AS: AddressSpace](
    B: Pointer[X, MutAnyOrigin, address_space=AS], VB: Pointer[Int32, MutAnyOrigin, address_space=AS],
    SH: Pointer[Int32, MutAnyOrigin, address_space=AS], axis: Int, a: Int, e: Int, self_on: Bool, pair_on: Bool,
) -> Bool:
    """`_pair_kept` on the staged boxes, vertex bodies and shells (shared
    memory, or the block's global scratch)."""
    var ay = 1 if axis == 0 else 0
    var az = 1 if axis == 2 else 2
    var la = Array[X, 6](fill=X(0))
    var le = Array[X, 6](fill=X(0))
    for j in range(3):
        la[j] = B[unsafe_offset=6 * a + j] - B[unsafe_offset=6 * a + 3 + j]
        la[3 + j] = B[unsafe_offset=6 * a + j] + B[unsafe_offset=6 * a + 3 + j]
        le[j] = B[unsafe_offset=6 * e + j] - B[unsafe_offset=6 * e + 3 + j]
        le[3 + j] = B[unsafe_offset=6 * e + j] + B[unsafe_offset=6 * e + 3 + j]
    if la[ay] > le[3 + ay] or le[ay] > la[3 + ay] or la[az] > le[3 + az] or le[az] > la[3 + az]:
        return False
    if (
        la[3] < le[0] or le[3] < la[0]
        or la[4] < le[1] or le[4] < la[1]
        or la[5] < le[2] or le[5] < la[2]
    ):
        return False
    var be0 = Int(VB[unsafe_offset=3 * e])
    var be1 = Int(VB[unsafe_offset=3 * e + 1])
    var be2 = Int(VB[unsafe_offset=3 * e + 2])
    for i1 in range(3):
        var b1 = Int(VB[unsafe_offset=3 * a + i1])
        if b1 >= 0 and (b1 == be0 or b1 == be1 or b1 == be2):
            return False
    if SH[unsafe_offset=a] == SH[unsafe_offset=e]:
        return self_on
    return pair_on


@always_inline
def _elem12(TI: PI, XS: PX, xb: Int, e: Int, o: Array[X, 3]) -> Array[F, 12]:
    """An element's vertices, the first repeated in the fourth slot."""
    var o_el = _ti(TI, H_ELEM)
    var v = Array[F, 12](fill=F(0))
    for i in range(4):
        var a = _ti(TI, o_el + 3 * e + (i % 3))
        for k in range(3):
            v[3 * i + k] = F(XS[unsafe_offset=xb + 3 * a + k] - o[k])
    return v^


@always_inline
def _center(v: Array[F, 12]) -> Array[F, 3]:
    """`convex.mojo`'s `_aabb_center`."""
    var c = Array[F, 3](fill=F(0))
    for j in range(3):
        var lo = v[j]
        var hi = v[j]
        for i in range(1, 4):
            var x = v[3 * i + j]
            if x < lo:
                lo = x
            if x > hi:
                hi = x
        c[j] = F(0.5) * (hi + lo)
    return c^


@always_inline
def _origin(TI: PI, XS: PX, xb: Int, e1: Int) -> Array[X, 3]:
    """A pair's origin: element 1's first vertex (float32), 0 (float64)."""
    var o = Array[X, 3](fill=X(0))
    comptime if REL:
        var a = _ti(TI, _ti(TI, H_ELEM) + 3 * e1)
        for k in range(3):
            o[k] = XS[unsafe_offset=xb + 3 * a + k]
    return o^


@always_inline
def _g4s_world[AS: AddressSpace](
    w: Int, blk: Int,
    TI: PI, TF: PX, XS: PX, VAL: P32, RK: PI, PC: PI, PR: PI, WS: P, MESH: P, SR: P,
    SOUT: PX, SOI: PI, xsw_: Int64, maxp: Int, maxs: Int, GST: PX,
):
    """The shell against itself, world `w`, after `g4k` filled XS
    (positions, boxes, their union) for the same worlds. The scratch (VAL,
    RK, PC, PR, WS, SR, and GST when `AS` is not shared memory) is block
    `blk`'s."""
    var tid = thread_idx.x
    var n = _ti(TI, H_NV)
    var nt = _ti(TI, H_NT)
    var n2 = 2 * nt
    var xb = w * Int(xsw_)
    var XE = xb + 3 * n
    var XU = XE + 6 * nt
    var vb = blk * n2
    var pb = blk * maxp
    var part = rebind[SHI](stack_allocation[TPBS + 1, Int32, address_space=AddressSpace.shared]())
    if tid < NFLAG:
        SOI[unsafe_offset=w * NFLAG + tid] = 0
    var self_on = _ti(TI, H_SELF) != 0
    var pair_on = _ti(TI, H_PAIR) != 0
    if not self_on and not pair_on:
        return
    # 1. the sweep axis (`sap_axis`: the union's largest half size)
    var sz = Array[X, 3](fill=X(0))
    for j in range(3):
        sz[j] = X(0.5) * (XS[unsafe_offset=XU + 3 + j] - XS[unsafe_offset=XU + j])
    var axis = 0 if (sz[0] > sz[1] and sz[0] > sz[2]) else (1 if sz[1] > sz[2] else 2)
    # 2. the keys, float32 as MuJoCo sorts them
    var k = tid
    while k < n2:
        var e = k // 2
        var c = XS[unsafe_offset=XE + 6 * e + axis]
        var h = XS[unsafe_offset=XE + 6 * e + 3 + axis]
        VAL[unsafe_offset=vb + k] = Float32(c - h) if k % 2 == 0 else Float32(c + h)
        k += TPBS
    barrier()
    # 3. each entry's rank in the sorted sweep, and the sweep (RK, then PC)
    k = tid
    while k < n2:
        var vk = VAL[unsafe_offset=vb + k]
        var r = 0
        for a in range(n2):
            if _key_less(VAL[unsafe_offset=vb + a], a % 2, a, vk, k % 2, k):
                r += 1
        RK[unsafe_offset=vb + k] = Int32(r)
        PC[unsafe_offset=vb + r] = Int32(k)
        k += TPBS
    barrier()
    # 4. the pairs: entry q of the sweep, a start of element e, pairs with
    # every element whose start q2 is before q and whose end is after it, in
    # the order of q2. An element's interval spans at most L entries, so
    # q2 > q - L: each start walks the L entries before it, from shared memory.
    # staged in the launch's dynamic shared memory (`g4s_smem_bytes(nt)`),
    # or in the block's global scratch (as many bytes)
    comptime XA = Pointer[X, MutAnyOrigin, address_space=AS]
    comptime IA = Pointer[Int32, MutAnyOrigin, address_space=AS]
    var sbx: XA
    comptime if AS == AddressSpace.shared:
        sbx = rebind[XA](external_memory[X, address_space=AddressSpace.shared, alignment=8]())
    else:
        sbx = rebind[XA](GST.unsafe_offset(blk * (g4s_smem_bytes(nt) // size_of[X]())))
    var dyi = rebind[IA](sbx.unsafe_bitcast[Int32]())
    var spc = dyi.unsafe_offset(12 * nt)
    var srk = dyi.unsafe_offset(14 * nt)
    var svb = dyi.unsafe_offset(16 * nt)
    var scn = dyi.unsafe_offset(19 * nt)
    var ssh = dyi.unsafe_offset(20 * nt)
    var o_el4 = _ti(TI, H_ELEM)
    var o_vb4 = _ti(TI, H_VBODY)
    var o_sh4 = _ti(TI, H_ESH)
    k = tid
    while k < n2:
        spc[unsafe_offset=k] = PC[unsafe_offset=vb + k]
        srk[unsafe_offset=k] = RK[unsafe_offset=vb + k]
        k += TPBS
    k = tid
    var lmax = 0
    while k < nt:
        for j in range(6):
            sbx[unsafe_offset=6 * k + j] = XS[unsafe_offset=XE + 6 * k + j]
        for j in range(3):
            svb[unsafe_offset=3 * k + j] = Int32(_ti(TI, o_vb4 + _ti(TI, o_el4 + 3 * k + j)))
        ssh[unsafe_offset=k] = Int32(_ti(TI, o_sh4 + k))
        lmax = max(lmax, Int(RK[unsafe_offset=vb + 2 * k + 1]) - Int(RK[unsafe_offset=vb + 2 * k]))
        k += TPBS
    part[unsafe_offset=tid] = Int32(lmax)
    barrier()
    if tid == 0:
        var mx: Int32 = 0
        for t in range(TPBS):
            mx = max(mx, part[unsafe_offset=t])
        part[unsafe_offset=TPBS] = mx
    barrier()
    var L = Int(part[unsafe_offset=TPBS])
    k = tid
    while k < nt:
        var qe = Int(srk[unsafe_offset=2 * k])
        var c = 0
        for q2 in range(max(0, qe - L), qe):
            var k2 = Int(spc[unsafe_offset=q2])
            if k2 % 2 != 0 or Int(srk[unsafe_offset=k2 + 1]) < qe:
                continue
            if _kept_sh(sbx, svb, ssh, axis, k2 // 2, k, self_on, pair_on):
                c += 1
        scn[unsafe_offset=k] = Int32(c)
        k += TPBS
    barrier()
    if tid == 0:
        var acc: Int32 = 0
        for q in range(n2):
            var kq = Int(spc[unsafe_offset=q])
            if kq % 2 == 0:
                var c = scn[unsafe_offset=kq // 2]
                scn[unsafe_offset=kq // 2] = acc
                acc += c
        part[unsafe_offset=TPBS] = acc
        SOI[unsafe_offset=w * NFLAG + 2] = acc
        if Int(acc) > maxp:
            SOI[unsafe_offset=w * NFLAG + 1] = 1
    barrier()
    k = tid
    while k < nt:
        var qe = Int(srk[unsafe_offset=2 * k])
        var base = Int(scn[unsafe_offset=k])
        for q2 in range(max(0, qe - L), qe):
            var k2 = Int(spc[unsafe_offset=q2])
            if k2 % 2 != 0 or Int(srk[unsafe_offset=k2 + 1]) < qe:
                continue
            if _kept_sh(sbx, svb, ssh, axis, k2 // 2, k, self_on, pair_on):
                if base < maxp:
                    # two shells' pair: the lower shell's triangle first
                    # (`_shell_pair_contacts`: side A the higher's)
                    var ea = k2 // 2
                    var eb = k
                    if ssh[unsafe_offset=ea] > ssh[unsafe_offset=eb]:
                        ea = k
                        eb = k2 // 2
                    PR[unsafe_offset=2 * (pb + base)] = Int32(ea)
                    PR[unsafe_offset=2 * (pb + base) + 1] = Int32(eb)
                base += 1
        k += TPBS
    barrier()
    var npair = min(Int(part[unsafe_offset=TPBS]), maxp)
    # 5. each pair's contact (`world.mojo`'s `_elem_elem`, margin 0)
    var o_shm5 = _ti(TI, H_SHM)
    var tol = F(TF[unsafe_offset=FT_TOL])
    var iters = _ti(TI, H_CCDIT)
    var ws = tile[1, CCD_WS_SIZE](WS.unsafe_offset((blk * TPBS + tid) * CCD_WS_SIZE))
    var mv = tile[1, 3](MESH)
    var ma = tile[1](MESH.unsafe_offset(3))
    var me = tile[1](MESH.unsafe_offset(4))
    var p = tid
    while p < npair:
        var e1 = Int(PR[unsafe_offset=2 * (pb + p)])
        var e2 = Int(PR[unsafe_offset=2 * (pb + p) + 1])
        var o = _origin(TI, XS, xb, e1)
        var v1 = _elem12(TI, XS, xb, e1, o)
        var v2 = _elem12(TI, XS, xb, e2, o)
        # each triangle's own shell's radius (`FlexWorld._shell_pair_contacts`' r1, r2)
        var rad1 = F(TF[unsafe_offset=o_shm5 + NSHM * _ti(TI, o_sh4 + e1) + SH_RAD])
        var rad2 = F(TF[unsafe_offset=o_shm5 + NSHM * _ti(TI, o_sh4 + e2) + SH_RAD])
        var r = (pb + p) * 8
        p += TPBS
        var ta = Array[Array[F, 3], 3](fill=Array[F, 3](fill=F(0)))
        var tb = Array[Array[F, 3], 3](fill=Array[F, 3](fill=F(0)))
        for i in range(3):
            for j in range(3):
                ta[i][j] = v1[3 * i + j]
                tb[i][j] = v2[3 * i + j]
        var rec = Array[F, CONTACT_REC](fill=F(0))
        var hit = triangle_triangle_contact[GDT](F(0), ta, rad1, tb, rad2, rec)
        if hit >= 0:
            SR[unsafe_offset=r] = F(hit)
            for j in range(CONTACT_REC):
                SR[unsafe_offset=r + 1 + j] = rec[j]
            continue
        # a triangle without an area
        var c1 = _center(v1)
        var c2 = _center(v2)
        var el = Array[F, FLEX2_NPRISM](fill=F(0))
        for i in range(12):
            el[i] = v1[i]
            el[FLEX_NPRISM + i] = v2[i]
        el[12] = rad1
        el[FLEX_NPRISM + 12] = rad2
        var res = gjk_epa[GDT, NPRISM=FLEX2_NPRISM](
            GEOM_FLEXELEM,
            c1[0], c1[1], c1[2],
            F(0), F(0), F(0), F(1),
            F(0), F(0),
            F(0), F(0), F(0),
            mv, ma, me, 0, 0,
            GEOM_FLEXELEM,
            c2[0], c2[1], c2[2],
            F(0), F(0), F(0), F(1),
            F(0), F(0),
            F(0), F(0), F(0),
            0, 0,
            ws, 0,
            tol, iters, F(0),
            el,
            F(0),
        )
        SR[unsafe_offset=r] = F(1) if res[0] < F(0) else F(0)
        SR[unsafe_offset=r + 1] = res[0]
        SR[unsafe_offset=r + 2] = res[1]
        SR[unsafe_offset=r + 3] = res[2]
        SR[unsafe_offset=r + 4] = res[3]
        SR[unsafe_offset=r + 5] = res[4]
        SR[unsafe_offset=r + 6] = res[5]
        SR[unsafe_offset=r + 7] = res[6]
    barrier()
    # 6. the contacts, in the pairs' order
    var pchunk = (npair + TPBS - 1) // TPBS
    var lo_p = min(npair, tid * pchunk)
    var hi_p = min(npair, lo_p + pchunk)
    var hits = 0
    for q in range(lo_p, hi_p):
        if SR[unsafe_offset=(pb + q) * 8] != F(0):
            hits += 1
    part[unsafe_offset=tid] = Int32(hits)
    barrier()
    if tid == 0:
        var acc: Int32 = 0
        for t in range(TPBS):
            var x = part[unsafe_offset=t]
            part[unsafe_offset=t] = acc
            acc += x
        part[unsafe_offset=TPBS] = acc
        SOI[unsafe_offset=w * NFLAG] = acc
        SOI[unsafe_offset=w * NFLAG + 4] = acc
        if Int(acc) > maxs:
            SOI[unsafe_offset=w * NFLAG + 3] = 1
    barrier()
    var cidx = Int(part[unsafe_offset=tid])
    var o_el = _ti(TI, H_ELEM)
    for q in range(lo_p, hi_p):
        var r = (pb + q) * 8
        if SR[unsafe_offset=r] == F(0):
            continue
        if cidx < maxs:
            var e1 = Int(PR[unsafe_offset=2 * (pb + q)])
            var e2 = Int(PR[unsafe_offset=2 * (pb + q) + 1])
            var o = _origin(TI, XS, xb, e1)
            var pp = Array[F, 3](fill=F(0))
            for j in range(3):
                pp[j] = SR[unsafe_offset=r + 2 + j]
            var b = (w * maxs + cidx) * REC2
            SOUT[unsafe_offset=b] = X(e1)
            SOUT[unsafe_offset=b + 1] = X(e2)
            SOUT[unsafe_offset=b + 2] = X(SR[unsafe_offset=r + 1])
            for j in range(3):
                SOUT[unsafe_offset=b + 3 + j] = X(pp[j]) + o[j]
                SOUT[unsafe_offset=b + 6 + j] = X(SR[unsafe_offset=r + 5 + j])
            for side in range(2):
                var et = e2 if side == 0 else e1
                var tv = Array[Array[F, 3], 3](fill=Array[F, 3](fill=F(0)))
                for i in range(3):
                    var v = _ti(TI, o_el + 3 * et + i)
                    for kk in range(3):
                        tv[i][kk] = F(XS[unsafe_offset=xb + 3 * v + kk] - o[kk])
                var wt = tri_weights[GDT](pp, tv[0], tv[1], tv[2])
                var bad = False
                for i in range(3):
                    if not (wt[i] == wt[i]) or abs(Float64(wt[i])) > 1e300:
                        bad = True
                for i in range(3):
                    SOUT[unsafe_offset=b + 9 + 3 * side + i] = X(1.0 / 3.0) if bad else X(wt[i])
        cidx += 1
    # 7. the triangles' shared contacts merged
    var total = Int(part[unsafe_offset=TPBS])
    barrier()
    if total > 1 and total <= maxs:
        _merge[True, REC2, TPBS](TI, TF, XS, xb, SOUT.unsafe_offset(w * maxs * REC2), total, part)
        barrier()
        if tid == 0:
            SOI[unsafe_offset=w * NFLAG] = part[unsafe_offset=TPBS]


def g4s[AS: AddressSpace](
    TI: PI, TF: PX, XS: PX, VAL: P32, RK: PI, PC: PI, PR: PI, WS: P, MESH: P, SR: P,
    SOUT: PX, SOI: PI, xsw_: Int64, maxp_: Int64, maxs_: Int64, GST: PX,
):
    """One block per world (launched with `g4s_smem_bytes(nt)` of dynamic
    shared memory when `AS` is shared memory, else with GST as large by
    world)."""
    _g4s_world[AS](block_idx.x, block_idx.x, TI, TF, XS, VAL, RK, PC, PR, WS, MESH, SR, SOUT, SOI, xsw_, Int(maxp_),
                   Int(maxs_), GST)


def g4s_pool[AS: AddressSpace](
    TI: PI, TF: PX, XS: PX, VAL: P32, RK: PI, PC: PI, PR: PI, WS: P, MESH: P, SR: P,
    SOUT: PX, SOI: PI, xsw_: Int64, CNT: PI, nw_: Int64, maxp_: Int64, maxs_: Int64, GST: PX,
):
    """A fixed number of blocks; each takes worlds from the counter CNT
    (cleared before the launch) until none is left. Scratch by block.
    `AS` shared memory: launched with `g4s_smem_bytes(nt)` of dynamic shared
    memory (GST unread); else the staging is GST's, as large by block."""
    var cur = rebind[SHI](stack_allocation[1, Int32, address_space=AddressSpace.shared]())
    var nw = Int(nw_)
    while True:
        if thread_idx.x == 0:
            cur[unsafe_offset=0] = Atomic[Int32].fetch_add(CNT, Int32(1))
        barrier()
        var w = Int(cur[unsafe_offset=0])
        barrier()
        if w >= nw:
            return
        _g4s_world[AS](w, block_idx.x, TI, TF, XS, VAL, RK, PC, PR, WS, MESH, SR, SOUT, SOI, xsw_, Int(maxp_), Int(maxs_),
                       GST)
        barrier()
