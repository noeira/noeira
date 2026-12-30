"""Contact detection from a fixed list of geom pairs, one warp a world (NVIDIA).

For a model whose colliding geoms are planes, spheres, capsules and boxes that
do not meet one another, which pairs CAN collide is a property of the model: the body filter, the
`<exclude>` table and the contype/conaffinity masks read no pose. The sweep
kernel (`broadphase_sap._detect_contacts_sap_block_kernel`) finds that out
again every step, on one thread: world AABBs, a sort along x, the sweep, the
filters, a second sort by kind. On the mjlab G1 at 4,096 worlds that listing
is 301 us of a launch for 34 colliding geoms, and the narrow phase after it
39 us.

Here the list is made once on the host (`WarpPairs`) and the kernel does the
rest across the 32 lanes of one warp:

  0. the geoms' world poses, into shared memory;
  1. every pair of the list against its bound, a pair a lane: the bounding
     spheres within the pair's cutoff, or the sphere against the plane. The
     survivors are the candidates, as one bit a pair;
  2. the candidates 32 at a time: the narrow phase into a window of the
     staging slab (`Data.coll_stage`, as the sweep kernel does), then the
     records copied to `Data.contacts` at the prefix of the counts.

ONE RULE. Which pairs are listed, the cutoff, the bounds, the contact
parameters and every word of a record are `broadphase_sap`'s own functions
(`_plane_pair_static`, `_sap_pair_listable`, `_plane_gate_frame`,
`_pair_margins`, `_bounding_spheres_apart`, `_mix_geom_pair`,
`_plane_emit_*`, `_plane_box_contacts`, `_sphere_capsule_point`,
`_sphere_box_point`, `_pair_emit_point`, `_capsule_capsule_contacts`,
`_capsule_box_contacts`, `_fill_pair_solparams`): this file holds no copy of a
filter or of an emission.

BOXES ARE ANOTHER KERNEL. A box on a plane, and a sphere or a capsule on a
box, are in the kernel built with `BOXES=True`, which `detect_contacts_pairs_
warp` launches for a list that has a box (`WarpPairs.boxes`). A model without
one runs the kernel it always did.

THE ORDER IS MuJoCo'S, NOT THE SWEEP KERNEL'S. The list is sorted by body
pair, then by the geom pair as a contact stores it (the lower type first),
which is MuJoCo 4.0.1's order: `mj_broadphase` sorts the body pairs and
`pairCompare` the pairs of one body pair (`engine_collision_driver.c`).
Checked on the runtime, this model, 400 random poses: 7,665 contacts, 2,139
of them following a record of the same two bodies and another geom pair,
none out of that order. The sweep kernel sorts by body pair and leaves the
geom pairs of one body pair in the order its sweep met them, which depends
on the pose (`contact_order.mojo`, THE SECONDARY KEY). So the two kernels
write the same records, and the same sequence of body pairs; inside a body
pair the records may be permuted. The contacts past `max_contacts` are
dropped in this order, where the sweep kernel drops them in its emission
order: an overflowing world keeps another subset.

Who may call it: a solver that does not depend on the order within a body
pair more than MuJoCo's does. `EulerIntegrator` calls it on the one-warp
Newton route only.

THE LIST IS A CACHE OF THE MODEL. `WarpPairs.ready` hashes what the list was
made from (each geom's type, body and masks, each body's weld root, parent
and dof count, the excludes) on every call and rebuilds on a change. What a
record holds beside that (sizes, margins, friction, solref) is read from the
model by the kernel, every step.

Outside the class (`ready` returns False): a listed pair with a geom that is
not a plane, a sphere, a capsule or a box; a listed pair of two boxes; a
`<contact><pair>`; speculative contacts.

THE OTHER GEOMS: THE LIST FEEDS THE FLAT NARROW PHASE. A model with meshes,
cylinders, ellipsoids or boxes that meet has a list too (`WarpPairs.listed`),
and `detect_contacts_pairs_flat` runs it: `_pairs_flat_kernel`, one warp a
world, tests the listed pairs' world boxes 32 at a time and queues the
survivors in `Data.coll_flat`, where the sweep kernel queued its own; the
narrow phase, the output and the fallback after it are `broadphase_sap`'s
(`launch_flat_tail`). The narrow phase applies every reject of its own, so the
boxes only have to bound: a survivor that cannot touch costs time and writes
nothing. The records are the sweep's, in the order above.

It is the sweep kernel's listing that this replaces, not its result: on
so101_tower at 4,096 worlds (RTX 5090) that kernel took 323 us of a launch, for
67 us of work a world, because the 13.8 KB of shared memory of its blocks lets
nine of them on an SM where 24 have to fit.
"""

from std.atomic import Atomic
from std.sys.intrinsics import llvm_intrinsic
from std.bit import pop_count, count_trailing_zeros
from std.collections import Array
from max.gpu import thread_idx, block_idx, WARP_SIZE
from max.gpu.host import DeviceContext
from max.gpu.memory import AddressSpace
from max.gpu.primitives import warp
from layout import TileTensor, TensorLayout
from noeira.core.tiles import Tile, shared_tile
from noeira.nn.core.tensor import TensorImpl

from ..constants import (
    GEOM_PLANE,
    GEOM_SPHERE,
    GEOM_CAPSULE,
    GEOM_BOX,
    GEOM_HFIELD,
    GEOM_MESH,
    mj_geom_type_rank,
)
from ..fields import (
    Model,
    Dims,
    DimsLike,
    may_exist,
    Scratch,
    cap,
    DYN1,
    DYN2,
    rl1,
    rl2,
)
from ..gpu.constants import (
    MODEL_BODY_SIZE,
    MODEL_GEOM_SIZE,
    MODEL_META_SIZE,
    MODEL_PAIR_SIZE,
    METADATA_SIZE,
    MODEL_META_IDX_NEXCLUDE,
    MODEL_META_IDX_NPAIR,
    MODEL_META_IDX_SPECULATIVE,
    BODY_IDX_PARENT,
    BODY_IDX_WELDID,
    BODY_IDX_DOFNUM,
    META_IDX_NUM_CONTACTS,
    CONTACT_SIZE,
    GEOM_IDX_TYPE,
    GEOM_IDX_BODY,
    GEOM_IDX_RADIUS,
    GEOM_IDX_RBOUND,
    GEOM_IDX_HALF_LENGTH,
    GEOM_IDX_HALF_X,
    GEOM_IDX_HALF_Y,
    GEOM_IDX_HALF_Z,
    GEOM_IDX_CONTYPE,
    GEOM_IDX_CONAFFINITY,
    GEOM_IDX_MARGIN,
    GEOM_IDX_GAP,
    GEOM_IDX_MESH_ID,
    MODEL_MESH_META_SIZE,
    MESH_META_IDX_VERTADR,
    MESH_META_IDX_VERTNUM,
)
from ..fields import Data
from ..dynamics.warp_chol import wsync, sh
from ..kinematics.quat_math import quat_rotate
from .ccd_workspace import (
    COLL_STAGE_SLOTS, COLL_NCAND_CAP, COLL_FLAT_NARROW, COLL_BLOCK_KERNEL,
    COLL_FLAT_NB, COLL_FLAT_NQ, COLL_LIST_MAX_GEOM, coll_flat_words,
    CF_NCAND, CF_OVERFLOW, CF_FULL, CF_NHOT, CF_NCOLD, CF_CAND, CF_COST,
    CF_ROW, CF_G_HDR,
)
from .plane_frame import plane_world_normal
from .contact_detection import (
    exclude_signatures,
    _fill_pair_solparams,
    _capsule_capsule_contacts,
    _capsule_box_contacts,
    _plane_box_contacts,
    _geom_world_pos,
)
from .broadphase_sap import (
    _PLANE_PAIR_REJECTED,
    _plane_pair_static,
    _sap_pair_listable,
    _plane_gate_frame,
    _pair_margins,
    _bounding_spheres_apart,
    _mix_geom_pair,
    _plane_emit_sphere,
    _plane_emit_capsule,
    _sphere_capsule_point,
    _sphere_box_point,
    _pair_emit_point,
    _geom_sweep_box,
    _widened_box,
    _aabb_half_extents,
    _flat_class,
    _flat_queue,
    _flat_cost_slot,
    _flat_counter,
    launch_flat_tail,
    SAP_THRESHOLD,
)

# A row of the list: the canonical pair (`gi`'s type rank first, a plane
# always `gi`) and the two types. Row 0 is the header: `[pairs listed]`.
comptime WP_ROW: Int = 4
# Records a candidate can write: a box on a plane (its corners). Two for a
# capsule on a plane, two parallel capsules, a capsule on a box.
comptime WP_MAXC: Int = 4
# Word of an env's `coll_stage` row, past the 32 windows, where lane 0 leaves
# the number of candidates of the last call (for a test or a bench to read).
comptime WP_STAGE_NCAND: Int = WARP_SIZE * WP_MAXC * CONTACT_SIZE
# And after it, with `KEEP_PAIR`, the list's pair each contact came from: a
# record names its bodies and not its geoms, which the backward pass needs
# (`adjoint/euler_warp.mojo`).
comptime WP_STAGE_PAIR: Int = WP_STAGE_NCAND + 1

# The switch of the route, for an A/B on one binary's sources: False sends
# every model back to the sweep kernel.
comptime WARP_PAIRS_LIVE: Bool = True

comptime _WP_NOT_BUILT: Int = 0
comptime _WP_READY: Int = 1
comptime _WP_OUTSIDE: Int = -1
# listed, with geoms or pairs the one-warp kernel does not run
comptime _WP_FLAT_ONLY: Int = 2

# The list as `_pairs_flat_kernel` reads it (`WarpPairs.flat`): the number of
# pairs, the number of geoms in them; from `WF_PAIRS`, four words a pair: the
# two geoms, their places in the geom list packed as `la * 256 + lb`, and
# `(type of a + 1) * 8 + class` (type -1: a plane); then the geom list, then
# six words a listed geom, a mesh's box in its own frame (centre, half sizes):
# MuJoCo's `geom_aabb`. The sweep bounds a mesh by its sphere, which a long
# thin part (an arm's link) fills badly, and each pair it lets through is a
# GJK that finds nothing.
comptime WF_PAIRS: Int = 4


def wf_words(ngeom: Int) -> Int:
    """The length of `WarpPairs.flat`."""
    return WF_PAIRS + 4 * warp_pair_cap(ngeom) + 7 * (ngeom if ngeom > 0 else 1)


def warp_pair_cap(ngeom: Int) -> Int:
    """The most pairs `ngeom` geoms can list (the table's capacity)."""
    var n = ngeom * (ngeom - 1) // 2
    return n if n > 0 else 1


struct WarpPairs[DTYPE: DType](Movable):
    """The list of the pairs of a model that can collide, in MuJoCo's order,
    on the host and on the device."""

    # `[warp_pair_cap(ngeom) + 1, WP_ROW]`
    var rows: TensorImpl[Self.DTYPE]
    var n: Int
    var flat: TensorImpl[Self.DTYPE]  # `[wf_words(ngeom)]`
    var boxes: Bool  # a listed pair has a box: the kernel built for them
    var state: Int
    var stamp: Int

    def __init__(out self):
        self.rows = TensorImpl[Self.DTYPE]()
        self.flat = TensorImpl[Self.DTYPE]()
        self.n = 0
        self.boxes = False
        self.state = _WP_NOT_BUILT
        self.stamp = 0

    def ready[
        D: DimsLike
    ](
        mut self, dims: D, mut m: Model[Self.DTYPE, D], ctx: DeviceContext[]
    ) raises -> Bool:
        """Is the list on the device and current for `m`? Builds it on the
        first call and whenever the model's structure has changed. False:
        the model is outside the class (see the module docstring)."""
        var st = _structure_stamp[Self.DTYPE, D](dims, m)
        if self.state == _WP_NOT_BUILT or st != self.stamp:
            self._build[D](dims, m)
            self.stamp = st
            self.rows.upload(ctx)
            self.flat.upload(ctx)
        return self.state == _WP_READY

    def listed(self) -> Bool:
        """After `ready`: is there a list for `detect_contacts_pairs_flat`?
        True of more models than `ready`: any geom but a height field."""
        return self.state == _WP_READY or self.state == _WP_FLAT_ONLY

    def _build[D: DimsLike](mut self, dims: D, mut m: Model[Self.DTYPE, D]) raises:
        comptime DT = Self.DTYPE
        var ngeom = dims.get_ngeom()
        var nbody = dims.get_nbody()
        self.rows = TensorImpl[DT].alloc((warp_pair_cap(ngeom) + 1) * WP_ROW)
        self.flat = TensorImpl[DT].alloc(wf_words(ngeom))
        self.n = 0
        self.boxes = False
        self.state = _WP_OUTSIDE
        var boxes = False
        var flat_only = False
        if (
            dims.get_npair() > 0
            or m.meta.data[MODEL_META_IDX_NPAIR] != Scalar[DT](0)
            or m.meta.data[MODEL_META_IDX_SPECULATIVE] != Scalar[DT](0)
        ):
            return
        var geoms_v = m.geoms.tt_dyn["cpu", DYN2](rl2(ngeom, MODEL_GEOM_SIZE))
        var bodies_v = m.bodies.tt_dyn["cpu", DYN2](rl2(nbody, MODEL_BODY_SIZE))
        var mmeta_v = m.meta.tt_dyn["cpu", DYN1](rl1(MODEL_META_SIZE))
        var excludes_v = m.excludes.tt_dyn["cpu", DYN2](
            rl2(dims.get_nexclude(), 2)
        )
        var pairs_v = m.pairs.tt_dyn["cpu", DYN2](
            rl2(dims.get_npair(), MODEL_PAIR_SIZE)
        )
        comptime EX_CAP = cap[D.NEXCLUDE]() if may_exist[D.NEXCLUDE]() else 1
        var ex_sig = Scratch[Int, EX_CAP](
            dims.get_nexclude() if dims.get_nexclude() > 0 else 1, fill=0
        )
        var n_sig = exclude_signatures[DT, EX_CAP](
            nbody, dims.get_nexclude(), mmeta_v, excludes_v, ex_sig
        )
        var g_type = List[Int]()
        var g_body = List[Int]()
        var g_ct = List[Int]()
        var g_ca = List[Int]()
        for g in range(ngeom):
            g_type.append(Int(m.geoms.data[g * MODEL_GEOM_SIZE + GEOM_IDX_TYPE]))
            g_body.append(Int(m.geoms.data[g * MODEL_GEOM_SIZE + GEOM_IDX_BODY]))
            g_ct.append(Int(m.geoms.data[g * MODEL_GEOM_SIZE + GEOM_IDX_CONTYPE]))
            g_ca.append(
                Int(m.geoms.data[g * MODEL_GEOM_SIZE + GEOM_IDX_CONAFFINITY])
            )

        var p_gi = List[Int]()
        var p_gj = List[Int]()
        # the planes' pairs, as the sweep kernel's plane phase lists them
        for gi in range(ngeom):
            if g_type[gi] != GEOM_PLANE:
                continue
            for gj in range(ngeom):
                var ip = _plane_pair_static[DT, D, EX_CAP](
                    gi, gj, g_body[gi], g_ct[gi], g_ca[gi], dims, nbody,
                    ex_sig, n_sig, geoms_v, bodies_v, mmeta_v, excludes_v,
                    pairs_v,
                )
                if ip == _PLANE_PAIR_REJECTED:
                    continue
                if g_type[gj] == GEOM_HFIELD:
                    return
                if not _wp_listed(g_type[gj]):
                    flat_only = True
                boxes = boxes or g_type[gj] == GEOM_BOX
                p_gi.append(gi)
                p_gj.append(gj)
        # the other pairs, as its sweep keeps them
        for si in range(ngeom):
            if g_type[si] == GEOM_PLANE:
                continue
            for sj in range(si + 1, ngeom):
                if g_type[sj] == GEOM_PLANE:
                    continue
                if not _sap_pair_listable[DT, D, EX_CAP](
                    si, sj, g_type[si], g_type[sj], g_body[si], g_body[sj],
                    g_ct[si], g_ca[si], g_ct[sj], g_ca[sj], dims, pairs_v,
                    mmeta_v, bodies_v, excludes_v, ex_sig, n_sig, nbody,
                ):
                    continue
                if (
                    not _wp_listed(g_type[si]) or not _wp_listed(g_type[sj])
                    or (g_type[si] == GEOM_BOX and g_type[sj] == GEOM_BOX)
                ):
                    flat_only = True
                if g_type[si] == GEOM_HFIELD or g_type[sj] == GEOM_HFIELD:
                    return
                boxes = boxes or g_type[si] == GEOM_BOX or g_type[sj] == GEOM_BOX
                # canonical, as `_sap_pair_narrow`: the lower type rank first
                if mj_geom_type_rank(g_type[si]) > mj_geom_type_rank(g_type[sj]):
                    p_gi.append(sj)
                    p_gj.append(si)
                else:
                    p_gi.append(si)
                    p_gj.append(sj)

        # MuJoCo's order: the body pair (the world is 0), then the geom pair
        var np = len(p_gi)
        var order = List[Int]()
        var key = List[Int]()
        for p in range(np):
            var ba = g_body[p_gi[p]]
            var bb = g_body[p_gj[p]]
            var lo = ba if ba < bb else bb
            var hi = bb if ba < bb else ba
            key.append(((lo * (nbody + 1) + hi) * ngeom + p_gi[p]) * ngeom + p_gj[p])
            order.append(p)
        for i in range(1, np):
            var o = order[i]
            var j = i - 1
            while j >= 0 and key[order[j]] > key[o]:
                order[j + 1] = order[j]
                j -= 1
            order[j + 1] = o
        self.rows.data[0] = Scalar[DT](np)
        for k in range(np):
            var p = order[k]
            var base = (k + 1) * WP_ROW
            self.rows.data[base + 0] = Scalar[DT](p_gi[p])
            self.rows.data[base + 1] = Scalar[DT](p_gj[p])
            self.rows.data[base + 2] = Scalar[DT](g_type[p_gi[p]])
            self.rows.data[base + 3] = Scalar[DT](g_type[p_gj[p]])
        self.n = np
        self.boxes = boxes
        self.state = _WP_FLAT_ONLY if flat_only else _WP_READY

        # the same list for `_pairs_flat_kernel`, with the geoms it names
        var place = List[Int](length=ngeom, fill=-1)
        var ng = 0
        var gl = WF_PAIRS + 4 * warp_pair_cap(ngeom)
        for k in range(np):
            var a = p_gi[order[k]]
            var b = p_gj[order[k]]
            for side in range(2):
                var g = a if side == 0 else b
                if place[g] < 0:
                    place[g] = ng
                    self.flat.data[gl + ng] = Scalar[DT](g)
                    if g_type[g] == GEOM_MESH:
                        _mesh_local_box[DT, D](
                            m, g, self.flat, gl + ngeom + 6 * ng
                        )
                    ng += 1
            var ta = -1 if g_type[a] == GEOM_PLANE else g_type[a]
            var o = WF_PAIRS + 4 * k
            self.flat.data[o + 0] = Scalar[DT](a)
            self.flat.data[o + 1] = Scalar[DT](b)
            self.flat.data[o + 2] = Scalar[DT](place[a] * 256 + place[b])
            self.flat.data[o + 3] = Scalar[DT](
                (ta + 1) * 8 + _flat_class(ta, g_type[b])
            )
        self.flat.data[0] = Scalar[DT](np)
        self.flat.data[1] = Scalar[DT](ng)


def _mesh_local_box[
    DTYPE: DType, D: DimsLike
](
    m: Model[DTYPE, D], g: Int, mut out_t: TensorImpl[DTYPE], at: Int
) raises:
    """The box of mesh geom `g`'s hull in the geom's frame, into the six words
    at `at`: centre, then half sizes."""
    var mid = Int(m.geoms.data[g * MODEL_GEOM_SIZE + GEOM_IDX_MESH_ID])
    if mid < 0:
        raise Error("warp_pairs: mesh geom " + String(g) + " has no mesh")
    var va = Int(m.mesh_meta.data[mid * MODEL_MESH_META_SIZE + MESH_META_IDX_VERTADR])
    var vn = Int(m.mesh_meta.data[mid * MODEL_MESH_META_SIZE + MESH_META_IDX_VERTNUM])
    for k in range(3):
        var lo = Scalar[DTYPE](0)
        var hi = Scalar[DTYPE](0)
        for v in range(vn):
            var x = m.mesh_verts.data[(va + v) * 3 + k]
            lo = x if v == 0 or x < lo else lo
            hi = x if v == 0 or x > hi else hi
        out_t.data[at + k] = (lo + hi) / 2
        out_t.data[at + 3 + k] = (hi - lo) / 2


def _wp_listed(type: Int) -> Bool:
    """Can a geom of this type be in the list, with a plane or with another?"""
    return type == GEOM_SPHERE or type == GEOM_CAPSULE or type == GEOM_BOX


def _structure_stamp[
    DTYPE: DType, D: DimsLike
](dims: D, m: Model[DTYPE, D]) -> Int:
    """A hash of everything `WarpPairs._build` reads."""
    var h = 1469598103
    var ngeom = dims.get_ngeom()
    var nbody = dims.get_nbody()
    for g in range(ngeom):
        var o = g * MODEL_GEOM_SIZE
        h = h * 1000003 + Int(m.geoms.data[o + GEOM_IDX_TYPE])
        h = h * 1000003 + Int(m.geoms.data[o + GEOM_IDX_BODY])
        h = h * 1000003 + Int(m.geoms.data[o + GEOM_IDX_CONTYPE])
        h = h * 1000003 + Int(m.geoms.data[o + GEOM_IDX_CONAFFINITY])
        h = h * 1000003 + Int(m.geoms.data[o + GEOM_IDX_MESH_ID])
    for b in range(nbody):
        var o = b * MODEL_BODY_SIZE
        h = h * 1000003 + Int(m.bodies.data[o + BODY_IDX_WELDID])
        h = h * 1000003 + Int(m.bodies.data[o + BODY_IDX_PARENT])
        h = h * 1000003 + Int(m.bodies.data[o + BODY_IDX_DOFNUM])
    var nex = Int(m.meta.data[MODEL_META_IDX_NEXCLUDE])
    if nex > dims.get_nexclude():
        nex = dims.get_nexclude()
    h = h * 1000003 + nex
    for e in range(nex):
        h = h * 1000003 + Int(m.excludes.data[e * 2 + 0])
        h = h * 1000003 + Int(m.excludes.data[e * 2 + 1])
    h = h * 1000003 + Int(m.meta.data[MODEL_META_IDX_NPAIR])
    h = h * 1000003 + Int(m.meta.data[MODEL_META_IDX_SPECULATIVE])
    return h


@always_inline
def _wp_pair[
    DTYPE: DType,
    D: DimsLike,
    EMIT: Bool,
    BOXES: Bool,
    L_GEOMS: TensorLayout,
    L_PAIRS: TensorLayout,
    L_TABLE: TensorLayout,
    L_STAGE: TensorLayout,
    L_GP: TensorLayout,
](
    env: Int,
    p: Int,
    w0: Int,
    dims: D,
    geoms: TileTensor[DTYPE, L_GEOMS, MutAnyOrigin],
    pairs: TileTensor[DTYPE, L_PAIRS, MutAnyOrigin],
    table: TileTensor[DTYPE, L_TABLE, MutAnyOrigin],
    stage: TileTensor[DTYPE, L_STAGE, MutAnyOrigin],
    gp_sh: TileTensor[DTYPE, L_GP, MutAnyOrigin, address_space=AddressSpace.shared],
) -> Int:
    """Pair `p` of the list. `EMIT=False`: 1 if its bound lets it touch, else
    0. `EMIT=True`: its narrow phase, into the staging records `w0 ..
    w0 + WP_MAXC` of the env; the number written. Both read the bound from
    the same lines."""
    var gi = Int(rebind[Scalar[DTYPE]](table[p + 1, 0]))
    var gj = Int(rebind[Scalar[DTYPE]](table[p + 1, 1]))
    var gi_type = Int(rebind[Scalar[DTYPE]](table[p + 1, 2]))
    var gj_type = Int(rebind[Scalar[DTYPE]](table[p + 1, 3]))
    var pi_x = sh(gp_sh, gi * 7 + 0)
    var pi_y = sh(gp_sh, gi * 7 + 1)
    var pi_z = sh(gp_sh, gi * 7 + 2)
    var qi_x = sh(gp_sh, gi * 7 + 3)
    var qi_y = sh(gp_sh, gi * 7 + 4)
    var qi_z = sh(gp_sh, gi * 7 + 5)
    var qi_w = sh(gp_sh, gi * 7 + 6)
    var pj_x = sh(gp_sh, gj * 7 + 0)
    var pj_y = sh(gp_sh, gj * 7 + 1)
    var pj_z = sh(gp_sh, gj * 7 + 2)
    var qj_x = sh(gp_sh, gj * 7 + 3)
    var qj_y = sh(gp_sh, gj * 7 + 4)
    var qj_z = sh(gp_sh, gj * 7 + 5)
    var qj_w = sh(gp_sh, gj * 7 + 6)
    var wend = w0 + WP_MAXC
    if gi_type == GEOM_PLANE:
        var g8 = _plane_gate_frame[DTYPE](
            gi, gj, -1,
            pi_x, pi_y, pi_z, qi_x, qi_y, qi_z, qi_w,
            pj_x, pj_y, pj_z, qj_x, qj_y, qj_z, qj_w,
            geoms, pairs,
        )
        comptime if not EMIT:
            return 1 if g8.ok else 0
        else:
            if not g8.ok:
                return 0
            var mx = _mix_geom_pair[DTYPE](gi, gj, -1, geoms, pairs)
            var pn = plane_world_normal[DTYPE](qi_x, qi_y, qi_z, qi_w)
            var rj = rebind[Scalar[DTYPE]](geoms[gj, GEOM_IDX_RADIUS])
            var hlj = rebind[Scalar[DTYPE]](geoms[gj, GEOM_IDX_HALF_LENGTH])
            var num = w0
            # the pair's tangent hint: absent unless `gj` is a capsule
            var t1_x: Scalar[DTYPE] = 0
            var t1_y: Scalar[DTYPE] = 0
            var t1_z: Scalar[DTYPE] = 0
            if gj_type == GEOM_SPHERE:
                _plane_emit_sphere[DTYPE](
                    env, g8.gj_body, g8.pj_x, g8.pj_y, g8.pj_z, rj,
                    Scalar[DTYPE](0), g8.cm, g8.cim,
                    mx[1], mx[2], mx[3], Int(mx[0]),
                    pi_x, pi_y, pi_z, qi_x, qi_y, qi_z, qi_w, pn,
                    wend, stage, num,
                )
            elif gj_type == GEOM_BOX:
                comptime if BOXES:
                    _plane_box_contacts[DTYPE](
                        env, g8.gj_body, g8.pj_x, g8.pj_y, g8.pj_z,
                        g8.qj_x, g8.qj_y, g8.qj_z, g8.qj_w,
                        rebind[Scalar[DTYPE]](geoms[gj, GEOM_IDX_HALF_X]),
                        rebind[Scalar[DTYPE]](geoms[gj, GEOM_IDX_HALF_Y]),
                        rebind[Scalar[DTYPE]](geoms[gj, GEOM_IDX_HALF_Z]),
                        Scalar[DTYPE](0),
                        pi_x, pi_y, pi_z, qi_x, qi_y, qi_z, qi_w,
                        g8.cm, mx[1], mx[2], mx[3], Int(mx[0]),
                        -1, dims, stage, num, g8.cgp,
                        max_contacts_in=wend,
                    )
            else:
                var axis = _plane_emit_capsule[DTYPE](
                    env, g8.gj_body, g8.pj_x, g8.pj_y, g8.pj_z,
                    g8.qj_x, g8.qj_y, g8.qj_z, g8.qj_w, rj, hlj,
                    Scalar[DTYPE](0), g8.cm, g8.cim,
                    mx[1], mx[2], mx[3], Int(mx[0]),
                    pi_x, pi_y, pi_z, qi_x, qi_y, qi_z, qi_w, pn,
                    wend, stage, num,
                )
                t1_x = axis[0]
                t1_y = axis[1]
                t1_z = axis[2]
            _fill_pair_solparams[DTYPE](
                env, w0, num, mx, stage, t1_x, t1_y, t1_z
            )
            return num - w0
    else:
        var mg = _pair_margins[DTYPE](gi, gj, -1, geoms, pairs)
        var apart = _bounding_spheres_apart[DTYPE](
            pi_x, pi_y, pi_z,
            rebind[Scalar[DTYPE]](geoms[gi, GEOM_IDX_RBOUND]),
            pj_x, pj_y, pj_z,
            rebind[Scalar[DTYPE]](geoms[gj, GEOM_IDX_RBOUND]),
            mg[2],
        )
        comptime if not EMIT:
            return 0 if apart else 1
        else:
            if apart:
                return 0
            var mx = _mix_geom_pair[DTYPE](gi, gj, -1, geoms, pairs)
            var cdim = Int(mx[0])
            var gi_body = Int(rebind[Scalar[DTYPE]](geoms[gi, GEOM_IDX_BODY]))
            var gj_body = Int(rebind[Scalar[DTYPE]](geoms[gj, GEOM_IDX_BODY]))
            var ri = rebind[Scalar[DTYPE]](geoms[gi, GEOM_IDX_RADIUS])
            var hli = rebind[Scalar[DTYPE]](geoms[gi, GEOM_IDX_HALF_LENGTH])
            var rj = rebind[Scalar[DTYPE]](geoms[gj, GEOM_IDX_RADIUS])
            var hlj = rebind[Scalar[DTYPE]](geoms[gj, GEOM_IDX_HALF_LENGTH])
            var num = w0
            if gi_type == GEOM_CAPSULE and gj_type == GEOM_CAPSULE:
                _ = _capsule_capsule_contacts[DTYPE](
                    env, gi_body, gj_body,
                    pi_x, pi_y, pi_z, qi_x, qi_y, qi_z, qi_w, hli, ri,
                    pj_x, pj_y, pj_z, qj_x, qj_y, qj_z, qj_w, hlj, rj,
                    mg[2], mx[1], mx[2], mx[3], cdim,
                    dims, stage, num,
                    mg[1],
                    max_contacts_in=wend,
                )
            elif gj_type == GEOM_BOX:
                # the box is `gj`: the list has the lower type first
                comptime if BOXES:
                    var hxj = rebind[Scalar[DTYPE]](geoms[gj, GEOM_IDX_HALF_X])
                    var hyj = rebind[Scalar[DTYPE]](geoms[gj, GEOM_IDX_HALF_Y])
                    var hzj = rebind[Scalar[DTYPE]](geoms[gj, GEOM_IDX_HALF_Z])
                    if gi_type == GEOM_CAPSULE:
                        _ = _capsule_box_contacts[DTYPE](
                            env, gi_body, gj_body,
                            pj_x, pj_y, pj_z, qj_x, qj_y, qj_z, qj_w,
                            hxj, hyj, hzj,
                            pi_x, pi_y, pi_z, qi_x, qi_y, qi_z, qi_w, hli, ri,
                            Scalar[DTYPE](1),
                            mg[2], mx[1], mx[2], mx[3], cdim,
                            dims, stage, num,
                            mg[1],
                            max_contacts_in=wend,
                        )
                    else:
                        var r = _sphere_box_point[DTYPE](
                            pi_x, pi_y, pi_z, ri,
                            pj_x, pj_y, pj_z, qj_x, qj_y, qj_z, qj_w,
                            hxj, hyj, hzj,
                        )
                        if r[0] < mg[2] and num < wend:
                            _pair_emit_point[DTYPE](
                                env, gi_body, gj_body, r[1], r[2], r[3],
                                r[4], r[5], r[6], r[0], mg[0],
                                mx[1], mx[2], mx[3], cdim, stage, num,
                            )
            else:
                var r = _sphere_capsule_point[DTYPE](
                    gi_type, gj_type,
                    pi_x, pi_y, pi_z, qi_x, qi_y, qi_z, qi_w, hli, ri,
                    pj_x, pj_y, pj_z, qj_x, qj_y, qj_z, qj_w, hlj, rj,
                )
                if r[0] < mg[2] and num < wend:
                    _pair_emit_point[DTYPE](
                        env, gi_body, gj_body, r[1], r[2], r[3],
                        r[4], r[5], r[6], r[0], mg[0],
                        mx[1], mx[2], mx[3], cdim, stage, num,
                    )
            _fill_pair_solparams[DTYPE](env, w0, num, mx, stage)
            return num - w0


def _pairs_warp_kernel[
    DTYPE: DType,
    NQ: Int,
    NV: Int,
    NBODY: Int,
    NJOINT: Int,
    MAX_CONTACTS: Int,
    NGEOM: Int,
    NEXCLUDE: Int,
    NMESH_VERTS: Int,
    BATCH: Int,
    NPAIR: Int,
    NHFIELD_DATA: Int,
    KEEP_PAIR: Bool = False,
    BOXES: Bool = False,
](
    xpos: Tile[DTYPE, BATCH, NBODY * 3],
    xquat: Tile[DTYPE, BATCH, NBODY * 4],
    geoms: Tile[DTYPE, NGEOM, MODEL_GEOM_SIZE],
    pairs: Tile[DTYPE, NPAIR, MODEL_PAIR_SIZE],
    table: Tile[DTYPE, warp_pair_cap(NGEOM) + 1, WP_ROW],
    contacts: Tile[DTYPE, BATCH, MAX_CONTACTS * CONTACT_SIZE],
    smeta: Tile[DTYPE, BATCH, METADATA_SIZE],
    stage: Tile[DTYPE, BATCH, COLL_STAGE_SLOTS * CONTACT_SIZE],
):
    """One warp a world. See the module docstring."""
    var env = Int(block_idx.x)
    var lane = Int(thread_idx.x)
    if env >= BATCH:
        return
    comptime NG = NGEOM if NGEOM > 0 else 1
    # rounds of the listing at most, and the words of a lane's bits over them
    comptime NW = (warp_pair_cap(NGEOM) + WARP_SIZE - 1) // WARP_SIZE
    comptime RW = (NW + 31) // 32
    comptime assert WARP_SIZE * WP_MAXC * CONTACT_SIZE < COLL_STAGE_SLOTS * CONTACT_SIZE, (
        "the staging slab holds a window a lane and the candidate count"
    )
    comptime if KEEP_PAIR:
        comptime assert (
            WP_STAGE_PAIR + MAX_CONTACTS <= COLL_STAGE_SLOTS * CONTACT_SIZE
        ), "no room in the staging slab for a pair a contact"
    var dims = Dims[
        nq=NQ, nv=NV, nbody=NBODY, njoint=NJOINT, max_contacts=MAX_CONTACTS,
        ngeom=NGEOM, nexclude=NEXCLUDE, nmesh_verts=NMESH_VERTS, npair=NPAIR,
        nhfield_data=NHFIELD_DATA,
    ]()

    var gp_sh = shared_tile[DTYPE, 7 * NG]()
    # a lane's bit of each round of the listing, then each round's 32 bits
    var lb_sh = shared_tile[DType.uint32, WARP_SIZE * RW]()
    var mask_sh = shared_tile[DType.uint32, NW]()
    var cnt_sh = shared_tile[DType.uint32, WARP_SIZE]()

    # ── 0: the geoms' world poses ────────────────────────────────────────
    for g in range(lane, NGEOM, WARP_SIZE):
        var px: Scalar[DTYPE] = 0
        var py: Scalar[DTYPE] = 0
        var pz: Scalar[DTYPE] = 0
        var qx: Scalar[DTYPE] = 0
        var qy: Scalar[DTYPE] = 0
        var qz: Scalar[DTYPE] = 0
        var qw: Scalar[DTYPE] = 1
        _geom_world_pos[DTYPE](
            env, g, geoms, xpos, xquat, px, py, pz, qx, qy, qz, qw
        )
        gp_sh[g * 7 + 0] = px
        gp_sh[g * 7 + 1] = py
        gp_sh[g * 7 + 2] = pz
        gp_sh[g * 7 + 3] = qx
        gp_sh[g * 7 + 4] = qy
        gp_sh[g * 7 + 5] = qz
        gp_sh[g * 7 + 6] = qw
    for w in range(RW):
        lb_sh[lane * RW + w] = UInt32(0)
    wsync()

    # ── 1: every pair against its bound, pair `r * 32 + lane` in round r ──
    var n = Int(rebind[Scalar[DTYPE]](table[0, 0]))
    var nrounds = (n + WARP_SIZE - 1) // WARP_SIZE
    for r in range(nrounds):
        var p = r * WARP_SIZE + lane
        if p < n:
            var near = _wp_pair[DTYPE, EMIT=False, BOXES=BOXES](
                env, p, 0, dims, geoms, pairs, table, stage, gp_sh
            )
            if near != 0:
                var o = lane * RW + (r >> 5)
                lb_sh[o] = sh(lb_sh, o) | (UInt32(1) << UInt32(r & 31))
    wsync()
    # a round's 32 bits, built by the lane of its index
    for r in range(lane, nrounds, WARP_SIZE):
        var mk = UInt32(0)
        for l in range(WARP_SIZE):
            var bit = (sh(lb_sh, l * RW + (r >> 5)) >> UInt32(r & 31)) & UInt32(1)
            mk = mk | (bit << UInt32(l))
        mask_sh[r] = mk
    wsync()
    var ncand = 0
    for r in range(nrounds):
        ncand += Int(pop_count(sh(mask_sh, r)))

    # ── 2: the candidates, 32 at a time, in the list's order ─────────────
    var w0 = lane * WP_MAXC
    var base = 0
    var nr2 = (ncand + WARP_SIZE - 1) // WARP_SIZE
    for r2 in range(nr2):
        var k = r2 * WARP_SIZE + lane
        var cnt = 0
        var from_pair = 0
        if k < ncand:
            # the pair of the k-th set bit
            var rem = k
            var p = -1
            for w in range(nrounds):
                if p < 0:
                    var mw = sh(mask_sh, w)
                    var c = Int(pop_count(mw))
                    if rem < c:
                        for _ in range(rem):
                            mw = mw & (mw - UInt32(1))
                        p = w * WARP_SIZE + Int(count_trailing_zeros(mw))
                    else:
                        rem -= c
            cnt = _wp_pair[DTYPE, EMIT=True, BOXES=BOXES](
                env, p, w0, dims, geoms, pairs, table, stage, gp_sh
            )
            from_pair = p
        cnt_sh[lane] = UInt32(cnt)
        wsync()
        var before = 0
        var total = 0
        for l in range(WARP_SIZE):
            var c = Int(sh(cnt_sh, l))
            total += c
            if l < lane:
                before += c
        for i in range(cnt):
            var dst = base + before + i
            if dst < MAX_CONTACTS:
                for f in range(CONTACT_SIZE):
                    contacts[env, dst * CONTACT_SIZE + f] = rebind[
                        Scalar[DTYPE]
                    ](stage[env, (w0 + i) * CONTACT_SIZE + f])
                comptime if KEEP_PAIR:
                    stage[env, WP_STAGE_PAIR + dst] = Scalar[DTYPE](from_pair)
        base += total
        wsync()

    if lane == 0:
        var nout = base if base < MAX_CONTACTS else MAX_CONTACTS
        smeta[env, META_IDX_NUM_CONTACTS] = Scalar[DTYPE](nout)
        stage[env, WP_STAGE_NCAND] = Scalar[DTYPE](ncand)


def detect_contacts_pairs_warp[
    DTYPE: DType, D: DimsLike, BATCH: Int, KEEP_PAIR: Bool = False
](
    mut d: Data[DTYPE, D, BATCH],
    mut m: Model[DTYPE, D],
    mut table: WarpPairs[DTYPE],
    ctx: DeviceContext[],
) raises:
    """`d.contacts` and each world's contact count from `d.xpos` / `d.xquat`
    and the pair list, on the device. `table.ready(...)` must have returned
    True for this model. The contacts are the sweep kernel's, in MuJoCo's
    order (the module docstring says where the two orders differ).
    `KEEP_PAIR`: and, in `d.coll_stage`, each contact's pair."""
    if table.boxes:
        _wp_launch[DTYPE, D, BATCH, KEEP_PAIR, True](d, m, table, ctx)
    else:
        _wp_launch[DTYPE, D, BATCH, KEEP_PAIR, False](d, m, table, ctx)


def _wp_launch[
    DTYPE: DType, D: DimsLike, BATCH: Int, KEEP_PAIR: Bool, BOXES: Bool
](
    mut d: Data[DTYPE, D, BATCH],
    mut m: Model[DTYPE, D],
    mut table: WarpPairs[DTYPE],
    ctx: DeviceContext[],
) raises:
    ctx.enqueue_function[
        _pairs_warp_kernel[
            DTYPE, D.NQ, D.NV, D.NBODY, D.NJOINT, D.MAX_CONTACTS, D.NGEOM,
            D.NEXCLUDE, D.NMESH_VERTS, BATCH, D.NPAIR, D.NHFIELD_DATA,
            KEEP_PAIR, BOXES,
        ]
    ](
        d.xpos.tt["gpu", BATCH, D.NBODY * 3](),
        d.xquat.tt["gpu", BATCH, D.NBODY * 4](),
        m.geoms.tt["gpu", D.NGEOM, MODEL_GEOM_SIZE](),
        m.pairs.tt["gpu", D.NPAIR, MODEL_PAIR_SIZE](),
        table.rows.tt["gpu", warp_pair_cap(D.NGEOM) + 1, WP_ROW](),
        d.contacts.tt["gpu", BATCH, D.MAX_CONTACTS * CONTACT_SIZE](),
        d.meta.tt["gpu", BATCH, METADATA_SIZE](),
        d.coll_stage.tt["gpu", BATCH, COLL_STAGE_SLOTS * CONTACT_SIZE](),
        grid_dim=(BATCH,),
        block_dim=(WARP_SIZE,),
    )


# ═══ the list into the flat narrow phase's queues ════════════════════════


@always_inline
def _ballot(b: Bool) -> UInt32:
    """The warp's `b`, a bit a lane (`__ballot_sync`); every lane calls it."""
    return llvm_intrinsic["llvm.nvvm.vote.ballot.sync", UInt32](
        UInt32(0xFFFFFFFF), b
    )


@always_inline
def _lanes_before(mask: UInt32, lane: Int) -> Int:
    """The set bits of `mask` under bit `lane`."""
    return Int(pop_count(mask & ((UInt32(1) << UInt32(lane)) - UInt32(1))))


def pairs_flat_route[D: DimsLike]() -> Bool:
    """May this model's contacts come from `detect_contacts_pairs_flat`, by its
    sizes? (`WarpPairs.listed` has the last word.)"""
    return (
        COLL_FLAT_NARROW and COLL_BLOCK_KERNEL and D.NHFIELD_DATA == 0
        and D.NGEOM >= SAP_THRESHOLD and D.NGEOM <= COLL_LIST_MAX_GEOM
    )


def _pairs_flat_kernel[
    DTYPE: DType, NBODY: Int, NGEOM: Int, BATCH: Int
](
    xpos: Tile[DTYPE, BATCH, NBODY * 3],
    xquat: Tile[DTYPE, BATCH, NBODY * 4],
    geoms: Tile[DTYPE, NGEOM, MODEL_GEOM_SIZE],
    table: Tile[DTYPE, wf_words(NGEOM)],
    coll_flat: Tile[DTYPE, coll_flat_words(BATCH)],
):
    """One warp a world: the candidates among the listed pairs, into the
    world's row of `coll_flat` and the global queues, as
    `broadphase_sap._sap_flat_list_env` leaves them.

    0. the listed geoms' world boxes (`_geom_sweep_box`), into shared memory;
       a plane has its normal and offset in the place of one;
    1. the pairs, 32 at a time: two boxes that overlap, or a box that reaches
       under the plane. A ballot gives every lane the round's survivors, so
       the candidates' places need no shared memory and no second pass;
    2. the candidates, 32 at a time: each lane's queue from its pair's cost
       and class, and one atomic a queue the round adds to."""
    comptime assert DTYPE == DType.float32, (
        "the queue counters are int32 cells in a float32 `coll_flat`"
    )
    var env = Int(block_idx.x)
    var lane = Int(thread_idx.x)
    if env >= BATCH:
        return
    comptime NG = NGEOM if NGEOM > 0 else 1
    comptime NC = COLL_NCAND_CAP
    comptime G = BATCH * CF_ROW
    comptime QS = BATCH * NC
    comptime GL = WF_PAIRS + 4 * warp_pair_cap(NGEOM)
    var box_sh = shared_tile[DTYPE, 6 * NG]()
    # a candidate's cost slot and class
    var cd_sh = shared_tile[DType.uint32, NC]()

    var np = Int(rebind[Scalar[DTYPE]](table[0]))
    var ng = Int(rebind[Scalar[DTYPE]](table[1]))
    # ── 0 ────────────────────────────────────────────────────────────────
    for l in range(lane, ng, WARP_SIZE):
        var g = Int(rebind[Scalar[DTYPE]](table[GL + l]))
        var px: Scalar[DTYPE] = 0
        var py: Scalar[DTYPE] = 0
        var pz: Scalar[DTYPE] = 0
        var qx: Scalar[DTYPE] = 0
        var qy: Scalar[DTYPE] = 0
        var qz: Scalar[DTYPE] = 0
        var qw: Scalar[DTYPE] = 1
        _geom_world_pos[DTYPE](
            env, g, geoms, xpos, xquat, px, py, pz, qx, qy, qz, qw
        )
        var gt = Int(rebind[Scalar[DTYPE]](geoms[g, GEOM_IDX_TYPE]))
        if gt == GEOM_PLANE:
            # `n . x <= off` is a point the plane's margin still reaches
            var n = plane_world_normal[DTYPE](qx, qy, qz, qw)
            var at = n[0] * px + n[1] * py + n[2] * pz
            var gm = (
                rebind[Scalar[DTYPE]](geoms[g, GEOM_IDX_MARGIN])
                + rebind[Scalar[DTYPE]](geoms[g, GEOM_IDX_GAP])
            )
            if gm < Scalar[DTYPE](0):
                gm = Scalar[DTYPE](0)
            box_sh[6 * l + 0] = n[0]
            box_sh[6 * l + 1] = n[1]
            box_sh[6 * l + 2] = n[2]
            box_sh[6 * l + 3] = at + gm + Scalar[DTYPE](1e-5) * (
                1 + abs(px) + abs(py) + abs(pz)
            )
        else:
            var ab: SIMD[DTYPE, 8]
            if gt == GEOM_MESH:
                var o = GL + NG + 6 * l
                var c = quat_rotate[DTYPE](
                    qx, qy, qz, qw,
                    rebind[Scalar[DTYPE]](table[o + 0]),
                    rebind[Scalar[DTYPE]](table[o + 1]),
                    rebind[Scalar[DTYPE]](table[o + 2]),
                )
                var z = Scalar[DTYPE](0)
                var he = _aabb_half_extents[DTYPE](
                    GEOM_BOX, qx, qy, qz, qw, z, z,
                    rebind[Scalar[DTYPE]](table[o + 3]),
                    rebind[Scalar[DTYPE]](table[o + 4]),
                    rebind[Scalar[DTYPE]](table[o + 5]),
                    z,
                )
                ab = _widened_box[DTYPE](
                    g, px + c[0], py + c[1], pz + c[2], he[0], he[1], he[2],
                    geoms,
                )
            else:
                ab = _geom_sweep_box[DTYPE](
                    g, gt, px, py, pz, qx, qy, qz, qw, geoms
                )
            comptime for k in range(6):
                box_sh[6 * l + k] = ab[k]
    wsync()

    # ── 1 ────────────────────────────────────────────────────────────────
    var base = env * CF_ROW
    var rows = table.unsafe_ptr().unsafe_offset(WF_PAIRS)
    var total = 0
    for r in range((np + WARP_SIZE - 1) // WARP_SIZE):
        var p = r * WARP_SIZE + lane
        var near = False
        var a = Scalar[DTYPE](0)
        var b = Scalar[DTYPE](0)
        var code = 0
        if p < np:
            var w = rows.unsafe_load[width=4, alignment=16](4 * p)
            a = w[0]
            b = w[1]
            code = Int(w[3])
            var lab = Int(w[2])
            var i = 6 * (lab >> 8)
            var j = 6 * (lab & 255)
            if code < 8:
                var s = Scalar[DTYPE](0)
                comptime for k in range(3):
                    var nk = sh(box_sh, i + k)
                    var lo = nk * sh(box_sh, j + 2 * k)
                    var hi = nk * sh(box_sh, j + 2 * k + 1)
                    s += lo if lo < hi else hi
                near = s <= sh(box_sh, i + 3)
            else:
                near = (
                    sh(box_sh, i + 0) <= sh(box_sh, j + 1)
                    and sh(box_sh, j + 0) <= sh(box_sh, i + 1)
                    and sh(box_sh, i + 2) <= sh(box_sh, j + 3)
                    and sh(box_sh, j + 2) <= sh(box_sh, i + 3)
                    and sh(box_sh, i + 4) <= sh(box_sh, j + 5)
                    and sh(box_sh, j + 4) <= sh(box_sh, i + 5)
                )
        var mask = _ballot(near)
        if near:
            var c = total + _lanes_before(mask, lane)
            if c < NC:
                coll_flat[base + CF_CAND + c] = a
                coll_flat[base + CF_CAND + NC + c] = b
                coll_flat[base + CF_CAND + 2 * NC + c] = Scalar[DTYPE](
                    (code >> 3) - 1
                )
                cd_sh[c] = UInt32(
                    _flat_cost_slot(Int(a), Int(b)) * 8 + (code & 7)
                )
        total += Int(pop_count(mask))
    wsync()

    # ── 2 ────────────────────────────────────────────────────────────────
    # A world past the cap queues nothing: the output kernel sends it to the
    # serial fallback.
    var over = total > NC
    var ncand = NC if over else total
    var nq = 0 if over else total
    if lane == 0:
        coll_flat[base + CF_NCAND] = Scalar[DTYPE](ncand)
        coll_flat[base + CF_OVERFLOW] = Scalar[DTYPE](1 if over else 0)
        coll_flat[base + CF_FULL] = Scalar[DTYPE](0)
    var gp = rebind[Pointer[Scalar[DType.float32], MutAnyOrigin]](
        coll_flat.unsafe_ptr().unsafe_offset(G)
    )
    # how many the world has put in each queue: `CF_NHOT` / `CF_NCOLD`
    var ncold = 0
    var nh = SIMD[DType.int32, 4](0)
    for r in range((nq + WARP_SIZE - 1) // WARP_SIZE):
        var c = r * WARP_SIZE + lane
        var q = -1
        if c < nq:
            var cd = Int(sh(cd_sh, c))
            q = _flat_queue[DTYPE](
                rebind[Scalar[DTYPE]](coll_flat[base + CF_COST + (cd >> 3)]),
                cd & 7,
            )
        comptime for k in range(COLL_FLAT_NQ):
            var mk = _ballot(q == k)
            if mk != 0:
                var n = Int(pop_count(mk))
                var at = Int32(0)
                if lane == 0:
                    at = Atomic[Int32].fetch_add(_flat_counter(gp, k), Int32(n))
                at = warp.shuffle_idx(at, 0)
                if q == k:
                    coll_flat[
                        G + CF_G_HDR + k * QS + Int(at) + _lanes_before(mk, lane)
                    ] = Scalar[DTYPE](env * NC + c)
                comptime if k < COLL_FLAT_NB:
                    nh[k] += Int32(n)
                else:
                    ncold += n
    if lane == 0:
        comptime for k in range(COLL_FLAT_NB):
            coll_flat[base + CF_NHOT + k] = Scalar[DTYPE](Int(nh[k]))
        coll_flat[base + CF_NCOLD] = Scalar[DTYPE](ncold)


def detect_contacts_pairs_flat[
    DTYPE: DType, D: DimsLike, BATCH: Int
](
    mut d: Data[DTYPE, D, BATCH],
    mut m: Model[DTYPE, D],
    mut table: WarpPairs[DTYPE],
    ctx: DeviceContext[],
) raises:
    """`detect_contacts_sap` with the pair list in the place of the sweep.
    `table.ready(...)` has been called for this model, `table.listed()` is
    True and `pairs_flat_route[D]()` holds."""
    ctx.enqueue_function[_pairs_flat_kernel[DTYPE, D.NBODY, D.NGEOM, BATCH]](
        d.xpos.tt["gpu", BATCH, D.NBODY * 3](),
        d.xquat.tt["gpu", BATCH, D.NBODY * 4](),
        m.geoms.tt["gpu", D.NGEOM, MODEL_GEOM_SIZE](),
        table.flat.tt["gpu", wf_words(D.NGEOM)](),
        d.coll_flat.tt["gpu", coll_flat_words(BATCH)](),
        grid_dim=(BATCH,),
        block_dim=(WARP_SIZE,),
    )
    launch_flat_tail[DTYPE, D, BATCH](d, m, ctx)
