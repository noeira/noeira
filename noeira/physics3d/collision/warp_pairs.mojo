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

Outside the class (`ready` returns False and the caller keeps the sweep
kernel): a listed pair with a geom that is not a plane, a sphere, a capsule
or a box; a listed pair of two boxes; a `<contact><pair>`; speculative
contacts.
"""

from std.bit import pop_count, count_trailing_zeros
from std.collections import Array
from max.gpu import thread_idx, block_idx, WARP_SIZE
from max.gpu.host import DeviceContext
from max.gpu.memory import AddressSpace
from layout import TileTensor, TensorLayout
from noeira.core.tiles import Tile, shared_tile
from noeira.nn.core.tensor import TensorImpl

from ..constants import (
    GEOM_PLANE,
    GEOM_SPHERE,
    GEOM_CAPSULE,
    GEOM_BOX,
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
)
from ..fields import Data
from ..dynamics.warp_chol import wsync, sh
from .ccd_workspace import COLL_STAGE_SLOTS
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
    var boxes: Bool  # a listed pair has a box: the kernel built for them
    var state: Int
    var stamp: Int

    def __init__(out self):
        self.rows = TensorImpl[Self.DTYPE]()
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
        return self.state == _WP_READY

    def _build[D: DimsLike](mut self, dims: D, mut m: Model[Self.DTYPE, D]) raises:
        comptime DT = Self.DTYPE
        var ngeom = dims.get_ngeom()
        var nbody = dims.get_nbody()
        self.rows = TensorImpl[DT].alloc((warp_pair_cap(ngeom) + 1) * WP_ROW)
        self.n = 0
        self.boxes = False
        self.state = _WP_OUTSIDE
        var boxes = False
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
                if not _wp_listed(g_type[gj]):
                    return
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
        self.state = _WP_READY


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
