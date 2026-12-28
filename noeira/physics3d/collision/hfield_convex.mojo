"""HEIGHTFIELD x convex: MuJoCo 4.2's prisms, projection and merging.

WHAT IT DOES. A heightfield is never collided as a heightfield. The other geom
is transformed into the field's local frame, its AABB there is measured with
six support queries, that box is clipped to a sub-rectangle of the grid, and
then ONE TRIANGULAR PRISM PER HALF-CELL is collided against it with the
ordinary convex query, in the order of `mjc_hfieldPrismId`: rows, then columns,
then the two triangles of the cell. Per prism (`mjc_SubConvex`):

  1. GJK and EPA, one contact.
  2. `hfield_check_and_project` (`hfield_exterior.mojo`): a contact on a wall
     between two prisms is moved to the surface, or rejected.
  3. The manifold, clipped from the prism's top or bottom triangle: up to 4
     points against a box, a mesh or a cylinder, 2 against a capsule
     (4.1, `6c95a0eae`; one contact a prism until 4.0).

Then, over the pair: if every prism rejected its contact, the deepest one is
kept as it was (`resolveRejectedPreContacts`); a contact that coincides with one
of a neighbouring prism is merged into it (`dedupeHFieldContacts`); and above
`mjMAXCONPAIR` the deepest is kept, then the furthest from those kept, 50 in
all (`filterPreContacts`).

⚠ THE PAIR'S CONTACTS LIVE IN THE RECORDS, NOT IN A BUFFER. Fifty contacts as
three `Array`s are 350 floats of PER-THREAD STACK, which the Metal collision
kernel does not have (`test_plane_mesh_fields` failed to build). So a prism's
points are written to the model's record tensor and merged there, and what the
merging needs beside them (`HF_SLOT_*`) sits in the record's solref and solimp
words, which `_fill_pair_solparams` writes after this routine returns. NOT in
the force words: a solver starts from those. The one difference with MuJoCo is
that the contacts before merging must fit in `max_contacts` too.

⚠ THE FRAME IS THE FIELD'S, where MuJoCo has worked in the world's since 4.1
(`730d09dbb`). The two differ by rounding; here the prism needs no rotation at
every support call, and a float32 field far from the origin keeps its digits.

⚠ THE MARGIN IS IN THE TWO SUPPORTS, NOT IN THE PRISM'S TOP.
MuJoCo 4 (`8626d3c35`, "fix margin and gap double-counting in heightfield
collisions") gives a height field the convention every convex pair has: the
prism's top is the field's own height, the prism and the geom are each
inflated by `margin/2` in their support, `mjc_penetration` is given the
margin, and the reported distance is the true one.

⚠ THE PRISM HEIGHT TEST IS A CHEAP REJECT WITH A REAL EFFECT ON THE CONTACT
SET: a prism whose three top vertices are all below the other geom's lowest
support point is skipped BEFORE the convex query, so it can never produce a
contact even a grazing one.
"""

from std.math import sqrt, floor, ceil

from layout import TileTensor, TensorLayout

from ..constants import GEOM_CAPSULE, GEOM_ELLIPSOID, GEOM_HFIELD, GEOM_SPHERE
from ..fields import DimsLike
from ..kinematics.quat_math import quat_rotate, quat_rotate_inverse, quat_mul
from ..gpu.constants import (
    CONTACT_SIZE,
    CONTACT_IDX_BODY_A,
    CONTACT_IDX_BODY_B,
    CONTACT_IDX_POS_X,
    CONTACT_IDX_POS_Y,
    CONTACT_IDX_POS_Z,
    CONTACT_IDX_NX,
    CONTACT_IDX_NY,
    CONTACT_IDX_NZ,
    CONTACT_IDX_DIST,
    CONTACT_IDX_INCLUDEMARGIN,
    CONTACT_IDX_FRICTION,
    CONTACT_IDX_FRICTION_SPIN,
    CONTACT_IDX_FRICTION_ROLL,
    CONTACT_IDX_CONDIM,
    CONTACT_IDX_SOLREF_0,
    CONTACT_IDX_SOLREF_1,
    CONTACT_IDX_SOLIMP_0,
    MODEL_HFIELD_META_SIZE,
    HFIELD_META_IDX_ADR,
    HFIELD_META_IDX_NROW,
    HFIELD_META_IDX_NCOL,
    HFIELD_META_IDX_SIZE_X,
    HFIELD_META_IDX_SIZE_Y,
    HFIELD_META_IDX_SIZE_Z,
    HFIELD_META_IDX_SIZE_BASE,
)
from .gjk import gjk_epa_witness, _support
from .hfield_exterior import HFieldGrid, hfield_check_and_project
from .native_multicontact import native_multicontact_contacts

comptime HF_MAX_POINTS: Int = 50
"""`mjMAXCONPAIR` (`mjmodel.h`): the most contacts a pair keeps."""

comptime HF_SLOT_PRISM: Int = CONTACT_IDX_SOLREF_0
comptime HF_SLOT_KEPT: Int = CONTACT_IDX_SOLREF_1
comptime HF_SLOT_MIND: Int = CONTACT_IDX_SOLIMP_0


@always_inline
def _hf_at[
    DTYPE: DType, L_CONTACTS: TensorLayout
](
    contacts: TileTensor[DTYPE, L_CONTACTS, MutAnyOrigin],
    env: Int, k: Int, i: Int,
) -> Scalar[DTYPE]:
    return rebind[Scalar[DTYPE]](contacts[env, k * CONTACT_SIZE + i])


@always_inline
def _hf_duplicate[
    DTYPE: DType, L_CONTACTS: TensorLayout
](
    contacts: TileTensor[DTYPE, L_CONTACTS, MutAnyOrigin],
    env: Int, a: Int, b: Int, tol2: Scalar[DTYPE],
) -> Bool:
    """`mjc_dedupePreContact` for two adjacent prisms: is contact `b` contact
    `a` again (one place to 0.1 % of the smaller geom, normals within 8
    degrees)? Then `a` keeps the first of the two by (distance, position,
    normal), so the order they came in does not matter."""
    var d2 = Scalar[DTYPE](0)
    var nn = Scalar[DTYPE](0)
    for i in range(3):
        var d = _hf_at[DTYPE](
            contacts, env, a, CONTACT_IDX_POS_X + i
        ) - _hf_at[DTYPE](contacts, env, b, CONTACT_IDX_POS_X + i)
        d2 += d * d
        nn += _hf_at[DTYPE](
            contacts, env, a, CONTACT_IDX_NX + i
        ) * _hf_at[DTYPE](contacts, env, b, CONTACT_IDX_NX + i)
    var dup = d2 <= tol2 and nn > Scalar[DTYPE](1) - Scalar[DTYPE](1e-2)
    if dup:
        var order = 0
        for w in range(7):
            var i = CONTACT_IDX_DIST
            if w > 0:
                i = CONTACT_IDX_POS_X + w - 1
            if w > 3:
                i = CONTACT_IDX_NX + w - 4
            var va = _hf_at[DTYPE](contacts, env, a, i)
            var vb = _hf_at[DTYPE](contacts, env, b, i)
            if order == 0 and vb != va:
                order = -1 if vb < va else 1
        if order < 0:
            for i in range(CONTACT_IDX_POS_X, CONTACT_IDX_DIST + 1):
                contacts[env, a * CONTACT_SIZE + i] = _hf_at[DTYPE](
                    contacts, env, b, i
                )
    return dup


@always_inline
def _hf_move[
    DTYPE: DType, L_CONTACTS: TensorLayout
](
    contacts: TileTensor[DTYPE, L_CONTACTS, MutAnyOrigin],
    env: Int, dst: Int, src: Int,
):
    if dst != src:
        for i in range(CONTACT_IDX_POS_X, CONTACT_IDX_DIST + 1):
            contacts[env, dst * CONTACT_SIZE + i] = _hf_at[DTYPE](
                contacts, env, src, i
            )
        contacts[env, dst * CONTACT_SIZE + HF_SLOT_PRISM] = _hf_at[DTYPE](
            contacts, env, src, HF_SLOT_PRISM
        )


@always_inline
def _hf_merge[
    DTYPE: DType, L_CONTACTS: TensorLayout
](
    contacts: TileTensor[DTYPE, L_CONTACTS, MutAnyOrigin],
    env: Int, first: Int, n0: Int, n1: Int,
    r: Int, c: Int, tri: Int, nc: Int, tol2: Scalar[DTYPE],
) -> Int:
    """`dedupeHFieldContacts` for one prism: its contacts are records `n0` to
    `n1`, those kept of the prisms before it `first` to `n0`. Each is looked for
    among the prism's own, then in the row before, then in the same row, as far
    as the prisms that share an edge or a vertex with it. Returns the new end."""
    var c_lo = c - 1 if c > 0 else 0
    var c_hi = c + tri if c + tri < nc else nc - 1
    var prev_min = ((r - 1) * nc + c_lo) * 2
    var prev_max = ((r - 1) * nc + c_hi) * 2 + 1
    var curr_min = (r * nc + c_lo) * 2
    var end = n0
    for i in range(n0, n1):
        var dup = False
        for j in range(n0, end):
            if not dup:
                dup = _hf_duplicate[DTYPE](contacts, env, j, i, tol2)
        # the row before comes first in the records too
        for j in range(first, n0):
            if not dup:
                var p = Int(_hf_at[DTYPE](contacts, env, j, HF_SLOT_PRISM))
                if (r > 0 and p >= prev_min and p <= prev_max) or p >= curr_min:
                    dup = _hf_duplicate[DTYPE](contacts, env, j, i, tol2)
        if not dup:
            _hf_move[DTYPE](contacts, env, end, i)
            end += 1
    return end


@always_inline
def _hf_reduce[
    DTYPE: DType, L_CONTACTS: TensorLayout
](
    contacts: TileTensor[DTYPE, L_CONTACTS, MutAnyOrigin],
    env: Int, first: Int, last: Int,
) -> Int:
    """`filterPreContacts`: the deepest contact, then each time the one furthest
    from those kept, up to `HF_MAX_POINTS`; they stay in order."""
    var best = first
    for k in range(first, last):
        contacts[env, k * CONTACT_SIZE + HF_SLOT_KEPT] = Scalar[DTYPE](0)
        contacts[env, k * CONTACT_SIZE + HF_SLOT_MIND] = Scalar[DTYPE](1e10)
        if _hf_at[DTYPE](contacts, env, k, CONTACT_IDX_DIST) < _hf_at[DTYPE](
            contacts, env, best, CONTACT_IDX_DIST
        ):
            best = k
    for _s in range(HF_MAX_POINTS):
        contacts[env, best * CONTACT_SIZE + HF_SLOT_KEPT] = Scalar[DTYPE](1)
        var nxt = best
        var far = Scalar[DTYPE](-1)
        for k in range(first, last):
            if _hf_at[DTYPE](contacts, env, k, HF_SLOT_KEPT) == Scalar[DTYPE](0):
                var d2 = Scalar[DTYPE](0)
                for i in range(3):
                    var d = _hf_at[DTYPE](
                        contacts, env, k, CONTACT_IDX_POS_X + i
                    ) - _hf_at[DTYPE](contacts, env, best, CONTACT_IDX_POS_X + i)
                    d2 += d * d
                var m = _hf_at[DTYPE](contacts, env, k, HF_SLOT_MIND)
                if d2 < m:
                    m = d2
                    contacts[env, k * CONTACT_SIZE + HF_SLOT_MIND] = d2
                if m > far:
                    far = m
                    nxt = k
        best = nxt
    var end = first
    for k in range(first, last):
        if _hf_at[DTYPE](contacts, env, k, HF_SLOT_KEPT) != Scalar[DTYPE](0):
            _hf_move[DTYPE](contacts, env, end, k)
            end += 1
    return end


def hfield_convex_contacts[
    DTYPE: DType,
    D: DimsLike,
    L_HF_META: TensorLayout,
    L_HF_DATA: TensorLayout,
    L_MESH_VERTS: TensorLayout,
    L_MESH_VERT_EDGEADR: TensorLayout,
    L_MESH_EDGES: TensorLayout,
    L_MESH_POLYS: TensorLayout,
    L_MESH_POLYVERT: TensorLayout,
    L_MESH_VERT_POLYMAP: TensorLayout,
    L_CONTACTS: TensorLayout,
    L_WS: TensorLayout,
](
    hfield_id: Int,
    p1x: Scalar[DTYPE], p1y: Scalar[DTYPE], p1z: Scalar[DTYPE],
    q1x: Scalar[DTYPE], q1y: Scalar[DTYPE], q1z: Scalar[DTYPE],
    q1w: Scalar[DTYPE],
    gj_type: Int,
    p2x: Scalar[DTYPE], p2y: Scalar[DTYPE], p2z: Scalar[DTYPE],
    q2x: Scalar[DTYPE], q2y: Scalar[DTYPE], q2z: Scalar[DTYPE],
    q2w: Scalar[DTYPE],
    r2: Scalar[DTYPE], hl2: Scalar[DTYPE],
    hx2: Scalar[DTYPE], hy2: Scalar[DTYPE], hz2: Scalar[DTYPE],
    # the two geoms' bounding radii, the field's own (`mjGeom.rbound`) first
    rbound1: Scalar[DTYPE],
    rbound2: Scalar[DTYPE],
    # geom 2's mesh: its vertices and its polygons
    va2: Int, mnv2: Int, pa2: Int, pn2: Int,
    margin: Scalar[DTYPE],
    nsign: Scalar[DTYPE],
    body_a: Int,
    body_b: Int,
    contact_friction: Scalar[DTYPE],
    contact_friction_spin: Scalar[DTYPE],
    contact_friction_roll: Scalar[DTYPE],
    contact_condim: Int,
    hfield_meta: TileTensor[DTYPE, L_HF_META, MutAnyOrigin],
    hfield_data: TileTensor[DTYPE, L_HF_DATA, MutAnyOrigin],
    # ⚠ THE PER-ENVIRONMENT STRIDE OF `hfield_data`, i.e. `NHFIELD_DATA`.
    # The grid moved from `Model` to `Data` when `quadruped escape` needed a
    # terrain per episode, so the tensor is now `[BATCH * NHFIELD_DATA]` and
    # `hfield_adr` addresses ONE environment's block. Without this every lane
    # would read environment 0's terrain — which on a batch that resets at
    # different times looks like correlated policy behaviour, not a bug.
    hf_stride: Int,
    mesh_verts: TileTensor[DTYPE, L_MESH_VERTS, MutAnyOrigin],
    mesh_vert_edgeadr: TileTensor[DTYPE, L_MESH_VERT_EDGEADR, MutAnyOrigin],
    mesh_edges: TileTensor[DTYPE, L_MESH_EDGES, MutAnyOrigin],
    mesh_polys: TileTensor[DTYPE, L_MESH_POLYS, MutAnyOrigin],
    mesh_polyvert: TileTensor[DTYPE, L_MESH_POLYVERT, MutAnyOrigin],
    mesh_polymap: TileTensor[DTYPE, L_MESH_POLYVERT, MutAnyOrigin],
    mesh_vert_polymap: TileTensor[DTYPE, L_MESH_VERT_POLYMAP, MutAnyOrigin],
    dims: D,
    contacts: TileTensor[DTYPE, L_CONTACTS, MutAnyOrigin],
    ws: TileTensor[DTYPE, L_WS, MutAnyOrigin],
    mut num_contacts: Int,
    env: Int,
    ccd_tol: Scalar[DTYPE],
    ccd_iter: Int,
    # `mjDSBL_MULTICCD`: one contact a prism
    multiccd_off: Bool,
    # ⚠ THE GAP HALF OF THE PAIR'S MARGIN, DEFAULTED TO 0 SO EVERY
    # EXISTING CALL SITE IS UNCHANGED. `margin` is the narrowphase
    # CUTOFF (`margin + gap`); what a contact STORES as its
    # `includemargin` is `margin - gap`, and the solver excludes
    # `dist >= includemargin`. See `GEOM_IDX_GAP`.
    gap: Scalar[DTYPE] = Scalar[DTYPE](0),
) -> Int:
    """Contacts between heightfield geom 1 and convex geom 2, written to the
    record tensor as they are found.

    The query's normal points `geom1 -> geom2`; `nsign` turns it into the
    record's `body_b -> body_a` (see `_hfield_contacts`' caller).
    """
    var max_contacts = dims.get_max_contacts()
    var mo = hfield_id * MODEL_HFIELD_META_SIZE
    var adr = env * hf_stride + Int(
        rebind[Scalar[DTYPE]](hfield_meta[mo + HFIELD_META_IDX_ADR])
    )
    var nrow = Int(
        rebind[Scalar[DTYPE]](hfield_meta[mo + HFIELD_META_IDX_NROW])
    )
    var ncol = Int(
        rebind[Scalar[DTYPE]](hfield_meta[mo + HFIELD_META_IDX_NCOL])
    )
    var sx = rebind[Scalar[DTYPE]](hfield_meta[mo + HFIELD_META_IDX_SIZE_X])
    var sy = rebind[Scalar[DTYPE]](hfield_meta[mo + HFIELD_META_IDX_SIZE_Y])
    var sz = rebind[Scalar[DTYPE]](hfield_meta[mo + HFIELD_META_IDX_SIZE_Z])
    var sb = rebind[Scalar[DTYPE]](
        hfield_meta[mo + HFIELD_META_IDX_SIZE_BASE]
    )
    if nrow < 2 or ncol < 2:
        return 0

    # ── geom 2 in the field's local frame ────────────────────────────────
    var lp = quat_rotate_inverse[DTYPE](
        q1x, q1y, q1z, q1w, p2x - p1x, p2y - p1y, p2z - p1z
    )
    # `mji_mulMatTMat3(mat, mat1, mat2)` as a quaternion: conj(q1) * q2.
    var lq = quat_mul[DTYPE](-q1x, -q1y, -q1z, q1w, q2x, q2y, q2z, q2w)

    # ── early return 1: box vs the other geom's bounding SPHERE ──────────
    var radius = rbound2 + margin
    if (
        (sx < lp[0] - radius)
        or (-sx > lp[0] + radius)
        or (sy < lp[1] - radius)
        or (-sy > lp[1] + radius)
        or (sz < lp[2] - radius)
        or (-sb > lp[2] + radius)
    ):
        return 0

    # ── early return 2: box vs the other geom's true AABB ────────────────
    #
    # Six support queries, which is what MuJoCo does rather than inflating a
    # sphere: a long capsule lying flat has an rbound many times its real
    # extent in z, and the sub-grid derived from it would be most of the map.
    var prism = Array[Scalar[DTYPE], 18](fill=Scalar[DTYPE](0))
    var ext = Array[Scalar[DTYPE], 6](fill=Scalar[DTYPE](0))
    for axis in range(3):
        for side in range(2):
            var dx0 = Scalar[DTYPE](0)
            var dy0 = Scalar[DTYPE](0)
            var dz0 = Scalar[DTYPE](0)
            var sgn = Scalar[DTYPE](1) if side == 0 else Scalar[DTYPE](-1)
            if axis == 0:
                dx0 = sgn
            elif axis == 1:
                dy0 = sgn
            else:
                dz0 = sgn
            var warm = 0
            var s = _support[DTYPE, NPRISM=18](
                gj_type, lp[0], lp[1], lp[2],
                lq[0], lq[1], lq[2], lq[3],
                r2, hl2, hx2, hy2, hz2,
                mesh_verts, mesh_vert_edgeadr, mesh_edges, va2, mnv2,
                dx0, dy0, dz0, warm, prism,
            )
            ext[axis * 2 + side] = s[axis]
    # ⚠ THE BOUNDS ARE WIDENED BY THE MARGIN AND STAY WIDENED (MuJoCo 4): the
    # sub-grid below and the prism height test read the widened ones. 3.12
    # widened them for this test only.
    var xmax = ext[0] + margin
    var xmin = ext[1] - margin
    var ymax = ext[2] + margin
    var ymin = ext[3] - margin
    var zmax = ext[4] + margin
    var zmin = ext[5] - margin
    if (
        (xmin > sx)
        or (xmax < -sx)
        or (ymin > sy)
        or (ymax < -sy)
        or (zmin > sz)
        or (zmax < -sb)
    ):
        return 0

    # ── the sub-grid ─────────────────────────────────────────────────────
    var fncol = Scalar[DTYPE](ncol - 1)
    var fnrow = Scalar[DTYPE](nrow - 1)
    var cmin = Int(floor((xmin + sx) / (Scalar[DTYPE](2) * sx) * fncol))
    var cmax = Int(ceil((xmax + sx) / (Scalar[DTYPE](2) * sx) * fncol))
    var rmin = Int(floor((ymin + sy) / (Scalar[DTYPE](2) * sy) * fnrow))
    var rmax = Int(ceil((ymax + sy) / (Scalar[DTYPE](2) * sy) * fnrow))
    if cmin < 0:
        cmin = 0
    if cmax > ncol - 1:
        cmax = ncol - 1
    if rmin < 0:
        rmin = 0
    if rmax > nrow - 1:
        rmax = nrow - 1
    # a box exactly on a grid line touches the cells on both sides (4.1)
    if cmin == cmax:
        if cmin > 0:
            cmin -= 1
        if cmax < ncol - 1:
            cmax += 1
    if rmin == rmax:
        if rmin > 0:
            rmin -= 1
        if rmax < nrow - 1:
            rmax += 1

    var grid = HFieldGrid[DTYPE](adr, nrow, ncol, sx, sy, sz, sb)
    # `mjc_dedupeTol2`: 0.1 % of the smaller radius
    var rmn = rbound1 if rbound1 > rbound2 else rbound2
    if rbound1 > Scalar[DTYPE](0) and rbound2 > Scalar[DTYPE](0):
        rmn = rbound1 if rbound1 < rbound2 else rbound2
    var tol2 = Scalar[DTYPE](1e-3) * rmn * Scalar[DTYPE](1e-3) * rmn
    # `mjc_maxContacts` > 1: anything with a face or an edge
    var several = (
        not multiccd_off and gj_type != GEOM_SPHERE and gj_type != GEOM_ELLIPSOID
    )

    var first = num_contacts
    # the deepest contact no prism would own
    var rej = False
    var rej_d = Scalar[DTYPE](0)
    var rej_px = Scalar[DTYPE](0)
    var rej_py = Scalar[DTYPE](0)
    var rej_pz = Scalar[DTYPE](0)
    var rej_nx = Scalar[DTYPE](0)
    var rej_ny = Scalar[DTYPE](0)
    var rej_nz = Scalar[DTYPE](0)

    # one more turn than there are prisms: the last emits the rejected contact
    # if nothing else was found, through the same lines
    var nr = rmax - rmin
    var ncl = cmax - cmin
    if nr < 0 or ncl < 0:
        nr = 0
        ncl = 0
    var total = 2 * nr * ncl
    for step in range(total + 1):
        var last = step == total
        var r = rmin
        var c = cmin
        var tri = step % 2
        if not last:
            r = rmin + step // (2 * ncl)
            c = cmin + (step // 2) % ncl
        var emit = last and rej and num_contacts == first
        var px = rej_px
        var py = rej_py
        var pz = rej_pz
        var nx = rej_nx
        var ny = rej_ny
        var nz = rej_nz
        var dist = rej_d
        var n0 = num_contacts

        var run = not last and num_contacts < max_contacts
        if run:
            for k in range(3):
                var v = grid.top(hfield_data, r, c, tri, k)
                prism[3 * k + 0] = v[0]
                prism[3 * k + 1] = v[1]
                prism[3 * k + 2] = -sb
                prism[3 * k + 9] = v[0]
                prism[3 * k + 10] = v[1]
                prism[3 * k + 11] = v[2]
            # `mjc_hfieldCellMask`: the prism is all under the geom
            run = not (
                prism[11] < zmin and prism[14] < zmin and prism[17] < zmin
            )
        if run:
            # ⚠ THE PRISM'S "POSITION" IS ITS CENTROID, NOT THE GEOM'S.
            # `mjc_center` special-cases mjGEOM_HFIELD to the mean of the six
            # prism vertices; every other type returns `geom_xpos`. That value
            # seeds GJK's first search direction.
            var pcx = Scalar[DTYPE](0)
            var pcy = Scalar[DTYPE](0)
            var pcz = Scalar[DTYPE](0)
            for v in range(6):
                pcx += prism[v * 3 + 0]
                pcy += prism[v * 3 + 1]
                pcz += prism[v * 3 + 2]
            var wf1 = Array[Scalar[DTYPE], 9](fill=Scalar[DTYPE](0))
            var wf2 = Array[Scalar[DTYPE], 9](fill=Scalar[DTYPE](0))
            var wx = Array[Scalar[DTYPE], 6](fill=Scalar[DTYPE](0))
            var wfi = Array[Int, 6](fill=-1)
            var wf_ok = 0
            var res = gjk_epa_witness[DTYPE, NPRISM=18](
                GEOM_HFIELD,
                pcx / Scalar[DTYPE](6), pcy / Scalar[DTYPE](6),
                pcz / Scalar[DTYPE](6),
                Scalar[DTYPE](0), Scalar[DTYPE](0), Scalar[DTYPE](0),
                Scalar[DTYPE](1),
                Scalar[DTYPE](0), Scalar[DTYPE](0),
                Scalar[DTYPE](0), Scalar[DTYPE](0), Scalar[DTYPE](0),
                mesh_verts, mesh_vert_edgeadr, mesh_edges, 0, 0,
                gj_type,
                lp[0], lp[1], lp[2], lq[0], lq[1], lq[2], lq[3],
                r2, hl2, hx2, hy2, hz2,
                va2, mnv2,
                wf1, wf2, wx, wf_ok, wfi,
                ws, env,
                ccd_tol, ccd_iter, margin, margin,
                prism,
            )
            if wf_ok == 1 and res[0] < margin:
                # the depth of the inflated shapes, as `mjc_ccd` returns it
                var depth = res[0] - margin
                nx = res[4]
                ny = res[5]
                nz = res[6]
                emit = hfield_check_and_project[DTYPE](
                    grid, hfield_data, prism, r, c, tri,
                    gj_type,
                    lp[0], lp[1], lp[2], lq[0], lq[1], lq[2], lq[3],
                    r2, hl2, hx2, hy2, hz2,
                    mesh_verts, mesh_vert_edgeadr, mesh_edges, va2, mnv2,
                    margin, ccd_tol,
                    wf2, wfi, wx, depth, nx, ny, nz,
                )
                dist = margin + depth
                px = Scalar[DTYPE](0.5) * (wx[0] + wx[3])
                py = Scalar[DTYPE](0.5) * (wx[1] + wx[4])
                pz = Scalar[DTYPE](0.5) * (wx[2] + wx[5])
                if not emit and (not rej or dist < rej_d):
                    rej = True
                    rej_d = dist
                    rej_px = px
                    rej_py = py
                    rej_pz = pz
                    rej_nx = nx
                    rej_ny = ny
                    rej_nz = nz
                if emit and several:
                    _ = native_multicontact_contacts[DTYPE, NPRISM=18](
                        env, body_a, body_b,
                        GEOM_HFIELD,
                        Scalar[DTYPE](0), Scalar[DTYPE](0), Scalar[DTYPE](0),
                        Scalar[DTYPE](0), Scalar[DTYPE](0), Scalar[DTYPE](0),
                        Scalar[DTYPE](1),
                        Scalar[DTYPE](0), Scalar[DTYPE](0), Scalar[DTYPE](0),
                        Scalar[DTYPE](0), Scalar[DTYPE](0),
                        rbound1, 0, 0, 0, 0,
                        gj_type,
                        lp[0], lp[1], lp[2], lq[0], lq[1], lq[2], lq[3],
                        hx2, hy2, hz2, r2, hl2,
                        rbound2, va2, mnv2, pa2, pn2,
                        dims,
                        mesh_verts, mesh_polys, mesh_polyvert,
                        mesh_polymap, mesh_vert_polymap,
                        wf1, wf2, -nx, -ny, -nz, wfi,
                        dist, margin,
                        contact_friction, contact_friction_spin,
                        contact_friction_roll, contact_condim,
                        # the record's normal is minus the query's when the
                        # field is geom i, which is `nsign`
                        nsign > Scalar[DTYPE](0),
                        contacts, ws, env, num_contacts,
                        gap,
                        prism=prism,
                    )
        if emit and num_contacts == n0 and num_contacts < max_contacts:
            var o = num_contacts * CONTACT_SIZE
            contacts[env, o + CONTACT_IDX_BODY_A] = Scalar[DTYPE](body_a)
            contacts[env, o + CONTACT_IDX_BODY_B] = Scalar[DTYPE](body_b)
            contacts[env, o + CONTACT_IDX_POS_X] = px
            contacts[env, o + CONTACT_IDX_POS_Y] = py
            contacts[env, o + CONTACT_IDX_POS_Z] = pz
            contacts[env, o + CONTACT_IDX_NX] = nsign * nx
            contacts[env, o + CONTACT_IDX_NY] = nsign * ny
            contacts[env, o + CONTACT_IDX_NZ] = nsign * nz
            contacts[env, o + CONTACT_IDX_DIST] = dist
            contacts[env, o + CONTACT_IDX_INCLUDEMARGIN] = margin - gap
            contacts[env, o + CONTACT_IDX_FRICTION] = contact_friction
            contacts[env, o + CONTACT_IDX_FRICTION_SPIN] = contact_friction_spin
            contacts[env, o + CONTACT_IDX_FRICTION_ROLL] = contact_friction_roll
            contacts[env, o + CONTACT_IDX_CONDIM] = Scalar[DTYPE](
                contact_condim
            )
            num_contacts += 1
        if num_contacts > n0:
            # the field's frame -> the world's, then merge
            for k in range(n0, num_contacts):
                var o = k * CONTACT_SIZE
                var wp = quat_rotate[DTYPE](
                    q1x, q1y, q1z, q1w,
                    _hf_at[DTYPE](contacts, env, k, CONTACT_IDX_POS_X),
                    _hf_at[DTYPE](contacts, env, k, CONTACT_IDX_POS_Y),
                    _hf_at[DTYPE](contacts, env, k, CONTACT_IDX_POS_Z),
                )
                var wn = quat_rotate[DTYPE](
                    q1x, q1y, q1z, q1w,
                    _hf_at[DTYPE](contacts, env, k, CONTACT_IDX_NX),
                    _hf_at[DTYPE](contacts, env, k, CONTACT_IDX_NY),
                    _hf_at[DTYPE](contacts, env, k, CONTACT_IDX_NZ),
                )
                contacts[env, o + CONTACT_IDX_POS_X] = wp[0] + p1x
                contacts[env, o + CONTACT_IDX_POS_Y] = wp[1] + p1y
                contacts[env, o + CONTACT_IDX_POS_Z] = wp[2] + p1z
                contacts[env, o + CONTACT_IDX_NX] = wn[0]
                contacts[env, o + CONTACT_IDX_NY] = wn[1]
                contacts[env, o + CONTACT_IDX_NZ] = wn[2]
                contacts[env, o + HF_SLOT_PRISM] = Scalar[DTYPE](
                    (r * (ncol - 1) + c) * 2 + tri
                )
            num_contacts = _hf_merge[DTYPE](
                contacts, env, first, n0, num_contacts,
                r, c, tri, ncol - 1, tol2,
            )
    if num_contacts - first > HF_MAX_POINTS:
        num_contacts = _hf_reduce[DTYPE](contacts, env, first, num_contacts)
    return num_contacts - first
