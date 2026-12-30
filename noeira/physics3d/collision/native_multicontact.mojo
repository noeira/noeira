"""Native multi-point contact for {BOX, MESH} x MESH — MuJoCo's `multicontact`.

Port of `references/mujoco-3.11.0/src/engine/engine_collision_gjk.c:2111`
(`multicontact`) and the helpers it calls: `polygonClip` (:1620),
`polygonQuad` (:1533), `boxNormals` (:1906), `boxEdgeNormals` (:1961),
`boxFace` (:2000), `meshNormals` (:1769), `meshEdgeNormals` (:1834),
`meshFace` (:2050), `alignedFaces` (:2067), `alignedFaceEdge` (:2083),
`simplexDim` (:2099).

WHAT IT DOES. EPA hands back ONE point plus the face of the Minkowski polytope
it came from. That face's three vertices are each the difference of a support
point on geom1 and one on geom2; how many DISTINCT support points each geom
contributed says whether that geom is touching with a vertex (1), an edge (2)
or a face (3). Given that, the actual face polygon is recovered on each geom
and the two are clipped against each other. A cube resting on a mesh goes from
1 point to 4.

⚠ WHICH PAIRS. `maxContacts` (`engine_collision_convex.c:843`) returns 4 when
BOTH geoms are box-or-mesh, and `mjc_Convex` then takes an EARLY RETURN past
the perturbation loop into this. BOX x BOX never arrives — it dispatches to
`mjc_BoxBox` (`engine_collision_driver.c:53`), which is ported separately and
exactly. MESH x {CYLINDER, CAPSULE} never arrives either — only one of those is
box-or-mesh, so `maxContacts` is 1 and they take the perturbation loop in
`multi_ccd.mojo`. So the set here is BOX x MESH, MESH x BOX and MESH x MESH.

⚠ `maxContacts` RETURNS 1 IF EITHER GEOM HAS A NONZERO MARGIN, before it looks
at types at all. A margin geom therefore keeps its single point in the
reference, and the caller must not route it here.

⚠ THIS REPLACES THE EPA POINT, IT DOES NOT EXTEND IT. `status->nx` is
overwritten by `polygonClip`. When no pair of faces lines up the routine
returns without touching it and the single EPA point stands. So the caller
emits the single point only when this returns 0.

⚠ THE CONTACT NORMAL COMES FROM THE FACE, NOT FROM EPA, and that is a
measurable difference rather than a detail. `mjc_penetration` builds each row's
normal as `normalize(x1 - x2)`, and for these rows `x1 = x2 - approx_dir` with
`approx_dir` the exact FACE normal scaled by the depth — so the normal is the
polygon's, to machine precision. Measured before this landed: our EPA normal
differed from MuJoCo's by up to 1.6e-3 on every mesh group of
`test_mesh_manifold_vs_mujoco`, and that gap is this.
"""

from std.math import sqrt, abs

from layout import TileTensor, TensorLayout

from ..constants import (
    GEOM_BOX, GEOM_MESH, GEOM_CYLINDER, GEOM_CAPSULE, GEOM_PLANE,
)
from ..kinematics.quat_math import quat_rotate, quat_rotate_inverse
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
    MODEL_MESH_POLY_SIZE,
    MESH_POLY_IDX_VERTADR,
    MESH_POLY_IDX_VERTNUM,
    MESH_POLY_IDX_NX,
    MESH_POLY_IDX_NY,
    MESH_POLY_IDX_NZ,
)
from ..fields import DimsLike
from .ccd_workspace import CCD_WS_SPX2
from .ccd_workspace import (
    MC_MAX_POLYVERT,
    MC_MAX_DEG,
    MC_CLIP_CAP,
    MC_WS_FACE1,
    MC_WS_FACE2,
    MC_WS_OUT,
    MC_WS_POLY,
    MC_WS_CLIPPED,
    MC_WS_PN,
    MC_WS_PD,
    MC_WS_ODIST,
)

# `mjFACE_TOL` / `mjEDGE_TOL` (`engine_collision_gjk.h:41-43`, **3.12**).
# FACE_TOL is a cosine — two face normals count as opposed when their dot is
# below -0.996, i.e. within 5.1 deg of antiparallel — and EDGE_TOL is the
# matching sine for the perpendicularity test.
#
# ⚠⚠ THESE MOVED IN MuJoCo 3.12 (commit 2444defc, "multiccd with arbitrarily
# large meshes"): 3.10 and 3.11 carry 0.99999872 / 0.00159999931 (0.09 deg),
# and this file carried those until 2026-09-08. The runtime pixi ships is
# 3.12, so at the old values a pair of faces 0.1-5 deg off antiparallel got
# a four-point manifold from the reference and the single EPA point from us.
# Found on the Unitree G1: torso_link against right_shoulder_yaw_link during
# an arm swing, MuJoCo 4 contacts / ours 1, 2.5e-3 rad off after one control
# step where the floor contacts on the same body were exact. Nothing on the
# Menagerie board ever put two faces in that band, which is why 85/85 held.
# `docs/PHYSICS3D_CONTACT_FIDELITY_REASSEMBLE5.md` §11.8.10 tightened the OLD
# value as a control and is superseded here.
comptime MC_FACE_TOL: Float64 = 0.996
comptime MC_EDGE_TOL: Float64 = 0.0888

# ⚠ `MC_MAX_POLYVERT` / `MC_MAX_DEG` / `MC_CLIP_CAP` NOW LIVE IN
# `ccd_workspace.mojo`, beside the workspace row they size. MuJoCo carries the
# equivalents (`npolygonmax` / `nmeshdegmax`) as RUNTIME MODEL FIELDS and has
# no cap at all; ours are comptime because the row offsets have to be.
#
# ⚠⚠ EXCEEDING EITHER IS A LOST MANIFOLD, AND IT USED TO BE SILENT. `_mesh_face`
# returns 0 past the cap, which is this routine's own "the features do not line
# up" answer, so the caller emitted the single EPA point — the reference's own
# fallback, reached for a reason the reference does not have. At the previous
# values of 16 and 16 that hit 47 of Menagerie's 59 mesh-bearing scenes on
# polygon width and 39 on vertex degree; the tree's worst are robotiq_2f85's
# 144-vertex face and flexiv_rizon4's degree-47 vertex. kinova_gen3, which
# interpenetrates two 31- and 29-vertex faces at its own keyframe, was
# 4.4e-02 from MuJoCo at step one and 5.7e-12 once they fit.
#
# ⚠ METAL USED TO SET THE CEILING AND NO LONGER DOES. These arrays were
# per-thread stack in the collision kernel, and bisection put the largest
# compiling pair at (56, 48). The `MC_MAX_POLYVERT`-sized ones now live in
# `d.ccd_ws` — MuJoCo's own storage class for exactly this — so the width axis
# is free. The `MC_MAX_DEG`-sized ones (`n1`/`n2`/`idx1`/`idx2`/`endverts`,
# ~4.2 KB) stay on the stack: 48 already covers every vertex degree in the
# tree, so that axis never needed unlocking.
#
# ⚠ THE COST IS THE WORK, NOT THE BUFFERS. A pair that never reaches the
# manifold path never touches them: measured across a 10x raise, barkour
# 106.1 -> 105.7 us/step and spot 115.7 -> 115.5, interleaved, min of 3.
# kinova pays 55.4 -> 70.8 because it now clips a manifold and solves four
# rows.
#
# ⚠ AN EARLIER COMMENT HERE CLAIMED THESE WERE "CHECKED AT MODEL BUILD". They
# were not. `parser/fields_build.mojo` now prints the widest polygon and the
# busiest vertex whenever a model passes either — a print and not a raise,
# because unlike a missing hull this degrades to a working simulation and
# refusing to load a third-party model over it would be worse.
# See `tests/physics3d/test_multicontact_polygon_caps_vs_mujoco.mojo`.

# ⚠⚠ ON since `8b55a978`, and exact. The kill switch stays for ABLATION.
#
# It landed OFF (`aca8c509`) so the code was preserved and kept COMPILING — a
# branch behind `comptime if False` is uncompiled code, which is how this repo
# lost a GPU path once already (`feedback_ungated_generic_is_uncompiled_code`).
# That is why the flag is read in a RUNTIME boolean and not a `comptime if`:
# the whole routine is type-checked and codegen'd either way, and flipping this
# to False for an A/B costs a rebuild, not a repair.
#
# `8b55a978` turned it on. What `test_mesh_manifold_vs_mujoco` measures with it
# ON (160 poses x 5 groups) — point counts EXACT on all five, against the ~40%
# shortfall and the |dn| ~ 2.0 reversals it showed before:
#
#     group                MuJoCo   ours   cnt!=   worst|dn|
#     mesh(cube) x box       321     321     0      5.5e-15
#     box x mesh(cube)       339     339     0      2.8e-13
#     mesh(cube) x mesh      336     336     0      6.3e-13
#     mesh(hex)  x box       333     333     0      7.8e-13
#     mesh(hex)  x mesh      329     329     0      9.8e-13
#
# The three defects behind the old numbers were a flat offset indexing a 2-D
# `mesh_polys` (polygon 3 read row 15, so every normal was garbage), our pair
# order not being `mj_collideGeoms`' `type1 <= type2` (BOX before MESH), and
# the witness pair `(x1, x2)` not swapping with the operands — `dir = x2 - x1`
# is a SIGNED input to `boxNormals2`, not just a magnitude.
#
# ⚠ ALL THREE WERE FOUND BY INSTRUMENTING THE LIVE CALL, and every a-priori
# hypothesis was wrong. If this path regresses, reach for `MC_DEBUG` below
# before the reference — three defects in this arc were "fixed" at inferred
# locations and changed nothing. See
# `feedback_confirm_the_code_under_test_actually_runs`.
comptime MC_ENABLED: Bool = True

comptime SPEC_OUT: Int = CCD_WS_SPX2
"""Where the `SPEC` form of `native_multicontact_contacts` returns its points
in the CCD workspace row: seven floats a point, four points at most."""

# Debug tracing for the arc above. CPU only (a Metal kernel cannot `print`), and
# off in every committed state — it is here so the NEXT person instruments the
# live call instead of re-deriving the branch from the reference, which is what
# produced the wrong numbers in the first place.
comptime MC_DEBUG: Bool = False

# Dumps the full clipped ring before the quad pruner. This is what proved the
# manifold residual is a PRUNER TIE-BREAK and not a clip defect: MuJoCo's four
# emitted points are vertices of the very ring we compute, it just keeps a
# different four of them. Leave it here — the ring is the only thing that
# distinguishes "we clipped differently" from "we pruned differently".
comptime MC_DEBUG_RING: Bool = False


@always_inline
def _wr[
    DTYPE: DType, L_WS: TensorLayout
](
    ws: TileTensor[DTYPE, L_WS, MutAnyOrigin], wrow: Int, i: Int
) -> Scalar[DTYPE]:
    """One slot of the CCD workspace row.

    `rebind` because a `LayoutTensor`'s element type is only provably
    `Scalar[DTYPE]` once its layout is concrete, and `L_WS` is a parameter
    here. Reads go through this; writes stay spelled out at the site so the
    slot being written is visible. See `ccd_workspace.mojo`.
    """
    return rebind[Scalar[DTYPE]](ws[wrow, i])


@always_inline
def _wv[
    DTYPE: DType, L_WS: TensorLayout
](
    ws: TileTensor[DTYPE, L_WS, MutAnyOrigin],
    wrow: Int,
    off: Int,
    i: Int,
    k: Int,
) -> Scalar[DTYPE]:
    """Component `k` of vertex `i` of the polygon buffer at `off`."""
    return rebind[Scalar[DTYPE]](ws[wrow, off + i * 3 + k])


@always_inline
def _dot3[
    DTYPE: DType
](
    ax: Scalar[DTYPE], ay: Scalar[DTYPE], az: Scalar[DTYPE],
    bx: Scalar[DTYPE], by: Scalar[DTYPE], bz: Scalar[DTYPE],
) -> Scalar[DTYPE]:
    return ax * bx + ay * by + az * bz


@always_inline
def _same_point[
    DTYPE: DType
](
    ax: Scalar[DTYPE], ay: Scalar[DTYPE], az: Scalar[DTYPE],
    bx: Scalar[DTYPE], by: Scalar[DTYPE], bz: Scalar[DTYPE],
    scale: Scalar[DTYPE],
) -> Bool:
    """Do two support points come from the SAME vertex of their geom?

    MuJoCo compares support INDICES (`w->index1 == pt->verts[i].index1`), which
    it can because its polytope vertices carry them. Threading two more ints
    through every simplex and polytope slot here would add runtime-indexed
    per-thread arrays to the GPU path, which is the family that produced defect
    27; comparing POSITIONS is equivalent for the only geom types that reach
    this file. Box corners and mesh vertices are a discrete set, the support
    function returns the stored vertex verbatim, and it is deterministic — so
    the same vertex gives bit-identical coordinates and a different vertex is
    separated by a real edge length. The threshold is relative to the geom, not
    absolute: these are metres, and one epsilon cannot serve a 3 cm gripper and
    a 1 m table.
    """
    var dx = ax - bx
    var dy = ay - by
    var dz = az - bz
    var eps = scale * Scalar[DTYPE](1e-9)
    return dx * dx + dy * dy + dz * dz <= eps * eps


@always_inline
def _to_local[
    DTYPE: DType
](
    px: Scalar[DTYPE], py: Scalar[DTYPE], pz: Scalar[DTYPE],
    gx: Scalar[DTYPE], gy: Scalar[DTYPE], gz: Scalar[DTYPE],
    qx: Scalar[DTYPE], qy: Scalar[DTYPE], qz: Scalar[DTYPE],
    qw: Scalar[DTYPE],
) -> Tuple[Scalar[DTYPE], Scalar[DTYPE], Scalar[DTYPE]]:
    """World point -> the geom's local frame."""
    var r = quat_rotate_inverse[DTYPE](qx, qy, qz, qw, px - gx, py - gy, pz - gz)
    return (r[0], r[1], r[2])


@always_inline
def _box_corner_index[
    DTYPE: DType
](lx: Scalar[DTYPE], ly: Scalar[DTYPE], lz: Scalar[DTYPE]) -> Int:
    """MuJoCo's box corner numbering, recovered from a local-frame position.

    `boxNormals` reads corner ids as a bitmask — `v1 & 1` is +x, `& 2` is +y,
    `& 4` is +z (`engine_collision_gjk.c:1912`) — and `boxEdgeNormals` builds
    the corner back from the same bits. So the id is exactly the sign pattern.
    """
    var i = 0
    if lx > Scalar[DTYPE](0):
        i += 1
    if ly > Scalar[DTYPE](0):
        i += 2
    if lz > Scalar[DTYPE](0):
        i += 4
    return i


@always_inline
def _mesh_vertex_index[
    DTYPE: DType,
    L_MESH_VERTS: TensorLayout](
    lx: Scalar[DTYPE], ly: Scalar[DTYPE], lz: Scalar[DTYPE],
    mesh_verts: TileTensor[DTYPE, L_MESH_VERTS, MutAnyOrigin],
    vert_adr: Int, num_verts: Int,
) -> Int:
    """Nearest hull vertex to a local-frame support point, or -1 if none.

    The support point IS one of these vertices, so this is an identity lookup
    written as a search. ⚠ IT IS NOW ONLY A FALLBACK: EPA carries each
    vertex's support index (GJK's simplex included) and `gjk_epa_witness`
    hands the winning face's out as `wfi`, so for a mesh this runs only if an
    index is missing. Measured on so101_tower at 1024 lanes (RTX 5090,
    2026-09-26) one pass of these scans was ~1.08 ms of a 2.23 ms collision
    launch — a serial walk over thousands of hull vertices.
    """
    var best = -1
    var bestd = Scalar[DTYPE](1e30)
    for i in range(num_verts):
        var dx = rebind[Scalar[DTYPE]](mesh_verts[vert_adr + i, 0]) - lx
        var dy = rebind[Scalar[DTYPE]](mesh_verts[vert_adr + i, 1]) - ly
        var dz = rebind[Scalar[DTYPE]](mesh_verts[vert_adr + i, 2]) - lz
        var d = dx * dx + dy * dy + dz * dz
        if d < bestd:
            bestd = d
            best = i
    return best


@always_inline
def _area4[
    DTYPE: DType
](
    ax: Scalar[DTYPE], ay: Scalar[DTYPE], az: Scalar[DTYPE],
    bx: Scalar[DTYPE], by: Scalar[DTYPE], bz: Scalar[DTYPE],
    cx: Scalar[DTYPE], cy: Scalar[DTYPE], cz: Scalar[DTYPE],
    dx: Scalar[DTYPE], dy: Scalar[DTYPE], dz: Scalar[DTYPE],
) -> Scalar[DTYPE]:
    """`area4` — area of the quadrilateral (a, b, c, d): `0.5 |(a - c) x (b - d)|`.

    MuJoCo 3.13's form (`67562d95f`). 3.12 summed two cross products of the
    sides, `0.5 |ad x db + bc x ca|`: the same area on paper, another rounding,
    and the pruner compares areas with `<=`.
    """
    var cax = ax - cx
    var cay = ay - cy
    var caz = az - cz
    var dbx = bx - dx
    var dby = by - dy
    var dbz = bz - dz
    var gx = cay * dbz - caz * dby
    var gy = caz * dbx - cax * dbz
    var gz = cax * dby - cay * dbx
    return Scalar[DTYPE](0.5) * sqrt(gx * gx + gy * gy + gz * gz)


@always_inline
def _plane_normal[
    DTYPE: DType
](
    v1x: Scalar[DTYPE], v1y: Scalar[DTYPE], v1z: Scalar[DTYPE],
    v2x: Scalar[DTYPE], v2y: Scalar[DTYPE], v2z: Scalar[DTYPE],
    nx: Scalar[DTYPE], ny: Scalar[DTYPE], nz: Scalar[DTYPE],
) -> Tuple[Scalar[DTYPE], Scalar[DTYPE], Scalar[DTYPE], Scalar[DTYPE]]:
    """`planeNormal` — the clipping plane through edge (v1, v2), returns (n, d).

    Normalised, as the reference has it since 3.11 ("normalize isn't needed
    (cancelled out), but done to avoid asymmetric rounding later on"): it sets
    the scale of `halfspace`'s fixed `-mjMINVAL`.
    """
    var d1x = v2x - v1x
    var d1y = v2y - v1y
    var d1z = v2z - v1z
    # v3 = v1 + n, so diff2 = n
    var rx = d1y * nz - d1z * ny
    var ry = d1z * nx - d1x * nz
    var rz = d1x * ny - d1y * nx
    var rn = sqrt(rx * rx + ry * ry + rz * rz)
    if rn < Scalar[DTYPE](1e-15):
        rx = Scalar[DTYPE](1)
        ry = Scalar[DTYPE](0)
        rz = Scalar[DTYPE](0)
    else:
        rx /= rn
        ry /= rn
        rz /= rn
    return (rx, ry, rz, rx * v1x + ry * v1y + rz * v1z)


@always_inline
def _polygon_quad[
    DTYPE: DType, L_WS: TensorLayout
](
    ws: TileTensor[DTYPE, L_WS, MutAnyOrigin],
    wrow: Int,
    nvert: Int,
    mut r0: Int, mut r1: Int, mut r2: Int, mut r3: Int,
):
    """`polygonQuad` — prune a polygon to its maximum-area convex quadrilateral.

    The reference walks four POINTERS around the ring; this walks four INDICES
    and `next` is `(i + 1) % nvert`. The outer `for (; a < end; a += 3)` becomes
    a loop over the starting index.

    The four indices stay distinct and in cyclic order: MuJoCo 4.2
    (`b289e9261`). Until 4.1 only `b` was kept off `a`, after the fact, and an
    index could step onto the next: two of the four contacts were one point.
    """
    var a = 0
    var b = 1
    var c = 2
    var d = 3
    r0 = a
    r1 = b
    r2 = c
    r3 = d
    var m = _area4[DTYPE](
        _wv(ws, wrow, MC_WS_POLY, a, 0), _wv(ws, wrow, MC_WS_POLY, a, 1), _wv(ws, wrow, MC_WS_POLY, a, 2),
        _wv(ws, wrow, MC_WS_POLY, b, 0), _wv(ws, wrow, MC_WS_POLY, b, 1), _wv(ws, wrow, MC_WS_POLY, b, 2),
        _wv(ws, wrow, MC_WS_POLY, c, 0), _wv(ws, wrow, MC_WS_POLY, c, 1), _wv(ws, wrow, MC_WS_POLY, c, 2),
        _wv(ws, wrow, MC_WS_POLY, d, 0), _wv(ws, wrow, MC_WS_POLY, d, 1), _wv(ws, wrow, MC_WS_POLY, d, 2),
    )
    for _a in range(nvert):
        if b == a:
            b = (b + 1) % nvert
            if c == b:
                c = (c + 1) % nvert
                if d == c:
                    d = (d + 1) % nvert
        while True:
            var dn = (d + 1) % nvert
            if dn == a:
                break
            var mn = _area4[DTYPE](
                _wv(ws, wrow, MC_WS_POLY, a, 0), _wv(ws, wrow, MC_WS_POLY, a, 1), _wv(ws, wrow, MC_WS_POLY, a, 2),
                _wv(ws, wrow, MC_WS_POLY, b, 0), _wv(ws, wrow, MC_WS_POLY, b, 1), _wv(ws, wrow, MC_WS_POLY, b, 2),
                _wv(ws, wrow, MC_WS_POLY, c, 0), _wv(ws, wrow, MC_WS_POLY, c, 1), _wv(ws, wrow, MC_WS_POLY, c, 2),
                _wv(ws, wrow, MC_WS_POLY, dn, 0), _wv(ws, wrow, MC_WS_POLY, dn, 1), _wv(ws, wrow, MC_WS_POLY, dn, 2),
            )
            if mn <= m:
                break
            m = mn
            d = dn
            r0 = a
            r1 = b
            r2 = c
            r3 = d
            while True:
                var cn = (c + 1) % nvert
                if cn == d:
                    break
                var mc = _area4[DTYPE](
                    _wv(ws, wrow, MC_WS_POLY, a, 0), _wv(ws, wrow, MC_WS_POLY, a, 1), _wv(ws, wrow, MC_WS_POLY, a, 2),
                    _wv(ws, wrow, MC_WS_POLY, b, 0), _wv(ws, wrow, MC_WS_POLY, b, 1), _wv(ws, wrow, MC_WS_POLY, b, 2),
                    _wv(ws, wrow, MC_WS_POLY, cn, 0), _wv(ws, wrow, MC_WS_POLY, cn, 1), _wv(ws, wrow, MC_WS_POLY, cn, 2),
                    _wv(ws, wrow, MC_WS_POLY, d, 0), _wv(ws, wrow, MC_WS_POLY, d, 1), _wv(ws, wrow, MC_WS_POLY, d, 2),
                )
                if mc <= m:
                    break
                m = mc
                c = cn
                r0 = a
                r1 = b
                r2 = c
                r3 = d
            while True:
                var bn = (b + 1) % nvert
                if bn == c:
                    break
                var mb = _area4[DTYPE](
                    _wv(ws, wrow, MC_WS_POLY, a, 0), _wv(ws, wrow, MC_WS_POLY, a, 1), _wv(ws, wrow, MC_WS_POLY, a, 2),
                    _wv(ws, wrow, MC_WS_POLY, bn, 0), _wv(ws, wrow, MC_WS_POLY, bn, 1), _wv(ws, wrow, MC_WS_POLY, bn, 2),
                    _wv(ws, wrow, MC_WS_POLY, c, 0), _wv(ws, wrow, MC_WS_POLY, c, 1), _wv(ws, wrow, MC_WS_POLY, c, 2),
                    _wv(ws, wrow, MC_WS_POLY, d, 0), _wv(ws, wrow, MC_WS_POLY, d, 1), _wv(ws, wrow, MC_WS_POLY, d, 2),
                )
                if mb <= m:
                    break
                m = mb
                b = bn
                r0 = a
                r1 = b
                r2 = c
                r3 = d
        a += 1


@always_inline
def _polygon_clip[
    DTYPE: DType, L_WS: TensorLayout, PLANE: Bool = False
](
    ws: TileTensor[DTYPE, L_WS, MutAnyOrigin],
    wrow: Int,
    # ⚠ THE TWO FACES ARRIVE AS OFFSETS, NOT AS FIXED REGIONS, because the
    # caller swaps their roles: the edge/face branches clip face1 against
    # face2 and the face/face branch the other way round. Pinning each to its
    # own region would need a copy at one of the call sites.
    o_face1: Int,
    nface1: Int,
    o_face2: Int,
    nface2: Int,
    nx: Scalar[DTYPE], ny: Scalar[DTYPE], nz: Scalar[DTYPE],
    max_contacts: Int,
    # what is left of the pair's margin to apply: a clipped vertex this far
    # above the clipping face is still a contact (MuJoCo 3.17)
    margin: Scalar[DTYPE],
) -> Int:
    """`polygonClip` — Sutherland-Hodgman clip of face2 against face1.

    Writes the clipped polygon's vertices (MuJoCo's `status->x2`) into `out`
    and returns how many there are; the caller derives `x1` by subtracting the
    contact direction. Returns 0 when the clip is empty or the clipping face is
    not at least a triangle.

    ⚠ AN EDGE (`nface2 == 2`) HAS ITS OWN ROUTINE, `_edge_clip`: MuJoCo 4.2
    (`4cafa81bf`). Until 4.1 it was clipped as a two-sided polygon, whose
    collinear points were then reduced to the two most distant, and an edge
    that kept one point gave it twice.
    """
    # `PLANE` (the speculative manifold only): `nface1 == 0` is an infinite
    # plane through the point at `o_face1` — nothing to clip against, the
    # whole of face2 is kept and measured from it.
    comptime if PLANE:
        if nface1 != 0 and nface1 < 3:
            return 0
    else:
        if nface1 < 3:
            return 0

    # `poly`, `clipped`, `pn` and `pd` are REGIONS OF THE CALLER'S WORKSPACE
    # ROW, not locals — together with `face1`/`face2`/`out` they are 28 floats
    # per `MC_MAX_POLYVERT`, and a per-thread stack that size is what pinned
    # the cap at 56. Every slot is written before it is read within one call,
    # so nothing has to clear them. See `ccd_workspace.mojo`.

    # One clipping plane per edge of face1.
    for i in range(nface1):
        var j = 0 if i == nface1 - 1 else i + 1
        var r = _plane_normal[DTYPE](
            _wv(ws, wrow, o_face1, i, 0), _wv(ws, wrow, o_face1, i, 1), _wv(ws, wrow, o_face1, i, 2),
            _wv(ws, wrow, o_face1, j, 0), _wv(ws, wrow, o_face1, j, 1), _wv(ws, wrow, o_face1, j, 2),
            nx, ny, nz,
        )
        ws[wrow, MC_WS_PN + i * 3 + 0] = r[0]
        ws[wrow, MC_WS_PN + i * 3 + 1] = r[1]
        ws[wrow, MC_WS_PN + i * 3 + 2] = r[2]
        ws[wrow, MC_WS_PD + i] = r[3]

    var npolygon = nface2
    for i in range(nface2):
        ws[wrow, MC_WS_POLY + i * 3 + 0] = _wv(ws, wrow, o_face2, i, 0)
        ws[wrow, MC_WS_POLY + i * 3 + 1] = _wv(ws, wrow, o_face2, i, 1)
        ws[wrow, MC_WS_POLY + i * 3 + 2] = _wv(ws, wrow, o_face2, i, 2)

    for e in range(nface1):
        var nclipped = 0
        for i in range(npolygon):
            var iq = i + 1 if i < npolygon - 1 else 0
            var px = _wv(ws, wrow, MC_WS_POLY, i, 0)
            var py = _wv(ws, wrow, MC_WS_POLY, i, 1)
            var pz = _wv(ws, wrow, MC_WS_POLY, i, 2)
            var qx = _wv(ws, wrow, MC_WS_POLY, iq, 0)
            var qy = _wv(ws, wrow, MC_WS_POLY, iq, 1)
            var qz = _wv(ws, wrow, MC_WS_POLY, iq, 2)

            # `halfspace`: is the point on the inner side of this edge plane?
            var ax = _wv(ws, wrow, o_face1, e, 0)
            var ay = _wv(ws, wrow, o_face1, e, 1)
            var az = _wv(ws, wrow, o_face1, e, 2)
            var enx = _wv(ws, wrow, MC_WS_PN, e, 0)
            var eny = _wv(ws, wrow, MC_WS_PN, e, 1)
            var enz = _wv(ws, wrow, MC_WS_PN, e, 2)
            var in1 = _dot3[DTYPE](
                px - ax, py - ay, pz - az, enx, eny, enz
            ) > Scalar[DTYPE](-1e-15)
            var in2 = _dot3[DTYPE](
                qx - ax, qy - ay, qz - az, enx, eny, enz
            ) > Scalar[DTYPE](-1e-15)

            if not in1 and not in2:
                continue

            if in1 and in2:
                if nclipped < MC_CLIP_CAP:
                    ws[wrow, MC_WS_CLIPPED + nclipped * 3 + 0] = qx
                    ws[wrow, MC_WS_CLIPPED + nclipped * 3 + 1] = qy
                    ws[wrow, MC_WS_CLIPPED + nclipped * 3 + 2] = qz
                    nclipped += 1
                continue

            # Where PQ crosses the clipping edge's plane, kept only when it
            # lands inside the segment. MuJoCo 4.0 (`3bbf510d4`) takes it from
            # the two signed distances to the plane, `t = dP / (dP - dQ)`,
            # both measured from the edge's own vertex; until 3.17 it was
            # `(pd - n.P) / (n.PQ)`, which subtracts two numbers the size of
            # the scene's coordinates.
            var abx = qx - px
            var aby = qy - py
            var abz = qz - pz
            var dist_p = _dot3[DTYPE](px - ax, py - ay, pz - az, enx, eny, enz)
            var dist_q = _dot3[DTYPE](qx - ax, qy - ay, qz - az, enx, eny, enz)
            var den = dist_p - dist_q
            if den != Scalar[DTYPE](0):
                var t = dist_p / den
                # in [0, 1], less the end that is kept as Q or was kept as the
                # Q of the edge before (4.2, `4cafa81bf`)
                if t < Scalar[DTYPE](0):
                    t = Scalar[DTYPE](0)
                if t > Scalar[DTYPE](1):
                    t = Scalar[DTYPE](1)
                if t > Scalar[DTYPE](0) if in1 else t < Scalar[DTYPE](1):
                    if nclipped < MC_CLIP_CAP:
                        ws[wrow, MC_WS_CLIPPED + nclipped * 3 + 0] = px + t * abx
                        ws[wrow, MC_WS_CLIPPED + nclipped * 3 + 1] = py + t * aby
                        ws[wrow, MC_WS_CLIPPED + nclipped * 3 + 2] = pz + t * abz
                        nclipped += 1

            if in2:
                if nclipped < MC_CLIP_CAP:
                    ws[wrow, MC_WS_CLIPPED + nclipped * 3 + 0] = qx
                    ws[wrow, MC_WS_CLIPPED + nclipped * 3 + 1] = qy
                    ws[wrow, MC_WS_CLIPPED + nclipped * 3 + 2] = qz
                    nclipped += 1

        for k in range(nclipped * 3):
            ws[wrow, MC_WS_POLY + k] = _wr(ws, wrow, MC_WS_CLIPPED + k)
        npolygon = nclipped

    if npolygon < 1:
        return 0

    # 3.12: prune the clipped vertices with POSITIVE distance from the
    # clipping face (`polygonClip`, "prune out vertices with positive
    # distance from the face") — a clipped vertex above face1's plane is
    # separated along the normal and is not a witness. 3.10 kept them and
    # gave every point the EPA depth; the reference now drops them and gives
    # each survivor its own signed plane distance (`witnessOnFace`), which
    # `MC_WS_ODIST` carries out alongside `MC_WS_OUT`.
    var f0x = _wv(ws, wrow, o_face1, 0, 0)
    var f0y = _wv(ws, wrow, o_face1, 0, 1)
    var f0z = _wv(ws, wrow, o_face1, 0, 2)
    var nkeep = 0
    for i in range(npolygon):
        var di = _dot3[DTYPE](
            _wv(ws, wrow, MC_WS_POLY, i, 0) - f0x,
            _wv(ws, wrow, MC_WS_POLY, i, 1) - f0y,
            _wv(ws, wrow, MC_WS_POLY, i, 2) - f0z,
            nx, ny, nz,
        )
        if di <= margin:
            if nkeep != i:
                ws[wrow, MC_WS_POLY + nkeep * 3 + 0] = _wv(ws, wrow, MC_WS_POLY, i, 0)
                ws[wrow, MC_WS_POLY + nkeep * 3 + 1] = _wv(ws, wrow, MC_WS_POLY, i, 1)
                ws[wrow, MC_WS_POLY + nkeep * 3 + 2] = _wv(ws, wrow, MC_WS_POLY, i, 2)
            nkeep += 1
    npolygon = nkeep
    if npolygon < 1:
        return 0

    comptime if MC_DEBUG_RING:
        print("  [ring] npolygon =", npolygon, " nface1 =", nface1,
              " nface2 =", nface2)
        for i in range(npolygon):
            print("    [ring] v", i, "=", _wv(ws, wrow, MC_WS_POLY, i, 0),
                  _wv(ws, wrow, MC_WS_POLY, i, 1), _wv(ws, wrow, MC_WS_POLY, i, 2))

    # More than a quad, and only four rows are wanted: keep the largest quad.
    if max_contacts < 5 and npolygon > 4:
        var r0 = 0
        var r1 = 0
        var r2 = 0
        var r3 = 0
        _polygon_quad[DTYPE](ws, wrow, npolygon, r0, r1, r2, r3)
        _emit_out[DTYPE](ws, wrow, 0, r0, f0x, f0y, f0z, nx, ny, nz)
        _emit_out[DTYPE](ws, wrow, 1, r1, f0x, f0y, f0z, nx, ny, nz)
        _emit_out[DTYPE](ws, wrow, 2, r2, f0x, f0y, f0z, nx, ny, nz)
        _emit_out[DTYPE](ws, wrow, 3, r3, f0x, f0y, f0z, nx, ny, nz)
        return 4

    # "no pruning needed (cap to max contacts)": MuJoCo 3.16 caps at the
    # pair's own count (`dcdfe84a4`), 2 for a capsule pair; until 3.15 the cap
    # was the size of the status arrays.
    if npolygon > max_contacts:
        npolygon = max_contacts
    for i in range(npolygon):
        _emit_out[DTYPE](ws, wrow, i, i, f0x, f0y, f0z, nx, ny, nz)
    return npolygon


@always_inline
def _edge_clip[
    DTYPE: DType, L_WS: TensorLayout, PLANE: Bool = False
](
    ws: TileTensor[DTYPE, L_WS, MutAnyOrigin],
    wrow: Int,
    o_face1: Int,
    nface1: Int,
    o_edge: Int,
    nx: Scalar[DTYPE], ny: Scalar[DTYPE], nz: Scalar[DTYPE],
    max_contacts: Int,
    margin: Scalar[DTYPE],
) -> Int:
    """`edgeClip` (MuJoCo 4.2, `4cafa81bf`) — an edge against a convex polygon.

    Same outputs as `_polygon_clip`: the points in `MC_WS_OUT`, the distances
    in `MC_WS_ODIST`. The end outside a side of the polygon moves to the
    crossing; two ends that come together are one contact.

    ⚠ ONE EXIT, no `return` inside the loop (see `_cylinder_edge`).
    """
    var ax = _wv(ws, wrow, o_edge, 0, 0)
    var ay = _wv(ws, wrow, o_edge, 0, 1)
    var az = _wv(ws, wrow, o_edge, 0, 2)
    var bx = _wv(ws, wrow, o_edge, 1, 0)
    var by = _wv(ws, wrow, o_edge, 1, 1)
    var bz = _wv(ws, wrow, o_edge, 1, 2)
    var ex = bx - ax
    var ey = by - ay
    var ez = bz - az
    var len2 = ex * ex + ey * ey + ez * ez
    var alive = nface1 >= 3
    comptime if PLANE:
        alive = alive or nface1 == 0
    for i in range(nface1):
        var j = 0 if i == nface1 - 1 else i + 1
        var px = _wv(ws, wrow, o_face1, i, 0)
        var py = _wv(ws, wrow, o_face1, i, 1)
        var pz = _wv(ws, wrow, o_face1, i, 2)
        var pn = _plane_normal[DTYPE](
            px, py, pz,
            _wv(ws, wrow, o_face1, j, 0), _wv(ws, wrow, o_face1, j, 1), _wv(ws, wrow, o_face1, j, 2),
            nx, ny, nz,
        )
        var da = _dot3[DTYPE](ax - px, ay - py, az - pz, pn[0], pn[1], pn[2])
        var db = _dot3[DTYPE](bx - px, by - py, bz - pz, pn[0], pn[1], pn[2])
        var in1 = da > Scalar[DTYPE](-1e-15)
        var in2 = db > Scalar[DTYPE](-1e-15)
        if not in1 and not in2:
            alive = False
        elif in1 != in2 and da != db:
            var t = da / (da - db)
            if t < Scalar[DTYPE](0):
                t = Scalar[DTYPE](0)
            if t > Scalar[DTYPE](1):
                t = Scalar[DTYPE](1)
            var cx = ax + t * (bx - ax)
            var cy = ay + t * (by - ay)
            var cz = az + t * (bz - az)
            if in1:
                bx = cx
                by = cy
                bz = cz
            else:
                ax = cx
                ay = cy
                az = cz

    var f0x = _wv(ws, wrow, o_face1, 0, 0)
    var f0y = _wv(ws, wrow, o_face1, 0, 1)
    var f0z = _wv(ws, wrow, o_face1, 0, 2)
    var keep_a = alive and _dot3[DTYPE](
        ax - f0x, ay - f0y, az - f0z, nx, ny, nz
    ) <= margin
    var keep_b = alive and _dot3[DTYPE](
        bx - f0x, by - f0y, bz - f0z, nx, ny, nz
    ) <= margin
    if keep_a and keep_b:
        var scale2 = ax * ax + ay * ay + az * az
        var sb = bx * bx + by * by + bz * bz
        if sb > scale2:
            scale2 = sb
        if len2 > scale2:
            scale2 = len2
        # `mjCLIPTOL2`
        var tol2 = Scalar[DTYPE](1e-24)
        comptime if DTYPE != DType.float64:
            tol2 = Scalar[DTYPE](1e-12)
        var dx = bx - ax
        var dy = by - ay
        var dz = bz - az
        if dx * dx + dy * dy + dz * dz <= tol2 * scale2:
            keep_b = False
    var n = 0
    if keep_a:
        ws[wrow, MC_WS_POLY + 0] = ax
        ws[wrow, MC_WS_POLY + 1] = ay
        ws[wrow, MC_WS_POLY + 2] = az
        n = 1
    if keep_b:
        ws[wrow, MC_WS_POLY + n * 3 + 0] = bx
        ws[wrow, MC_WS_POLY + n * 3 + 1] = by
        ws[wrow, MC_WS_POLY + n * 3 + 2] = bz
        n += 1
    if n > max_contacts:
        n = max_contacts
    for k in range(n):
        _emit_out[DTYPE](ws, wrow, k, k, f0x, f0y, f0z, nx, ny, nz)
    return n


@always_inline
def _emit_out[
    DTYPE: DType, L_WS: TensorLayout
](
    ws: TileTensor[DTYPE, L_WS, MutAnyOrigin],
    wrow: Int,
    k: Int,
    src: Int,
    f0x: Scalar[DTYPE], f0y: Scalar[DTYPE], f0z: Scalar[DTYPE],
    nx: Scalar[DTYPE], ny: Scalar[DTYPE], nz: Scalar[DTYPE],
) :
    """Copy clipped vertex `src` to output slot `k`, with its signed plane
    distance from the clipping face (`witnessOnFace`'s `dist`) beside it in
    `MC_WS_ODIST`. The witness pair itself is reconstructed at emission:
    `w2 = v`, `w1 = v - |dist| * wit_dir`."""
    var vx = _wv(ws, wrow, MC_WS_POLY, src, 0)
    var vy = _wv(ws, wrow, MC_WS_POLY, src, 1)
    var vz = _wv(ws, wrow, MC_WS_POLY, src, 2)
    ws[wrow, MC_WS_OUT + k * 3 + 0] = vx
    ws[wrow, MC_WS_OUT + k * 3 + 1] = vy
    ws[wrow, MC_WS_OUT + k * 3 + 2] = vz
    ws[wrow, MC_WS_ODIST + k] = _dot3[DTYPE](
        vx - f0x, vy - f0y, vz - f0z, nx, ny, nz
    )


@always_inline
def _box_normals2[
    DTYPE: DType
](
    qx: Scalar[DTYPE], qy: Scalar[DTYPE], qz: Scalar[DTYPE], qw: Scalar[DTYPE],
    nx: Scalar[DTYPE], ny: Scalar[DTYPE], nz: Scalar[DTYPE],
    mut n: Array[Scalar[DTYPE], MC_MAX_DEG * 3],
    mut idx: Array[Int, MC_MAX_DEG],
) -> Int:
    """`boxNormals2` — recover the box face closest to the collision direction.

    The fallback when the corner bitmask does not pin down a single face.
    """
    var l = quat_rotate_inverse[DTYPE](qx, qy, qz, qw, nx, ny, nz)
    var lx = l[0]
    var ly = l[1]
    var lz = l[2]
    var ln = sqrt(lx * lx + ly * ly + lz * lz)
    if ln <= Scalar[DTYPE](0):
        return 0
    lx /= ln
    ly /= ln
    lz /= ln

    # The six axis normals, in MuJoCo's order: +x, -x, +y, -y, +z, -z.
    for i in range(6):
        var cx = Scalar[DTYPE](0)
        var cy = Scalar[DTYPE](0)
        var cz = Scalar[DTYPE](0)
        if i == 0:
            cx = Scalar[DTYPE](1)
        elif i == 1:
            cx = Scalar[DTYPE](-1)
        elif i == 2:
            cy = Scalar[DTYPE](1)
        elif i == 3:
            cy = Scalar[DTYPE](-1)
        elif i == 4:
            cz = Scalar[DTYPE](1)
        else:
            cz = Scalar[DTYPE](-1)
        if lx * cx + ly * cy + lz * cz > Scalar[DTYPE](MC_FACE_TOL):
            var w = quat_rotate[DTYPE](qx, qy, qz, qw, cx, cy, cz)
            n[0] = w[0]
            n[1] = w[1]
            n[2] = w[2]
            idx[0] = i
            return 1
    return 0


@always_inline
def _box_normals[
    DTYPE: DType
](
    dim: Int, v1: Int, v2: Int, v3: Int,
    qx: Scalar[DTYPE], qy: Scalar[DTYPE], qz: Scalar[DTYPE], qw: Scalar[DTYPE],
    dx: Scalar[DTYPE], dy: Scalar[DTYPE], dz: Scalar[DTYPE],
    mut n: Array[Scalar[DTYPE], MC_MAX_DEG * 3],
    mut idx: Array[Int, MC_MAX_DEG],
) -> Int:
    """`boxNormals` — candidate face normals from up to three corner ids.

    The bit arithmetic is the reference's: for each axis, +1 when EVERY corner
    is on the positive side, -1 when every corner is on the negative side, and
    0 when they straddle it — so a shared face shows up as the one axis the
    corners agree on.
    """
    if dim == 3:
        var c = 0
        var x = Int((v1 & 1) != 0 and (v2 & 1) != 0 and (v3 & 1) != 0) - Int(
            (v1 & 1) == 0 and (v2 & 1) == 0 and (v3 & 1) == 0
        )
        var y = Int((v1 & 2) != 0 and (v2 & 2) != 0 and (v3 & 2) != 0) - Int(
            (v1 & 2) == 0 and (v2 & 2) == 0 and (v3 & 2) == 0
        )
        var z = Int((v1 & 4) != 0 and (v2 & 4) != 0 and (v3 & 4) != 0) - Int(
            (v1 & 4) == 0 and (v2 & 4) == 0 and (v3 & 4) == 0
        )
        var w = quat_rotate[DTYPE](
            qx, qy, qz, qw,
            Scalar[DTYPE](x), Scalar[DTYPE](y), Scalar[DTYPE](z),
        )
        n[0] = w[0]
        n[1] = w[1]
        n[2] = w[2]
        var sgn = x + y + z
        if x != 0:
            idx[c] = 0
            c += 1
        if y != 0:
            idx[c] = 2
            c += 1
        if z != 0:
            idx[c] = 4
            c += 1
        if sgn == -1:
            idx[0] += 1
        if c == 1:
            return 1
        return _box_normals2[DTYPE](qx, qy, qz, qw, dx, dy, dz, n, idx)

    if dim == 2:
        var c = 0
        var x = Int((v1 & 1) != 0 and (v2 & 1) != 0) - Int(
            (v1 & 1) == 0 and (v2 & 1) == 0
        )
        var y = Int((v1 & 2) != 0 and (v2 & 2) != 0) - Int(
            (v1 & 2) == 0 and (v2 & 2) == 0
        )
        var z = Int((v1 & 4) != 0 and (v2 & 4) != 0) - Int(
            (v1 & 4) == 0 and (v2 & 4) == 0
        )
        if x != 0:
            var w = quat_rotate[DTYPE](
                qx, qy, qz, qw, Scalar[DTYPE](x), Scalar[DTYPE](0),
                Scalar[DTYPE](0),
            )
            n[0] = w[0]
            n[1] = w[1]
            n[2] = w[2]
            idx[c] = 0 if x > 0 else 1
            c += 1
        if y != 0:
            var w = quat_rotate[DTYPE](
                qx, qy, qz, qw, Scalar[DTYPE](0), Scalar[DTYPE](y),
                Scalar[DTYPE](0),
            )
            n[c * 3 + 0] = w[0]
            n[c * 3 + 1] = w[1]
            n[c * 3 + 2] = w[2]
            idx[c] = 2 if y > 0 else 3
            c += 1
        if z != 0:
            # ⚠ `res + 3*c` since MuJoCo 4.0 (`3bbf510d4`). Until 3.17 the
            # reference wrote `res + 3` whatever `c` was, and this port
            # reproduced it: with no x and no y normal the z normal landed in
            # slot 1 while its index went in slot 0.
            var w = quat_rotate[DTYPE](
                qx, qy, qz, qw, Scalar[DTYPE](0), Scalar[DTYPE](0),
                Scalar[DTYPE](z),
            )
            n[c * 3 + 0] = w[0]
            n[c * 3 + 1] = w[1]
            n[c * 3 + 2] = w[2]
            idx[c] = 4 if z > 0 else 5
            c += 1
        # two distinct corners: a box edge (c == 2), a face diagonal (c == 1)
        # or a space diagonal (c == 0). 4.0 keeps the single normal of a face
        # diagonal; 3.17 fell back to the collision normal unless c was 2.
        if c > 0:
            return c
        return _box_normals2[DTYPE](qx, qy, qz, qw, dx, dy, dz, n, idx)

    if dim == 1:
        var sx = Scalar[DTYPE](1) if (v1 & 1) != 0 else Scalar[DTYPE](-1)
        var sy = Scalar[DTYPE](1) if (v1 & 2) != 0 else Scalar[DTYPE](-1)
        var sz = Scalar[DTYPE](1) if (v1 & 4) != 0 else Scalar[DTYPE](-1)
        var wx = quat_rotate[DTYPE](
            qx, qy, qz, qw, sx, Scalar[DTYPE](0), Scalar[DTYPE](0)
        )
        var wy = quat_rotate[DTYPE](
            qx, qy, qz, qw, Scalar[DTYPE](0), sy, Scalar[DTYPE](0)
        )
        var wz = quat_rotate[DTYPE](
            qx, qy, qz, qw, Scalar[DTYPE](0), Scalar[DTYPE](0), sz
        )
        n[0] = wx[0]
        n[1] = wx[1]
        n[2] = wx[2]
        n[3] = wy[0]
        n[4] = wy[1]
        n[5] = wy[2]
        n[6] = wz[0]
        n[7] = wz[1]
        n[8] = wz[2]
        idx[0] = 0 if sx > Scalar[DTYPE](0) else 1
        idx[1] = 2 if sy > Scalar[DTYPE](0) else 3
        idx[2] = 4 if sz > Scalar[DTYPE](0) else 5
        return 3
    return 0


@always_inline
def _box_edge_normals[
    DTYPE: DType
](
    dim: Int,
    v1x: Scalar[DTYPE], v1y: Scalar[DTYPE], v1z: Scalar[DTYPE],
    v2x: Scalar[DTYPE], v2y: Scalar[DTYPE], v2z: Scalar[DTYPE],
    v1i: Int,
    gx: Scalar[DTYPE], gy: Scalar[DTYPE], gz: Scalar[DTYPE],
    qx: Scalar[DTYPE], qy: Scalar[DTYPE], qz: Scalar[DTYPE], qw: Scalar[DTYPE],
    hx: Scalar[DTYPE], hy: Scalar[DTYPE], hz: Scalar[DTYPE],
    mut n: Array[Scalar[DTYPE], MC_MAX_DEG * 3],
    mut endverts: Array[Scalar[DTYPE], MC_MAX_DEG * 3],
) -> Int:
    """`boxEdgeNormals` — the edge direction(s) leaving the contact feature."""
    if dim == 2:
        endverts[0] = v2x
        endverts[1] = v2y
        endverts[2] = v2z
        var ex = v2x - v1x
        var ey = v2y - v1y
        var ez = v2z - v1z
        var l = sqrt(ex * ex + ey * ey + ez * ez)
        if l > Scalar[DTYPE](0):
            ex /= l
            ey /= l
            ez /= l
        n[0] = ex
        n[1] = ey
        n[2] = ez
        return 1

    if dim == 1:
        var sx = hx if (v1i & 1) != 0 else -hx
        var sy = hy if (v1i & 2) != 0 else -hy
        var sz = hz if (v1i & 4) != 0 else -hz
        for k in range(3):
            var cx = -sx if k == 0 else sx
            var cy = -sy if k == 1 else sy
            var cz = -sz if k == 2 else sz
            var w = quat_rotate[DTYPE](qx, qy, qz, qw, cx, cy, cz)
            var wx = gx + w[0]
            var wy = gy + w[1]
            var wz = gz + w[2]
            endverts[k * 3 + 0] = wx
            endverts[k * 3 + 1] = wy
            endverts[k * 3 + 2] = wz
            var ex = wx - v1x
            var ey = wy - v1y
            var ez = wz - v1z
            var l = sqrt(ex * ex + ey * ey + ez * ez)
            if l > Scalar[DTYPE](0):
                ex /= l
                ey /= l
                ez /= l
            n[k * 3 + 0] = ex
            n[k * 3 + 1] = ey
            n[k * 3 + 2] = ez
        return 3
    return 0


@always_inline
def _box_corner_world[
    DTYPE: DType
](
    idx: Int,
    gx: Scalar[DTYPE], gy: Scalar[DTYPE], gz: Scalar[DTYPE],
    qx: Scalar[DTYPE], qy: Scalar[DTYPE], qz: Scalar[DTYPE], qw: Scalar[DTYPE],
    hx: Scalar[DTYPE], hy: Scalar[DTYPE], hz: Scalar[DTYPE],
) -> Tuple[Scalar[DTYPE], Scalar[DTYPE], Scalar[DTYPE]]:
    """A box corner from its index (bit 0 = +x, bit 1 = +y, bit 2 = +z)."""
    var w = quat_rotate[DTYPE](
        qx, qy, qz, qw,
        hx if (idx & 1) != 0 else -hx,
        hy if (idx & 2) != 0 else -hy,
        hz if (idx & 4) != 0 else -hz,
    )
    return (gx + w[0], gy + w[1], gz + w[2])


@always_inline
def _mesh_vertex_world[
    DTYPE: DType,
    L_MESH_VERTS: TensorLayout,
](
    idx: Int,
    gx: Scalar[DTYPE], gy: Scalar[DTYPE], gz: Scalar[DTYPE],
    qx: Scalar[DTYPE], qy: Scalar[DTYPE], qz: Scalar[DTYPE], qw: Scalar[DTYPE],
    mesh_verts: TileTensor[DTYPE, L_MESH_VERTS, MutAnyOrigin],
    vert_adr: Int,
) -> Tuple[Scalar[DTYPE], Scalar[DTYPE], Scalar[DTYPE]]:
    """A mesh vertex from its index."""
    var w = quat_rotate[DTYPE](
        qx, qy, qz, qw,
        rebind[Scalar[DTYPE]](mesh_verts[vert_adr + idx, 0]),
        rebind[Scalar[DTYPE]](mesh_verts[vert_adr + idx, 1]),
        rebind[Scalar[DTYPE]](mesh_verts[vert_adr + idx, 2]),
    )
    return (gx + w[0], gy + w[1], gz + w[2])


@always_inline
def _cylinder_rim_world[
    DTYPE: DType
](
    vx: Scalar[DTYPE], vy: Scalar[DTYPE], vz: Scalar[DTYPE],
    cap: Int,
    gx: Scalar[DTYPE], gy: Scalar[DTYPE], gz: Scalar[DTYPE],
    qx: Scalar[DTYPE], qy: Scalar[DTYPE], qz: Scalar[DTYPE], qw: Scalar[DTYPE],
    radius: Scalar[DTYPE], half_length: Scalar[DTYPE],
) -> Tuple[Scalar[DTYPE], Scalar[DTYPE], Scalar[DTYPE]]:
    """`cylinderEdgeNormals` with a margin: the point of cap `cap`'s rim in
    the radial direction of `v`, which may sit half a margin off the surface."""
    var l = quat_rotate_inverse[DTYPE](qx, qy, qz, qw, vx - gx, vy - gy, vz - gz)
    var n2 = l[0] * l[0] + l[1] * l[1]
    var scl = Scalar[DTYPE](0)
    if n2 >= Scalar[DTYPE](1e-30):
        scl = radius / sqrt(n2)
    var w = quat_rotate[DTYPE](
        qx, qy, qz, qw, scl * l[0], scl * l[1],
        -half_length if cap != 0 else half_length,
    )
    return (gx + w[0], gy + w[1], gz + w[2])


@always_inline
def _box_face[
    DTYPE: DType, L_WS: TensorLayout
](
    ws: TileTensor[DTYPE, L_WS, MutAnyOrigin],
    wrow: Int,
    o_face: Int,
    face_id: Int,
    gx: Scalar[DTYPE], gy: Scalar[DTYPE], gz: Scalar[DTYPE],
    qx: Scalar[DTYPE], qy: Scalar[DTYPE], qz: Scalar[DTYPE], qw: Scalar[DTYPE],
    hx: Scalar[DTYPE], hy: Scalar[DTYPE], hz: Scalar[DTYPE],
) -> Int:
    """`boxFace` — the four corners of a box face, in the reference's order.

    ⚠ THE ORDER IS CLOCKWISE relative to the face's OUTWARD normal, which is
    the same convention `_mesh_face` produces by reversing the stored polygon.
    `polygonClip` reads both faces as ordered boundaries, so one of them being
    wound the other way turns every clipping halfspace inside out and the clip
    comes back empty.
    """
    var sx = Array[Scalar[DTYPE], 4](fill=Scalar[DTYPE](0))
    var sy = Array[Scalar[DTYPE], 4](fill=Scalar[DTYPE](0))
    var sz = Array[Scalar[DTYPE], 4](fill=Scalar[DTYPE](0))
    if face_id == 0:  # right (+x)
        sx[0] = hx; sy[0] = hy; sz[0] = hz
        sx[1] = hx; sy[1] = hy; sz[1] = -hz
        sx[2] = hx; sy[2] = -hy; sz[2] = -hz
        sx[3] = hx; sy[3] = -hy; sz[3] = hz
    elif face_id == 1:  # left (-x)
        sx[0] = -hx; sy[0] = hy; sz[0] = -hz
        sx[1] = -hx; sy[1] = hy; sz[1] = hz
        sx[2] = -hx; sy[2] = -hy; sz[2] = hz
        sx[3] = -hx; sy[3] = -hy; sz[3] = -hz
    elif face_id == 2:  # top (+y)
        sx[0] = -hx; sy[0] = hy; sz[0] = -hz
        sx[1] = hx; sy[1] = hy; sz[1] = -hz
        sx[2] = hx; sy[2] = hy; sz[2] = hz
        sx[3] = -hx; sy[3] = hy; sz[3] = hz
    elif face_id == 3:  # bottom (-y)
        sx[0] = -hx; sy[0] = -hy; sz[0] = hz
        sx[1] = hx; sy[1] = -hy; sz[1] = hz
        sx[2] = hx; sy[2] = -hy; sz[2] = -hz
        sx[3] = -hx; sy[3] = -hy; sz[3] = -hz
    elif face_id == 4:  # front (+z)
        sx[0] = -hx; sy[0] = hy; sz[0] = hz
        sx[1] = hx; sy[1] = hy; sz[1] = hz
        sx[2] = hx; sy[2] = -hy; sz[2] = hz
        sx[3] = -hx; sy[3] = -hy; sz[3] = hz
    elif face_id == 5:  # back (-z)
        sx[0] = hx; sy[0] = hy; sz[0] = -hz
        sx[1] = -hx; sy[1] = hy; sz[1] = -hz
        sx[2] = -hx; sy[2] = -hy; sz[2] = -hz
        sx[3] = hx; sy[3] = -hy; sz[3] = -hz
    else:
        return 0
    for k in range(4):
        var w = quat_rotate[DTYPE](qx, qy, qz, qw, sx[k], sy[k], sz[k])
        ws[wrow, o_face + k * 3 + 0] = gx + w[0]
        ws[wrow, o_face + k * 3 + 1] = gy + w[1]
        ws[wrow, o_face + k * 3 + 2] = gz + w[2]
    return 4


@always_inline
def _cos16[DTYPE: DType](i: Int) -> Scalar[DTYPE]:
    """`cos_16[i]` of `cylinderFace`, digit for digit (the table is not
    symmetric in its last place). An if-chain and not an array: a per-thread
    array read at a runtime index is the shape Metal has miscompiled here."""
    if i == 0:
        return Scalar[DTYPE](1.000000000000000)
    elif i == 1:
        return Scalar[DTYPE](0.923879532511287)
    elif i == 2:
        return Scalar[DTYPE](0.707106781186548)
    elif i == 3:
        return Scalar[DTYPE](0.382683432365090)
    elif i == 4:
        return Scalar[DTYPE](0.000000000000000)
    elif i == 5:
        return Scalar[DTYPE](-0.382683432365090)
    elif i == 6:
        return Scalar[DTYPE](-0.707106781186547)
    elif i == 7:
        return Scalar[DTYPE](-0.923879532511287)
    elif i == 8:
        return Scalar[DTYPE](-1.000000000000000)
    elif i == 9:
        return Scalar[DTYPE](-0.923879532511287)
    elif i == 10:
        return Scalar[DTYPE](-0.707106781186548)
    elif i == 11:
        return Scalar[DTYPE](-0.382683432365090)
    elif i == 12:
        return Scalar[DTYPE](0.000000000000000)
    elif i == 13:
        return Scalar[DTYPE](0.382683432365090)
    elif i == 14:
        return Scalar[DTYPE](0.707106781186547)
    return Scalar[DTYPE](0.923879532511287)


@always_inline
def _sin16[DTYPE: DType](i: Int) -> Scalar[DTYPE]:
    """`sin_16[i]` of `cylinderFace`, digit for digit."""
    if i == 0:
        return Scalar[DTYPE](0.000000000000000)
    elif i == 1:
        return Scalar[DTYPE](0.382683432365090)
    elif i == 2:
        return Scalar[DTYPE](0.707106781186547)
    elif i == 3:
        return Scalar[DTYPE](0.923879532511287)
    elif i == 4:
        return Scalar[DTYPE](1.000000000000000)
    elif i == 5:
        return Scalar[DTYPE](0.923879532511287)
    elif i == 6:
        return Scalar[DTYPE](0.707106781186548)
    elif i == 7:
        return Scalar[DTYPE](0.382683432365090)
    elif i == 8:
        return Scalar[DTYPE](0.000000000000000)
    elif i == 9:
        return Scalar[DTYPE](-0.382683432365090)
    elif i == 10:
        return Scalar[DTYPE](-0.707106781186547)
    elif i == 11:
        return Scalar[DTYPE](-0.923879532511287)
    elif i == 12:
        return Scalar[DTYPE](-1.000000000000000)
    elif i == 13:
        return Scalar[DTYPE](-0.923879532511287)
    elif i == 14:
        return Scalar[DTYPE](-0.707106781186548)
    return Scalar[DTYPE](-0.382683432365090)


@always_inline
def _cylinder_face[
    DTYPE: DType, L_WS: TensorLayout
](
    ws: TileTensor[DTYPE, L_WS, MutAnyOrigin],
    wrow: Int,
    o_face: Int,
    cap: Int,
    gx: Scalar[DTYPE], gy: Scalar[DTYPE], gz: Scalar[DTYPE],
    qx: Scalar[DTYPE], qy: Scalar[DTYPE], qz: Scalar[DTYPE], qw: Scalar[DTYPE],
    radius: Scalar[DTYPE], half_length: Scalar[DTYPE],
) -> Int:
    """`cylinderFace` — a cap as a 16-gon, in the reference's order.

    `cap` 0 is the +z cap and 1 the -z cap (the support function's index).
    The sign on `y` winds each cap clockwise about its OUTWARD normal, as
    `_box_face` and `_mesh_face` do.
    """
    var sgn = Scalar[DTYPE](-1) if cap != 0 else Scalar[DTYPE](1)
    for i in range(16):
        var x = _cos16[DTYPE](i) * radius
        var y = -_sin16[DTYPE](i) * radius * sgn
        var w = quat_rotate[DTYPE](qx, qy, qz, qw, x, y, sgn * half_length)
        ws[wrow, o_face + i * 3 + 0] = gx + w[0]
        ws[wrow, o_face + i * 3 + 1] = gy + w[1]
        ws[wrow, o_face + i * 3 + 2] = gz + w[2]
    return 16


@always_inline
def _mesh_normals[
    DTYPE: DType,
    L_MESH_POLYS: TensorLayout,
    L_MESH_POLYMAP: TensorLayout,
    L_MESH_VERT_POLYMAP: TensorLayout](
    dim: Int, v1i: Int, v2i: Int, v3i: Int,
    qx: Scalar[DTYPE], qy: Scalar[DTYPE], qz: Scalar[DTYPE], qw: Scalar[DTYPE],
    vert_adr: Int, poly_adr: Int,
    mesh_polys: TileTensor[DTYPE, L_MESH_POLYS, MutAnyOrigin],
    mesh_polymap: TileTensor[DTYPE, L_MESH_POLYMAP, MutAnyOrigin],
    mesh_vert_polymap: TileTensor[DTYPE, L_MESH_VERT_POLYMAP, MutAnyOrigin],
    mut n: Array[Scalar[DTYPE], MC_MAX_DEG * 3],
    mut idx: Array[Int, MC_MAX_DEG],
) -> Int:
    """`meshNormals` — candidate face normals from up to three hull vertices.

    Three vertices of a convex hull lie on exactly one face; two lie on an
    edge, which two faces share; one lies on all the faces meeting there. The
    lookups go through `polymap`, the vertex -> polygon map built at load.
    """
    var a1 = Int(rebind[Scalar[DTYPE]](mesh_vert_polymap[vert_adr + v1i, 0]))
    var n1 = Int(rebind[Scalar[DTYPE]](mesh_vert_polymap[vert_adr + v1i, 1]))

    if dim == 1:
        var c = 0
        for i in range(n1):
            if c >= MC_MAX_DEG:
                break
            var p = Int(rebind[Scalar[DTYPE]](mesh_polymap[a1 + i]))
            var po = poly_adr + p  # ROW index: mesh_polys is [poly, field]
            var w = quat_rotate[DTYPE](
                qx, qy, qz, qw,
                rebind[Scalar[DTYPE]](mesh_polys[po, MESH_POLY_IDX_NX]),
                rebind[Scalar[DTYPE]](mesh_polys[po, MESH_POLY_IDX_NY]),
                rebind[Scalar[DTYPE]](mesh_polys[po, MESH_POLY_IDX_NZ]),
            )
            n[c * 3 + 0] = w[0]
            n[c * 3 + 1] = w[1]
            n[c * 3 + 2] = w[2]
            idx[c] = p
            c += 1
        return c

    var a2 = Int(rebind[Scalar[DTYPE]](mesh_vert_polymap[vert_adr + v2i, 0]))
    var n2v = Int(rebind[Scalar[DTYPE]](mesh_vert_polymap[vert_adr + v2i, 1]))

    # `intersect` on the two vertices' polygon lists: at most two survive.
    var e0 = -1
    var e1 = -1
    var ne = 0
    for i in range(n1):
        if ne == 2:
            break
        var pi = Int(rebind[Scalar[DTYPE]](mesh_polymap[a1 + i]))
        for j in range(n2v):
            if Int(rebind[Scalar[DTYPE]](mesh_polymap[a2 + j])) == pi:
                if ne == 0:
                    e0 = pi
                else:
                    e1 = pi
                ne += 1
                break
    if ne == 0:
        return 0

    if dim == 2:
        var c = 0
        for i in range(ne):
            var p = e0 if i == 0 else e1
            var po = poly_adr + p  # ROW index: mesh_polys is [poly, field]
            var w = quat_rotate[DTYPE](
                qx, qy, qz, qw,
                rebind[Scalar[DTYPE]](mesh_polys[po, MESH_POLY_IDX_NX]),
                rebind[Scalar[DTYPE]](mesh_polys[po, MESH_POLY_IDX_NY]),
                rebind[Scalar[DTYPE]](mesh_polys[po, MESH_POLY_IDX_NZ]),
            )
            n[c * 3 + 0] = w[0]
            n[c * 3 + 1] = w[1]
            n[c * 3 + 2] = w[2]
            idx[c] = p
            c += 1
        return c

    # dim == 3: intersect the edge's faces with the third vertex's list.
    var a3 = Int(rebind[Scalar[DTYPE]](mesh_vert_polymap[vert_adr + v3i, 0]))
    var n3 = Int(rebind[Scalar[DTYPE]](mesh_vert_polymap[vert_adr + v3i, 1]))
    var face = -1
    for i in range(ne):
        var pi = e0 if i == 0 else e1
        for j in range(n3):
            if Int(rebind[Scalar[DTYPE]](mesh_polymap[a3 + j])) == pi:
                face = pi
                break
        if face >= 0:
            break
    if face < 0:
        return 0
    var po = poly_adr + face  # ROW index, not a flat offset
    var w = quat_rotate[DTYPE](
        qx, qy, qz, qw,
        rebind[Scalar[DTYPE]](mesh_polys[po, MESH_POLY_IDX_NX]),
        rebind[Scalar[DTYPE]](mesh_polys[po, MESH_POLY_IDX_NY]),
        rebind[Scalar[DTYPE]](mesh_polys[po, MESH_POLY_IDX_NZ]),
    )
    n[0] = w[0]
    n[1] = w[1]
    n[2] = w[2]
    idx[0] = face
    return 1


@always_inline
def _mesh_edge_normals[
    DTYPE: DType,
    L_MESH_VERTS: TensorLayout,
    L_MESH_POLYS: TensorLayout,
    L_MESH_POLYVERT: TensorLayout,
    L_MESH_VERT_POLYMAP: TensorLayout](
    dim: Int,
    v1x: Scalar[DTYPE], v1y: Scalar[DTYPE], v1z: Scalar[DTYPE],
    v2x: Scalar[DTYPE], v2y: Scalar[DTYPE], v2z: Scalar[DTYPE],
    v1i: Int,
    gx: Scalar[DTYPE], gy: Scalar[DTYPE], gz: Scalar[DTYPE],
    qx: Scalar[DTYPE], qy: Scalar[DTYPE], qz: Scalar[DTYPE], qw: Scalar[DTYPE],
    vert_adr: Int, poly_adr: Int,
    mesh_verts: TileTensor[DTYPE, L_MESH_VERTS, MutAnyOrigin],
    mesh_polys: TileTensor[DTYPE, L_MESH_POLYS, MutAnyOrigin],
    mesh_polyvert: TileTensor[DTYPE, L_MESH_POLYVERT, MutAnyOrigin],
    mesh_polymap: TileTensor[DTYPE, L_MESH_POLYVERT, MutAnyOrigin],
    mesh_vert_polymap: TileTensor[DTYPE, L_MESH_VERT_POLYMAP, MutAnyOrigin],
    mut n: Array[Scalar[DTYPE], MC_MAX_DEG * 3],
    mut endverts: Array[Scalar[DTYPE], MC_MAX_DEG * 3],
) -> Int:
    """`meshEdgeNormals` — edge directions leaving the contact vertex/edge.

    For `dim == 1` the edges are found by walking each incident polygon to the
    vertex BEFORE `v1i` in its cycle, which is the reference's choice and
    depends on the polygon winding being the one `mesh_polygons.mojo` stores.
    """
    if dim == 2:
        endverts[0] = v2x
        endverts[1] = v2y
        endverts[2] = v2z
        var ex = v2x - v1x
        var ey = v2y - v1y
        var ez = v2z - v1z
        var l = sqrt(ex * ex + ey * ey + ez * ez)
        if l > Scalar[DTYPE](0):
            ex /= l
            ey /= l
            ez /= l
        n[0] = ex
        n[1] = ey
        n[2] = ez
        return 1

    if dim == 1:
        var a1 = Int(
            rebind[Scalar[DTYPE]](mesh_vert_polymap[vert_adr + v1i, 0])
        )
        var n1 = Int(
            rebind[Scalar[DTYPE]](mesh_vert_polymap[vert_adr + v1i, 1])
        )
        var c = 0
        for i in range(n1):
            if c >= MC_MAX_DEG:
                break
            var p = Int(rebind[Scalar[DTYPE]](mesh_polymap[a1 + i]))
            var po = poly_adr + p  # ROW index: mesh_polys is [poly, field]
            var adr = Int(
                rebind[Scalar[DTYPE]](mesh_polys[po, MESH_POLY_IDX_VERTADR])
            )
            var num = Int(
                rebind[Scalar[DTYPE]](mesh_polys[po, MESH_POLY_IDX_VERTNUM])
            )
            for j in range(num):
                if Int(rebind[Scalar[DTYPE]](mesh_polyvert[adr + j])) != v1i:
                    continue
                var k = num - 1 if j == 0 else j - 1
                var vk = Int(rebind[Scalar[DTYPE]](mesh_polyvert[adr + k]))
                var w = quat_rotate[DTYPE](
                    qx, qy, qz, qw,
                    rebind[Scalar[DTYPE]](mesh_verts[vert_adr + vk, 0]),
                    rebind[Scalar[DTYPE]](mesh_verts[vert_adr + vk, 1]),
                    rebind[Scalar[DTYPE]](mesh_verts[vert_adr + vk, 2]),
                )
                var wx = gx + w[0]
                var wy = gy + w[1]
                var wz = gz + w[2]
                endverts[c * 3 + 0] = wx
                endverts[c * 3 + 1] = wy
                endverts[c * 3 + 2] = wz
                var ex = wx - v1x
                var ey = wy - v1y
                var ez = wz - v1z
                var l = sqrt(ex * ex + ey * ey + ez * ez)
                if l > Scalar[DTYPE](0):
                    ex /= l
                    ey /= l
                    ez /= l
                n[c * 3 + 0] = ex
                n[c * 3 + 1] = ey
                n[c * 3 + 2] = ez
                break
            c += 1
        return c
    return 0


@always_inline
def _mesh_face[
    DTYPE: DType,
    L_MESH_VERTS: TensorLayout,
    L_MESH_POLYS: TensorLayout,
    L_MESH_POLYVERT: TensorLayout,
    L_WS: TensorLayout](
    ws: TileTensor[DTYPE, L_WS, MutAnyOrigin],
    wrow: Int,
    o_face: Int,
    face_id: Int,
    gx: Scalar[DTYPE], gy: Scalar[DTYPE], gz: Scalar[DTYPE],
    qx: Scalar[DTYPE], qy: Scalar[DTYPE], qz: Scalar[DTYPE], qw: Scalar[DTYPE],
    vert_adr: Int, poly_adr: Int,
    mesh_verts: TileTensor[DTYPE, L_MESH_VERTS, MutAnyOrigin],
    mesh_polys: TileTensor[DTYPE, L_MESH_POLYS, MutAnyOrigin],
    mesh_polyvert: TileTensor[DTYPE, L_MESH_POLYVERT, MutAnyOrigin],
) -> Int:
    """`meshFace` — one polygon in world coordinates, REVERSED.

    The reverse (`for i = nvert-1 downto 0`) is the reference's, and it is what
    makes a mesh face agree in winding with `boxFace`'s clockwise order. Our
    stored polygons are CCW as seen from outside, matching `m.mesh_polyvert`.
    """
    var po = poly_adr + face_id  # ROW index, not a flat offset
    var adr = Int(rebind[Scalar[DTYPE]](mesh_polys[po, MESH_POLY_IDX_VERTADR]))
    var num = Int(rebind[Scalar[DTYPE]](mesh_polys[po, MESH_POLY_IDX_VERTNUM]))
    if num > MC_MAX_POLYVERT:
        return 0
    var j = 0
    for i in range(num - 1, -1, -1):
        var vi = Int(rebind[Scalar[DTYPE]](mesh_polyvert[adr + i]))
        var w = quat_rotate[DTYPE](
            qx, qy, qz, qw,
            rebind[Scalar[DTYPE]](mesh_verts[vert_adr + vi, 0]),
            rebind[Scalar[DTYPE]](mesh_verts[vert_adr + vi, 1]),
            rebind[Scalar[DTYPE]](mesh_verts[vert_adr + vi, 2]),
        )
        ws[wrow, o_face + j * 3 + 0] = gx + w[0]
        ws[wrow, o_face + j * 3 + 1] = gy + w[1]
        ws[wrow, o_face + j * 3 + 2] = gz + w[2]
        j += 1
    return num


@always_inline
def _aligned_faces[
    DTYPE: DType
](
    v: Array[Scalar[DTYPE], MC_MAX_DEG * 3], nv: Int,
    w: Array[Scalar[DTYPE], MC_MAX_DEG * 3], nw: Int,
    dx: Scalar[DTYPE], dy: Scalar[DTYPE], dz: Scalar[DTYPE],
    mut r0: Int, mut r1: Int,
    face_tol: Scalar[DTYPE] = Scalar[DTYPE](MC_FACE_TOL),
) -> Bool:
    """`alignedFaces` — the pair of normals MOST opposed to each other, if
    any is within tol. MuJoCo 3.15 (`741972042`); until 3.14 the FIRST pair
    within tol won.

    Since 3.17 (`e15ecd842`) a face must also FACE THE OTHER GEOM: with
    `d = x2 - x1`, a normal of geom 1 is skipped unless it points against `d`
    and one of geom 2 unless it points along it, by more than the edge
    tolerance. Inside a margin the two geoms do not overlap and two of their
    BACK faces can be as opposed as their front ones.
    """
    var found = False
    var best = -face_tol
    var dir_tol = Scalar[DTYPE](MC_EDGE_TOL) * sqrt(dx * dx + dy * dy + dz * dz)
    for i in range(nv):
        if _dot3[DTYPE](
            v[i * 3 + 0], v[i * 3 + 1], v[i * 3 + 2], dx, dy, dz
        ) >= -dir_tol:
            continue
        for j in range(nw):
            if _dot3[DTYPE](
                w[j * 3 + 0], w[j * 3 + 1], w[j * 3 + 2], dx, dy, dz
            ) <= dir_tol:
                continue
            var tmp = _dot3[DTYPE](
                v[i * 3 + 0], v[i * 3 + 1], v[i * 3 + 2],
                w[j * 3 + 0], w[j * 3 + 1], w[j * 3 + 2],
            )
            if tmp < best:
                best = tmp
                r0 = i
                r1 = j
                found = True
    return found


@always_inline
def _aligned_face_edge[
    DTYPE: DType
](
    edge: Array[Scalar[DTYPE], MC_MAX_DEG * 3], nedge: Int,
    face: Array[Scalar[DTYPE], MC_MAX_DEG * 3], nface: Int,
    dx: Scalar[DTYPE], dy: Scalar[DTYPE], dz: Scalar[DTYPE],
    mut r0: Int, mut r1: Int,
    face_tol: Scalar[DTYPE],
) -> Bool:
    """`alignedFaceEdge` — the face best aligned with the collision direction
    `d` (towards the edge's geom from the face's) that has an edge
    perpendicular to its normal.

    MuJoCo 4.2 (`1d0eae729`): the face must be within `face_tol` of `d`, and
    the best one wins. Since 3.13 (`bbb71a28a`) the FIRST face pointing along
    `d` at all won: a capsule over the rim of a box could take a face almost
    square to the contact.

    ⚠ THE LOOP NEST IS FACE-OUTER, EDGE-INNER and the results come back as
    `r0 = edge index`, `r1 = face index` — the opposite order to the loops.
    """
    var best = face_tol * sqrt(dx * dx + dy * dy + dz * dz)
    if best < Scalar[DTYPE](1e-15):
        best = Scalar[DTYPE](1e-15)
    var found = False
    for i in range(nface):
        var d = _dot3[DTYPE](
            face[i * 3 + 0], face[i * 3 + 1], face[i * 3 + 2], dx, dy, dz
        )
        if d <= best:
            continue
        for j in range(nedge):
            var c = _dot3[DTYPE](
                edge[j * 3 + 0], edge[j * 3 + 1], edge[j * 3 + 2],
                face[i * 3 + 0], face[i * 3 + 1], face[i * 3 + 2],
            )
            if abs(c) < Scalar[DTYPE](MC_EDGE_TOL):
                best = d
                r0 = j
                r1 = i
                found = True
                break
    return found


@always_inline
def _cylinder_edge[
    DTYPE: DType
](
    gx: Scalar[DTYPE], gy: Scalar[DTYPE], gz: Scalar[DTYPE],
    qx: Scalar[DTYPE], qy: Scalar[DTYPE], qz: Scalar[DTYPE], qw: Scalar[DTYPE],
    radius: Scalar[DTYPE], half_length: Scalar[DTYPE],
    nx: Scalar[DTYPE], ny: Scalar[DTYPE], nz: Scalar[DTYPE],
) -> Tuple[
    Bool, Scalar[DTYPE], Scalar[DTYPE], Scalar[DTYPE],
    Scalar[DTYPE], Scalar[DTYPE], Scalar[DTYPE],
]:
    """`cylinderEdge` (MuJoCo 4.0.1, `409f981ab`) — the generator of the
    cylinder that faces the other geom's face, whose normal is `n`: the face
    normal's part across the axis, scaled to the radius, towards the face.
    Returns `(ok, end0, end1)`; not `ok` when the face is square to the axis
    (no such generator).

    Until 4.0.0 the edge was the generator through the first SUPPORT point,
    which is on the rim wherever the query direction happened to point.

    ⚠ PURE, AND ITS CALLER HAS NO `return` OF ITS OWN FOR "no generator": the
    count goes out through `nf1` / `nf2`, which the routine already tests.
    Measured on Metal, height-field collision kernel (float32; the CPU at the
    same precision is right throughout): with a `return 0` inside the
    cylinder branch of the face recovery the kernel reported NO contact for
    any pair, 15 expected, though no pair of that test reaches this routine.
    Tried without effect before that: this helper writing the workspace row
    itself, with or without an early return, inlined or not; the matched
    normal read into locals first; the perturbation loop removed from the
    kernel. See the bounded phase loop of `_gjk_epa_witness_run` for the
    same back end and the same kind of exit."""
    var ax = quat_rotate[DTYPE](
        qx, qy, qz, qw, Scalar[DTYPE](0), Scalar[DTYPE](0), Scalar[DTYPE](1)
    )
    var dn = nx * ax[0] + ny * ax[1] + nz * ax[2]
    var px = nx - ax[0] * dn
    var py = ny - ax[1] * dn
    var pz = nz - ax[2] * dn
    var n = sqrt(px * px + py * py + pz * pz)
    var ok = n >= Scalar[DTYPE](1e-15)
    var scl = Scalar[DTYPE](0)
    if ok:
        scl = -radius / n
    var cx = gx + px * scl
    var cy = gy + py * scl
    var cz = gz + pz * scl
    return (
        ok,
        cx - ax[0] * half_length, cy - ax[1] * half_length, cz - ax[2] * half_length,
        cx + ax[0] * half_length, cy + ax[1] * half_length, cz + ax[2] * half_length,
    )


@always_inline
def _capsule_edge[
    DTYPE: DType
](
    gx: Scalar[DTYPE], gy: Scalar[DTYPE], gz: Scalar[DTYPE],
    qx: Scalar[DTYPE], qy: Scalar[DTYPE], qz: Scalar[DTYPE], qw: Scalar[DTYPE],
    radius: Scalar[DTYPE], half_length: Scalar[DTYPE],
    nx: Scalar[DTYPE], ny: Scalar[DTYPE], nz: Scalar[DTYPE],
) -> Tuple[
    Scalar[DTYPE], Scalar[DTYPE], Scalar[DTYPE],
    Scalar[DTYPE], Scalar[DTYPE], Scalar[DTYPE],
]:
    """`capsuleEdge` (MuJoCo 4.2, `1d0eae729`) — the capsule's axis moved by
    its radius against the normal `n` of the face it meets. Until 4.1 it was
    the line through the WITNESS point, which on a deep contact may be off to
    one side: the two contacts then turned the capsule about its own axis."""
    var ax = quat_rotate[DTYPE](
        qx, qy, qz, qw, Scalar[DTYPE](0), Scalar[DTYPE](0), Scalar[DTYPE](1)
    )
    var cx = gx - nx * radius
    var cy = gy - ny * radius
    var cz = gz - nz * radius
    return (
        cx - ax[0] * half_length, cy - ax[1] * half_length, cz - ax[2] * half_length,
        cx + ax[0] * half_length, cy + ax[1] * half_length, cz + ax[2] * half_length,
    )


@always_inline
def _geom_edge_normals[
    DTYPE: DType,
    L_MESH_VERTS: TensorLayout,
    L_MESH_POLYS: TensorLayout,
    L_MESH_POLYVERT: TensorLayout,
    L_MESH_VERT_POLYMAP: TensorLayout,
](
    g_type: Int,
    dim: Int,
    # the feature's first two support points; REPLACED by the vertices their
    # indices name (box, mesh)
    mut ax: Scalar[DTYPE], mut ay: Scalar[DTYPE], mut az: Scalar[DTYPE],
    mut bx: Scalar[DTYPE], mut by: Scalar[DTYPE], mut bz: Scalar[DTYPE],
    ia: Int, ib: Int,
    gx: Scalar[DTYPE], gy: Scalar[DTYPE], gz: Scalar[DTYPE],
    qx: Scalar[DTYPE], qy: Scalar[DTYPE], qz: Scalar[DTYPE], qw: Scalar[DTYPE],
    hx: Scalar[DTYPE], hy: Scalar[DTYPE], hz: Scalar[DTYPE],
    vert_adr: Int, poly_adr: Int,
    mesh_verts: TileTensor[DTYPE, L_MESH_VERTS, MutAnyOrigin],
    mesh_polys: TileTensor[DTYPE, L_MESH_POLYS, MutAnyOrigin],
    mesh_polyvert: TileTensor[DTYPE, L_MESH_POLYVERT, MutAnyOrigin],
    mesh_polymap: TileTensor[DTYPE, L_MESH_POLYVERT, MutAnyOrigin],
    mesh_vert_polymap: TileTensor[DTYPE, L_MESH_VERT_POLYMAP, MutAnyOrigin],
    mut edge: Array[Scalar[DTYPE], MC_MAX_DEG * 3],
    mut endverts: Array[Scalar[DTYPE], MC_MAX_DEG * 3],
) -> Int:
    """`geomEdgeNormals` — the directions of the edges a geom's contact
    feature can lie along, into `edge`, with each edge's far end in
    `endverts`. ⚠ INTO ITS OWN BUFFER since MuJoCo 4.0: until 3.17 they
    overwrote the geom's FACE normals, so a geom tried as the edge and not
    matched could not then be the face."""
    if g_type == GEOM_BOX:
        # the vertices their INDICES name: a support point may carry half a margin
        var ra = _box_corner_world[DTYPE](ia, gx, gy, gz, qx, qy, qz, qw, hx, hy, hz)
        ax = ra[0]; ay = ra[1]; az = ra[2]
        if dim == 2:
            var rb = _box_corner_world[DTYPE](ib, gx, gy, gz, qx, qy, qz, qw, hx, hy, hz)
            bx = rb[0]; by = rb[1]; bz = rb[2]
        return _box_edge_normals[DTYPE](
            dim, ax, ay, az, bx, by, bz, ia,
            gx, gy, gz, qx, qy, qz, qw, hx, hy, hz,
            edge, endverts,
        )
    elif g_type == GEOM_MESH:
        var ra = _mesh_vertex_world[DTYPE](ia, gx, gy, gz, qx, qy, qz, qw, mesh_verts, vert_adr)
        ax = ra[0]; ay = ra[1]; az = ra[2]
        if dim == 2:
            var rb = _mesh_vertex_world[DTYPE](ib, gx, gy, gz, qx, qy, qz, qw, mesh_verts, vert_adr)
            bx = rb[0]; by = rb[1]; bz = rb[2]
        return _mesh_edge_normals[DTYPE](
            dim, ax, ay, az, bx, by, bz, ia,
            gx, gy, gz, qx, qy, qz, qw, vert_adr, poly_adr,
            mesh_verts, mesh_polys, mesh_polyvert, mesh_polymap,
            mesh_vert_polymap, edge, endverts,
        )
    elif g_type == GEOM_CYLINDER or g_type == GEOM_CAPSULE:
        # `cylinderEdgeNormals`, `capsuleEdgeNormals`: the axis. The edge
        # itself is recovered once the face it lies on is known
        # (`_cylinder_edge`, `_capsule_edge`).
        if g_type == GEOM_CAPSULE or dim < 3:
            var cyl = quat_rotate[DTYPE](
                qx, qy, qz, qw, Scalar[DTYPE](0), Scalar[DTYPE](0), Scalar[DTYPE](1)
            )
            edge[0] = cyl[0]
            edge[1] = cyl[1]
            edge[2] = cyl[2]
            return 1
        return 0
    return 0


@always_inline
def _prism_edge_normals[
    DTYPE: DType
](
    dim: Int,
    mut ax: Scalar[DTYPE], mut ay: Scalar[DTYPE], mut az: Scalar[DTYPE],
    ia: Int, ib: Int,
    prism: Array[Scalar[DTYPE], 18],
    mut edge: Array[Scalar[DTYPE], MC_MAX_DEG * 3],
    mut endverts: Array[Scalar[DTYPE], MC_MAX_DEG * 3],
) -> Int:
    """`hfieldEdgeNormals` (MuJoCo 4.1, `6c95a0eae`): the edges of the prism's
    top or bottom triangle at the support vertex `ia`, or the one from `ia` to
    `ib`. A vertical edge, or a side wall's diagonal, is none."""
    var base = 3 if ia >= 3 else 0
    ax = prism[3 * ia + 0]
    ay = prism[3 * ia + 1]
    az = prism[3 * ia + 2]
    var cnt = 0
    for k in range(base, base + 3):
        if k != ia and (dim == 1 or (dim == 2 and k == ib)):
            var ex = prism[3 * k + 0] - ax
            var ey = prism[3 * k + 1] - ay
            var ez = prism[3 * k + 2] - az
            var l = sqrt(ex * ex + ey * ey + ez * ez)
            if l > Scalar[DTYPE](0):
                ex /= l
                ey /= l
                ez /= l
            edge[3 * cnt + 0] = ex
            edge[3 * cnt + 1] = ey
            edge[3 * cnt + 2] = ez
            endverts[3 * cnt + 0] = prism[3 * k + 0]
            endverts[3 * cnt + 1] = prism[3 * k + 1]
            endverts[3 * cnt + 2] = prism[3 * k + 2]
            cnt += 1
    return cnt


def native_multicontact_pair(gi_type: Int, gj_type: Int) -> Bool:
    """`maxContacts` > 1. Two geoms with flat faces (BOX, MESH, and CYLINDER
    since MuJoCo 3.13) give up to 4 points; a CAPSULE, which has edges only,
    against a geom with faces gives up to 2 (since 3.15). BOX x BOX,
    CAPSULE x BOX and CAPSULE x CAPSULE have their own colliders and never
    ask."""
    var face_i = (
        gi_type == GEOM_BOX or gi_type == GEOM_MESH or gi_type == GEOM_CYLINDER
    )
    var face_j = (
        gj_type == GEOM_BOX or gj_type == GEOM_MESH or gj_type == GEOM_CYLINDER
    )
    if gi_type == GEOM_BOX and gj_type == GEOM_BOX:
        return False
    if face_i and face_j:
        return True
    return (gi_type == GEOM_CAPSULE and face_j) or (
        face_i and gj_type == GEOM_CAPSULE
    )


def native_multicontact_contacts[
    DTYPE: DType,
    D: DimsLike,
    L_MESH_VERTS: TensorLayout,
    L_MESH_POLYS: TensorLayout,
    L_MESH_POLYVERT: TensorLayout,
    L_MESH_VERT_POLYMAP: TensorLayout,
    L_CONTACTS: TensorLayout,
    L_WS: TensorLayout,
    # ⚠ `SPEC` IS THE SPECULATIVE CALLER'S FORM (`collision/continuous.mojo`,
    # the host only) AND THE DEFAULT INSTANTIATION DOES NOT CONTAIN A LINE OF
    # IT: every difference below is under `comptime if SPEC`. It is
    # `mjc_multicontact` as `mjc_advanceGeomPair` calls it:
    #   - a PLANE is a geom (`planeNormals`, `planeFace`, no face tolerance);
    #   - any two types (box against box included) and up to 4 points;
    #   - the points are RETURNED, not made into contact records: point `k`
    #     is written to `contacts[env, SPEC_OUT + 7 * k + 0..6]` as
    #     `x1 (3), x2 (3), dist`. The caller passes its CCD workspace as
    #     `contacts` and its row as `env`; `SPEC_OUT` is the second GJK
    #     simplex's place in it, which only EPA uses.
    SPEC: Bool = False,
    # 18 WHEN GEOM 1 IS A HEIGHT FIELD PRISM (`hfield_convex.mojo`), its six
    # vertices in `prism` and geom 2 in the field's frame; 1 for every other
    # caller, whose instantiation has none of the prism's lines.
    NPRISM: Int = 1,
](
    env: Int, body_a: Int, body_b: Int,
    gi_type: Int,
    pix: Scalar[DTYPE], piy: Scalar[DTYPE], piz: Scalar[DTYPE],
    qix: Scalar[DTYPE], qiy: Scalar[DTYPE], qiz: Scalar[DTYPE],
    qiw: Scalar[DTYPE],
    hxi: Scalar[DTYPE], hyi: Scalar[DTYPE], hzi: Scalar[DTYPE],
    # a cylinder's or a capsule's radius and half length (unread for a box
    # or a mesh)
    rad_i: Scalar[DTYPE], hl_i: Scalar[DTYPE],
    rbound_i: Scalar[DTYPE], va1: Int, mnv1: Int, pa1: Int, pn1: Int,
    gj_type: Int,
    pjx: Scalar[DTYPE], pjy: Scalar[DTYPE], pjz: Scalar[DTYPE],
    qjx: Scalar[DTYPE], qjy: Scalar[DTYPE], qjz: Scalar[DTYPE],
    qjw: Scalar[DTYPE],
    hxj: Scalar[DTYPE], hyj: Scalar[DTYPE], hzj: Scalar[DTYPE],
    rad_j: Scalar[DTYPE], hl_j: Scalar[DTYPE],
    rbound_j: Scalar[DTYPE], va2: Int, mnv2: Int, pa2: Int, pn2: Int,
    dims: D,
    mesh_verts: TileTensor[DTYPE, L_MESH_VERTS, MutAnyOrigin],
    mesh_polys: TileTensor[DTYPE, L_MESH_POLYS, MutAnyOrigin],
    mesh_polyvert: TileTensor[DTYPE, L_MESH_POLYVERT, MutAnyOrigin],
    mesh_polymap: TileTensor[DTYPE, L_MESH_POLYVERT, MutAnyOrigin],
    mesh_vert_polymap: TileTensor[DTYPE, L_MESH_VERT_POLYMAP, MutAnyOrigin],
    wf1: Array[Scalar[DTYPE], 9],
    wf2: Array[Scalar[DTYPE], 9],
    # from geom 1 to geom 2 at the contact: MINUS EPA's normal (MuJoCo 4.2,
    # `1392a6ad4`), or for `SPEC` the difference of the witness points, which
    # is what it was for every caller until 4.1. Only its direction matters.
    dir0x: Scalar[DTYPE], dir0y: Scalar[DTYPE], dir0z: Scalar[DTYPE],
    # The witness face's support indices from `gjk_epa_witness` (object 1's
    # three, then object 2's), -1 where EPA had none.
    wfi: Array[Int, 6],
    dist0: Scalar[DTYPE],
    contact_margin: Scalar[DTYPE],
    contact_friction: Scalar[DTYPE],
    contact_friction_spin: Scalar[DTYPE],
    contact_friction_roll: Scalar[DTYPE],
    contact_condim: Int,
    flip_normal: Bool,
    contacts: TileTensor[DTYPE, L_CONTACTS, MutAnyOrigin],
    # The polygon buffers, one row per env — see `ccd_workspace.mojo`. This
    # routine shares `d.ccd_ws` with EPA and uses a DISJOINT region of it.
    ws: TileTensor[DTYPE, L_WS, MutAnyOrigin],
    wrow: Int,
    mut num_contacts: Int,
    # ⚠ THE GAP HALF OF THE PAIR'S MARGIN, DEFAULTED TO 0 SO EVERY
    # EXISTING CALL SITE IS UNCHANGED. `contact_margin` is the narrowphase
    # CUTOFF (`margin + gap`); what a contact STORES as its
    # `includemargin` is `contact_margin - contact_gap`, and the solver excludes
    # `dist >= includemargin`. See `GEOM_IDX_GAP`.
    contact_gap: Scalar[DTYPE] = Scalar[DTYPE](0),
    # The emission cap. -1 = the model's `max_contacts` (every serial
    # caller); the block-per-env collision kernel passes the end of the
    # thread's staging window instead, so a routine cannot write past it.
    max_contacts_in: Int = -1,
    prism: Array[Scalar[DTYPE], NPRISM] = Array[Scalar[DTYPE], NPRISM](
        fill=Scalar[DTYPE](0)
    ),
) -> Int:
    """`multicontact` — emit the clipped face manifold, or 0 if there is none.

    Returns the number of contact records written. A return of 0 means the two
    contact features do not line up as face/face, edge/face or face/edge, and
    the caller must emit its single EPA point instead — that is exactly what
    the reference does by leaving `status->nx` at 1.

    ⚠ THE OPERANDS MUST ARRIVE IN MuJoCo'S ORDER, LOWER GEOM TYPE FIRST, and
    `flip_normal` is what lets the caller do that without disturbing the
    record's `body_a = gi` invariant. `mj_collideGeoms` sorts the pair so
    `type1 <= type2` before dispatching, and BOX (6) sorts before MESH (7), so
    the reference ALWAYS runs a box/mesh pair with the box as obj1. This
    routine is not symmetric in its operands — the edge/face branch tests
    `nface1 < 3 and nface1 <= nface2`, which prefers geom1 as the edge — so
    running it in geom-index order picks a different feature on exactly the
    poses where the two disagree. Measured: with the operands in our own order,
    `box x mesh` matched MuJoCo exactly (339/339 points, |dn| 2.8e-13) while
    `mesh x box`, the SAME PAIR declared the other way round, had 9 count
    mismatches and fell back to the single EPA point often enough to leave
    |dn| at 1.5e-3.

    When the caller swaps, the manifold normal comes out as `obj2 -> obj1`,
    which is `gi -> gj`; the record wants `body_b -> body_a`, so it is negated.
    """
    var max_contacts = (
        max_contacts_in if max_contacts_in >= 0 else dims.get_max_contacts()
    )
    # A mesh with no polygons (a degenerate hull) is skipped, as MuJoCo skips
    # `!obj->data.mesh.mesh_polynum`.
    if gi_type == GEOM_MESH and pn1 <= 0:
        return 0
    if gj_type == GEOM_MESH and pn2 <= 0:
        return 0

    var scale = rbound_i if rbound_i < rbound_j else rbound_j
    if scale <= Scalar[DTYPE](0):
        scale = Scalar[DTYPE](1)

    # ---- the support INDEX of each point, then `simplexDim` on the indices --
    # ⚠ INDICES, NOT POSITIONS (MuJoCo's own test, and since 3.17 the only
    # one that works): with a margin the deep phase's support points are
    # pushed margin/2 along the query direction, so one box corner reached in
    # two directions is two different points. A box corner's index is the sign
    # pattern of its local position, a mesh vertex's is carried by EPA (or
    # found by the nearest vertex), a cylinder's is its CAP (0 = +z, 1 = -z),
    # so three points of one rim are one "vertex", and a capsule has none.
    _ = scale
    var a1x = wf1[0]; var a1y = wf1[1]; var a1z = wf1[2]
    var b1x = wf1[3]; var b1y = wf1[4]; var b1z = wf1[5]
    var c1x = wf1[6]; var c1y = wf1[7]; var c1z = wf1[8]
    var i1a = 0; var i1b = 0; var i1c = 0
    var l1a = _to_local[DTYPE](a1x, a1y, a1z, pix, piy, piz, qix, qiy, qiz, qiw)
    var l1b = _to_local[DTYPE](b1x, b1y, b1z, pix, piy, piz, qix, qiy, qiz, qiw)
    var l1c = _to_local[DTYPE](c1x, c1y, c1z, pix, piy, piz, qix, qiy, qiz, qiw)
    if gi_type == GEOM_BOX:
        i1a = _box_corner_index[DTYPE](l1a[0], l1a[1], l1a[2])
        i1b = _box_corner_index[DTYPE](l1b[0], l1b[1], l1b[2])
        i1c = _box_corner_index[DTYPE](l1c[0], l1c[1], l1c[2])
    elif gi_type == GEOM_CYLINDER:
        i1a = 0 if l1a[2] > Scalar[DTYPE](0) else 1
        i1b = 0 if l1b[2] > Scalar[DTYPE](0) else 1
        i1c = 0 if l1c[2] > Scalar[DTYPE](0) else 1
    elif gi_type == GEOM_MESH:
        i1a = wfi[0] if wfi[0] >= 0 else _mesh_vertex_index[DTYPE](
            l1a[0], l1a[1], l1a[2], mesh_verts, va1, mnv1
        )
        i1b = wfi[1] if wfi[1] >= 0 else _mesh_vertex_index[DTYPE](
            l1b[0], l1b[1], l1b[2], mesh_verts, va1, mnv1
        )
        i1c = wfi[2] if wfi[2] >= 0 else _mesh_vertex_index[DTYPE](
            l1c[0], l1c[1], l1c[2], mesh_verts, va1, mnv1
        )
        if i1a < 0 or i1b < 0 or i1c < 0:
            return 0
    comptime if NPRISM == 18:
        i1a = wfi[0]
        i1b = wfi[1]
        i1c = wfi[2]
    var nface1 = 1
    if i1a != i1b:
        nface1 = 2 if (i1c == i1a or i1c == i1b) else 3
    elif i1a != i1c:
        b1x = c1x; b1y = c1y; b1z = c1z
        i1b = i1c
        nface1 = 2
    comptime if SPEC:
        if gi_type == GEOM_PLANE:
            nface1 = 3

    var a2x = wf2[0]; var a2y = wf2[1]; var a2z = wf2[2]
    var b2x = wf2[3]; var b2y = wf2[4]; var b2z = wf2[5]
    var c2x = wf2[6]; var c2y = wf2[7]; var c2z = wf2[8]
    var i2a = 0; var i2b = 0; var i2c = 0
    var l2a = _to_local[DTYPE](a2x, a2y, a2z, pjx, pjy, pjz, qjx, qjy, qjz, qjw)
    var l2b = _to_local[DTYPE](b2x, b2y, b2z, pjx, pjy, pjz, qjx, qjy, qjz, qjw)
    var l2c = _to_local[DTYPE](c2x, c2y, c2z, pjx, pjy, pjz, qjx, qjy, qjz, qjw)
    if gj_type == GEOM_BOX:
        i2a = _box_corner_index[DTYPE](l2a[0], l2a[1], l2a[2])
        i2b = _box_corner_index[DTYPE](l2b[0], l2b[1], l2b[2])
        i2c = _box_corner_index[DTYPE](l2c[0], l2c[1], l2c[2])
    elif gj_type == GEOM_CYLINDER:
        i2a = 0 if l2a[2] > Scalar[DTYPE](0) else 1
        i2b = 0 if l2b[2] > Scalar[DTYPE](0) else 1
        i2c = 0 if l2c[2] > Scalar[DTYPE](0) else 1
    elif gj_type == GEOM_MESH:
        i2a = wfi[3] if wfi[3] >= 0 else _mesh_vertex_index[DTYPE](
            l2a[0], l2a[1], l2a[2], mesh_verts, va2, mnv2
        )
        i2b = wfi[4] if wfi[4] >= 0 else _mesh_vertex_index[DTYPE](
            l2b[0], l2b[1], l2b[2], mesh_verts, va2, mnv2
        )
        i2c = wfi[5] if wfi[5] >= 0 else _mesh_vertex_index[DTYPE](
            l2c[0], l2c[1], l2c[2], mesh_verts, va2, mnv2
        )
        if i2a < 0 or i2b < 0 or i2c < 0:
            return 0
    var nface2 = 1
    if i2a != i2b:
        nface2 = 2 if (i2c == i2a or i2c == i2b) else 3
    elif i2a != i2c:
        b2x = c2x; b2y = c2y; b2z = c2z
        i2b = i2c
        nface2 = 2
    comptime if SPEC:
        if gj_type == GEOM_PLANE:
            nface2 = 3

    # ---- the contact direction ----------------------------------------------
    var dirx = dir0x
    var diry = dir0y
    var dirz = dir0z
    # `SPEC`: with a plane the direction is the plane's normal — MINUS it when
    # the plane is geom 1, PLUS it when it is geom 2, as the reference has it.
    var pl_i = False
    var pl_j = False
    comptime if SPEC:
        pl_i = gi_type == GEOM_PLANE
        pl_j = gj_type == GEOM_PLANE
        if pl_i:
            var pn_i = quat_rotate[DTYPE](
                qix, qiy, qiz, qiw, Scalar[DTYPE](0), Scalar[DTYPE](0),
                Scalar[DTYPE](1),
            )
            dirx = -pn_i[0]; diry = -pn_i[1]; dirz = -pn_i[2]
        elif pl_j:
            var pn_j = quat_rotate[DTYPE](
                qjx, qjy, qjz, qjw, Scalar[DTYPE](0), Scalar[DTYPE](0),
                Scalar[DTYPE](1),
            )
            dirx = pn_j[0]; diry = pn_j[1]; dirz = pn_j[2]
    var dirlen = sqrt(dirx * dirx + diry * diry + dirz * dirz)

    var n1 = Array[Scalar[DTYPE], MC_MAX_DEG * 3](fill=Scalar[DTYPE](0))
    var n2 = Array[Scalar[DTYPE], MC_MAX_DEG * 3](fill=Scalar[DTYPE](0))
    var idx1 = Array[Int, MC_MAX_DEG](fill=0)
    var idx2 = Array[Int, MC_MAX_DEG](fill=0)
    var endverts = Array[Scalar[DTYPE], MC_MAX_DEG * 3](
        fill=Scalar[DTYPE](0)
    )

    var nn1 = 0
    if gi_type == GEOM_BOX:
        nn1 = _box_normals[DTYPE](
            nface1, i1a, i1b, i1c, qix, qiy, qiz, qiw,
            -dirx, -diry, -dirz, n1, idx1,
        )
    elif gi_type == GEOM_MESH:
        nn1 = _mesh_normals[DTYPE](
            nface1, i1a, i1b, i1c, qix, qiy, qiz, qiw, va1, pa1,
            mesh_polys, mesh_polymap, mesh_vert_polymap, n1, idx1,
        )
    elif gi_type == GEOM_CYLINDER:
        # `cylinderNormals`: a cap's normal, when the three support points are
        # on one cap; the round side has no face.
        if nface1 == 1:
            var ax1 = quat_rotate[DTYPE](
                qix, qiy, qiz, qiw, Scalar[DTYPE](0), Scalar[DTYPE](0),
                Scalar[DTYPE](-1) if i1a != 0 else Scalar[DTYPE](1),
            )
            n1[0] = ax1[0]
            n1[1] = ax1[1]
            n1[2] = ax1[2]
            idx1[0] = i1a
            nn1 = 1
    comptime if SPEC:
        if pl_i:
            # `planeNormals`
            n1[0] = -dirx; n1[1] = -diry; n1[2] = -dirz
            idx1[0] = 0
            nn1 = 1
    comptime if NPRISM == 18:
        # `hfieldNormals`: the top or the bottom, when every support vertex
        # is on it; a side wall has no face, and its contact stays one point
        if i1a >= 3 and i1b >= 3 and i1c >= 3:
            var tn = _plane_normal[DTYPE](
                prism[9], prism[10], prism[11],
                prism[12], prism[13], prism[14],
                prism[15] - prism[9], prism[16] - prism[10],
                prism[17] - prism[11],
            )
            n1[0] = tn[0]
            n1[1] = tn[1]
            n1[2] = tn[2]
            idx1[0] = 0
            nn1 = 1
        elif i1a < 3 and i1b < 3 and i1c < 3:
            n1[2] = Scalar[DTYPE](-1)
            idx1[0] = 1
            nn1 = 1
    var nn2 = 0
    if gj_type == GEOM_BOX:
        nn2 = _box_normals[DTYPE](
            nface2, i2a, i2b, i2c, qjx, qjy, qjz, qjw,
            dirx, diry, dirz, n2, idx2,
        )
    elif gj_type == GEOM_MESH:
        nn2 = _mesh_normals[DTYPE](
            nface2, i2a, i2b, i2c, qjx, qjy, qjz, qjw, va2, pa2,
            mesh_polys, mesh_polymap, mesh_vert_polymap, n2, idx2,
        )
    elif gj_type == GEOM_CYLINDER:
        if nface2 == 1:
            var ax2 = quat_rotate[DTYPE](
                qjx, qjy, qjz, qjw, Scalar[DTYPE](0), Scalar[DTYPE](0),
                Scalar[DTYPE](-1) if i2a != 0 else Scalar[DTYPE](1),
            )
            n2[0] = ax2[0]
            n2[1] = ax2[1]
            n2[2] = ax2[2]
            idx2[0] = i2a
            nn2 = 1
    comptime if SPEC:
        if pl_j:
            n2[0] = dirx; n2[1] = diry; n2[2] = dirz
            idx2[0] = 0
            nn2 = 1

    var ri = 0
    var rj = 0
    var edgecon1 = False
    var edgecon2 = False
    comptime if MC_DEBUG:
        print(
            "    [mc] types", gi_type, gj_type,
            " nface", nface1, nface2, " nnorms", nn1, nn2,
            " dirlen", dirlen,
        )
        for t in range(nn1):
            print("      n1[", t, "] =", n1[t * 3 + 0], n1[t * 3 + 1],
                  n1[t * 3 + 2], " idx", idx1[t])
        for t in range(nn2):
            print("      n2[", t, "] =", n2[t * 3 + 0], n2[t * 3 + 1],
                  n2[t * 3 + 2], " idx", idx2[t])
    var edge = Array[Scalar[DTYPE], MC_MAX_DEG * 3](fill=Scalar[DTYPE](0))
    # "planes skip face tolerance"
    var face_tol = Scalar[DTYPE](MC_FACE_TOL)
    comptime if SPEC:
        if pl_i or pl_j:
            face_tol = Scalar[DTYPE](0)
    if not _aligned_faces[DTYPE](
        n1, nn1, n2, nn2, dirx, diry, dirz, ri, rj, face_tol
    ):
        # ⚠ MuJoCo 4.0 (`3bbf510d4`): no two faces line up, so one geom's
        # EDGE against the other's face. A geom can be the edge only if its
        # feature is not a face and the other geom has face normals. Geom 1
        # is tried first, unless geom 2's feature is the smaller one (or geom
        # 2 has no face normals) and geom 1 has face normals; and when the
        # first does not match THE OTHER IS TRIED, where 3.17 gave up. The
        # edge directions go in their own buffer: until 3.17 they overwrote
        # the geom's face normals, which the second attempt needs.
        #
        # ⚠ BOTH ATTEMPTS ARE EVALUATED, THEN ONE IS CHOSEN, in straight-line
        # code. The reference loops over the two in its order and stops at
        # the first match; the result is the same, since an attempt has no
        # effect on the other (each keeps its own matched pair and its own
        # edge end).
        var m1 = False
        var m2 = False
        var ri1 = 0
        var rj1 = 0
        var ri2 = 0
        var rj2 = 0
        var e1x = Scalar[DTYPE](0)
        var e1y = Scalar[DTYPE](0)
        var e1z = Scalar[DTYPE](0)
        var e2x = Scalar[DTYPE](0)
        var e2y = Scalar[DTYPE](0)
        var e2z = Scalar[DTYPE](0)
        if nface1 < 3 and nn2 > 0:
            var ne: Int
            comptime if NPRISM == 18:
                ne = _prism_edge_normals[DTYPE](
                    nface1, a1x, a1y, a1z, i1a, i1b,
                    rebind[Array[Scalar[DTYPE], 18]](prism), edge, endverts,
                )
            else:
                ne = _geom_edge_normals[DTYPE](
                    gi_type, nface1, a1x, a1y, a1z, b1x, b1y, b1z, i1a, i1b,
                    pix, piy, piz, qix, qiy, qiz, qiw, hxi, hyi, hzi,
                    va1, pa1, mesh_verts, mesh_polys, mesh_polyvert,
                    mesh_polymap, mesh_vert_polymap,
                    edge, endverts,
                )
            m1 = _aligned_face_edge[DTYPE](
                edge, ne, n2, nn2, dirx, diry, dirz, ri1, rj1, face_tol
            )
            if m1:
                e1x = endverts[ri1 * 3 + 0]
                e1y = endverts[ri1 * 3 + 1]
                e1z = endverts[ri1 * 3 + 2]
        if nface2 < 3 and nn1 > 0:
            var ne = _geom_edge_normals[DTYPE](
                gj_type, nface2, a2x, a2y, a2z, b2x, b2y, b2z, i2a, i2b,
                pjx, pjy, pjz, qjx, qjy, qjz, qjw, hxj, hyj, hzj,
                va2, pa2, mesh_verts, mesh_polys, mesh_polyvert,
                mesh_polymap, mesh_vert_polymap,
                edge, endverts,
            )
            m2 = _aligned_face_edge[DTYPE](
                edge, ne, n1, nn1, -dirx, -diry, -dirz, ri2, rj2, face_tol
            )
            if m2:
                e2x = endverts[ri2 * 3 + 0]
                e2y = endverts[ri2 * 3 + 1]
                e2z = endverts[ri2 * 3 + 2]
        var second_first = (
            (nface2 < nface1 or nn2 == 0) and nface2 < 3 and nn1 > 0
        )
        if second_first:
            edgecon2 = m2
            edgecon1 = m1 and not m2
        else:
            edgecon1 = m1
            edgecon2 = m2 and not m1
        if edgecon1:
            ri = ri1
            rj = rj1
            endverts[ri * 3 + 0] = e1x
            endverts[ri * 3 + 1] = e1y
            endverts[ri * 3 + 2] = e1z
        elif edgecon2:
            ri = ri2
            rj = rj2
            endverts[ri * 3 + 0] = e2x
            endverts[ri * 3 + 1] = e2y
            endverts[ri * 3 + 2] = e2z
        else:
            return 0

    # ---- recover each geom's matching face (or edge) ------------------------
    # `face1` / `face2` are `MC_WS_FACE1` / `MC_WS_FACE2` in the workspace row.
    var nf1 = 0
    var nf2 = 0

    var cyl_ok = True
    # the matched FACE's normal, read once into locals: the cylinder's edge
    # is recovered from it
    var mfx = Scalar[DTYPE](0)
    var mfy = Scalar[DTYPE](0)
    var mfz = Scalar[DTYPE](0)
    if edgecon1:
        mfx = n2[rj * 3 + 0]
        mfy = n2[rj * 3 + 1]
        mfz = n2[rj * 3 + 2]
    elif edgecon2:
        mfx = n1[rj * 3 + 0]
        mfy = n1[rj * 3 + 1]
        mfz = n1[rj * 3 + 2]

    if edgecon1:
        if gi_type == GEOM_CYLINDER:
            # a cylinder's edge is found from the face it meets (4.0.1)
            var ce = _cylinder_edge[DTYPE](
                pix, piy, piz, qix, qiy, qiz, qiw, rad_i, hl_i,
                mfx, mfy, mfz,
            )
            cyl_ok = ce[0]
            a1x = ce[1]
            a1y = ce[2]
            a1z = ce[3]
            endverts[ri * 3 + 0] = ce[4]
            endverts[ri * 3 + 1] = ce[5]
            endverts[ri * 3 + 2] = ce[6]
        elif gi_type == GEOM_CAPSULE:
            var ce = _capsule_edge[DTYPE](
                pix, piy, piz, qix, qiy, qiz, qiw, rad_i, hl_i,
                mfx, mfy, mfz,
            )
            a1x = ce[0]
            a1y = ce[1]
            a1z = ce[2]
            endverts[ri * 3 + 0] = ce[3]
            endverts[ri * 3 + 1] = ce[4]
            endverts[ri * 3 + 2] = ce[5]
        ws[wrow, MC_WS_FACE1 + 0] = a1x
        ws[wrow, MC_WS_FACE1 + 1] = a1y
        ws[wrow, MC_WS_FACE1 + 2] = a1z
        ws[wrow, MC_WS_FACE1 + 3] = endverts[ri * 3 + 0]
        ws[wrow, MC_WS_FACE1 + 4] = endverts[ri * 3 + 1]
        ws[wrow, MC_WS_FACE1 + 5] = endverts[ri * 3 + 2]
        nf1 = 2 if cyl_ok else 0
    else:
        var ind = idx1[rj] if edgecon2 else idx1[ri]
        if gi_type == GEOM_BOX:
            nf1 = _box_face[DTYPE](
                ws, wrow, MC_WS_FACE1,
                ind, pix, piy, piz, qix, qiy, qiz, qiw, hxi, hyi, hzi,
            )
        elif gi_type == GEOM_MESH:
            nf1 = _mesh_face[DTYPE](
                ws, wrow, MC_WS_FACE1,
                ind, pix, piy, piz, qix, qiy, qiz, qiw, va1, pa1,
                mesh_verts, mesh_polys, mesh_polyvert,
            )
        elif gi_type == GEOM_CYLINDER:
            nf1 = _cylinder_face[DTYPE](
                ws, wrow, MC_WS_FACE1,
                ind, pix, piy, piz, qix, qiy, qiz, qiw, rad_i, hl_i,
            )
        comptime if SPEC:
            if pl_i:
                # `planeFace`: no vertex, the plane's own point
                ws[wrow, MC_WS_FACE1 + 0] = pix
                ws[wrow, MC_WS_FACE1 + 1] = piy
                ws[wrow, MC_WS_FACE1 + 2] = piz
        comptime if NPRISM == 18:
            # `hfieldFace`: the top is 3, 5, 4 and the bottom 0, 1, 2
            for v in range(3):
                var pv = v
                if ind == 0:
                    pv = 3 if v == 0 else 6 - v
                for x in range(3):
                    ws[wrow, MC_WS_FACE1 + 3 * v + x] = prism[3 * pv + x]
            nf1 = 3

    if edgecon2:
        if gj_type == GEOM_CYLINDER:
            var ce = _cylinder_edge[DTYPE](
                pjx, pjy, pjz, qjx, qjy, qjz, qjw, rad_j, hl_j,
                mfx, mfy, mfz,
            )
            cyl_ok = ce[0]
            a2x = ce[1]
            a2y = ce[2]
            a2z = ce[3]
            endverts[ri * 3 + 0] = ce[4]
            endverts[ri * 3 + 1] = ce[5]
            endverts[ri * 3 + 2] = ce[6]
        elif gj_type == GEOM_CAPSULE:
            var ce = _capsule_edge[DTYPE](
                pjx, pjy, pjz, qjx, qjy, qjz, qjw, rad_j, hl_j,
                mfx, mfy, mfz,
            )
            a2x = ce[0]
            a2y = ce[1]
            a2z = ce[2]
            endverts[ri * 3 + 0] = ce[3]
            endverts[ri * 3 + 1] = ce[4]
            endverts[ri * 3 + 2] = ce[5]
        ws[wrow, MC_WS_FACE2 + 0] = a2x
        ws[wrow, MC_WS_FACE2 + 1] = a2y
        ws[wrow, MC_WS_FACE2 + 2] = a2z
        ws[wrow, MC_WS_FACE2 + 3] = endverts[ri * 3 + 0]
        ws[wrow, MC_WS_FACE2 + 4] = endverts[ri * 3 + 1]
        ws[wrow, MC_WS_FACE2 + 5] = endverts[ri * 3 + 2]
        nf2 = 2 if cyl_ok else 0
    else:
        if gj_type == GEOM_BOX:
            nf2 = _box_face[DTYPE](
                ws, wrow, MC_WS_FACE2,
                idx2[rj], pjx, pjy, pjz, qjx, qjy, qjz, qjw,
                hxj, hyj, hzj,
            )
        elif gj_type == GEOM_MESH:
            nf2 = _mesh_face[DTYPE](
                ws, wrow, MC_WS_FACE2,
                idx2[rj], pjx, pjy, pjz, qjx, qjy, qjz, qjw, va2, pa2,
                mesh_verts, mesh_polys, mesh_polyvert,
            )
        elif gj_type == GEOM_CYLINDER:
            nf2 = _cylinder_face[DTYPE](
                ws, wrow, MC_WS_FACE2,
                idx2[rj], pjx, pjy, pjz, qjx, qjy, qjz, qjw, rad_j, hl_j,
            )
        comptime if SPEC:
            if pl_j:
                ws[wrow, MC_WS_FACE2 + 0] = pjx
                ws[wrow, MC_WS_FACE2 + 1] = pjy
                ws[wrow, MC_WS_FACE2 + 2] = pjz
    comptime if SPEC:
        if (nf1 == 0 and not pl_i) or (nf2 == 0 and not pl_j):
            return 0
    else:
        if nf1 == 0 or nf2 == 0:
            return 0

    # `maxContacts` of the pair: 2 when one of the two is a capsule, else 4
    var nconmax = 4
    comptime if not SPEC:
        if gi_type == GEOM_CAPSULE or gj_type == GEOM_CAPSULE:
            nconmax = 2

    # ⚠ THE MARGIN LEFT TO APPLY (MuJoCo 3.17, `e15ecd842`). The faces below
    # are the BARE geoms' faces; each geom's half of the pair's margin is put
    # back on the witness points at the end, a capsule's too since 4.2.
    var m1 = Scalar[DTYPE](0.5) * contact_margin
    var m2 = m1
    var mrg_left = m1 + m2

    # ---- clip -------------------------------------------------------------
    # The clipped ring lands in `MC_WS_OUT`, each vertex with its signed
    # distance to the clipping face in `MC_WS_ODIST`. `cn` is the clipping
    # face's normal, `wd` the direction the second witness is taken along
    # (`wit_dir`), `nm` MuJoCo's `normal`: the direction of `x1 - x2`, which
    # the points are inflated along.
    var nx_out = 0
    var cnx: Scalar[DTYPE]
    var cny: Scalar[DTYPE]
    var cnz: Scalar[DTYPE]
    var wdx: Scalar[DTYPE]
    var wdy: Scalar[DTYPE]
    var wdz: Scalar[DTYPE]
    var nmx: Scalar[DTYPE]
    var nmy: Scalar[DTYPE]
    var nmz: Scalar[DTYPE]

    # the reference's three branches: "face1 is an edge or face2 is a plane",
    # "face2 is an edge or face1 is a plane", face against face
    var br1 = edgecon1
    var br2 = edgecon2
    comptime if SPEC:
        br1 = edgecon1 or pl_j
        br2 = (not br1) and (edgecon2 or pl_i)
    if br1:
        # face1 is an edge: clip it against face2. `polygonClip(x2, x1, ...)`.
        cnx = n2[rj * 3 + 0]; cny = n2[rj * 3 + 1]; cnz = n2[rj * 3 + 2]
        wdx = -cnx; wdy = -cny; wdz = -cnz
        nmx = wdx; nmy = wdy; nmz = wdz
    elif br2:
        # face2 is an edge: clip it against face1
        var ind2 = rj if edgecon2 else ri
        cnx = n1[ind2 * 3 + 0]; cny = n1[ind2 * 3 + 1]; cnz = n1[ind2 * 3 + 2]
        wdx = -cnx; wdy = -cny; wdz = -cnz
        nmx = cnx; nmy = cny; nmz = cnz
    else:
        # face against face
        cnx = n1[ri * 3 + 0]; cny = n1[ri * 3 + 1]; cnz = n1[ri * 3 + 2]
        wdx = n2[rj * 3 + 0]; wdy = n2[rj * 3 + 1]; wdz = n2[rj * 3 + 2]
        nmx = -wdx; nmy = -wdy; nmz = -wdz
    # one call for the three (4.2, `696c44bed`): one inlined copy, and the lanes
    # of a warp clip together
    var o_c1 = MC_WS_FACE2 if br1 else MC_WS_FACE1
    var o_c2 = MC_WS_FACE1 if br1 else MC_WS_FACE2
    var n_c1 = nf2 if br1 else nf1
    var n_c2 = nf1 if br1 else nf2
    if n_c2 == 2:
        nx_out = _edge_clip[DTYPE, PLANE=SPEC](
            ws, wrow, o_c1, n_c1, o_c2, cnx, cny, cnz, nconmax, mrg_left,
        )
    else:
        nx_out = _polygon_clip[DTYPE, PLANE=SPEC](
            ws, wrow, o_c1, n_c1, o_c2, n_c2, cnx, cny, cnz, nconmax, mrg_left,
        )

    comptime if MC_DEBUG:
        print(
            "    [mc] branch edge1", edgecon1, " edge2", edgecon2,
            " ri", ri, " rj", rj, " nf", nf1, nf2, " nx_out", nx_out,
            " normal", nmx, nmy, nmz,
        )
    if nx_out < 1:
        return 0

    # ---- emit ---------------------------------------------------------------
    # The record's normal points `body_b -> body_a`, the opposite of
    # `x1 - x2`, as the single-point emit stores it.
    var rnx = -nmx
    var rny = -nmy
    var rnz = -nmz
    if flip_normal:
        rnx = -rnx
        rny = -rny
        rnz = -rnz

    # `witnessOnFace` (3.17, `f640345f7`), per clipped vertex `v`:
    #   w1 = v projected on the clipping face's plane, along its normal
    #   dist = -dn * (n . wit_dir)         w2 = w1 - dist * wit_dir
    # with `dn` the distance to the plane: 4.2 (`1392a6ad4`), where 4.1 had
    # `(w1 - v) . wit_dir`, a difference of two positions.
    # On parallel faces `w2` is `v` again and `dist` the plane distance, as
    # before; on faces up to 5.1 degrees apart the second witness is now on
    # the line through `w1` along the OTHER face's normal. Then `inflate`:
    # each witness moves by its geom's half margin along `normal`, and
    # `con.dist = margin + (dist - margin1 - margin2)`.
    #
    # `dist0` (the EPA depth) does not reach a contact row; it stays in the
    # signature so the two narrow phases keep one call shape.
    _ = dist0
    _ = dirlen
    var written = 0
    for k in range(nx_out):
        comptime if not SPEC:
            if num_contacts >= max_contacts:
                break
        var off = num_contacts * CONTACT_SIZE
        var vx = _wv(ws, wrow, MC_WS_OUT, k, 0)
        var vy = _wv(ws, wrow, MC_WS_OUT, k, 1)
        var vz = _wv(ws, wrow, MC_WS_OUT, k, 2)
        var dn = _wr(ws, wrow, MC_WS_ODIST + k)
        var wax = vx - dn * cnx
        var way = vy - dn * cny
        var waz = vz - dn * cnz
        var dk = -dn * (cnx * wdx + cny * wdy + cnz * wdz)
        var wbx = wax - dk * wdx
        var wby = way - dk * wdy
        var wbz = waz - dk * wdz
        # `polygonClip(x2, x1, ...)` on the edge1 branch: the first witness
        # is geom 2's
        var x1x = wbx if br1 else wax
        var x1y = wby if br1 else way
        var x1z = wbz if br1 else waz
        var x2x = wax if br1 else wbx
        var x2y = way if br1 else wby
        var x2z = waz if br1 else wbz
        x1x += m1 * nmx
        x1y += m1 * nmy
        x1z += m1 * nmz
        x2x -= m2 * nmx
        x2y -= m2 * nmy
        x2z -= m2 * nmz
        dk -= mrg_left
        comptime if SPEC:
            if written < 4:
                var so = SPEC_OUT + 7 * written
                contacts[env, so + 0] = x1x
                contacts[env, so + 1] = x1y
                contacts[env, so + 2] = x1z
                contacts[env, so + 3] = x2x
                contacts[env, so + 4] = x2y
                contacts[env, so + 5] = x2z
                contacts[env, so + 6] = dk
                written += 1
            continue
        contacts[env, off + CONTACT_IDX_BODY_A] = Scalar[DTYPE](body_a)
        contacts[env, off + CONTACT_IDX_BODY_B] = Scalar[DTYPE](body_b)
        contacts[env, off + CONTACT_IDX_POS_X] = (x1x + x2x) * Scalar[DTYPE](0.5)
        contacts[env, off + CONTACT_IDX_POS_Y] = (x1y + x2y) * Scalar[DTYPE](0.5)
        contacts[env, off + CONTACT_IDX_POS_Z] = (x1z + x2z) * Scalar[DTYPE](0.5)
        contacts[env, off + CONTACT_IDX_NX] = rnx
        contacts[env, off + CONTACT_IDX_NY] = rny
        contacts[env, off + CONTACT_IDX_NZ] = rnz
        contacts[env, off + CONTACT_IDX_DIST] = contact_margin + dk
        contacts[
            env, off + CONTACT_IDX_INCLUDEMARGIN
        ] = contact_margin - contact_gap
        contacts[env, off + CONTACT_IDX_FRICTION] = contact_friction
        contacts[env, off + CONTACT_IDX_FRICTION_SPIN] = contact_friction_spin
        contacts[env, off + CONTACT_IDX_FRICTION_ROLL] = contact_friction_roll
        contacts[env, off + CONTACT_IDX_CONDIM] = Scalar[DTYPE](contact_condim)
        num_contacts += 1
        written += 1
    return written
