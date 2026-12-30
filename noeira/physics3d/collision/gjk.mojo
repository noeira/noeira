"""GJK/EPA for mesh collision over per-field tensors (migration P4).

Per-field port of gjk_gpu.mojo — arithmetic verbatim. The only change is
the mesh-vertex operand: instead of the flat model slab
(`model[0, mesh_vert_buf_off + i*3 + k]`) the functions take the
`mesh_verts` record tensor (`[NMESH_VERTS, 3]`, see Model) and a
vertex START index (`vert_adr`, MuJoCo `mesh_vertadr`) so reads become
`mesh_verts[vert_adr + i, k]`. Same floats, same iteration order.
"""

from std.time import perf_counter_ns
from std.ffi import _Global
from std.os import abort
from std.math import sqrt, abs
from layout import TileTensor, TensorLayout
from .ccd_workspace import (
    HW_WS_OFF,
    EPA_ITER_CAP,
    EPA_V_CAP,
    EPA_F_CAP,
    CCD_WS_SIZE,
    CCD_WS_SPX,
    CCD_WS_SPX2,
    SPX_STRIDE,
    EPA_V_STRIDE,
)
from .epa import (
    project_origin_plane,
    ev,
    set_ev,
    sv,
    set_sv,
    ef,
    eadj,
    set_eadj,
    efv,
    efd,
    efi,
    set_efi,
    emap,
    set_emap,
    ehor,
    set_center,
    attach_face,
    horizon,
    epa_witness,
    tri_point_intersect,
    same_side,
    test_tetra,
    rotmat120,
    ray_triangle,
    epa_minval,
    epa_mindist,
    epa_mindist4,
)
from .gjk_support import _subdistance, _project_origin_line, _s2d
from .gjk_support import (
    quat2mat,
    mat_t_vec3,
    local_to_global,
    support_sphere,
    support_capsule,
    support_box,
    support_cylinder,
    support_ellipsoid,
    support_prism_index,
    support_flex_elem,
)
from ..constants import (
    GEOM_SPHERE,
    GEOM_CAPSULE,
    GEOM_BOX,
    GEOM_CYLINDER,
    GEOM_ELLIPSOID,
    GEOM_HFIELD,
    GEOM_MESH,
    GEOM_FLEXELEM,
)
from ..kinematics.quat_math import quat_rotate, quat_rotate_inverse
from .mesh_seed import mesh_seed_bin
from ..gpu.constants import (
    MJ_CCD_TOLERANCE,
    MJ_CCD_ITERATIONS,
    MESH_OUTLINE_BASE,
    mesh_max_edge,
    MESH_SEED_N,
    MESH_SEED_MAGIC,
)

# Reuse CPU GJK parameters (verbatim from gjk_gpu.mojo)
comptime GJK_MAX_ITERATIONS: Int = 100
comptime GJK_TOLERANCE: Float64 = 1e-10

# ⚠⚠ `EPA_MAX_ITERATIONS` AND `EPA_TOLERANCE` ARE GONE. They were 64 and 1e-8
# — MuJoCo's are `opt.ccd_iterations` = 35 and `opt.ccd_tolerance` = 1e-6, and
# a model that set either was ignored. They now arrive as runtime arguments
# (`ccd_iter`, `ccd_tol`) carried in model META, defaulting to MuJoCo's, which
# is why the constants are DELETED rather than retuned: anything still reading
# them fails to compile instead of quietly keeping the old stopping rule.
#
# ⚠ TIGHTER WAS NOT SAFER. EPA's stopping rule picks WHICH boundary face it
# settles on and the contact NORMAL is that face's, so iterating past the
# reference walks away from it rather than toward it.

# `mjMINVAL` (`mjtnum.h`).
comptime MJ_MINVAL: Float64 = 1e-15

# ⚠ THE LENGTH OF `prism` THAT MEANS "OBJECT 2 MAY BE A FLEX ELEMENT": four
# vertices and `radius + margin/2` (`support_flex_elem`). Everything a flex
# element changes in this file is under `comptime if NPRISM == FLEX_NPRISM`,
# so no other instantiation (every collision kernel, the height field's 18)
# compiles one more instruction for it. Only `flex/convex.mojo` passes it.
comptime FLEX_NPRISM: Int = 13

# ⚠ AND THE LENGTH THAT MEANS "BOTH OBJECTS ARE FLEX ELEMENTS": object 1's
# element in `prism[0:13]`, object 2's in `prism[13:26]`, each as
# `FLEX_NPRISM` lays it out (`mjc_ElemElem` -> `mjc_ConvexElem` with two
# elements: a flex's self-collision). Neither object is a geom, so neither
# carries a half margin of its own nor takes the first phase. Only
# `flex/convex.mojo` passes it.
comptime FLEX2_NPRISM: Int = 26


# ⚠ HOW TO SEE INSIDE THE METAL KERNEL. With this on, `gjk_epa_witness`
# returns EPA's own counters — `(nverts, nfaces, face)` where the position goes
# and `(i0, i1, i2)` where the normal goes — so a GPU run can be read through
# the DOWNLOADABLE contact record.
#
# ⚠⚠ IT LIES ABOUT THE CONTACT WHILE IT IS ON. Off in every committed state.
#
# It exists because `print` does not, and because overwriting expendable
# columns of a record the kernel already writes is the ONLY technique that has
# ever worked on this target — see
# `feedback_metal_wide_per_thread_inlinearray_miscompute`, which was found that
# way twice.
#
# ⚠ AND TURNING IT ON IS ITSELF A MEASUREMENT. If the contact COUNT moves when
# this flag moves, the kernel is miscompiled: the count is decided by `dist`,
# which does not depend on the witness, so dead-coding `epa_witness` cannot
# change it. That is exactly how the heightfield GPU defect was caught — 11
# contacts with the flag off, 16 with it on, 15 and 15 after the simplex moved
# off the per-thread stack.
comptime EPA_DBG: Bool = False


# ⚠ A PHASE PROBE FOR `gjk_epa_witness`, off and free by default (the fourth of
# the family: `_CPU_PROBE`, `_EULER_PROBE`, `_COLL_PROBE`). On, every call prints
# one `[gprobe]` line: `sep` 1 for a separated exit, then nanoseconds and
# iteration counts for the GJK loop, the polytope construction and the EPA
# loop. Every timer block holds only timer lines (PERFORMANCE.md §13.16).
comptime _GJK_PROBE: Bool = False


# ⚠ A WALK-LENGTH PROBE FOR THE MESH HILL CLIMB, off and free by default (the
# fifth of the family). On, `hillclimb_support_index` counts its calls and
# the neighbourhood scans each walk takes (one scan = one dependent chain of
# global loads on the GPU), split cold (no usable warm vertex) / warm, and —
# when the driver has filled `ext` with a mesh's 27 grid extrema (MuJoCo
# 3.12's `mesh_extrema`, commit 83e621d7) — replays the SAME walk from
# 3.12's seed (the better of the warm vertex and the extremum of the query
# direction quantised onto the (-1,0,1)^3 grid) and counts THAT walk's
# scans and whether it landed on the same vertex. CPU only (`_Global`).
comptime _HILL_PROBE: Bool = False


struct _HillProbe(Movable):
    var calls: Int
    var scans: Int
    var cold_calls: Int
    var cold_scans: Int
    var linear: Int
    """Calls that fell back to the linear scan (no graph / tiny mesh)."""
    var seeded_scans: Int
    var seeded_cold_scans: Int
    var seed_beat_warm: Int
    var seed_mismatch: Int
    """Seeded walk landed on a different vertex (a tie, or a defect)."""
    var seed_mismatch_nontie: Int
    """...and the two landings' dots differ by more than 1e-6 relative."""
    var ordinal: Int
    """Call ordinal within the step; the driver zeroes it each step."""
    var prev_land: List[Int]
    """Landing vertex of the same ordinal's call in the previous step."""
    var xstep_scans: Int
    """Scans a walk from `prev_land` (cross-step warm start) would take."""
    var xstep_calls: Int
    var plane_calls: Int
    """Calls from the plane-mesh path (`_plane_mesh_contacts`)."""
    var ext_keys: List[Int]
    """`vert_adr` of each mesh with extrema in `ext` (27 entries each)."""
    var ext: List[Int]

    def __init__(out self):
        self.calls = 0
        self.scans = 0
        self.cold_calls = 0
        self.cold_scans = 0
        self.linear = 0
        self.seeded_scans = 0
        self.seeded_cold_scans = 0
        self.seed_beat_warm = 0
        self.seed_mismatch = 0
        self.seed_mismatch_nontie = 0
        self.ordinal = 0
        self.prev_land = List[Int]()
        for _ in range(256):
            self.prev_land.append(-1)
        self.xstep_scans = 0
        self.xstep_calls = 0
        self.plane_calls = 0
        self.ext_keys = List[Int]()
        self.ext = List[Int]()

    def reset_counts(mut self):
        self.calls = 0
        self.scans = 0
        self.cold_calls = 0
        self.cold_scans = 0
        self.linear = 0
        self.seeded_scans = 0
        self.seeded_cold_scans = 0
        self.seed_beat_warm = 0
        self.seed_mismatch = 0
        self.seed_mismatch_nontie = 0
        self.xstep_scans = 0
        self.xstep_calls = 0
        self.plane_calls = 0

    def ext_offset(self, vert_adr: Int) -> Int:
        for i in range(len(self.ext_keys)):
            if self.ext_keys[i] == vert_adr:
                return i * 27
        return -1


def _init_hill_probe() -> _HillProbe:
    return _HillProbe()


comptime _HILL_PROBE_SLOT = _Global[
    "noeira.physics3d.collision.hill_probe", _init_hill_probe
]


def hill_probe() -> Pointer[_HillProbe, MutUntrackedOrigin]:
    try:
        return _HILL_PROBE_SLOT.get_or_create_ptr()
    except:
        abort("hill_probe: the compiler runtime refused the global slot")


@always_inline
def _gjk_min_norm2[
    DTYPE: DType
](
    type1: Int,
    type2: Int,
    margin: Scalar[DTYPE],
    ccd_tol: Scalar[DTYPE],
    # object 1 / 2 is a sphere or a capsule in its SHRUNKEN phase
    shrunk1: Bool = False,
    shrunk2: Bool = False,
) -> Scalar[DTYPE]:
    """MuJoCo's `min_norm2` — the floor on |v|^2 that ends the GJK loop.

        mjtNum tol2 = status->tolerance * status->tolerance;
        mjtNum min_norm2 = discreteGeoms(obj1, obj2) ? mjMINVAL2 : tol2;
        ...
        if ((x_norm = dot3(x_k, x_k)) < min_norm2) break;

    (`engine_collision_gjk.c:212-225`.) It is the SAME `discreteGeoms` switch
    `_epa_tolerance` already implements — that one crossed to EPA and never to
    GJK, and this is the other half.

    ⚠⚠ IT IS A THRESHOLD ON |v| SQUARED, WHICH IS WHY THE OLD CONSTANT LOOKED
    HARMLESS. `GJK_TOLERANCE = 1e-10` reads as a tight tolerance; against a
    SQUARED norm it is a distance floor of `sqrt(1e-10)` = **1e-5 m**. Every
    convex pair separated by less than 10 microns was classified PENETRATING
    and handed to EPA, which returned `-0.0`: an invented contact at a real
    gap. MuJoCo's floor is `ccd_tolerance` = 1e-6 m for a smooth pair and
    `mjMINVAL` = 1e-15 m for a polytope pair — 10x and 1e10x tighter.

    ⚠ MEASURED, dm_control `manipulation/reassemble_5`. The Duplo stud sits
    3.0 microns from the brick flange above it (exact: the stud axis is
    0.00465 from the flange face and its radius is 0.004647). MuJoCo reports
    +3.02e-06 on all 48 such pairs; we reported -6.33e-06 — penetration where
    there is a gap — on all 48, because 3e-06 is under the 1e-5 floor.

    ⚠ THE CLASSIFICATION AFTER THE LOOP MUST USE THE SAME VALUE. `dist_sq >
    min_norm2` is what decides separated-vs-penetrating; if it disagrees with
    the loop's break test, a run that converged to the origin is then reported
    separated at a hair's-breadth distance (see the note at that branch).
    """
    var tol2 = ccd_tol * ccd_tol
    # ⚠ PER OBJECT since MuJoCo 3.16 (`ed357ff8c`, `discreteGeom`): an object
    # is discrete when it carries no margin and is a mesh, a box or a height
    # field prism, OR when it is a sphere or a capsule SHRUNKEN to its point
    # or line (whose margin `mjc_ccd` has zeroed for that phase). Until 3.15
    # the test was on the two geom TYPES, so a capsule's line against a mesh
    # stopped at `ccd_tolerance` where it now converges exactly.
    var d1 = shrunk1 or (
        margin == 0
        and (type1 == GEOM_BOX or type1 == GEOM_MESH or type1 == GEOM_HFIELD)
    )
    var d2 = shrunk2 or (
        margin == 0
        and (type2 == GEOM_BOX or type2 == GEOM_MESH or type2 == GEOM_HFIELD)
    )
    if d1 and d2:
        return Scalar[DTYPE](MJ_MINVAL) * Scalar[DTYPE](MJ_MINVAL)
    return tol2


@always_inline
def _gjk_epsilon[
    DTYPE: DType
](
    type1: Int,
    type2: Int,
    margin: Scalar[DTYPE],
    ccd_tol: Scalar[DTYPE],
    v_dot_v: Scalar[DTYPE],
    shrunk1: Bool = False,
    shrunk2: Bool = False,
) -> Scalar[DTYPE]:
    """MuJoCo's `epsilon` — the Frank-Wolfe duality-gap floor that ends GJK.

        mjtNum tol2 = status->tolerance * status->tolerance;
        mjtNum epsilon = discreteGeoms(obj1, obj2) ? 0 : 0.5 * tol2;
        ...
        sub3(diff, x_k, s_k);
        if (dot3(x_k, diff) < epsilon) { if (!k) n = 1; break; }

    ⚠⚠ THE QUANTITY IS `x . (x - s)`, IN METRES SQUARED, AND OURS WAS A
    THRESHOLD ON THE SAME GAP DIVIDED BY `|x|`. The old test was
    `w_dot - v_dot < GJK_TOLERANCE` with `GJK_TOLERANCE = 1e-10` — a hardcoded
    constant in METRES, where the reference's is `0.5 * ccd_tolerance^2` and
    is ZERO for a polytope pair. The two agree only where `|x|` happens to be
    5 mm; at 0.5 mm ours was ten times tighter and at 5 cm ten times looser.

    ⚠ AND THE CONSEQUENCE IS NOT A ROUNDING DIFFERENCE. This test fires BEFORE
    `gjkIntersect` gets a chance to run, so stopping one iteration early hands
    EPA a TRIANGLE where the reference hands it a TETRAHEDRON — `polytope3`
    instead of `polytope4`, a different seed, a different final face and a
    different contact normal. Measured on the `box/cylinder` group of
    `test_narrow_phase_pairs`: the normal sat 1.7e-05 off MuJoCo's with the
    old rule and lands within `TOL_DIR_APPROX` with this one.

    ⚠ THE FLOAT32 TERM IS KEPT AND IS RELATIVE. `x . (x - s)` is a difference
    of dot products of magnitude `|x|^2`, so at float32 its rounding floor is
    about `1e-7 * |x|^2` — far above `0.5 * tol^2`. Without the relative term
    the comparison never succeeds, GJK runs to its cap and returns whatever it
    is holding, which produced PHANTOM CONTACTS at 17 cm
    (`test_gjk_float32_no_phantom_contacts`). It is exactly the old relative
    term re-expressed in the new units: `1e-6 * |x|` on the divided gap is
    `1e-6 * |x|^2` on this one.
    """
    var eps = Scalar[DTYPE](0)
    # ⚠ PER OBJECT since MuJoCo 3.16 (`ed357ff8c`, `discreteGeom`): an object
    # is discrete when it carries no margin and is a mesh, a box or a height
    # field prism, OR when it is a sphere or a capsule SHRUNKEN to its point
    # or line (whose margin `mjc_ccd` has zeroed for that phase). Until 3.15
    # the test was on the two geom TYPES, so a capsule's line against a mesh
    # stopped at `ccd_tolerance` where it now converges exactly.
    var d1 = shrunk1 or (
        margin == 0
        and (type1 == GEOM_BOX or type1 == GEOM_MESH or type1 == GEOM_HFIELD)
    )
    var d2 = shrunk2 or (
        margin == 0
        and (type2 == GEOM_BOX or type2 == GEOM_MESH or type2 == GEOM_HFIELD)
    )
    var discrete = d1 and d2
    if not discrete:
        eps = Scalar[DTYPE](0.5) * ccd_tol * ccd_tol
    comptime if DTYPE != DType.float64:
        eps += Scalar[DTYPE](1e-6) * v_dot_v
    return eps


@always_inline
def _min_epa_tol[DTYPE: DType]() -> Scalar[DTYPE]:
    """`mjMINEPATOL`: 1e-15 at double, 1e-7 at single."""
    comptime if DTYPE == DType.float64:
        return Scalar[DTYPE](MJ_MINVAL)
    else:
        return Scalar[DTYPE](1e-7)


@always_inline
def _epa_tolerance[
    DTYPE: DType
](
    type1: Int,
    type2: Int,
    margin: Scalar[DTYPE],
    ccd_tol: Scalar[DTYPE],
) -> Scalar[DTYPE]:
    """MuJoCo's `discreteGeoms` switch: `ccd_tolerance` is for SMOOTH pairs.

    `epa()` opens with

        int discrete = discreteGeoms(obj1, obj2);
        if (discrete && sizeof(mjtNum) == sizeof(double)) tolerance = mjMINVAL;

    and `discreteGeoms` is "both geoms are MESH/BOX/HFIELD **and** both margins
    are zero" (`engine_collision_gjk.c:159`). A polytope pair has finitely many
    faces, so EPA lands on the exact one and there is nothing for a tolerance to
    trade off; a curved surface has no exact face, so `ccd_tolerance` decides
    where to stop.

    ⚠⚠ MISSING THIS MAKES `ccd_tolerance` A REGRESSION RATHER THAN A FIX, and
    that is how it was found. Wiring `opt.ccd_tolerance` through and applying it
    to EVERYTHING moved mesh-vs-box depth from 1e-16 to 4.98e-7 against MuJoCo
    — inside `ccd_tolerance` and therefore invisible to any check phrased in
    those terms, but a 5e-7 regression on pairs that were EXACT.
    `test_mesh_manifold_vs_mujoco`'s `TOL_DIST = 1e-9` caught it, and the
    tempting response — relax the gate, the number is under 1e-6 — would have
    locked the regression in.

    ⚠ A NON-ZERO MARGIN MAKES A DISCRETE PAIR SMOOTH. That is MuJoCo's first
    line, not an afterthought: margin inflates each geom by a rounded offset
    surface, so the Minkowski boundary stops being piecewise planar.

    ⚠ DOUBLE PRECISION ONLY, matching the `sizeof(mjtNum)` guard. At float32,
    1e-15 is far below epsilon: the convergence test could never fire and EPA
    would run to its iteration cap on every mesh pair.
    """
    if margin != 0:
        return ccd_tol
    # ⚠⚠ HFIELD IS IN `discreteGeoms` AND WAS MISSING FROM ALL THREE COPIES:
    #   (g1 == mjGEOM_MESH || g1 == mjGEOM_BOX || g1 == mjGEOM_HFIELD) && ...
    # A heightfield prism IS a polytope, so it belongs on the discrete side of
    # every one of these switches. Fourth instance of
    # `feedback_a_geom_type_absent_from_three_fallbacks`.
    var d1 = (
        type1 == GEOM_BOX or type1 == GEOM_MESH or type1 == GEOM_HFIELD
    )
    var d2 = (
        type2 == GEOM_BOX or type2 == GEOM_MESH or type2 == GEOM_HFIELD
    )
    if not (d1 and d2):
        return ccd_tol
    # `mjMINEPATOL` — 1e-15 at double, 1e-7 at single. The precision split is
    # the reference's own (`engine_collision_gjk.c`'s `mjUSESINGLE` block) and
    # NOT a guard against the switch itself: at float32, 1e-15 is far below the
    # gap between `upper` and `lower` can ever close to, so the discrete
    # convergence test would never fire and EPA would run to its cap on every
    # mesh pair. This used to return `ccd_tol` at float32, which is the OTHER
    # error — it applied the smooth tolerance to a polytope pair.
    comptime if DTYPE == DType.float64:
        return Scalar[DTYPE](MJ_MINVAL)
    else:
        return Scalar[DTYPE](1e-7)


@always_inline
def _dot3[
    DTYPE: DType
](
    ax: Scalar[DTYPE],
    ay: Scalar[DTYPE],
    az: Scalar[DTYPE],
    bx: Scalar[DTYPE],
    by: Scalar[DTYPE],
    bz: Scalar[DTYPE],
) -> Scalar[DTYPE]:
    return ax * bx + ay * by + az * bz


# =============================================================================
# EPA polytope helpers
#
# Fixed-size, non-recursive, no dynamic allocation — all three are hard
# requirements for the GPU path, and MuJoCo's own EPA satisfies none of them
# (`horizonRec` at `engine_collision_gjk.c` recurses, and the polytope is heap
# allocated). The horizon is therefore computed by an UNDIRECTED edge count
# instead of a recursive walk: an edge belonging to exactly one visible face is
# on the horizon. Same horizon, no stack. See the note at the loop for why the
# directed formulation — which needs consistently wound faces — is wrong here.
#
# WHAT THIS IS AND IS NOT. EPA is exact wherever it can seed: on a cylinder
# against a box face, and on the same box expressed as an 8-vertex MESH, it
# reproduces the analytic depth BIT-FOR-BIT at every penetration from 5e-4 to
# 0.03, where the placeholder it replaced returned ~-1.1 throughout. It does
# `polytope2` / `polytope3` / `polytope4` are all ported now, so a degenerate
# GJK simplex is handled the way the reference handles it rather than by an
# invented fallback — see the EPA phase below.
#
# ⚠ THE CAPS ARE MuJoCo'S OWN ALLOCATION FORMULA and live in `ccd_workspace`
# beside the row layout they size: `EPA_V_CAP = 5 + N`, `EPA_F_CAP = 6 * N`
# for `N = EPA_ITER_CAP`, exactly as `mjc_ccdSize` carves the buffer. Overflow
# is REPORTED (the routine keeps its best face so far, which is a valid lower
# bound) rather than silently truncating the polytope.
#
# ⚠ THE POLYTOPE ITSELF IS NOT A LOCAL. It lives in a `[BATCH, CCD_WS_SIZE]`
# tensor row, one row per env, handed in as `(ws, wrow)` — MuJoCo's
# `config->buffer`. See `ccd_workspace.mojo` for why that is the reference's
# storage class and not a workaround.



@always_inline
def _sel4i(i: Int, a: Int, b: Int, c: Int, d: Int) -> Int:
    """Pick one of four `Int`s by a RUNTIME index, as an if-chain.

    ⚠ THIS EXISTS INSTEAD OF AN `Array[Int, 4]`. Indexing a per-thread
    array by a runtime value reads back the wrong value on Metal with no crash
    — see `feedback_metal_wide_per_thread_inlinearray_miscompute`, whose second
    instance was a THREE-element array.
    """
    if i == 0:
        return a
    if i == 1:
        return b
    if i == 2:
        return c
    return d


@always_inline
def _gjk_signed_distance[
    DTYPE: DType, L_WS: TensorLayout
](
    ws: TileTensor[DTYPE, L_WS, MutAnyOrigin],
    wrow: Int,
    base: Int,
    i1: Int, i2: Int, i3: Int,
) -> Tuple[Scalar[DTYPE], Scalar[DTYPE], Scalar[DTYPE], Scalar[DTYPE]]:
    """Signed distance from the origin to the plane (v1, v2, v3), and its normal.

    Port of `signedDistance` (`engine_collision_gjk.c:375`). The normal is
    `cross(v3 - v1, v2 - v1)` normalised, and the distance is `n . v1`, so the
    SIGN carries the tetrahedron's orientation — which is the whole mechanism
    `_gjk_intersect` relies on. A degenerate face returns a huge distance so it
    loses every minimum comparison, exactly as MuJoCo's `mjMAX_LIMIT` does.
    """
    var ax = sv(ws, wrow, base, i1, 0)
    var ay = sv(ws, wrow, base, i1, 1)
    var az = sv(ws, wrow, base, i1, 2)
    var d1x = sv(ws, wrow, base, i3, 0) - ax
    var d1y = sv(ws, wrow, base, i3, 1) - ay
    var d1z = sv(ws, wrow, base, i3, 2) - az
    var d2x = sv(ws, wrow, base, i2, 0) - ax
    var d2y = sv(ws, wrow, base, i2, 1) - ay
    var d2z = sv(ws, wrow, base, i2, 2) - az
    var nx = d1y * d2z - d1z * d2y
    var ny = d1z * d2x - d1x * d2z
    var nz = d1x * d2y - d1y * d2x
    var n2 = nx * nx + ny * ny + nz * nz
    if n2 > Scalar[DTYPE](1e-30) and n2 < Scalar[DTYPE](1e30):
        var inv = Scalar[DTYPE](1) / sqrt(n2)
        nx *= inv
        ny *= inv
        nz *= inv
        return (nx * ax + ny * ay + nz * az, nx, ny, nz)
    return (Scalar[DTYPE](1e30), Scalar[DTYPE](0), Scalar[DTYPE](0),
            Scalar[DTYPE](0))




# MuJoCo's `mjMESH_HILLCLIMB_MIN` (`engine_collision_convex.h`): below this many
# vertices the linear scan beats walking the graph, and MuJoCo keeps the scan.
comptime _HILLCLIMB_MIN: Int = 10

# The hill climb's direction seed (`mesh_seed.mojo`). An A/B switch, not a
# mode: False climbs from the warm vertex alone, as before 2026-09-26.
comptime HILL_SEED: Bool = True


@always_inline
def _outline_support[
    DTYPE: DType,
    L_MESH_VERTS: TensorLayout,
    L_MESH_EDGES: TensorLayout,
](
    ld_x: Scalar[DTYPE],
    ld_y: Scalar[DTYPE],
    ld_z: Scalar[DTYPE],
    mesh_verts: TileTensor[DTYPE, L_MESH_VERTS, MutAnyOrigin],
    mesh_edges: TileTensor[DTYPE, L_MESH_EDGES, MutAnyOrigin],
    vert_adr: Int,
    v: Int,
    term: Int,
) -> Int:
    """`meshOutlineSupport` (MuJoCo 4.2, `dc73e1bab`): the support vertex `v`,
    or, if it is inside a polygon merged from nearly coplanar faces, the vertex
    of the polygon's outline furthest along `ld`. `term` is the slot that ends
    `v`'s neighbour list (`mesh_polygons.append_inner_outlines`)."""
    var best = v
    var code = Int(rebind[Scalar[DTYPE]](mesh_edges[term]))
    if code < -MESH_OUTLINE_BASE:
        var e = term - code - MESH_OUTLINE_BASE
        var best_dot = Scalar[DTYPE](-1e30)
        var nb = Int(rebind[Scalar[DTYPE]](mesh_edges[e]))
        while nb >= 0:
            var d = (
                ld_x * rebind[Scalar[DTYPE]](mesh_verts[nb, 0])
                + ld_y * rebind[Scalar[DTYPE]](mesh_verts[nb, 1])
                + ld_z * rebind[Scalar[DTYPE]](mesh_verts[nb, 2])
            )
            if d > best_dot:
                best_dot = d
                best = nb - vert_adr
            e += 1
            nb = Int(rebind[Scalar[DTYPE]](mesh_edges[e]))
    return best


@always_inline
def scan_outline_support[
    DTYPE: DType,
    L_MESH_VERTS: TensorLayout,
    L_MESH_VERT_EDGEADR: TensorLayout,
    L_MESH_EDGES: TensorLayout,
](
    ld_x: Scalar[DTYPE],
    ld_y: Scalar[DTYPE],
    ld_z: Scalar[DTYPE],
    mesh_verts: TileTensor[DTYPE, L_MESH_VERTS, MutAnyOrigin],
    mesh_vert_edgeadr: TileTensor[DTYPE, L_MESH_VERT_EDGEADR, MutAnyOrigin],
    mesh_edges: TileTensor[DTYPE, L_MESH_EDGES, MutAnyOrigin],
    vert_adr: Int,
    v: Int,
) -> Int:
    """`_outline_support` for a vertex found by the linear scan, whose list was
    not walked. A mesh without lists keeps `v`."""
    var best = v
    var e = Int(rebind[Scalar[DTYPE]](mesh_vert_edgeadr[vert_adr + v]))
    if e >= 0:
        while Int(rebind[Scalar[DTYPE]](mesh_edges[e])) >= 0:
            e += 1
        best = _outline_support[DTYPE](
            ld_x, ld_y, ld_z, mesh_verts, mesh_edges, vert_adr, v, e
        )
    return best


@always_inline
def hillclimb_support_index[
    DTYPE: DType,
    L_MESH_VERTS: TensorLayout,
    L_MESH_VERT_EDGEADR: TensorLayout,
    L_MESH_EDGES: TensorLayout,
](
    ld_x: Scalar[DTYPE],
    ld_y: Scalar[DTYPE],
    ld_z: Scalar[DTYPE],
    mesh_verts: TileTensor[DTYPE, L_MESH_VERTS, MutAnyOrigin],
    mesh_vert_edgeadr: TileTensor[DTYPE, L_MESH_VERT_EDGEADR, MutAnyOrigin],
    mesh_edges: TileTensor[DTYPE, L_MESH_EDGES, MutAnyOrigin],
    vert_adr: Int,
    num_verts: Int,
    warm: Int,
) -> Int:
    """LOCAL index of the hull vertex maximising `dot(vertex, ld)`, or -1.

    `ld` is the direction in the MESH'S OWN frame — callers holding a world or
    plane-frame direction must rotate it in first (`quat_rotate_inverse`).

    -1 means "this mesh has no usable graph": either it is below
    `_HILLCLIMB_MIN` vertices or its adjacency is absent, and the caller must
    fall back to a linear scan. Returning a sentinel rather than silently
    scanning here keeps the fallback visible at each call site, which matters
    because the two call sites want DIFFERENT things from it — `_support_mesh`
    needs the point, `_plane_mesh_contacts` needs the index AND the heights it
    computes along the way.

    ⚠⚠ EXTRACTED SO THERE IS ONE HILL CLIMB, NOT TWO. `_plane_mesh_contacts`
    reproduced this function's job as a full linear argmin over every hull
    vertex — the very scan this replaced inside GJK — while its NEIGHBOUR walk
    already used the graph. Measured with per-stage timers, that one scan was
    8.1 µs/step on SO-ARM100 and 11.1 µs/step on SO-ARM101, i.e. 23-25% of the
    whole physics step, and on SO-101 it was a SINGLE call per step. MuJoCo
    calls `mjccd_support` there for exactly this reason
    (`mjc_PlaneConvex`, `engine_collision_convex.c:1010`).
    """
    var graph_head = Int(rebind[Scalar[DTYPE]](mesh_vert_edgeadr[vert_adr]))
    if num_verts < _HILLCLIMB_MIN or graph_head < 0:
        comptime if _HILL_PROBE:
            hill_probe()[].linear += 1
        return -1
    comptime if _HILL_PROBE:
        var hp0 = hill_probe()
        hp0[].calls += 1
        if not (warm >= 0 and warm < num_verts):
            hp0[].cold_calls += 1

    # Greedy walk. `imax` is a LOCAL vertex index; `mesh_edges` holds
    # GLOBAL ones, so neighbours are converted on the way in.
    # ⚠ THE GUARD IS NOT PARANOIA ABOUT CALLERS, IT IS THE THING THAT MAKES
    # A CROSSED INDEX HARMLESS. `warm` arrives as -1 on the first call of a
    # pair, and a caller that threaded object 1's index into object 2 would
    # otherwise walk off the end of a smaller mesh into whatever vertices
    # follow it in the model-wide slab. Clamping to 0 turns that into lost
    # speed rather than a support point belonging to another geom.
    var warm_ok = warm >= 0 and warm < num_verts
    var imax = warm if warm_ok else 0
    var best_dot = (
        ld_x * rebind[Scalar[DTYPE]](mesh_verts[vert_adr + imax, 0])
        + ld_y * rebind[Scalar[DTYPE]](mesh_verts[vert_adr + imax, 1])
        + ld_z * rebind[Scalar[DTYPE]](mesh_verts[vert_adr + imax, 2])
    )
    # The direction seed (`mesh_seed.mojo`): MuJoCo 3.12's rule on a finer
    # grid — cold, start at the seed; warm, take the seed only if it scores
    # STRICTLY higher. Absent (no MAGIC slot) = the warm walk as before.
    comptime if HILL_SEED:
        var sb = graph_head - MESH_SEED_N
        if sb >= 1 and Int(
            rebind[Scalar[DTYPE]](mesh_edges[sb - 1])
        ) == MESH_SEED_MAGIC:
            var bin = mesh_seed_bin[DTYPE](ld_x, ld_y, ld_z)
            if bin >= 0:
                var s = Int(rebind[Scalar[DTYPE]](mesh_edges[sb + bin]))
                if s >= 0 and s < num_verts:
                    var sd = (
                        ld_x * rebind[Scalar[DTYPE]](mesh_verts[vert_adr + s, 0])
                        + ld_y * rebind[Scalar[DTYPE]](mesh_verts[vert_adr + s, 1])
                        + ld_z * rebind[Scalar[DTYPE]](mesh_verts[vert_adr + s, 2])
                    )
                    if not warm_ok or sd > best_dot:
                        imax = s
                        best_dot = sd
    var prev = -1
    # ⚠ THE STEP BUDGET IS A HANG GUARD, NOT AN ALGORITHMIC BOUND. The
    # walk is monotone in `best_dot` and so cannot cycle on a well-formed
    # graph; it terminates in far fewer than `num_verts` steps. A malformed
    # adjacency would otherwise spin forever inside the physics step, and a
    # frozen viewer is the one failure mode here that costs a debugging
    # session rather than a test run.
    var budget = num_verts
    var term = -1  # the slot that ended the last list walked: `prev`'s
    while imax != prev and budget > 0:
        budget -= 1
        prev = imax
        comptime if _HILL_PROBE:
            hill_probe()[].scans += 1
            if not (warm >= 0 and warm < num_verts):
                hill_probe()[].cold_scans += 1
        var e = Int(
            rebind[Scalar[DTYPE]](mesh_vert_edgeadr[vert_adr + imax])
        )
        if e < 0:
            break
        while True:
            var nb = Int(rebind[Scalar[DTYPE]](mesh_edges[e]))
            if nb < 0:
                break
            var d = (
                ld_x * rebind[Scalar[DTYPE]](mesh_verts[nb, 0])
                + ld_y * rebind[Scalar[DTYPE]](mesh_verts[nb, 1])
                + ld_z * rebind[Scalar[DTYPE]](mesh_verts[nb, 2])
            )
            if d > best_dot:
                best_dot = d
                imax = nb - vert_adr
            e += 1
        term = e
    comptime if _HILL_PROBE:
        # Replay from MuJoCo 3.12's seed, counting scans; the landing vertex
        # must be the one above (a linear objective on a convex hull's
        # vertex graph has one maximum; a difference is a tie).
        var hp = hill_probe()
        var off = hp[].ext_offset(vert_adr)
        if off >= 0:
            var cx = 1
            if ld_x > Scalar[DTYPE](0.4):
                cx = 2
            elif ld_x < Scalar[DTYPE](-0.4):
                cx = 0
            var cy = 1
            if ld_y > Scalar[DTYPE](0.4):
                cy = 2
            elif ld_y < Scalar[DTYPE](-0.4):
                cy = 0
            var cz = 1
            if ld_z > Scalar[DTYPE](0.4):
                cz = 2
            elif ld_z < Scalar[DTYPE](-0.4):
                cz = 0
            var seed = hp[].ext[off + cx * 9 + cy * 3 + cz]
            var cold = not (warm >= 0 and warm < num_verts)
            var s_imax = seed
            var s_best = (
                ld_x * rebind[Scalar[DTYPE]](mesh_verts[vert_adr + seed, 0])
                + ld_y * rebind[Scalar[DTYPE]](mesh_verts[vert_adr + seed, 1])
                + ld_z * rebind[Scalar[DTYPE]](mesh_verts[vert_adr + seed, 2])
            )
            if not cold:
                var w_dot = (
                    ld_x * rebind[Scalar[DTYPE]](mesh_verts[vert_adr + warm, 0])
                    + ld_y * rebind[Scalar[DTYPE]](mesh_verts[vert_adr + warm, 1])
                    + ld_z * rebind[Scalar[DTYPE]](mesh_verts[vert_adr + warm, 2])
                )
                if s_best > w_dot:
                    hp[].seed_beat_warm += 1
                else:
                    s_imax = warm
                    s_best = w_dot
            var s_prev = -1
            var s_budget = num_verts
            while s_imax != s_prev and s_budget > 0:
                s_budget -= 1
                s_prev = s_imax
                hp[].seeded_scans += 1
                if cold:
                    hp[].seeded_cold_scans += 1
                var se = Int(
                    rebind[Scalar[DTYPE]](mesh_vert_edgeadr[vert_adr + s_imax])
                )
                if se < 0:
                    break
                while True:
                    var snb = Int(rebind[Scalar[DTYPE]](mesh_edges[se]))
                    if snb < 0:
                        break
                    var sd = (
                        ld_x * rebind[Scalar[DTYPE]](mesh_verts[snb, 0])
                        + ld_y * rebind[Scalar[DTYPE]](mesh_verts[snb, 1])
                        + ld_z * rebind[Scalar[DTYPE]](mesh_verts[snb, 2])
                    )
                    if sd > s_best:
                        s_best = sd
                        s_imax = snb - vert_adr
                    se += 1
            if s_imax != imax:
                hp[].seed_mismatch += 1
                var dd = abs(Float64(s_best) - Float64(best_dot))
                if dd > 1e-6 * (abs(Float64(best_dot)) + 1e-30):
                    hp[].seed_mismatch_nontie += 1
        # Cross-step warm start: replay from where this ordinal's call landed
        # in the previous step.
        var o = hp[].ordinal
        hp[].ordinal += 1
        if o < 256:
            var pl = hp[].prev_land[o]
            if pl >= 0 and pl < num_verts:
                hp[].xstep_calls += 1
                var x_imax = pl
                var x_best = (
                    ld_x * rebind[Scalar[DTYPE]](mesh_verts[vert_adr + pl, 0])
                    + ld_y * rebind[Scalar[DTYPE]](mesh_verts[vert_adr + pl, 1])
                    + ld_z * rebind[Scalar[DTYPE]](mesh_verts[vert_adr + pl, 2])
                )
                var x_prev = -1
                var x_budget = num_verts
                while x_imax != x_prev and x_budget > 0:
                    x_budget -= 1
                    x_prev = x_imax
                    hp[].xstep_scans += 1
                    var xe = Int(
                        rebind[Scalar[DTYPE]](mesh_vert_edgeadr[vert_adr + x_imax])
                    )
                    if xe < 0:
                        break
                    while True:
                        var xnb = Int(rebind[Scalar[DTYPE]](mesh_edges[xe]))
                        if xnb < 0:
                            break
                        var xd = (
                            ld_x * rebind[Scalar[DTYPE]](mesh_verts[xnb, 0])
                            + ld_y * rebind[Scalar[DTYPE]](mesh_verts[xnb, 1])
                            + ld_z * rebind[Scalar[DTYPE]](mesh_verts[xnb, 2])
                        )
                        if xd > x_best:
                            x_best = xd
                            x_imax = xnb - vert_adr
                        xe += 1
            hp[].prev_land[o] = imax
    if term >= 0 and imax == prev:
        imax = _outline_support[DTYPE](
            ld_x, ld_y, ld_z, mesh_verts, mesh_edges, vert_adr, imax, term
        )
    return imax


@always_inline
def _support_mesh[
    DTYPE: DType,
    L_MESH_VERTS: TensorLayout,
    L_MESH_VERT_EDGEADR: TensorLayout,
    L_MESH_EDGES: TensorLayout,
](
    dir_x: Scalar[DTYPE],
    dir_y: Scalar[DTYPE],
    dir_z: Scalar[DTYPE],
    pos_x: Scalar[DTYPE],
    pos_y: Scalar[DTYPE],
    pos_z: Scalar[DTYPE],
    qx: Scalar[DTYPE],
    qy: Scalar[DTYPE],
    qz: Scalar[DTYPE],
    qw: Scalar[DTYPE],
    mesh_verts: TileTensor[DTYPE, L_MESH_VERTS, MutAnyOrigin],
    mesh_vert_edgeadr: TileTensor[DTYPE, L_MESH_VERT_EDGEADR, MutAnyOrigin],
    mesh_edges: TileTensor[DTYPE, L_MESH_EDGES, MutAnyOrigin],
    vert_adr: Int,
    num_verts: Int,
    mut warm: Int,
) -> Array[Scalar[DTYPE], 3]:
    """Support point on the mesh — HILL CLIMB over the hull edge graph.

    This is the hottest function in mesh collision: GJK and EPA call it 10-30
    times per geom pair per step, and it used to be a LINEAR SCAN over every
    hull vertex. That made narrow-phase cost O(hull size), and the bill arrives
    as soon as a model carries CAD-resolution collision meshes. Two changes,
    each measured on its own (ms per env step, which is `FRAME_SKIP=10` physics
    steps; MuJoCo on the same two XMLs is 0.078 and 0.121 for reference):

                   hull verts    scan     + climb   + warm start
        SO-ARM100      2 551    11.95 ms   5.35 ms    2.82 ms   ->  354 Hz
        SO-ARM101     33 076    76.03 ms  12.79 ms    4.74 ms   ->  211 Hz

    (Both arms have since dropped further, to 1.09 and 1.84 ms, by giving the
    SAP broadphase the bounding-sphere reject it was missing — see
    `broadphase_sap.mojo`. That change removes CALLS to this function; it does
    not make a call cheaper, so the columns above still measure what they say.

    Every column re-measured INTERLEAVED against a pristine worktree of the
    commit before it, reported as the MIN of two rounds — a baseline taken
    earlier in a session has drifted by 1.4-1.7x here before, which would have
    inflated this. The MuJoCo figures are a scale reference, not a like-for-like
    gate: both models sit at `ncon = 0` there, so what is being compared is the
    cost of proving pairs APART, which is where GJK spends its time anyway.)

    ⚠ THE 6.6x IS NOT THE MODEL'S FAULT, AND THAT IS THE MEASUREMENT THAT
    MATTERS. The two arms have IDENTICAL dynamics — `nq = nv = nu = 6`,
    `nbody = 8` — so nothing but collision can differ. MuJoCo steps the very
    same two XMLs at 0.092 ms and 0.136 ms, a ratio of 1.5x against our 6.6x.
    A reference that barely notices 13x the vertices is telling you the scaling
    is the implementation's, not the input's.

    MuJoCo's answer is `mjc_hillclimbSupport` (`engine_collision_convex.c`):
    walk the hull's vertex adjacency, greedily stepping to whichever neighbour
    scores higher on `dir`, until no neighbour improves. On a CONVEX hull the
    dot product has no local maximum other than the global one, so the walk is
    exact — it is not an approximation. It keeps `mjc_meshSupport`'s linear
    scan only below `mjMESH_HILLCLIMB_MIN = 10` vertices, where the graph
    overhead outweighs the scan; `_HILLCLIMB_MIN` below is that constant.

    ⚠ THE ADJACENCY WAS ALREADY THERE. `mesh_vert_edgeadr` / `mesh_edges` are
    built by `build_hull_edge_graph` for the plane-mesh path. Ours needs no
    `vert_globalid` indirection because `mesh_verts` holds hull vertices only —
    `mesh_edges` already stores global vertex ids, `-1` terminated.

    `warm` IS THE WARM START, AND IT IS WHAT MAKES THE WALK CHEAP IN PRACTICE.
    It is a LOCAL vertex index — MuJoCo's `mjCCDObj.meshindex` — carrying the
    vertex the previous call landed on, in and out. GJK and EPA ask for support
    points in directions that move a little at a time, so the previous answer is
    usually a neighbour of this one: from vertex 0 the walk costs O(graph
    diameter), from the previous answer it costs a handful of steps. Callers own
    the state; `gjk_epa_witness` keeps one per object for the whole GJK+EPA run,
    which is exactly the lifetime of MuJoCo's `mjCCDObj`.

    ⚠ THE SEED CANNOT MAKE THE ANSWER WRONG, ONLY SLOW. On a convex hull the
    walk is monotone and has no local maximum to be trapped by, so it converges
    to the extreme vertex from ANY starting vertex. That is why the guard below
    can silently clamp a nonsensical seed instead of trusting the caller: a
    crossed or stale index costs steps, never correctness.

    ⚠ THE SCAN ARM SEEDS ITS RUNNING MAXIMUM FROM `warm`, as MuJoCo's
    `mjc_meshSupport` does from its cache. It still scans everything, so the
    answer's VALUE cannot change; which of several TIED vertices comes back
    does, and a query along a face normal ties a whole face. (It used to
    ignore `warm`, "which only shifts tie-breaking": that is the point. A
    capsule lying flat on a cube mesh starts GJK exactly along a face
    normal.) With `warm = -1` it is the independent exhaustive scan
    `test_gjk_hillclimb_support.mojo` checks the hill climb against.

    ⚠ FALLS BACK TO THE SCAN when the graph is absent (`edgeadr < 0`, which is
    how `fields/model.mojo` marks an unbuilt graph) or the mesh is tiny. Both
    paths must return the same point — `test_gjk_hillclimb_support.mojo` pins
    that on real hulls, because a support function that is merely CLOSE yields
    plausible contacts in the wrong place rather than an obvious failure.
    """
    # ⚠ `mulMatTVec3(local_dir, obj->mat, dir)` — the reference reaches the
    # local frame through `geom_xmat`, not by rotating with the quaternion. The
    # SEARCH below is still the hill climb (`test_gjk_hillclimb_support` pins
    # it against the exhaustive scan); only the frame arithmetic changed.
    var _mm = quat2mat[DTYPE](qx, qy, qz, qw)
    var local_dir = mat_t_vec3[DTYPE](
        _mm[0], _mm[1], _mm[2], _mm[3], _mm[4], _mm[5], _mm[6], _mm[7], _mm[8],
        dir_x, dir_y, dir_z,
    )
    var ld_x = local_dir[0]
    var ld_y = local_dir[1]
    var ld_z = local_dir[2]

    var best_x: Scalar[DTYPE] = 0
    var best_y: Scalar[DTYPE] = 0
    var best_z: Scalar[DTYPE] = 0

    var imax = hillclimb_support_index[DTYPE](
        ld_x, ld_y, ld_z,
        mesh_verts, mesh_vert_edgeadr, mesh_edges,
        vert_adr, num_verts, warm,
    )
    if imax >= 0:
        # Hand the landing vertex back so the next call starts here. Dropping
        # this line does not break a single result — it silently reverts the
        # walk to starting from vertex 0 every time, which is why
        # `test_gjk_hillclimb_support.mojo` asserts on `warm` itself.
        warm = imax
        best_x = rebind[Scalar[DTYPE]](mesh_verts[vert_adr + imax, 0])
        best_y = rebind[Scalar[DTYPE]](mesh_verts[vert_adr + imax, 1])
        best_z = rebind[Scalar[DTYPE]](mesh_verts[vert_adr + imax, 2])
    else:
        var best_dot: Scalar[DTYPE] = -1e30
        var best_i = -1
        # `mjc_meshSupport`: "use cached results from previous search". The
        # last answer starts as the running maximum, so ON A TIE IT STAYS —
        # and a direction along a face normal ties every vertex of the face.
        if warm >= 0 and warm < num_verts:
            best_i = warm
            best_x = rebind[Scalar[DTYPE]](mesh_verts[vert_adr + warm, 0])
            best_y = rebind[Scalar[DTYPE]](mesh_verts[vert_adr + warm, 1])
            best_z = rebind[Scalar[DTYPE]](mesh_verts[vert_adr + warm, 2])
            best_dot = ld_x * best_x + ld_y * best_y + ld_z * best_z
        for i in range(num_verts):
            var vx = rebind[Scalar[DTYPE]](mesh_verts[vert_adr + i, 0])
            var vy = rebind[Scalar[DTYPE]](mesh_verts[vert_adr + i, 1])
            var vz = rebind[Scalar[DTYPE]](mesh_verts[vert_adr + i, 2])
            var d = ld_x * vx + ld_y * vy + ld_z * vz
            if d > best_dot:
                best_dot = d
                best_x = vx
                best_y = vy
                best_z = vz
                best_i = i
        # ⚠ THE SCAN IGNORES `warm` AS A SEED BUT STILL REPORTS WHERE IT LANDED.
        # EPA stores `warm` as the vertex's support index and multicontact
        # reads it back instead of re-scanning the hull (`gjk_epa_witness`'s
        # `wfi`); left stale here, a small hull's index would name the
        # PREVIOUS support vertex. Nothing else reads it on this arm: a mesh
        # takes the same arm on every call.
        if best_i >= 0:
            best_i = scan_outline_support[DTYPE](
                ld_x, ld_y, ld_z,
                mesh_verts, mesh_vert_edgeadr, mesh_edges, vert_adr, best_i,
            )
            best_x = rebind[Scalar[DTYPE]](mesh_verts[vert_adr + best_i, 0])
            best_y = rebind[Scalar[DTYPE]](mesh_verts[vert_adr + best_i, 1])
            best_z = rebind[Scalar[DTYPE]](mesh_verts[vert_adr + best_i, 2])
        warm = best_i

    var world_pt = local_to_global[DTYPE](
        _mm[0], _mm[1], _mm[2], _mm[3], _mm[4], _mm[5], _mm[6], _mm[7], _mm[8],
        best_x, best_y, best_z, pos_x, pos_y, pos_z,
    )
    var result = Array[Scalar[DTYPE], 3](fill=Scalar[DTYPE](0))
    result[0] = world_pt[0]
    result[1] = world_pt[1]
    result[2] = world_pt[2]
    return result^


@always_inline
def _support[
    DTYPE: DType,
    L_MESH_VERTS: TensorLayout,
    L_MESH_VERT_EDGEADR: TensorLayout,
    L_MESH_EDGES: TensorLayout,
    # ⚠⚠ THE PRISM'S LENGTH IS A PARAMETER SO IT COSTS NOTHING WHEN UNUSED.
    # It was a plain `Array[..., 18]` with a DEFAULT value, and a
    # defaulted aggregate materialises a fresh temporary at EVERY call site
    # that omits it — twelve of them, several inside the Metal collision
    # kernel. That pushed the kernel over the per-thread stack limit and
    # `test_plane_mesh_fields` died with "Compute function exceeds available
    # stack space", the same ceiling `MC_MAX_POLYVERT` sits on. At `NPRISM=1`
    # the argument is eight bytes and the heightfield branch is not compiled.
    NPRISM: Int = 1,
](
    geom_type: Int,
    pos_x: Scalar[DTYPE],
    pos_y: Scalar[DTYPE],
    pos_z: Scalar[DTYPE],
    qx: Scalar[DTYPE],
    qy: Scalar[DTYPE],
    qz: Scalar[DTYPE],
    qw: Scalar[DTYPE],
    radius: Scalar[DTYPE],
    half_length: Scalar[DTYPE],
    half_x: Scalar[DTYPE],
    half_y: Scalar[DTYPE],
    half_z: Scalar[DTYPE],
    mesh_verts: TileTensor[DTYPE, L_MESH_VERTS, MutAnyOrigin],
    mesh_vert_edgeadr: TileTensor[DTYPE, L_MESH_VERT_EDGEADR, MutAnyOrigin],
    mesh_edges: TileTensor[DTYPE, L_MESH_EDGES, MutAnyOrigin],
    vert_adr: Int,
    mesh_num_verts: Int,
    dir_x: Scalar[DTYPE],
    dir_y: Scalar[DTYPE],
    dir_z: Scalar[DTYPE],
    mut warm: Int,
    # ⚠ THE HEIGHTFIELD PRISM, and it rides on the STACK rather than in a
    # tensor on purpose. `mjc_ConvexHField` rebuilds these six vertices for
    # every grid cell it walks, so they are per-CALL data — they change many
    # times within one `hfield_convex_contacts`, which nothing outside that
    # loop ever reads. Eighteen floats in an `Array` cost nothing.
    # (EPA's polytope went the other way, into `ws`; it is per-CALL too but
    # 7.5 KB of it. The dividing line is size, not lifetime — and `ws` is
    # race-free because it is indexed per ENV, not shared. See
    # `ccd_workspace`.) Ignored unless `geom_type == GEOM_HFIELD`.
    prism: Array[Scalar[DTYPE], NPRISM],
    # ⚠⚠ `mjc_ccd` SWAPS THE SUPPORT FUNCTION OUT for a sphere or a capsule
    # before it runs GJK: `obj->support = mjc_pointSupport` / `mjc_lineSupport`
    # and `obj->margin = 0`, with the radius folded into a `full_margin` that
    # `inflate()` adds back afterwards. That is not an optimisation — it is how
    # every sphere and capsule pair is SOLVED in the reference, because a
    # point-or-line versus anything is a distance query GJK gets exactly, where
    # the rounded surface is a smooth Minkowski boundary EPA can only
    # approximate. See the two-phase structure in `gjk_epa_witness`.
    shrink: Bool = False,
) -> Array[Scalar[DTYPE], 3]:
    """Unified support function — reads mesh verts from the record tensor.

    `warm` is the mesh hill-climb's start vertex, in and out; every other geom
    type leaves it untouched, so one variable per object is enough regardless
    of what that object turns out to be. See `_support_mesh`.
    """
    comptime if NPRISM >= 18 and NPRISM != FLEX2_NPRISM:
        if geom_type == GEOM_HFIELD:
            # A heightfield never enters GJK as a heightfield — the caller has
            # already reduced it to ONE triangular prism.
            # `warm` takes the vertex (MuJoCo's `vertindex`): the feature of the
            # prism a contact is on is read from it.
            warm = support_prism_index[DTYPE](
                dir_x, dir_y, dir_z, rebind[Array[Scalar[DTYPE], 18]](prism)
            )
            var pv = Array[Scalar[DTYPE], 3](uninitialized=True)
            pv[0] = prism[warm * 3 + 0]
            pv[1] = prism[warm * 3 + 1]
            pv[2] = prism[warm * 3 + 2]
            return pv^
    comptime if NPRISM == FLEX_NPRISM:
        if geom_type == GEOM_FLEXELEM:
            # `mjc_flexSupport`; `warm` (MuJoCo's `vertindex`) is left alone,
            # as there: a flex object never writes it.
            return support_flex_elem[DTYPE](
                dir_x, dir_y, dir_z,
                rebind[Array[Scalar[DTYPE], FLEX_NPRISM]](prism),
            )
    if geom_type == GEOM_SPHERE:
        if shrink:
            # `mjc_pointSupport` — the geom's own position, whatever `dir` is.
            var pt = Array[Scalar[DTYPE], 3](uninitialized=True)
            pt[0] = pos_x
            pt[1] = pos_y
            pt[2] = pos_z
            return pt^
        return support_sphere[DTYPE](
            dir_x, dir_y, dir_z, pos_x, pos_y, pos_z, radius
        )
    elif geom_type == GEOM_CAPSULE and shrink:
        # `mjc_lineSupport` — the segment endpoint along the geom's local z.
        #   dot = mat[2]*d0 + mat[5]*d1 + mat[8]*d2
        #   scl = dot >= 0 ? length : -length     (length = size[1])
        # ⚠ `mjc_lineSupport` reads the axis straight out of the matrix —
        # `mat[2], mat[5], mat[8]`, its THIRD COLUMN — rather than rotating
        # (0, 0, 1) by the quaternion.
        var lm = quat2mat[DTYPE](qx, qy, qz, qw)
        var a0 = lm[2]
        var a1 = lm[5]
        var a2 = lm[8]
        var dt = a0 * dir_x + a1 * dir_y + a2 * dir_z
        var scl = half_length if dt >= Scalar[DTYPE](0) else -half_length
        var ln = Array[Scalar[DTYPE], 3](uninitialized=True)
        ln[0] = a0 * scl + pos_x
        ln[1] = a1 * scl + pos_y
        ln[2] = a2 * scl + pos_z
        return ln^
    elif geom_type == GEOM_CAPSULE:
        return support_capsule[DTYPE](
            dir_x,
            dir_y,
            dir_z,
            pos_x,
            pos_y,
            pos_z,
            qx,
            qy,
            qz,
            qw,
            radius,
            half_length,
        )
    elif geom_type == GEOM_BOX:
        # ⚠ `warm` IS MuJoCo's `obj->vertindex`, and the reference uses that
        # ONE field for both a mesh hull vertex and a box CORNER CODE. EPA's
        # discrete repeated-support break compares it, so a box has to write it.
        return support_box[DTYPE](
            dir_x,
            dir_y,
            dir_z,
            pos_x,
            pos_y,
            pos_z,
            qx,
            qy,
            qz,
            qw,
            half_x,
            half_y,
            half_z,
            warm,
        )
    elif geom_type == GEOM_ELLIPSOID:
        return support_ellipsoid[DTYPE](
            dir_x,
            dir_y,
            dir_z,
            pos_x,
            pos_y,
            pos_z,
            qx,
            qy,
            qz,
            qw,
            half_x,
            half_y,
            half_z,
        )
    elif geom_type == GEOM_CYLINDER:
        return support_cylinder[DTYPE](
            dir_x,
            dir_y,
            dir_z,
            pos_x,
            pos_y,
            pos_z,
            qx,
            qy,
            qz,
            qw,
            radius,
            half_length,
        )
    elif geom_type == GEOM_MESH:
        return _support_mesh[DTYPE](
            dir_x,
            dir_y,
            dir_z,
            pos_x,
            pos_y,
            pos_z,
            qx,
            qy,
            qz,
            qw,
            mesh_verts,
            mesh_vert_edgeadr,
            mesh_edges,
            vert_adr,
            mesh_num_verts,
            warm,
        )
    var result = Array[Scalar[DTYPE], 3](fill=Scalar[DTYPE](0))
    result[0] = pos_x
    result[1] = pos_y
    result[2] = pos_z
    return result^


@always_inline
def _minkowski_support[
    DTYPE: DType,
    L_MESH_VERTS: TensorLayout,
    L_MESH_VERT_EDGEADR: TensorLayout,
    L_MESH_EDGES: TensorLayout,
    NPRISM: Int = 1,
](
    type1: Int,
    p1x: Scalar[DTYPE],
    p1y: Scalar[DTYPE],
    p1z: Scalar[DTYPE],
    q1x: Scalar[DTYPE],
    q1y: Scalar[DTYPE],
    q1z: Scalar[DTYPE],
    q1w: Scalar[DTYPE],
    r1: Scalar[DTYPE],
    hl1: Scalar[DTYPE],
    hx1: Scalar[DTYPE],
    hy1: Scalar[DTYPE],
    hz1: Scalar[DTYPE],
    mesh_verts: TileTensor[DTYPE, L_MESH_VERTS, MutAnyOrigin],
    mesh_vert_edgeadr: TileTensor[DTYPE, L_MESH_VERT_EDGEADR, MutAnyOrigin],
    mesh_edges: TileTensor[DTYPE, L_MESH_EDGES, MutAnyOrigin],
    va1: Int,
    mnv1: Int,
    type2: Int,
    p2x: Scalar[DTYPE],
    p2y: Scalar[DTYPE],
    p2z: Scalar[DTYPE],
    q2x: Scalar[DTYPE],
    q2y: Scalar[DTYPE],
    q2z: Scalar[DTYPE],
    q2w: Scalar[DTYPE],
    r2: Scalar[DTYPE],
    hl2: Scalar[DTYPE],
    hx2: Scalar[DTYPE],
    hy2: Scalar[DTYPE],
    hz2: Scalar[DTYPE],
    va2: Int,
    mnv2: Int,
    dir_x: Scalar[DTYPE],
    dir_y: Scalar[DTYPE],
    dir_z: Scalar[DTYPE],
    mut warm1: Int,
    mut warm2: Int,
    # The heightfield prism, for geom 1 only — see `_support`.
    prism: Array[Scalar[DTYPE], NPRISM],
    # ⚠⚠ EACH GEOM IS INFLATED BY HALF THE PAIR'S MARGIN, AND THAT IS THE WHOLE
    # OF `mjc_Convex`. `support()` (engine_collision_gjk.c:332) adds
    # `0.5 * obj->margin * dir` to each object's support point, so the
    # Minkowski support gains `margin * dir` — and `mjc_Convex` then asks for
    # the PENETRATION of the inflated pair and reports `margin + dist`
    # (engine_collision_convex.c:104/115). It never runs a distance query at
    # all: `config.dist_cutoff = 0`.
    #
    # ⚠ DEFAULTED TO 0 so the nine other call sites and every margin-free
    # model are bit-identical; `discreteGeoms` already treats a non-zero
    # margin as SMOOTH on both tolerance switches (`_gjk_min_norm2`,
    # `_epa_tolerance`), which is the other half of the same rule.
    #
    # ⚠ `dir` MUST BE A UNIT VECTOR HERE. The GJK loop passes `-v/|v|` and EPA
    # passes a normalised face normal, which is what makes the offset a true
    # Minkowski sum with a ball of radius `margin/2`.
    ccd_margin: Scalar[DTYPE] = Scalar[DTYPE](0),
    # ⚠ A SHRUNKEN OBJECT CARRIES NO MARGIN. `mjc_ccd` writes `obj->margin = 0`
    # alongside the support swap and folds the half-margin into `full_margin`
    # instead, so in the shrunken phase only the OTHER object still offsets its
    # support point. One flag per object, because a capsule against a mesh
    # shrinks one side and not the other.
    shrink1: Bool = False,
    shrink2: Bool = False,
    # ⚠ AUD-32: `inflate1=False` leaves object 1 UNINFLATED while object 2
    # still grows by `ccd_margin/2` — MuJoCo's heightfield collider sets
    # `obj2.margin = margin` and leaves the prism's at 0
    # (engine_collision_convex.c:1246). Everything else (tolerances, the
    # `+ ccd_margin` add-back) is unchanged; the hfield caller subtracts it.
    inflate1: Bool = True,
) -> Tuple[
    Scalar[DTYPE],
    Scalar[DTYPE],
    Scalar[DTYPE],
    Scalar[DTYPE],
    Scalar[DTYPE],
    Scalar[DTYPE],
    Scalar[DTYPE],
    Scalar[DTYPE],
    Scalar[DTYPE],
]:
    comptime if NPRISM == FLEX2_NPRISM:
        # two flex elements (`mjc_flexSupport` on each side): each support
        # carries its own `radius + margin/2`, so no half margin is added
        var e1 = Array[Scalar[DTYPE], FLEX_NPRISM](uninitialized=True)
        var e2 = Array[Scalar[DTYPE], FLEX_NPRISM](uninitialized=True)
        for i in range(FLEX_NPRISM):
            e1[i] = prism[i]
            e2[i] = prism[FLEX_NPRISM + i]
        var a = support_flex_elem[DTYPE](dir_x, dir_y, dir_z, e1)
        var b = support_flex_elem[DTYPE](-dir_x, -dir_y, -dir_z, e2)
        return (
            a[0] - b[0], a[1] - b[1], a[2] - b[2],
            a[0], a[1], a[2], b[0], b[1], b[2],
        )
    var s1 = _support[DTYPE, NPRISM=NPRISM](
        type1,
        p1x,
        p1y,
        p1z,
        q1x,
        q1y,
        q1z,
        q1w,
        r1,
        hl1,
        hx1,
        hy1,
        hz1,
        mesh_verts,
        mesh_vert_edgeadr,
        mesh_edges,
        va1,
        mnv1,
        dir_x,
        dir_y,
        dir_z,
        warm1,
        prism,
        shrink1,
    )
    var s2 = _support[DTYPE, NPRISM=NPRISM](
        type2,
        p2x,
        p2y,
        p2z,
        q2x,
        q2y,
        q2z,
        q2w,
        r2,
        hl2,
        hx2,
        hy2,
        hz2,
        mesh_verts,
        mesh_vert_edgeadr,
        mesh_edges,
        va2,
        mnv2,
        -dir_x,
        -dir_y,
        -dir_z,
        warm2,
        prism,
        shrink2,
    )
    var hm1 = Scalar[DTYPE](0)
    if not shrink1 and inflate1:
        hm1 = Scalar[DTYPE](0.5) * ccd_margin
    var hm2 = Scalar[DTYPE](0)
    if not shrink2:
        hm2 = Scalar[DTYPE](0.5) * ccd_margin
    comptime if NPRISM == FLEX_NPRISM:
        # `support()` adds the half margin only `if (obj->geom >= 0)`: a flex
        # element's own support already carries `radius + margin/2`.
        if type2 == GEOM_FLEXELEM:
            hm2 = Scalar[DTYPE](0)
    var w1x = s1[0] + dir_x * hm1
    var w1y = s1[1] + dir_y * hm1
    var w1z = s1[2] + dir_z * hm1
    var w2x = s2[0] - dir_x * hm2
    var w2y = s2[1] - dir_y * hm2
    var w2z = s2[2] - dir_z * hm2
    return (
        w1x - w2x,
        w1y - w2y,
        w1z - w2z,
        w1x,
        w1y,
        w1z,
        w2x,
        w2y,
        w2z,
    )


@always_inline
def _replace_simplex3[DTYPE: DType, L_WS: TensorLayout](
    ws: TileTensor[DTYPE, L_WS, MutAnyOrigin], wrow: Int, base: Int,
    a: Int, b: Int, c: Int,
):
    """`replaceSimplex3` — the simplex becomes polytope vertices a, b, c."""
    for k in range(SPX_STRIDE):
        set_sv(ws, wrow, base, 0, k, ev(ws, wrow, a, k))
        set_sv(ws, wrow, base, 1, k, ev(ws, wrow, b, k))
        set_sv(ws, wrow, base, 2, k, ev(ws, wrow, c, k))


@always_inline
def _origin_on_edge[DTYPE: DType, L_WS: TensorLayout](
    ws: TileTensor[DTYPE, L_WS, MutAnyOrigin], wrow: Int, a: Int, b: Int,
) -> Bool:
    """`originOnEdge` — the origin lies strictly between polytope vertices a
    and b, within `mjMINEPATOL`."""
    var ax = ev(ws, wrow, a, 0)
    var ay = ev(ws, wrow, a, 1)
    var az = ev(ws, wrow, a, 2)
    var bx = ev(ws, wrow, b, 0)
    var by = ev(ws, wrow, b, 1)
    var bz = ev(ws, wrow, b, 2)
    if ax * bx + ay * by + az * bz < Scalar[DTYPE](0):
        var p = _project_origin_line[DTYPE](ax, ay, az, bx, by, bz)
        if p[0] != Scalar[DTYPE](0):
            var t = _min_epa_tol[DTYPE]()
            return p[1] * p[1] + p[2] * p[2] + p[3] * p[3] < t * t
    return False


@always_inline
def _replace_best_simplex3[DTYPE: DType, L_WS: TensorLayout](
    ws: TileTensor[DTYPE, L_WS, MutAnyOrigin], wrow: Int, base: Int,
    v1: Int, v2: Int, va: Int, vb: Int,
):
    """`replaceBestSimplex3` — of the triangles (v1, va, vb) and (v2, vb, va),
    the simplex becomes the non-degenerate one, or the one nearer the origin."""
    var x1 = ev(ws, wrow, v1, 0); var y1 = ev(ws, wrow, v1, 1); var z1 = ev(ws, wrow, v1, 2)
    var x2 = ev(ws, wrow, v2, 0); var y2 = ev(ws, wrow, v2, 1); var z2 = ev(ws, wrow, v2, 2)
    var xa = ev(ws, wrow, va, 0); var ya = ev(ws, wrow, va, 1); var za = ev(ws, wrow, va, 2)
    var xb = ev(ws, wrow, vb, 0); var yb = ev(ws, wrow, vb, 1); var zb = ev(ws, wrow, vb, 2)
    # n1 = (va - v1) x (vb - v1), n2 = (vb - v2) x (va - v2)
    var e1x = xa - x1; var e1y = ya - y1; var e1z = za - z1
    var f1x = xb - x1; var f1y = yb - y1; var f1z = zb - z1
    var n1x = e1y * f1z - e1z * f1y
    var n1y = e1z * f1x - e1x * f1z
    var n1z = e1x * f1y - e1y * f1x
    var nn1 = n1x * n1x + n1y * n1y + n1z * n1z
    var e2x = xb - x2; var e2y = yb - y2; var e2z = zb - z2
    var f2x = xa - x2; var f2y = ya - y2; var f2z = za - z2
    var n2x = e2y * f2z - e2z * f2y
    var n2y = e2z * f2x - e2x * f2z
    var n2z = e2x * f2y - e2y * f2x
    var nn2 = n2x * n2x + n2y * n2y + n2z * n2z
    var mv = Scalar[DTYPE](MJ_MINVAL)
    var second: Bool
    if nn1 < mv and nn2 >= mv:
        second = True
    elif nn2 < mv and nn1 >= mv:
        second = False
    else:
        var l1 = _s2d[DTYPE](x1, y1, z1, xa, ya, za, xb, yb, zb)
        var p1x = l1[0] * x1 + l1[1] * xa + l1[2] * xb
        var p1y = l1[0] * y1 + l1[1] * ya + l1[2] * yb
        var p1z = l1[0] * z1 + l1[1] * za + l1[2] * zb
        var l2 = _s2d[DTYPE](x2, y2, z2, xb, yb, zb, xa, ya, za)
        var p2x = l2[0] * x2 + l2[1] * xb + l2[2] * xa
        var p2y = l2[0] * y2 + l2[1] * yb + l2[2] * ya
        var p2z = l2[0] * z2 + l2[1] * zb + l2[2] * za
        second = (
            p2x * p2x + p2y * p2y + p2z * p2z
            < p1x * p1x + p1y * p1y + p1z * p1z
        )
    if second:
        _replace_simplex3[DTYPE](ws, wrow, base, v2, vb, va)
    else:
        _replace_simplex3[DTYPE](ws, wrow, base, v1, va, vb)


def gjk_epa_witness[
    DTYPE: DType,
    L_MESH_VERTS: TensorLayout,
    L_MESH_VERT_EDGEADR: TensorLayout,
    L_MESH_EDGES: TensorLayout,
    L_WS: TensorLayout,
    NPRISM: Int = 1,
](
    type1: Int,
    p1x: Scalar[DTYPE],
    p1y: Scalar[DTYPE],
    p1z: Scalar[DTYPE],
    q1x: Scalar[DTYPE],
    q1y: Scalar[DTYPE],
    q1z: Scalar[DTYPE],
    q1w: Scalar[DTYPE],
    r1: Scalar[DTYPE],
    hl1: Scalar[DTYPE],
    hx1: Scalar[DTYPE],
    hy1: Scalar[DTYPE],
    hz1: Scalar[DTYPE],
    mesh_verts: TileTensor[DTYPE, L_MESH_VERTS, MutAnyOrigin],
    mesh_vert_edgeadr: TileTensor[DTYPE, L_MESH_VERT_EDGEADR, MutAnyOrigin],
    mesh_edges: TileTensor[DTYPE, L_MESH_EDGES, MutAnyOrigin],
    va1: Int,
    mnv1: Int,
    type2: Int,
    p2x: Scalar[DTYPE],
    p2y: Scalar[DTYPE],
    p2z: Scalar[DTYPE],
    q2x: Scalar[DTYPE],
    q2y: Scalar[DTYPE],
    q2z: Scalar[DTYPE],
    q2w: Scalar[DTYPE],
    r2: Scalar[DTYPE],
    hl2: Scalar[DTYPE],
    hx2: Scalar[DTYPE],
    hy2: Scalar[DTYPE],
    hz2: Scalar[DTYPE],
    va2: Int,
    mnv2: Int,
    mut wf1: Array[Scalar[DTYPE], 9],
    mut wf2: Array[Scalar[DTYPE], 9],
    mut wx: Array[Scalar[DTYPE], 6],
    mut wf_ok: Int,
    mut wfi: Array[Int, 6],
    # ⚠ EPA'S POLYTOPE — MuJoCo's `config->buffer`. `ws[wrow, ...]` is the
    # caller's scratch row and is written unconditionally; nothing in it is
    # read across calls, so no caller has to clear it. One row per ENV is what
    # keeps it thread-local in the collision kernels. See `ccd_workspace`.
    ws: TileTensor[DTYPE, L_WS, MutAnyOrigin],
    wrow: Int,
    ccd_tol: Scalar[DTYPE] = Scalar[DTYPE](MJ_CCD_TOLERANCE),
    ccd_iter: Int = MJ_CCD_ITERATIONS,
    ccd_margin: Scalar[DTYPE] = Scalar[DTYPE](0),
    # ⚠⚠ OPT-IN, AND THE DEFAULT MUST STAY "DISABLED". Negative means
    # "converge to the true distance", which is what every distance gate in the
    # tree asserts on (`test_gjk_float32_no_phantom_contacts` compares
    # separations of 7-17 cm). Only a caller that uses the result SOLELY for a
    # `dist < margin` contact test may pass a cutoff. See the exit in the loop.
    dist_cutoff: Scalar[DTYPE] = Scalar[DTYPE](-1),
    # ⚠ DEFAULTED SO THE TWELVE EXISTING CALL SITES ARE UNTOUCHED. Only
    # `hfield_convex.mojo` passes it, and only with `type1 == GEOM_HFIELD`;
    # every other caller collides two real geoms and never reads it.
    prism: Array[Scalar[DTYPE], NPRISM] = Array[
        Scalar[DTYPE], NPRISM
    ](fill=Scalar[DTYPE](0)),
    warm_slot: Int = -1,
    # The ROW the warm slots are read from and written to; -1 = `wrow`.
    # The block-per-env collision kernel gives every thread its own
    # workspace row (EPA's polytope, the clipper's polygons) but keeps the
    # warm slots on ONE row per env — lane 0's — so a pair's vertex from the
    # previous step is found whatever lane the pair lands on this step.
    # Two lanes of one env can race on a slot (a hash collision); any
    # value in a slot is safe (`ccd_workspace.mojo`), so that costs steps,
    # never a point.
    hw_row: Int = -1,
    # ⚠ AUD-32: `inflate1=False` leaves object 1 UNINFLATED while object 2
    # still grows by `ccd_margin/2` — MuJoCo's heightfield collider sets
    # `obj2.margin = margin` and leaves the prism's at 0
    # (engine_collision_convex.c:1246). Everything else (tolerances, the
    # `+ ccd_margin` add-back) is unchanged; the hfield caller subtracts it.
    inflate1: Bool = True,
) -> Tuple[
    Scalar[DTYPE],
    Scalar[DTYPE],
    Scalar[DTYPE],
    Scalar[DTYPE],
    Scalar[DTYPE],
    Scalar[DTYPE],
    Scalar[DTYPE],
]:
    """`_gjk_epa_witness_run` with the mesh hill climb's warm vertices
    seeded from, and written back to, warm slot `warm_slot` of the CCD
    workspace row (`HW_WS_OFF + 2 * warm_slot`, object 1 then object 2) — the
    cross-step warm start of `ccd_workspace.mojo`. `warm_slot < 0` (the
    default, and every caller but `_sap_pair_narrow`) runs cold, as before.
    Only a MESH's slot is read or written: a box keeps `warm` as a corner
    code for EPA's repeated-support test and must start from -1.
    """
    var warm1 = -1
    var warm2 = -1
    var off = HW_WS_OFF + 2 * warm_slot
    var hrow = hw_row if hw_row >= 0 else wrow
    if warm_slot >= 0:
        if type1 == GEOM_MESH:
            var f = rebind[Scalar[DTYPE]](ws[hrow, off])
            if f >= Scalar[DTYPE](0) and f < Scalar[DTYPE](1e8):
                warm1 = Int(f)
        if type2 == GEOM_MESH:
            var f2 = rebind[Scalar[DTYPE]](ws[hrow, off + 1])
            if f2 >= Scalar[DTYPE](0) and f2 < Scalar[DTYPE](1e8):
                warm2 = Int(f2)
    # The winning face's support indices (hull vertex / box corner code) for
    # object 1 then object 2; -1 wherever EPA did not produce one. Constant
    # indices only — see `feedback_metal_wide_per_thread_inlinearray_miscompute`.
    wfi[0] = -1; wfi[1] = -1; wfi[2] = -1
    wfi[3] = -1; wfi[4] = -1; wfi[5] = -1
    var r = _gjk_epa_witness_run[DTYPE, NPRISM=NPRISM](
        type1,
        p1x,
        p1y,
        p1z,
        q1x,
        q1y,
        q1z,
        q1w,
        r1,
        hl1,
        hx1,
        hy1,
        hz1,
        mesh_verts,
        mesh_vert_edgeadr,
        mesh_edges,
        va1,
        mnv1,
        type2,
        p2x,
        p2y,
        p2z,
        q2x,
        q2y,
        q2z,
        q2w,
        r2,
        hl2,
        hx2,
        hy2,
        hz2,
        va2,
        mnv2,
        wf1,
        wf2,
        wx,
        wf_ok,
        wfi,
        ws,
        wrow,
        warm1,
        warm2,
        ccd_tol,
        ccd_iter,
        ccd_margin,
        dist_cutoff,
        prism,
        inflate1=inflate1,
    )
    if warm_slot >= 0:
        if type1 == GEOM_MESH:
            ws[hrow, off] = Scalar[DTYPE](warm1)
        if type2 == GEOM_MESH:
            ws[hrow, off + 1] = Scalar[DTYPE](warm2)
    return r^


def _gjk_epa_witness_run[
    DTYPE: DType,
    L_MESH_VERTS: TensorLayout,
    L_MESH_VERT_EDGEADR: TensorLayout,
    L_MESH_EDGES: TensorLayout,
    L_WS: TensorLayout,
    NPRISM: Int = 1,
](
    type1: Int,
    p1x: Scalar[DTYPE],
    p1y: Scalar[DTYPE],
    p1z: Scalar[DTYPE],
    q1x: Scalar[DTYPE],
    q1y: Scalar[DTYPE],
    q1z: Scalar[DTYPE],
    q1w: Scalar[DTYPE],
    r1: Scalar[DTYPE],
    hl1: Scalar[DTYPE],
    hx1: Scalar[DTYPE],
    hy1: Scalar[DTYPE],
    hz1: Scalar[DTYPE],
    mesh_verts: TileTensor[DTYPE, L_MESH_VERTS, MutAnyOrigin],
    mesh_vert_edgeadr: TileTensor[DTYPE, L_MESH_VERT_EDGEADR, MutAnyOrigin],
    mesh_edges: TileTensor[DTYPE, L_MESH_EDGES, MutAnyOrigin],
    va1: Int,
    mnv1: Int,
    type2: Int,
    p2x: Scalar[DTYPE],
    p2y: Scalar[DTYPE],
    p2z: Scalar[DTYPE],
    q2x: Scalar[DTYPE],
    q2y: Scalar[DTYPE],
    q2z: Scalar[DTYPE],
    q2w: Scalar[DTYPE],
    r2: Scalar[DTYPE],
    hl2: Scalar[DTYPE],
    hx2: Scalar[DTYPE],
    hy2: Scalar[DTYPE],
    hz2: Scalar[DTYPE],
    va2: Int,
    mnv2: Int,
    mut wf1: Array[Scalar[DTYPE], 9],
    mut wf2: Array[Scalar[DTYPE], 9],
    mut wx: Array[Scalar[DTYPE], 6],
    mut wf_ok: Int,
    mut wfi: Array[Int, 6],
    # ⚠ EPA'S POLYTOPE — MuJoCo's `config->buffer`. `ws[wrow, ...]` is the
    # caller's scratch row and is written unconditionally; nothing in it is
    # read across calls, so no caller has to clear it. One row per ENV is what
    # keeps it thread-local in the collision kernels. See `ccd_workspace`.
    ws: TileTensor[DTYPE, L_WS, MutAnyOrigin],
    wrow: Int,
    mut warm1: Int,
    mut warm2: Int,
    ccd_tol: Scalar[DTYPE] = Scalar[DTYPE](MJ_CCD_TOLERANCE),
    ccd_iter: Int = MJ_CCD_ITERATIONS,
    ccd_margin: Scalar[DTYPE] = Scalar[DTYPE](0),
    # ⚠⚠ OPT-IN, AND THE DEFAULT MUST STAY "DISABLED". Negative means
    # "converge to the true distance", which is what every distance gate in the
    # tree asserts on (`test_gjk_float32_no_phantom_contacts` compares
    # separations of 7-17 cm). Only a caller that uses the result SOLELY for a
    # `dist < margin` contact test may pass a cutoff. See the exit in the loop.
    dist_cutoff: Scalar[DTYPE] = Scalar[DTYPE](-1),
    # ⚠ DEFAULTED SO THE TWELVE EXISTING CALL SITES ARE UNTOUCHED. Only
    # `hfield_convex.mojo` passes it, and only with `type1 == GEOM_HFIELD`;
    # every other caller collides two real geoms and never reads it.
    prism: Array[Scalar[DTYPE], NPRISM] = Array[
        Scalar[DTYPE], NPRISM
    ](fill=Scalar[DTYPE](0)),
    # ⚠ AUD-32: `inflate1=False` leaves object 1 UNINFLATED while object 2
    # still grows by `ccd_margin/2` — MuJoCo's heightfield collider sets
    # `obj2.margin = margin` and leaves the prism's at 0
    # (engine_collision_convex.c:1246). Everything else (tolerances, the
    # `+ ccd_margin` add-back) is unchanged; the hfield caller subtracts it.
    inflate1: Bool = True,
) -> Tuple[
    Scalar[DTYPE],
    Scalar[DTYPE],
    Scalar[DTYPE],
    Scalar[DTYPE],
    Scalar[DTYPE],
    Scalar[DTYPE],
    Scalar[DTYPE],
]:
    """GJK distance + EPA penetration depth between two convex shapes
    (verbatim from gjk_epa_gpu; mesh reads via record tensor).

    `wf1` / `wf2` receive the SUPPORT POINTS, on geom 1 and geom 2
    respectively, of the three vertices of the EPA face the answer came from —
    MuJoCo's `pt->verts[face->verts[i]].vert1 / .vert2`. `wx` receives the two
    witness points themselves (`status->x1`, then `status->x2`), whose
    difference is MuJoCo's `dir`. `wf_ok` is set to 1 when they are valid and
    left at 0 on every early return.

    ⚠ `dir` IS NOT `normal * depth` AND MUST NOT BE REBUILT THAT WAY. The
    returned normal has already been negated into the `gi -> gj` convention
    callers expect, while `multicontact` wants `x2 - x1` in the reference's own
    orientation; deriving one from the other is a sign guess in a routine where
    a sign error silently mirrors the whole manifold.

    ⚠ THAT FACE IS THE ONLY THING THAT IDENTIFIES THE CONTACT FEATURE, which is
    why it is plumbed out rather than recomputed. `multicontact` has to know
    whether the contact came from a vertex, an edge or a face of each geom, and
    the ONLY evidence for that is which support points the winning face's three
    vertices resolved to: three distinct points mean a face, two mean an edge,
    one means a vertex. It cannot be recovered from the returned witness point,
    which is already a barycentric BLEND of all three.

    Callers that do not need the feature use `gjk_epa`, which wraps this.
    """
    wf_ok = 0
    # ⚠ ONE HILL-CLIMB SEED PER OBJECT, LIVING FOR THE WHOLE GJK+EPA RUN. This
    # is MuJoCo's `mjCCDObj.meshindex`, whose lifetime is exactly one
    # `mjc_initCCDObj` .. collision call — so the scope here matches by
    # construction rather than by luck. Every support request inside GJK, inside
    # `_gjk_intersect`, and inside EPA resumes from where the last one landed;
    # -1 means "no previous answer", and `_support_mesh` starts at vertex 0.
    # ⚠ THEY MUST NOT BE SWAPPED at a call site: object 1's index is a local
    # vertex id in object 1's mesh and means nothing in object 2's. Crossing
    # them is not a correctness bug (the guard in `_support_mesh` clamps an
    # out-of-range seed, and any in-range seed still converges) but it throws
    # the speed-up away silently, which is the worse failure to debug.
    # The seeds the caller handed in (the cross-step slot, or -1): every
    # phase of the run starts its walks there.
    var seed1 = warm1
    var seed2 = warm2
    # ===== GJK Phase =====
    # ⚠⚠ TWO PHASES, AND THE FIRST IS WHERE EVERY SPHERE AND CAPSULE PAIR IS
    # ACTUALLY SOLVED. `mjc_ccd` opens with
    #
    #   if (obj1 or obj2 is SPHERE or CAPSULE) {
    #     full_margin_i = size[0] + 0.5*margin_i;  support -> point/line;
    #     margin_i = 0;  dist_cutoff += full_margin1 + full_margin2;
    #     gjk(...);  restore;
    #     if (dist > tolerance) { inflate(...); ...; return dist; }
    #     // deep penetration only: reset and fall through to GJK + EPA
    #     gjk_iterations = 0;  x1 = center1;  x2 = center2;
    #   }
    #   gjk(status, obj1, obj2);
    #
    # so a sphere is a POINT and a capsule a LINE, the radii come back through
    # `inflate()`, and EPA is reached only when the shrunken shapes themselves
    # overlap. This engine ran the ROUNDED supports straight into GJK + EPA,
    # which is a smooth Minkowski boundary where the reference had an exact
    # point-or-line distance query.
    #
    # ⚠ MEASURED: it is what `test_hfield_vs_mujoco`'s sphere and capsule need
    # (14 contacts against MuJoCo's 15 at float32 without it) and what
    # `test_narrow_phase_pairs`' capsule/cylinder manifold needs (2 perturbed
    # contacts against 5) — MuJoCo's perturbed re-queries move the witness
    # point off a LINE, ours slid along a rounded surface and were rejected as
    # non-distinct.
    var _sh1 = type1 == GEOM_SPHERE or type1 == GEOM_CAPSULE
    var _sh2 = type2 == GEOM_SPHERE or type2 == GEOM_CAPSULE
    # ⚠⚠ SINCE MuJoCo 3.17 (`e15ecd842`) A PAIR WITH A MARGIN TAKES THIS FIRST
    # PHASE TOO, whatever its geoms: "special handling for sphere, capsule,
    # and margin (shrink to underlying geom)". Each geom's half margin leaves
    # its support and goes into `full_margin`, GJK measures the BARE geoms,
    # and the margin comes back through `inflate()`. A contact inside the
    # margin is then an exact distance between two polytopes, where 3.16 ran
    # EPA on two rounded offset surfaces. Only when the bare geoms themselves
    # overlap does the second phase run, on the inflated supports as before.
    var full_m1 = Scalar[DTYPE](0)
    if inflate1:
        full_m1 = Scalar[DTYPE](0.5) * ccd_margin
    var full_m2 = Scalar[DTYPE](0.5) * ccd_margin
    if _sh1:
        full_m1 += r1
    if _sh2:
        full_m2 += r2
    var shrunk = _sh1 or _sh2 or ccd_margin > Scalar[DTYPE](0)
    comptime if NPRISM == FLEX_NPRISM:
        # ⚠ A FLEX ELEMENT IS NOT A GEOM, AND `mjc_ccd` SAYS SO THREE TIMES:
        # the margin clause of the first phase is `obj1->geom >= 0 &&
        # obj2->geom >= 0 && ...`, `full_margin2` is counted only `if
        # (obj2->geom >= 0)`, and `support()` adds the half margin under the
        # same test. So a box against an element with a margin runs GJK and
        # EPA ONCE, on the inflated shapes (the box by margin/2, the element
        # by radius + margin/2); only a sphere or a capsule as object 1 still
        # takes the first phase, against the element at its full size.
        if type2 == GEOM_FLEXELEM:
            full_m2 = Scalar[DTYPE](0)
            shrunk = _sh1
    comptime if NPRISM == FLEX2_NPRISM:
        # two flex elements: neither is a geom (`obj->geom < 0` on both
        # sides of each of the three tests above)
        full_m1 = Scalar[DTYPE](0)
        full_m2 = Scalar[DTYPE](0)
        shrunk = False
    # the margin the supports carry in the current phase: none while shrunken
    var mrg = Scalar[DTYPE](0) if shrunk else ccd_margin
    var _g_t0: Int = 0
    var _g_t1: Int = 0
    var _g_t2: Int = 0
    var _g_kg: Int = 0
    var _g_ke: Int = 0
    var _g_gap: Float64 = 0
    var _g_upper: Float64 = 0
    comptime if _GJK_PROBE:
        _g_t0 = Int(perf_counter_ns())

    # ⚠ GJK'S SIMPLEX LIVES IN THE ROW, NOT ON THE STACK — see
    # `ccd_workspace.mojo`. It is zeroed here because `mjc_ccd` starts each
    # phase from a fresh `Vertex sv(ws, wrow, SPX, 0, 4)`.
    comptime SPX = CCD_WS_SPX
    for _c in range(4 * SPX_STRIDE):
        ws[wrow, SPX + _c] = Scalar[DTYPE](0)
    var nsimplex = 0

    # ⚠⚠ `x_k` STARTS AS THE DIFFERENCE OF THE TWO GEOM CENTRES, NOT AS A
    # SUPPORT POINT, AND THE FIRST SUPPORT IS TAKEN ALONG ITS NEGATION.
    #
    #     obj1->center(status->x1, obj1);  obj2->center(status->x2, obj2);
    #     sub3(x_k, x1_k, x2_k);
    #     ... gjkSupport(simplex + n, obj1, obj2, x_k, x_norm)
    #     -> dir_neg = x_k/|x_k|;  dir = -dir_neg
    #
    # This engine used to take a support along `+(p1 - p2)/|p1 - p2|` OUTSIDE
    # the loop and seed `v` with the point it returned — the OPPOSITE side of
    # the Minkowski difference, and one iteration ahead of the reference. Every
    # support after that was consistent (`-v/|v|`), so the loop looked right;
    # it just descended from a different starting vertex, and GJK's answer is
    # path-dependent whenever more than one face is within tolerance.
    #
    # ⚠ MEASURED, `test_narrow_phase_pairs`'s box/cylinder group: an
    # independent numpy replica of `gjk()` + `polytope3` + `epa()` reproduces
    # MuJoCo's contact to every printed digit, and its seed polytope's six face
    # distances were 2.95e-07 1.88e-05 4.51e-04 ... against ours 2.20e-05
    # 7.85e-06 7.56e-04 — different from the FIRST LINE, on the same pose, with
    # the subdistance already ported. The seed is where it parted.
    # ⚠⚠ THE WHOLE GJK RUN IS A PHASE. It executes once for an ordinary pair
    # and TWICE when a sphere or capsule is involved: first on the shrunken
    # shapes, then — only if those overlap — on the real ones. The declarations
    # below sit outside the phase loop because the classification after it
    # reads them.
    var vx = Scalar[DTYPE](0)
    var vy = Scalar[DTYPE](0)
    var vz = Scalar[DTYPE](0)
    var lam = Array[Scalar[DTYPE], 4](fill=Scalar[DTYPE](0))
    var min_norm2 = _gjk_min_norm2[DTYPE](
        type1, type2, mrg, ccd_tol, shrunk and _sh1, shrunk and _sh2
    )
    var dist_sq = Scalar[DTYPE](0)
    var xnorm = Scalar[DTYPE](0)
    var separated = False
    var finishing = False
    var dist = Scalar[DTYPE](0)

    # ⚠⚠ A BOUNDED `for`, NOT `while True`. There are at most two phases — the
    # shrunken one and the real one — and spelling that as an unbounded loop
    # with a `break` and a `return` inside gave the METAL back end a control
    # flow it miscompiled: the heightfield GPU leg returned 0, 7, 11, 12, 14,
    # 16 or 17 contacts depending on unrelated edits while the float32 CPU leg
    # sat at the correct 15 throughout. The trip count is what fixed it.
    # ⚠ The baseline kernel was NOT near a stack ceiling — doubling
    # `MC_MAX_DEG` there changes nothing — so this was never a size problem.
    for _phase in range(2):
        nsimplex = 0
        # ⚠ THE SEEDS ARE SET ONCE: MuJoCo's `meshindex` / `vertindex` live in
        # the CCD object for the whole `mjc_ccd` call, so the second phase's
        # first support starts from where the first phase's last one landed.
        if _phase == 0:
            warm1 = seed1
            warm2 = seed2
        vx = p1x - p2x
        vy = p1y - p2y
        vz = p1z - p2z
        # MuJoCo 4.0: two geoms with one centre start along +x, not along 0/0
        xnorm = sqrt(vx * vx + vy * vy + vz * vz)
        if xnorm < Scalar[DTYPE](MJ_MINVAL):
            vx = Scalar[DTYPE](1)
            vy = Scalar[DTYPE](0)
            vz = Scalar[DTYPE](0)
            xnorm = Scalar[DTYPE](1)
        # `status->separated`: a support point has shown the two shapes apart
        separated = False
        finishing = False


        # `lambda` rides OUTSIDE the loop because the witness points at the end are
        # `lincomb(lambda, n, ...)` over whatever the last completed iteration
        # left. `{1, 0, 0, 0}` is the reference's initial value, which is what a
        # break on the very first iteration uses.
        lam = Array[Scalar[DTYPE], 4](fill=Scalar[DTYPE](0))
        lam[0] = Scalar[DTYPE](1)

        # MuJoCo's `min_norm2` (`engine_collision_gjk.c:218`), NOT a constant — see
        # `_gjk_min_norm2`. The old hardcoded `GJK_TOLERANCE` was a 1e-5 m floor.
        mrg = Scalar[DTYPE](0) if shrunk else ccd_margin
        min_norm2 = _gjk_min_norm2[DTYPE](
            type1, type2, mrg, ccd_tol,
            shrunk and _sh1, shrunk and _sh2,
        )

        # ⚠⚠ THE LOOP IS MuJoCo 4.0.1's `gjk()` (`3bbf510d4`, `7eff37789`), in
        # its order: support; the lower bound (cutoff exit, `separated`); the
        # duality-gap test, NOT on the first iteration; the distance
        # subalgorithm and the compaction; a tetrahedron ends the run; the next
        # iterate; the convergence test ON THE NEXT ITERATE.
        #
        # What 3.17 had and this no longer has: `gjkIntersect`, which refined a
        # tetrahedron before the subalgorithm could reduce it (the function is
        # gone from the reference, and from here); the norm test at the TOP of
        # the loop; a first-iteration convergence that left a one-vertex
        # simplex; `equal3(x_next, x_k)`.
        var min_norm = ccd_tol
        if min_norm2 < ccd_tol * ccd_tol:
            min_norm = Scalar[DTYPE](MJ_MINVAL)
        for k in range(GJK_MAX_ITERATIONS):
            # ⚠ `kmax = status->max_iterations`: GJK stops at
            # `opt.ccd_iterations` (35 by default) like EPA; it used to run
            # to this file's own 100. No gate moves with it (measured on the
            # capsule poses: not one digit); it is the reference's bound, and
            # the constant stays as the loop's static one.
            if k >= ccd_iter and not finishing:
                if (
                    separated or nsimplex >= 4
                    or xnorm < Scalar[DTYPE](MJ_MINVAL)
                ):
                    break
                finishing = True
            comptime if _GJK_PROBE:
                _g_kg += 1
            var v_dot_v = vx * vx + vy * vy + vz * vz

            var inv_vlen = Scalar[DTYPE](1) / sqrt(v_dot_v)
            var ndx = -vx * inv_vlen
            var ndy = -vy * inv_vlen
            var ndz = -vz * inv_vlen

            var sn = _minkowski_support[DTYPE, NPRISM=NPRISM](
                type1,
                p1x,
                p1y,
                p1z,
                q1x,
                q1y,
                q1z,
                q1w,
                r1,
                hl1,
                hx1,
                hy1,
                hz1,
                mesh_verts,
                mesh_vert_edgeadr,
                mesh_edges,
                va1,
                mnv1,
                type2,
                p2x,
                p2y,
                p2z,
                q2x,
                q2y,
                q2z,
                q2w,
                r2,
                hl2,
                hx2,
                hy2,
                hz2,
                va2,
                mnv2,
                ndx,
                ndy,
                ndz,
                warm1,
                warm2,
                prism,
                mrg,
                shrunk and _sh1,
                shrunk and _sh2,
                inflate1,
            )

            var w_dot = sn[0] * ndx + sn[1] * ndy + sn[2] * ndz
            var v_dot = vx * ndx + vy * ndy + vz * ndz

            # ⚠ "GJK exited early; do a final separation check": one more
            # support along the FINAL iterate, when the run is not already
            # marked, did not end on a tetrahedron and did not reach the
            # origin. The reference makes it after its loop; here it is ONE
            # MORE TURN OF THE LOOP, so that the support call above stays the
            # only one in the routine: a second call site is a second inlined
            # copy of both geoms' support functions, the prism's included, in
            # every collision kernel.
            if finishing:
                if vx * sn[0] + vy * sn[1] + vz * sn[2] > Scalar[DTYPE](0):
                    separated = True
                break

            # ── CUTOFF EXIT — MuJoCo's `dist_cutoff` arm of `mj_gjk`
            # (`engine_collision_gjk.c:225`). `nd = -v/|v|`, so `-w_dot` is
            # `dot(w, v)/|v|`, the standard GJK LOWER BOUND on the distance from
            # the origin to the Minkowski difference. Once that bound reaches the
            # cutoff the pair is proven at least `cutoff` apart and no further
            # iteration can change the caller's `dist < margin` answer.
            #
            # ⚠⚠ THIS IS SAFE WHERE THE `gi == 0` CERTIFICATE BELOW WAS NOT, AND
            # THE DIFFERENCE IS THE BOUND. That branch proved "separated" and
            # returned 1e30, which is only equivalent to "no contact" when the
            # margin is 0 — with a margin it silently lost every contact in the
            # band, 0 against MuJoCo's 5 (see the comment there). This exits only
            # when a LOWER BOUND on the true distance has reached the very
            # threshold the caller compares against, so it can cost iterations,
            # never a contact. A penetrating pair has the origin inside, hence
            # `dot(w, v) < 0` and `-w_dot < 0`, so it can never fire on one.
            #
            # ⚠ MuJoCo's OTHER early-out (`!get_dist`, one branch up) returns on
            # ANY separating hyperplane. That one is safe only because
            # `mjc_penetration` INFLATES both geoms by margin first, which we have
            # never ported — do not copy it. See
            # `feedback_copying_control_flow_without_its_precondition`.
            #
            # Measured, SO-ARM101: GJK runs ~15 iterations per call converging to a
            # distance nobody reads; its 4 pairs sit 0.9-7.6 cm apart with margin 0.
            # ⚠ `status->dist_cutoff += full_margin1 + full_margin2` for the
            # shrunken phase and is restored afterwards: the shrunken shapes
            # are farther apart than the real ones by exactly the two radii, so
            # the cutoff has to grow by the same amount or this exit would give
            # up on a pair that is genuinely in contact.
            var _cut = dist_cutoff
            if shrunk and dist_cutoff >= Scalar[DTYPE](0):
                _cut = dist_cutoff + full_m1 + full_m2
            if (
                dist_cutoff >= Scalar[DTYPE](0)
                and ccd_margin - w_dot >= _cut
            ):
                wf_ok = 0
                return (ccd_margin - w_dot, Scalar[DTYPE](0), Scalar[DTYPE](0),
                        Scalar[DTYPE](0), ndx, ndy, ndz)
            # ⚠⚠ THE FLOAT32 FLOOR IS NOT A LOOSENING, IT IS WHAT MAKES THE TEST
            # ABLE TO FIRE AT ALL. `w_dot - v_dot` is a difference of two dot
            # products of magnitude |v|, so at float32 its rounding floor is about
            # `1e-7 * |v|` — for robot-scale geometry, HUNDREDS of times above
            # `GJK_TOLERANCE = 1e-10`. Without the relative term the comparison
            # never succeeds, GJK runs to `GJK_MAX_ITERATIONS`, and it returns
            # whatever it is holding at the cap. Measured over a 256-pose sweep of
            # two real hulls, that produced three PHANTOM CONTACTS: `-0.0` returned
            # for pairs float64 places 7.2, 16.5 and 16.9 cm apart. A phantom
            # contact at 17 cm hands the solver a constraint row out of nowhere and
            # is indistinguishable downstream from a real one.
            #
            # ⚠ MUJOCO'S THRESHOLD HERE IS ZERO, AND THAT IS NOT A LOOPHOLE WE CAN
            # COPY. `engine_collision_gjk.c` sets it to 0 for mesh pairs because
            # "if both geoms are discrete, finite convergence is guaranteed" — an
            # exact-arithmetic guarantee that float64 nearly honours and float32
            # does not. It is relative to |v| so it is scale-invariant, unlike the
            # absolute constant it adds to.
            #
            # ⚠ FLOAT64 IS UNTOUCHED — the term is exactly 0 there, so every
            # float64 gate is bit-identical. Which also means none of them covers
            # this; `test_gjk_float32_no_phantom_contacts.mojo` does, and it is RED
            # without the term.
            # ⚠ THE SUPPORT IS WRITTEN INTO SLOT `n` AND `n` IS NOT INCREMENTED.
            # `gjkSupport(simplex + n, ...)` puts it there and the reference then
            # passes `n + 1` to `subdistance`; `n` only advances when the
            # compaction below decides how many vertices survived. Incrementing
            # here instead — which this loop used to do — makes every test between
            # this point and the compaction read a count one too high.
            var si = nsimplex
            set_sv(ws, wrow, SPX, si, 0, sn[0])
            set_sv(ws, wrow, SPX, si, 1, sn[1])
            set_sv(ws, wrow, SPX, si, 2, sn[2])
            set_sv(ws, wrow, SPX, si, 3, sn[3])
            set_sv(ws, wrow, SPX, si, 4, sn[4])
            set_sv(ws, wrow, SPX, si, 5, sn[5])
            set_sv(ws, wrow, SPX, si, 6, sn[6])
            set_sv(ws, wrow, SPX, si, 7, sn[7])
            set_sv(ws, wrow, SPX, si, 8, sn[8])
            set_sv(ws, wrow, SPX, si, 9, Scalar[DTYPE](warm1))
            set_sv(ws, wrow, SPX, si, 10, Scalar[DTYPE](warm2))

            # `lower = dot(x_k, s_k)`: positive, and the support plane
            # separates the origin from the Minkowski difference. The
            # reference returns at once when it wants no distance and marks
            # the run otherwise; here the cutoff exit above is the return,
            # and a run that goes on (no cutoff asked) is marked.
            var lower = vx * sn[0] + vy * sn[1] + vz * sn[2]
            if lower > Scalar[DTYPE](0):
                separated = True

            # the Frank-Wolfe duality gap `x . (x - s)`, from the second
            # iteration on
            if k > 0:
                var fw_gap = (
                    vx * (vx - sn[0]) + vy * (vy - sn[1]) + vz * (vz - sn[2])
                )
                if fw_gap < _gjk_epsilon[DTYPE](
                    type1, type2, mrg, ccd_tol, v_dot_v,
                    shrunk and _sh1, shrunk and _sh2,
                ):
                    break

            lam = _subdistance[DTYPE](ws, wrow, SPX, nsimplex + 1)

            # remove the vertices the closest point does not need
            var keep = 0
            for i in range(4):
                if lam[i] == Scalar[DTYPE](0):
                    continue
                if keep != i:
                    for c in range(SPX_STRIDE):
                        set_sv(
                            ws, wrow, SPX, keep, c, sv(ws, wrow, SPX, i, c)
                        )
                    lam[keep] = lam[i]
                keep += 1
            # "SHOULD NOT OCCUR"
            if keep < 1:
                wf_ok = 0
                return (
                    Scalar[DTYPE](1e30), Scalar[DTYPE](0), Scalar[DTYPE](0),
                    Scalar[DTYPE](0), Scalar[DTYPE](0), Scalar[DTYPE](0),
                    Scalar[DTYPE](1),
                )
            nsimplex = keep

            # a tetrahedron that contains the origin ends the run
            if nsimplex == 4:
                if not separated:
                    xnorm = Scalar[DTYPE](0)
                break

            # ⚠ THE NEXT ITERATE IS THE ORIGIN'S PROJECTION ON THE SIMPLEX'S
            # PLANE OR LINE when the simplex is a triangle or a segment, and
            # `lincomb(lambda, simplex)` only when that projection fails or
            # the simplex is a point. In exact arithmetic the two are one
            # point; the projection does not carry the barycentric
            # coordinates' rounding into the next search direction.
            var xnx = Scalar[DTYPE](0)
            var xny = Scalar[DTYPE](0)
            var xnz = Scalar[DTYPE](0)
            var fallback = True
            if nsimplex == 3:
                var pp = project_origin_plane[DTYPE](
                    sv(ws, wrow, SPX, 0, 0), sv(ws, wrow, SPX, 0, 1), sv(ws, wrow, SPX, 0, 2),
                    sv(ws, wrow, SPX, 1, 0), sv(ws, wrow, SPX, 1, 1), sv(ws, wrow, SPX, 1, 2),
                    sv(ws, wrow, SPX, 2, 0), sv(ws, wrow, SPX, 2, 1), sv(ws, wrow, SPX, 2, 2),
                )
                if pp[0] != Scalar[DTYPE](0):
                    xnx = pp[1]
                    xny = pp[2]
                    xnz = pp[3]
                    fallback = False
            elif nsimplex == 2:
                var pl = _project_origin_line[DTYPE](
                    sv(ws, wrow, SPX, 0, 0), sv(ws, wrow, SPX, 0, 1), sv(ws, wrow, SPX, 0, 2),
                    sv(ws, wrow, SPX, 1, 0), sv(ws, wrow, SPX, 1, 1), sv(ws, wrow, SPX, 1, 2),
                )
                if pl[0] != Scalar[DTYPE](0):
                    xnx = pl[1]
                    xny = pl[2]
                    xnz = pl[3]
                    fallback = False
            if fallback:
                for i in range(nsimplex):
                    xnx += lam[i] * sv(ws, wrow, SPX, i, 0)
                    xny += lam[i] * sv(ws, wrow, SPX, i, 1)
                    xnz += lam[i] * sv(ws, wrow, SPX, i, 2)

            # "x_k has converged to minimum or is within tolerance for
            # contact; a 0-simplex can't seed EPA, only stop if it's at the
            # origin"
            var xnn = sqrt(xnx * xnx + xny * xny + xnz * xnz)
            var stop_tol = min_norm if nsimplex > 1 else Scalar[DTYPE](MJ_MINVAL)
            var stop = xnn < stop_tol or (
                k > 0 and abs(xnn - xnorm) < Scalar[DTYPE](MJ_MINVAL)
            )
            vx = xnx
            vy = xny
            vz = xnz
            xnorm = xnn
            if stop:
                # converged: the final separation check, as the next turn
                # (the simplex is not a tetrahedron here)
                if separated or xnorm < Scalar[DTYPE](MJ_MINVAL):
                    break
                finishing = True

        # `status->dist[0] = x_norm`: zero for an enclosing tetrahedron
        dist = xnorm
        dist_sq = dist * dist
        if not shrunk:
            break

        # `if (status->dist > status->tolerance) { inflate(...); return; }` —
        # the shrunken shapes are APART, so the contact is entirely described
        # by their distance and the two radii, and EPA never runs.
        if dist > ccd_tol:
            var i1x = Scalar[DTYPE](0)
            var i1y = Scalar[DTYPE](0)
            var i1z = Scalar[DTYPE](0)
            var i2x = Scalar[DTYPE](0)
            var i2y = Scalar[DTYPE](0)
            var i2z = Scalar[DTYPE](0)
            for i in range(nsimplex):
                i1x += lam[i] * sv(ws, wrow, SPX, i, 3)
                i1y += lam[i] * sv(ws, wrow, SPX, i, 4)
                i1z += lam[i] * sv(ws, wrow, SPX, i, 5)
                i2x += lam[i] * sv(ws, wrow, SPX, i, 6)
                i2y += lam[i] * sv(ws, wrow, SPX, i, 7)
                i2z += lam[i] * sv(ws, wrow, SPX, i, 8)
            # `inflate`: n = normalize(x2 - x1); x1 += m1*n; x2 -= m2*n;
            #            dist -= (m1 + m2)
            var inx = i2x - i1x
            var iny = i2y - i1y
            var inz = i2z - i1z
            var iln = sqrt(inx * inx + iny * iny + inz * inz)
            if iln > Scalar[DTYPE](0):
                inx /= iln
                iny /= iln
                inz /= iln
            i1x += full_m1 * inx
            i1y += full_m1 * iny
            i1z += full_m1 * inz
            i2x -= full_m2 * inx
            i2y -= full_m2 * iny
            i2z -= full_m2 * inz
            dist -= full_m1 + full_m2
            # The normal is the bare shapes' `normalize(x2 - x1)` (MuJoCo 4.2,
            # `1392a6ad4`). Until 4.1 it was read back from the INFLATED
            # witnesses, whose distance is the contact's depth: a graze left a
            # normal of rounding, or none at all.
            # ⚠ MuJoCo 3.15 (`6224e95f6`): a capsule against a geom with faces
            # asks for a manifold, and when the capsule's AXIS is outside the
            # other geom there is no EPA face to read the feature from. It is
            # read from the GJK SIMPLEX instead: its vertices (padded with the
            # first), and the INFLATED witness pair. Exported whenever the
            # inflated shapes overlap; the caller decides whether the pair
            # asks (`native_multicontact_pair`).
            wf_ok = 0
            if dist < Scalar[DTYPE](0) and nsimplex > 0:
                var s1 = 1 if nsimplex > 1 else 0
                var s2 = 2 if nsimplex > 2 else 0
                wf1[0] = sv(ws, wrow, SPX, 0, 3)
                wf1[1] = sv(ws, wrow, SPX, 0, 4)
                wf1[2] = sv(ws, wrow, SPX, 0, 5)
                wf1[3] = sv(ws, wrow, SPX, s1, 3)
                wf1[4] = sv(ws, wrow, SPX, s1, 4)
                wf1[5] = sv(ws, wrow, SPX, s1, 5)
                wf1[6] = sv(ws, wrow, SPX, s2, 3)
                wf1[7] = sv(ws, wrow, SPX, s2, 4)
                wf1[8] = sv(ws, wrow, SPX, s2, 5)
                wf2[0] = sv(ws, wrow, SPX, 0, 6)
                wf2[1] = sv(ws, wrow, SPX, 0, 7)
                wf2[2] = sv(ws, wrow, SPX, 0, 8)
                wf2[3] = sv(ws, wrow, SPX, s1, 6)
                wf2[4] = sv(ws, wrow, SPX, s1, 7)
                wf2[5] = sv(ws, wrow, SPX, s1, 8)
                wf2[6] = sv(ws, wrow, SPX, s2, 6)
                wf2[7] = sv(ws, wrow, SPX, s2, 7)
                wf2[8] = sv(ws, wrow, SPX, s2, 8)
                wfi[0] = Int(sv(ws, wrow, SPX, 0, 9))
                wfi[1] = Int(sv(ws, wrow, SPX, s1, 9))
                wfi[2] = Int(sv(ws, wrow, SPX, s2, 9))
                wfi[3] = Int(sv(ws, wrow, SPX, 0, 10))
                wfi[4] = Int(sv(ws, wrow, SPX, s1, 10))
                wfi[5] = Int(sv(ws, wrow, SPX, s2, 10))
                wx[0] = i1x
                wx[1] = i1y
                wx[2] = i1z
                wx[3] = i2x
                wx[4] = i2y
                wx[5] = i2z
                wf_ok = 1
            return (
                dist + ccd_margin,
                (i1x + i2x) * Scalar[DTYPE](0.5),
                (i1y + i2y) * Scalar[DTYPE](0.5),
                (i1z + i2z) * Scalar[DTYPE](0.5),
                inx, iny, inz,
            )

        # Deep penetration: reset and re-run on the REAL shapes.
        shrunk = False

    # Classify with the SAME quantity the loop converges on. `GJK_TOLERANCE` is
    # a threshold on |v|^2 in the loop above (`v_dot_v < GJK_TOLERANCE`), so
    # comparing |v| against it here meant any run that exited by converging to
    # the origin — |v| anywhere in [1e-10, 1e-5) — was then reported SEPARATED
    # at a hair's-breadth positive distance, and dropped by the caller's
    # `dist < margin` test. A deep penetration would vanish outright: the two
    # exits that mean "origin reached" (tetrahedron enclosed, |v| -> 0) have to
    # agree, or a single ULP decides whether a contact exists at all.
    # ⚠⚠ THE EPA GATE IS `dist <= ccd_tolerance`, NOT `dist^2 > min_norm2`.
    # `mjc_ccd` reads
    #
    #     if (status->dist <= config->tolerance && status->nsimplex > 1 ...)
    #
    # while `min_norm2` is only the GJK LOOP's break. This engine used the loop
    # threshold for both, and the two are the same number only for a SMOOTH
    # pair (`tol^2` either way). For a DISCRETE pair `min_norm2` is
    # `mjMINVAL^2`, so anything GJK left further than 1e-15 from the origin was
    # reported SEPARATED where the reference would have run EPA on it — a lost
    # contact whenever GJK's own convergence floor sits above 1e-15, which at
    # float32 is always.
    comptime if _GJK_PROBE:
        _g_t1 = Int(perf_counter_ns())
    # ⚠ EPA RUNS ONLY IF `dist <= tolerance`, THE SIMPLEX HAS MORE THAN ONE
    # VERTEX AND THE RUN IS NOT MARKED SEPARATED (`mjc_ccd`). A marked run
    # that ended within the tolerance of the origin is two shapes a hair
    # apart: it returns its GJK distance, positive, and is no contact.
    if dist > ccd_tol or (separated and dist > Scalar[DTYPE](0)):
        # Separated
        # ⚠⚠ `lincomb(x1_k, lambda, n, ...)`, NOT A UNIFORM AVERAGE. This used
        # to divide the SUM of the surviving support points by their count,
        # which is the barycentric combination only when every coordinate
        # happens to be equal. The reference weights by `lambda`, and those are
        # the coordinates of the closest point — the whole output of
        # `subdistance`, which the routine this replaced discarded.
        var w1x = Scalar[DTYPE](0)
        var w1y = Scalar[DTYPE](0)
        var w1z = Scalar[DTYPE](0)
        var w2x = Scalar[DTYPE](0)
        var w2y = Scalar[DTYPE](0)
        var w2z = Scalar[DTYPE](0)
        for i in range(nsimplex):
            w1x += lam[i] * sv(ws, wrow, SPX, i, 3)
            w1y += lam[i] * sv(ws, wrow, SPX, i, 4)
            w1z += lam[i] * sv(ws, wrow, SPX, i, 5)
            w2x += lam[i] * sv(ws, wrow, SPX, i, 6)
            w2y += lam[i] * sv(ws, wrow, SPX, i, 7)
            w2z += lam[i] * sv(ws, wrow, SPX, i, 8)
        var cx = (w1x + w2x) * Scalar[DTYPE](0.5)
        var cy = (w1y + w2y) * Scalar[DTYPE](0.5)
        var cz = (w1z + w2z) * Scalar[DTYPE](0.5)
        # ⚠ SIGN: this function returns `gi -> gj`, the convention EVERY caller
        # applies (the emit then negates once more to reach the record's
        # `body_b -> body_a`). GJK's `v` and EPA's face normal both point OUT of
        # the Minkowski difference, which is `gj -> gi`, so both return sites
        # negate. See the note at the EPA return.
        var nx = -vx / dist
        var ny = -vy / dist
        var nz = -vz / dist
        # ⚠⚠ `+ ccd_margin` — `mjc_Convex` REPORTS `margin + dist`. Every
        # distance this function computes is now the INFLATED pair's (each geom
        # grown by half the pair margin, see `_minkowski_support`), and MuJoCo
        # adds the margin back before storing it
        # (engine_collision_convex.c:115). With margin 0 the term vanishes and
        # every margin-free model is bit-identical.
        comptime if _GJK_PROBE:
            print("[gprobe]", "sep", 1, "gjk", _g_t1 - _g_t0, "kg", _g_kg, "poly", 0, "epa", 0, "ke", 0)
        return (dist + ccd_margin, cx, cy, cz, nx, ny, nz)

    # ===== EPA Phase =====
    # A one-for-one port of `polytope2` / `polytope3` / `polytope4` and `epa()`
    # (`engine_collision_gjk.c`). The polytope itself lives in `epa.mojo`; only
    # the three seed builders and the expansion loop are here, because they are
    # the only parts that call the support function.
    #
    # ⚠⚠ FOUR THINGS THE EPA THIS REPLACED DID THAT MuJoCo DOES NOT, all of
    # which change WHICH boundary face is returned and therefore the contact
    # NORMAL:
    #
    #   1. it rescanned EVERY face for the closest one; MuJoCo scans `map`, a
    #      candidate list a face joins only when `lower2 <= dist2 <= upper2`;
    #   2. it marked every globally visible face and compacted the array;
    #      MuJoCo walks `Face::adj` out from the closest face and never reuses
    #      a slot;
    #   3. it compared the CURRENT iteration's upper bound against the lower
    #      one; MuJoCo keeps `upper` as a running MINIMUM, so it stops no later
    #      and usually sooner;
    #   4. it had no "the closest face got worse, return the previous one" rule.
    #
    # ⚠⚠ AND THREE THINGS IT DID THAT HAVE NO COUNTERPART AT ALL, now gone: an
    # axis-aligned OCTAHEDRON seed when GJK's simplex did not enclose the
    # origin, a post-hoc UPPER-BOUND CHECK over seven sampled directions, and a
    # CENTRE-LINE normal with a support-extent depth. Each was covering for a
    # missing `polytope2/3/4`; the reference's answer in all three situations is
    # `status->dist = 0`, which `mjc_penetration` records as NO CONTACT because
    # it only writes a contact when `dist < 0`.
    #
    # ⚠ `status->dist = 0` IS SET BEFORE THE SEED IS BUILT, which is why
    # `polytope3`'s `status->dist > 10*mjMINVAL` guard around `testTetra` can
    # never fire from `mjc_ccd`. It is transcribed below as the dead branch it
    # is rather than silently dropped.

    var nverts = 0
    var nfaces = 0
    var nmap = 0
    var nhor = 0
    # `mjc_ccd`'s `ret`: 0 is "simplex not on boundary, run EPA", anything else
    # is one of the `mjEPA_*` codes and means no polytope and no contact.
    var ret = 0

    var md23 = epa_mindist[DTYPE]()
    var md4 = epa_mindist4[DTYPE]()
    var mval = epa_minval[DTYPE]()

    # ⚠⚠ THE SEED OF EPA IS A STAGE MACHINE (MuJoCo 4.0.1). `polytope4` hands a
    # tetrahedron with the origin on a face to `polytope3`; `polytope3` hands a
    # triangle with the origin on an EDGE to `polytope2` (new in 4.0, and only
    # when it was not `polytope2` that called it); `polytope2` hands a
    # hexahedron with a face through the origin to `polytope3`. The reference
    # recurses; the longest chain is 4 -> 3 -> 2 -> 3, hence four passes.
    var stage = 3
    var allow_p2 = True
    var mepa = _min_epa_tol[DTYPE]()
    var mepa2 = mepa * mepa
    comptime assert SPX_STRIDE == EPA_V_STRIDE, (
        "a simplex vertex must copy into an EPA vertex slot for slot"
    )
    if nsimplex < 2:
        ret = -1
        stage = 0
    elif nsimplex >= 4:
        stage = 4
    elif nsimplex == 2:
        stage = 2

    for _pass in range(4):
        if stage == 0:
            break
        nverts = 0
        nfaces = 0
        nmap = 0

        if stage == 4:
            # ------------------------------------------------ polytope4
            for i in range(4):
                for k in range(SPX_STRIDE):
                    set_ev(ws, wrow, i, k, sv(ws, wrow, SPX, i, k))
            nverts = 4
            set_center(
                ws, wrow,
                (ev(ws, wrow, 0, 0) + ev(ws, wrow, 1, 0) + ev(ws, wrow, 2, 0) + ev(ws, wrow, 3, 0)) * Scalar[DTYPE](0.25),
                (ev(ws, wrow, 0, 1) + ev(ws, wrow, 1, 1) + ev(ws, wrow, 2, 1) + ev(ws, wrow, 3, 1)) * Scalar[DTYPE](0.25),
                (ev(ws, wrow, 0, 2) + ev(ws, wrow, 1, 2) + ev(ws, wrow, 2, 2) + ev(ws, wrow, 3, 2)) * Scalar[DTYPE](0.25),
            )
            # "if the origin is on a face, replace the 3-simplex with a 2-simplex"
            var q0 = attach_face(ws, wrow, 0, 0, 1, 2, 1, 3, 2)
            nfaces = 1
            if q0 < md4:
                _replace_simplex3[DTYPE](ws, wrow, SPX, 0, 1, 2)
                nsimplex = 3
                stage = 3
                allow_p2 = True
                continue
            var q1 = attach_face(ws, wrow, 1, 0, 3, 1, 2, 3, 0)
            nfaces = 2
            if q1 < md4:
                _replace_simplex3[DTYPE](ws, wrow, SPX, 0, 3, 1)
                nsimplex = 3
                stage = 3
                allow_p2 = True
                continue
            var q2 = attach_face(ws, wrow, 2, 0, 2, 3, 0, 3, 1)
            nfaces = 3
            if q2 < md4:
                _replace_simplex3[DTYPE](ws, wrow, SPX, 0, 2, 3)
                nsimplex = 3
                stage = 3
                allow_p2 = True
                continue
            var q3 = attach_face(ws, wrow, 3, 3, 2, 1, 2, 0, 1)
            nfaces = 4
            if q3 < md4:
                _replace_simplex3[DTYPE](ws, wrow, SPX, 3, 2, 1)
                nsimplex = 3
                stage = 3
                allow_p2 = True
                continue
            # "numerically verify that the origin lies in the tetrahedron interior"
            if not test_tetra[DTYPE](
                ev(ws, wrow, 0, 0), ev(ws, wrow, 0, 1), ev(ws, wrow, 0, 2),
                ev(ws, wrow, 1, 0), ev(ws, wrow, 1, 1), ev(ws, wrow, 1, 2),
                ev(ws, wrow, 2, 0), ev(ws, wrow, 2, 1), ev(ws, wrow, 2, 2),
                ev(ws, wrow, 3, 0), ev(ws, wrow, 3, 1), ev(ws, wrow, 3, 2),
            ):
                # MuJoCo 4.0: a tetrahedron that fails the test with a face
                # within tolerance of the origin goes to `polytope3` on its
                # nearest face; 3.17 gave the contact up.
                var qmin = q0
                var t1 = 0
                var t2 = 1
                var t3 = 2
                if q1 < qmin:
                    qmin = q1
                    t1 = 0
                    t2 = 3
                    t3 = 1
                if q2 < qmin:
                    qmin = q2
                    t1 = 0
                    t2 = 2
                    t3 = 3
                if q3 < qmin:
                    qmin = q3
                    t1 = 3
                    t2 = 2
                    t3 = 1
                if qmin < mepa2:
                    _replace_simplex3[DTYPE](ws, wrow, SPX, t1, t2, t3)
                    nsimplex = 3
                    stage = 3
                    allow_p2 = True
                    continue
                ret = 1  # mjEPA_P4_MISSING_ORIGIN
                stage = 0
            else:
                for i in range(4):
                    set_emap(ws, wrow, i, i)
                    set_efi(ws, wrow, i, i)
                nmap = 4
                stage = 0

        elif stage == 2:
            # ------------------------------------------------ polytope2
            for i in range(2):
                for k in range(SPX_STRIDE):
                    set_ev(ws, wrow, i, k, sv(ws, wrow, SPX, i, k))
            nverts = 2
            var v1x = ev(ws, wrow, 0, 0)
            var v1y = ev(ws, wrow, 0, 1)
            var v1z = ev(ws, wrow, 0, 2)
            var dfx = ev(ws, wrow, 1, 0) - v1x
            var dfy = ev(ws, wrow, 1, 1) - v1y
            var dfz = ev(ws, wrow, 1, 2) - v1z
            # the coordinate axis the segment is least along
            var ex = Scalar[DTYPE](0)
            var ey = Scalar[DTYPE](0)
            var ez = Scalar[DTYPE](0)
            if abs(dfx) <= abs(dfy) and abs(dfx) <= abs(dfz):
                ex = Scalar[DTYPE](1)
            elif abs(dfy) <= abs(dfz):
                ey = Scalar[DTYPE](1)
            else:
                ez = Scalar[DTYPE](1)
            var d1x = ey * dfz - ez * dfy
            var d1y = ez * dfx - ex * dfz
            var d1z = ex * dfy - ey * dfx
            # three directions 120 degrees apart around the segment
            var rm = rotmat120[DTYPE](dfx, dfy, dfz)
            var d2x = rm[0] * d1x + rm[1] * d1y + rm[2] * d1z
            var d2y = rm[3] * d1x + rm[4] * d1y + rm[5] * d1z
            var d2z = rm[6] * d1x + rm[7] * d1y + rm[8] * d1z
            var d3x = rm[0] * d2x + rm[1] * d2y + rm[2] * d2z
            var d3y = rm[3] * d2x + rm[4] * d2y + rm[5] * d2z
            var d3z = rm[6] * d2x + rm[7] * d2y + rm[8] * d2z
            for s in range(3):
                var sx = d1x
                var sy = d1y
                var sz = d1z
                if s == 1:
                    sx = d2x
                    sy = d2y
                    sz = d2z
                elif s == 2:
                    sx = d3x
                    sy = d3y
                    sz = d3z
                var sn2 = sqrt(sx * sx + sy * sy + sz * sz)
                var ux = Scalar[DTYPE](1)
                var uy = Scalar[DTYPE](0)
                var uz = Scalar[DTYPE](0)
                if sn2 > mval:
                    ux = sx / sn2
                    uy = sy / sn2
                    uz = sz / sn2
                var sp = _minkowski_support[DTYPE, NPRISM=NPRISM](
                    type1, p1x, p1y, p1z, q1x, q1y, q1z, q1w,
                    r1, hl1, hx1, hy1, hz1, mesh_verts, mesh_vert_edgeadr, mesh_edges, va1, mnv1,
                    type2, p2x, p2y, p2z, q2x, q2y, q2z, q2w,
                    r2, hl2, hx2, hy2, hz2, va2, mnv2,
                    ux, uy, uz,
                    warm1, warm2,
                    prism,
                    ccd_margin,
                    inflate1=inflate1,
                )
                set_ev(ws, wrow, nverts, 0, sp[0])
                set_ev(ws, wrow, nverts, 1, sp[1])
                set_ev(ws, wrow, nverts, 2, sp[2])
                set_ev(ws, wrow, nverts, 3, sp[3])
                set_ev(ws, wrow, nverts, 4, sp[4])
                set_ev(ws, wrow, nverts, 5, sp[5])
                set_ev(ws, wrow, nverts, 6, sp[6])
                set_ev(ws, wrow, nverts, 7, sp[7])
                set_ev(ws, wrow, nverts, 8, sp[8])
                set_ev(ws, wrow, nverts, 9, Scalar[DTYPE](warm1))
                set_ev(ws, wrow, nverts, 10, Scalar[DTYPE](warm2))
                nverts += 1

            # ⚠ MuJoCo 4.0 (`7eff37789`): "if equator (v3, v4, v5) does not
            # enclose [v1, v2], expand across the non-enclosing edge". One
            # more support, outwards across the equator edge the segment lies
            # on or outside of, replaces the equator vertex that lets the new
            # triangle enclose the segment. Polytope vertices: v1 = 0, v2 = 1,
            # v3 = 2, v4 = 3, v5 = 4; slot 5 is the scratch for v6.
            var df2 = dfx * dfx + dfy * dfy + dfz * dfz
            var rtol = Scalar[DTYPE](MJ_MINVAL) * df2 * sqrt(df2)
            var rt = ray_triangle[DTYPE](
                ev(ws, wrow, 0, 0), ev(ws, wrow, 0, 1), ev(ws, wrow, 0, 2),
                ev(ws, wrow, 1, 0), ev(ws, wrow, 1, 1), ev(ws, wrow, 1, 2),
                ev(ws, wrow, 2, 0), ev(ws, wrow, 2, 1), ev(ws, wrow, 2, 2),
                ev(ws, wrow, 3, 0), ev(ws, wrow, 3, 1), ev(ws, wrow, 3, 2),
                ev(ws, wrow, 4, 0), ev(ws, wrow, 4, 1), ev(ws, wrow, 4, 2),
                rtol,
            )
            if rt[0] == Scalar[DTYPE](0):
                var qa = 4
                var qb = 2
                var qc = 3
                if rt[1] <= rt[2] and rt[1] <= rt[3]:
                    qa = 2
                    qb = 3
                    qc = 4
                elif rt[2] <= rt[1] and rt[2] <= rt[3]:
                    qa = 3
                    qb = 4
                    qc = 2
                var gx = ev(ws, wrow, qb, 0) - ev(ws, wrow, qa, 0)
                var gy = ev(ws, wrow, qb, 1) - ev(ws, wrow, qa, 1)
                var gz = ev(ws, wrow, qb, 2) - ev(ws, wrow, qa, 2)
                var gn = sqrt(gx * gx + gy * gy + gz * gz)
                # the plane (v1, v2, va, vb)'s normal, tilted 1e-3 along the
                # segment towards vc's pole to break axis-aligned ties
                var o4x = gy * dfz - gz * dfy
                var o4y = gz * dfx - gx * dfz
                var o4z = gx * dfy - gy * dfx
                var c1d = (
                    (ev(ws, wrow, qc, 0) - v1x) * dfx
                    + (ev(ws, wrow, qc, 1) - v1y) * dfy
                    + (ev(ws, wrow, qc, 2) - v1z) * dfz
                )
                var sgn = Scalar[DTYPE](-1e-3)
                if c1d >= Scalar[DTYPE](0.5) * df2:
                    sgn = Scalar[DTYPE](1e-3)
                o4x += dfx * sgn * gn
                o4y += dfy * sgn * gn
                o4z += dfz * sgn * gn
                var on = sqrt(o4x * o4x + o4y * o4y + o4z * o4z)
                var wx6 = Scalar[DTYPE](1)
                var wy6 = Scalar[DTYPE](0)
                var wz6 = Scalar[DTYPE](0)
                if on > mval:
                    wx6 = o4x / on
                    wy6 = o4y / on
                    wz6 = o4z / on
                var sp = _minkowski_support[DTYPE, NPRISM=NPRISM](
                    type1, p1x, p1y, p1z, q1x, q1y, q1z, q1w,
                    r1, hl1, hx1, hy1, hz1, mesh_verts, mesh_vert_edgeadr, mesh_edges, va1, mnv1,
                    type2, p2x, p2y, p2z, q2x, q2y, q2z, q2w,
                    r2, hl2, hx2, hy2, hz2, va2, mnv2,
                    wx6, wy6, wz6,
                    warm1, warm2,
                    prism,
                    ccd_margin,
                    inflate1=inflate1,
                )
                set_ev(ws, wrow, 5, 0, sp[0])
                set_ev(ws, wrow, 5, 1, sp[1])
                set_ev(ws, wrow, 5, 2, sp[2])
                set_ev(ws, wrow, 5, 3, sp[3])
                set_ev(ws, wrow, 5, 4, sp[4])
                set_ev(ws, wrow, 5, 5, sp[5])
                set_ev(ws, wrow, 5, 6, sp[6])
                set_ev(ws, wrow, 5, 7, sp[7])
                set_ev(ws, wrow, 5, 8, sp[8])
                set_ev(ws, wrow, 5, 9, Scalar[DTYPE](warm1))
                set_ev(ws, wrow, 5, 10, Scalar[DTYPE](warm2))
                var take = -1
                if ray_triangle[DTYPE](
                    ev(ws, wrow, 0, 0), ev(ws, wrow, 0, 1), ev(ws, wrow, 0, 2),
                    ev(ws, wrow, 1, 0), ev(ws, wrow, 1, 1), ev(ws, wrow, 1, 2),
                    ev(ws, wrow, 5, 0), ev(ws, wrow, 5, 1), ev(ws, wrow, 5, 2),
                    ev(ws, wrow, qb, 0), ev(ws, wrow, qb, 1), ev(ws, wrow, qb, 2),
                    ev(ws, wrow, qc, 0), ev(ws, wrow, qc, 1), ev(ws, wrow, qc, 2),
                    rtol,
                )[0] != Scalar[DTYPE](0):
                    take = qa
                elif ray_triangle[DTYPE](
                    ev(ws, wrow, 0, 0), ev(ws, wrow, 0, 1), ev(ws, wrow, 0, 2),
                    ev(ws, wrow, 1, 0), ev(ws, wrow, 1, 1), ev(ws, wrow, 1, 2),
                    ev(ws, wrow, qa, 0), ev(ws, wrow, qa, 1), ev(ws, wrow, qa, 2),
                    ev(ws, wrow, 5, 0), ev(ws, wrow, 5, 1), ev(ws, wrow, 5, 2),
                    ev(ws, wrow, qc, 0), ev(ws, wrow, qc, 1), ev(ws, wrow, qc, 2),
                    rtol,
                )[0] != Scalar[DTYPE](0):
                    take = qb
                elif ray_triangle[DTYPE](
                    ev(ws, wrow, 0, 0), ev(ws, wrow, 0, 1), ev(ws, wrow, 0, 2),
                    ev(ws, wrow, 1, 0), ev(ws, wrow, 1, 1), ev(ws, wrow, 1, 2),
                    ev(ws, wrow, qa, 0), ev(ws, wrow, qa, 1), ev(ws, wrow, qa, 2),
                    ev(ws, wrow, qb, 0), ev(ws, wrow, qb, 1), ev(ws, wrow, qb, 2),
                    ev(ws, wrow, 5, 0), ev(ws, wrow, 5, 1), ev(ws, wrow, 5, 2),
                    rtol,
                )[0] != Scalar[DTYPE](0):
                    take = qc
                if take >= 0:
                    for k in range(SPX_STRIDE):
                        set_ev(ws, wrow, take, k, ev(ws, wrow, 5, k))

            # the centre is the five vertices' mean (it was the segment's
            # midpoint until 3.17)
            set_center(
                ws, wrow,
                Scalar[DTYPE](0.2) * (ev(ws, wrow, 0, 0) + ev(ws, wrow, 1, 0) + ev(ws, wrow, 2, 0) + ev(ws, wrow, 3, 0) + ev(ws, wrow, 4, 0)),
                Scalar[DTYPE](0.2) * (ev(ws, wrow, 0, 1) + ev(ws, wrow, 1, 1) + ev(ws, wrow, 2, 1) + ev(ws, wrow, 3, 1) + ev(ws, wrow, 4, 1)),
                Scalar[DTYPE](0.2) * (ev(ws, wrow, 0, 2) + ev(ws, wrow, 1, 2) + ev(ws, wrow, 2, 2) + ev(ws, wrow, 3, 2) + ev(ws, wrow, 4, 2)),
            )

            # build the hexahedron; a face through the origin sends the better
            # of the two triangles on its equator edge to `polytope3`
            var fail2 = -1
            var h0 = attach_face(ws, wrow, 0, 0, 2, 3, 1, 3, 2)
            nfaces = 1
            var h1 = Scalar[DTYPE](1e30)
            var h2 = Scalar[DTYPE](1e30)
            var h3 = Scalar[DTYPE](1e30)
            var h4 = Scalar[DTYPE](1e30)
            var h5 = Scalar[DTYPE](1e30)
            if h0 < md23:
                fail2 = 0
            else:
                h1 = attach_face(ws, wrow, 1, 0, 4, 2, 2, 4, 0)
                nfaces = 2
                if h1 < md23:
                    fail2 = 1
                else:
                    h2 = attach_face(ws, wrow, 2, 0, 3, 4, 0, 5, 1)
                    nfaces = 3
                    if h2 < md23:
                        fail2 = 2
                    else:
                        h3 = attach_face(ws, wrow, 3, 1, 3, 2, 5, 0, 4)
                        nfaces = 4
                        if h3 < md23:
                            fail2 = 3
                        else:
                            h4 = attach_face(ws, wrow, 4, 1, 2, 4, 3, 1, 5)
                            nfaces = 5
                            if h4 < md23:
                                fail2 = 4
                            else:
                                h5 = attach_face(ws, wrow, 5, 1, 4, 3, 4, 2, 3)
                                nfaces = 6
                                if h5 < md23:
                                    fail2 = 5
            if fail2 < 0:
                # "check hexahedron is convex"
                if ray_triangle[DTYPE](
                    ev(ws, wrow, 0, 0), ev(ws, wrow, 0, 1), ev(ws, wrow, 0, 2),
                    ev(ws, wrow, 1, 0), ev(ws, wrow, 1, 1), ev(ws, wrow, 1, 2),
                    ev(ws, wrow, 2, 0), ev(ws, wrow, 2, 1), ev(ws, wrow, 2, 2),
                    ev(ws, wrow, 3, 0), ev(ws, wrow, 3, 1), ev(ws, wrow, 3, 2),
                    ev(ws, wrow, 4, 0), ev(ws, wrow, 4, 1), ev(ws, wrow, 4, 2),
                    Scalar[DTYPE](0),
                )[0] == Scalar[DTYPE](0):
                    # 4.0: a non-convex hexahedron with a face within
                    # tolerance of the origin is still worth a `polytope3`
                    if h0 < mepa2:
                        fail2 = 0
                    elif h1 < mepa2:
                        fail2 = 1
                    elif h2 < mepa2:
                        fail2 = 2
                    elif h3 < mepa2:
                        fail2 = 3
                    elif h4 < mepa2:
                        fail2 = 4
                    elif h5 < mepa2:
                        fail2 = 5
                    else:
                        ret = 2  # mjEPA_P2_NONCONVEX
                        stage = 0
                else:
                    for i in range(6):
                        set_emap(ws, wrow, i, i)
                        set_efi(ws, wrow, i, i)
                    nmap = 6
                    stage = 0
            if fail2 >= 0:
                # the equator edge of face `fail2`: (v3, v4), (v5, v3), (v4, v5)
                var ea = 2
                var eb = 3
                if fail2 % 3 == 1:
                    ea = 4
                    eb = 2
                elif fail2 % 3 == 2:
                    ea = 3
                    eb = 4
                _replace_best_simplex3[DTYPE](ws, wrow, SPX, 0, 1, ea, eb)
                nsimplex = 3
                stage = 3
                allow_p2 = False
                continue

        else:
            # ------------------------------------------------ polytope3
            for i in range(3):
                for k in range(SPX_STRIDE):
                    set_ev(ws, wrow, i, k, sv(ws, wrow, SPX, i, k))
            nverts = 3
            var w1x = ev(ws, wrow, 0, 0)
            var w1y = ev(ws, wrow, 0, 1)
            var w1z = ev(ws, wrow, 0, 2)
            var a1x = ev(ws, wrow, 1, 0) - w1x
            var a1y = ev(ws, wrow, 1, 1) - w1y
            var a1z = ev(ws, wrow, 1, 2) - w1z
            var a2x = ev(ws, wrow, 2, 0) - w1x
            var a2y = ev(ws, wrow, 2, 1) - w1y
            var a2z = ev(ws, wrow, 2, 2) - w1z
            var tnx = a1y * a2z - a1z * a2y
            var tny = a1z * a2x - a1x * a2z
            var tnz = a1x * a2y - a1y * a2x
            var tn = sqrt(tnx * tnx + tny * tny + tnz * tnz)
            if tn < mval:
                ret = 3  # mjEPA_P3_BAD_NORMAL
                stage = 0
                continue
            # ⚠ v5 IS INSERTED BEFORE v4: the support along -n takes polytope
            # index 3 and the one along +n index 4.
            for s in range(2):
                var ux = -tnx / tn
                var uy = -tny / tn
                var uz = -tnz / tn
                if s == 1:
                    ux = tnx / tn
                    uy = tny / tn
                    uz = tnz / tn
                var sp = _minkowski_support[DTYPE, NPRISM=NPRISM](
                    type1, p1x, p1y, p1z, q1x, q1y, q1z, q1w,
                    r1, hl1, hx1, hy1, hz1, mesh_verts, mesh_vert_edgeadr, mesh_edges, va1, mnv1,
                    type2, p2x, p2y, p2z, q2x, q2y, q2z, q2w,
                    r2, hl2, hx2, hy2, hz2, va2, mnv2,
                    ux, uy, uz,
                    warm1, warm2,
                    prism,
                    ccd_margin,
                    inflate1=inflate1,
                )
                set_ev(ws, wrow, nverts, 0, sp[0])
                set_ev(ws, wrow, nverts, 1, sp[1])
                set_ev(ws, wrow, nverts, 2, sp[2])
                set_ev(ws, wrow, nverts, 3, sp[3])
                set_ev(ws, wrow, nverts, 4, sp[4])
                set_ev(ws, wrow, nverts, 5, sp[5])
                set_ev(ws, wrow, nverts, 6, sp[6])
                set_ev(ws, wrow, nverts, 7, sp[7])
                set_ev(ws, wrow, nverts, 8, sp[8])
                set_ev(ws, wrow, nverts, 9, Scalar[DTYPE](warm1))
                set_ev(ws, wrow, nverts, 10, Scalar[DTYPE](warm2))
                nverts += 1

            if tri_point_intersect[DTYPE](
                ev(ws, wrow, 0, 0), ev(ws, wrow, 0, 1), ev(ws, wrow, 0, 2),
                ev(ws, wrow, 1, 0), ev(ws, wrow, 1, 1), ev(ws, wrow, 1, 2),
                ev(ws, wrow, 2, 0), ev(ws, wrow, 2, 1), ev(ws, wrow, 2, 2),
                ev(ws, wrow, 4, 0), ev(ws, wrow, 4, 1), ev(ws, wrow, 4, 2),
            ):
                ret = 4  # mjEPA_P3_INVALID_V4
                stage = 0
                continue
            if tri_point_intersect[DTYPE](
                ev(ws, wrow, 0, 0), ev(ws, wrow, 0, 1), ev(ws, wrow, 0, 2),
                ev(ws, wrow, 1, 0), ev(ws, wrow, 1, 1), ev(ws, wrow, 1, 2),
                ev(ws, wrow, 2, 0), ev(ws, wrow, 2, 1), ev(ws, wrow, 2, 2),
                ev(ws, wrow, 3, 0), ev(ws, wrow, 3, 1), ev(ws, wrow, 3, 2),
            ):
                ret = 5  # mjEPA_P3_INVALID_V5
                stage = 0
                continue
            # the two poles must not be coplanar with the triangle (3.16)
            if (
                tnx * (ev(ws, wrow, 4, 0) - w1x)
                + tny * (ev(ws, wrow, 4, 1) - w1y)
                + tnz * (ev(ws, wrow, 4, 2) - w1z)
                < mepa * tn
                or -tnx * (ev(ws, wrow, 3, 0) - w1x)
                - tny * (ev(ws, wrow, 3, 1) - w1y)
                - tnz * (ev(ws, wrow, 3, 2) - w1z)
                < mepa * tn
            ):
                ret = 6  # mjEPA_P3_ORIGIN_ON_FACE
                stage = 0
                continue

            # ⚠ MuJoCo 4.0: "check convexity of the hexahedron formed by poles
            # (v4, v5) and equator (v1, v2, v3)", and when the pole-to-pole
            # ray misses the triangle, `recoverHexa`: either another
            # hexahedron (poles and equator swapped) or a TETRAHEDRON.
            # `i1..i5` are polytope indices of (v1, v2, v3, v4, v5).
            var i1 = 0
            var i2 = 1
            var i3 = 2
            var i4 = 4
            var i5 = 3
            var is_hexa = True
            var rd = ray_triangle[DTYPE](
                ev(ws, wrow, 4, 0), ev(ws, wrow, 4, 1), ev(ws, wrow, 4, 2),
                ev(ws, wrow, 3, 0), ev(ws, wrow, 3, 1), ev(ws, wrow, 3, 2),
                ev(ws, wrow, 0, 0), ev(ws, wrow, 0, 1), ev(ws, wrow, 0, 2),
                ev(ws, wrow, 1, 0), ev(ws, wrow, 1, 1), ev(ws, wrow, 1, 2),
                ev(ws, wrow, 2, 0), ev(ws, wrow, 2, 1), ev(ws, wrow, 2, 2),
                Scalar[DTYPE](0),
            )
            if rd[0] == Scalar[DTYPE](0):
                var nmv = Scalar[DTYPE](-MJ_MINVAL)
                if rd[1] > Scalar[DTYPE](0) and rd[2] < nmv and rd[3] < nmv:
                    i1 = 2; i2 = 3; i3 = 4; i4 = 0; i5 = 1
                elif rd[2] > Scalar[DTYPE](0) and rd[3] < nmv and rd[1] < nmv:
                    i1 = 0; i2 = 3; i3 = 4; i4 = 1; i5 = 2
                elif rd[3] > Scalar[DTYPE](0) and rd[1] < nmv and rd[2] < nmv:
                    i1 = 1; i2 = 3; i3 = 4; i4 = 2; i5 = 0
                else:
                    is_hexa = False
                    if rd[1] <= rd[2] and rd[1] <= rd[3]:
                        i1 = 0; i2 = 1
                    elif rd[2] <= rd[1] and rd[2] <= rd[3]:
                        i1 = 1; i2 = 2
                    else:
                        i1 = 2; i2 = 0
            var k0 = Scalar[DTYPE](0)
            var k1 = Scalar[DTYPE](0)
            var k2 = Scalar[DTYPE](0)
            var k3 = Scalar[DTYPE](0)
            var k4 = Scalar[DTYPE](1e30)
            var k5 = Scalar[DTYPE](1e30)
            if is_hexa:
                set_center(
                    ws, wrow,
                    Scalar[DTYPE](0.2) * (ev(ws, wrow, i1, 0) + ev(ws, wrow, i2, 0) + ev(ws, wrow, i3, 0) + ev(ws, wrow, i4, 0) + ev(ws, wrow, i5, 0)),
                    Scalar[DTYPE](0.2) * (ev(ws, wrow, i1, 1) + ev(ws, wrow, i2, 1) + ev(ws, wrow, i3, 1) + ev(ws, wrow, i4, 1) + ev(ws, wrow, i5, 1)),
                    Scalar[DTYPE](0.2) * (ev(ws, wrow, i1, 2) + ev(ws, wrow, i2, 2) + ev(ws, wrow, i3, 2) + ev(ws, wrow, i4, 2) + ev(ws, wrow, i5, 2)),
                )
                k0 = attach_face(ws, wrow, 0, i4, i1, i2, 1, 3, 2)
                k1 = attach_face(ws, wrow, 1, i4, i3, i1, 2, 4, 0)
                k2 = attach_face(ws, wrow, 2, i4, i2, i3, 0, 5, 1)
                k3 = attach_face(ws, wrow, 3, i5, i2, i1, 5, 0, 4)
                k4 = attach_face(ws, wrow, 4, i5, i1, i3, 3, 1, 5)
                k5 = attach_face(ws, wrow, 5, i5, i3, i2, 4, 2, 3)
                nfaces = 6
            else:
                set_center(
                    ws, wrow,
                    (ev(ws, wrow, i1, 0) + ev(ws, wrow, i2, 0) + ev(ws, wrow, i4, 0) + ev(ws, wrow, i5, 0)) * Scalar[DTYPE](0.25),
                    (ev(ws, wrow, i1, 1) + ev(ws, wrow, i2, 1) + ev(ws, wrow, i4, 1) + ev(ws, wrow, i5, 1)) * Scalar[DTYPE](0.25),
                    (ev(ws, wrow, i1, 2) + ev(ws, wrow, i2, 2) + ev(ws, wrow, i4, 2) + ev(ws, wrow, i5, 2)) * Scalar[DTYPE](0.25),
                )
                k0 = attach_face(ws, wrow, 0, i1, i2, i4, 1, 3, 2)
                k1 = attach_face(ws, wrow, 1, i1, i5, i2, 2, 3, 0)
                k2 = attach_face(ws, wrow, 2, i1, i4, i5, 0, 3, 1)
                k3 = attach_face(ws, wrow, 3, i5, i4, i2, 2, 0, 1)
                nfaces = 4

            if (
                k0 < md23 or k1 < md23 or k2 < md23
                or k3 < md23 or k4 < md23 or k5 < md23
            ):
                # the origin is on a face; if it is on an EDGE of the
                # triangle, that edge seeds `polytope2` (4.0, and not when it
                # was `polytope2` that sent this triangle)
                var eda = -1
                var edb = -1
                if allow_p2:
                    if _origin_on_edge[DTYPE](ws, wrow, 0, 1):
                        eda = 0
                        edb = 1
                    elif _origin_on_edge[DTYPE](ws, wrow, 1, 2):
                        eda = 1
                        edb = 2
                    elif _origin_on_edge[DTYPE](ws, wrow, 2, 0):
                        eda = 2
                        edb = 0
                if eda >= 0:
                    for k in range(SPX_STRIDE):
                        set_sv(ws, wrow, SPX, 0, k, ev(ws, wrow, eda, k))
                        set_sv(ws, wrow, SPX, 1, k, ev(ws, wrow, edb, k))
                    nsimplex = 2
                    stage = 2
                    continue
                ret = 6  # mjEPA_P3_ORIGIN_ON_FACE
                stage = 0
                continue

            # "verify that the polytope contains the origin": a face the
            # origin is outside of, and farther from than the tolerance
            var tol2 = ccd_tol * ccd_tol
            var missing = False
            if is_hexa:
                missing = (
                    (not same_side[DTYPE](ev(ws, wrow, i4, 0), ev(ws, wrow, i4, 1), ev(ws, wrow, i4, 2), ev(ws, wrow, i1, 0), ev(ws, wrow, i1, 1), ev(ws, wrow, i1, 2), ev(ws, wrow, i2, 0), ev(ws, wrow, i2, 1), ev(ws, wrow, i2, 2), ev(ws, wrow, i3, 0), ev(ws, wrow, i3, 1), ev(ws, wrow, i3, 2)) and k0 >= tol2)
                    or (not same_side[DTYPE](ev(ws, wrow, i4, 0), ev(ws, wrow, i4, 1), ev(ws, wrow, i4, 2), ev(ws, wrow, i3, 0), ev(ws, wrow, i3, 1), ev(ws, wrow, i3, 2), ev(ws, wrow, i1, 0), ev(ws, wrow, i1, 1), ev(ws, wrow, i1, 2), ev(ws, wrow, i2, 0), ev(ws, wrow, i2, 1), ev(ws, wrow, i2, 2)) and k1 >= tol2)
                    or (not same_side[DTYPE](ev(ws, wrow, i4, 0), ev(ws, wrow, i4, 1), ev(ws, wrow, i4, 2), ev(ws, wrow, i2, 0), ev(ws, wrow, i2, 1), ev(ws, wrow, i2, 2), ev(ws, wrow, i3, 0), ev(ws, wrow, i3, 1), ev(ws, wrow, i3, 2), ev(ws, wrow, i1, 0), ev(ws, wrow, i1, 1), ev(ws, wrow, i1, 2)) and k2 >= tol2)
                    or (not same_side[DTYPE](ev(ws, wrow, i5, 0), ev(ws, wrow, i5, 1), ev(ws, wrow, i5, 2), ev(ws, wrow, i2, 0), ev(ws, wrow, i2, 1), ev(ws, wrow, i2, 2), ev(ws, wrow, i1, 0), ev(ws, wrow, i1, 1), ev(ws, wrow, i1, 2), ev(ws, wrow, i3, 0), ev(ws, wrow, i3, 1), ev(ws, wrow, i3, 2)) and k3 >= tol2)
                    or (not same_side[DTYPE](ev(ws, wrow, i5, 0), ev(ws, wrow, i5, 1), ev(ws, wrow, i5, 2), ev(ws, wrow, i1, 0), ev(ws, wrow, i1, 1), ev(ws, wrow, i1, 2), ev(ws, wrow, i3, 0), ev(ws, wrow, i3, 1), ev(ws, wrow, i3, 2), ev(ws, wrow, i2, 0), ev(ws, wrow, i2, 1), ev(ws, wrow, i2, 2)) and k4 >= tol2)
                    or (not same_side[DTYPE](ev(ws, wrow, i5, 0), ev(ws, wrow, i5, 1), ev(ws, wrow, i5, 2), ev(ws, wrow, i3, 0), ev(ws, wrow, i3, 1), ev(ws, wrow, i3, 2), ev(ws, wrow, i2, 0), ev(ws, wrow, i2, 1), ev(ws, wrow, i2, 2), ev(ws, wrow, i1, 0), ev(ws, wrow, i1, 1), ev(ws, wrow, i1, 2)) and k5 >= tol2)
                )
            else:
                missing = (
                    (not same_side[DTYPE](ev(ws, wrow, i1, 0), ev(ws, wrow, i1, 1), ev(ws, wrow, i1, 2), ev(ws, wrow, i2, 0), ev(ws, wrow, i2, 1), ev(ws, wrow, i2, 2), ev(ws, wrow, i4, 0), ev(ws, wrow, i4, 1), ev(ws, wrow, i4, 2), ev(ws, wrow, i5, 0), ev(ws, wrow, i5, 1), ev(ws, wrow, i5, 2)) and k0 >= tol2)
                    or (not same_side[DTYPE](ev(ws, wrow, i1, 0), ev(ws, wrow, i1, 1), ev(ws, wrow, i1, 2), ev(ws, wrow, i5, 0), ev(ws, wrow, i5, 1), ev(ws, wrow, i5, 2), ev(ws, wrow, i2, 0), ev(ws, wrow, i2, 1), ev(ws, wrow, i2, 2), ev(ws, wrow, i4, 0), ev(ws, wrow, i4, 1), ev(ws, wrow, i4, 2)) and k1 >= tol2)
                    or (not same_side[DTYPE](ev(ws, wrow, i1, 0), ev(ws, wrow, i1, 1), ev(ws, wrow, i1, 2), ev(ws, wrow, i4, 0), ev(ws, wrow, i4, 1), ev(ws, wrow, i4, 2), ev(ws, wrow, i5, 0), ev(ws, wrow, i5, 1), ev(ws, wrow, i5, 2), ev(ws, wrow, i2, 0), ev(ws, wrow, i2, 1), ev(ws, wrow, i2, 2)) and k2 >= tol2)
                    or (not same_side[DTYPE](ev(ws, wrow, i5, 0), ev(ws, wrow, i5, 1), ev(ws, wrow, i5, 2), ev(ws, wrow, i4, 0), ev(ws, wrow, i4, 1), ev(ws, wrow, i4, 2), ev(ws, wrow, i2, 0), ev(ws, wrow, i2, 1), ev(ws, wrow, i2, 2), ev(ws, wrow, i1, 0), ev(ws, wrow, i1, 1), ev(ws, wrow, i1, 2)) and k3 >= tol2)
                )
            if missing:
                ret = 7  # mjEPA_P3_MISSING_ORIGIN
                stage = 0
                continue
            for i in range(nfaces):
                set_emap(ws, wrow, i, i)
                set_efi(ws, wrow, i, i)
            nmap = nfaces
            stage = 0

    comptime if _GJK_PROBE:
        _g_t2 = Int(perf_counter_ns())
    # ── epa() ─────────────────────────────────────────────────────────────
    # ⚠ MuJoCo 4.2 (`1392a6ad4`): the distances are signed (`attach_face`).
    # While the closest face has the origin outside, `lower` is negative and the
    # polytope grows; the origin was never inside (`upper <= 0`, or no face
    # with `lower >= 0` in the end) and there is no contact. What EPA falls back
    # on is the valid face with the tightest upper bound, where 4.1 took the
    # face of the iteration before, which it had just deleted.
    var face = -1
    var best_face = -1
    var best_upper = Scalar[DTYPE](1e30)
    var upper = Scalar[DTYPE](1e30)
    var upper2 = Scalar[DTYPE](1e30)
    var _epa_tol = _epa_tolerance[DTYPE](type1, type2, ccd_margin, ccd_tol)
    var _epa_iters = ccd_iter
    if _epa_iters > EPA_ITER_CAP:
        _epa_iters = EPA_ITER_CAP
    if _epa_iters < 1:
        _epa_iters = 1

    if ret == 0:
        for k in range(_epa_iters):
            comptime if _GJK_PROBE:
                _g_ke += 1
            # the face closest to the origin, over the CANDIDATE list
            var lower2 = Scalar[DTYPE](1e30)
            face = -1
            for i in range(nmap):
                var fi = emap(ws, wrow, i)
                var d2 = efd(ws, wrow, fi)
                if d2 < lower2:
                    face = fi
                    lower2 = d2

            # the lower bound moved backwards, or nothing is left
            if lower2 > upper2 or face < 0:
                face = best_face
                break

            # `mju_warning("EPA: origin lies on affine hull of face")`
            if lower2 == Scalar[DTYPE](0):
                break

            var vnorm = sqrt(abs(lower2))
            var lower = vnorm if lower2 >= Scalar[DTYPE](0) else -vnorm
            var ux = Scalar[DTYPE](1)
            var uy = Scalar[DTYPE](0)
            var uz = Scalar[DTYPE](0)
            if vnorm > mval:
                ux = efv(ws, wrow, face, 0) / vnorm
                uy = efv(ws, wrow, face, 1) / vnorm
                uz = efv(ws, wrow, face, 2) / vnorm
            var w = _minkowski_support[DTYPE, NPRISM=NPRISM](
                type1, p1x, p1y, p1z, q1x, q1y, q1z, q1w,
                r1, hl1, hx1, hy1, hz1, mesh_verts, mesh_vert_edgeadr, mesh_edges, va1, mnv1,
                type2, p2x, p2y, p2z, q2x, q2y, q2z, q2w,
                r2, hl2, hx2, hy2, hz2, va2, mnv2,
                ux, uy, uz,
                warm1, warm2,
                prism,
                ccd_margin,
                inflate1=inflate1,
            )
            # ⚠ `epaSupport` INSERTS THE VERTEX BEFORE ANY TEST, and the
            # reference has no capacity check here because `5 + N` vertices
            # exactly covers a seed of five plus one per iteration. Ours is
            # sized by the same formula, so this can only fire if the two ever
            # drift apart.
            if nverts >= EPA_V_CAP:
                break
            var wi = nverts
            set_ev(ws, wrow, wi, 0, w[0])
            set_ev(ws, wrow, wi, 1, w[1])
            set_ev(ws, wrow, wi, 2, w[2])
            set_ev(ws, wrow, wi, 3, w[3])
            set_ev(ws, wrow, wi, 4, w[4])
            set_ev(ws, wrow, wi, 5, w[5])
            set_ev(ws, wrow, wi, 6, w[6])
            set_ev(ws, wrow, wi, 7, w[7])
            set_ev(ws, wrow, wi, 8, w[8])
            set_ev(ws, wrow, wi, 9, Scalar[DTYPE](warm1))
            set_ev(ws, wrow, wi, 10, Scalar[DTYPE](warm2))
            nverts += 1

            # ⚠⚠ `upper` IS A RUNNING MINIMUM ACROSS ITERATIONS, not the
            # current iteration's bound. It also gates which new faces are
            # allowed into `map` at all, through `upper2`.
            var upper_k = (
                efv(ws, wrow, face, 0) * w[0]
                + efv(ws, wrow, face, 1) * w[1]
                + efv(ws, wrow, face, 2) * w[2]
            ) / vnorm
            if upper_k < upper:
                upper = upper_k
                if upper > Scalar[DTYPE](0):
                    # a slack of the EPA tolerance on both bounds of the map
                    var um = upper + mepa * (1 + upper)
                    upper2 = um * um if um < Scalar[DTYPE](1e15) else Scalar[
                        DTYPE
                    ](1e30)
            if lower >= Scalar[DTYPE](0) and (
                best_face < 0 or upper_k < best_upper
            ):
                best_upper = upper_k
                best_face = face
            comptime if _GJK_PROBE:
                _g_gap = Float64(upper - lower)
                _g_upper = Float64(upper)
            # the origin is outside the Minkowski difference itself
            if upper <= Scalar[DTYPE](0):
                face = -1
                break
            # ⚠ the gap that ends EPA is THIS iteration's (`upper_k - lower`),
            # not the best upper bound so far (MuJoCo 4.0, `3bbf510d4`)
            if lower >= Scalar[DTYPE](0) and upper_k - lower < _epa_tol:
                break

            var vis_x = w[0]
            var vis_y = w[1]
            var vis_z = w[2]
            nhor = 0
            horizon(ws, wrow, face, vis_x, vis_y, vis_z, nmap, nhor)

            # ⚠ MuJoCo's horizon holds `24 + max(0, ccd_iterations - 35)`
            # edges. Since 3.16 (`6d662aedd`) a horizon that does not fit ends
            # EPA WITHOUT a contact, with a warning that names the
            # `ccd_iterations` to set; until 3.15 it wrote past the buffer.
            # Ours has room (`EPA_F_CAP`), and gives the pair up all the same:
            # the contact MuJoCo does not report is not one to report.
            var maxedges = 24
            if ccd_iter > 35:
                maxedges = 24 + ccd_iter - 35
            if nhor > maxedges:
                face = -1
                break

            # "unrecoverable numerical issue; at least one face was deleted so
            # nedges is 3 or more"
            if nhor < 3:
                face = -1
                break

            var nf0 = nfaces
            var nedges = nhor
            if nedges > EPA_F_CAP - nfaces:
                # `mju_warning("EPA: out of memory for faces")` — the reference
                # keeps the face it has, which is a valid lower bound.
                break

            # a slack on the lower bound too, so that rounding in the projection
            # does not drop a face
            var lower_min = lower - mepa * (1 + vnorm)
            if lower_min < Scalar[DTYPE](0):
                lower_min = Scalar[DTYPE](0)
            var lower2_min = lower_min * lower_min

            var bad = False
            for i in range(nedges):
                var cur = nf0 + i
                var nxt = nf0 + (i + 1) % nedges
                var prv = nf0 + nedges - 1 if i == 0 else cur - 1
                var hf = ehor(ws, wrow, i, 0)
                var he = ehor(ws, wrow, i, 1)
                var hv1 = ef(ws, wrow, hf, he)
                var hv2 = ef(ws, wrow, hf, (he + 1) % 3)
                set_eadj(ws, wrow, hf, he, cur)
                var d2 = attach_face(
                    ws, wrow, cur, wi, hv2, hv1, prv, hf, nxt
                )
                nfaces = cur + 1
                # a degenerate face ends the run, on `best_face`
                if d2 == Scalar[DTYPE](0):
                    bad = True
                    break
                var sd2 = efd(ws, wrow, cur)
                if sd2 <= upper2 and (
                    lower2 < Scalar[DTYPE](0) or sd2 >= lower2_min
                ):
                    set_emap(ws, wrow, nmap, cur)
                    set_efi(ws, wrow, cur, nmap)
                    nmap += 1
            nhor = 0
            if bad or nmap == 0:
                face = best_face
                break

        if face >= 0 and efd(ws, wrow, face) < Scalar[DTYPE](0):
            face = -1

    # ---- what the reference does with the face it ended on ------------------
    comptime if _GJK_PROBE:
        var _g_t3 = Int(perf_counter_ns())
        print("[gprobe]", "sep", 0, "gjk", _g_t1 - _g_t0, "kg", _g_kg, "poly", _g_t2 - _g_t1, "epa", _g_t3 - _g_t2, "ke", _g_ke, "gap", _g_gap, "upper", _g_upper, "tol", Float64(_epa_tol))
    if face >= 0:
        var wit = epa_witness(ws, wrow, face)
        var i0 = ef(ws, wrow, face, 0)
        var i1 = ef(ws, wrow, face, 1)
        var i2 = ef(ws, wrow, face, 2)
        # The winning face's three vertices, as support points on each geom.
        # Written with CONSTANT indices on the destination and only the
        # polytope vertex id varying, so no per-thread array is indexed by a
        # runtime value on the way out — see
        # `feedback_metal_wide_per_thread_inlinearray_miscompute`.
        wf1[0] = ev(ws, wrow, i0, 3)
        wf1[1] = ev(ws, wrow, i0, 4)
        wf1[2] = ev(ws, wrow, i0, 5)
        wf1[3] = ev(ws, wrow, i1, 3)
        wf1[4] = ev(ws, wrow, i1, 4)
        wf1[5] = ev(ws, wrow, i1, 5)
        wf1[6] = ev(ws, wrow, i2, 3)
        wf1[7] = ev(ws, wrow, i2, 4)
        wf1[8] = ev(ws, wrow, i2, 5)
        wf2[0] = ev(ws, wrow, i0, 6)
        wf2[1] = ev(ws, wrow, i0, 7)
        wf2[2] = ev(ws, wrow, i0, 8)
        wf2[3] = ev(ws, wrow, i1, 6)
        wf2[4] = ev(ws, wrow, i1, 7)
        wf2[5] = ev(ws, wrow, i1, 8)
        wf2[6] = ev(ws, wrow, i2, 6)
        wf2[7] = ev(ws, wrow, i2, 7)
        wf2[8] = ev(ws, wrow, i2, 8)
        # Every polytope vertex carries its support indices, seeds included
        # (the simplex is laid out like an EPA vertex, "STAGE B" in
        # `polytope4`). A mesh's is its hull vertex, which is what
        # multicontact used to recover by scanning the whole hull.
        wfi[0] = Int(ev(ws, wrow, i0, 9))
        wfi[1] = Int(ev(ws, wrow, i1, 9))
        wfi[2] = Int(ev(ws, wrow, i2, 9))
        wfi[3] = Int(ev(ws, wrow, i0, 10))
        wfi[4] = Int(ev(ws, wrow, i1, 10))
        wfi[5] = Int(ev(ws, wrow, i2, 10))
        wx[0] = wit[0]
        wx[1] = wit[1]
        wx[2] = wit[2]
        wx[3] = wit[3]
        wx[4] = wit[4]
        wx[5] = wit[5]
        wf_ok = 1

        comptime if EPA_DBG:
            return (
                -sqrt(efd(ws, wrow, face)) + ccd_margin,
                Scalar[DTYPE](nverts),
                Scalar[DTYPE](nfaces),
                Scalar[DTYPE](face),
                Scalar[DTYPE](i0),
                Scalar[DTYPE](i1),
                Scalar[DTYPE](i2),
            )

        # `con[i].dist = margin + dist` with `dist = -sqrt(face->dist2)`.
        var pen = -sqrt(efd(ws, wrow, face))
        # the normal is the face's (MuJoCo 4.2, `1392a6ad4`; see `epa_witness`)
        var nx = Scalar[DTYPE](0)
        var ny = Scalar[DTYPE](0)
        var nz = Scalar[DTYPE](1)
        if pen < Scalar[DTYPE](0):
            nx = efv(ws, wrow, face, 0) / -pen
            ny = efv(ws, wrow, face, 1) / -pen
            nz = efv(ws, wrow, face, 2) / -pen
        return (
            pen + ccd_margin,
            (wit[0] + wit[3]) * Scalar[DTYPE](0.5),
            (wit[1] + wit[4]) * Scalar[DTYPE](0.5),
            (wit[2] + wit[5]) * Scalar[DTYPE](0.5),
            nx,
            ny,
            nz,
        )

    # ⚠⚠ NO POLYTOPE, NO CONTACT — AND THAT IS THE REFERENCE'S ANSWER, NOT A
    # GIVE-UP. `mjc_ccd` leaves `status->dist` at the 0 it wrote before
    # building the seed, and `mjc_penetration` records a contact only when
    # `mjc_ccd` returns something NEGATIVE. Returning `1e30` is how this
    # function's callers spell the same thing: every one of them admits a
    # contact on `dist < margin`.
    wf_ok = 0
    return (
        Scalar[DTYPE](1e30),
        Scalar[DTYPE](0),
        Scalar[DTYPE](0),
        Scalar[DTYPE](0),
        Scalar[DTYPE](0),
        Scalar[DTYPE](0),
        Scalar[DTYPE](1),
    )


@always_inline
def gjk_epa[
    DTYPE: DType,
    L_MESH_VERTS: TensorLayout,
    L_MESH_VERT_EDGEADR: TensorLayout,
    L_MESH_EDGES: TensorLayout,
    L_WS: TensorLayout,
    NPRISM: Int = 1,
](
    type1: Int,
    p1x: Scalar[DTYPE], p1y: Scalar[DTYPE], p1z: Scalar[DTYPE],
    q1x: Scalar[DTYPE], q1y: Scalar[DTYPE], q1z: Scalar[DTYPE],
    q1w: Scalar[DTYPE],
    r1: Scalar[DTYPE], hl1: Scalar[DTYPE],
    hx1: Scalar[DTYPE], hy1: Scalar[DTYPE], hz1: Scalar[DTYPE],
    mesh_verts: TileTensor[DTYPE, L_MESH_VERTS, MutAnyOrigin],
    mesh_vert_edgeadr: TileTensor[DTYPE, L_MESH_VERT_EDGEADR, MutAnyOrigin],
    mesh_edges: TileTensor[DTYPE, L_MESH_EDGES, MutAnyOrigin],
    va1: Int, mnv1: Int,
    type2: Int,
    p2x: Scalar[DTYPE], p2y: Scalar[DTYPE], p2z: Scalar[DTYPE],
    q2x: Scalar[DTYPE], q2y: Scalar[DTYPE], q2z: Scalar[DTYPE],
    q2w: Scalar[DTYPE],
    r2: Scalar[DTYPE], hl2: Scalar[DTYPE],
    hx2: Scalar[DTYPE], hy2: Scalar[DTYPE], hz2: Scalar[DTYPE],
    va2: Int, mnv2: Int,
    ws: TileTensor[DTYPE, L_WS, MutAnyOrigin],
    wrow: Int,
    ccd_tol: Scalar[DTYPE] = Scalar[DTYPE](MJ_CCD_TOLERANCE),
    ccd_iter: Int = MJ_CCD_ITERATIONS,
    ccd_margin: Scalar[DTYPE] = Scalar[DTYPE](0),
    prism: Array[Scalar[DTYPE], NPRISM] = Array[
        Scalar[DTYPE], NPRISM
    ](fill=Scalar[DTYPE](0)),
    # Forwarded to `gjk_epa_witness`. A caller whose ONLY use of the result
    # is the `dist < margin` contact test passes its margin here; the GJK then
    # stops as soon as a lower bound proves the pair at least that far apart
    # (MuJoCo's `dist_cutoff = 0` on its margin-inflated shapes,
    # engine_collision_convex.c:104). -1 keeps the full distance. After `prism`, which
    # `hfield_convex` passes positionally.
    dist_cutoff: Scalar[DTYPE] = Scalar[DTYPE](-1),
    # ⚠ AUD-32: `inflate1=False` leaves object 1 UNINFLATED while object 2
    # still grows by `ccd_margin/2` — MuJoCo's heightfield collider sets
    # `obj2.margin = margin` and leaves the prism's at 0
    # (engine_collision_convex.c:1246). Everything else (tolerances, the
    # `+ ccd_margin` add-back) is unchanged; the hfield caller subtracts it.
    inflate1: Bool = True,
) -> Tuple[
    Scalar[DTYPE],
    Scalar[DTYPE],
    Scalar[DTYPE],
    Scalar[DTYPE],
    Scalar[DTYPE],
    Scalar[DTYPE],
    Scalar[DTYPE],
]:
    """`gjk_epa_witness` for callers that only want `(dist, pos, normal)`.

    Kept as a separate entry point rather than making the witness arguments
    optional so that the sixteen existing call sites — two narrow phases, the
    perturbation loop and ten tests — are untouched by the native
    multi-contact work. The scratch arrays are dead stores everywhere the
    result is discarded.
    """
    var wf1 = Array[Scalar[DTYPE], 9](fill=Scalar[DTYPE](0))
    var wf2 = Array[Scalar[DTYPE], 9](fill=Scalar[DTYPE](0))
    var wx = Array[Scalar[DTYPE], 6](fill=Scalar[DTYPE](0))
    var wf_ok = 0
    var wfi = Array[Int, 6](fill=-1)
    return gjk_epa_witness[DTYPE, NPRISM=NPRISM](
        type1,
        p1x, p1y, p1z, q1x, q1y, q1z, q1w,
        r1, hl1, hx1, hy1, hz1,
        mesh_verts, mesh_vert_edgeadr, mesh_edges, va1, mnv1,
        type2,
        p2x, p2y, p2z, q2x, q2y, q2z, q2w,
        r2, hl2, hx2, hy2, hz2,
        va2, mnv2,
        wf1, wf2, wx, wf_ok, wfi,
        ws, wrow,
        ccd_tol, ccd_iter, ccd_margin,
        dist_cutoff,
        prism,
        inflate1=inflate1,
    )
