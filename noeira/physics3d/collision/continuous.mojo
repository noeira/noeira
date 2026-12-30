"""Speculative contacts — MuJoCo 4.0's `<option><flag speculative="enable"/>`.

`engine_collision_continuous.c:1350-1872`: a geom that travels farther in one
step than it is thick can be on one side of an obstacle at this step and on
the other at the next, with no overlap at either. For such a pair the
reference sweeps the two geoms along their pre-step velocities, finds the
fraction `t` of the step at which they meet (directed conservative
advancement, one GJK distance query per sub-step), and makes a contact NOW
whose distance is chosen so that the solver removes `1 - t` of the closing
speed this step.

THE HOST ONLY. Everything here is plain structs and per-call arrays; none of
it is called from a collision kernel. MuJoCo Warp and MJX do not have the
flag either.

WHAT IS THE REFERENCE'S AND WHAT IS OURS:

- `gjk_distance` is `mjc_gjk` — `gjk()` in its distance mode, WARM-STARTED
  from the caller's two points and with no EPA. `gjk.mojo` has the same loop
  inside `_gjk_epa_witness_run`, cold-started from the two centres and
  fused with EPA for the kernels' sake; this one is the loop alone, on the
  same support, subdistance and projection routines.
  `tests/physics3d/test_speculative_pair_vs_mujoco.mojo` holds the two
  against each other on separated pairs (cold start, same distance).
- A geom's motion over the step comes from `d.xvel` / `d.xangvel` (the body's
  CoM velocity and angular velocity), where the reference sums
  `cdof * qvel` over the body's ancestors. Same vector, another route.
- Poses are quaternions here and matrices there: `advance_pose` composes
  the step's rotation as a quaternion product.
"""

from std.math import sqrt, abs, sin, cos
from layout import TileTensor, TensorLayout

from .gjk import _minkowski_support, _support, MJ_MINVAL
from .gjk_support import _subdistance, _project_origin_line
from .epa import sv, set_sv, project_origin_plane
from .ccd_workspace import CCD_WS_SPX, SPX_STRIDE
from .native_multicontact import native_multicontact_contacts, SPEC_OUT
from ..fields import DimsLike
from ..constants import (
    GEOM_PLANE,
    GEOM_SPHERE,
    GEOM_CAPSULE,
    GEOM_BOX,
    GEOM_CYLINDER,
    GEOM_MESH,
    GEOM_ELLIPSOID,
)
from ..kinematics.quat_math import quat_rotate, quat_rotate_inverse, quat_mul
from ..gpu.constants import BODY_IDX_WELDID

comptime SPEC_NO_DIST: Float64 = 1e30
"""`mjMAX_LIMIT` for our purposes: what a distance query returns when the
cutoff proved the pair farther than anything the caller asks about."""
comptime SPEC_MAX_STEPS: Int = 16
comptime SPEC_MAXIMP: Float64 = 0.9999
comptime SPEC_MINIMP: Float64 = 0.0001


@fieldwise_init
struct CcdGeom[DTYPE: DType](Copyable, ImplicitlyCopyable, Movable):
    """One geom as the convex routines take it — `mjCCDObj`, flat.

    `warm` is the object's `vertindex` / `meshindex`: the last support
    vertex (a box's corner code, a mesh's hill-climb seed). It lives as long
    as the object, across every distance query of one advancement, as the
    reference's does.
    """

    var gtype: Int
    var px: Scalar[Self.DTYPE]
    var py: Scalar[Self.DTYPE]
    var pz: Scalar[Self.DTYPE]
    var qx: Scalar[Self.DTYPE]
    var qy: Scalar[Self.DTYPE]
    var qz: Scalar[Self.DTYPE]
    var qw: Scalar[Self.DTYPE]
    var r: Scalar[Self.DTYPE]
    var hl: Scalar[Self.DTYPE]
    var hx: Scalar[Self.DTYPE]
    var hy: Scalar[Self.DTYPE]
    var hz: Scalar[Self.DTYPE]
    var va: Int
    var mnv: Int
    var pa: Int
    """A mesh's first polygon and its number of polygons (the manifold)."""
    var pn: Int
    var warm: Int

    def core_radius(self) -> Scalar[Self.DTYPE]:
        """A sphere is a point and a capsule a segment to GJK; this is what
        is put back afterwards."""
        if self.gtype == GEOM_SPHERE or self.gtype == GEOM_CAPSULE:
            return self.r
        return Scalar[Self.DTYPE](0)

    def shrunk(self) -> Bool:
        return self.gtype == GEOM_SPHERE or self.gtype == GEOM_CAPSULE


def geom_supported(gtype: Int) -> Bool:
    """`mjc_GeomSupported`."""
    return (
        gtype == GEOM_PLANE or gtype == GEOM_SPHERE or gtype == GEOM_CAPSULE
        or gtype == GEOM_ELLIPSOID or gtype == GEOM_CYLINDER
        or gtype == GEOM_BOX or gtype == GEOM_MESH
    )


def geom_min_size[DTYPE: DType](
    gtype: Int,
    r: Scalar[DTYPE],
    hl: Scalar[DTYPE],
    hx: Scalar[DTYPE],
    hy: Scalar[DTYPE],
    hz: Scalar[DTYPE],
) -> Scalar[DTYPE]:
    """`geomMinSize`: the smallest half-extent of the geom's local AABB
    (`mjModel.geom_aabb`, which this engine does not store).

    ⚠ A MESH'S IS NOT ITS `geom_size`. The record's `hx, hy, hz` are the
    origin-centred box that holds the hull; MuJoCo's AABB is centred on the
    hull, so its half-extents are no larger and can be smaller. The value
    returned for a mesh is therefore an UPPER bound on the reference's: a
    mesh is called fast later than the reference calls it.
    """
    if gtype == GEOM_SPHERE:
        return r
    if gtype == GEOM_CAPSULE:
        return r
    if gtype == GEOM_CYLINDER:
        return r if r < hl else hl
    var m = hx if hx < hy else hy
    return m if m < hz else hz


def geom_step_motion[
    DTYPE: DType, L_BODIES: TensorLayout, L_B3: TensorLayout
](
    env: Int,
    body: Int,
    gtype: Int,
    rbound: Scalar[DTYPE],
    gpx: Scalar[DTYPE],
    gpy: Scalar[DTYPE],
    gpz: Scalar[DTYPE],
    h: Scalar[DTYPE],
    bodies: TileTensor[DTYPE, L_BODIES, MutAnyOrigin],
    xvel: TileTensor[DTYPE, L_B3, MutAnyOrigin],
    xangvel: TileTensor[DTYPE, L_B3, MutAnyOrigin],
    xipos: TileTensor[DTYPE, L_B3, MutAnyOrigin],
    mut dx: Array[Scalar[DTYPE], 3],
    mut dw: Array[Scalar[DTYPE], 3],
) -> Scalar[DTYPE]:
    """`mjc_geomStepMotion`: the geom centre's displacement `dx` and its
    rotation vector `dw` over a step `h` at the pre-step velocity, and the
    bound `|dx| + |dw| * rbound` on the travel of any of its points. All
    zero for a geom welded to the world. A sphere's `dw` is zero: turning it
    moves none of its surface.

    The velocity is read from `xvel` (at the body's CoM `xipos`) and
    `xangvel`, which every integrator fills before it collides.
    """
    comptime S = Scalar[DTYPE]
    for c in range(3):
        dx[c] = S(0)
        dw[c] = S(0)
    if body <= 0:
        return S(0)
    if Int(rebind[S](bodies[body, BODY_IDX_WELDID])) == 0:
        return S(0)
    var wx = rebind[S](xangvel[env, body * 3 + 0])
    var wy = rebind[S](xangvel[env, body * 3 + 1])
    var wz = rebind[S](xangvel[env, body * 3 + 2])
    var rx = gpx - rebind[S](xipos[env, body * 3 + 0])
    var ry = gpy - rebind[S](xipos[env, body * 3 + 1])
    var rz = gpz - rebind[S](xipos[env, body * 3 + 2])
    dx[0] = h * (rebind[S](xvel[env, body * 3 + 0]) + wy * rz - wz * ry)
    dx[1] = h * (rebind[S](xvel[env, body * 3 + 1]) + wz * rx - wx * rz)
    dx[2] = h * (rebind[S](xvel[env, body * 3 + 2]) + wx * ry - wy * rx)
    if gtype != GEOM_SPHERE:
        dw[0] = h * wx
        dw[1] = h * wy
        dw[2] = h * wz
    return sqrt(dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2]) + sqrt(
        dw[0] * dw[0] + dw[1] * dw[1] + dw[2] * dw[2]
    ) * rbound


def _discrete[DTYPE: DType](g: CcdGeom[DTYPE]) -> Bool:
    """`discreteGeom` with no margin: a point, a segment, a box, a mesh."""
    return g.shrunk() or g.gtype == GEOM_BOX or g.gtype == GEOM_MESH


def gjk_distance[
    DTYPE: DType,
    L_MESH_VERTS: TensorLayout,
    L_MESH_VERT_EDGEADR: TensorLayout,
    L_MESH_EDGES: TensorLayout,
    L_WS: TensorLayout,
](
    mut g1: CcdGeom[DTYPE],
    mut g2: CcdGeom[DTYPE],
    mut x1: Array[Scalar[DTYPE], 3],
    mut x2: Array[Scalar[DTYPE], 3],
    cutoff: Scalar[DTYPE],
    tol: Scalar[DTYPE],
    kmax: Int,
    mesh_verts: TileTensor[DTYPE, L_MESH_VERTS, MutAnyOrigin],
    mesh_vert_edgeadr: TileTensor[DTYPE, L_MESH_VERT_EDGEADR, MutAnyOrigin],
    mesh_edges: TileTensor[DTYPE, L_MESH_EDGES, MutAnyOrigin],
    ws: TileTensor[DTYPE, L_WS, MutAnyOrigin],
    wrow: Int,
    mut nsupp: Int,
) -> Scalar[DTYPE]:
    """`mjc_gjk` (`engine_collision_gjk.c:2934`, over `gjk()` at :215).

    `x1`, `x2` come in as the starting points (their difference is the first
    search direction) and go out as the witnesses on the two CORES (a
    sphere's centre, a capsule's axis). The final simplex stays in the
    workspace row at `CCD_WS_SPX`: `nsupp` vertices, each with its support
    point on geom 1 (components 3..5), on geom 2 (6..8) and their vertex
    indices (9, 10) — the reference's `suppvert` / `suppind`.

    Returns the distance between the cores, 0 when they overlap (a
    tetrahedron around the origin), `SPEC_NO_DIST` when a support plane
    proved them farther apart than `cutoff`; `x1`, `x2` are then untouched
    and `nsupp` is 0.
    """
    comptime SPX = CCD_WS_SPX
    comptime S = Scalar[DTYPE]
    nsupp = 0
    for c in range(4 * SPX_STRIDE):
        ws[wrow, SPX + c] = S(0)
    var discrete = _discrete[DTYPE](g1) and _discrete[DTYPE](g2)
    var epsilon = S(0) if discrete else S(0.5) * tol * tol
    var sh1 = g1.shrunk()
    var sh2 = g2.shrunk()
    var prism = Array[S, 1](fill=S(0))

    var xk0 = x1[0] - x2[0]
    var xk1 = x1[1] - x2[1]
    var xk2 = x1[2] - x2[2]
    var xnorm = sqrt(xk0 * xk0 + xk1 * xk1 + xk2 * xk2)
    if xnorm < S(MJ_MINVAL):
        xk0 = S(1)
        xk1 = S(0)
        xk2 = S(0)
        xnorm = S(1)

    var n = 0
    var separated = False
    var lam = Array[S, 4](fill=S(0))
    lam[0] = S(1)
    for k in range(kmax):
        var inv = S(1) / xnorm
        var sn = _minkowski_support[DTYPE](
            g1.gtype, g1.px, g1.py, g1.pz, g1.qx, g1.qy, g1.qz, g1.qw,
            g1.r, g1.hl, g1.hx, g1.hy, g1.hz,
            mesh_verts, mesh_vert_edgeadr, mesh_edges, g1.va, g1.mnv,
            g2.gtype, g2.px, g2.py, g2.pz, g2.qx, g2.qy, g2.qz, g2.qw,
            g2.r, g2.hl, g2.hx, g2.hy, g2.hz, g2.va, g2.mnv,
            -xk0 * inv, -xk1 * inv, -xk2 * inv,
            g1.warm, g2.warm, prism, S(0), sh1, sh2,
        )
        set_sv(ws, wrow, SPX, n, 0, sn[0])
        set_sv(ws, wrow, SPX, n, 1, sn[1])
        set_sv(ws, wrow, SPX, n, 2, sn[2])
        set_sv(ws, wrow, SPX, n, 3, sn[3])
        set_sv(ws, wrow, SPX, n, 4, sn[4])
        set_sv(ws, wrow, SPX, n, 5, sn[5])
        set_sv(ws, wrow, SPX, n, 6, sn[6])
        set_sv(ws, wrow, SPX, n, 7, sn[7])
        set_sv(ws, wrow, SPX, n, 8, sn[8])
        set_sv(ws, wrow, SPX, n, 9, S(g1.warm))
        set_sv(ws, wrow, SPX, n, 10, S(g2.warm))

        # the lower bound on the distance is `lower / x_norm`
        var lower = xk0 * sn[0] + xk1 * sn[1] + xk2 * sn[2]
        if lower > S(0):
            separated = True
            if lower >= cutoff * xnorm:
                return S(SPEC_NO_DIST)

        # the Frank-Wolfe duality gap, from the second iteration on
        if k > 0:
            if (
                xk0 * (xk0 - sn[0]) + xk1 * (xk1 - sn[1])
                + xk2 * (xk2 - sn[2])
            ) < epsilon:
                break

        lam = _subdistance[DTYPE](ws, wrow, SPX, n + 1)
        var keep = 0
        for i in range(4):
            if lam[i] == S(0):
                continue
            if keep != i:
                for c in range(SPX_STRIDE):
                    set_sv(ws, wrow, SPX, keep, c, sv(ws, wrow, SPX, i, c))
                lam[keep] = lam[i]
            keep += 1
        if keep < 1:
            return S(SPEC_NO_DIST)
        n = keep
        if n == 4:
            if not separated:
                xnorm = S(0)
            break

        var nx0 = S(0)
        var nx1 = S(0)
        var nx2 = S(0)
        var fallback = True
        if n == 3:
            var pp = project_origin_plane[DTYPE](
                sv(ws, wrow, SPX, 0, 0), sv(ws, wrow, SPX, 0, 1),
                sv(ws, wrow, SPX, 0, 2), sv(ws, wrow, SPX, 1, 0),
                sv(ws, wrow, SPX, 1, 1), sv(ws, wrow, SPX, 1, 2),
                sv(ws, wrow, SPX, 2, 0), sv(ws, wrow, SPX, 2, 1),
                sv(ws, wrow, SPX, 2, 2),
            )
            if pp[0] != S(0):
                nx0 = pp[1]
                nx1 = pp[2]
                nx2 = pp[3]
                fallback = False
        elif n == 2:
            var pl = _project_origin_line[DTYPE](
                sv(ws, wrow, SPX, 0, 0), sv(ws, wrow, SPX, 0, 1),
                sv(ws, wrow, SPX, 0, 2), sv(ws, wrow, SPX, 1, 0),
                sv(ws, wrow, SPX, 1, 1), sv(ws, wrow, SPX, 1, 2),
            )
            if pl[0] != S(0):
                nx0 = pl[1]
                nx1 = pl[2]
                nx2 = pl[3]
                fallback = False
        if fallback:
            for i in range(n):
                nx0 += lam[i] * sv(ws, wrow, SPX, i, 0)
                nx1 += lam[i] * sv(ws, wrow, SPX, i, 1)
                nx2 += lam[i] * sv(ws, wrow, SPX, i, 2)

        var nnorm = sqrt(nx0 * nx0 + nx1 * nx1 + nx2 * nx2)
        # `min_norm` is `mjMINVAL` in a distance query, whatever `n`
        var stop = nnorm < S(MJ_MINVAL) or (
            k > 0 and abs(nnorm - xnorm) < S(MJ_MINVAL)
        )
        xk0 = nx0
        xk1 = nx1
        xk2 = nx2
        xnorm = nnorm
        if stop:
            break

    if n > 0:
        for c in range(3):
            var a = S(0)
            var b = S(0)
            for i in range(n):
                a += lam[i] * sv(ws, wrow, SPX, i, 3 + c)
                b += lam[i] * sv(ws, wrow, SPX, i, 6 + c)
            x1[c] = a
            x2[c] = b

    # "GJK exited early; do a final separation check" — its answer is not
    # read here, but the support call moves both objects' `vertindex`, which
    # the next query of the same advancement starts from.
    if not separated and n < 4 and xnorm >= S(MJ_MINVAL):
        var inv = S(1) / xnorm
        _ = _minkowski_support[DTYPE](
            g1.gtype, g1.px, g1.py, g1.pz, g1.qx, g1.qy, g1.qz, g1.qw,
            g1.r, g1.hl, g1.hx, g1.hy, g1.hz,
            mesh_verts, mesh_vert_edgeadr, mesh_edges, g1.va, g1.mnv,
            g2.gtype, g2.px, g2.py, g2.pz, g2.qx, g2.qy, g2.qz, g2.qw,
            g2.r, g2.hl, g2.hx, g2.hy, g2.hz, g2.va, g2.mnv,
            -xk0 * inv, -xk1 * inv, -xk2 * inv,
            g1.warm, g2.warm, prism, S(0), sh1, sh2,
        )
    nsupp = n
    return xnorm


def eval_pair_dist[
    DTYPE: DType,
    L_MESH_VERTS: TensorLayout,
    L_MESH_VERT_EDGEADR: TensorLayout,
    L_MESH_EDGES: TensorLayout,
    L_WS: TensorLayout,
](
    mut g1: CcdGeom[DTYPE],
    mut g2: CcdGeom[DTYPE],
    distmax: Scalar[DTYPE],
    mut x1: Array[Scalar[DTYPE], 3],
    mut x2: Array[Scalar[DTYPE], 3],
    mut nrm: Array[Scalar[DTYPE], 3],
    tol: Scalar[DTYPE],
    kmax: Int,
    mesh_verts: TileTensor[DTYPE, L_MESH_VERTS, MutAnyOrigin],
    mesh_vert_edgeadr: TileTensor[DTYPE, L_MESH_VERT_EDGEADR, MutAnyOrigin],
    mesh_edges: TileTensor[DTYPE, L_MESH_EDGES, MutAnyOrigin],
    ws: TileTensor[DTYPE, L_WS, MutAnyOrigin],
    wrow: Int,
    mut nsupp: Int,
) -> Scalar[DTYPE]:
    """`evalGeomPairDist`: the distance between the two SURFACES at the
    geoms' current poses, the witnesses on them, and the unit normal from
    geom 1 to geom 2. `x1`, `x2` seed the query (the previous witnesses)."""
    comptime S = Scalar[DTYPE]
    var r1 = g1.core_radius()
    var r2 = g2.core_radius()

    # A plane is not a convex body GJK can take: one support call on the
    # other geom, along the plane's inward normal.
    var p1 = g1.gtype == GEOM_PLANE
    var p2 = g2.gtype == GEOM_PLANE
    if p1 != p2:
        var pl = g1 if p1 else g2
        var n = quat_rotate[DTYPE](pl.qx, pl.qy, pl.qz, pl.qw, S(0), S(0), S(1))
        var prism = Array[S, 1](fill=S(0))
        var s: Array[S, 3]
        var r: S
        if p1:
            s = _support[DTYPE](
                g2.gtype, g2.px, g2.py, g2.pz, g2.qx, g2.qy, g2.qz, g2.qw,
                g2.r, g2.hl, g2.hx, g2.hy, g2.hz,
                mesh_verts, mesh_vert_edgeadr, mesh_edges, g2.va, g2.mnv,
                -n[0], -n[1], -n[2], g2.warm, prism, g2.shrunk(),
            )
            r = r2
        else:
            s = _support[DTYPE](
                g1.gtype, g1.px, g1.py, g1.pz, g1.qx, g1.qy, g1.qz, g1.qw,
                g1.r, g1.hl, g1.hx, g1.hy, g1.hz,
                mesh_verts, mesh_vert_edgeadr, mesh_edges, g1.va, g1.mnv,
                -n[0], -n[1], -n[2], g1.warm, prism, g1.shrunk(),
            )
            r = r1
        # the other geom's one support vertex, as `suppvert` / `suppind`
        for c in range(4 * SPX_STRIDE):
            ws[wrow, CCD_WS_SPX + c] = S(0)
        var base = 6 if p1 else 3
        set_sv(ws, wrow, CCD_WS_SPX, 0, base + 0, s[0])
        set_sv(ws, wrow, CCD_WS_SPX, 0, base + 1, s[1])
        set_sv(ws, wrow, CCD_WS_SPX, 0, base + 2, s[2])
        set_sv(ws, wrow, CCD_WS_SPX, 0, 9, S(g1.warm))
        set_sv(ws, wrow, CCD_WS_SPX, 0, 10, S(g2.warm))
        nsupp = 1
        var xo0 = s[0] - r * n[0]
        var xo1 = s[1] - r * n[1]
        var xo2 = s[2] - r * n[2]
        var dist = (
            n[0] * xo0 + n[1] * xo1 + n[2] * xo2
            - (n[0] * pl.px + n[1] * pl.py + n[2] * pl.pz)
        )
        var sgn = S(1) if p1 else S(-1)
        nrm[0] = sgn * n[0]
        nrm[1] = sgn * n[1]
        nrm[2] = sgn * n[2]
        if p1:
            x2[0] = xo0; x2[1] = xo1; x2[2] = xo2
            x1[0] = xo0 - dist * n[0]
            x1[1] = xo1 - dist * n[1]
            x1[2] = xo2 - dist * n[2]
        else:
            x1[0] = xo0; x1[1] = xo1; x1[2] = xo2
            x2[0] = xo0 - dist * n[0]
            x2[1] = xo1 - dist * n[1]
            x2[2] = xo2 - dist * n[2]
        return dist

    nrm[0] = S(0)
    nrm[1] = S(0)
    nrm[2] = S(1)
    var cutoff = distmax + r1 + r2
    var dist = gjk_distance[DTYPE](
        g1, g2, x1, x2, cutoff, tol, kmax,
        mesh_verts, mesh_vert_edgeadr, mesh_edges, ws, wrow, nsupp,
    )
    if dist <= cutoff:
        var d0 = x2[0] - x1[0]
        var d1 = x2[1] - x1[1]
        var d2 = x2[2] - x1[2]
        var ln = sqrt(d0 * d0 + d1 * d1 + d2 * d2)
        # `mju_normalize3` leaves a vector shorter than `mjMINVAL` at (1,0,0)
        # and returns 0: the normal then stays (0, 0, 1)
        if ln >= S(MJ_MINVAL):
            nrm[0] = d0 / ln
            nrm[1] = d1 / ln
            nrm[2] = d2 / ln
        for c in range(3):
            x1[c] = x1[c] + r1 * nrm[c]
            x2[c] = x2[c] - r2 * nrm[c]
    return dist - (r1 + r2)


def advance_pose[DTYPE: DType](
    mut g: CcdGeom[DTYPE],
    dx: Array[Scalar[DTYPE], 3],
    dw: Array[Scalar[DTYPE], 3],
    step: Scalar[DTYPE],
) where DTYPE.is_floating_point():
    """`advanceGeomPose`: the pose moved by `step` of the step's motion."""
    comptime S = Scalar[DTYPE]
    g.px = g.px + dx[0] * step
    g.py = g.py + dx[1] * step
    g.pz = g.pz + dx[2] * step
    var wn = sqrt(dw[0] * dw[0] + dw[1] * dw[1] + dw[2] * dw[2])
    if wn * step < S(MJ_MINVAL):
        return
    var half = S(0.5) * wn * step
    var sh = sin(half) / wn
    var q = quat_mul[DTYPE](
        dw[0] * sh, dw[1] * sh, dw[2] * sh, cos(half),
        g.qx, g.qy, g.qz, g.qw,
    )
    g.qx = q[0]
    g.qy = q[1]
    g.qz = q[2]
    g.qw = q[3]


def pullback_point[DTYPE: DType](
    x: Array[Scalar[DTYPE], 12],
    i: Int,
    gt: CcdGeom[DTYPE],
    g0: CcdGeom[DTYPE],
) -> Array[Scalar[DTYPE], 3]:
    """`pullbackGeomPoint`: point `i` of `x`, attached to the geom at its
    advanced pose `gt`, where it is at the geom's pose `g0` of this step."""
    var l = quat_rotate_inverse[DTYPE](
        gt.qx, gt.qy, gt.qz, gt.qw,
        x[3 * i] - gt.px, x[3 * i + 1] - gt.py, x[3 * i + 2] - gt.pz,
    )
    var w = quat_rotate[DTYPE](g0.qx, g0.qy, g0.qz, g0.qw, l[0], l[1], l[2])
    var out = Array[Scalar[DTYPE], 3](fill=Scalar[DTYPE](0))
    out[0] = w[0] + g0.px
    out[1] = w[1] + g0.py
    out[2] = w[2] + g0.pz
    return out^


def speculative_dist[DTYPE: DType](
    margin: Scalar[DTYPE],
    t: Scalar[DTYPE],
    closing_dist: Scalar[DTYPE],
    solref0_in: Scalar[DTYPE],
    solref1_in: Scalar[DTYPE],
    solimp1: Scalar[DTYPE],
    solimp2: Scalar[DTYPE],
    dt: Scalar[DTYPE],
    metric: Bool,
    refsafe: Bool,
) -> Scalar[DTYPE]:
    """`contactDist`: the distance a speculative contact is given so that
    the solver's reference acceleration removes `1 - t` of the closing speed
    this step. `metric` is the `discrete` integrator (`mj_isMetric`)."""
    comptime S = Scalar[DTYPE]
    var solref0 = solref0_in
    var solref1 = solref1_in
    # a mixed-sign `solref` is the default one (`mj_defaultSolRefImp`)
    if (solref0 > S(0)) != (solref1 > S(0)):
        solref0 = S(0.02)
        solref1 = S(1)
    var imp = solimp1
    if imp < S(SPEC_MINIMP):
        imp = S(SPEC_MINIMP)
    if imp > S(SPEC_MAXIMP):
        imp = S(SPEC_MAXIMP)
    var delta = solimp2 if solimp2 > S(1e-4) else S(1e-4)
    if dt > S(0):
        var k0: S
        var b0: S
        if solref0 > S(0):
            var tau = solref0 if solref0 > S(MJ_MINVAL) else S(MJ_MINVAL)
            if refsafe and not metric:
                tau = solref0 if solref0 > S(2) * dt else S(2) * dt
            var dr = solref1 if solref1 > S(MJ_MINVAL) else S(MJ_MINVAL)
            var den = tau * tau * dr * dr
            if den < S(MJ_MINVAL):
                den = S(MJ_MINVAL)
            k0 = dt * dt / den
            b0 = S(2) * dt / tau
        else:
            k0 = -solref0 * dt * dt
            b0 = -solref1 * dt
        if metric:
            if refsafe and solref0 > S(0) and k0 > imp:
                var excess = k0 / imp
                var den = imp * (S(1) - S(SPEC_MAXIMP))
                if den < S(MJ_MINVAL):
                    den = S(MJ_MINVAL)
                var fmax = S(SPEC_MAXIMP) * (S(1) - imp) / den
                k0 = imp
                var cap = fmax - S(2)
                if cap < S(0):
                    cap = S(0)
                cap = imp * cap
                var bs = b0 / sqrt(excess)
                b0 = bs if bs < cap else cap
            if k0 > S(MJ_MINVAL):
                delta = (S(1) - t - t * (b0 + k0)) / k0 * closing_dist
        elif k0 > S(MJ_MINVAL):
            delta = (S(1) - t - b0) / k0 * closing_dist
    return margin - delta


struct SpecHit[DTYPE: DType](Copyable, Movable):
    """What one advancement found: `n` witness pairs at the impact poses."""

    var n: Int
    var t: Scalar[Self.DTYPE]
    var dist: Scalar[Self.DTYPE]
    """The surfaces' distance at the impact poses."""
    var closing: Scalar[Self.DTYPE]
    var nrm: Array[Scalar[Self.DTYPE], 3]
    var x1: Array[Scalar[Self.DTYPE], 12]
    var x2: Array[Scalar[Self.DTYPE], 12]
    var g1: CcdGeom[Self.DTYPE]
    var g2: CcdGeom[Self.DTYPE]
    var nsupp: Int

    def __init__(out self, g1: CcdGeom[Self.DTYPE], g2: CcdGeom[Self.DTYPE]):
        self.n = 0
        self.t = Scalar[Self.DTYPE](0)
        self.dist = Scalar[Self.DTYPE](0)
        self.closing = Scalar[Self.DTYPE](0)
        self.nrm = Array[Scalar[Self.DTYPE], 3](fill=Scalar[Self.DTYPE](0))
        self.x1 = Array[Scalar[Self.DTYPE], 12](fill=Scalar[Self.DTYPE](0))
        self.x2 = Array[Scalar[Self.DTYPE], 12](fill=Scalar[Self.DTYPE](0))
        self.g1 = g1
        self.g2 = g2
        self.nsupp = 0


def advance_geom_pair[
    DTYPE: DType,
    L_MESH_VERTS: TensorLayout,
    L_MESH_VERT_EDGEADR: TensorLayout,
    L_MESH_EDGES: TensorLayout,
    L_WS: TensorLayout,
](
    g1_0: CcdGeom[DTYPE],
    g2_0: CcdGeom[DTYPE],
    dx1: Array[Scalar[DTYPE], 3],
    dw1: Array[Scalar[DTYPE], 3],
    s1: Scalar[DTYPE],
    dx2: Array[Scalar[DTYPE], 3],
    dw2: Array[Scalar[DTYPE], 3],
    s2: Scalar[DTYPE],
    margin: Scalar[DTYPE],
    tol: Scalar[DTYPE],
    kmax: Int,
    mesh_verts: TileTensor[DTYPE, L_MESH_VERTS, MutAnyOrigin],
    mesh_vert_edgeadr: TileTensor[DTYPE, L_MESH_VERT_EDGEADR, MutAnyOrigin],
    mesh_edges: TileTensor[DTYPE, L_MESH_EDGES, MutAnyOrigin],
    ws: TileTensor[DTYPE, L_WS, MutAnyOrigin],
    wrow: Int,
) -> SpecHit[DTYPE] where DTYPE.is_floating_point():
    """`mjc_advanceGeomPair` up to its ONE witness pair: the directed
    conservative advancement. `hit.n` is 1 on an impact inside the step and
    0 otherwise; the manifold, the pull-back, the occlusion rays and the
    effective distance are the caller's.

    `dx_i`, `dw_i`, `s_i` are the geom's `mjc_geomStepMotion`: its centre's
    displacement and its rotation vector over the step, and the bound
    `|dx| + |dw| * rbound` on how far any of its points travels.
    """
    comptime S = Scalar[DTYPE]
    var hit = SpecHit[DTYPE](g1_0, g2_0)
    if (
        not geom_supported(g1_0.gtype) or not geom_supported(g2_0.gtype)
        or (g1_0.gtype == GEOM_PLANE and g2_0.gtype == GEOM_PLANE)
    ):
        return hit^
    var sweep = s1 + s2
    if sweep < S(MJ_MINVAL):
        return hit^

    var dxr0 = dx1[0] - dx2[0]
    var dxr1 = dx1[1] - dx2[1]
    var dxr2 = dx1[2] - dx2[2]
    var rot_sweep = (
        s1 - sqrt(dx1[0] * dx1[0] + dx1[1] * dx1[1] + dx1[2] * dx1[2])
    ) + (s2 - sqrt(dx2[0] * dx2[0] + dx2[1] * dx2[1] + dx2[2] * dx2[2]))

    var r1 = hit.g1.core_radius()
    var r2 = hit.g2.core_radius()
    var distmax = sweep + margin

    var x1 = Array[S, 3](fill=S(0))
    var x2 = Array[S, 3](fill=S(0))
    x1[0] = hit.g1.px; x1[1] = hit.g1.py; x1[2] = hit.g1.pz
    x2[0] = hit.g2.px; x2[1] = hit.g2.py; x2[2] = hit.g2.pz
    var nrm = Array[S, 3](fill=S(0))
    var nsupp = 0
    var dist0 = eval_pair_dist[DTYPE](
        hit.g1, hit.g2, distmax, x1, x2, nrm, tol, kmax,
        mesh_verts, mesh_vert_edgeadr, mesh_edges, ws, wrow, nsupp,
    )
    # already in contact, or too far for this step
    if dist0 <= margin or dist0 - margin > sweep:
        return hit^

    # 2 % of the way short of the margin: GJK must still see them apart
    var target = S(0.02) * (dist0 - margin) + margin
    var rel_tol = S(0.5) * (target - margin)
    if rel_tol < tol:
        rel_tol = tol
    var t = S(0)
    var dist = dist0

    for _it in range(SPEC_MAX_STEPS):
        var clearance = dist - target
        if clearance <= rel_tol:
            break
        var dir_sweep = (
            nrm[0] * dxr0 + nrm[1] * dxr1 + nrm[2] * dxr2 + rot_sweep
        )
        if dir_sweep <= S(MJ_MINVAL):
            return hit^
        var step = clearance / dir_sweep
        t += step
        if t >= S(1):
            return hit^

        # the witnesses on the cores, carried in each geom's frame
        var l1 = quat_rotate_inverse[DTYPE](
            hit.g1.qx, hit.g1.qy, hit.g1.qz, hit.g1.qw,
            x1[0] - r1 * nrm[0] - hit.g1.px,
            x1[1] - r1 * nrm[1] - hit.g1.py,
            x1[2] - r1 * nrm[2] - hit.g1.pz,
        )
        var l2 = quat_rotate_inverse[DTYPE](
            hit.g2.qx, hit.g2.qy, hit.g2.qz, hit.g2.qw,
            x2[0] + r2 * nrm[0] - hit.g2.px,
            x2[1] + r2 * nrm[1] - hit.g2.py,
            x2[2] + r2 * nrm[2] - hit.g2.pz,
        )
        advance_pose[DTYPE](hit.g1, dx1, dw1, step)
        advance_pose[DTYPE](hit.g2, dx2, dw2, step)
        var w1 = quat_rotate[DTYPE](
            hit.g1.qx, hit.g1.qy, hit.g1.qz, hit.g1.qw, l1[0], l1[1], l1[2]
        )
        var w2 = quat_rotate[DTYPE](
            hit.g2.qx, hit.g2.qy, hit.g2.qz, hit.g2.qw, l2[0], l2[1], l2[2]
        )
        x1[0] = hit.g1.px + w1[0]
        x1[1] = hit.g1.py + w1[1]
        x1[2] = hit.g1.pz + w1[2]
        x2[0] = hit.g2.px + w2[0]
        x2[1] = hit.g2.py + w2[1]
        x2[2] = hit.g2.pz + w2[2]

        dist = eval_pair_dist[DTYPE](
            hit.g1, hit.g2, distmax, x1, x2, nrm, tol, kmax,
            mesh_verts, mesh_vert_edgeadr, mesh_edges, ws, wrow, nsupp,
        )
        # the rest of the step cannot reach the margin
        if dist - margin > (S(1) - t) * sweep:
            return hit^

    # the witnesses' own displacement over the whole step
    var a0 = x1[0] - hit.g1.px
    var a1 = x1[1] - hit.g1.py
    var a2 = x1[2] - hit.g1.pz
    var b0 = x2[0] - hit.g2.px
    var b1 = x2[1] - hit.g2.py
    var b2 = x2[2] - hit.g2.pz
    var dr0 = (dx1[0] + dw1[1] * a2 - dw1[2] * a1) - (
        dx2[0] + dw2[1] * b2 - dw2[2] * b1
    )
    var dr1 = (dx1[1] + dw1[2] * a0 - dw1[0] * a2) - (
        dx2[1] + dw2[2] * b0 - dw2[0] * b2
    )
    var dr2 = (dx1[2] + dw1[0] * a1 - dw1[1] * a0) - (
        dx2[2] + dw2[0] * b1 - dw2[1] * b0
    )
    var vn = nrm[0] * dr0 + nrm[1] * dr1 + nrm[2] * dr2
    var tden = t if t > S(MJ_MINVAL) else S(MJ_MINVAL)
    var closing = (dist0 - dist) / tden
    if vn > closing:
        closing = vn

    # the 16 steps ran out: finish along the normal (not conservative under
    # rotation, as the reference says of its own)
    if dist - target > rel_tol:
        if vn <= S(MJ_MINVAL) or dist - margin > (S(1) - t) * vn:
            return hit^
        t += (dist - target) / vn
    if closing <= S(0):
        return hit^

    hit.n = 1
    hit.t = t
    hit.dist = dist
    hit.closing = closing
    hit.nsupp = nsupp
    for c in range(3):
        hit.nrm[c] = nrm[c]
        hit.x1[c] = x1[c]
        hit.x2[c] = x2[c]
    return hit^


def speculative_manifold[
    DTYPE: DType,
    D: DimsLike,
    L_MESH_VERTS: TensorLayout,
    L_MESH_POLYS: TensorLayout,
    L_MESH_POLYVERT: TensorLayout,
    L_MESH_VERT_POLYMAP: TensorLayout,
    L_WS: TensorLayout,
](
    mut hit: SpecHit[DTYPE],
    tol: Scalar[DTYPE],
    dims: D,
    mesh_verts: TileTensor[DTYPE, L_MESH_VERTS, MutAnyOrigin],
    mesh_polys: TileTensor[DTYPE, L_MESH_POLYS, MutAnyOrigin],
    mesh_polyvert: TileTensor[DTYPE, L_MESH_POLYVERT, MutAnyOrigin],
    mesh_polymap: TileTensor[DTYPE, L_MESH_POLYVERT, MutAnyOrigin],
    mesh_vert_polymap: TileTensor[DTYPE, L_MESH_VERT_POLYMAP, MutAnyOrigin],
    ws: TileTensor[DTYPE, L_WS, MutAnyOrigin],
    wrow: Int,
):
    """The second half of `mjc_advanceGeomPair`'s contact generation.

    Up to four witness pairs at the impact poses, by the face manifold
    (`mjc_multicontact`) on the two geoms each padded by

        2 * max(0, dist) + (1 - t) * closing_dist + ccd_tolerance

    so that the faces about to meet are found although the geoms are still
    apart. The caller decides WHETHER (always with a plane, otherwise unless
    `multiccd` is disabled); this must run right after `advance_geom_pair`,
    while the last distance query's simplex is still in the workspace row.
    `hit.x1`, `hit.x2` and `hit.n` are rewritten; a pair whose features do
    not line up keeps its one pair.
    """
    comptime S = Scalar[DTYPE]
    comptime SPX = CCD_WS_SPX
    if hit.n != 1:
        return
    var pad = (S(1) - hit.t) * hit.closing + tol
    if hit.dist > S(0):
        pad += S(2) * hit.dist
    # `suppvert` / `suppind` of each geom, padded with the first vertex
    var s1 = 1 if hit.nsupp > 1 else 0
    var s2 = 2 if hit.nsupp > 2 else 0
    var wf1 = Array[S, 9](fill=S(0))
    var wf2 = Array[S, 9](fill=S(0))
    var wfi = Array[Int, 6](fill=-1)
    for c in range(3):
        wf1[c] = sv(ws, wrow, SPX, 0, 3 + c)
        wf1[3 + c] = sv(ws, wrow, SPX, s1, 3 + c)
        wf1[6 + c] = sv(ws, wrow, SPX, s2, 3 + c)
        wf2[c] = sv(ws, wrow, SPX, 0, 6 + c)
        wf2[3 + c] = sv(ws, wrow, SPX, s1, 6 + c)
        wf2[6 + c] = sv(ws, wrow, SPX, s2, 6 + c)
    wfi[0] = Int(sv(ws, wrow, SPX, 0, 9))
    wfi[1] = Int(sv(ws, wrow, SPX, s1, 9))
    wfi[2] = Int(sv(ws, wrow, SPX, s2, 9))
    wfi[3] = Int(sv(ws, wrow, SPX, 0, 10))
    wfi[4] = Int(sv(ws, wrow, SPX, s1, 10))
    wfi[5] = Int(sv(ws, wrow, SPX, s2, 10))
    var wx = Array[S, 6](fill=S(0))
    for c in range(3):
        wx[c] = hit.x1[c] + S(0.5) * pad * hit.nrm[c]
        wx[3 + c] = hit.x2[c] - S(0.5) * pad * hit.nrm[c]
    var nc = 0
    var nx = native_multicontact_contacts[DTYPE, SPEC=True](
        wrow, 0, 0,
        hit.g1.gtype, hit.g1.px, hit.g1.py, hit.g1.pz,
        hit.g1.qx, hit.g1.qy, hit.g1.qz, hit.g1.qw,
        hit.g1.hx, hit.g1.hy, hit.g1.hz, hit.g1.r, hit.g1.hl, S(1),
        hit.g1.va, hit.g1.mnv, hit.g1.pa, hit.g1.pn,
        hit.g2.gtype, hit.g2.px, hit.g2.py, hit.g2.pz,
        hit.g2.qx, hit.g2.qy, hit.g2.qz, hit.g2.qw,
        hit.g2.hx, hit.g2.hy, hit.g2.hz, hit.g2.r, hit.g2.hl, S(1),
        hit.g2.va, hit.g2.mnv, hit.g2.pa, hit.g2.pn,
        dims, mesh_verts, mesh_polys, mesh_polyvert, mesh_polymap,
        mesh_vert_polymap,
        wf1, wf2, wx[3] - wx[0], wx[4] - wx[1], wx[5] - wx[2], wfi, hit.dist, pad, S(0), S(0), S(0), 3, False,
        ws, ws, wrow, nc,
        max_contacts_in=4,
    )
    if nx < 1:
        return
    hit.n = nx
    for k in range(nx):
        for c in range(3):
            hit.x1[3 * k + c] = rebind[S](
                ws[wrow, SPEC_OUT + 7 * k + c]
            ) - S(0.5) * pad * hit.nrm[c]
            hit.x2[3 * k + c] = rebind[S](
                ws[wrow, SPEC_OUT + 7 * k + 3 + c]
            ) + S(0.5) * pad * hit.nrm[c]
