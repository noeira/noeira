"""The speculative contacts of one step — the pass that follows detection.

MuJoCo makes them inside its narrow phase (`collisionTask`): after a pair's
ordinary collider, if none of its contacts is active and one of the two geoms
is fast, `mjc_advanceGeomPair` runs and its contacts replace the pair's.

HERE IT IS A SEPARATE PASS OVER THE GEOM PAIRS, ON THE HOST, AFTER THE
ORDINARY DETECTION HAS FINISHED, and that is a choice with three consequences:

- the narrow phases and the broadphase the device kernels share are not
  touched. A fast geom's swept bounds never enter the sweep-and-prune: this
  pass tests every pair that has a fast geom by the swept bounding spheres
  (`mj_filterSphere`'s rule), which is what the reference's swept AABBs and
  midphase bypass exist to feed;
- "none of the pair's contacts is active" is not read from the contact list
  (a record does not name its geoms). It does not need to be: the
  advancement itself starts from the pair's distance and makes nothing when
  that is within the margin;
- an IN-GAP contact of the same pair (`margin <= dist < margin + gap`, kept
  for sensors, inactive in the solver) is NOT replaced as the reference
  replaces it: it stays in the list beside the speculative ones. The solve
  is the same; `ncon` is larger by those.

A speculative contact is recognisable in the record: its `INCLUDEMARGIN` is
`CONTACT_SPEC_MARGIN` and its `DIST` is already `dist - margin`, the row's
position — see that constant.
"""

from std.math import sqrt, abs
from layout import TileTensor, TensorLayout

from noeira.math3d import Vec3 as Vec3Generic, Quat as QuatGeneric

from ..constants import (
    GEOM_PLANE,
    GEOM_SPHERE,
    GEOM_CAPSULE,
    GEOM_CYLINDER,
    GEOM_MESH,
    mj_geom_type_rank,
)
from ..fields import Data, Model, DimsLike, DYN1, DYN2, rl1, rl2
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
    CONTACT_IDX_FORCE_N,
    CONTACT_IDX_FRICTION,
    CONTACT_IDX_FRICTION_SPIN,
    CONTACT_IDX_FRICTION_ROLL,
    CONTACT_IDX_CONDIM,
    CONTACT_IDX_FRAME_T1_X,
    CONTACT_SPEC_MARGIN,
    META_IDX_NUM_CONTACTS,
    MODEL_META_IDX_TIMESTEP,
    MODEL_META_IDX_SPECULATIVE,
    MODEL_META_IDX_MULTICCD_DISABLED,
    MODEL_META_IDX_FILTERPARENT_DISABLED,
    MODEL_META_IDX_NEXCLUDE,
    MODEL_META_IDX_CCD_TOLERANCE,
    MODEL_META_IDX_CCD_ITERATIONS,
    MODEL_MESH_META_SIZE,
    MESH_META_IDX_VERTADR,
    MESH_META_IDX_VERTNUM,
    MESH_META_IDX_POLYADR,
    MESH_META_IDX_POLYNUM,
    MESH_META_IDX_TRIADR,
    MESH_META_IDX_TRINUM,
    MESH_META_IDX_BVHADR,
    MESH_META_IDX_BVHNUM,
    BODY_IDX_WELDID,
    BODY_IDX_PARENT,
    MODEL_GEOM_SIZE,
    MODEL_BODY_SIZE,
    MODEL_META_SIZE,
    MODEL_PAIR_SIZE,
    MODEL_MESH_POLY_SIZE,
    MAX_GPU_MESHES,
    METADATA_SIZE,
    MESH_ARENA_FLOATS_PER_TRI,
    mesh_max_edge,
    mesh_max_poly,
    mesh_max_polyvert,
    GEOM_IDX_TYPE,
    GEOM_IDX_BODY,
    GEOM_IDX_RADIUS,
    GEOM_IDX_HALF_LENGTH,
    GEOM_IDX_HALF_X,
    GEOM_IDX_HALF_Y,
    GEOM_IDX_HALF_Z,
    GEOM_IDX_RBOUND,
    GEOM_IDX_MARGIN,
    GEOM_IDX_GAP,
    GEOM_IDX_MESH_ID,
    GEOM_IDX_CONTYPE,
    GEOM_IDX_CONAFFINITY,
    GEOM_IDX_PRIORITY,
    GEOM_IDX_CONDIM,
    GEOM_IDX_FRICTION,
    GEOM_IDX_FRICTION_SPIN,
    GEOM_IDX_FRICTION_ROLL,
    GEOM_IDX_SOLREF_0,
    GEOM_IDX_SOLREF_1,
    GEOM_IDX_SOLIMP_0,
    GEOM_IDX_SOLIMP_1,
    GEOM_IDX_SOLIMP_2,
    GEOM_IDX_SOLIMP_3,
    GEOM_IDX_SOLIMP_4,
    PAIR_IDX_MARGIN,
    PAIR_IDX_GAP,
)
from ..ray.geom import ray_geom
from ..ray.mesh import ray_mesh, ray_mesh_bvh
from .contact_detection import (
    _geom_world_pos,
    _fill_pair_solparams,
    find_predefined_pair,
    pair_body_filtered,
    pair_params,
    mix_contact_params,
)
from .contact_order import sort_contacts_mujoco_order
from .continuous import (
    CcdGeom,
    SpecHit,
    advance_geom_pair,
    eval_pair_dist,
    geom_min_size,
    geom_step_motion,
    geom_supported,
    pullback_point,
    speculative_dist,
    speculative_manifold,
)
from .gjk import MJ_MINVAL
from .ccd_workspace import CCD_WS_SIZE, COLL_CCD_LANES


def _ray_occluded[
    DTYPE: DType,
    D: DimsLike,
    L_GEOMS: TensorLayout,
    L_BODIES: TensorLayout,
    L_MMETA: TensorLayout,
    L_EXCLUDES: TensorLayout,
    L_PAIRS: TensorLayout,
    L_MESH_META: TensorLayout,
    L_MESH_VERTS: TensorLayout,
    L_MESH_VERT_EDGEADR: TensorLayout,
    L_MESH_EDGES: TensorLayout,
    L_TRI: TensorLayout,
    L_WS: TensorLayout,
](
    g1: Int,
    g2: Int,
    a: Array[Scalar[DTYPE], 3],
    b: Array[Scalar[DTYPE], 3],
    geo: List[CcdGeom[DTYPE]],
    dims: D,
    tol: Scalar[DTYPE],
    kmax: Int,
    geoms: TileTensor[DTYPE, L_GEOMS, MutAnyOrigin],
    bodies: TileTensor[DTYPE, L_BODIES, MutAnyOrigin],
    mmeta: TileTensor[DTYPE, L_MMETA, MutAnyOrigin],
    excludes: TileTensor[DTYPE, L_EXCLUDES, MutAnyOrigin],
    pairs: TileTensor[DTYPE, L_PAIRS, MutAnyOrigin],
    mesh_meta: TileTensor[DTYPE, L_MESH_META, MutAnyOrigin],
    mesh_verts: TileTensor[DTYPE, L_MESH_VERTS, MutAnyOrigin],
    mesh_vert_edgeadr: TileTensor[DTYPE, L_MESH_VERT_EDGEADR, MutAnyOrigin],
    mesh_edges: TileTensor[DTYPE, L_MESH_EDGES, MutAnyOrigin],
    mesh_tris: TileTensor[DTYPE, L_TRI, MutAnyOrigin],
    ws: TileTensor[DTYPE, L_WS, MutAnyOrigin],
    wrow: Int,
) -> Bool where DTYPE.is_floating_point():
    """`isRayOccluded`: the segment `a -> b`, swept by `g1` (paired with
    `g2`), meets a third geom that collides with `g1` and is not already
    within its margin of it. A contact with what lies BEHIND an obstacle is
    not one the step can reach.

    ⚠ A MESH OCCLUDES ONLY IF THE MODEL CARRIES ITS TRIANGLES (`nmesh_tri`,
    off by default): the ray is cast at the mesh itself, as the reference
    casts it, and with no soup every mesh ray is a miss.
    """
    comptime S = Scalar[DTYPE]
    comptime EPS = Scalar[DTYPE](1e-5)
    var ab0 = b[0] - a[0]
    var ab1 = b[1] - a[1]
    var ab2 = b[2] - a[2]
    var len2 = ab0 * ab0 + ab1 * ab1 + ab2 * ab2
    if len2 < S(MJ_MINVAL) * S(MJ_MINVAL):
        return False
    # shrunk a little, so that a geom touching either end from outside is
    # not hit
    var pnt = Vec3Generic[DTYPE](
        a[0] + EPS * ab0, a[1] + EPS * ab1, a[2] + EPS * ab2
    )
    var sc = S(1) - S(2) * EPS
    var vec = Vec3Generic[DTYPE](ab0 * sc, ab1 * sc, ab2 * sc)
    var mid0 = a[0] + S(0.5) * ab0
    var mid1 = a[1] + S(0.5) * ab1
    var mid2 = a[2] + S(0.5) * ab2
    var half_len = S(0.5) * sqrt(len2)

    var b1 = Int(rebind[S](geoms[g1, GEOM_IDX_BODY]))
    var b2 = Int(rebind[S](geoms[g2, GEOM_IDX_BODY]))
    var weld1 = Int(rebind[S](bodies[b1, BODY_IDX_WELDID]))
    var weld2 = Int(rebind[S](bodies[b2, BODY_IDX_WELDID]))
    var par1 = Int(rebind[S](bodies[weld1, BODY_IDX_PARENT]))
    var p1 = Int(rebind[S](bodies[par1, BODY_IDX_WELDID])) if par1 >= 0 else 0
    var fltparent = rebind[S](
        mmeta[MODEL_META_IDX_FILTERPARENT_DISABLED]
    ) == S(0)
    var ct1 = Int(rebind[S](geoms[g1, GEOM_IDX_CONTYPE]))
    var ca1 = Int(rebind[S](geoms[g1, GEOM_IDX_CONAFFINITY]))
    var n_ex = Int(rebind[S](mmeta[MODEL_META_IDX_NEXCLUDE]))

    for g3 in range(len(geo)):
        var gt = geo[g3].gtype
        if g3 == g1 or g3 == g2 or not geom_supported(gt):
            continue
        var rb3 = rebind[S](geoms[g3, GEOM_IDX_RBOUND])
        if rb3 > S(0):
            var d0 = geo[g3].px - mid0
            var d1 = geo[g3].py - mid1
            var d2 = geo[g3].pz - mid2
            var mr = rb3 + half_len
            if d0 * d0 + d1 * d1 + d2 * d2 > mr * mr:
                continue
        # g3 must not share a weld with g1 (or a moving weld with g2), and
        # must be a geom g1 collides with
        var b3 = Int(rebind[S](geoms[g3, GEOM_IDX_BODY]))
        var weld3 = Int(rebind[S](bodies[b3, BODY_IDX_WELDID]))
        if weld3 == weld1 or (weld3 == weld2 and weld2 != 0):
            continue
        var par3 = Int(rebind[S](bodies[weld3, BODY_IDX_PARENT]))
        var p3 = (
            Int(rebind[S](bodies[par3, BODY_IDX_WELDID])) if par3 >= 0 else 0
        )
        var ipair = find_predefined_pair[DTYPE](g1, g3, dims, pairs, mmeta)
        if ipair < 0:
            var ct3 = Int(rebind[S](geoms[g3, GEOM_IDX_CONTYPE]))
            var ca3 = Int(rebind[S](geoms[g3, GEOM_IDX_CONAFFINITY]))
            if (ct1 & ca3) == 0 and (ct3 & ca1) == 0:
                continue
            var excluded = False
            var ba = b1 if b1 <= b3 else b3
            var bb = b3 if b1 <= b3 else b1
            for ex in range(n_ex):
                if (
                    Int(rebind[S](excludes[ex, 0])) == ba
                    and Int(rebind[S](excludes[ex, 1])) == bb
                ):
                    excluded = True
            if excluded:
                continue
            if (
                fltparent and weld1 != 0 and weld3 != 0
                and (weld1 == p3 or weld3 == p1)
            ):
                continue

        var hit = False
        var q3 = QuatGeneric[DTYPE](
            geo[g3].qw, geo[g3].qx, geo[g3].qy, geo[g3].qz
        )
        var pos3 = Vec3Generic[DTYPE](geo[g3].px, geo[g3].py, geo[g3].pz)
        if gt == GEOM_PLANE:
            var n = q3.rotate_vec(Vec3Generic[DTYPE](S(0), S(0), S(1)))
            var da = (
                (a[0] - geo[g3].px) * n.x + (a[1] - geo[g3].py) * n.y
                + (a[2] - geo[g3].pz) * n.z
            )
            var db = da + ab0 * n.x + ab1 * n.y + ab2 * n.z
            hit = da * db <= S(0) and (abs(da) > EPS or abs(db) > EPS)
        elif gt == GEOM_MESH:
            var mid = Int(rebind[S](geoms[g3, GEOM_IDX_MESH_ID]))
            if mid >= 0:
                var half = Vec3Generic[DTYPE](
                    geo[g3].hx, geo[g3].hy, geo[g3].hz
                )
                var triadr = Int(
                    rebind[S](mesh_meta[mid, MESH_META_IDX_TRIADR])
                )
                var trinum = Int(
                    rebind[S](mesh_meta[mid, MESH_META_IDX_TRINUM])
                )
                var bvhnum = Int(
                    rebind[S](mesh_meta[mid, MESH_META_IDX_BVHNUM])
                )
                var x = S(-1)
                if bvhnum > 0:
                    x = ray_mesh_bvh[DTYPE, L_TRI](
                        pos3, q3, half, mesh_tris, triadr, trinum,
                        Int(rebind[S](mesh_meta[mid, MESH_META_IDX_BVHADR])),
                        bvhnum, pnt, vec,
                    ).t
                elif trinum > 0:
                    x = ray_mesh[DTYPE, L_TRI](
                        pos3, q3, half, mesh_tris, triadr, trinum, pnt, vec
                    ).t
                hit = x >= S(0) and x <= S(1)
        else:
            var size = Vec3Generic[DTYPE](geo[g3].hx, geo[g3].hy, geo[g3].hz)
            if gt == GEOM_SPHERE:
                size = Vec3Generic[DTYPE](geo[g3].r, geo[g3].r, geo[g3].r)
            elif gt == GEOM_CAPSULE or gt == GEOM_CYLINDER:
                size = Vec3Generic[DTYPE](geo[g3].r, geo[g3].hl, S(0))
            var x = ray_geom[DTYPE](pos3, q3, size, pnt, vec, gt)[0]
            hit = x >= S(0) and x <= S(1)

        if hit:
            # ... unless g1 is already within its margin of g3: a geom it
            # rests on does not hide what it is about to hit
            var margin3 = (
                rebind[S](geoms[g1, GEOM_IDX_MARGIN])
                + rebind[S](geoms[g3, GEOM_IDX_MARGIN])
            )
            if ipair >= 0:
                margin3 = rebind[S](pairs[ipair, PAIR_IDX_MARGIN])
            var within = False
            if not (geo[g1].gtype == GEOM_PLANE and gt == GEOM_PLANE):
                var o1 = geo[g1]
                var o3 = geo[g3]
                o1.warm = -1
                o3.warm = -1
                var x1 = Array[S, 3](fill=S(0))
                var x3 = Array[S, 3](fill=S(0))
                x1[0] = o1.px; x1[1] = o1.py; x1[2] = o1.pz
                x3[0] = o3.px; x3[1] = o3.py; x3[2] = o3.pz
                var nrm = Array[S, 3](fill=S(0))
                var ns = 0
                var lim = margin3 + tol
                within = eval_pair_dist[DTYPE](
                    o1, o3, lim, x1, x3, nrm, tol, kmax,
                    mesh_verts, mesh_vert_edgeadr, mesh_edges, ws, wrow, ns,
                ) <= lim
            if not within:
                return True
    return False


def speculative_pass_env[
    DTYPE: DType,
    D: DimsLike,
    L_XPOS: TensorLayout,
    L_XQUAT: TensorLayout,
    L_GEOMS: TensorLayout,
    L_BODIES: TensorLayout,
    L_MMETA: TensorLayout,
    L_EXCLUDES: TensorLayout,
    L_PAIRS: TensorLayout,
    L_MESH_META: TensorLayout,
    L_MESH_VERTS: TensorLayout,
    L_MESH_POLYS: TensorLayout,
    L_MESH_POLYVERT: TensorLayout,
    L_MESH_VERT_POLYMAP: TensorLayout,
    L_MESH_VERT_EDGEADR: TensorLayout,
    L_MESH_EDGES: TensorLayout,
    L_TRI: TensorLayout,
    L_CONTACTS: TensorLayout,
    L_SMETA: TensorLayout,
    L_WS: TensorLayout,
    METRIC: Bool = False,
](
    env: Int,
    dims: D,
    xpos: TileTensor[DTYPE, L_XPOS, MutAnyOrigin],
    xquat: TileTensor[DTYPE, L_XQUAT, MutAnyOrigin],
    xvel: TileTensor[DTYPE, L_XPOS, MutAnyOrigin],
    xangvel: TileTensor[DTYPE, L_XPOS, MutAnyOrigin],
    xipos: TileTensor[DTYPE, L_XPOS, MutAnyOrigin],
    geoms: TileTensor[DTYPE, L_GEOMS, MutAnyOrigin],
    bodies: TileTensor[DTYPE, L_BODIES, MutAnyOrigin],
    mmeta: TileTensor[DTYPE, L_MMETA, MutAnyOrigin],
    excludes: TileTensor[DTYPE, L_EXCLUDES, MutAnyOrigin],
    pairs: TileTensor[DTYPE, L_PAIRS, MutAnyOrigin],
    mesh_meta: TileTensor[DTYPE, L_MESH_META, MutAnyOrigin],
    mesh_verts: TileTensor[DTYPE, L_MESH_VERTS, MutAnyOrigin],
    mesh_polys: TileTensor[DTYPE, L_MESH_POLYS, MutAnyOrigin],
    mesh_polyvert: TileTensor[DTYPE, L_MESH_POLYVERT, MutAnyOrigin],
    mesh_polymap: TileTensor[DTYPE, L_MESH_POLYVERT, MutAnyOrigin],
    mesh_vert_polymap: TileTensor[DTYPE, L_MESH_VERT_POLYMAP, MutAnyOrigin],
    mesh_vert_edgeadr: TileTensor[DTYPE, L_MESH_VERT_EDGEADR, MutAnyOrigin],
    mesh_edges: TileTensor[DTYPE, L_MESH_EDGES, MutAnyOrigin],
    mesh_tris: TileTensor[DTYPE, L_TRI, MutAnyOrigin],
    contacts: TileTensor[DTYPE, L_CONTACTS, MutAnyOrigin],
    smeta: TileTensor[DTYPE, L_SMETA, MutAnyOrigin],
    ws: TileTensor[DTYPE, L_WS, MutAnyOrigin],
    wrow: Int,
) where DTYPE.is_floating_point():
    """Append this step's speculative contacts to `contacts[env]`.

    `METRIC` is the `discrete` integrator (`mj_isMetric`): the distance a
    speculative contact is given depends on which reference acceleration the
    rows will have.
    """
    comptime S = Scalar[DTYPE]
    if rebind[S](mmeta[MODEL_META_IDX_SPECULATIVE]) == S(0):
        return
    var ng = dims.get_ngeom()
    var max_contacts = dims.get_max_contacts()
    var h = rebind[S](mmeta[MODEL_META_IDX_TIMESTEP])
    var tol = rebind[S](mmeta[MODEL_META_IDX_CCD_TOLERANCE])
    var kmax = Int(rebind[S](mmeta[MODEL_META_IDX_CCD_ITERATIONS]))
    var multiccd_off = (
        rebind[S](mmeta[MODEL_META_IDX_MULTICCD_DISABLED]) != S(0)
    )

    # every geom as the convex routines take it, and its motion over the step
    var geo = List[CcdGeom[DTYPE]]()
    var dxs = List[Array[S, 3]]()
    var dws = List[Array[S, 3]]()
    var sw = List[S]()
    var msz = List[S]()
    var moving = False
    for g in range(ng):
        var px = S(0); var py = S(0); var pz = S(0)
        var qx = S(0); var qy = S(0); var qz = S(0); var qw = S(1)
        _geom_world_pos[DTYPE](
            env, g, geoms, xpos, xquat, px, py, pz, qx, qy, qz, qw
        )
        var gt = Int(rebind[S](geoms[g, GEOM_IDX_TYPE]))
        var va = 0
        var mnv = 0
        var pa = 0
        var pn = 0
        if gt == GEOM_MESH:
            var mid = Int(rebind[S](geoms[g, GEOM_IDX_MESH_ID]))
            if mid >= 0:
                va = Int(rebind[S](mesh_meta[mid, MESH_META_IDX_VERTADR]))
                mnv = Int(rebind[S](mesh_meta[mid, MESH_META_IDX_VERTNUM]))
                pa = Int(rebind[S](mesh_meta[mid, MESH_META_IDX_POLYADR]))
                pn = Int(rebind[S](mesh_meta[mid, MESH_META_IDX_POLYNUM]))
        var cg = CcdGeom[DTYPE](
            gt, px, py, pz, qx, qy, qz, qw,
            rebind[S](geoms[g, GEOM_IDX_RADIUS]),
            rebind[S](geoms[g, GEOM_IDX_HALF_LENGTH]),
            rebind[S](geoms[g, GEOM_IDX_HALF_X]),
            rebind[S](geoms[g, GEOM_IDX_HALF_Y]),
            rebind[S](geoms[g, GEOM_IDX_HALF_Z]),
            va, mnv, pa, pn, -1,
        )
        var dx = Array[S, 3](fill=S(0))
        var dw = Array[S, 3](fill=S(0))
        var s = S(0)
        # `geomStepSweep`: a plane and an unsupported type never sweep
        if gt != GEOM_PLANE and geom_supported(gt):
            s = geom_step_motion[DTYPE](
                env, Int(rebind[S](geoms[g, GEOM_IDX_BODY])), gt,
                rebind[S](geoms[g, GEOM_IDX_RBOUND]), px, py, pz, h,
                bodies, xvel, xangvel, xipos, dx, dw,
            )
        if s > S(0):
            moving = True
        msz.append(geom_min_size[DTYPE](cg.gtype, cg.r, cg.hl, cg.hx, cg.hy, cg.hz))
        geo.append(cg)
        dxs.append(dx.copy())
        dws.append(dw.copy())
        sw.append(s)
    if not moving:
        return

    var ncon = Int(rebind[S](smeta[env, META_IDX_NUM_CONTACTS]))
    var added = False
    for ga in range(ng):
        for gb in range(ga + 1, ng):
            if sw[ga] <= S(0) and sw[gb] <= S(0):
                continue
            # the reference's order of the two: by type, then by index
            var g1 = ga
            var g2 = gb
            if mj_geom_type_rank(geo[ga].gtype) > mj_geom_type_rank(
                geo[gb].gtype
            ):
                g1 = gb
                g2 = ga
            var t1 = geo[g1].gtype
            var t2 = geo[g2].gtype
            if not geom_supported(t1) or not geom_supported(t2):
                continue
            if t1 == GEOM_PLANE and t2 == GEOM_PLANE:
                continue
            # "one of the two is fast", against the PAIR's smallest
            # half-extent (the other geom's when one is a plane)
            var ms = msz[g1] if msz[g1] < msz[g2] else msz[g2]
            if t1 == GEOM_PLANE:
                ms = msz[g2]
            if t2 == GEOM_PLANE:
                ms = msz[g1]
            var f1 = sw[g1] > S(0) and sw[g1] >= ms
            var f2 = sw[g2] > S(0) and sw[g2] >= ms
            if not f1 and not f2:
                continue

            var body1 = Int(rebind[S](geoms[g1, GEOM_IDX_BODY]))
            var body2 = Int(rebind[S](geoms[g2, GEOM_IDX_BODY]))
            var ipair = find_predefined_pair[DTYPE](g1, g2, dims, pairs, mmeta)
            if ipair < 0:
                if pair_body_filtered[DTYPE](
                    body1, body2, bodies, mmeta, excludes
                ):
                    continue
                if (
                    Int(rebind[S](geoms[g1, GEOM_IDX_CONTYPE]))
                    & Int(rebind[S](geoms[g2, GEOM_IDX_CONAFFINITY]))
                ) == 0 and (
                    Int(rebind[S](geoms[g2, GEOM_IDX_CONTYPE]))
                    & Int(rebind[S](geoms[g1, GEOM_IDX_CONAFFINITY]))
                ) == 0:
                    continue
            var margin = (
                rebind[S](geoms[g1, GEOM_IDX_MARGIN])
                + rebind[S](geoms[g2, GEOM_IDX_MARGIN])
            )
            var gap = (
                rebind[S](geoms[g1, GEOM_IDX_GAP])
                + rebind[S](geoms[g2, GEOM_IDX_GAP])
            )
            if ipair >= 0:
                margin = rebind[S](pairs[ipair, PAIR_IDX_MARGIN])
                gap = rebind[S](pairs[ipair, PAIR_IDX_GAP])

            # `mj_filterSphere`, swept: a slow geom of the pair stays put
            var rb1 = rebind[S](geoms[g1, GEOM_IDX_RBOUND])
            var rb2 = rebind[S](geoms[g2, GEOM_IDX_RBOUND])
            var cm = margin + gap
            if rb1 > S(0) and rb2 > S(0):
                var p0 = geo[g2].px - geo[g1].px
                var p1 = geo[g2].py - geo[g1].py
                var p2 = geo[g2].pz - geo[g1].pz
                var v0 = S(0)
                var v1 = S(0)
                var v2 = S(0)
                if f2:
                    v0 += dxs[g2][0]; v1 += dxs[g2][1]; v2 += dxs[g2][2]
                if f1:
                    v0 -= dxs[g1][0]; v1 -= dxs[g1][1]; v2 -= dxs[g1][2]
                var vv = v0 * v0 + v1 * v1 + v2 * v2
                var tau = S(0)
                if vv > S(MJ_MINVAL):
                    tau = -(p0 * v0 + p1 * v1 + p2 * v2) / vv
                    if tau < S(0):
                        tau = S(0)
                    if tau > S(1):
                        tau = S(1)
                var c0 = p0 + tau * v0
                var c1 = p1 + tau * v1
                var c2 = p2 + tau * v2
                var bound = rb1 + rb2 + cm
                if c0 * c0 + c1 * c1 + c2 * c2 > bound * bound:
                    continue
            elif t1 == GEOM_PLANE and rb2 > S(0):
                var n = quat_rotate_z[DTYPE](geo[g1])
                var dist = (
                    (geo[g2].px - geo[g1].px) * n[0]
                    + (geo[g2].py - geo[g1].py) * n[1]
                    + (geo[g2].pz - geo[g1].pz) * n[2]
                )
                if f2:
                    var dn = (
                        n[0] * dxs[g2][0] + n[1] * dxs[g2][1]
                        + n[2] * dxs[g2][2]
                    )
                    if dn < S(0):
                        dist += dn
                if dist > cm + rb2:
                    continue

            var hit = advance_geom_pair[DTYPE](
                geo[g1], geo[g2], dxs[g1], dws[g1], sw[g1],
                dxs[g2], dws[g2], sw[g2], margin, tol, kmax,
                mesh_verts, mesh_vert_edgeadr, mesh_edges, ws, wrow,
            )
            if hit.n == 0:
                continue
            # "plane geoms always use multicontact"
            if t1 == GEOM_PLANE or t2 == GEOM_PLANE or not multiccd_off:
                speculative_manifold[DTYPE](
                    hit, tol, dims, mesh_verts, mesh_polys, mesh_polyvert,
                    mesh_polymap, mesh_vert_polymap, ws, wrow,
                )

            var mx = pair_params[DTYPE](
                ipair, pairs
            ) if ipair >= 0 else mix_contact_params[DTYPE](
                Int(rebind[S](geoms[g1, GEOM_IDX_PRIORITY])),
                Int(rebind[S](geoms[g1, GEOM_IDX_CONDIM])),
                rebind[S](geoms[g1, GEOM_IDX_FRICTION]),
                rebind[S](geoms[g1, GEOM_IDX_FRICTION_SPIN]),
                rebind[S](geoms[g1, GEOM_IDX_FRICTION_ROLL]),
                rebind[S](geoms[g1, GEOM_IDX_SOLREF_0]),
                rebind[S](geoms[g1, GEOM_IDX_SOLREF_1]),
                rebind[S](geoms[g1, GEOM_IDX_SOLIMP_0]),
                rebind[S](geoms[g1, GEOM_IDX_SOLIMP_1]),
                rebind[S](geoms[g1, GEOM_IDX_SOLIMP_2]),
                rebind[S](geoms[g1, GEOM_IDX_SOLIMP_3]),
                rebind[S](geoms[g1, GEOM_IDX_SOLIMP_4]),
                Int(rebind[S](geoms[g2, GEOM_IDX_PRIORITY])),
                Int(rebind[S](geoms[g2, GEOM_IDX_CONDIM])),
                rebind[S](geoms[g2, GEOM_IDX_FRICTION]),
                rebind[S](geoms[g2, GEOM_IDX_FRICTION_SPIN]),
                rebind[S](geoms[g2, GEOM_IDX_FRICTION_ROLL]),
                rebind[S](geoms[g2, GEOM_IDX_SOLREF_0]),
                rebind[S](geoms[g2, GEOM_IDX_SOLREF_1]),
                rebind[S](geoms[g2, GEOM_IDX_SOLIMP_0]),
                rebind[S](geoms[g2, GEOM_IDX_SOLIMP_1]),
                rebind[S](geoms[g2, GEOM_IDX_SOLIMP_2]),
                rebind[S](geoms[g2, GEOM_IDX_SOLIMP_3]),
                rebind[S](geoms[g2, GEOM_IDX_SOLIMP_4]),
            )
            var cdist = speculative_dist[DTYPE](
                margin, hit.t, hit.closing, mx[4], mx[5], mx[7], mx[8], h,
                METRIC, True,
            )
            var w1 = sw[g1] / (sw[g1] + sw[g2])
            var w2 = sw[g2] / (sw[g1] + sw[g2])
            var g_fast = g1 if sw[g1] >= sw[g2] else g2
            var g_slow = g2 if sw[g1] >= sw[g2] else g1
            var n0 = ncon
            for i in range(hit.n):
                if ncon >= max_contacts:
                    break
                var x10 = pullback_point[DTYPE](hit.x1, i, hit.g1, geo[g1])
                var x20 = pullback_point[DTYPE](hit.x2, i, hit.g2, geo[g2])
                var x1t = Array[S, 3](fill=S(0))
                var x2t = Array[S, 3](fill=S(0))
                for c in range(3):
                    x1t[c] = hit.x1[3 * i + c]
                    x2t[c] = hit.x2[3 * i + c]
                if _ray_occluded[DTYPE](
                    g1, g2, x10, x1t, geo, dims, tol, kmax, geoms, bodies,
                    mmeta, excludes, pairs, mesh_meta, mesh_verts,
                    mesh_vert_edgeadr, mesh_edges, mesh_tris, ws, wrow,
                ):
                    continue
                if _ray_occluded[DTYPE](
                    g2, g1, x20, x2t, geo, dims, tol, kmax, geoms, bodies,
                    mmeta, excludes, pairs, mesh_meta, mesh_verts,
                    mesh_vert_edgeadr, mesh_edges, mesh_tris, ws, wrow,
                ):
                    continue
                if _ray_occluded[DTYPE](
                    g_fast, g_slow, x1t, x2t, geo, dims, tol, kmax, geoms,
                    bodies, mmeta, excludes, pairs, mesh_meta, mesh_verts,
                    mesh_vert_edgeadr, mesh_edges, mesh_tris, ws, wrow,
                ):
                    continue
                var o = ncon * CONTACT_SIZE
                for c in range(CONTACT_SIZE):
                    contacts[env, o + c] = S(0)
                # The record's normal points from body B to body A. A plane
                # is written as the other paths write it: the geom in A, the
                # world as -1 in B, the plane's normal.
                if t1 == GEOM_PLANE:
                    contacts[env, o + CONTACT_IDX_BODY_A] = S(body2)
                    contacts[env, o + CONTACT_IDX_BODY_B] = S(-1)
                    contacts[env, o + CONTACT_IDX_NX] = hit.nrm[0]
                    contacts[env, o + CONTACT_IDX_NY] = hit.nrm[1]
                    contacts[env, o + CONTACT_IDX_NZ] = hit.nrm[2]
                else:
                    contacts[env, o + CONTACT_IDX_BODY_A] = S(body1)
                    contacts[env, o + CONTACT_IDX_BODY_B] = S(body2)
                    contacts[env, o + CONTACT_IDX_NX] = -hit.nrm[0]
                    contacts[env, o + CONTACT_IDX_NY] = -hit.nrm[1]
                    contacts[env, o + CONTACT_IDX_NZ] = -hit.nrm[2]
                contacts[env, o + CONTACT_IDX_POS_X] = w1 * x10[0] + w2 * x20[0]
                contacts[env, o + CONTACT_IDX_POS_Y] = w1 * x10[1] + w2 * x20[1]
                contacts[env, o + CONTACT_IDX_POS_Z] = w1 * x10[2] + w2 * x20[2]
                contacts[env, o + CONTACT_IDX_DIST] = cdist - margin
                contacts[env, o + CONTACT_IDX_INCLUDEMARGIN] = S(
                    CONTACT_SPEC_MARGIN
                )
                contacts[env, o + CONTACT_IDX_FRICTION] = mx[1]
                contacts[env, o + CONTACT_IDX_FRICTION_SPIN] = mx[2]
                contacts[env, o + CONTACT_IDX_FRICTION_ROLL] = mx[3]
                contacts[env, o + CONTACT_IDX_CONDIM] = mx[0]
                ncon += 1
            if ncon > n0:
                _fill_pair_solparams[DTYPE](env, n0, ncon, mx, contacts)
                added = True

    if added:
        sort_contacts_mujoco_order[DTYPE](env, contacts, ncon)
        smeta[env, META_IDX_NUM_CONTACTS] = S(ncon)


def quat_rotate_z[DTYPE: DType](
    g: CcdGeom[DTYPE]
) -> Array[Scalar[DTYPE], 3]:
    """The geom's local z axis in the world: a plane's normal."""
    var q = QuatGeneric[DTYPE](g.qw, g.qx, g.qy, g.qz)
    var n = q.rotate_vec(
        Vec3Generic[DTYPE](Scalar[DTYPE](0), Scalar[DTYPE](0), Scalar[DTYPE](1))
    )
    var out = Array[Scalar[DTYPE], 3](fill=Scalar[DTYPE](0))
    out[0] = n.x
    out[1] = n.y
    out[2] = n.z
    return out^


def speculative_pass[
    DTYPE: DType, D: DimsLike, BATCH: Int = 1, METRIC: Bool = False
](
    mut d: Data[DTYPE, D, BATCH],
    mut m: Model[DTYPE, D],
) where DTYPE.is_floating_point():
    """`speculative_pass_env` for every env, on the host. Nothing at all for
    a model that does not set `<flag speculative="enable"/>`. Needs this
    step's `d.xvel` / `d.xangvel` / `d.xipos`, which every integrator
    computes before it collides."""
    if m.meta.data[MODEL_META_IDX_SPECULATIVE] == Scalar[DTYPE](0):
        return
    var dm = d.dims
    var nb = dm.get_nbody()
    var ng = dm.get_ngeom()
    var nmv = dm.get_nmesh_verts()
    var ntf = dm.get_nmesh_tri() * MESH_ARENA_FLOATS_PER_TRI
    if ntf < 1:
        ntf = 1
    var xpos_v = d.xpos.tt_dyn["cpu", DYN2](rl2(BATCH, nb * 3))
    var xquat_v = d.xquat.tt_dyn["cpu", DYN2](rl2(BATCH, nb * 4))
    var xvel_v = d.xvel.tt_dyn["cpu", DYN2](rl2(BATCH, nb * 3))
    var xang_v = d.xangvel.tt_dyn["cpu", DYN2](rl2(BATCH, nb * 3))
    var xipos_v = d.xipos.tt_dyn["cpu", DYN2](rl2(BATCH, nb * 3))
    var geoms_v = m.geoms.tt_dyn["cpu", DYN2](rl2(ng, MODEL_GEOM_SIZE))
    var bodies_v = m.bodies.tt_dyn["cpu", DYN2](rl2(nb, MODEL_BODY_SIZE))
    var mmeta_v = m.meta.tt_dyn["cpu", DYN1](rl1(MODEL_META_SIZE))
    var excludes_v = m.excludes.tt_dyn["cpu", DYN2](rl2(dm.get_nexclude(), 2))
    var pairs_v = m.pairs.tt_dyn["cpu", DYN2](
        rl2(dm.get_npair(), MODEL_PAIR_SIZE)
    )
    var mesh_meta_v = m.mesh_meta.tt_dyn["cpu", DYN2](
        rl2(MAX_GPU_MESHES, MODEL_MESH_META_SIZE)
    )
    var mesh_verts_v = m.mesh_verts.tt_dyn["cpu", DYN2](rl2(nmv, 3))
    var mesh_polys_v = m.mesh_polys.tt_dyn["cpu", DYN2](
        rl2(mesh_max_poly(nmv), MODEL_MESH_POLY_SIZE)
    )
    var mesh_polyvert_v = m.mesh_polyvert.tt_dyn["cpu", DYN1](
        rl1(mesh_max_polyvert(nmv))
    )
    var mesh_polymap_v = m.mesh_polymap.tt_dyn["cpu", DYN1](
        rl1(mesh_max_polyvert(nmv))
    )
    var mesh_vpmap_v = m.mesh_vert_polymap.tt_dyn["cpu", DYN2](rl2(nmv, 2))
    var mesh_veadr_v = m.mesh_vert_edgeadr.tt_dyn["cpu", DYN1](rl1(nmv))
    var mesh_edges_v = m.mesh_edges.tt_dyn["cpu", DYN1](
        rl1(mesh_max_edge(nmv))
    )
    var mesh_tris_v = m.mesh_tris.tt_dyn["cpu", DYN1](rl1(ntf))
    var contacts_v = d.contacts.tt_dyn["cpu", DYN2](
        rl2(BATCH, dm.get_max_contacts() * CONTACT_SIZE)
    )
    var smeta_v = d.meta.tt_dyn["cpu", DYN2](rl2(BATCH, METADATA_SIZE))
    var ws_v = d.ccd_ws.tt_dyn["cpu", DYN2](
        rl2(BATCH * COLL_CCD_LANES, CCD_WS_SIZE)
    )
    for e in range(BATCH):
        speculative_pass_env[DTYPE, METRIC=METRIC](
            e, dm, xpos_v, xquat_v, xvel_v, xang_v, xipos_v, geoms_v,
            bodies_v, mmeta_v, excludes_v, pairs_v, mesh_meta_v,
            mesh_verts_v, mesh_polys_v, mesh_polyvert_v, mesh_polymap_v,
            mesh_vpmap_v, mesh_veadr_v, mesh_edges_v, mesh_tris_v,
            contacts_v, smeta_v, ws_v, e,
        )
