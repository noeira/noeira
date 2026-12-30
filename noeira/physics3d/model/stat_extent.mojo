"""`mjModel.stat.extent`: the size of the model, as MuJoCo's compiler measures it.

MuJoCo scales its camera's near and far planes by it (`vis.map.znear`,
`vis.map.zfar`), and its Filament path draws an infinite plane under a sky out
to `0.7 * zfar * extent`. A renderer that wants the same horizon needs the same
number.

`engine_setconst.c:setStat`, at `qpos0`:

    box    = the bounding box of every body frame and body centre of mass
             (the world's excepted), every joint anchor, every site, and every
             geom centre widened by the geom's bounding radius
    extent = max(1e-5, the box's longest side)
    extent = max(extent, 2 * meansize)

with `meansize` the mean over the bodies of `bodySize`: the farthest of the
body's joint anchors (its own and its children's) and of its geoms' far sides
from its centre of mass. `<statistic extent=>` replaces the result.

⚠ A PLANE'S RADIUS IS NOT ITS BOUND. `geom_rbound` is 0 for a plane and
`setStat` then takes a tenth of its larger half-size, or 0.01 when it is
infinite in both directions. The model here keeps 1e10 for a plane (its
broad-phase sentinel), so the plane is special-cased, not read.

⚠ A MESH THE MODEL DID NOT LOAD IS READ HERE. The builder skips a mesh that
neither collides, nor gives its body its inertia, nor is seen by rays (the
visual meshes of a robot with `<inertial>` on every body, a room's furniture):
such a geom keeps its declared frame and a placeholder radius. MuJoCo compiles
every mesh: the geom sits at the mesh's centre of mass, turned to its
principal axes, and its radius is the corner of the mesh's bounding box in
that frame. So those meshes are read from their files here, once per asset.
That is the cost of this function on a scene of many visual meshes, and why
it is called when a window asks for it and not at every model build.

Not handled: flex and skin vertices (MuJoCo adds them to the box and to
`bodySize`).
"""

from std.math import sqrt

from ..constants import GEOM_PLANE, GEOM_MESH
from ..parser.flat_model import FlatModelDef
from .mesh_inertia import mesh_tris_from_file, mesh_legacy_inertia
from ..fields import Model
from ..fields.dims import DimsLike
from ..gpu.constants import (
    MODEL_BODY_SIZE,
    BODY_IDX_POS_X,
    BODY_IDX_QUAT_X,
    BODY_IDX_QUAT_W,
    BODY_IDX_PARENT,
    BODY_IDX_IPOS_X,
    MODEL_JOINT_SIZE,
    JOINT_IDX_BODY_ID,
    JOINT_IDX_POS_X,
    MODEL_GEOM_SIZE,
    GEOM_IDX_TYPE,
    GEOM_IDX_BODY,
    GEOM_IDX_POS_X,
    GEOM_IDX_HALF_X,
    GEOM_IDX_HALF_Y,
    GEOM_IDX_RBOUND,
    GEOM_IDX_MESH_ID,
    MODEL_SITE_SIZE,
    SITE_IDX_BODY,
    SITE_IDX_POS_X,
)


def _rotate(qx: Float64, qy: Float64, qz: Float64, qw: Float64, v: List[Float64], at: Int) -> List[Float64]:
    """`v[at..at+3]` turned by the unit quaternion (x, y, z, w)."""
    var x = v[at]
    var y = v[at + 1]
    var z = v[at + 2]
    # t = 2 q x v ; v' = v + w t + q x t
    var tx = 2.0 * (qy * z - qz * y)
    var ty = 2.0 * (qz * x - qx * z)
    var tz = 2.0 * (qx * y - qy * x)
    var out = List[Float64]()
    out.append(x + qw * tx + (qy * tz - qz * ty))
    out.append(y + qw * ty + (qz * tx - qx * tz))
    out.append(z + qw * tz + (qx * ty - qy * tx))
    return out^


def _dist(a: List[Float64], ai: Int, b: List[Float64], bi: Int) -> Float64:
    var dx = a[ai] - b[bi]
    var dy = a[ai + 1] - b[bi + 1]
    var dz = a[ai + 2] - b[bi + 2]
    return sqrt(dx * dx + dy * dy + dz * dz)


def _mesh_frame_and_bound(
    path: String, sx: Float64, sy: Float64, sz: Float64,
    rpx: Float64, rpy: Float64, rpz: Float64, rqw: Float64, rqx: Float64, rqy: Float64, rqz: Float64,
    shell: Bool,
) raises -> List[Float64]:
    """A mesh as MuJoCo compiles it: its centre of mass (3), its principal
    axes as a quaternion x y z w (4), and `mjCGeom::GetRBound`'s mesh case (1):
    the corner of the vertices' bounding box about that centre, in those axes."""
    var tris = mesh_tris_from_file[DType.float64](path, sx, sy, sz, rpx, rpy, rpz, rqw, rqx, rqy, rqz)
    var mi = mesh_legacy_inertia[DType.float64](tris, len(tris) // 9, shell)
    var out = List[Float64]()
    out.append(Float64(mi.com_x))
    out.append(Float64(mi.com_y))
    out.append(Float64(mi.com_z))
    out.append(Float64(mi.qx))
    out.append(Float64(mi.qy))
    out.append(Float64(mi.qz))
    out.append(Float64(mi.qw))
    var far = List[Float64](length=3, fill=0.0)
    var v = List[Float64](length=3, fill=0.0)
    for i in range(len(tris) // 3):
        for k in range(3):
            v[k] = Float64(tris[i * 3 + k]) - out[k]
        # into the mesh frame: the inverse turn
        var p = _rotate(-out[3], -out[4], -out[5], out[6], v, 0)
        for k in range(3):
            var a = p[k] if p[k] >= 0.0 else -p[k]
            if a > far[k]:
                far[k] = a
    out.append(sqrt(far[0] * far[0] + far[1] * far[1] + far[2] * far[2]))
    return out^


def _grow(mut lo: List[Float64], mut hi: List[Float64], p: List[Float64], at: Int, radius: Float64):
    """`updateBox`: widen the box by a sphere."""
    for k in range(3):
        if p[at + k] - radius < lo[k]:
            lo[k] = p[at + k] - radius
        if p[at + k] + radius > hi[k]:
            hi[k] = p[at + k] + radius


def model_stat_extent[DTYPE: DType, D: DimsLike](m: Model[DTYPE, D], fmd: FlatModelDef) raises -> Float64:
    """MuJoCo's `stat.extent` of the model `m` built from `fmd`. See the module header."""
    if fmd.stat_extent > 0.0:
        return fmd.stat_extent
    # a mesh asset's own frame and bound, read once: centre (3), quaternion
    # x y z w (4), radius (1); empty until asked for
    var mesh_frame = List[List[Float64]]()
    for _ in range(fmd.num_mesh_assets):
        mesh_frame.append(List[Float64]())
    var nbody = m.dims.get_nbody()
    var njoint = m.dims.get_njoint()
    var ngeom = m.dims.get_ngeom()
    var nsite = m.dims.get_nsite()

    # the body frames at qpos0: each body's own pose composed onto its parent's
    # (a joint at its reference adds nothing; a free body's qpos0 IS its pose)
    var xpos = List[Float64](length=nbody * 3, fill=0.0)
    var xquat = List[Float64](length=nbody * 4, fill=0.0)   # x y z w
    var xipos = List[Float64](length=nbody * 3, fill=0.0)
    var parent = List[Int](length=nbody, fill=0)
    if nbody > 0:
        xquat[3] = 1.0
    for b in range(1, nbody):
        var o = b * MODEL_BODY_SIZE
        var p = Int(m.bodies.data[o + BODY_IDX_PARENT])
        if p < 0:
            p = 0
        parent[b] = p
        var local = List[Float64]()
        for k in range(3):
            local.append(Float64(m.bodies.data[o + BODY_IDX_POS_X + k]))
        var px = xquat[p * 4]
        var py = xquat[p * 4 + 1]
        var pz = xquat[p * 4 + 2]
        var pw = xquat[p * 4 + 3]
        var r = _rotate(px, py, pz, pw, local, 0)
        for k in range(3):
            xpos[b * 3 + k] = xpos[p * 3 + k] + r[k]
        var lx = Float64(m.bodies.data[o + BODY_IDX_QUAT_X])
        var ly = Float64(m.bodies.data[o + BODY_IDX_QUAT_X + 1])
        var lz = Float64(m.bodies.data[o + BODY_IDX_QUAT_X + 2])
        var lw = Float64(m.bodies.data[o + BODY_IDX_QUAT_W])
        # parent * local
        xquat[b * 4] = pw * lx + px * lw + py * lz - pz * ly
        xquat[b * 4 + 1] = pw * ly - px * lz + py * lw + pz * lx
        xquat[b * 4 + 2] = pw * lz + px * ly - py * lx + pz * lw
        xquat[b * 4 + 3] = pw * lw - px * lx - py * ly - pz * lz
        var ip = List[Float64]()
        for k in range(3):
            ip.append(Float64(m.bodies.data[o + BODY_IDX_IPOS_X + k]))
        var ri = _rotate(xquat[b * 4], xquat[b * 4 + 1], xquat[b * 4 + 2], xquat[b * 4 + 3], ip, 0)
        for k in range(3):
            xipos[b * 3 + k] = xpos[b * 3 + k] + ri[k]

    var lo = List[Float64](length=3, fill=1e10)
    var hi = List[Float64](length=3, fill=-1e10)

    for b in range(1, nbody):
        _grow(lo, hi, xpos, b * 3, 0.0)
        _grow(lo, hi, xipos, b * 3, 0.0)

    # joint anchors, kept for `bodySize`
    var anchor = List[Float64](length=njoint * 3, fill=0.0)
    var jbody = List[Int](length=njoint, fill=0)
    for j in range(njoint):
        var o = j * MODEL_JOINT_SIZE
        var b = Int(m.joints.data[o + JOINT_IDX_BODY_ID])
        if b < 0:
            b = 0
        jbody[j] = b
        var local = List[Float64]()
        for k in range(3):
            local.append(Float64(m.joints.data[o + JOINT_IDX_POS_X + k]))
        var r = _rotate(xquat[b * 4], xquat[b * 4 + 1], xquat[b * 4 + 2], xquat[b * 4 + 3], local, 0)
        for k in range(3):
            anchor[j * 3 + k] = xpos[b * 3 + k] + r[k]
        _grow(lo, hi, anchor, j * 3, 0.0)

    for s in range(nsite):
        var o = s * MODEL_SITE_SIZE
        var b = Int(m.sites.data[o + SITE_IDX_BODY])
        if b < 0:
            b = 0
        var local = List[Float64]()
        for k in range(3):
            local.append(Float64(m.sites.data[o + SITE_IDX_POS_X + k]))
        var r = _rotate(xquat[b * 4], xquat[b * 4 + 1], xquat[b * 4 + 2], xquat[b * 4 + 3], local, 0)
        var w = List[Float64]()
        for k in range(3):
            w.append(xpos[b * 3 + k] + r[k])
        _grow(lo, hi, w, 0, 0.0)

    # geoms; `body_size[b]` gathers `bodySize`'s second loop on the way
    var body_size = List[Float64](length=nbody, fill=0.0)
    for g in range(ngeom):
        var o = g * MODEL_GEOM_SIZE
        var b = Int(m.geoms.data[o + GEOM_IDX_BODY])
        if b < 0:
            b = 0
        var local = List[Float64]()
        for k in range(3):
            local.append(Float64(m.geoms.data[o + GEOM_IDX_POS_X + k]))
        var rbound = Float64(m.geoms.data[o + GEOM_IDX_RBOUND])
        if (
            Int(m.geoms.data[o + GEOM_IDX_TYPE]) == GEOM_MESH
            and Int(m.geoms.data[o + GEOM_IDX_MESH_ID]) < 0
            and g < len(fmd.geoms)
            and fmd.geoms[g].mesh_id >= 0
            and fmd.geoms[g].mesh_filename.byte_length() > 0
        ):
            # a mesh the model did not load: its frame and bound from the file
            var gd = fmd.geoms[g]
            if len(mesh_frame[gd.mesh_id]) == 0:
                mesh_frame[gd.mesh_id] = _mesh_frame_and_bound(gd.mesh_filename, gd.mesh_scale_x, gd.mesh_scale_y, gd.mesh_scale_z,
                                                               gd.mesh_ref_pos_x, gd.mesh_ref_pos_y, gd.mesh_ref_pos_z,
                                                               gd.mesh_ref_quat_w, gd.mesh_ref_quat_x, gd.mesh_ref_quat_y,
                                                               gd.mesh_ref_quat_z, gd.mesh_inertia_shell)
            # The geom's DECLARED frame, then the mesh's centre in it. ⚠ Not the
            # model's pose of the geom: the builder has already composed the
            # mesh frame into it when the mesh gives its body its inertia, and
            # has not otherwise.
            var off = _rotate(gd.quat_x, gd.quat_y, gd.quat_z, gd.quat_w, mesh_frame[gd.mesh_id], 0)
            local[0] = gd.pos_x + off[0]
            local[1] = gd.pos_y + off[1]
            local[2] = gd.pos_z + off[2]
            rbound = mesh_frame[gd.mesh_id][7]
        var r = _rotate(xquat[b * 4], xquat[b * 4 + 1], xquat[b * 4 + 2], xquat[b * 4 + 3], local, 0)
        var w = List[Float64]()
        for k in range(3):
            w.append(xpos[b * 3 + k] + r[k])
        var mj_rbound = rbound          # MuJoCo's `geom_rbound`: 0 for a plane
        if Int(m.geoms.data[o + GEOM_IDX_TYPE]) == GEOM_PLANE:
            mj_rbound = 0.0
            var sx = Float64(m.geoms.data[o + GEOM_IDX_HALF_X])
            var sy = Float64(m.geoms.data[o + GEOM_IDX_HALF_Y])
            if sx != 0.0 or sy != 0.0:
                rbound = (sx if sx > sy else sy) * 0.1
            else:
                rbound = 0.01
        _grow(lo, hi, w, 0, rbound)
        if b >= 1 and mj_rbound > 0.0:
            var reach = mj_rbound + _dist(xipos, b * 3, w, 0)
            if reach > body_size[b]:
                body_size[b] = reach

    var extent = 0.0
    # any axis (4.2, `3ede55dbd`; until then a model flat in x had no size)
    if hi[0] > lo[0] or hi[1] > lo[1] or hi[2] > lo[2]:
        extent = hi[0] - lo[0]
        if hi[1] - lo[1] > extent:
            extent = hi[1] - lo[1]
        if hi[2] - lo[2] > extent:
            extent = hi[2] - lo[2]
        if extent < 1e-5:
            extent = 1e-5

    # `bodySize`'s first loop: the farthest joint anchor, the body's own joints
    # and its children's
    if nbody > 1:
        for j in range(njoint):
            var b = jbody[j]
            var dj = _dist(xipos, b * 3, anchor, j * 3)
            if b >= 1 and dj > body_size[b]:
                body_size[b] = dj
            var p = parent[b]
            var dp = _dist(xipos, p * 3, anchor, j * 3)
            if p >= 1 and dp > body_size[p]:
                body_size[p] = dp
        var meansize = 0.0
        for b in range(1, nbody):
            var sz = body_size[b] if body_size[b] > 1e-5 else 1e-5
            meansize += sz / Float64(nbody - 1)
        if 2.0 * meansize > extent:
            extent = 2.0 * meansize
    return extent
