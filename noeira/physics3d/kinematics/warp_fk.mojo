"""Forward kinematics on one warp (NVIDIA).

`forward_kinematics` on the device (`PARALLEL`) is a block of `nv` threads
that meets at a barrier for every level of the body tree; each thread derives
the levels from the parent column, each body scans the joint table for its
joints, and a body reads its parent's pose, its own row, its joints' rows and
its coordinates from global memory, level after level: 207 us a launch at
4,096 worlds of the G1 on an RTX 5090.

Here a world is one warp, the lane of body `b` computes `b`, and what a level
reads is in shared memory before the first level starts: the body rows, the
joint rows, `qpos`, and each body's level and joint range. A level is then
the pose arithmetic, seven words read and ten written in shared memory, and a
synchronisation of the warp.

The arithmetic is `forward_kinematics._fk_body`'s, operation for operation
(a body without a joint is the same code with an empty joint loop).

`LANE_DR` as in `forward_kinematics`: each lane's offsets of the bodies'
centres of mass (`d.lane_dr`, `constraints/lane_dr.mojo`), added when the
body rows are copied.

`kinematics_warp` goes on in the same launch with what the poses feed, both
of them a launch of their own otherwise (28 and 20 us at 4,096 worlds of the
G1):

  - the subtrees' centres of mass (`subtree_com.compute_subtree_com`): the
    lane of body `b` adds `m x` over the bodies under `b`, through a mask of
    each body's ancestors, in place of a pass from the leaves that hands a
    child's sum to its parent. The two orders agree to rounding;
  - `cdof` (`cdof.compute_cdof`), which that pass computes by walking every
    body's joints a second time: the walk above keeps each joint's world
    axis and anchor as it meets them, and a lane a joint writes the joint's
    rows once the root's centre of mass is known.
    ⚠ ONE DIFFERENCE, on a body that has a joint AFTER a ball or a free
    joint (no model in the tree): `cdof._cdof_body` does not move its frame
    past a ball, and reads a free joint's quaternion in the wrong order;
    the walk here is `_fk_body`'s, which does both as MuJoCo does.

`fk_vel_warp` goes on with the bodies' velocities instead
(`forward_kinematics.compute_body_velocities`): what an environment refreshes
after the last substep, when its hooks read poses and velocities in sync with
the integrated state. It writes neither `subtree_com` nor `cdof`: hooks read
the former as the substep left it.
"""

from max.gpu import thread_idx, block_idx, WARP_SIZE
from layout import TileTensor, TensorLayout
from max.gpu.memory import AddressSpace
from max.gpu.host import DeviceContext
from noeira.core.tiles import Tile, SharedTile, shared_tile

from ..dynamics.warp_chol import wsync, sh
from .quat_math import (
    gpu_quat_mul,
    gpu_quat_rotate,
    gpu_quat_normalize,
    gpu_axis_angle_to_quat,
)
from ..joint_types import JNT_FREE, JNT_BALL, JNT_SLIDE, JNT_HINGE
from ..fields import Data, Model, DynamicsScratch, DimsLike
from .forward_kinematics import _lane_dr_ptr
from ..gpu.constants import (
    MODEL_BODY_SIZE,
    BODY_IDX_MOCAP,
    BODY_IDX_MASS,
    BODY_IDX_ROOTID,
    MODEL_JOINT_SIZE,
    MODEL_SITE_SIZE,
    BODY_IDX_PARENT,
    BODY_IDX_POS_X,
    BODY_IDX_POS_Y,
    BODY_IDX_POS_Z,
    BODY_IDX_QUAT_X,
    BODY_IDX_QUAT_Y,
    BODY_IDX_QUAT_Z,
    BODY_IDX_QUAT_W,
    BODY_IDX_IPOS_X,
    BODY_IDX_IPOS_Y,
    BODY_IDX_IPOS_Z,
    JOINT_IDX_TYPE,
    JOINT_IDX_BODY_ID,
    JOINT_IDX_QPOS_ADR,
    JOINT_IDX_DOF_ADR,
    JOINT_IDX_POS_X,
    JOINT_IDX_POS_Y,
    JOINT_IDX_POS_Z,
    JOINT_IDX_AXIS_X,
    JOINT_IDX_AXIS_Y,
    JOINT_IDX_AXIS_Z,
    JOINT_IDX_QPOS0,
    SITE_IDX_BODY,
    SITE_IDX_POS_X,
    SITE_IDX_POS_Y,
    SITE_IDX_POS_Z,
)

# A body's row in shared memory: pos (3), quat x y z w (4), ipos (3), mocap.
comptime _BW: Int = 11
# A joint's: type, qpos address, axis (3), pos (3), qpos0.
comptime _JW: Int = 9
# A body's pose in shared memory: xpos (3), xquat x y z w (4), xipos (3).
comptime WARP_FK_POSE: Int = 10
# What the walk keeps of a joint, in the frame as the joint finds it: its
# world axis (3; a hinge, a slide) and its world anchor (3; a hinge, a ball).
comptime WARP_FK_AXIS: Int = 6


@always_inline
def _fk_warp_env[
    DTYPE: DType, NQ: Int, NBODY: Int, NJOINT: Int, BATCH: Int, LANE_DR: Bool,
    AXES: Bool, LA: TensorLayout,
](
    env: Int,
    lane: Int,
    qpos: Tile[DTYPE, BATCH, NQ],
    bodies: Tile[DTYPE, NBODY, MODEL_BODY_SIZE],
    joints: Tile[DTYPE, NJOINT, MODEL_JOINT_SIZE],
    xpos: Tile[DTYPE, BATCH, NBODY * 3],
    xquat: Tile[DTYPE, BATCH, NBODY * 4],
    xipos: Tile[DTYPE, BATCH, NBODY * 3],
    lane_dr: Pointer[Scalar[DTYPE], MutAnyOrigin],
    pose_sh: SharedTile[DTYPE, NBODY * WARP_FK_POSE],
    axis_sh: TileTensor[
        DTYPE, LA, MutAnyOrigin, address_space=AddressSpace.shared
    ],
):
    """A world's body poses, into `xpos` / `xquat` / `xipos` and into
    `pose_sh` (`WARP_FK_POSE` words a body), which the warp can read on
    return. With `AXES`, each joint's world axis and anchor into `axis_sh`
    (`WARP_FK_AXIS` words a joint; not touched otherwise). Every lane of the
    warp calls it."""
    comptime BODY_ROUNDS = (NBODY + WARP_SIZE - 1) // WARP_SIZE
    comptime JOINT_ROUNDS = (NJOINT + WARP_SIZE - 1) // WARP_SIZE
    comptime Q_ROUNDS = (NQ + WARP_SIZE - 1) // WARP_SIZE
    var par_sh = shared_tile[DType.int32, NBODY]()
    var lvl_sh = shared_tile[DType.int32, NBODY]()
    var jlo_sh = shared_tile[DType.int32, NBODY]()
    var jhi_sh = shared_tile[DType.int32, NBODY]()
    var jbody_sh = shared_tile[DType.int32, NJOINT]()
    var bd_sh = shared_tile[DTYPE, NBODY * _BW]()
    var jn_sh = shared_tile[DTYPE, NJOINT * _JW]()
    var q_sh = shared_tile[DTYPE, NQ]()

    # ── load ────────────────────────────────────────────────────────────────
    comptime for r in range(BODY_ROUNDS):
        var b = lane + r * WARP_SIZE
        if b < NBODY:
            var o = b * _BW
            par_sh[b] = Int32(
                Int(rebind[Scalar[DTYPE]](bodies[b, BODY_IDX_PARENT]))
            )
            bd_sh[o + 0] = rebind[Scalar[DTYPE]](bodies[b, BODY_IDX_POS_X])
            bd_sh[o + 1] = rebind[Scalar[DTYPE]](bodies[b, BODY_IDX_POS_Y])
            bd_sh[o + 2] = rebind[Scalar[DTYPE]](bodies[b, BODY_IDX_POS_Z])
            bd_sh[o + 3] = rebind[Scalar[DTYPE]](bodies[b, BODY_IDX_QUAT_X])
            bd_sh[o + 4] = rebind[Scalar[DTYPE]](bodies[b, BODY_IDX_QUAT_Y])
            bd_sh[o + 5] = rebind[Scalar[DTYPE]](bodies[b, BODY_IDX_QUAT_Z])
            bd_sh[o + 6] = rebind[Scalar[DTYPE]](bodies[b, BODY_IDX_QUAT_W])
            var ipx = rebind[Scalar[DTYPE]](bodies[b, BODY_IDX_IPOS_X])
            var ipy = rebind[Scalar[DTYPE]](bodies[b, BODY_IDX_IPOS_Y])
            var ipz = rebind[Scalar[DTYPE]](bodies[b, BODY_IDX_IPOS_Z])
            comptime if LANE_DR:
                # this lane's centre-of-mass offset
                var dro = (env * NBODY + b) * 4 + 1
                ipx += lane_dr[unsafe_offset=dro]
                ipy += lane_dr[unsafe_offset=dro + 1]
                ipz += lane_dr[unsafe_offset=dro + 2]
            bd_sh[o + 7] = ipx
            bd_sh[o + 8] = ipy
            bd_sh[o + 9] = ipz
            bd_sh[o + 10] = rebind[Scalar[DTYPE]](bodies[b, BODY_IDX_MOCAP])
    comptime for r in range(JOINT_ROUNDS):
        var j = lane + r * WARP_SIZE
        if j < NJOINT:
            var o = j * _JW
            jbody_sh[j] = Int32(
                Int(rebind[Scalar[DTYPE]](joints[j, JOINT_IDX_BODY_ID]))
            )
            jn_sh[o + 0] = rebind[Scalar[DTYPE]](joints[j, JOINT_IDX_TYPE])
            jn_sh[o + 1] = rebind[Scalar[DTYPE]](joints[j, JOINT_IDX_QPOS_ADR])
            jn_sh[o + 2] = rebind[Scalar[DTYPE]](joints[j, JOINT_IDX_AXIS_X])
            jn_sh[o + 3] = rebind[Scalar[DTYPE]](joints[j, JOINT_IDX_AXIS_Y])
            jn_sh[o + 4] = rebind[Scalar[DTYPE]](joints[j, JOINT_IDX_AXIS_Z])
            jn_sh[o + 5] = rebind[Scalar[DTYPE]](joints[j, JOINT_IDX_POS_X])
            jn_sh[o + 6] = rebind[Scalar[DTYPE]](joints[j, JOINT_IDX_POS_Y])
            jn_sh[o + 7] = rebind[Scalar[DTYPE]](joints[j, JOINT_IDX_POS_Z])
            jn_sh[o + 8] = rebind[Scalar[DTYPE]](joints[j, JOINT_IDX_QPOS0])
    comptime for r in range(Q_ROUNDS):
        var i = lane + r * WARP_SIZE
        if i < NQ:
            q_sh[i] = rebind[Scalar[DTYPE]](qpos[env, i])
    # the world: the identity, at the origin
    if lane == 0:
        comptime for k in range(WARP_FK_POSE):
            pose_sh[k] = Scalar[DTYPE](1 if k == 6 else 0)
        comptime for k in range(3):
            xpos[env, k] = Scalar[DTYPE](0)
            xipos[env, k] = Scalar[DTYPE](0)
        comptime for k in range(4):
            xquat[env, k] = Scalar[DTYPE](1 if k == 3 else 0)
    wsync()

    # ── each body's level, and a range of the joint table holding its
    #    joints (exactly them when they are one run, as MuJoCo orders them) ──
    comptime for r in range(BODY_ROUNDS):
        var b = lane + r * WARP_SIZE
        if b < NBODY:
            var lvl = 0
            var p = b
            for _ in range(NBODY):
                if p <= 0:
                    break
                p = Int(sh(par_sh, p))
                lvl += 1
            lvl_sh[b] = Int32(lvl)
            var lo = NJOINT
            var hi = 0
            for j in range(NJOINT):
                if Int(sh(jbody_sh, j)) == b:
                    if j < lo:
                        lo = j
                    hi = j + 1
            jlo_sh[b] = Int32(lo)
            jhi_sh[b] = Int32(hi)
    wsync()
    var max_level = 0
    for b in range(NBODY):
        var l = Int(sh(lvl_sh, b))
        if l > max_level:
            max_level = l

    # ── the levels ──────────────────────────────────────────────────────────
    for lvl in range(1, max_level + 1):
        comptime for r in range(BODY_ROUNDS):
            var b = lane + r * WARP_SIZE
            if b < NBODY:
                if Int(sh(lvl_sh, b)) == lvl:
                    var o = b * _BW
                    var po = b * WARP_FK_POSE
                    if sh(bd_sh, o + 10) != 0:
                        # A mocap body: its pose is an input, set before the
                        # step. Its children read it like ky other.
                        comptime for k in range(3):
                            pose_sh[po + k] = rebind[Scalar[DTYPE]](
                                xpos[env, b * 3 + k]
                            )
                            pose_sh[po + 7 + k] = rebind[Scalar[DTYPE]](
                                xipos[env, b * 3 + k]
                            )
                        comptime for k in range(4):
                            pose_sh[po + 3 + k] = rebind[Scalar[DTYPE]](
                                xquat[env, b * 4 + k]
                            )
                    else:
                        var pp = Int(sh(par_sh, b)) * WARP_FK_POSE
                        var cpx = sh(pose_sh, pp + 0)
                        var cpy = sh(pose_sh, pp + 1)
                        var cpz = sh(pose_sh, pp + 2)
                        var cqx = sh(pose_sh, pp + 3)
                        var cqy = sh(pose_sh, pp + 4)
                        var cqz = sh(pose_sh, pp + 5)
                        var cqw = sh(pose_sh, pp + 6)
                        var origin = gpu_quat_rotate(
                            cqx, cqy, cqz, cqw,
                            sh(bd_sh, o + 0), sh(bd_sh, o + 1), sh(bd_sh, o + 2),
                        )
                        cpx += origin[0]
                        cpy += origin[1]
                        cpz += origin[2]
                        var pre = gpu_quat_mul(
                            cqx, cqy, cqz, cqw,
                            sh(bd_sh, o + 3), sh(bd_sh, o + 4),
                            sh(bd_sh, o + 5), sh(bd_sh, o + 6),
                        )
                        cqx = pre[0]
                        cqy = pre[1]
                        cqz = pre[2]
                        cqw = pre[3]
                        var jlo = Int(sh(jlo_sh, b))
                        var jhi = Int(sh(jhi_sh, b))
                        for j in range(jlo, jhi):
                            if Int(sh(jbody_sh, j)) != b:
                                continue
                            var jo = j * _JW
                            var jt = Int(sh(jn_sh, jo + 0))
                            var qa = Int(sh(jn_sh, jo + 1))
                            if jt == JNT_FREE:
                                # tx ty tz, then the quaternion w x y z
                                cpx = sh(q_sh, qa + 0)
                                cpy = sh(q_sh, qa + 1)
                                cpz = sh(q_sh, qa + 2)
                                var fq = gpu_quat_normalize(
                                    sh(q_sh, qa + 4), sh(q_sh, qa + 5),
                                    sh(q_sh, qa + 6), sh(q_sh, qa + 3),
                                )
                                cqx = fq[0]
                                cqy = fq[1]
                                cqz = fq[2]
                                cqw = fq[3]
                            elif jt == JNT_HINGE:
                                var angle = sh(q_sh, qa) - sh(jn_sh, jo + 8)
                                var jx = sh(jn_sh, jo + 5)
                                var jy = sh(jn_sh, jo + 6)
                                var jz = sh(jn_sh, jo + 7)
                                var off = gpu_quat_rotate(
                                    cqx, cqy, cqz, cqw, jx, jy, jz
                                )
                                var kx = cpx + off[0]
                                var ky = cpy + off[1]
                                var kz = cpz + off[2]
                                var aw = gpu_quat_rotate(
                                    cqx, cqy, cqz, cqw,
                                    sh(jn_sh, jo + 2), sh(jn_sh, jo + 3),
                                    sh(jn_sh, jo + 4),
                                )
                                comptime if AXES:
                                    axis_sh[j * WARP_FK_AXIS + 0] = aw[0]
                                    axis_sh[j * WARP_FK_AXIS + 1] = aw[1]
                                    axis_sh[j * WARP_FK_AXIS + 2] = aw[2]
                                    axis_sh[j * WARP_FK_AXIS + 3] = kx
                                    axis_sh[j * WARP_FK_AXIS + 4] = ky
                                    axis_sh[j * WARP_FK_AXIS + 5] = kz
                                var hq = gpu_axis_angle_to_quat(
                                    aw[0], aw[1], aw[2], angle
                                )
                                var nq = gpu_quat_mul(
                                    hq[0], hq[1], hq[2], hq[3],
                                    cqx, cqy, cqz, cqw,
                                )
                                cqx = nq[0]
                                cqy = nq[1]
                                cqz = nq[2]
                                cqw = nq[3]
                                var back = gpu_quat_rotate(
                                    cqx, cqy, cqz, cqw, -jx, -jy, -jz
                                )
                                cpx = kx + back[0]
                                cpy = ky + back[1]
                                cpz = kz + back[2]
                            elif jt == JNT_SLIDE:
                                var disp = sh(q_sh, qa) - sh(jn_sh, jo + 8)
                                var aw = gpu_quat_rotate(
                                    cqx, cqy, cqz, cqw,
                                    sh(jn_sh, jo + 2), sh(jn_sh, jo + 3),
                                    sh(jn_sh, jo + 4),
                                )
                                comptime if AXES:
                                    axis_sh[j * WARP_FK_AXIS + 0] = aw[0]
                                    axis_sh[j * WARP_FK_AXIS + 1] = aw[1]
                                    axis_sh[j * WARP_FK_AXIS + 2] = aw[2]
                                cpx += aw[0] * disp
                                cpy += aw[1] * disp
                                cpz += aw[2] * disp
                            elif jt == JNT_BALL:
                                # the quaternion w x y z, a rotation in the
                                # child's frame: the running frame FIRST
                                var bq = gpu_quat_normalize(
                                    sh(q_sh, qa + 1), sh(q_sh, qa + 2),
                                    sh(q_sh, qa + 3), sh(q_sh, qa + 0),
                                )
                                var jx = sh(jn_sh, jo + 5)
                                var jy = sh(jn_sh, jo + 6)
                                var jz = sh(jn_sh, jo + 7)
                                var off = gpu_quat_rotate(
                                    cqx, cqy, cqz, cqw, jx, jy, jz
                                )
                                var kx = cpx + off[0]
                                var ky = cpy + off[1]
                                var kz = cpz + off[2]
                                comptime if AXES:
                                    axis_sh[j * WARP_FK_AXIS + 3] = kx
                                    axis_sh[j * WARP_FK_AXIS + 4] = ky
                                    axis_sh[j * WARP_FK_AXIS + 5] = kz
                                var nq = gpu_quat_mul(
                                    cqx, cqy, cqz, cqw,
                                    bq[0], bq[1], bq[2], bq[3],
                                )
                                cqx = nq[0]
                                cqy = nq[1]
                                cqz = nq[2]
                                cqw = nq[3]
                                var back = gpu_quat_rotate(
                                    cqx, cqy, cqz, cqw, -jx, -jy, -jz
                                )
                                cpx = kx + back[0]
                                cpy = ky + back[1]
                                cpz = kz + back[2]
                        var q = gpu_quat_normalize(cqx, cqy, cqz, cqw)
                        var ip = gpu_quat_rotate(
                            q[0], q[1], q[2], q[3],
                            sh(bd_sh, o + 7), sh(bd_sh, o + 8), sh(bd_sh, o + 9),
                        )
                        var cx = cpx + ip[0]
                        var cy = cpy + ip[1]
                        var cz = cpz + ip[2]
                        pose_sh[po + 0] = cpx
                        pose_sh[po + 1] = cpy
                        pose_sh[po + 2] = cpz
                        pose_sh[po + 3] = q[0]
                        pose_sh[po + 4] = q[1]
                        pose_sh[po + 5] = q[2]
                        pose_sh[po + 6] = q[3]
                        pose_sh[po + 7] = cx
                        pose_sh[po + 8] = cy
                        pose_sh[po + 9] = cz
                        xpos[env, b * 3 + 0] = cpx
                        xpos[env, b * 3 + 1] = cpy
                        xpos[env, b * 3 + 2] = cpz
                        xquat[env, b * 4 + 0] = q[0]
                        xquat[env, b * 4 + 1] = q[1]
                        xquat[env, b * 4 + 2] = q[2]
                        xquat[env, b * 4 + 3] = q[3]
                        xipos[env, b * 3 + 0] = cx
                        xipos[env, b * 3 + 1] = cy
                        xipos[env, b * 3 + 2] = cz
        wsync()


def _fk_warp_kernel[
    DTYPE: DType, NQ: Int, NBODY: Int, NJOINT: Int, BATCH: Int, LANE_DR: Bool
](
    qpos: Tile[DTYPE, BATCH, NQ],
    bodies: Tile[DTYPE, NBODY, MODEL_BODY_SIZE],
    joints: Tile[DTYPE, NJOINT, MODEL_JOINT_SIZE],
    xpos: Tile[DTYPE, BATCH, NBODY * 3],
    xquat: Tile[DTYPE, BATCH, NBODY * 4],
    xipos: Tile[DTYPE, BATCH, NBODY * 3],
    lane_dr: Pointer[Scalar[DTYPE], MutAnyOrigin],
):
    var env = Int(block_idx.x)
    var lane = Int(thread_idx.x)
    if env >= BATCH:
        return
    var pose_sh = shared_tile[DTYPE, NBODY * WARP_FK_POSE]()
    var axis_sh = shared_tile[DTYPE, 1]()
    _fk_warp_env[DTYPE, NQ, NBODY, NJOINT, BATCH, LANE_DR, False](
        env, lane, qpos, bodies, joints, xpos, xquat, xipos, lane_dr, pose_sh,
        axis_sh,
    )


def _fk_warp_sites_kernel[
    DTYPE: DType, NQ: Int, NBODY: Int, NJOINT: Int, NSITE: Int, BATCH: Int,
    LANE_DR: Bool,
](
    qpos: Tile[DTYPE, BATCH, NQ],
    bodies: Tile[DTYPE, NBODY, MODEL_BODY_SIZE],
    joints: Tile[DTYPE, NJOINT, MODEL_JOINT_SIZE],
    sites: Tile[DTYPE, NSITE, MODEL_SITE_SIZE],
    xpos: Tile[DTYPE, BATCH, NBODY * 3],
    xquat: Tile[DTYPE, BATCH, NBODY * 4],
    xipos: Tile[DTYPE, BATCH, NBODY * 3],
    site_xpos: Tile[DTYPE, BATCH, NSITE * 3],
    lane_dr: Pointer[Scalar[DTYPE], MutAnyOrigin],
):
    var env = Int(block_idx.x)
    var lane = Int(thread_idx.x)
    if env >= BATCH:
        return
    var pose_sh = shared_tile[DTYPE, NBODY * WARP_FK_POSE]()
    var axis_sh = shared_tile[DTYPE, 1]()
    _fk_warp_env[DTYPE, NQ, NBODY, NJOINT, BATCH, LANE_DR, False](
        env, lane, qpos, bodies, joints, xpos, xquat, xipos, lane_dr, pose_sh,
        axis_sh,
    )
    _sites_warp_env[DTYPE, NBODY, NSITE, BATCH](
        env, lane, sites, site_xpos, pose_sh
    )


@always_inline
def _sites_warp_env[
    DTYPE: DType, NBODY: Int, NSITE: Int, BATCH: Int
](
    env: Int,
    lane: Int,
    sites: Tile[DTYPE, NSITE, MODEL_SITE_SIZE],
    site_xpos: Tile[DTYPE, BATCH, NSITE * 3],
    pose_sh: SharedTile[DTYPE, NBODY * WARP_FK_POSE],
):
    """site_xpos = xpos[body] + rotate(site_pos, xquat[body]), a lane a
    site, from the poses `_fk_warp_env` left in shared memory."""
    comptime SITE_ROUNDS = (NSITE + WARP_SIZE - 1) // WARP_SIZE
    comptime for r in range(SITE_ROUNDS):
        var s = lane + r * WARP_SIZE
        if s < NSITE:
            var po = Int(
                rebind[Scalar[DTYPE]](sites[s, SITE_IDX_BODY])
            ) * WARP_FK_POSE
            var rot = gpu_quat_rotate(
                sh(pose_sh, po + 3), sh(pose_sh, po + 4), sh(pose_sh, po + 5),
                sh(pose_sh, po + 6),
                rebind[Scalar[DTYPE]](sites[s, SITE_IDX_POS_X]),
                rebind[Scalar[DTYPE]](sites[s, SITE_IDX_POS_Y]),
                rebind[Scalar[DTYPE]](sites[s, SITE_IDX_POS_Z]),
            )
            site_xpos[env, s * 3 + 0] = sh(pose_sh, po + 0) + rot[0]
            site_xpos[env, s * 3 + 1] = sh(pose_sh, po + 1) + rot[1]
            site_xpos[env, s * 3 + 2] = sh(pose_sh, po + 2) + rot[2]


@always_inline
def _com_cdof_warp_env[
    DTYPE: DType, NV: Int, NBODY: Int, NJOINT: Int, BATCH: Int
](
    env: Int,
    lane: Int,
    bodies: Tile[DTYPE, NBODY, MODEL_BODY_SIZE],
    joints: Tile[DTYPE, NJOINT, MODEL_JOINT_SIZE],
    subtree_com: Tile[DTYPE, BATCH, NBODY * 3],
    cdof: Tile[DTYPE, BATCH, NV * 6],
    pose_sh: SharedTile[DTYPE, NBODY * WARP_FK_POSE],
    axis_sh: SharedTile[DTYPE, NJOINT * WARP_FK_AXIS],
):
    """The subtrees' centres of mass and `cdof`, from the poses and the
    joints' axes `_fk_warp_env` left in shared memory. Every lane of the
    warp calls it."""
    comptime BODY_ROUNDS = (NBODY + WARP_SIZE - 1) // WARP_SIZE
    comptime JOINT_ROUNDS = (NJOINT + WARP_SIZE - 1) // WARP_SIZE
    var par_sh = shared_tile[DType.int32, NBODY]()
    var root_sh = shared_tile[DType.int32, NBODY]()
    var mass_sh = shared_tile[DTYPE, NBODY]()
    var anc_sh = shared_tile[DType.uint64, NBODY]()
    var com_sh = shared_tile[DTYPE, NBODY * 3]()

    comptime for r in range(BODY_ROUNDS):
        var b = lane + r * WARP_SIZE
        if b < NBODY:
            par_sh[b] = Int32(
                Int(rebind[Scalar[DTYPE]](bodies[b, BODY_IDX_PARENT]))
            )
            root_sh[b] = Int32(
                Int(rebind[Scalar[DTYPE]](bodies[b, BODY_IDX_ROOTID]))
            )
            mass_sh[b] = rebind[Scalar[DTYPE]](bodies[b, BODY_IDX_MASS])
    wsync()
    # Each body's ancestors and itself, one bit a body. The world (bit 0) is
    # every body's ancestor: its subtree is the model.
    comptime for r in range(BODY_ROUNDS):
        var b = lane + r * WARP_SIZE
        if b < NBODY:
            var a = (UInt64(1) << UInt64(b)) | UInt64(1)
            var p = Int(sh(par_sh, b))
            for _ in range(NBODY):
                if p <= 0:
                    break
                a = a | (UInt64(1) << UInt64(p))
                p = Int(sh(par_sh, p))
            anc_sh[b] = a
    wsync()

    # ── the subtrees' centres of mass ───────────────────────────────────────
    comptime for r in range(BODY_ROUNDS):
        var b = lane + r * WARP_SIZE
        if b < NBODY:
            var bit = UInt64(1) << UInt64(b)
            var sm = Scalar[DTYPE](0)
            var sx = Scalar[DTYPE](0)
            var sy = Scalar[DTYPE](0)
            var sz = Scalar[DTYPE](0)
            for c in range(NBODY - 1, b - 1, -1):
                if (rebind[UInt64](anc_sh[c]) & bit) != UInt64(0):
                    var mc = sh(mass_sh, c)
                    sm += mc
                    sx += mc * sh(pose_sh, c * WARP_FK_POSE + 7)
                    sy += mc * sh(pose_sh, c * WARP_FK_POSE + 8)
                    sz += mc * sh(pose_sh, c * WARP_FK_POSE + 9)
            if sm > Scalar[DTYPE](1e-10):
                sx = sx / sm
                sy = sy / sm
                sz = sz / sm
            else:
                sx = sh(pose_sh, b * WARP_FK_POSE + 7)
                sy = sh(pose_sh, b * WARP_FK_POSE + 8)
                sz = sh(pose_sh, b * WARP_FK_POSE + 9)
            com_sh[b * 3 + 0] = sx
            com_sh[b * 3 + 1] = sy
            com_sh[b * 3 + 2] = sz
            subtree_com[env, b * 3 + 0] = sx
            subtree_com[env, b * 3 + 1] = sy
            subtree_com[env, b * 3 + 2] = sz
    wsync()

    # ── cdof: a dof's axis, and the velocity it gives the point of its body
    #    that is at the root's centre of mass (`cdof._cdof_body`) ────────────
    comptime for r in range(JOINT_ROUNDS):
        var j = lane + r * WARP_SIZE
        if j < NJOINT:
            var jt = Int(rebind[Scalar[DTYPE]](joints[j, JOINT_IDX_TYPE]))
            var jb = Int(rebind[Scalar[DTYPE]](joints[j, JOINT_IDX_BODY_ID]))
            var adr = Int(rebind[Scalar[DTYPE]](joints[j, JOINT_IDX_DOF_ADR]))
            var ro = Int(sh(root_sh, jb)) * 3
            var ref_x = sh(com_sh, ro + 0)
            var ref_y = sh(com_sh, ro + 1)
            var ref_z = sh(com_sh, ro + 2)
            var jo = j * WARP_FK_AXIS
            var po = jb * WARP_FK_POSE
            if jt == JNT_HINGE:
                var ax = sh(axis_sh, jo + 0)
                var ay = sh(axis_sh, jo + 1)
                var az = sh(axis_sh, jo + 2)
                var ox = ref_x - sh(axis_sh, jo + 3)
                var oy = ref_y - sh(axis_sh, jo + 4)
                var oz = ref_z - sh(axis_sh, jo + 5)
                cdof[env, adr * 6 + 0] = ax
                cdof[env, adr * 6 + 1] = ay
                cdof[env, adr * 6 + 2] = az
                cdof[env, adr * 6 + 3] = ay * oz - az * oy
                cdof[env, adr * 6 + 4] = az * ox - ax * oz
                cdof[env, adr * 6 + 5] = ax * oy - ay * ox
            elif jt == JNT_SLIDE:
                cdof[env, adr * 6 + 0] = Scalar[DTYPE](0)
                cdof[env, adr * 6 + 1] = Scalar[DTYPE](0)
                cdof[env, adr * 6 + 2] = Scalar[DTYPE](0)
                cdof[env, adr * 6 + 3] = sh(axis_sh, jo + 0)
                cdof[env, adr * 6 + 4] = sh(axis_sh, jo + 1)
                cdof[env, adr * 6 + 5] = sh(axis_sh, jo + 2)
            else:
                # A ball, or a free joint's rotations: axis k is column k of
                # the body's orientation, about the joint's anchor (a free
                # joint's is the body's origin).
                var rot = adr
                var ox = ref_x - sh(pose_sh, po + 0)
                var oy = ref_y - sh(pose_sh, po + 1)
                var oz = ref_z - sh(pose_sh, po + 2)
                if jt == JNT_BALL:
                    ox = ref_x - sh(axis_sh, jo + 3)
                    oy = ref_y - sh(axis_sh, jo + 4)
                    oz = ref_z - sh(axis_sh, jo + 5)
                else:
                    rot = adr + 3
                    comptime for k in range(3):
                        comptime for c in range(6):
                            cdof[env, (adr + k) * 6 + c] = Scalar[DTYPE](
                                1 if c == 3 + k else 0
                            )
                var qx = sh(pose_sh, po + 3)
                var qy = sh(pose_sh, po + 4)
                var qz = sh(pose_sh, po + 5)
                var qw = sh(pose_sh, po + 6)
                var two = Scalar[DTYPE](2)
                var one = Scalar[DTYPE](1)
                var c0x = one - two * (qy * qy + qz * qz)
                var c0y = two * (qx * qy + qw * qz)
                var c0z = two * (qx * qz - qw * qy)
                var c1x = two * (qx * qy - qw * qz)
                var c1y = one - two * (qx * qx + qz * qz)
                var c1z = two * (qy * qz + qw * qx)
                var c2x = two * (qx * qz + qw * qy)
                var c2y = two * (qy * qz - qw * qx)
                var c2z = one - two * (qx * qx + qy * qy)
                cdof[env, (rot + 0) * 6 + 0] = c0x
                cdof[env, (rot + 0) * 6 + 1] = c0y
                cdof[env, (rot + 0) * 6 + 2] = c0z
                cdof[env, (rot + 0) * 6 + 3] = c0y * oz - c0z * oy
                cdof[env, (rot + 0) * 6 + 4] = c0z * ox - c0x * oz
                cdof[env, (rot + 0) * 6 + 5] = c0x * oy - c0y * ox
                cdof[env, (rot + 1) * 6 + 0] = c1x
                cdof[env, (rot + 1) * 6 + 1] = c1y
                cdof[env, (rot + 1) * 6 + 2] = c1z
                cdof[env, (rot + 1) * 6 + 3] = c1y * oz - c1z * oy
                cdof[env, (rot + 1) * 6 + 4] = c1z * ox - c1x * oz
                cdof[env, (rot + 1) * 6 + 5] = c1x * oy - c1y * ox
                cdof[env, (rot + 2) * 6 + 0] = c2x
                cdof[env, (rot + 2) * 6 + 1] = c2y
                cdof[env, (rot + 2) * 6 + 2] = c2z
                cdof[env, (rot + 2) * 6 + 3] = c2y * oz - c2z * oy
                cdof[env, (rot + 2) * 6 + 4] = c2z * ox - c2x * oz
                cdof[env, (rot + 2) * 6 + 5] = c2x * oy - c2y * ox


# What a joint adds to the velocity of the bodies under it: an angular
# velocity (3), the point it turns about (3), a linear velocity (3).
comptime _VW: Int = 9


@always_inline
def _vel_warp_env[
    DTYPE: DType, NV: Int, NBODY: Int, NJOINT: Int, BATCH: Int
](
    env: Int,
    lane: Int,
    qvel: Tile[DTYPE, BATCH, NV],
    bodies: Tile[DTYPE, NBODY, MODEL_BODY_SIZE],
    joints: Tile[DTYPE, NJOINT, MODEL_JOINT_SIZE],
    xvel: Tile[DTYPE, BATCH, NBODY * 3],
    xangvel: Tile[DTYPE, BATCH, NBODY * 3],
    pose_sh: SharedTile[DTYPE, NBODY * WARP_FK_POSE],
    axis_sh: SharedTile[DTYPE, NJOINT * WARP_FK_AXIS],
):
    """The bodies' velocities in the world, at their centres of mass, from
    the poses and the joints' axes `_fk_warp_env` left in shared memory: what
    `forward_kinematics._vel_body` hands from parent to child, summed here by
    each body over the joints above it, in the order of the joints. The two
    agree to rounding. Every lane of the warp calls it."""
    comptime BODY_ROUNDS = (NBODY + WARP_SIZE - 1) // WARP_SIZE
    comptime JOINT_ROUNDS = (NJOINT + WARP_SIZE - 1) // WARP_SIZE
    var par_sh = shared_tile[DType.int32, NBODY]()
    var jbody_sh = shared_tile[DType.int32, NJOINT]()
    var jv_sh = shared_tile[DTYPE, NJOINT * _VW]()

    comptime for r in range(BODY_ROUNDS):
        var b = lane + r * WARP_SIZE
        if b < NBODY:
            par_sh[b] = Int32(
                Int(rebind[Scalar[DTYPE]](bodies[b, BODY_IDX_PARENT]))
            )
    comptime for r in range(JOINT_ROUNDS):
        var j = lane + r * WARP_SIZE
        if j < NJOINT:
            var jt = Int(rebind[Scalar[DTYPE]](joints[j, JOINT_IDX_TYPE]))
            var jb = Int(rebind[Scalar[DTYPE]](joints[j, JOINT_IDX_BODY_ID]))
            var adr = Int(rebind[Scalar[DTYPE]](joints[j, JOINT_IDX_DOF_ADR]))
            jbody_sh[j] = Int32(jb)
            var o = j * _VW
            var jo = j * WARP_FK_AXIS
            var po = jb * WARP_FK_POSE
            comptime for k in range(_VW):
                jv_sh[o + k] = Scalar[DTYPE](0)
            if jt == JNT_HINGE:
                var qd = rebind[Scalar[DTYPE]](qvel[env, adr])
                comptime for k in range(3):
                    jv_sh[o + k] = sh(axis_sh, jo + k) * qd
                    jv_sh[o + 3 + k] = sh(axis_sh, jo + 3 + k)
            elif jt == JNT_SLIDE:
                var qd = rebind[Scalar[DTYPE]](qvel[env, adr])
                comptime for k in range(3):
                    jv_sh[o + 6 + k] = sh(axis_sh, jo + k) * qd
            else:
                # A ball, or a free joint's rotations: `qvel` is in the
                # body's frame. A free joint turns about the body's origin,
                # and its linear velocity is that point's, in the world.
                var rot = adr
                if jt == JNT_FREE:
                    rot = adr + 3
                    comptime for k in range(3):
                        jv_sh[o + 3 + k] = sh(pose_sh, po + k)
                        jv_sh[o + 6 + k] = rebind[Scalar[DTYPE]](
                            qvel[env, adr + k]
                        )
                else:
                    comptime for k in range(3):
                        jv_sh[o + 3 + k] = sh(axis_sh, jo + 3 + k)
                var w = gpu_quat_rotate(
                    sh(pose_sh, po + 3), sh(pose_sh, po + 4),
                    sh(pose_sh, po + 5), sh(pose_sh, po + 6),
                    rebind[Scalar[DTYPE]](qvel[env, rot + 0]),
                    rebind[Scalar[DTYPE]](qvel[env, rot + 1]),
                    rebind[Scalar[DTYPE]](qvel[env, rot + 2]),
                )
                jv_sh[o + 0] = w[0]
                jv_sh[o + 1] = w[1]
                jv_sh[o + 2] = w[2]
    wsync()

    comptime for r in range(BODY_ROUNDS):
        var b = lane + r * WARP_SIZE
        if b < NBODY:
            # the body and its ancestors, one bit a body
            var above = UInt64(1) << UInt64(b)
            var p = Int(sh(par_sh, b))
            for _ in range(NBODY):
                if p <= 0:
                    break
                above = above | (UInt64(1) << UInt64(p))
                p = Int(sh(par_sh, p))
            var cx = sh(pose_sh, b * WARP_FK_POSE + 7)
            var cy = sh(pose_sh, b * WARP_FK_POSE + 8)
            var cz = sh(pose_sh, b * WARP_FK_POSE + 9)
            var vx = Scalar[DTYPE](0)
            var vy = Scalar[DTYPE](0)
            var vz = Scalar[DTYPE](0)
            var wx = Scalar[DTYPE](0)
            var wy = Scalar[DTYPE](0)
            var wz = Scalar[DTYPE](0)
            for j in range(NJOINT):
                var bit = UInt64(1) << UInt64(Int(sh(jbody_sh, j)))
                if (above & bit) != UInt64(0):
                    var o = j * _VW
                    var jx = sh(jv_sh, o + 0)
                    var jy = sh(jv_sh, o + 1)
                    var jz = sh(jv_sh, o + 2)
                    var lx = cx - sh(jv_sh, o + 3)
                    var ly = cy - sh(jv_sh, o + 4)
                    var lz = cz - sh(jv_sh, o + 5)
                    vx += sh(jv_sh, o + 6) + (jy * lz - jz * ly)
                    vy += sh(jv_sh, o + 7) + (jz * lx - jx * lz)
                    vz += sh(jv_sh, o + 8) + (jx * ly - jy * lx)
                    wx += jx
                    wy += jy
                    wz += jz
            xvel[env, b * 3 + 0] = vx
            xvel[env, b * 3 + 1] = vy
            xvel[env, b * 3 + 2] = vz
            xangvel[env, b * 3 + 0] = wx
            xangvel[env, b * 3 + 1] = wy
            xangvel[env, b * 3 + 2] = wz


def _fk_vel_warp_kernel[
    DTYPE: DType, NQ: Int, NV: Int, NBODY: Int, NJOINT: Int, BATCH: Int,
    LANE_DR: Bool,
](
    qpos: Tile[DTYPE, BATCH, NQ],
    qvel: Tile[DTYPE, BATCH, NV],
    bodies: Tile[DTYPE, NBODY, MODEL_BODY_SIZE],
    joints: Tile[DTYPE, NJOINT, MODEL_JOINT_SIZE],
    xpos: Tile[DTYPE, BATCH, NBODY * 3],
    xquat: Tile[DTYPE, BATCH, NBODY * 4],
    xipos: Tile[DTYPE, BATCH, NBODY * 3],
    xvel: Tile[DTYPE, BATCH, NBODY * 3],
    xangvel: Tile[DTYPE, BATCH, NBODY * 3],
    lane_dr: Pointer[Scalar[DTYPE], MutAnyOrigin],
):
    """The poses and the bodies' velocities."""
    var env = Int(block_idx.x)
    var lane = Int(thread_idx.x)
    if env >= BATCH:
        return
    var pose_sh = shared_tile[DTYPE, NBODY * WARP_FK_POSE]()
    var axis_sh = shared_tile[DTYPE, NJOINT * WARP_FK_AXIS]()
    _fk_warp_env[DTYPE, NQ, NBODY, NJOINT, BATCH, LANE_DR, True](
        env, lane, qpos, bodies, joints, xpos, xquat, xipos, lane_dr, pose_sh,
        axis_sh,
    )
    _vel_warp_env[DTYPE, NV, NBODY, NJOINT, BATCH](
        env, lane, qvel, bodies, joints, xvel, xangvel, pose_sh, axis_sh
    )


def _fk_vel_warp_sites_kernel[
    DTYPE: DType, NQ: Int, NV: Int, NBODY: Int, NJOINT: Int, NSITE: Int,
    BATCH: Int, LANE_DR: Bool,
](
    qpos: Tile[DTYPE, BATCH, NQ],
    qvel: Tile[DTYPE, BATCH, NV],
    bodies: Tile[DTYPE, NBODY, MODEL_BODY_SIZE],
    joints: Tile[DTYPE, NJOINT, MODEL_JOINT_SIZE],
    sites: Tile[DTYPE, NSITE, MODEL_SITE_SIZE],
    xpos: Tile[DTYPE, BATCH, NBODY * 3],
    xquat: Tile[DTYPE, BATCH, NBODY * 4],
    xipos: Tile[DTYPE, BATCH, NBODY * 3],
    site_xpos: Tile[DTYPE, BATCH, NSITE * 3],
    xvel: Tile[DTYPE, BATCH, NBODY * 3],
    xangvel: Tile[DTYPE, BATCH, NBODY * 3],
    lane_dr: Pointer[Scalar[DTYPE], MutAnyOrigin],
):
    """The poses, the sites and the bodies' velocities."""
    var env = Int(block_idx.x)
    var lane = Int(thread_idx.x)
    if env >= BATCH:
        return
    var pose_sh = shared_tile[DTYPE, NBODY * WARP_FK_POSE]()
    var axis_sh = shared_tile[DTYPE, NJOINT * WARP_FK_AXIS]()
    _fk_warp_env[DTYPE, NQ, NBODY, NJOINT, BATCH, LANE_DR, True](
        env, lane, qpos, bodies, joints, xpos, xquat, xipos, lane_dr, pose_sh,
        axis_sh,
    )
    _sites_warp_env[DTYPE, NBODY, NSITE, BATCH](
        env, lane, sites, site_xpos, pose_sh
    )
    _vel_warp_env[DTYPE, NV, NBODY, NJOINT, BATCH](
        env, lane, qvel, bodies, joints, xvel, xangvel, pose_sh, axis_sh
    )


def _kinematics_warp_kernel[
    DTYPE: DType, NQ: Int, NV: Int, NBODY: Int, NJOINT: Int, BATCH: Int,
    LANE_DR: Bool,
](
    qpos: Tile[DTYPE, BATCH, NQ],
    bodies: Tile[DTYPE, NBODY, MODEL_BODY_SIZE],
    joints: Tile[DTYPE, NJOINT, MODEL_JOINT_SIZE],
    xpos: Tile[DTYPE, BATCH, NBODY * 3],
    xquat: Tile[DTYPE, BATCH, NBODY * 4],
    xipos: Tile[DTYPE, BATCH, NBODY * 3],
    subtree_com: Tile[DTYPE, BATCH, NBODY * 3],
    cdof: Tile[DTYPE, BATCH, NV * 6],
    lane_dr: Pointer[Scalar[DTYPE], MutAnyOrigin],
):
    """The poses, the subtrees' centres of mass and `cdof`."""
    var env = Int(block_idx.x)
    var lane = Int(thread_idx.x)
    if env >= BATCH:
        return
    var pose_sh = shared_tile[DTYPE, NBODY * WARP_FK_POSE]()
    var axis_sh = shared_tile[DTYPE, NJOINT * WARP_FK_AXIS]()
    _fk_warp_env[DTYPE, NQ, NBODY, NJOINT, BATCH, LANE_DR, True](
        env, lane, qpos, bodies, joints, xpos, xquat, xipos, lane_dr, pose_sh,
        axis_sh,
    )
    _com_cdof_warp_env[DTYPE, NV, NBODY, NJOINT, BATCH](
        env, lane, bodies, joints, subtree_com, cdof, pose_sh, axis_sh
    )


def _kinematics_warp_sites_kernel[
    DTYPE: DType, NQ: Int, NV: Int, NBODY: Int, NJOINT: Int, NSITE: Int,
    BATCH: Int, LANE_DR: Bool,
](
    qpos: Tile[DTYPE, BATCH, NQ],
    bodies: Tile[DTYPE, NBODY, MODEL_BODY_SIZE],
    joints: Tile[DTYPE, NJOINT, MODEL_JOINT_SIZE],
    sites: Tile[DTYPE, NSITE, MODEL_SITE_SIZE],
    xpos: Tile[DTYPE, BATCH, NBODY * 3],
    xquat: Tile[DTYPE, BATCH, NBODY * 4],
    xipos: Tile[DTYPE, BATCH, NBODY * 3],
    site_xpos: Tile[DTYPE, BATCH, NSITE * 3],
    subtree_com: Tile[DTYPE, BATCH, NBODY * 3],
    cdof: Tile[DTYPE, BATCH, NV * 6],
    lane_dr: Pointer[Scalar[DTYPE], MutAnyOrigin],
):
    """The poses, the sites, the subtrees' centres of mass and `cdof`."""
    var env = Int(block_idx.x)
    var lane = Int(thread_idx.x)
    if env >= BATCH:
        return
    var pose_sh = shared_tile[DTYPE, NBODY * WARP_FK_POSE]()
    var axis_sh = shared_tile[DTYPE, NJOINT * WARP_FK_AXIS]()
    _fk_warp_env[DTYPE, NQ, NBODY, NJOINT, BATCH, LANE_DR, True](
        env, lane, qpos, bodies, joints, xpos, xquat, xipos, lane_dr, pose_sh,
        axis_sh,
    )
    _sites_warp_env[DTYPE, NBODY, NSITE, BATCH](
        env, lane, sites, site_xpos, pose_sh
    )
    _com_cdof_warp_env[DTYPE, NV, NBODY, NJOINT, BATCH](
        env, lane, bodies, joints, subtree_com, cdof, pose_sh, axis_sh
    )


def fk_warp[
    DTYPE: DType, D: DimsLike, BATCH: Int, LANE_DR: Bool = False
](
    mut d: Data[DTYPE, D, BATCH],
    mut m: Model[DTYPE, D],
    ctx: DeviceContext[],
) raises:
    """`d.xpos`, `d.xquat`, `d.xipos` and `d.site_xpos` from `d.qpos` on the
    device, one warp a world: what `forward_kinematics` computes. NVIDIA
    only."""
    var drp = _lane_dr_ptr[LANE_DR](d)
    comptime if D.NSITE > 0:
        ctx.enqueue_function[
            _fk_warp_sites_kernel[
                DTYPE, D.NQ, D.NBODY, D.NJOINT, D.NSITE, BATCH, LANE_DR
            ]
        ](
            d.qpos.tt["gpu", BATCH, D.NQ](),
            m.bodies.tt["gpu", D.NBODY, MODEL_BODY_SIZE](),
            m.joints.tt["gpu", D.NJOINT, MODEL_JOINT_SIZE](),
            m.sites.tt["gpu", D.NSITE, MODEL_SITE_SIZE](),
            d.xpos.tt["gpu", BATCH, D.NBODY * 3](),
            d.xquat.tt["gpu", BATCH, D.NBODY * 4](),
            d.xipos.tt["gpu", BATCH, D.NBODY * 3](),
            d.site_xpos.tt["gpu", BATCH, D.NSITE * 3](),
            drp,
            grid_dim=(BATCH,),
            block_dim=(WARP_SIZE,),
        )
    else:
        ctx.enqueue_function[
            _fk_warp_kernel[DTYPE, D.NQ, D.NBODY, D.NJOINT, BATCH, LANE_DR]
        ](
            d.qpos.tt["gpu", BATCH, D.NQ](),
            m.bodies.tt["gpu", D.NBODY, MODEL_BODY_SIZE](),
            m.joints.tt["gpu", D.NJOINT, MODEL_JOINT_SIZE](),
            d.xpos.tt["gpu", BATCH, D.NBODY * 3](),
            d.xquat.tt["gpu", BATCH, D.NBODY * 4](),
            d.xipos.tt["gpu", BATCH, D.NBODY * 3](),
            drp,
            grid_dim=(BATCH,),
            block_dim=(WARP_SIZE,),
        )


def fk_vel_warp[
    DTYPE: DType, D: DimsLike, BATCH: Int, LANE_DR: Bool = False
](
    mut d: Data[DTYPE, D, BATCH],
    mut m: Model[DTYPE, D],
    ctx: DeviceContext[],
) raises:
    """`fk_warp`, and in the same launch `d.xvel` and `d.xangvel`: what
    `forward_kinematics` and `compute_body_velocities` compute, to rounding.
    NVIDIA only."""
    comptime assert D.NBODY >= 1 and D.NBODY <= 64, (
        "fk_vel_warp: at most 64 bodies (a body's ancestors are one 64-bit"
        " mask)"
    )
    var drp = _lane_dr_ptr[LANE_DR](d)
    comptime if D.NSITE > 0:
        ctx.enqueue_function[
            _fk_vel_warp_sites_kernel[
                DTYPE, D.NQ, D.NV, D.NBODY, D.NJOINT, D.NSITE, BATCH, LANE_DR
            ]
        ](
            d.qpos.tt["gpu", BATCH, D.NQ](),
            d.qvel.tt["gpu", BATCH, D.NV](),
            m.bodies.tt["gpu", D.NBODY, MODEL_BODY_SIZE](),
            m.joints.tt["gpu", D.NJOINT, MODEL_JOINT_SIZE](),
            m.sites.tt["gpu", D.NSITE, MODEL_SITE_SIZE](),
            d.xpos.tt["gpu", BATCH, D.NBODY * 3](),
            d.xquat.tt["gpu", BATCH, D.NBODY * 4](),
            d.xipos.tt["gpu", BATCH, D.NBODY * 3](),
            d.site_xpos.tt["gpu", BATCH, D.NSITE * 3](),
            d.xvel.tt["gpu", BATCH, D.NBODY * 3](),
            d.xangvel.tt["gpu", BATCH, D.NBODY * 3](),
            drp,
            grid_dim=(BATCH,),
            block_dim=(WARP_SIZE,),
        )
    else:
        ctx.enqueue_function[
            _fk_vel_warp_kernel[
                DTYPE, D.NQ, D.NV, D.NBODY, D.NJOINT, BATCH, LANE_DR
            ]
        ](
            d.qpos.tt["gpu", BATCH, D.NQ](),
            d.qvel.tt["gpu", BATCH, D.NV](),
            m.bodies.tt["gpu", D.NBODY, MODEL_BODY_SIZE](),
            m.joints.tt["gpu", D.NJOINT, MODEL_JOINT_SIZE](),
            d.xpos.tt["gpu", BATCH, D.NBODY * 3](),
            d.xquat.tt["gpu", BATCH, D.NBODY * 4](),
            d.xipos.tt["gpu", BATCH, D.NBODY * 3](),
            d.xvel.tt["gpu", BATCH, D.NBODY * 3](),
            d.xangvel.tt["gpu", BATCH, D.NBODY * 3](),
            drp,
            grid_dim=(BATCH,),
            block_dim=(WARP_SIZE,),
        )


def kinematics_warp[
    DTYPE: DType, D: DimsLike, BATCH: Int, LANE_DR: Bool = False
](
    mut d: Data[DTYPE, D, BATCH],
    mut m: Model[DTYPE, D],
    mut scratch: DynamicsScratch[DTYPE, D, BATCH],
    ctx: DeviceContext[],
) raises:
    """`fk_warp`, and in the same launch `d.subtree_com` and `scratch.cdof`:
    what `forward_kinematics`, `compute_subtree_com` and `compute_cdof`
    compute, to rounding. NVIDIA only."""
    comptime assert D.NBODY >= 1 and D.NBODY <= 64, (
        "kinematics_warp: at most 64 bodies (a body's ancestors are one"
        " 64-bit mask)"
    )
    var drp = _lane_dr_ptr[LANE_DR](d)
    comptime if D.NSITE > 0:
        ctx.enqueue_function[
            _kinematics_warp_sites_kernel[
                DTYPE, D.NQ, D.NV, D.NBODY, D.NJOINT, D.NSITE, BATCH, LANE_DR
            ]
        ](
            d.qpos.tt["gpu", BATCH, D.NQ](),
            m.bodies.tt["gpu", D.NBODY, MODEL_BODY_SIZE](),
            m.joints.tt["gpu", D.NJOINT, MODEL_JOINT_SIZE](),
            m.sites.tt["gpu", D.NSITE, MODEL_SITE_SIZE](),
            d.xpos.tt["gpu", BATCH, D.NBODY * 3](),
            d.xquat.tt["gpu", BATCH, D.NBODY * 4](),
            d.xipos.tt["gpu", BATCH, D.NBODY * 3](),
            d.site_xpos.tt["gpu", BATCH, D.NSITE * 3](),
            d.subtree_com.tt["gpu", BATCH, D.NBODY * 3](),
            scratch.cdof.tt["gpu", BATCH, D.NV * 6](),
            drp,
            grid_dim=(BATCH,),
            block_dim=(WARP_SIZE,),
        )
    else:
        ctx.enqueue_function[
            _kinematics_warp_kernel[
                DTYPE, D.NQ, D.NV, D.NBODY, D.NJOINT, BATCH, LANE_DR
            ]
        ](
            d.qpos.tt["gpu", BATCH, D.NQ](),
            m.bodies.tt["gpu", D.NBODY, MODEL_BODY_SIZE](),
            m.joints.tt["gpu", D.NJOINT, MODEL_JOINT_SIZE](),
            d.xpos.tt["gpu", BATCH, D.NBODY * 3](),
            d.xquat.tt["gpu", BATCH, D.NBODY * 4](),
            d.xipos.tt["gpu", BATCH, D.NBODY * 3](),
            d.subtree_com.tt["gpu", BATCH, D.NBODY * 3](),
            scratch.cdof.tt["gpu", BATCH, D.NV * 6](),
            drp,
            grid_dim=(BATCH,),
            block_dim=(WARP_SIZE,),
        )
