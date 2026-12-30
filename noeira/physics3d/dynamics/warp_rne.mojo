"""The bias forces (RNE) on one warp (NVIDIA).

`rne.compute_bias_forces_rne` on the device is a block of `nv` threads that
meets at a barrier for every level of the body tree, down then up, and keeps
every body's velocity, acceleration and force in global memory: 382 us a
launch at 4,096 worlds of the G1 on an RTX 5090, for a few thousand
multiplications a world.

Here a world is one warp and nothing waits on a level:

  down  the lane of body `b` walks the dofs of `b`'s ancestors and its own,
        root first, with the velocity and the acceleration in registers. The
        dofs of an ancestor come before those of its descendants, so "root
        first" is "in dof order", through a mask of `b`'s ancestors. Every
        lane redoes its ancestors' sums: `nbody * depth` additions in place
        of `nbody`, and no lane waits for another.
  own   the same lane: the body's inertia about the root's centre of mass,
        and its force `I a + v x* (I v)`, into shared memory.
  up    the lane of dof `d` adds the forces of the bodies under `d`'s body
        (the same mask, the other way) and projects on the dof's axis.

Two synchronisations of the warp, three with the load.

The sums of a subtree's forces are taken body by body from the last, not
child into parent as `rne._rne_backward_env` does: the two agree to rounding.
The velocity and acceleration sums are in `rne._rne_fwd_body`'s order.

`rne`'s temporaries (`scratch.crb` as the bodies' velocities, `rne_cacc`,
`rne_cfrc`) are NOT written: nothing reads them after the bias forces
(`rne_post` computes its own).

THE BODIES' VELOCITIES COME WITH IT. The down pass has each body's spatial
velocity (`sum cdof qvel`: angular, and linear at the root's centre of mass);
moved to the body's own centre of mass it is `d.xvel` / `d.xangvel`, which
`kinematics.compute_body_velocities` computes with a walk of the joints of
its own (150 us a launch at 4,096 worlds of the G1). A step that computes the
bias forces here does not launch that kernel, provided nothing reads the
velocities between the two (`EulerIntegrator.step`: nothing does).

At most 64 bodies (the mask is one 64-bit word).
"""

from max.gpu import thread_idx, block_idx, WARP_SIZE
from max.gpu.host import DeviceContext
from noeira.core.tiles import Tile, shared_tile

from .warp_chol import wsync, sh
from ..joint_types import JNT_FREE, JNT_BALL
from ..fields import Data, Model, DynamicsScratch, DimsLike
from ..gpu.constants import (
    MODEL_BODY_SIZE,
    MODEL_JOINT_SIZE,
    MODEL_META_SIZE,
    MODEL_META_IDX_GRAVITY_X,
    MODEL_META_IDX_GRAVITY_Y,
    MODEL_META_IDX_GRAVITY_Z,
    BODY_IDX_MASS,
    BODY_IDX_IXX,
    BODY_IDX_IYY,
    BODY_IDX_IZZ,
    BODY_IDX_PARENT,
    BODY_IDX_IQUAT_X,
    BODY_IDX_IQUAT_Y,
    BODY_IDX_IQUAT_Z,
    BODY_IDX_IQUAT_W,
    BODY_IDX_ROOTID,
    JOINT_IDX_TYPE,
    JOINT_IDX_BODY_ID,
    JOINT_IDX_DOF_ADR,
)

# What a dof does to the acceleration (`rne._rne_fwd_body`):
#   a free joint's translations add nothing;
#   a hinge, a slide, and the FIRST rotation of a ball or of a free joint
#     take the velocity as it stands and cross it with the dof's axis;
#   the two other rotations of a ball or of a free joint cross the velocity
#     their first one took (the joint's three axes see one velocity).
comptime _DOF_NO_CROSS: Int = 0
comptime _DOF_TAKE: Int = 1
comptime _DOF_KEEP: Int = 2


def _rne_warp_kernel[
    DTYPE: DType, NV: Int, NBODY: Int, NJOINT: Int, BATCH: Int
](
    qvel: Tile[DTYPE, BATCH, NV],
    xquat: Tile[DTYPE, BATCH, NBODY * 4],
    xipos: Tile[DTYPE, BATCH, NBODY * 3],
    subtree_com: Tile[DTYPE, BATCH, NBODY * 3],
    bodies: Tile[DTYPE, NBODY, MODEL_BODY_SIZE],
    joints: Tile[DTYPE, NJOINT, MODEL_JOINT_SIZE],
    meta: Tile[DTYPE, MODEL_META_SIZE],
    cdof: Tile[DTYPE, BATCH, NV * 6],
    bias: Tile[DTYPE, BATCH, NV],
    xvel: Tile[DTYPE, BATCH, NBODY * 3],
    xangvel: Tile[DTYPE, BATCH, NBODY * 3],
):
    comptime BODY_ROUNDS = (NBODY + WARP_SIZE - 1) // WARP_SIZE
    comptime JOINT_ROUNDS = (NJOINT + WARP_SIZE - 1) // WARP_SIZE
    comptime DOF_ROUNDS = (NV + WARP_SIZE - 1) // WARP_SIZE
    comptime CDOF_ROUNDS = (NV * 6 + WARP_SIZE - 1) // WARP_SIZE
    var env = Int(block_idx.x)
    var lane = Int(thread_idx.x)
    if env >= BATCH:
        return

    var par_sh = shared_tile[DType.int32, NBODY]()
    var anc_sh = shared_tile[DType.uint64, NBODY]()
    var dbody_sh = shared_tile[DType.int32, NV]()
    var dkind_sh = shared_tile[DType.int32, NV]()
    var qv_sh = shared_tile[DTYPE, NV]()
    var cd_sh = shared_tile[DTYPE, NV * 6]()
    var own_sh = shared_tile[DTYPE, NBODY * 6]()

    # ── load: the tree, each dof's body and kind, qvel, cdof ────────────────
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
            var jb = Int32(
                Int(rebind[Scalar[DTYPE]](joints[j, JOINT_IDX_BODY_ID]))
            )
            var adr = Int(rebind[Scalar[DTYPE]](joints[j, JOINT_IDX_DOF_ADR]))
            if jt == JNT_FREE:
                comptime for k in range(6):
                    dbody_sh[adr + k] = jb
                    dkind_sh[adr + k] = Int32(
                        _DOF_NO_CROSS
                        if k < 3
                        else (_DOF_TAKE if k == 3 else _DOF_KEEP)
                    )
            elif jt == JNT_BALL:
                comptime for k in range(3):
                    dbody_sh[adr + k] = jb
                    dkind_sh[adr + k] = Int32(
                        _DOF_TAKE if k == 0 else _DOF_KEEP
                    )
            else:
                dbody_sh[adr] = jb
                dkind_sh[adr] = Int32(_DOF_TAKE)
    comptime for r in range(DOF_ROUNDS):
        var d = lane + r * WARP_SIZE
        if d < NV:
            qv_sh[d] = rebind[Scalar[DTYPE]](qvel[env, d])
    comptime for r in range(CDOF_ROUNDS):
        var e = lane + r * WARP_SIZE
        if e < NV * 6:
            cd_sh[e] = rebind[Scalar[DTYPE]](cdof[env, e])
    wsync()

    # ── each body's ancestors and itself, one bit a body; the world is no
    #    body's ancestor (bit 0 is set in the world's own word only) ─────────
    comptime for r in range(BODY_ROUNDS):
        var b = lane + r * WARP_SIZE
        if b < NBODY:
            var a = UInt64(1) << UInt64(b)
            var p = Int(rebind[Int32](par_sh[b]))
            for _ in range(NBODY):
                if p <= 0:
                    break
                a = a | (UInt64(1) << UInt64(p))
                p = Int(rebind[Int32](par_sh[p]))
            anc_sh[b] = a
    wsync()

    var gx = rebind[Scalar[DTYPE]](meta[MODEL_META_IDX_GRAVITY_X])
    var gy = rebind[Scalar[DTYPE]](meta[MODEL_META_IDX_GRAVITY_Y])
    var gz = rebind[Scalar[DTYPE]](meta[MODEL_META_IDX_GRAVITY_Z])

    # ── down, and the body's own force ──────────────────────────────────────
    if lane == 0:
        comptime for k in range(3):
            xvel[env, k] = Scalar[DTYPE](0)
            xangvel[env, k] = Scalar[DTYPE](0)
    comptime for r in range(BODY_ROUNDS):
        var b = lane + r * WARP_SIZE
        if b >= 1 and b < NBODY:
            var a = rebind[UInt64](anc_sh[b])
            # the velocity, the velocity a joint's rotations took, the
            # acceleration (angular then linear); a root starts from -gravity
            var wx = Scalar[DTYPE](0)
            var wy = Scalar[DTYPE](0)
            var wz = Scalar[DTYPE](0)
            var vx = Scalar[DTYPE](0)
            var vy = Scalar[DTYPE](0)
            var vz = Scalar[DTYPE](0)
            var twx = Scalar[DTYPE](0)
            var twy = Scalar[DTYPE](0)
            var twz = Scalar[DTYPE](0)
            var tvx = Scalar[DTYPE](0)
            var tvy = Scalar[DTYPE](0)
            var tvz = Scalar[DTYPE](0)
            var ax = Scalar[DTYPE](0)
            var ay = Scalar[DTYPE](0)
            var az = Scalar[DTYPE](0)
            var alx = -gx
            var aly = -gy
            var alz = -gz
            for d in range(NV):
                var db = UInt64(Int(rebind[Int32](dbody_sh[d])))
                if ((a >> db) & UInt64(1)) != UInt64(0):
                    var kind = Int(rebind[Int32](dkind_sh[d]))
                    var qd = sh(qv_sh, d)
                    var s_ax = sh(cd_sh, d * 6 + 0)
                    var s_ay = sh(cd_sh, d * 6 + 1)
                    var s_az = sh(cd_sh, d * 6 + 2)
                    var s_lx = sh(cd_sh, d * 6 + 3)
                    var s_ly = sh(cd_sh, d * 6 + 4)
                    var s_lz = sh(cd_sh, d * 6 + 5)
                    if kind == _DOF_TAKE:
                        twx = wx
                        twy = wy
                        twz = wz
                        tvx = vx
                        tvy = vy
                        tvz = vz
                    if kind != _DOF_NO_CROSS:
                        ax += (twy * s_az - twz * s_ay) * qd
                        ay += (twz * s_ax - twx * s_az) * qd
                        az += (twx * s_ay - twy * s_ax) * qd
                        alx += (
                            (twy * s_lz - twz * s_ly)
                            + (tvy * s_az - tvz * s_ay)
                        ) * qd
                        aly += (
                            (twz * s_lx - twx * s_lz)
                            + (tvz * s_ax - tvx * s_az)
                        ) * qd
                        alz += (
                            (twx * s_ly - twy * s_lx)
                            + (tvx * s_ay - tvy * s_ax)
                        ) * qd
                    wx += s_ax * qd
                    wy += s_ay * qd
                    wz += s_az * qd
                    vx += s_lx * qd
                    vy += s_ly * qd
                    vz += s_lz * qd

            # the body's inertia about its root's centre of mass
            # (`rne._rne_cinert_body`)
            var ixx = rebind[Scalar[DTYPE]](bodies[b, BODY_IDX_IXX])
            var iyy = rebind[Scalar[DTYPE]](bodies[b, BODY_IDX_IYY])
            var izz = rebind[Scalar[DTYPE]](bodies[b, BODY_IDX_IZZ])
            var bqx = rebind[Scalar[DTYPE]](xquat[env, b * 4 + 0])
            var bqy = rebind[Scalar[DTYPE]](xquat[env, b * 4 + 1])
            var bqz = rebind[Scalar[DTYPE]](xquat[env, b * 4 + 2])
            var bqw = rebind[Scalar[DTYPE]](xquat[env, b * 4 + 3])
            var iqx = rebind[Scalar[DTYPE]](bodies[b, BODY_IDX_IQUAT_X])
            var iqy = rebind[Scalar[DTYPE]](bodies[b, BODY_IDX_IQUAT_Y])
            var iqz = rebind[Scalar[DTYPE]](bodies[b, BODY_IDX_IQUAT_Z])
            var iqw = rebind[Scalar[DTYPE]](bodies[b, BODY_IDX_IQUAT_W])
            var qx = bqw * iqx + bqx * iqw + bqy * iqz - bqz * iqy
            var qy = bqw * iqy - bqx * iqz + bqy * iqw + bqz * iqx
            var qz = bqw * iqz + bqx * iqy - bqy * iqx + bqz * iqw
            var qw = bqw * iqw - bqx * iqx - bqy * iqy - bqz * iqz
            var r00 = Scalar[DTYPE](1) - Scalar[DTYPE](2) * (qy * qy + qz * qz)
            var r10 = Scalar[DTYPE](2) * (qx * qy + qw * qz)
            var r20 = Scalar[DTYPE](2) * (qx * qz - qw * qy)
            var r01 = Scalar[DTYPE](2) * (qx * qy - qw * qz)
            var r11 = Scalar[DTYPE](1) - Scalar[DTYPE](2) * (qx * qx + qz * qz)
            var r21 = Scalar[DTYPE](2) * (qy * qz + qw * qx)
            var r02 = Scalar[DTYPE](2) * (qx * qz + qw * qy)
            var r12 = Scalar[DTYPE](2) * (qy * qz - qw * qx)
            var r22 = Scalar[DTYPE](1) - Scalar[DTYPE](2) * (qx * qx + qy * qy)
            var mass = rebind[Scalar[DTYPE]](bodies[b, BODY_IDX_MASS])
            var root = Int(rebind[Scalar[DTYPE]](bodies[b, BODY_IDX_ROOTID]))
            var dx = rebind[Scalar[DTYPE]](
                xipos[env, b * 3 + 0]
            ) - rebind[Scalar[DTYPE]](subtree_com[env, root * 3 + 0])
            var dy = rebind[Scalar[DTYPE]](
                xipos[env, b * 3 + 1]
            ) - rebind[Scalar[DTYPE]](subtree_com[env, root * 3 + 1])
            var dz = rebind[Scalar[DTYPE]](
                xipos[env, b * 3 + 2]
            ) - rebind[Scalar[DTYPE]](subtree_com[env, root * 3 + 2])
            # The body's velocity in the world, at its centre of mass: the
            # sum above is the velocity of the point of the body that is at
            # the root's centre of mass.
            xangvel[env, b * 3 + 0] = wx
            xangvel[env, b * 3 + 1] = wy
            xangvel[env, b * 3 + 2] = wz
            xvel[env, b * 3 + 0] = vx + (wy * dz - wz * dy)
            xvel[env, b * 3 + 1] = vy + (wz * dx - wx * dz)
            xvel[env, b * 3 + 2] = vz + (wx * dy - wy * dx)
            var ci0 = (
                ixx * r00 * r00 + iyy * r01 * r01 + izz * r02 * r02
            ) + mass * (dy * dy + dz * dz)
            var ci1 = (
                ixx * r10 * r10 + iyy * r11 * r11 + izz * r12 * r12
            ) + mass * (dx * dx + dz * dz)
            var ci2 = (
                ixx * r20 * r20 + iyy * r21 * r21 + izz * r22 * r22
            ) + mass * (dx * dx + dy * dy)
            var ci3 = (
                ixx * r00 * r10 + iyy * r01 * r11 + izz * r02 * r12
            ) - mass * dx * dy
            var ci4 = (
                ixx * r00 * r20 + iyy * r01 * r21 + izz * r02 * r22
            ) - mass * dx * dz
            var ci5 = (
                ixx * r10 * r20 + iyy * r11 * r21 + izz * r12 * r22
            ) - mass * dy * dz
            var ci6 = mass * dx
            var ci7 = mass * dy
            var ci8 = mass * dz
            var ci9 = mass

            # its force: I a + v x* (I v) (`rne._rne_cfrc_body`)
            var ia0 = ci0 * ax + ci3 * ay + ci4 * az - ci8 * aly + ci7 * alz
            var ia1 = ci3 * ax + ci1 * ay + ci5 * az + ci8 * alx - ci6 * alz
            var ia2 = ci4 * ax + ci5 * ay + ci2 * az - ci7 * alx + ci6 * aly
            var ia3 = ci8 * ay - ci7 * az + ci9 * alx
            var ia4 = ci6 * az - ci8 * ax + ci9 * aly
            var ia5 = ci7 * ax - ci6 * ay + ci9 * alz
            var iv0 = ci0 * wx + ci3 * wy + ci4 * wz - ci8 * vy + ci7 * vz
            var iv1 = ci3 * wx + ci1 * wy + ci5 * wz + ci8 * vx - ci6 * vz
            var iv2 = ci4 * wx + ci5 * wy + ci2 * wz - ci7 * vx + ci6 * vy
            var iv3 = ci8 * wy - ci7 * wz + ci9 * vx
            var iv4 = ci6 * wz - ci8 * wx + ci9 * vy
            var iv5 = ci7 * wx - ci6 * wy + ci9 * vz
            own_sh[b * 6 + 0] = ia0 + (
                wy * iv2 - wz * iv1 + vy * iv5 - vz * iv4
            )
            own_sh[b * 6 + 1] = ia1 + (
                wz * iv0 - wx * iv2 + vz * iv3 - vx * iv5
            )
            own_sh[b * 6 + 2] = ia2 + (
                wx * iv1 - wy * iv0 + vx * iv4 - vy * iv3
            )
            own_sh[b * 6 + 3] = ia3 + (wy * iv5 - wz * iv4)
            own_sh[b * 6 + 4] = ia4 + (wz * iv3 - wx * iv5)
            own_sh[b * 6 + 5] = ia5 + (wx * iv4 - wy * iv3)
    wsync()

    # ── up: the forces of the bodies under the dof's body, on its axis ──────
    comptime for r in range(DOF_ROUNDS):
        var d = lane + r * WARP_SIZE
        if d < NV:
            var db = Int(rebind[Int32](dbody_sh[d]))
            var bit = UInt64(1) << UInt64(db)
            var f0 = Scalar[DTYPE](0)
            var f1 = Scalar[DTYPE](0)
            var f2 = Scalar[DTYPE](0)
            var f3 = Scalar[DTYPE](0)
            var f4 = Scalar[DTYPE](0)
            var f5 = Scalar[DTYPE](0)
            for c in range(NBODY - 1, db - 1, -1):
                if (rebind[UInt64](anc_sh[c]) & bit) != UInt64(0):
                    f0 += sh(own_sh, c * 6 + 0)
                    f1 += sh(own_sh, c * 6 + 1)
                    f2 += sh(own_sh, c * 6 + 2)
                    f3 += sh(own_sh, c * 6 + 3)
                    f4 += sh(own_sh, c * 6 + 4)
                    f5 += sh(own_sh, c * 6 + 5)
            bias[env, d] = (
                sh(cd_sh, d * 6 + 0) * f0
                + sh(cd_sh, d * 6 + 1) * f1
                + sh(cd_sh, d * 6 + 2) * f2
                + sh(cd_sh, d * 6 + 3) * f3
                + sh(cd_sh, d * 6 + 4) * f4
                + sh(cd_sh, d * 6 + 5) * f5
            )


def rne_warp[
    DTYPE: DType, D: DimsLike, BATCH: Int
](
    mut d: Data[DTYPE, D, BATCH],
    mut m: Model[DTYPE, D],
    mut scratch: DynamicsScratch[DTYPE, D, BATCH],
    ctx: DeviceContext[],
) raises:
    """`scratch.bias` on the device, one warp a world: what
    `rne.compute_bias_forces_rne` computes, to rounding; and `d.xvel`,
    `d.xangvel`, what `compute_body_velocities` computes, to rounding. Reads
    `d.qvel`, the poses and `scratch.cdof`. NVIDIA only."""
    comptime assert D.NBODY >= 1 and D.NBODY <= 64, (
        "rne_warp: at most 64 bodies (a body's ancestors are one 64-bit mask)"
    )
    ctx.enqueue_function[
        _rne_warp_kernel[DTYPE, D.NV, D.NBODY, D.NJOINT, BATCH]
    ](
        d.qvel.tt["gpu", BATCH, D.NV](),
        d.xquat.tt["gpu", BATCH, D.NBODY * 4](),
        d.xipos.tt["gpu", BATCH, D.NBODY * 3](),
        d.subtree_com.tt["gpu", BATCH, D.NBODY * 3](),
        m.bodies.tt["gpu", D.NBODY, MODEL_BODY_SIZE](),
        m.joints.tt["gpu", D.NJOINT, MODEL_JOINT_SIZE](),
        m.meta.tt["gpu", MODEL_META_SIZE](),
        scratch.cdof.tt["gpu", BATCH, D.NV * 6](),
        scratch.bias.tt["gpu", BATCH, D.NV](),
        d.xvel.tt["gpu", BATCH, D.NBODY * 3](),
        d.xangvel.tt["gpu", BATCH, D.NBODY * 3](),
        grid_dim=(BATCH,),
        block_dim=(WARP_SIZE,),
    )
