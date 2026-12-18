"""The one-warp mass matrix against the definition, in float64.

`mass_matrix_warp` (`noeira/physics3d/dynamics/warp_crba.mojo`) sums composite
inertias over an ancestor mask and takes an entry from a dof's force. The
reference shares nothing with it: `M_ij` is the sum, over the bodies under
both dofs, of the body's inertia between the velocities dof `i` and dof `j`
give its own centre of mass (`_reference`), from the same float32 poses and
`cdof`.

THE BAR IS THE OLD KERNEL'S ERROR. A composite is taken about the root's
centre of mass, so a foot's small inertia is what is left of `m d^2` terms a
hundred times larger: float32 keeps 1e-5 of it on the G1. The tree walk
(`compute_mass_matrix`, `TREEWALK`) has the same cancellation, and is measured
here on the same state: the warp kernel may err three times as much, or BAR.

Four worlds a model, each in its own pose, on:
  - Walker2D: three joints on one body, slides and a hinge;
  - mjlab's Unitree G1: 31 bodies, 35 dofs, three rows past the warp;
  - the Ant: a free root, fewer dofs than lanes;
  - the SO-101 with three loose objects: four trees, whose dofs do not couple.

Compared: every entry, over `sqrt(M_ii M_jj)` of the reference (with the
armature for the packed form, which has it). The dense form
against the reference; the packed form, word for word, against the reference's
lower triangle with the armature on the diagonal, and its last word is NaN.

What makes it bite, checked on every run: `M` holds 777 on the device before
the kernel; some entry off the diagonal is 0.2 or more; worlds 0 and 3 differ
by 0.02 or more somewhere; some armature is a thousandth of its diagonal, or
the model has none.

NVIDIA or Metal (32 lanes); SKIP elsewhere.

Run: pixi run -e nvidia mojo run -I . tests/physics3d/test_warp_crba_gpu.mojo
     (or -e apple)
"""

from std.math import abs, sqrt
from max.gpu.host import default_accelerator
from max.gpu.host import DeviceContext

from noeira.physics3d.fields import Data, Model, DynamicsScratch, DimsLike
from noeira.physics3d.joint_types import JNT_HINGE, JNT_SLIDE, JNT_FREE, joint_ndof
from noeira.physics3d.model.model_def import ModelDefLike
from noeira.physics3d.model.model_dims import ModelDims
from noeira.physics3d.kinematics.forward_kinematics import forward_kinematics
from noeira.physics3d.dynamics.subtree_com import compute_subtree_com
from noeira.physics3d.dynamics.cdof import compute_cdof
from noeira.physics3d.dynamics.mass_matrix import compute_mass_matrix
from noeira.physics3d.dynamics.warp_crba import mass_matrix_warp
from noeira.physics3d.gpu.constants import (
    MODEL_BODY_SIZE,
    MODEL_JOINT_SIZE,
    BODY_IDX_PARENT,
    BODY_IDX_ROOTID,
    BODY_IDX_MASS,
    BODY_IDX_IXX,
    BODY_IDX_IQUAT_X,
    JOINT_IDX_BODY_ID,
    JOINT_IDX_TYPE,
    JOINT_IDX_QPOS_ADR,
    JOINT_IDX_DOF_ADR,
    JOINT_IDX_ARMATURE,
)
from noeira.envs.walker2d.walker2d_xml import Walker2dModel
from noeira.envs.ant.ant_xml import AntModel
from noeira.envs.robots.so101_park_xml import (
    SoArm101ParkK3Model,
    PARK_NMESH_VERTS,
)
from noeira.envs.robots.unitree_g1_mjlab_xml import UnitreeG1MjlabModel
from noeira.envs.robots.unitree_g1_mjlab_config import UnitreeG1MjlabConfig

comptime DT = DType.float32
comptime B = 4
comptime BAR = 3e-6


def _reference[
    MD: DimsLike
](d: Data[DT, MD, B], mf: Model[DT, MD], scratch: DynamicsScratch[DT, MD, B]) raises -> List[Float64]:
    """`M` of every world, from the definition."""
    comptime NV = MD.NV
    comptime NB = MD.NBODY
    var dbody = List[Int]()
    for j in range(MD.NJOINT):
        var jo = j * MODEL_JOINT_SIZE
        for _ in range(joint_ndof(Int(mf.joints.data[jo + JOINT_IDX_TYPE]))):
            dbody.append(Int(mf.joints.data[jo + JOINT_IDX_BODY_ID]))
    var R = List[Float64]()
    for _ in range(B * NV * NV):
        R.append(0.0)
    for w in range(B):
        for b in range(1, NB):
            var bo = b * MODEL_BODY_SIZE
            # the attitude of the principal axes: xquat * iquat (x, y, z, w)
            var p = List[Float64]()
            var q = List[Float64]()
            for k in range(4):
                p.append(Float64(d.xquat.data[(w * NB + b) * 4 + k]))
                q.append(Float64(mf.bodies.data[bo + BODY_IDX_IQUAT_X + k]))
            var x = p[3] * q[0] + p[0] * q[3] + p[1] * q[2] - p[2] * q[1]
            var y = p[3] * q[1] - p[0] * q[2] + p[1] * q[3] + p[2] * q[0]
            var z = p[3] * q[2] + p[0] * q[1] - p[1] * q[0] + p[2] * q[3]
            var s = p[3] * q[3] - p[0] * q[0] - p[1] * q[1] - p[2] * q[2]
            var ax = [
                1 - 2 * (y * y + z * z), 2 * (x * y + s * z), 2 * (x * z - s * y),
                2 * (x * y - s * z), 1 - 2 * (x * x + z * z), 2 * (y * z + s * x),
                2 * (x * z + s * y), 2 * (y * z - s * x), 1 - 2 * (x * x + y * y),
            ]
            var root = Int(mf.bodies.data[bo + BODY_IDX_ROOTID])
            var r = List[Float64]()
            for k in range(3):
                r.append(Float64(d.xipos.data[(w * NB + b) * 3 + k])
                    - Float64(d.subtree_com.data[(w * NB + root) * 3 + k]))
            # each dof's motion of this body: zero, or six words (its linear
            # velocity at the centre of mass times sqrt(m), its rotation on
            # the principal axes times their root inertias)
            var J = List[Float64]()
            for i in range(NV):
                var a = b
                while a > 0 and a != dbody[i]:
                    a = Int(mf.bodies.data[a * MODEL_BODY_SIZE + BODY_IDX_PARENT])
                var c = List[Float64]()
                for k in range(6):
                    c.append(Float64(scratch.cdof.data[(w * NV + i) * 6 + k]) if a > 0 else 0.0)
                var m = sqrt(Float64(mf.bodies.data[bo + BODY_IDX_MASS]))
                J.append(m * (c[3] + c[1] * r[2] - c[2] * r[1]))
                J.append(m * (c[4] + c[2] * r[0] - c[0] * r[2]))
                J.append(m * (c[5] + c[0] * r[1] - c[1] * r[0]))
                for k in range(3):
                    J.append(
                        sqrt(Float64(mf.bodies.data[bo + BODY_IDX_IXX + k]))
                        * (ax[k * 3] * c[0] + ax[k * 3 + 1] * c[1] + ax[k * 3 + 2] * c[2])
                    )
            for i in range(NV):
                for j in range(NV):
                    for k in range(6):
                        R[(w * NV + i) * NV + j] += J[i * 6 + k] * J[j * 6 + k]
    return R^


def _case[
    MODEL: ModelDefLike, NMV: Int, NHF: Int, NMT: Int
](ctx: DeviceContext[], name: String) raises:
    comptime MD = ModelDims[
        MODEL, nmesh_verts=NMV, nhfield_data=NHF, nmesh_tri=NMT
    ]
    comptime NV = MD.NV
    comptime NQ = MD.NQ
    var mf = Model[DT, MD]()
    MODEL.init_fields[DT](ctx, mf)
    var d = Data[DT, MD, B]()
    var scratch = DynamicsScratch[DT, MD, B]()
    var arm = List[Float64]()
    for _ in range(NV):
        arm.append(0.0)
    for j in range(MD.NJOINT):
        var jo = j * MODEL_JOINT_SIZE
        var t = Int(mf.joints.data[jo + JOINT_IDX_TYPE])
        var q = Int(mf.joints.data[jo + JOINT_IDX_QPOS_ADR])
        var v = Int(mf.joints.data[jo + JOINT_IDX_DOF_ADR])
        for k in range(joint_ndof(t)):
            arm[v + k] = Float64(mf.joints.data[jo + JOINT_IDX_ARMATURE])
        for w in range(B):
            var o = w * NQ + q
            if t == JNT_FREE:
                var x = 0.3 * Float64(w) - 0.2
                var y = 0.1 * Float64((w + j) % 4)
                var z = 0.25 - 0.15 * Float64(w)
                var n = sqrt(1.0 + x * x + y * y + z * z)
                for k in range(3):
                    d.qpos.data[o + k] = Scalar[DT](0.2 * Float64((w + k + 2 * j) % 5) + 0.1)
                d.qpos.data[o + 3] = Scalar[DT](x / n)
                d.qpos.data[o + 4] = Scalar[DT](y / n)
                d.qpos.data[o + 5] = Scalar[DT](z / n)
                d.qpos.data[o + 6] = Scalar[DT](1.0 / n)
            elif t == JNT_HINGE or t == JNT_SLIDE:
                d.qpos.data[o] = Scalar[DT](0.13 * Float64((w * 7 + j * 5) % 11 - 5))
            else:
                raise Error(name + ": a joint type this fixture does not pose")
    forward_kinematics["cpu", DT, BATCH=B](d, mf)
    compute_subtree_com["cpu", DT, BATCH=B](d, mf)
    compute_cdof["cpu", DT, BATCH=B](d, mf, scratch)
    var R = _reference(d, mf, scratch)
    compute_mass_matrix["cpu", DT, BATCH=B, TREEWALK=True](d, mf, scratch)
    var yard = Float64(0)
    for w in range(B):
        for i in range(NV):
            for j in range(NV):
                var o = w * NV * NV
                yard = max(yard, abs(Float64(scratch.M.data[o + i * NV + j]) - R[o + i * NV + j])
                    / sqrt(R[o + i * NV + i] * R[o + j * NV + j]))
    if yard > 1e-4:
        raise Error(name + ": the tree walk is " + String(yard) + " from the reference: the reference is wrong")
    var bar = max(BAR, 3.0 * yard)
    d.upload_all(ctx)
    scratch.upload_all(ctx)

    var off = Float64(0)
    var apart = Float64(0)
    var arm_share = Float64(0)
    var arm_max = Float64(0)
    for i in range(NV):
        arm_share = max(arm_share, arm[i] / R[i * NV + i])
        arm_max = max(arm_max, arm[i])
        for j in range(NV):
            var s = sqrt(R[i * NV + i] * R[j * NV + j])
            if i != j:
                off = max(off, abs(R[i * NV + j]) / s)
            apart = max(apart, abs(R[3 * NV * NV + i * NV + j] - R[i * NV + j]) / s)
    if off < 0.2 or apart < 0.02 or (arm_max > 0 and arm_share < 1e-3):
        raise Error(name + ": the fixture does not exercise the kernel (off-diagonal "
            + String(off) + ", worlds apart " + String(apart) + ", armature " + String(arm_share) + ")")

    var worst = [Float64(0), Float64(0)]
    for form in range(2):
        for e in range(B * NV * NV):
            scratch.M.data[e] = Scalar[DT](777)
        scratch.M.upload(ctx)
        if form == 0:
            mass_matrix_warp[DT, MD, B, False](d, mf, scratch, ctx)
        else:
            mass_matrix_warp[DT, MD, B, True](d, mf, scratch, ctx)
        ctx.synchronize()
        scratch.M.download(ctx)
        for w in range(B):
            var o = w * NV * NV
            for i in range(NV):
                for j in range(NV if form == 0 else i + 1):
                    var want = R[o + i * NV + j]
                    var got = Float64(scratch.M.data[o + i * NV + j])
                    if form == 1:
                        got = Float64(scratch.M.data[o + i * (i + 1) // 2 + j])
                        if i == j:
                            want += arm[i]
                    # over the diagonal the form has: an armature of 1 on a
                    # diagonal of 0.008 (the Ant) leaves float32 no more
                    var ai = arm[i] if form == 1 else 0.0
                    var aj = arm[j] if form == 1 else 0.0
                    var err = abs(got - want) / sqrt(
                        (R[o + i * NV + i] + ai) * (R[o + j * NV + j] + aj)
                    )
                    if not (err <= bar):
                        raise Error(name + (": dense" if form == 0 else ": packed")
                            + " world " + String(w) + " (" + String(i) + ", " + String(j)
                            + "): " + String(got) + ", the reference has " + String(want))
                    worst[form] = max(worst[form], err)
            var last = scratch.M.data[o + NV * NV - 1]
            if form == 1 and last == last:
                raise Error(name + ": the packed form's last word is " + String(last)
                    + ": a dense reader would not notice")
    print("  ", name, "nv", NV, " dense", worst[0], " packed", worst[1], " tree walk", yard, " (bar", bar,
        "; off-diagonal up to", off, ", worlds apart", apart, ", armature share", arm_share, ")")


def main() raises:
    var acc = default_accelerator()
    if not (acc.is_nvidia_gpu() or acc.is_apple_gpu()):
        print("SKIP test_warp_crba_gpu: needs warps of 32 lanes (NVIDIA or Metal)")
        return
    var ctx = DeviceContext()
    _case[Walker2dModel, 0, 0, 0](ctx, "Walker2D")
    _case[AntModel, 0, 0, 0](ctx, "Ant")
    _case[
        UnitreeG1MjlabModel,
        UnitreeG1MjlabConfig.NMESH_VERTS,
        UnitreeG1MjlabConfig.NHFIELD_DATA,
        UnitreeG1MjlabConfig.NMESH_TRI,
    ](ctx, "Unitree G1 (mjlab)")
    _case[SoArm101ParkK3Model, PARK_NMESH_VERTS, 0, 0](ctx, "SO-101 and three objects")
    print("test_warp_crba_gpu: ALL PASS")
