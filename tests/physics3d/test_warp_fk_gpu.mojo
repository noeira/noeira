"""The one-warp forward kinematics against `forward_kinematics`, from one state.

`fk_warp` (`noeira/physics3d/kinematics/warp_fk.mojo`) computes the body
poses a level of the tree at a time on one warp, from body rows, joint rows
and coordinates it first copies to shared memory. Its arithmetic is
`forward_kinematics._fk_body`'s. This file runs it and the serial kernel on
the device from one state and asks for the same poses, on five models:

  - Walker2D: a planar root of three joints ON ONE BODY (two slides and a
    hinge), then hinges;
  - mjlab's Unitree G1: a free root, 29 hinges, 31 bodies, and sites;
  - the Ant and Berkeley Humanoid Lite: free roots, fewer dofs than lanes;
  - the SO-101 arm on its fixed base with three loose objects: four trees,
    each with its own root's centre of mass in `cdof`.

Four worlds a model, each with its own joint angles and root pose. Each
model twice: as it is, and with `LANE_DR` (every lane's own offsets of the
bodies' centres of mass, up to 3 cm a coordinate).

Compared: `d.xpos`, `d.xquat`, `d.xipos` and `d.site_xpos`, each world
relative to its largest value (at least 1).

Then `kinematics_warp`, the same poses with the subtrees' centres of mass
and `cdof` in the same launch, against `forward_kinematics` +
`compute_subtree_com` + `compute_cdof`: the poses again, `d.subtree_com` and
`scratch.cdof`. Walker2D's root is where a slide's `cdof` and a second and a
third joint of one body are tested; the G1's, a free joint's six rows.

Then `fk_vel_warp`, the poses with the bodies' velocities, against
`forward_kinematics` + `compute_body_velocities`: the poses, the sites,
`d.xvel` and `d.xangvel`, with `LANE_DR` (a body's velocity is taken at its
centre of mass). It must leave `d.subtree_com` alone.

What makes the comparison bite, checked on every run:
  - the worlds are apart: some body of world 3 is 5 cm or more from where it
    is in world 0;
  - the outputs hold 777 on the device before either kernel runs (a mocap
    body's pose, an input, holds its world's own);
  - with `LANE_DR`, the reference's centres of mass are 1 cm or more from
    the reference's without it.

The SO-101's scene has a mocap body (its target): both kernels must leave
the pose it was given, and the fused one reads it for the centres of mass.

NOT RUN: a ball joint. No compile-time model in the tree has one.

NVIDIA ONLY: the kernel synchronises a warp; this prints SKIP elsewhere.

Run: pixi run -e nvidia mojo run -I . tests/physics3d/test_warp_fk_gpu.mojo
"""

from std.math import abs, sqrt
from max.gpu.host import default_accelerator
from max.gpu.host import DeviceContext

from noeira.physics3d.fields import Data, Model, DynamicsScratch, DimsLike
from noeira.physics3d.joint_types import JNT_HINGE, JNT_SLIDE, JNT_FREE
from noeira.physics3d.model.model_def import ModelDefLike
from noeira.physics3d.model.model_dims import ModelDims
from noeira.physics3d.kinematics.forward_kinematics import (
    forward_kinematics, compute_body_velocities,
)
from noeira.physics3d.kinematics.warp_fk import (
    fk_warp, fk_vel_warp, kinematics_warp,
)
from noeira.physics3d.dynamics.subtree_com import compute_subtree_com
from noeira.physics3d.dynamics.cdof import compute_cdof
from noeira.physics3d.gpu.constants import (
    BODY_IDX_MOCAP,
    MODEL_BODY_SIZE,
    MODEL_JOINT_SIZE,
    JOINT_IDX_TYPE,
    JOINT_IDX_QPOS_ADR,
    JOINT_IDX_RANGE_MIN,
    JOINT_IDX_RANGE_MAX,
)
from noeira.envs.walker2d.walker2d_xml import Walker2dModel
from noeira.envs.ant.ant_xml import AntModel
from noeira.envs.robots.berkeley_humanoid_lite_xml import (
    BerkeleyHumanoidLiteModel,
)
from noeira.envs.robots.so101_park_xml import (
    SoArm101ParkK3Model,
    PARK_NMESH_VERTS,
)
from noeira.envs.robots.unitree_g1_mjlab_xml import UnitreeG1MjlabModel
from noeira.envs.robots.unitree_g1_mjlab_config import UnitreeG1MjlabConfig

comptime DTYPE = DType.float32
comptime B = 4
# The same operations in the same order; the compiler may contract a
# multiply and an add differently in the two kernels. Measured on an RTX 5090
# (2026-12-14): 0 on Walker2D, 1.2e-7 on the G1 (`xquat`).
comptime BAR = 2e-6
# The velocities are sums over the joints above a body, taken in another
# order than the serial kernel's, parent to child.
comptime VEL_BAR = 1e-5
# How far apart two worlds' poses must be (metres).
comptime APART = 0.05


def _pose_mocap[
    D: DimsLike
](mut d: Data[DTYPE, D, B], mf: Model[DTYPE, D]):
    """A mocap body's pose is an input, which neither kernel writes: each
    world's own, on the host."""
    comptime NB = D.NBODY
    for b in range(1, NB):
        if mf.bodies.data[b * MODEL_BODY_SIZE + BODY_IDX_MOCAP] == 0:
            continue
        for w in range(B):
            for k in range(3):
                var p = Scalar[DTYPE](0.1 * Float64(w + k + 1))
                d.xpos.data[(w * NB + b) * 3 + k] = p
                d.xipos.data[(w * NB + b) * 3 + k] = p
            for k in range(4):
                d.xquat.data[(w * NB + b) * 4 + k] = 0.5


def _poses[
    D: DimsLike, WARP: Bool, LANE_DR: Bool
](
    mut d: Data[DTYPE, D, B],
    mut mf: Model[DTYPE, D],
    ctx: DeviceContext[],
) raises -> List[Float64]:
    """`xpos`, `xquat`, `xipos`, `site_xpos` (in that order) from `d.qpos` as
    it is on the host, by one of the two kernels."""
    comptime NB = D.NBODY
    comptime NS = D.NSITE
    for i in range(B * NB * 3):
        d.xpos.data[i] = 777
        d.xipos.data[i] = 777
    for i in range(B * NB * 4):
        d.xquat.data[i] = 777
    for i in range(B * NS * 3):
        d.site_xpos.data[i] = 777
    _pose_mocap(d, mf)
    d.upload_all(ctx)
    comptime if WARP:
        fk_warp[DTYPE, D, B, LANE_DR](d, mf, ctx)
    else:
        forward_kinematics["gpu", DTYPE, BATCH=B, LANE_DR=LANE_DR](
            d, mf, Optional(ctx)
        )
    d.xpos.download(ctx)
    d.xquat.download(ctx)
    d.xipos.download(ctx)
    d.site_xpos.download(ctx)
    var out = List[Float64]()
    for i in range(B * NB * 3):
        out.append(Float64(d.xpos.data[i]))
    for i in range(B * NB * 4):
        out.append(Float64(d.xquat.data[i]))
    for i in range(B * NB * 3):
        out.append(Float64(d.xipos.data[i]))
    for i in range(B * NS * 3):
        out.append(Float64(d.site_xpos.data[i]))
    return out^


def _fused[
    D: DimsLike, WARP: Bool
](
    mut d: Data[DTYPE, D, B],
    mut mf: Model[DTYPE, D],
    mut scratch: DynamicsScratch[DTYPE, D, B],
    ctx: DeviceContext[],
) raises -> List[Float64]:
    """`xpos`, `xquat`, `xipos`, `subtree_com`, `cdof` (in that order), with
    `LANE_DR`: by `kinematics_warp`, or by the three kernels it stands for."""
    comptime NB = D.NBODY
    comptime NV = D.NV
    for i in range(B * NB * 3):
        d.xpos.data[i] = 777
        d.xipos.data[i] = 777
        d.subtree_com.data[i] = 777
    for i in range(B * NB * 4):
        d.xquat.data[i] = 777
    for i in range(B * NV * 6):
        scratch.cdof.data[i] = 777
    _pose_mocap(d, mf)
    d.upload_all(ctx)
    scratch.cdof.upload(ctx)
    comptime if WARP:
        kinematics_warp[DTYPE, D, B, True](d, mf, scratch, ctx)
    else:
        forward_kinematics["gpu", DTYPE, BATCH=B, LANE_DR=True](
            d, mf, Optional(ctx)
        )
        compute_subtree_com["gpu", DTYPE, BATCH=B](d, mf, Optional(ctx))
        compute_cdof["gpu", DTYPE, BATCH=B](d, mf, scratch, Optional(ctx))
    d.xpos.download(ctx)
    d.xquat.download(ctx)
    d.xipos.download(ctx)
    d.subtree_com.download(ctx)
    scratch.cdof.download(ctx)
    var out = List[Float64]()
    for i in range(B * NB * 3):
        out.append(Float64(d.xpos.data[i]))
    for i in range(B * NB * 4):
        out.append(Float64(d.xquat.data[i]))
    for i in range(B * NB * 3):
        out.append(Float64(d.xipos.data[i]))
    for i in range(B * NB * 3):
        out.append(Float64(d.subtree_com.data[i]))
    for i in range(B * NV * 6):
        out.append(Float64(scratch.cdof.data[i]))
    return out^


def _vels[
    D: DimsLike, WARP: Bool
](
    mut d: Data[DTYPE, D, B],
    mut mf: Model[DTYPE, D],
    ctx: DeviceContext[],
) raises -> List[Float64]:
    """`xpos`, `xquat`, `xipos`, `site_xpos`, `xvel`, `xangvel` (in that
    order) with `LANE_DR`: by `fk_vel_warp`, or by the two kernels it stands
    for."""
    comptime NB = D.NBODY
    for i in range(B * NB * 3):
        d.xvel.data[i] = 777
        d.xangvel.data[i] = 777
        d.subtree_com.data[i] = 555
    for w in range(B):
        for v in range(D.NV):
            d.qvel.data[w * D.NV + v] = Scalar[DTYPE](
                Float64((w * 5 + v * 3) % 13 - 6) / 3.0
            )
    # the poses first, by the same kernel without the velocities: it fills
    # the host's copies with 777 and uploads everything
    var out = _poses[D, WARP, True](d, mf, ctx)
    comptime if WARP:
        # the poses the one launch writes, not the ones above
        for i in range(B * NB * 3):
            d.xpos.data[i] = 777
            d.xipos.data[i] = 777
        for i in range(B * NB * 4):
            d.xquat.data[i] = 777
        _pose_mocap(d, mf)
        d.upload_all(ctx)
        fk_vel_warp[DTYPE, D, B, True](d, mf, ctx)
        d.xpos.download(ctx)
        d.xquat.download(ctx)
        d.xipos.download(ctx)
        d.site_xpos.download(ctx)
        out = List[Float64]()
        for i in range(B * NB * 3):
            out.append(Float64(d.xpos.data[i]))
        for i in range(B * NB * 4):
            out.append(Float64(d.xquat.data[i]))
        for i in range(B * NB * 3):
            out.append(Float64(d.xipos.data[i]))
        for i in range(B * D.NSITE * 3):
            out.append(Float64(d.site_xpos.data[i]))
    else:
        compute_body_velocities["gpu", DTYPE, BATCH=B, LANE_DR=True](
            d, mf, Optional(ctx)
        )
    d.xvel.download(ctx)
    d.xangvel.download(ctx)
    d.subtree_com.download(ctx)
    for i in range(B * NB * 3):
        out.append(Float64(d.xvel.data[i]))
    for i in range(B * NB * 3):
        out.append(Float64(d.xangvel.data[i]))
    for i in range(B * NB * 3):
        if d.subtree_com.data[i] != 555:
            raise Error("the velocity pass wrote `subtree_com`")
    return out^


def _worst(
    a: List[Float64], b: List[Float64], start: Int, per_world: Int
) -> Float64:
    """Over the worlds, the largest `|a - b|` of a world over that world's
    largest `|b|` (at least 1), on `per_world` words a world from `start`."""
    var worst = Float64(0)
    for w in range(B):
        var big = Float64(1)
        var diff = Float64(0)
        for i in range(per_world):
            var k = start + w * per_world + i
            if abs(b[k]) > big:
                big = abs(b[k])
            if abs(a[k] - b[k]) > diff:
                diff = abs(a[k] - b[k])
        if diff / big > worst:
            worst = diff / big
    return worst


def _case[
    MODEL: ModelDefLike, NMV: Int, NHF: Int, NMT: Int
](
    ctx: DeviceContext[], name: String, root_z: Float64, amp: Float64,
    planar: Bool = False,
) raises:
    """`planar`: the first three joints are a planar root. A free joint
    after the first (an object of the scene) takes its own place and
    attitude in every world."""
    comptime MD = ModelDims[
        MODEL, nmesh_verts=NMV, nhfield_data=NHF, nmesh_tri=NMT
    ]
    comptime NQ = MD.NQ
    comptime NJOINT = MD.NJOINT
    comptime NB = MD.NBODY
    comptime NS = MD.NSITE
    print("--- ", name, ": bodies", NB, " joints", NJOINT, " sites", NS)

    var mf = Model[DTYPE, MD]()
    MODEL.init_fields[DTYPE](ctx, mf)
    var d = Data[DTYPE, MD, B]()

    var free_root = Int(mf.joints.data[JOINT_IDX_TYPE]) == JNT_FREE
    for w in range(B):
        for i in range(NQ):
            d.qpos.data[w * NQ + i] = 0
        var a_w = amp * (Float64(w) + 1.0) / 2.0
        for j in range(NJOINT):
            var jo = j * MODEL_JOINT_SIZE
            var jtype = Int(mf.joints.data[jo + JOINT_IDX_TYPE])
            if jtype == JNT_FREE and j > 0:
                var o = w * NQ + Int(mf.joints.data[jo + JOINT_IDX_QPOS_ADR])
                var ox = 0.25 * Float64((w * 3 + j) % 5 - 2)
                var oy = 0.2 * Float64((w + j * 2) % 5 - 2)
                var on = sqrt(1.0 + ox * ox + oy * oy)
                d.qpos.data[o + 0] = Scalar[DTYPE](0.3 + 0.06 * Float64(w))
                d.qpos.data[o + 1] = Scalar[DTYPE](0.1 * Float64(j % 4) - 0.15)
                d.qpos.data[o + 2] = Scalar[DTYPE](0.1 + 0.03 * Float64(w))
                d.qpos.data[o + 3] = Scalar[DTYPE](1.0 / on)
                d.qpos.data[o + 4] = Scalar[DTYPE](ox / on)
                d.qpos.data[o + 5] = Scalar[DTYPE](oy / on)
                continue
            if jtype != JNT_HINGE and jtype != JNT_SLIDE:
                continue
            if planar and j < 3:
                continue  # the planar root: set below
            var adr = Int(mf.joints.data[jo + JOINT_IDX_QPOS_ADR])
            var q = a_w * Float64((w * 7 + j * 5) % 11 - 5) / 5.0
            var rmin = Float64(mf.joints.data[jo + JOINT_IDX_RANGE_MIN])
            var rmax = Float64(mf.joints.data[jo + JOINT_IDX_RANGE_MAX])
            if rmin >= -1e9 and rmax <= 1e9:
                if q > rmax:
                    q = rmax
                if q < rmin:
                    q = rmin
            d.qpos.data[w * NQ + adr] = Scalar[DTYPE](q)
        if free_root:
            var qw = 1.0
            var qx = 0.3 * Float64(w)
            var qy = -0.2 * Float64(w) + 0.1
            var qz = 0.15 * Float64(w)
            var qn = sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
            d.qpos.data[w * NQ + 0] = Scalar[DTYPE](0.2 * Float64(w))
            d.qpos.data[w * NQ + 2] = Scalar[DTYPE](root_z)
            d.qpos.data[w * NQ + 3] = Scalar[DTYPE](qw / qn)
            d.qpos.data[w * NQ + 4] = Scalar[DTYPE](qx / qn)
            d.qpos.data[w * NQ + 5] = Scalar[DTYPE](qy / qn)
            d.qpos.data[w * NQ + 6] = Scalar[DTYPE](qz / qn)
        elif planar:
            # the planar root: both slides off their reference, so that a
            # slide's sign shows on its own axis
            d.qpos.data[w * NQ + 0] = Scalar[DTYPE](0.25 * Float64(w) + 0.15)
            d.qpos.data[w * NQ + 1] = Scalar[DTYPE](root_z)
            d.qpos.data[w * NQ + 2] = Scalar[DTYPE](0.3 * Float64(w) - 0.4)

    # each lane's offsets of the centres of mass (`lane_dr`: friction, then
    # the three offsets, a body). The three differ on every body: with equal
    # offsets a kernel reading x for y passes.
    for w in range(B):
        for b in range(NB):
            for k in range(3):
                d.lane_dr.data[(w * NB + b) * 4 + 1 + k] = Scalar[DTYPE](
                    Float64((w * 5 + b * 3 + k * 2) % 7 - 3) / 100.0
                )
    var plain = _poses[MD, False, False](d, mf, ctx)
    _compare(name, "as it is", _poses[MD, True, False](d, mf, ctx), plain, NB, NS)
    var shifted = _poses[MD, False, True](d, mf, ctx)
    var moved = Float64(0)
    for i in range(B * NB * 3):
        var k = B * NB * 7 + i
        if abs(shifted[k] - plain[k]) > moved:
            moved = abs(shifted[k] - plain[k])
    print("      LANE_DR moves a centre of mass by up to", moved, "m")
    if moved < 0.01:
        raise Error(name + ": LANE_DR does not move the reference's centres of mass")
    _compare(name, "LANE_DR", _poses[MD, True, True](d, mf, ctx), shifted, NB, NS)

    # the fused kernel
    comptime NV = MD.NV
    var scratch = DynamicsScratch[DTYPE, MD, B]()
    scratch.upload_all(ctx)
    var three = _fused[MD, False](d, mf, scratch, ctx)
    var fused = _fused[MD, True](d, mf, scratch, ctx)
    for i in range(len(three)):
        if three[i] == 777.0 or fused[i] == 777.0:
            raise Error(
                name + ": word " + String(i) + " of the fused kernel's outputs"
                " (or of its reference's) still holds the value written before"
            )
    var o_com = B * NB * 10
    var o_cdof = o_com + B * NB * 3
    var f_pos = _worst(fused, three, 0, NB * 3)
    var f_quat = _worst(fused, three, B * NB * 3, NB * 4)
    var f_ipos = _worst(fused, three, B * NB * 7, NB * 3)
    var f_com = _worst(fused, three, o_com, NB * 3)
    var f_cdof = _worst(fused, three, o_cdof, NV * 6)
    # The linear half of a rotation's `cdof` row is its axis crossed with the
    # lever from its anchor to the root's centre of mass: count the words
    # that are neither 0 nor a unit axis's 1.
    var lin = 0
    for w in range(B):
        for dof in range(NV):
            for k in range(3, 6):
                var v = abs(three[o_cdof + (w * NV + dof) * 6 + k])
                if v > 0.02 and v < 0.98:
                    lin += 1
    print(
        "      [fused] xpos", f_pos, " xquat", f_quat, " xipos", f_ipos,
        " subtree_com", f_com, " cdof", f_cdof, " (bar", BAR, "; cdof words"
        " made by a lever:", lin, ")",
    )
    var hinges = 0
    for j in range(NJOINT):
        if Int(mf.joints.data[j * MODEL_JOINT_SIZE + JOINT_IDX_TYPE]) == JNT_HINGE:
            hinges += 1
    if lin < B * hinges:
        raise Error(name + ": the cdof rows have too few lever words to compare")
    if (
        f_pos > BAR or f_quat > BAR or f_ipos > BAR or f_com > BAR
        or f_cdof > BAR
    ):
        raise Error(
            name + " [fused]: the one-launch kinematics are not the three"
            " kernels' (xpos " + String(f_pos) + ", xquat " + String(f_quat)
            + ", xipos " + String(f_ipos) + ", subtree_com " + String(f_com)
            + ", cdof " + String(f_cdof) + ")"
        )

    # the poses with the velocities
    var two = _vels[MD, False](d, mf, ctx)
    var one = _vels[MD, True](d, mf, ctx)
    _compare(name, "velocities", one, two, NB, NS)
    var o_vel = B * NB * 10 + B * NS * 3
    var o_ang = o_vel + B * NB * 3
    var v_lin = _worst(one, two, o_vel, NB * 3)
    var v_ang = _worst(one, two, o_ang, NB * 3)
    # bodies whose velocity is not their parent's: the last body's is made of
    # its whole chain
    var fast = Float64(0)
    for i in range(B * NB * 3):
        if abs(two[o_vel + i]) > fast:
            fast = abs(two[o_vel + i])
    print(
        "      [velocities] xvel", v_lin, " xangvel", v_ang, " (bar", VEL_BAR,
        "; fastest coordinate", fast, "m/s)",
    )
    if fast < 1.0:
        raise Error(name + ": the bodies hardly move")
    if v_lin > VEL_BAR or v_ang > VEL_BAR:
        raise Error(
            name + ": the one-warp velocities are not the serial kernel's"
            " (xvel " + String(v_lin) + ", xangvel " + String(v_ang) + ")"
        )


def _compare(
    name: String,
    leg: String,
    warp: List[Float64],
    reference: List[Float64],
    NB: Int,
    NS: Int,
) raises:

    for i in range(len(reference)):
        if reference[i] == 777.0 or warp[i] == 777.0:
            raise Error(
                name + ": word " + String(i) + " of the poses still holds the"
                " value written before the kernels ran"
            )
    var apart = Float64(0)
    for i in range(NB * 3):
        var dd = abs(reference[3 * NB * 3 + i] - reference[i])
        if dd > apart:
            apart = dd
    print("      world 3 from world 0, the farthest body coordinate:", apart, "m")
    if apart < APART:
        raise Error(name + ": the worlds hold the same pose: one world is tested four times")

    var o_quat = B * NB * 3
    var o_ipos = o_quat + B * NB * 4
    var o_site = o_ipos + B * NB * 3
    var e_pos = _worst(warp, reference, 0, NB * 3)
    var e_quat = _worst(warp, reference, o_quat, NB * 4)
    var e_ipos = _worst(warp, reference, o_ipos, NB * 3)
    var e_site = _worst(warp, reference, o_site, NS * 3)
    print(
        "      [" + leg + "] warp kernel against the serial one: xpos", e_pos, " xquat",
        e_quat, " xipos", e_ipos, " site_xpos", e_site, " (bar", BAR, ")",
    )
    if e_pos > BAR or e_quat > BAR or e_ipos > BAR or e_site > BAR:
        raise Error(
            name + " [" + leg + "]: the one-warp poses are not the serial kernel's (xpos "
            + String(e_pos) + ", xquat " + String(e_quat) + ", xipos "
            + String(e_ipos) + ", site_xpos " + String(e_site) + ")"
        )


def main() raises:
    var acc = default_accelerator()
    if not (acc.is_nvidia_gpu() or acc.is_apple_gpu()):
        print("SKIP test_warp_fk_gpu: needs warps of 32 lanes (NVIDIA or Metal)")
        return
    var ctx = DeviceContext()
    _case[Walker2dModel, 0, 0, 0](ctx, "Walker2D", 1.10, 0.6, planar=True)
    _case[
        UnitreeG1MjlabModel,
        UnitreeG1MjlabConfig.NMESH_VERTS,
        UnitreeG1MjlabConfig.NHFIELD_DATA,
        UnitreeG1MjlabConfig.NMESH_TRI,
    ](ctx, "Unitree G1 (mjlab)", 0.76, 0.5)
    _case[AntModel, 0, 0, 0](ctx, "Ant", 0.75, 0.6)
    _case[BerkeleyHumanoidLiteModel, 0, 0, 0](
        ctx, "Berkeley Humanoid Lite", 0.6, 0.5
    )
    _case[SoArm101ParkK3Model, PARK_NMESH_VERTS, 0, 0](
        ctx, "SO-101 and three objects", 0.0, 0.8
    )
    print("test_warp_fk_gpu: ALL PASS")
