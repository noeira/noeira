"""The one-warp bias forces against `compute_bias_forces_rne`, from one state.

`rne_warp` (`noeira/physics3d/dynamics/warp_rne.mojo`) computes
`scratch.bias` with no pass over the body tree's levels: each body's lane
redoes its ancestors' sums, and each dof's lane adds the forces of the bodies
under it. This file runs it and the serial kernel of `rne.mojo` on the device
from one state, and asks that they agree to rounding, on five models:

  - Walker2D: a planar root of three joints ON ONE BODY (two slides and a
    hinge), then hinges;
  - mjlab's Unitree G1: a free root (its three translations add nothing to
    the acceleration, its three rotations cross ONE velocity), 29 hinges on
    two legs, a waist and two arms, 35 dofs on 32 lanes;
  - the Ant and Berkeley Humanoid Lite: free roots, fewer dofs than lanes;
  - the SO-101 arm on its fixed base with three loose objects: four trees.

Four worlds a model, each with its own joint angles, root attitude and a
velocity on every dof.

Compared: `scratch.bias`, each world relative to its largest value; and
`d.xvel` / `d.xangvel`, which `rne_warp` writes from the same sums, against
`compute_body_velocities`.

What makes the comparison bite, checked on every run:
  - the velocity terms are live: the reference at zero velocity (gravity
    alone) is far from the reference at the test's velocity, in every world;
  - `scratch.bias`, `d.xvel` and `d.xangvel` hold 777 on the device before
    `rne_warp` runs.

NOT RUN: a ball joint. No compile-time model in the tree has one. In the
kernel it is the free joint's rotations (the first takes the velocity, the
two others keep it) without the three translations before them.

NVIDIA ONLY: the kernel synchronises a warp; this prints SKIP elsewhere.

Run: pixi run -e nvidia mojo run -I . tests/physics3d/test_warp_rne_gpu.mojo
"""

from std.math import abs, sqrt
from max.gpu.host import default_accelerator
from max.gpu.host import DeviceContext

from noeira.physics3d.fields import Data, Model, DynamicsScratch, DimsLike
from noeira.physics3d.joint_types import JNT_HINGE, JNT_SLIDE, JNT_FREE
from noeira.physics3d.model.model_def import ModelDefLike
from noeira.physics3d.model.model_dims import ModelDims
from noeira.physics3d.kinematics.forward_kinematics import (
    forward_kinematics,
    compute_body_velocities,
)
from noeira.physics3d.dynamics.subtree_com import compute_subtree_com
from noeira.physics3d.dynamics.cdof import compute_cdof
from noeira.physics3d.dynamics.rne import compute_bias_forces_rne
from noeira.physics3d.dynamics.warp_rne import rne_warp
from noeira.physics3d.gpu.constants import (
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
# Two float32 kernels whose sums over a subtree are in different orders.
# Measured on an RTX 5090 (2026-12-14): 8.2e-8 (Walker2D), 1.6e-7 (the G1).
comptime BAR = 5e-6
# The velocities: one sum about the root's centre of mass moved to the body's,
# against a walk of the joints with the levers taken at the body. Measured:
# 1.6e-7 (Walker2D), 2.6e-7 (the G1).
comptime BAR_VEL = 5e-6
# The velocity terms must move the bias by this share of its largest value.
comptime LIVE_VELOCITY = 0.1


def _bias[
    D: DimsLike, WARP: Bool
](
    mut d: Data[DTYPE, D, B],
    mut mf: Model[DTYPE, D],
    mut scratch: DynamicsScratch[DTYPE, D, B],
    ctx: DeviceContext[],
) raises -> List[Float64]:
    """`scratch.bias` from `d`'s state as it is on the host, by one of the
    two kernels, then the bodies' velocities (`xvel`, then `xangvel`)."""
    comptime NV = D.NV
    comptime NB = D.NBODY
    for i in range(B * NB * 3):
        d.xvel.data[i] = 777
        d.xangvel.data[i] = 777
    d.upload_all(ctx)
    for i in range(B * NV):
        scratch.bias.data[i] = 777
    scratch.bias.upload(ctx)
    forward_kinematics["gpu", DTYPE, BATCH=B](d, mf, Optional(ctx))
    compute_subtree_com["gpu", DTYPE, BATCH=B](d, mf, Optional(ctx))
    compute_cdof["gpu", DTYPE, BATCH=B](d, mf, scratch, Optional(ctx))
    comptime if WARP:
        rne_warp[DTYPE, D, B](d, mf, scratch, ctx)
    else:
        compute_body_velocities["gpu", DTYPE, BATCH=B](d, mf, Optional(ctx))
        compute_bias_forces_rne["gpu", DTYPE, BATCH=B](
            d, mf, scratch, Optional(ctx)
        )
    scratch.bias.download(ctx)
    d.xvel.download(ctx)
    d.xangvel.download(ctx)
    var out = List[Float64]()
    for i in range(B * NV):
        out.append(Float64(scratch.bias.data[i]))
    for i in range(B * NB * 3):
        out.append(Float64(d.xvel.data[i]))
    for i in range(B * NB * 3):
        out.append(Float64(d.xangvel.data[i]))
    return out^


def _part(a: List[Float64], start: Int, n: Int) -> List[Float64]:
    var out = List[Float64]()
    for i in range(n):
        out.append(a[start + i])
    return out^


def _worst(a: List[Float64], b: List[Float64], per_world: Int) -> Float64:
    """The largest `|a - b|` of a world over that world's largest `|b|`
    (floored at 1), over the worlds."""
    var worst = Float64(0)
    for w in range(B):
        var big = Float64(1)
        var diff = Float64(0)
        for i in range(per_world):
            var vb = abs(b[w * per_world + i])
            if vb > big:
                big = vb
            var dd = abs(a[w * per_world + i] - b[w * per_world + i])
            if dd > diff:
                diff = dd
        if diff / big > worst:
            worst = diff / big
    return worst


def _least(a: List[Float64], b: List[Float64], per_world: Int) -> Float64:
    """The smallest over the worlds of what `_worst` takes the largest of."""
    var least = Float64(1e30)
    for w in range(B):
        var big = Float64(1)
        var diff = Float64(0)
        for i in range(per_world):
            var vb = abs(b[w * per_world + i])
            if vb > big:
                big = vb
            var dd = abs(a[w * per_world + i] - b[w * per_world + i])
            if dd > diff:
                diff = dd
        if diff / big < least:
            least = diff / big
    return least


def _case[
    MODEL: ModelDefLike, NMV: Int, NHF: Int, NMT: Int
](
    ctx: DeviceContext[], name: String, root_z: Float64, amp: Float64,
    planar: Bool = False, speed: Float64 = 1.0,
) raises:
    """`planar`: the first three joints are a planar root. A free joint
    after the first (an object of the scene) takes its own place and
    attitude in every world. `speed` multiplies the velocities."""
    comptime MD = ModelDims[
        MODEL, nmesh_verts=NMV, nhfield_data=NHF, nmesh_tri=NMT
    ]
    comptime NQ = MD.NQ
    comptime NV = MD.NV
    comptime NJOINT = MD.NJOINT
    print("--- ", name, ": nv", NV, " bodies", MD.NBODY, " joints", NJOINT)

    var mf = Model[DTYPE, MD]()
    MODEL.init_fields[DTYPE](ctx, mf)
    var d = Data[DTYPE, MD, B]()
    var scratch = DynamicsScratch[DTYPE, MD, B]()
    scratch.upload_all(ctx)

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
            d.qpos.data[w * NQ + 1] = Scalar[DTYPE](root_z)
            d.qpos.data[w * NQ + 2] = Scalar[DTYPE](0.3 * Float64(w) - 0.4)

    # gravity alone, by the reference
    for i in range(B * NV):
        d.qvel.data[i] = 0
    var ref_still = _part(_bias[MD, False](d, mf, scratch, ctx), 0, B * NV)

    # a velocity on every dof, 1 to 4 rad/s (or m/s)
    for w in range(B):
        for i in range(NV):
            var v = Float64((w * 7 + i * 5) % 13 - 6)
            if v == 0.0:
                v = 2.0
            d.qvel.data[w * NV + i] = Scalar[DTYPE](
                v * speed * 2.0 / 3.0
            )
    comptime NB3 = MD.NBODY * 3
    var ref_all = _bias[MD, False](d, mf, scratch, ctx)
    var warp_all = _bias[MD, True](d, mf, scratch, ctx)
    var reference = _part(ref_all, 0, B * NV)
    var warp = _part(warp_all, 0, B * NV)
    for i in range(len(warp_all)):
        if warp_all[i] == 777.0:
            raise Error(
                name + ": word " + String(i) + " of the kernel's outputs still"
                " holds the value written before it ran"
            )
    var moving = 0
    for i in range(B * NB3):
        if abs(ref_all[B * NV + i]) > 0.5:
            moving += 1
        if abs(ref_all[B * NV + B * NB3 + i]) > 0.5:
            moving += 1
    var e_v = _worst(
        _part(warp_all, B * NV, B * NB3), _part(ref_all, B * NV, B * NB3), NB3
    )
    var e_w = _worst(
        _part(warp_all, B * NV + B * NB3, B * NB3),
        _part(ref_all, B * NV + B * NB3, B * NB3),
        NB3,
    )
    print(
        "      bodies' velocities against `compute_body_velocities`: linear",
        e_v, " angular", e_w, " (bar", BAR_VEL, "; components over 0.5:",
        moving, ")",
    )
    if moving < B * NB3 // 2:
        raise Error(name + ": the bodies hardly move: the velocities are not tested")
    if e_v > BAR_VEL or e_w > BAR_VEL:
        raise Error(
            name + ": the bodies' velocities are " + String(e_v) + " (linear) and "
            + String(e_w) + " (angular) from `compute_body_velocities`"
        )

    var live = _least(reference, ref_still, NV)
    print("      velocity terms over the largest bias, least world:", live)
    if live < LIVE_VELOCITY:
        raise Error(
            name + ": the velocity terms move the bias by " + String(live)
            + " of its largest value in a world: the state does not test them"
        )
    var err = _worst(warp, reference, NV)
    print("      warp kernel against the serial one:", err, " (bar", BAR, ")")
    if err > BAR:
        for w in range(B):
            var line = String("      world ") + String(w) + ":"
            for i in range(NV):
                line += (
                    " " + String(warp[w * NV + i]) + "/"
                    + String(reference[w * NV + i])
                )
            print(line)
        raise Error(
            name + ": the one-warp bias forces are " + String(err)
            + " from the serial kernel's"
        )


def main() raises:
    var acc = default_accelerator()
    if not (acc.is_nvidia_gpu() or acc.is_apple_gpu()):
        print("SKIP test_warp_rne_gpu: needs warps of 32 lanes (NVIDIA or Metal)")
        return
    var ctx = DeviceContext()
    _case[Walker2dModel, 0, 0, 0](ctx, "Walker2D", 1.10, 0.6, planar=True)
    _case[
        UnitreeG1MjlabModel,
        UnitreeG1MjlabConfig.NMESH_VERTS,
        UnitreeG1MjlabConfig.NHFIELD_DATA,
        UnitreeG1MjlabConfig.NMESH_TRI,
    ](ctx, "Unitree G1 (mjlab)", 0.76, 0.5)
    _case[AntModel, 0, 0, 0](
        ctx, "Ant", 0.75, 0.6, speed=2.0
    )
    _case[BerkeleyHumanoidLiteModel, 0, 0, 0](
        ctx, "Berkeley Humanoid Lite", 0.6, 0.5, speed=2.0
    )
    _case[SoArm101ParkK3Model, PARK_NMESH_VERTS, 0, 0](
        ctx, "SO-101 and three objects", 0.0, 0.8, speed=6.0
    )
    print("test_warp_rne_gpu: ALL PASS")
