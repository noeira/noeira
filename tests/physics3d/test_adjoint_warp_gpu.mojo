"""The backward pass of Euler steps on the device (`adjoint/euler_warp.mojo`)
against the host's (`adjoint/euler.mojo`), which has its own gates against
MuJoCo and against differences of our steps.

    pixi run -e nvidia mojo build -I . \\
        tests/physics3d/test_adjoint_warp_gpu.mojo -o /tmp/t && /tmp/t

NVIDIA; or Metal, with the one-warp route switched on there
(`-D WARP_ON_METAL=1`). `-D CASE=0` to `7` builds one case.

The device steps four worlds in float32 and leaves a tape. The host takes the
tape's numbers, in FLOAT64, and goes backward through the same steps: what is
between the two is the device's kernel and its rounding. Two worlds are on the
ground, two in the air with their joints bent so that parts touch; in each,
some joints start past a limit.

  ONE STEP    the host gets the cotangents the device had at each step
  THE WINDOW  each carries its own from the last step to the first

BOXES (cases 2 and 3): the two scenes of `adjoint_box_scenes`, which the host's
pass is checked on against MuJoCo. Four worlds start from the scene's own
pose with their own velocities, and are stepped thirty times before the tape:
at rest a capsule lies exactly flat on a face, where MuJoCo's rules for its
points tie and float32 and float64 need not take the same one.
These cases also check THE FORWARD STEP'S CONTACTS, which for a box are new on
this route (`collision/warp_pairs`): at each state of the tape, the records the
pair list's kernel wrote against those of the kernel that sweeps the geoms, as
sets.

THE ELLIPTIC CONE (cases 4 to 6): the same two scenes on it, at condim 4 and
at 3; and the mjlab G1 with its crate pressed between its arms, the model of the
crate policy, taken three steps after `held_crate`.
In that last one a step has 28 contacts under the feet and up to six that slip on
the crate, and FLOAT32 itself moves the answer: the host's pass in float32, on
the same tape, is up to 8.7e-3 from its own in float64 (26 Dec 2026), the device
3.5e-3 (cosine 0.999997), with every contact in the same zone of its cone. So
the case runs the host in float32 too, and the device may be `BAR_HELD` off, and
no more than twice what that one is. The two scenes keep the bar of the others:
2.0e-5 and 1.6e-5 a step, 3.2e-5 the window.

A MASS PER WORLD (case 7): the last case again, each world with its own mass of
the crate (`LANE_MASS`), 0.5 to 2.9 times the model's. The host knows nothing of it: it is
given, world by world, a model whose crate has that mass, that inertia and that
weight (and the same armature on its joint, which is not mass). And the kernel built without `LANE_MASS` must not pass `check`.

Checked on every run, so that the comparison is of what it says:
  - the device and the host count the same contacts, pairs and limits that
    push, and over a case there is at least one of each that the robot can have;
  - `check` passes, and RAISES when the tape's accelerations are 1 % off;
  - the damped case is another answer than the undamped one;
  - on the cone, contacts stick and contacts slip; and the kernel built for the
    other cone refuses the model;
  - a scene with boxes met each feature of a box and each rule of a capsule
    that it is there for (`EulerVJP.met`), and a box stood on the plane by
    four corners.
  - `EulerVJPWarp` built without `BOXES=True` refuses a scene with boxes.
"""

from std.math import abs, sqrt
from std.sys import get_defined_int
from max.gpu.host import DeviceContext

from noeira.envs.half_cheetah.half_cheetah_xml import HalfCheetahModel
from noeira.envs.robots.unitree_g1_mjlab_box_xml import UnitreeG1MjlabBoxModel
from noeira.envs.robots.unitree_g1_mjlab_config import UnitreeG1MjlabConfig
from noeira.envs.robots.unitree_g1_mjlab_xml import UnitreeG1MjlabModel
from noeira.physics3d.adjoint.euler import EulerVJP
from noeira.physics3d.adjoint.rows import (
    RULES, FEATURE_FACE, FEATURE_EDGE, FEATURE_CORNER, FEATURE_INSIDE,
    FEATURE_ON_PLANE, RULE_NONE, RULE_END, RULE_NEAR_EDGE, RULE_NEAR_CORNER,
    RULE_WIDTH, RULE_ALONG, RULE_CROSS,
)
from noeira.physics3d.collision.broadphase_sap import detect_contacts_auto
from noeira.physics3d.adjoint.euler_warp import (
    EulerTape, EulerVJPWarp, VJP_STATS, VJP_RESIDUAL, VJP_CONTACTS,
    VJP_LIMITS, VJP_PAIRS,
)
from noeira.physics3d.fields import Data, Model, DimsLike, SpecFields
from noeira.physics3d.gpu.constants import (
    MODEL_JOINT_SIZE, JOINT_IDX_TYPE, JOINT_IDX_QPOS_ADR, JOINT_IDX_DAMPING,
    JOINT_IDX_DOF_ADR, JOINT_IDX_ARMATURE,
    JOINT_IDX_RANGE_MIN, JOINT_IDX_RANGE_MAX,
    CONTACT_SIZE, METADATA_SIZE, META_IDX_NUM_CONTACTS,
    MODEL_BODY_SIZE, BODY_IDX_MASS, BODY_IDX_IXX, BODY_IDX_IYY, BODY_IDX_IZZ,
)
from noeira.physics3d.dynamics.lane_mass import (
    lane_mass_reset, set_lane_mass_scale,
)
from noeira.physics3d.integrator.euler import EulerIntegrator
from noeira.physics3d.joint_types import JNT_HINGE, JNT_SLIDE, JNT_FREE
from noeira.physics3d.model.model_def import ModelDefLike
from noeira.physics3d.model.model_dims import ModelDims
from noeira.physics3d.solver.newton_solve import newton_warp_live
from noeira.physics3d.types import ConeType
from tests.physics3d.adjoint_box_scenes import (
    TableModel, CratesModel, TableConeModel, CratesConeModel, held_crate,
)

comptime DT = DType.float32
comptime HT = DType.float64
comptime H = Scalar[HT]
comptime B = 4
comptime STEPS = 4
# Measured on an Apple GPU (2026-12-16): 3.9e-5, 7.6e-5 and 5.0e-5 a step, and
# 2.6e-5, 7.6e-5 and 5.6e-5 the window (HalfCheetah; the G1; damped).
comptime BAR_STEP = 1e-3
comptime BAR_WINDOW = 1e-3
comptime BAR_HELD = 1e-2
comptime ONE_CASE: Int = get_defined_int["CASE", -1]()
# Steps of a scene before its tape, and the two collision kernels' records
# apart (float32, the same poses).
comptime WARM = 30
comptime BAR_RECORD = 1e-5


def _noise(k: Int) -> Float64:
    """In [-1, 1], the same on every machine."""
    var x = (k * 7919 + 104729) * 1103515245 % 2147483648
    return Float64(x) / 1073741824.0 - 1


def _off(dev: List[H], host: List[H]) -> Float64:
    """The largest difference over the largest number; not a number is 1e30."""
    var w = Float64(0)
    var m = Float64(1e-12)
    for i in range(len(host)):
        var e = Float64(abs(dev[i] - host[i]))
        w = max(w, e if e == e else 1e30)
        m = max(m, Float64(abs(host[i])))
    return w / m


def _cosine(a: List[H], b: List[H]) -> Float64:
    var ab = H(0)
    var aa = H(1e-300)
    var bb = H(1e-300)
    for i in range(len(a)):
        ab += a[i] * b[i]
        aa += a[i] * a[i]
        bb += b[i] * b[i]
    return Float64(ab / sqrt(aa * bb))


def _on(feature: Int, rule: Int) -> Int:
    """`EulerVJP.met`'s index."""
    return feature * RULES + rule


struct Records(Movable):
    """What a collision kernel left: each world's count and its records."""

    var n: List[Int]
    var rec: List[Float64]
    var maxc: Int

    def __init__[
        D: DimsLike
    ](out self, mut d: Data[DT, D, B], ctx: DeviceContext[]) raises:
        d.contacts.download(ctx)
        d.meta.download(ctx)
        self.maxc = d.dims.get_max_contacts()
        self.n = List[Int]()
        self.rec = List[Float64]()
        for w in range(B):
            self.n.append(
                Int(d.meta.data[w * METADATA_SIZE + META_IDX_NUM_CONTACTS])
            )
        for i in range(B * self.maxc * CONTACT_SIZE):
            self.rec.append(Float64(d.contacts.data[i]))

    def at(self, w: Int, c: Int, f: Int) -> Float64:
        return self.rec[(w * self.maxc + c) * CONTACT_SIZE + f]


def _same_records(name: String, got: Records, want: Records) raises -> Int:
    """Each record of `got` is one of `want`, on the same two bodies, and there
    are as many: but for the forces, which no solver has written. Returns the
    most records two bodies had in a world."""
    var most = 0
    for w in range(B):
        if got.n[w] != want.n[w] or got.n[w] >= got.maxc:
            raise Error(
                name + ": world " + String(w) + ": the pair list's kernel has "
                + String(got.n[w]) + " contacts, the sweep's "
                + String(want.n[w]) + " (of " + String(got.maxc) + ")"
            )
        var used = List[Bool](length=want.n[w], fill=False)
        for c in range(got.n[w]):
            var best = -1
            var best_d = Float64(1e30)
            var same = 0
            for c2 in range(want.n[w]):
                # the world is body 0 for one kernel and -1 for another
                if max(got.at(w, c, 0), 0.0) != max(
                    want.at(w, c2, 0), 0.0
                ) or max(got.at(w, c, 1), 0.0) != max(want.at(w, c2, 1), 0.0):
                    continue
                same += 1
                if used[c2]:
                    continue
                var far = Float64(0)
                for f in range(2, CONTACT_SIZE):
                    if (f >= 10 and f <= 12) or (f >= 17 and f <= 19):
                        continue
                    var e = abs(got.at(w, c, f) - want.at(w, c2, f))
                    far = max(far, e if e == e else 1e30)
                if far < best_d:
                    best_d = far
                    best = c2
            most = max(most, same)
            if best < 0 or best_d > BAR_RECORD:
                raise Error(
                    name + ": world " + String(w) + " record " + String(c)
                    + ": the sweep's kernel has none like it (the nearest is "
                    + String(best_d) + " away)"
                )
            used[best] = True
    return most


def _mass(w: Int) -> Float64:
    """World `w`'s crate, in times the model's."""
    return 0.5 + 0.8 * Float64(w)


struct Crate(Movable):
    """A body's mass, inertia and weight in the contacts, as the model has them,
    and the same body of another density."""

    var b: Int
    var mass: Float64
    var inertia: List[Float64]
    var weight: List[Float64]

    def __init__[D: DimsLike](out self, m: Model[HT, D], b: Int):
        self.b = b
        self.mass = m.bodies.data[b * MODEL_BODY_SIZE + BODY_IDX_MASS]
        self.inertia = List[Float64]()
        for f in [BODY_IDX_IXX, BODY_IDX_IYY, BODY_IDX_IZZ]:
            self.inertia.append(m.bodies.data[b * MODEL_BODY_SIZE + f])
        self.weight = List[Float64]()
        for i in range(2):
            self.weight.append(m.body_invweight0.data[b * 2 + i])

    def weighs[X: DType, D: DimsLike](self, mut m: Model[X, D], s: Float64):
        var o = self.b * MODEL_BODY_SIZE
        m.bodies.data[o + BODY_IDX_MASS] = Scalar[X](self.mass * s)
        var i = 0
        for f in [BODY_IDX_IXX, BODY_IDX_IYY, BODY_IDX_IZZ]:
            m.bodies.data[o + f] = Scalar[X](self.inertia[i] * s)
            i += 1
        for k in range(2):
            m.body_invweight0.data[self.b * 2 + k] = Scalar[X](self.weight[k] / s)


def _case[
    MODEL: ModelDefLike, NMV: Int, NHF: Int, NMT: Int, PARTS: Bool,
    SCENE: Bool = False,  # a scene with boxes, from its own pose
    HELD: Bool = False,  # and that is the G1 with its crate
    MASS: Bool = False,  # of its own mass in each world
](
    ctx: DeviceContext[], name: String, root_z: Float64, amp: Float64,
    damping: Float64,  # on every third joint; -1: the model's own
    against: Float64,  # the torque that holds a joint past its limit
    # what a scene must have met, as `EulerVJP.met` counts it
    boxes: List[Int] = [],
) raises -> List[Float64]:
    """Returns the device's cotangents of the first state."""
    comptime MD = ModelDims[
        MODEL, nmesh_verts=NMV, nhfield_data=NHF, nmesh_tri=NMT
    ]
    comptime NV = MD.NV
    comptime NQ = MD.NQ
    comptime CONE = MODEL.CONE_TYPE == ConeType.ELLIPTIC
    var mf = Model[DT, MD]()
    MODEL.init_fields[DT](ctx, mf)
    var mh = Model[HT, MD]()
    MODEL.init_fields[HT](ctx, mh)
    if damping >= 0:
        for j in range(MD.NJOINT):
            var o = j * MODEL_JOINT_SIZE + JOINT_IDX_DAMPING
            var x = damping if j % 3 == 1 else 0.0
            mf.joints.data[o] = Scalar[DT](x)
            mh.joints.data[o] = H(x)
        mf.joints.upload(ctx)

    # ── the tape, by the device's own steps ─────────────────────────────────
    var g = Data[DT, MD, B]()
    var m32 = Model[DT, MD]()  # `HELD`: the host's in float32
    MODEL.init_fields[DT](ctx, m32)
    var crate = Crate(mh, MD.NBODY - 1)
    comptime if MASS:
        # an armature on the crate's own joint, which is not mass: not scaled
        comptime CRATE = (MD.NJOINT - 1) * MODEL_JOINT_SIZE + JOINT_IDX_ARMATURE
        mf.joints.data[CRATE] = 0.3
        m32.joints.data[CRATE] = 0.3
        mh.joints.data[CRATE] = 0.3
        mf.joints.upload(ctx)
        lane_mass_reset(g, mf)
        for w in range(B):
            set_lane_mass_scale(g, mf, w, MD.NBODY - 1, _mass(w))
    var free_root = Int(mf.joints.data[JOINT_IDX_TYPE]) == JNT_FREE
    comptime if SCENE:
        free_root = False
        var sf = SpecFields[DT, MD]()
        MODEL.init_spec_fields[DT](ctx, sf)
        comptime if HELD:
            var q0 = held_crate()
            for i in range(NQ):
                sf.qpos0.data[i] = Scalar[DT](q0[i])
        for w in range(B):
            for i in range(NQ):
                g.qpos.data[w * NQ + i] = sf.qpos0.data[i]
            for i in range(NV):
                g.qvel.data[w * NV + i] = Scalar[DT](
                    0.3 * _noise(1000 + 50 * w + i)
                )
    for w in range(0 if SCENE else B):
        var up = root_z if w < 2 else root_z + 3
        for j in range(MD.NJOINT):
            var jo = j * MODEL_JOINT_SIZE
            var t = Int(mf.joints.data[jo + JOINT_IDX_TYPE])
            var o = w * NQ + Int(mf.joints.data[jo + JOINT_IDX_QPOS_ADR])
            if t == JNT_FREE:
                var x = 0.04 * Float64(w)
                var y = -0.03 * Float64(w)
                var n = sqrt(1.0 + x * x + y * y)
                g.qpos.data[o + 2] = Scalar[DT](up)
                g.qpos.data[o + 3] = Scalar[DT](1.0 / n)
                g.qpos.data[o + 4] = Scalar[DT](x / n)
                g.qpos.data[o + 5] = Scalar[DT](y / n)
                continue
            if not free_root and j < 3:
                g.qpos.data[o] = Scalar[DT](up) if j == 1 else 0
                continue
            var lo = Float64(mf.joints.data[jo + JOINT_IDX_RANGE_MIN])
            var hi = Float64(mf.joints.data[jo + JOINT_IDX_RANGE_MAX])
            var q = (amp if w < 2 else 3 * amp) * _noise(100 * w + j)
            if lo >= -1e9 and hi <= 1e9:
                q = max(min(q, hi - 0.02), lo + 0.02)
                if (j + w) % 7 == 3:
                    q = hi + 0.01
            g.qpos.data[o] = Scalar[DT](q)
        for i in range(NV):
            g.qvel.data[w * NV + i] = Scalar[DT](0.5 * _noise(1000 + 50 * w + i))
    g.upload_all(ctx)
    var tape = EulerTape[DT, MD, B, STEPS](ctx)
    var stepper = EulerIntegrator[
        DT, MD, MODEL.CONE_TYPE, B, "newton", True, True,
        MAX_CONDIM=MODEL.MAX_CONDIM, LANE_DR=False, LANE_MASS=MASS,
    ]()
    stepper.prepare_gpu(ctx)
    comptime FIRST = -(3 if HELD else WARM) if SCENE else 0
    for k in range(FIRST, STEPS):
        for i in range(B * NV):
            g.qfrc.data[i] = Scalar[DT](
                0 if i % NV < 6 and free_root else (
                    0.3 if SCENE else 2.0
                ) * _noise(2000 + 1000 * (k - FIRST) + i)
            )
        for w in range(0 if SCENE else B):
            for j in range(MD.NJOINT):
                if j >= 3 and (j + w) % 7 == 3:
                    var dof = Int(
                        mf.joints.data[j * MODEL_JOINT_SIZE + JOINT_IDX_DOF_ADR]
                    )
                    g.qfrc.data[w * NV + dof] = Scalar[DT](against)
        comptime if HELD:
            for w in range(B):  # the root is not pushed, the arms press
                for i in range(NV):
                    if i < 6 or i >= 35:
                        g.qfrc.data[w * NV + i] = 0
                g.qfrc.data[w * NV + 22] = Scalar[DT](-10 - 8 * w)
                g.qfrc.data[w * NV + 29] = Scalar[DT](10 + 8 * w)
        g.qfrc.upload(ctx)
        if k >= 0:
            tape.before(k, g, ctx)
        stepper.step["gpu"](g, mf, ctx)
        if k >= 0:
            tape.after(k, g, ctx)
    tape.qpos.download(ctx)
    tape.qvel.download(ctx)
    tape.qfrc.download(ctx)
    tape.qacc.download(ctx)

    # ── backward ────────────────────────────────────────────────────────────
    var dev = EulerVJPWarp[DT, MD, B, False, SCENE, CONE, MASS](ctx)
    for i in range(B * NV):
        dev.g_q.data.append(0)
        dev.g_v.data.append(0)
        dev.g_tau.data.append(0)
    var chain_q = List[List[H]]()
    var chain_v = List[List[H]]()
    for w in range(B):
        var a = List[H]()
        var b = List[H]()
        for i in range(NV):
            dev.g_q.data[w * NV + i] = Scalar[DT](_noise(5000 + w * NV + i))
            dev.g_v.data[w * NV + i] = Scalar[DT](
                0.1 * _noise(6000 + w * NV + i)
            )
            a.append(H(dev.g_q.data[w * NV + i]))
            b.append(H(dev.g_v.data[w * NV + i]))
        chain_q.append(a^)
        chain_v.append(b^)
    dev.g_q.upload(ctx)
    dev.g_v.upload(ctx)

    var d = Data[HT, MD, 1]()
    var back = EulerVJP[HT, MD](d.dims)
    var d32 = Data[DT, MD, 1]()  # `HELD`: the host in float32
    var back32 = EulerVJP[DT, MD](d32.dims)
    var e_float32 = Float64(0)
    var e_step = Float64(0)
    var e_window = Float64(0)
    var cosine = Float64(1)
    var residual = Float64(0)
    var contacts = 0
    var pairs = 0
    var limits = 0
    var slips = 0
    var sticks = 0
    var on = List[Int](length=len(back.met), fill=0)
    var corners = 0  # the most records two bodies had
    for k in range(STEPS - 1, -1, -1):
        dev.vjp(tape, k, g, mf, ctx)
        _ = dev.check(ctx)
        comptime if SCENE:
            # `vjp` left the pair list's contacts at this state, and its poses
            var listed = Records(g, ctx)
            detect_contacts_auto["gpu", DT, BATCH=B](g, mf, Optional(ctx))
            corners = max(
                corners, _same_records(name, listed, Records(g, ctx))
            )
        var was_q = dev.g_q.data.copy()
        var was_v = dev.g_v.data.copy()
        dev.g_q.download(ctx)
        dev.g_v.download(ctx)
        dev.g_tau.download(ctx)
        for w in range(B):
            comptime if MASS:
                crate.weighs(mh, _mass(w))
                crate.weighs(m32, _mass(w))
            var acc = List[H]()
            var in_q = List[H]()
            var in_v = List[H]()
            var out = List[H]()
            for i in range(NV):
                acc.append(H(tape.qacc.data[(k * B + w) * NV + i]))
                in_q.append(H(was_q[w * NV + i]))
                in_v.append(H(was_v[w * NV + i]))
            # three answers, each over its own largest number
            for leg in range(2):
                for i in range(NQ):
                    d.qpos.data[i] = H(tape.qpos.data[(k * B + w) * NQ + i])
                for i in range(NV):
                    d.qvel.data[i] = H(tape.qvel.data[(k * B + w) * NV + i])
                    d.qfrc.data[i] = H(tape.qfrc.data[(k * B + w) * NV + i])
                if leg == 0:
                    back.vjp(d, mh, acc, in_q, in_v, tolerance=1e-2)
                    for i in range(len(on)):
                        on[i] += back.met[i]
                else:
                    back.vjp(d, mh, acc, chain_q[w], chain_v[w], tolerance=1e-2)
                var far = Float64(0)
                for what in range(3):
                    out.clear()
                    var r: List[H]
                    if what == 0:
                        r = back.g_q.copy()
                    elif what == 1:
                        r = back.g_v.copy()
                    else:
                        r = back.g_tau.copy()
                    for i in range(w * NV, (w + 1) * NV):
                        out.append(
                            H(
                                dev.g_q.data[i] if what
                                == 0 else (
                                    dev.g_v.data[i] if what
                                    == 1 else dev.g_tau.data[i]
                                )
                            )
                        )
                    far = max(far, _off(out, r))
                    cosine = min(cosine, _cosine(out, r))
                if leg == 0:
                    e_step = max(e_step, far)
                    comptime if HELD:
                        var acc32 = List[Scalar[DT]]()
                        var in_q32 = List[Scalar[DT]]()
                        var in_v32 = List[Scalar[DT]]()
                        for i in range(NQ):
                            d32.qpos.data[i] = tape.qpos.data[(k * B + w) * NQ + i]
                        for i in range(NV):
                            var o = (k * B + w) * NV + i
                            d32.qvel.data[i] = tape.qvel.data[o]
                            d32.qfrc.data[i] = tape.qfrc.data[o]
                            acc32.append(tape.qacc.data[o])
                            in_q32.append(was_q[w * NV + i])
                            in_v32.append(was_v[w * NV + i])
                        back32.vjp(d32, m32, acc32, in_q32, in_v32, tolerance=1e-2)
                        for what in range(3):
                            var x = List[H]()
                            for i in range(NV):
                                x.append(
                                    H(
                                        back32.g_q[i] if what
                                        == 0 else (
                                            back32.g_v[i] if what
                                            == 1 else back32.g_tau[i]
                                        )
                                    )
                                )
                            e_float32 = max(
                                e_float32,
                                _off(
                                    x,
                                    back.g_q.copy() if what
                                    == 0 else (
                                        back.g_v.copy() if what
                                        == 1 else back.g_tau.copy()
                                    ),
                                ),
                            )
                else:
                    e_window = max(e_window, far)
            chain_q[w] = back.g_q.copy()
            chain_v[w] = back.g_v.copy()
            var two = 0
            for c in back.contacts:
                two += Int(c.a > 0 and c.b > 0)
            var o = w * VJP_STATS
            if (
                Int(dev.stats.data[o + VJP_CONTACTS]) != back.n_contacts
                or Int(dev.stats.data[o + VJP_LIMITS]) != back.n_limits
                or Int(dev.stats.data[o + VJP_PAIRS]) != two
            ):
                raise Error(
                    name + ": world " + String(w) + " step " + String(k)
                    + ": the device has "
                    + String(dev.stats.data[o + VJP_CONTACTS]) + " contacts and "
                    + String(dev.stats.data[o + VJP_LIMITS])
                    + " limits that push, the host "
                    + String(back.n_contacts) + " and " + String(back.n_limits)
                )
            residual = max(
                residual, Float64(dev.stats.data[o + VJP_RESIDUAL])
            )
            contacts += back.n_contacts
            pairs += two
            limits += back.n_limits
            slips += back.n_slips
            for c in back.contacts:
                sticks += Int(c.cone and not c.slips())
    print(
        "  ", name, "nv", NV, ": one step", e_step, " the window", e_window,
        " cosine", cosine, "; pushing:", contacts, "contacts (", pairs,
        "between two bodies)", limits, "limits; residual", residual,
    )
    comptime if CONE:
        print("     on the cone:", sticks, "stick,", slips, "slip")
        if sticks == 0 or slips == 0:
            raise Error(name + ": no contact sticks, or none slips")
    comptime if SCENE:
        for code in boxes:
            if on[code] == 0:
                raise Error(
                    name + ": never met, of a box: feature "
                    + String(code // RULES) + ", rule " + String(code % RULES)
                )
        if corners < 4 or pairs == 0:
            raise Error(name + ": no box stood on the plane by four corners")
        print("     the two collision kernels wrote the same records")
    else:
        if contacts - pairs == 0 or limits == 0 or (PARTS and pairs == 0):
            raise Error(name + ": a kind of row never pushes: not tested")
    var bar_step = BAR_STEP
    var bar_window = BAR_WINDOW
    comptime if HELD:
        print("     the host in float32 is", e_float32, "from itself in float64")
        bar_step = min(BAR_HELD, max(BAR_STEP, 2 * e_float32))
        bar_window = bar_step
        if cosine < 0.9999:
            raise Error(name + ": the device's gradient points elsewhere")
    if not (e_step < bar_step and e_window < bar_window):
        raise Error(name + ": the device's backward pass is not the host's")

    var first = List[Float64]()
    for i in range(B * NV):
        first.append(Float64(dev.g_q.data[i]))

    # ── what `check` must say no to ─────────────────────────────────────────
    comptime if MASS:
        var blind = EulerVJPWarp[DT, MD, B, False, SCENE, CONE](ctx)
        blind.vjp(tape, 0, g, mf, ctx)
        if blind.check(ctx, allowed=1.0) != B:
            raise Error(name + ": a kernel blind to the masses passes `check`")
    for i in range(tape.qacc.n):
        tape.qacc.data[i] *= 1.01
    tape.qacc.upload(ctx)
    dev.vjp(tape, 0, g, mf, ctx)
    var caught = False
    try:
        _ = dev.check(ctx, tolerance=2e-3)
    except:
        caught = True
    if not caught:
        raise Error(name + ": `check` takes accelerations that are 1 % off")
    comptime if SCENE:
        # a box asks for the kernel that is built for it
        var plain = EulerVJPWarp[DT, MD, B, ELLIPTIC=CONE](ctx)
        var refused = False
        try:
            plain.vjp(tape, 0, g, mf, ctx)
        except e:
            refused = "BOXES=True" in String(e)
        if not refused:
            raise Error(
                name + ": the kernel without boxes took a model that has one"
            )
        var other = EulerVJPWarp[DT, MD, B, False, True, not CONE](ctx)
        refused = False
        try:
            other.vjp(tape, 0, g, mf, ctx)
        except e:
            refused = "ELLIPTIC=" in String(e)
        if not refused:
            raise Error(name + ": the other cone's kernel took this model")
    return first^


def main() raises:
    if not newton_warp_live():
        print("SKIP test_adjoint_warp_gpu: the one-warp route is off here (Metal: -D WARP_ON_METAL=1)")
        return
    var ctx = DeviceContext()
    comptime G = UnitreeG1MjlabConfig
    comptime if ONE_CASE < 0 or ONE_CASE == 0:
        _ = _case[HalfCheetahModel, 0, 0, 0, False](
            ctx, "HalfCheetah", -0.15, 0.3, -1.0, 400.0
        )
    comptime if ONE_CASE < 0 or ONE_CASE == 1:
        var a = _case[
            UnitreeG1MjlabModel, G.NMESH_VERTS, G.NHFIELD_DATA, G.NMESH_TRI,
            True,
        ](ctx, "G1", 0.76, 0.3, -1.0, 20.0)
        var b = _case[
            UnitreeG1MjlabModel, G.NMESH_VERTS, G.NHFIELD_DATA, G.NMESH_TRI,
            True,
        ](ctx, "G1, damped joints", 0.76, 0.3, 2.0, 20.0)
        var apart = Float64(0)
        for i in range(len(a)):
            apart = max(apart, abs(a[i] - b[i]))
        print("  the damping moves a cotangent by", apart)
        if apart < 0.01:
            raise Error("the damping does not matter: its terms are not tested")
    comptime if ONE_CASE < 0 or ONE_CASE == 2:
        _ = _case[TableModel, 0, 0, 0, True, True](
            ctx, "table", 0.0, 0.0, -1.0, 0.0,
            boxes=[
                _on(FEATURE_ON_PLANE, RULE_NONE), _on(FEATURE_FACE, RULE_NONE),
                _on(FEATURE_EDGE, RULE_NONE), _on(FEATURE_CORNER, RULE_NONE),
                _on(FEATURE_INSIDE, RULE_NONE), _on(FEATURE_FACE, RULE_END),
                _on(FEATURE_FACE, RULE_CROSS),
                _on(FEATURE_EDGE, RULE_NEAR_EDGE),
                _on(FEATURE_CORNER, RULE_NEAR_CORNER),
            ],
        )
    comptime if ONE_CASE < 0 or ONE_CASE == 3:
        _ = _case[CratesModel, 0, 0, 0, True, True](
            ctx, "crates", 0.0, 0.0, -1.0, 0.0,
            boxes=[
                _on(FEATURE_ON_PLANE, RULE_NONE), _on(FEATURE_FACE, RULE_NONE),
                _on(FEATURE_FACE, RULE_WIDTH),
                _on(FEATURE_EDGE, RULE_NEAR_EDGE),
            ],
        )
    comptime if ONE_CASE < 0 or ONE_CASE == 4:
        _ = _case[TableConeModel, 0, 0, 0, True, True](
            ctx, "table, elliptic", 0.0, 0.0, -1.0, 0.0,
            boxes=[
                _on(FEATURE_ON_PLANE, RULE_NONE), _on(FEATURE_FACE, RULE_NONE),
                _on(FEATURE_EDGE, RULE_NONE), _on(FEATURE_CORNER, RULE_NONE),
                _on(FEATURE_FACE, RULE_END), _on(FEATURE_EDGE, RULE_NEAR_EDGE),
            ],
        )
    comptime if ONE_CASE < 0 or ONE_CASE == 5:
        _ = _case[CratesConeModel, 0, 0, 0, True, True](
            ctx, "crates, elliptic", 0.0, 0.0, -1.0, 0.0,
            boxes=[
                _on(FEATURE_ON_PLANE, RULE_NONE), _on(FEATURE_FACE, RULE_NONE),
                _on(FEATURE_EDGE, RULE_NEAR_EDGE),
            ],
        )
    comptime if ONE_CASE < 0 or ONE_CASE == 6:
        _ = _case[UnitreeG1MjlabBoxModel, 0, 0, 0, True, True, True](
            ctx, "G1 and its crate", 0.0, 0.0, -1.0, 0.0,
            boxes=[_on(FEATURE_FACE, RULE_END)],
        )
    comptime if ONE_CASE < 0 or ONE_CASE == 7:
        _ = _case[UnitreeG1MjlabBoxModel, 0, 0, 0, True, True, True, True](
            ctx, "G1, a crate of its own mass", 0.0, 0.0, -1.0, 0.0,
            boxes=[_on(FEATURE_FACE, RULE_END)],
        )
    print("test_adjoint_warp_gpu: ALL PASS")
