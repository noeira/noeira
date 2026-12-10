"""Pose transmissions on the device: spatial tendons, sites, tendon springs.

    pixi run -e apple mojo run -I . tests/physics3d/test_pose_transmission_gpu_vs_cpu.mojo

`apply_actions_kernel_gpu` walks a transmission stored as `(qadr, dadr, coef)`
triples. A `<motor site=>` has none (its moment is `jac^T (R_site gear)`), and
neither has an actuator or a spring on a SPATIAL tendon (a polyline through
sites, possibly wrapping a geom): their length and moment are functions of the
POSE. The CPU serves them in `apply_pose_transmission`; until 29 Nov 2026 the
device did not (AUD-41, `test_site_transmission_gpu_is_unserved`, which this
file replaces). `apply_pose_transmission_gpu` is the device twin.

WHAT IS COMPARED. One fixture, two lanes, one call of each leg:

  * the CPU leg against MuJoCo 4.0.1, per lane, so the reference the device is
    held to is MuJoCo's and not merely ours (`qfrc_actuator + qfrc_passive`,
    gravity off);
  * the device leg against the CPU leg, per lane, on the generalized force,
    on the actuator damping diagonal and on the activation after the call.

⚠ THE TWO LANES ARE AT DIFFERENT POSES, VELOCITIES, CONTROLS AND ACTIVATIONS.
A kernel that computed lane 0 for both would pass a one-lane gate and a gate
whose lanes agree; that shape of defect lived three months in this tree (the
device touch sensor, the per-lane terrain). The lanes' own difference is
asserted.

⚠ EVERY KIND OF TERM MUST CARRY FORCE, or its pass could be missing:

  * `thr`, a site motor with an off-axis, off-centre six-vector gear: the only
    thing that reaches the free joint's three linear dofs along the thrust;
  * `mel`, a plain joint motor — THE CONTROL: it is served by the triple walk
    on both legs, so a device leg that did not launch at all fails on it;
  * `pt`, a position servo (kp, kv, gear 1.7) on spatial tendon `pull`, which
    runs STRAIGHT in lane 0 and WRAPS a sphere in lane 1 (MuJoCo reports two
    and four wrap points; asserted), so both branches of the routing run. Its
    `forcerange` CLAMPS it in lane 0 and not in lane 1 (-9.0 against -3.96 in
    MuJoCo), so the rule that takes a saturated servo out of the damping
    diagonal runs both ways;
  * `gt`, a `<general>` with a filter activation on spatial tendon `spring`:
    the activation is the gain's input and advances inside the pose pass;
  * `ps`, a position SERVO on a site. MuJoCo defines a site transmission's
    length as 0, so its `biasprm[1]` multiplies nothing and only `kp * ctrl`
    and the velocity term act. Without it the first mutation run of this
    file let a site length of 0.3 through: a `<motor site=>` has no bias to
    multiply it;
  * `spring`'s own stiffness and damping (`qfrc_passive`).

A second pair of legs runs with NORMALIZED actions (the env's
`NORMALIZED_ACTIONS`: [-1, 1] mapped onto `ctrlrange`), where `pt`'s control
is not the number it is handed.

MUTATIONS OF THE DEVICE PASS, each built once against this file (29 Nov
2026) and each RED: the site pass skipped; the tendon-actuator pass skipped;
the spring pass skipped; the tendon damper dropped; a tendon actuator's gear
dropped; a saturated servo left in the damping diagonal; the activation not
advanced; the activation not fed to the gain; the damping diagonal not
written; the normalised map not applied; lane 0's body quaternion read for
every lane; a site given a length. And one of the SHARED site moment, which
moves the CPU leg and is caught against MuJoCo: its torque half dropped.

A model that has such a transmission and does not declare
`pose_transmissions=True` is refused at build, by name
(`test_a_model_must_declare_its_pose_transmissions`): without the flag the
batched env does not launch the pass, and the actuator would be silent.
"""

from std.math import abs, sqrt
from std.python import Python, PythonObject
from std.testing import assert_true, TestSuite
from max.gpu.host import DeviceContext

from noeira.nn.core.tensor import TensorImpl
from noeira.physics3d.parser import parse_xml, ModelDefFromXML
from noeira.physics3d.types import ConeType
from noeira.physics3d.gpu.constants import (
    MODEL_ACTUATOR_SIZE,
    MODEL_ACT_TENDON_SIZE,
    METADATA_SIZE,
    JLIM_SIZE,
)
from noeira.physics3d.fields import Data, Model, SpecFields
from noeira.physics3d.model.model_dims import ModelDims
from noeira.physics3d.fields.dynamics_scratch import DynamicsScratch
from noeira.physics3d.dynamics.pose_transmission import (
    apply_pose_transmission,
    apply_pose_transmission_gpu,
)

# float32: Metal has no `double`. The exact CPU-vs-MuJoCo gates of these
# transmissions are `test_site_transmission_vs_mujoco` and
# `test_spatial_tendon_transmission_vs_mujoco`, at float64.
comptime DTYPE = DType.float32

comptime XML = """
<mujoco model="pose transmission gpu">
  <option timestep="0.002" gravity="0 0 0"/>
  <worldbody>
    <body name="drone" pos="0 0 1">
      <freejoint name="root"/>
      <geom name="gb" type="box" size="0.1 0.1 0.02" density="500"/>
      <geom name="wrap" type="sphere" pos="0.1 0 0.04" size="0.03"
            contype="0" conaffinity="0"/>
      <site name="thrust" pos="0.08 0.06 0.01" euler="0 12 25" size="0.01"/>
      <site name="a0" pos="-0.05 0.02 0.03" size="0.005"/>
      <body name="arm" pos="0.1 0 0">
        <joint name="el" type="hinge" axis="0 1 0"/>
        <geom name="ga" type="capsule" fromto="0 0 0 0.15 0 0" size="0.02"/>
        <!-- OFF the wrist's axis (x = 0.15, y = 0 in this frame): on it,
             `spring` would keep one length whatever the wrist does and
             carry no force at all. -->
        <site name="a1" pos="0.11 0.02 0.03" size="0.005"/>
        <body name="fore" pos="0.15 0 0">
          <joint name="wr" type="hinge" axis="0 0 1"/>
          <geom name="gf" type="capsule" fromto="0 0 0 0.1 0 0" size="0.015"/>
          <site name="a2" pos="0.1 0.01 0.02" size="0.005"/>
        </body>
      </body>
    </body>
  </worldbody>
  <tendon>
    <spatial name="pull">
      <site site="a0"/>
      <geom geom="wrap"/>
      <site site="a1"/>
    </spatial>
    <spatial name="spring" stiffness="40" damping="1.5" springlength="0.05">
      <site site="a1"/>
      <site site="a2"/>
    </spatial>
  </tendon>
  <actuator>
    <motor name="thr" site="thrust" gear="0 0 1 0 0 -0.0201"/>
    <motor name="mel" joint="el" gear="2"/>
    <position name="pt" tendon="pull" kp="50" kv="2" gear="1.7"
              ctrlrange="0 0.5" forcerange="-9 9"/>
    <general name="gt" tendon="spring" dyntype="filter" dynprm="0.04"
             gear="0.6" gainprm="30" biastype="affine" biasprm="0 -30 -1"
             ctrlrange="-1 1"/>
    <position name="ps" site="a2" kp="3" kv="0.4" gear="0 1 0 0.02 0 0"/>
  </actuator>
</mujoco>
"""

comptime p = parse_xml(XML)

comptime PM = ModelDefFromXML[
    xml=XML, nbody=p.NBODY, njoint=p.NJOINT, nq=p.NQ, nv=p.NV,
    ngeom=p.NGEOM, nact=p.NACT, ntex=p.NTEX, nmat=p.NMAT, nlight=p.NLIGHT,
    ncam=p.NCAM, nsite=p.NSITE, max_tendon=p.NTENDON,
    cone_type=ConeType.PYRAMIDAL, max_contacts=8, max_condim=p.MAX_CONDIM,
    nexclude=p.NEXCLUDE, npair=p.NPAIR, obs_dim_override=1, obs_qpos_skip=0,
    timestep=p.TIMESTEP, na=1, pose_transmissions=True,
]
comptime MD = ModelDims[PM]

# The same file WITHOUT the flag: must refuse to build.
comptime PM_UNDECLARED = ModelDefFromXML[
    xml=XML, nbody=p.NBODY, njoint=p.NJOINT, nq=p.NQ, nv=p.NV,
    ngeom=p.NGEOM, nact=p.NACT, ntex=p.NTEX, nmat=p.NMAT, nlight=p.NLIGHT,
    ncam=p.NCAM, nsite=p.NSITE, max_tendon=p.NTENDON,
    cone_type=ConeType.PYRAMIDAL, max_contacts=8, max_condim=p.MAX_CONDIM,
    nexclude=p.NEXCLUDE, npair=p.NPAIR, obs_dim_override=1, obs_qpos_skip=0,
    timestep=p.TIMESTEP, na=1,
]

# No actuator on a tendon or a site at all: only a spatial tendon's SPRING,
# which no check on the actuators can see.
comptime XML_SPRING_ONLY = """
<mujoco model="spatial spring only">
  <option timestep="0.002" gravity="0 0 0"/>
  <worldbody>
    <body name="a" pos="0 0 1">
      <joint name="j0" type="hinge" axis="0 1 0"/>
      <geom name="g0" type="capsule" fromto="0 0 0 0.2 0 0" size="0.02"/>
      <site name="s0" pos="0.05 0 0.03" size="0.005"/>
      <body name="b" pos="0.2 0 0">
        <joint name="j1" type="hinge" axis="0 1 0"/>
        <geom name="g1" type="capsule" fromto="0 0 0 0.2 0 0" size="0.02"/>
        <site name="s1" pos="0.1 0 0.03" size="0.005"/>
      </body>
    </body>
  </worldbody>
  <tendon>
    <spatial name="k" stiffness="20" springlength="0.1">
      <site site="s0"/>
      <site site="s1"/>
    </spatial>
  </tendon>
  <actuator>
    <motor name="m0" joint="j0"/>
  </actuator>
</mujoco>
"""

comptime ps_ = parse_xml(XML_SPRING_ONLY)

comptime PM_SPRING_UNDECLARED = ModelDefFromXML[
    xml=XML_SPRING_ONLY, nbody=ps_.NBODY, njoint=ps_.NJOINT, nq=ps_.NQ,
    nv=ps_.NV, ngeom=ps_.NGEOM, nact=ps_.NACT, ntex=ps_.NTEX, nmat=ps_.NMAT,
    nlight=ps_.NLIGHT, ncam=ps_.NCAM, nsite=ps_.NSITE,
    max_tendon=ps_.NTENDON, cone_type=ConeType.PYRAMIDAL, max_contacts=8,
    max_condim=ps_.MAX_CONDIM, nexclude=ps_.NEXCLUDE, npair=ps_.NPAIR,
    obs_dim_override=1, obs_qpos_skip=0, timestep=ps_.TIMESTEP,
]

comptime NL = 2
comptime NQ = PM.NQ
comptime NV = PM.NV
comptime NACT = PM.nact
comptime NA_F = PM.NA_F

# dofs 0..5 the free joint, 6 the elbow, 7 the wrist.
comptime DOF_ELBOW = 6


def _qpos(l: Int) -> List[Float64]:
    if l == 0:
        return [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.3, -0.2]
    var n = sqrt(0.9 * 0.9 + 0.1 * 0.1 + 0.3 * 0.3 + 0.2 * 0.2)
    return [0.2, -0.1, 1.1, 0.9 / n, 0.1 / n, -0.3 / n, 0.2 / n, -0.4, 0.5]


def _qvel(l: Int) -> List[Float64]:
    if l == 0:
        return [0.1, -0.2, 0.05, 0.3, -0.1, 0.2, 0.8, -0.6]
    return [-0.3, 0.1, 0.2, -0.5, 0.4, 0.1, -1.1, 0.7]


def _ctrl(l: Int) -> List[Float64]:
    if l == 0:
        return [3.4, 0.7, 0.21, 0.5, 0.4]
    return [1.2, -0.4, 0.33, -0.6, -0.3]


def _ctrl_norm(l: Int) -> List[Float64]:
    """The same row read as NORMALISED actions: `thr` and `mel` have no
    ctrlrange and pass through; `pt` maps [-1, 1] onto [0, 0.5], so its
    control is 0.2 and 0.375, not -0.2 and 0.5."""
    if l == 0:
        return [3.4, 0.7, -0.2, 0.5, 0.4]
    return [1.2, -0.4, 0.5, -0.6, -0.3]


def _actions[NORMALIZED: Bool](l: Int) -> List[Float64]:
    comptime if NORMALIZED:
        return _ctrl_norm(l)
    else:
        return _ctrl(l)


def _act0(l: Int) -> Float64:
    return 0.15 if l == 0 else -0.25


@fieldwise_init
struct Leg(Copyable, Movable):
    var qfrc: List[Float64]  # [NL * NV]
    var actdamp: List[Float64]  # [NL * NV]
    var act: List[Float64]  # [NL], the activation AFTER the call


def _cpu[NORMALIZED: Bool = False]() raises -> Leg:
    """`apply_actions` + `apply_pose_transmission`, one lane at a time."""
    var ctx = DeviceContext()
    var out = Leg(List[Float64](), List[Float64](), List[Float64]())
    for l in range(NL):
        var sf = PM.make_spec_fields[DTYPE]()
        var mf = Model[DTYPE, MD]()
        PM.init_fields[DTYPE](ctx, mf)
        var d = Data[DTYPE, MD, 1]()
        PM.reset_data(sf, d)
        var q = _qpos(l)
        var v = _qvel(l)
        for i in range(NQ):
            d.qpos.data[i] = Scalar[DTYPE](q[i])
        for i in range(NV):
            d.qvel.data[i] = Scalar[DTYPE](v[i])
        var sc = DynamicsScratch[DTYPE, MD, 1]()
        var actions = _actions[NORMALIZED](l)
        var act = List[Scalar[DTYPE]]()
        act.append(Scalar[DTYPE](_act0(l)))
        PM.apply_actions[DTYPE, NORMALIZED=NORMALIZED](sf, d, actions, act)
        apply_pose_transmission[DTYPE, NORMALIZED=NORMALIZED](
            sf, mf, d, sc, actions, act, PM.TIMESTEP
        )
        for i in range(NV):
            out.qfrc.append(Float64(d.qfrc.data[i]))
            out.actdamp.append(Float64(d.dof_actdamp.data[i]))
        out.act.append(Float64(act[0]))
    return out^


def _gpu[NORMALIZED: Bool = False]() raises -> Leg:
    """`apply_actions_kernel_gpu` then `apply_pose_transmission_gpu`, both
    lanes in one launch each."""
    var ctx = DeviceContext()
    var mf = Model[DTYPE, MD]()
    PM.init_fields[DTYPE](ctx, mf)
    var sfg = SpecFields[DTYPE, MD]()
    PM.init_spec_fields[DTYPE](ctx, sfg)

    var dg = Data[DTYPE, MD, NL]()
    var t_ctrl = TensorImpl[DTYPE].make["cpu"](NL * NACT)
    var t_act = TensorImpl[DTYPE].make["cpu"](NL * NA_F)
    for l in range(NL):
        var q = _qpos(l)
        var v = _qvel(l)
        var c = _actions[NORMALIZED](l)
        for i in range(NQ):
            dg.qpos.data[l * NQ + i] = Scalar[DTYPE](q[i])
        for i in range(NV):
            dg.qvel.data[l * NV + i] = Scalar[DTYPE](v[i])
        for i in range(NACT):
            t_ctrl.data[l * NACT + i] = Scalar[DTYPE](c[i])
        t_act.data[l * NA_F] = Scalar[DTYPE](_act0(l))
    dg.upload_all(ctx)
    t_ctrl.upload(ctx)
    t_act.upload(ctx)
    var scg = DynamicsScratch[DTYPE, MD, NL]()
    scg.upload_all(ctx)

    PM.apply_actions_kernel_gpu[DTYPE, NL, NACT, NORMALIZED=NORMALIZED](
        ctx,
        dg.qfrc.tt["gpu", NL, NV](),
        t_ctrl.tt["gpu", NL, NACT](),
        dg.qpos.tt["gpu", NL, NQ](),
        dg.qvel.tt["gpu", NL, NV](),
        t_act.tt["gpu", NL, NA_F](),
        sfg.actuators.tt["gpu", PM.NACT_F * MODEL_ACTUATOR_SIZE](),
        sfg.act_tendons.tt["gpu", PM.NTEN_F * MODEL_ACT_TENDON_SIZE](),
        sfg.joint_limits.tt["gpu", PM.NJOINT * JLIM_SIZE](),
        dg.dof_actdamp.tt["gpu", NL, NV](),
        dg.actdamp_act.tt["gpu", NL, PM.NACT_F](),
        dg.meta.tt["gpu", NL, METADATA_SIZE](),
    )
    apply_pose_transmission_gpu[
        DTYPE, MD, NL, NACT, PM.nact, PM.NACT_F, PM.NTEN_F, NA_F,
        NORMALIZED=NORMALIZED,
    ](
        ctx, dg, mf, scg,
        t_ctrl.tt["gpu", NL, NACT](),
        t_act.tt["gpu", NL, NA_F](),
        sfg.actuators.tt["gpu", PM.NACT_F * MODEL_ACTUATOR_SIZE](),
        sfg.act_tendons.tt["gpu", PM.NTEN_F * MODEL_ACT_TENDON_SIZE](),
        PM.TIMESTEP,
    )
    ctx.synchronize()
    dg.qfrc.download(ctx)
    dg.dof_actdamp.download(ctx)
    t_act.download(ctx)

    var out = Leg(List[Float64](), List[Float64](), List[Float64]())
    for i in range(NL * NV):
        out.qfrc.append(Float64(dg.qfrc.data[i]))
        out.actdamp.append(Float64(dg.dof_actdamp.data[i]))
    for l in range(NL):
        out.act.append(Float64(t_act.data[l * NA_F]))
    return out^


@fieldwise_init
struct MjLeg(Copyable, Movable):
    var qfrc: List[Float64]  # [NL * NV], qfrc_actuator + qfrc_passive
    var wrapnum: List[Int]  # [NL], tendon `pull`


def _mj() raises -> MjLeg:
    var mujoco = Python.import_module("mujoco")
    var m = mujoco.MjModel.from_xml_string(PythonObject(String(XML)))
    var out = MjLeg(List[Float64](), List[Int]())
    for l in range(NL):
        var dat = mujoco.MjData(m)
        var q = _qpos(l)
        var v = _qvel(l)
        var c = _ctrl(l)
        for i in range(NQ):
            dat.qpos[i] = q[i]
        for i in range(NV):
            dat.qvel[i] = v[i]
        for i in range(NACT):
            dat.ctrl[i] = c[i]
        dat.act[0] = _act0(l)
        mujoco.mj_forward(m, dat)
        for i in range(NV):
            out.qfrc.append(
                Float64(py=dat.qfrc_actuator[i])
                + Float64(py=dat.qfrc_passive[i])
            )
        out.wrapnum.append(Int(py=dat.ten_wrapnum[0]))
    return out^


def test_a_model_must_declare_its_pose_transmissions() raises:
    """⚠ THE GUARD. The batched env launches the pose pass on the model's
    comptime `POSE_TRN`; a model that has a pose transmission and did not
    declare it would be stepped without the pass, its actuator at zero force.
    `init_fields` refuses it by name instead — and builds the declared one,
    or this would pass on a builder that refused everything.
    """
    print("=== an undeclared pose transmission refuses to build ===")
    var ctx = DeviceContext()
    var msg = String("")
    try:
        var mf_u = Model[DTYPE, ModelDims[PM_UNDECLARED]]()
        PM_UNDECLARED.init_fields[DTYPE](ctx, mf_u)
    except e:
        msg = String(e)
    print("  actuator on a site / spatial tendon:", msg)
    assert_true(
        msg.find("pose_transmissions=True") >= 0,
        "a model with a site actuator and no `pose_transmissions=True` must"
        " refuse to build and name the flag; it said: \"" + msg + "\"",
    )
    var msg2 = String("")
    try:
        var mf_s = Model[DTYPE, ModelDims[PM_SPRING_UNDECLARED]]()
        PM_SPRING_UNDECLARED.init_fields[DTYPE](ctx, mf_s)
    except e:
        msg2 = String(e)
    print("  spatial tendon with a spring:", msg2)
    assert_true(
        msg2.find("pose_transmissions=True") >= 0
        and msg2.find("spring") >= 0,
        "a model whose spatial tendon has a spring and no"
        " `pose_transmissions=True` must refuse to build and name the flag;"
        " it said: \"" + msg2 + "\"",
    )
    # The other arm: the declared model builds.
    var mf_ok = Model[DTYPE, MD]()
    PM.init_fields[DTYPE](ctx, mf_ok)
    print("  PASS")


def test_the_cpu_leg_is_mujocos() raises:
    """The reference the device is held to, against MuJoCo, per lane."""
    print("=== the CPU leg against MuJoCo, two lanes ===")
    var mujoco = Python.import_module("mujoco")
    print("  mujoco", String(mujoco.__version__))
    var ours = _cpu()
    var theirs = _mj()
    var worst = 0.0
    var moving = 0
    for i in range(NL * NV):
        var scale = abs(theirs.qfrc[i])
        if scale < 1.0:
            scale = 1.0
        var rel = abs(ours.qfrc[i] - theirs.qfrc[i]) / scale
        if rel > worst:
            worst = rel
        if abs(theirs.qfrc[i]) > 1e-3:
            moving += 1
        print("  lane", i // NV, " dof", i % NV, " ours", ours.qfrc[i],
              " MuJoCo", theirs.qfrc[i])
    print("  worst relative |d| =", worst, "  entries MuJoCo drives:", moving,
          " wrap points of `pull`:", theirs.wrapnum[0], theirs.wrapnum[1])
    assert_true(
        theirs.wrapnum[0] == 2 and theirs.wrapnum[1] == 4,
        "tendon `pull` must run straight in lane 0 and WRAP its sphere in"
        " lane 1 (MuJoCo reports " + String(theirs.wrapnum[0]) + " and "
        + String(theirs.wrapnum[1]) + " wrap points; 2 is straight, 4 is"
        " wrapped), or one branch of the routing is not reached on either"
        " leg",
    )
    assert_true(
        moving >= 14,
        "MuJoCo drives only " + String(moving) + " of " + String(NL * NV)
        + " entries; the fixture has gone quiet",
    )
    assert_true(
        worst <= 2e-5,
        "the float32 CPU leg is " + String(worst) + " (relative) from"
        " MuJoCo's qfrc_actuator + qfrc_passive",
    )
    print("  PASS")


def test_the_device_leg_follows_the_cpu_leg() raises:
    """Force, damping diagonal and activation, per lane."""
    print("=== the device leg against the CPU leg, two lanes ===")
    var cpu = _cpu()
    var gpu = _gpu()

    var worst_f = 0.0
    var worst_d = 0.0
    var lanes_f = 0.0
    var big_d = 0.0
    for i in range(NL * NV):
        var scale = abs(cpu.qfrc[i])
        if scale < 1.0:
            scale = 1.0
        var e = abs(cpu.qfrc[i] - gpu.qfrc[i]) / scale
        if e > worst_f:
            worst_f = e
        var sd = abs(cpu.actdamp[i])
        if sd > big_d:
            big_d = sd
        if sd < 1.0:
            sd = 1.0
        var ed = abs(cpu.actdamp[i] - gpu.actdamp[i]) / sd
        if ed > worst_d:
            worst_d = ed
        print("  lane", i // NV, " dof", i % NV, " qfrc gpu", gpu.qfrc[i],
              " cpu", cpu.qfrc[i], "  actdamp gpu", gpu.actdamp[i], " cpu",
              cpu.actdamp[i])
    for k in range(NV):
        var e = abs(cpu.qfrc[k] - cpu.qfrc[NV + k])
        if e > lanes_f:
            lanes_f = e
    var worst_a = 0.0
    var moved_a = 0.0
    for l in range(NL):
        print("  lane", l, " activation after: gpu", gpu.act[l], " cpu",
              cpu.act[l], " (before", _act0(l), ")")
        var e = abs(cpu.act[l] - gpu.act[l])
        if e > worst_a:
            worst_a = e
        var mv = abs(cpu.act[l] - _act0(l))
        if l == 0 or mv < moved_a:
            moved_a = mv
    print("  worst relative |d qfrc| =", worst_f, "  |d actdamp| =", worst_d,
          "  |d act| =", worst_a)
    print("  lane 0 vs lane 1 on the CPU, |d qfrc| =", lanes_f,
          "  largest damping entry", big_d,
          "  least activation move", moved_a)

    # ── the control arm: the kernel pair launched ────────────────────────
    for l in range(NL):
        var c = _ctrl(l)
        # `mel` alone drives nothing else on the elbow... but the tendons do,
        # so the control is on the CPU leg agreeing there, with a force that
        # is not zero.
        assert_true(
            abs(cpu.qfrc[l * NV + DOF_ELBOW]) > 0.1,
            "lane " + String(l) + ": the elbow carries no force on the CPU"
            " leg (" + String(cpu.qfrc[l * NV + DOF_ELBOW]) + ", control "
            + String(c[1]) + ")",
        )
    # ── non-vacuity ──────────────────────────────────────────────────────
    assert_true(
        lanes_f > 0.5,
        "the two lanes carry the same force on the CPU leg (|d| "
        + String(lanes_f) + "); a device leg that computed lane 0 twice"
        " would pass",
    )
    assert_true(
        big_d > 1e-3,
        "the damping diagonal is empty on the CPU leg (largest entry "
        + String(big_d) + "): servo `pt` has kv = 2 and must put kv * J^2"
        " there",
    )
    assert_true(
        moved_a > 1e-3,
        "the activation of `gt` did not move on the CPU leg (" + String(
            moved_a
        ) + "); the device's activation step would be compared to nothing",
    )
    # ── the claim ────────────────────────────────────────────────────────
    assert_true(
        worst_f <= 2e-5,
        "the device's generalized force is " + String(worst_f) + " (relative)"
        " from the CPU's. A lane at the other lane's numbers is the kernel"
        " reading one lane; six zeros on the free joint are the site pass"
        " missing.",
    )
    assert_true(
        worst_d <= 2e-5,
        "the device's actuator damping diagonal is " + String(worst_d)
        + " (relative) from the CPU's",
    )
    assert_true(
        worst_a <= 1e-6,
        "the device's activation after the call is " + String(worst_a)
        + " from the CPU's",
    )
    print("  PASS")


def test_the_normalised_map_is_the_same_on_both_legs() raises:
    """`NORMALIZED_ACTIONS`: [-1, 1] onto `ctrlrange`, before the clamp."""
    print("=== normalised actions, device against CPU ===")
    var cpu = _cpu[True]()
    var gpu = _gpu[True]()
    var raw = _cpu[False]()
    var worst = 0.0
    var moved = 0.0
    for i in range(NL * NV):
        var scale = abs(cpu.qfrc[i])
        if scale < 1.0:
            scale = 1.0
        var e = abs(cpu.qfrc[i] - gpu.qfrc[i]) / scale
        if e > worst:
            worst = e
    # Lane 1 only: in lane 0 `pt` is at its forcerange under both readings.
    for k in range(NV):
        var mv = abs(cpu.qfrc[NV + k] - raw.qfrc[NV + k])
        if mv > moved:
            moved = mv
    print("  worst relative |d qfrc| =", worst,
          "  the map moves lane 1's force by", moved)
    assert_true(
        moved > 0.05,
        "reading the row as normalised actions changes lane 1's force by"
        " only " + String(moved) + " on the CPU leg; the map is not reached"
        " and the comparison is the plain one again",
    )
    assert_true(
        worst <= 2e-5,
        "under NORMALIZED actions the device's force is " + String(worst)
        + " (relative) from the CPU's: the two legs map the action"
        " differently",
    )
    print("  PASS")


def main() raises:
    var suite = TestSuite()
    suite.test[test_a_model_must_declare_its_pose_transmissions]()
    suite.test[test_the_cpu_leg_is_mujocos]()
    suite.test[test_the_device_leg_follows_the_cpu_leg]()
    suite.test[test_the_normalised_map_is_the_same_on_both_legs]()
    suite^.run()
