"""The servo damping of a tendon across branches, on the device.

    pixi run -e apple mojo run -I . tests/physics3d/test_cross_branch_damping_gpu_vs_cpu.mojo

Since MuJoCo 4.2 the damping of a servo on a tendon between two branches is outside
the derivative of the implicit integrators (`ACT_IDX_ACROSS`; the CPU against MuJoCo
is `test_cross_branch_damping_vs_mujoco42`). Four places write that derivative's
diagonal, `Data.dof_actdamp`, and two are kernels: the servos of joints and fixed
tendons, summed again when a joint is at its `actuatorfrcrange`, and the servos of
spatial tendons. Here one servo of each kind, across and along a branch, two lanes;
in lane 1 joint `a2` is at its range.

The numbers expected are `kv * coef^2` by hand for the joints and fixed tendons.
"""

from std.math import abs, sqrt
from std.python import Python, PythonObject
from std.testing import assert_true, TestSuite
from max.gpu.host import DeviceContext

from noeira.nn.core.tensor import TensorImpl
from noeira.physics3d.parser import parse_xml, ModelDefFromXML
from noeira.physics3d.types import ConeType
from noeira.physics3d.gpu.constants import (
    MODEL_ACTUATOR_SIZE, ACT_IDX_ACROSS,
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

comptime XML = """<mujoco model="across">
  <compiler angle="radian"/>
  <option timestep="0.002" integrator="implicitfast"/>
  <default><geom contype="0" conaffinity="0"/></default>
  <worldbody>
    <body name="palm" pos="0 0 1">
      <joint name="p" type="hinge" axis="0 0 1"/>
      <geom type="box" size=".05 .04 .02" mass="0.6"/>
      <body name="f1" pos="0.05 0 0">
        <joint name="a1" type="hinge" axis="0 1 0"/>
        <geom type="capsule" fromto="0 0 0 .1 0 0" size=".01" mass="0.08"/>
        <site name="s1" pos=".09 0 .02" size=".004"/>
        <body name="f1b" pos=".1 0 0">
          <joint name="a2" type="hinge" axis="0 1 0" actuatorfrcrange="-3 3"/>
          <geom type="capsule" fromto="0 0 0 .06 0 0" size=".01" mass="0.05"/>
          <site name="s1b" pos=".05 0 .02" size=".004"/>
        </body>
      </body>
      <body name="f2" pos="-0.05 0 0">
        <joint name="b1" type="hinge" axis="0 1 0"/>
        <geom type="capsule" fromto="0 0 0 -.1 0 .01" size=".01" mass="0.08"/>
        <site name="s2" pos="-.09 0 .02" size=".004"/>
      </body>
    </body>
  </worldbody>
  <tendon>
    <fixed name="grip"><joint joint="a1" coef="1"/><joint joint="b1" coef="-0.8"/></fixed>
    <fixed name="along"><joint joint="a1" coef="0.5"/><joint joint="a2" coef="1.5"/></fixed>
    <spatial name="string"><site site="s1"/><site site="s2"/></spatial>
    <spatial name="cord"><site site="s1b"/><site site="s1"/></spatial>
  </tendon>
  <actuator>
    <position name="g" tendon="grip" kp="3" kv="7"/>
    <position name="l" tendon="along" kp="2" kv="0.4"/>
    <position name="j" joint="a2" kp="2" kv="0.3"/>
    <velocity name="s" tendon="string" kv="50"/>
    <velocity name="c" tendon="cord" kv="60"/>
  </actuator>
</mujoco>
"""

comptime p = parse_xml(XML)
comptime PM = ModelDefFromXML[
    xml=XML, nbody=p.NBODY, njoint=p.NJOINT, nq=p.NQ, nv=p.NV,
    ngeom=p.NGEOM, nact=p.NACT, ntex=p.NTEX, nmat=p.NMAT, nlight=p.NLIGHT,
    ncam=p.NCAM, nsite=p.NSITE, max_tendon=p.NTENDON,
    cone_type=ConeType.PYRAMIDAL, max_contacts=8, max_condim=p.MAX_CONDIM,
    nexclude=p.NEXCLUDE, npair=p.NPAIR,
    obs_dim_override=p.NQ + p.NV, obs_qpos_skip=0,
    timestep=p.TIMESTEP, pose_transmissions=True,
]
comptime MD = ModelDims[PM]
comptime NL = 2
comptime NQ = PM.NQ
comptime NV = PM.NV
comptime NACT = PM.nact
comptime NA_F = PM.NA_F


def _qpos() -> List[Float64]:
    return [0.2, 0.3, -0.4, -0.25]


def _qvel() -> List[Float64]:
    return [0.5, 0.2, -0.3, 0.6]


def _ctrl(l: Int) -> List[Float64]:
    # In lane 1 `j` alone asks 2 * (4 + 0.4) of a joint that gives 3.
    if l == 0:
        return [0.4, 0.0, -0.3, 0.1, 0.1]
    return [0.4, 0.0, 4.0, 0.1, 0.1]


def _cpu(pose: Bool, in_chain: Bool = False) raises -> List[Float64]:
    var ctx = DeviceContext()
    var out = List[Float64]()
    for l in range(NL):
        var sf = PM.make_spec_fields[DTYPE]()
        if in_chain:
            for a in range(NACT):
                sf.actuators.data[a * MODEL_ACTUATOR_SIZE + ACT_IDX_ACROSS] = 0.0
        var mf = Model[DTYPE, MD]()
        PM.init_fields[DTYPE](ctx, mf)
        var d = Data[DTYPE, MD, 1]()
        PM.reset_data(sf, d)
        var q = _qpos()
        var v = _qvel()
        for i in range(NQ):
            d.qpos.data[i] = Scalar[DTYPE](q[i])
            d.qvel.data[i] = Scalar[DTYPE](v[i])
        var sc = DynamicsScratch[DTYPE, MD, 1]()
        var act = List[Scalar[DTYPE]](length=1, fill=Scalar[DTYPE](0))
        PM.apply_actions[DTYPE](sf, d, _ctrl(l), act)
        if pose:
            apply_pose_transmission[DTYPE](sf, mf, d, sc, _ctrl(l), act, PM.TIMESTEP)
        for i in range(NV):
            out.append(Float64(d.dof_actdamp.data[i]))
    return out^


def _gpu(pose: Bool) raises -> List[Float64]:
    var ctx = DeviceContext()
    var mf = Model[DTYPE, MD]()
    PM.init_fields[DTYPE](ctx, mf)
    var sfg = SpecFields[DTYPE, MD]()
    PM.init_spec_fields[DTYPE](ctx, sfg)
    var dg = Data[DTYPE, MD, NL]()
    var t_ctrl = TensorImpl[DTYPE].make["cpu"](NL * NACT)
    var t_act = TensorImpl[DTYPE].make["cpu"](NL * NA_F)
    for l in range(NL):
        var q = _qpos()
        var v = _qvel()
        var c = _ctrl(l)
        for i in range(NQ):
            dg.qpos.data[l * NQ + i] = Scalar[DTYPE](q[i])
            dg.qvel.data[l * NV + i] = Scalar[DTYPE](v[i])
        for i in range(NACT):
            t_ctrl.data[l * NACT + i] = Scalar[DTYPE](c[i])
    dg.upload_all(ctx)
    t_ctrl.upload(ctx)
    t_act.upload(ctx)
    var scg = DynamicsScratch[DTYPE, MD, NL]()
    scg.upload_all(ctx)
    PM.apply_actions_kernel_gpu[DTYPE, NL, NACT](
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
    if pose:
        apply_pose_transmission_gpu[
            DTYPE, MD, NL, NACT, PM.nact, PM.NACT_F, PM.NTEN_F, NA_F,
        ](
            ctx, dg, mf, scg,
            t_ctrl.tt["gpu", NL, NACT](),
            t_act.tt["gpu", NL, NA_F](),
            sfg.actuators.tt["gpu", PM.NACT_F * MODEL_ACTUATOR_SIZE](),
            sfg.act_tendons.tt["gpu", PM.NTEN_F * MODEL_ACT_TENDON_SIZE](),
            PM.TIMESTEP,
        )
    ctx.synchronize()
    dg.dof_actdamp.download(ctx)
    var out = List[Float64]()
    for i in range(NL * NV):
        out.append(Float64(dg.dof_actdamp.data[i]))
    return out^


def test_joints_and_fixed_tendons() raises:
    """`p`, `a1`, `a2`, `b1`: the grip's kv = 7 is on neither `a1` nor `b1`. In lane 1
    `a2` is at its range, which drops `j` (a joint's servo) and no tendon's."""
    var g = _gpu(False)
    var c = _cpu(False)
    var want: List[Float64] = [
        0.0, 0.4 * 0.25, 0.4 * 2.25 + 0.3, 0.0,
        0.0, 0.4 * 0.25, 0.4 * 2.25, 0.0,
    ]
    for i in range(NL * NV):
        print("  lane", i // NV, "dof", i % NV, "device", g[i], "CPU", c[i], "expected", want[i])
        assert_true(abs(g[i] - want[i]) < 1e-6, "the device's damping of dof " + String(i % NV))
        assert_true(abs(c[i] - want[i]) < 1e-6, "the CPU's damping of dof " + String(i % NV))


def test_spatial_tendons() raises:
    """The string between the fingers adds nothing, the cord along one does."""
    var g = _gpu(True)
    var c = _cpu(True)
    var before = _cpu(False)
    var old = _cpu(True, True)
    var worst = 0.0
    var cord = 0.0
    var string = 0.0
    for i in range(NL * NV):
        worst = max(worst, abs(g[i] - c[i]))
        cord = max(cord, abs(c[i] - before[i]))
        string = max(string, abs(old[i] - c[i]))
    print("  device - CPU", worst, "| the cord adds", cord, "| with the across servos in", string)
    assert_true(cord > 1e-3, "the servo on the cord adds no damping: nothing is tested")
    assert_true(string > 1e-2, "the fixture cannot tell the two rules apart")
    assert_true(abs(c[3]) == 0.0 and abs(g[3]) == 0.0, "`b1` is only in tendons across branches")
    assert_true(worst < 1e-6, "the device's damping is not the CPU's")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
