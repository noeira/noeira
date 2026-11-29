"""`discrete` on the device: the batched kernels against the CPU path.

    pixi run -e apple mojo run -I . tests/physics3d/test_discrete_gpu_vs_cpu.mojo

`test_discrete_integrator_vs_mujoco.mojo` holds the integrator against MuJoCo
4.0.1 on the CPU in float64. This file holds the DEVICE path against that CPU
path: the same routines, one thread per environment —

    metric_diag_kernel      M += h*D + h^2*K, and the two weight vectors
    metric_shift_kernel     fnet -= h*K*qvel
    the per-env Newton kernel with DISCRETE (the implicit rows, the weights)
    free_body_gyro_kernel   the free bodies' local solve, after the solver

in float32 on both sides, two lanes in different states, so a kernel that read
lane 0 for both is seen.

THE FIXTURE is the contact scene of the MuJoCo gate without its servo: a free
box with spin dropped next to a sprung, damped, limited arm with a
friction-loss wrist, and a free ball hung from the world by a `connect` — so
the equality rows are built on the device in both solver legs, and the free
bodies' local solve has one body it must skip for an equality (the ball) next
to one it takes whenever it is in the air (the box). A fixed tendon with a
spring and a damper ties the arm's two joints, so the tendon's row of the
metric is built on the device too (⚠ its FORCE is not applied on either side:
the actuation routine applies it, and this gate steps the integrator alone —
the row is compared, not the spring). A position servo sits on the same
tendon: its record (`Model.act_efm`) is filled by the comptime model build,
and its row is switched on by hand through `Data.actdamp_act`, on both sides
— a CPU run with the flag off must differ, or the row is not there. ⚠ NO
ACTUATION, ON PURPOSE: the servo sums (`Data.dof_efm_d/k`) are written by the batched
environment's kernel, not by the integrator, so a servo here would compare a
CPU that has them with a device that reads zeros.
`tests/robots/test_so_arm101_discrete_gpu_vs_cpu.mojo` holds the servos.

⚠ THE NEGATIVE CONTROL. The same lanes are stepped on the CPU with the flag
off; `discrete` and Euler must differ by far more than the device does from
the CPU, or the device could be running Euler and pass.

⚠ APPLE RUNS THE PER-ENVIRONMENT NEWTON KERNEL, WHICH IS ALSO WHAT `DISCRETE`
USES ON NVIDIA (the blocked kernel is never taken under the flag). So a green
run here covers the kernel NVIDIA would launch, on another compiler — it is
not an NVIDIA run.
"""

from std.math import abs

from max.gpu.host import DeviceContext

from noeira.nn.constants import DT
from noeira.physics3d.parser import parse_xml, ModelDefFromXML
from noeira.physics3d.fields import Data, Model
from noeira.physics3d.model.model_def import ModelDefLike
from noeira.physics3d.model.model_dims import ModelDims
from noeira.physics3d.gpu.constants import META_IDX_NUM_CONTACTS, METADATA_SIZE
from noeira.physics3d.integrator.euler import EulerIntegrator
from noeira.physics3d.types import ConeType

comptime NL = 2
comptime STEPS = 40

comptime XML_PYR = """<mujoco model="discrete device pyramidal">
  <compiler angle="radian"/>
  <option timestep="0.005" integrator="discrete" cone="pyramidal" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 .1"/>
    <body name="box" pos="0 0 0.12">
      <joint type="free" damping="0.001"/>
      <geom type="box" size=".08 .05 .03" mass="0.6"/>
    </body>
    <body name="arm" pos="0.5 0 0.25">
      <joint name="sh" type="hinge" axis="0 1 0" damping="0.05" stiffness="3" springref="0.2" range="-0.5 1.0" limited="true"/>
      <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.03" mass="0.8"/>
      <body name="tip" pos="0.3 0 0">
        <joint name="wr" type="hinge" axis="0 0 1" frictionloss="0.02"/>
        <geom type="sphere" size="0.035" mass="0.1"/>
      </body>
    </body>
    <body name="ball" pos="0 0.6 0.6">
      <joint type="free" damping="0.001"/>
      <geom type="box" size=".05 .03 .02" mass="0.2" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
  <tendon>
    <fixed name="tie" stiffness="30" damping="0.5" springlength="0.1">
      <joint joint="sh" coef="1"/>
      <joint joint="wr" coef="-0.5"/>
    </fixed>
  </tendon>
  <actuator>
    <position name="pt" tendon="tie" kp="40" kv="1"/>
  </actuator>
  <equality>
    <connect body1="ball" anchor="0.12 0 0"/>
  </equality>
</mujoco>
"""

comptime XML_ELL = """<mujoco model="discrete device elliptic">
  <compiler angle="radian"/>
  <option timestep="0.005" integrator="discrete" cone="elliptic" impratio="10" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 .1"/>
    <body name="box" pos="0 0 0.12">
      <joint type="free" damping="0.001"/>
      <geom type="box" size=".08 .05 .03" mass="0.6"/>
    </body>
    <body name="arm" pos="0.5 0 0.25">
      <joint name="sh" type="hinge" axis="0 1 0" damping="0.05" stiffness="3" springref="0.2" range="-0.5 1.0" limited="true"/>
      <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.03" mass="0.8"/>
      <body name="tip" pos="0.3 0 0">
        <joint name="wr" type="hinge" axis="0 0 1" frictionloss="0.02"/>
        <geom type="sphere" size="0.035" mass="0.1"/>
      </body>
    </body>
    <body name="ball" pos="0 0.6 0.6">
      <joint type="free" damping="0.001"/>
      <geom type="box" size=".05 .03 .02" mass="0.2" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
  <tendon>
    <fixed name="tie" stiffness="30" damping="0.5" springlength="0.1">
      <joint joint="sh" coef="1"/>
      <joint joint="wr" coef="-0.5"/>
    </fixed>
  </tendon>
  <actuator>
    <position name="pt" tendon="tie" kp="40" kv="1"/>
  </actuator>
  <equality>
    <connect body1="ball" anchor="0.12 0 0"/>
  </equality>
</mujoco>
"""

comptime FP_P = parse_xml(XML_PYR)
comptime FP_E = parse_xml(XML_ELL)


comptime MP = ModelDefFromXML[
    xml=XML_PYR,
    nbody=FP_P.NBODY, njoint=FP_P.NJOINT, nq=FP_P.NQ, nv=FP_P.NV,
    ngeom=FP_P.NGEOM, nact=FP_P.NACT, ntex=FP_P.NTEX, nmat=FP_P.NMAT,
    nlight=FP_P.NLIGHT, ncam=FP_P.NCAM, nsite=FP_P.NSITE,
    max_tendon=FP_P.NTENDON,
    max_equality=1, neq=1,
    cone_type=ConeType.PYRAMIDAL,
    max_contacts=16,
    max_condim=FP_P.MAX_CONDIM,
    obs_dim_override=1,
    obs_qpos_skip=0,
    timestep=FP_P.TIMESTEP,
]

comptime ME = ModelDefFromXML[
    xml=XML_ELL,
    nbody=FP_E.NBODY, njoint=FP_E.NJOINT, nq=FP_E.NQ, nv=FP_E.NV,
    ngeom=FP_E.NGEOM, nact=FP_E.NACT, ntex=FP_E.NTEX, nmat=FP_E.NMAT,
    nlight=FP_E.NLIGHT, ncam=FP_E.NCAM, nsite=FP_E.NSITE,
    max_tendon=FP_E.NTENDON,
    max_equality=1, neq=1,
    cone_type=ConeType.ELLIPTIC,
    max_contacts=16,
    max_condim=FP_E.MAX_CONDIM,
    obs_dim_override=1,
    obs_qpos_skip=0,
    timestep=FP_E.TIMESTEP,
]


struct Tally:
    var ok: Int
    var total: Int

    def __init__(out self):
        self.ok = 0
        self.total = 0

    def check(mut self, cond: Bool, msg: String):
        self.total += 1
        if cond:
            self.ok += 1
            print("  ok:", msg)
        else:
            print("  FAIL:", msg)


def run_fixture[FM: ModelDefLike, CONE: Int](
    mut t: Tally, ctx: DeviceContext, label: String
) raises:
    comptime MD = ModelDims[FM]
    comptime NQ = FM.NQ
    comptime NV = FM.NV
    comptime Disc = EulerIntegrator[
        DT, MD, CONE, NL, "newton", MAX_CONDIM=FM.MAX_CONDIM,
        CRBA_TREEWALK=True, DISCRETE=True,
    ]
    comptime Eul = EulerIntegrator[
        DT, MD, CONE, NL, "newton", MAX_CONDIM=FM.MAX_CONDIM,
        CRBA_TREEWALK=True,
    ]
    print("---", label, "---")
    var mf = Model[DT, MD]()
    FM.init_fields[DT](ctx, mf)

    # Two lanes, different states: lane 1 has other spins and joint angles.
    var q0 = List[Scalar[DT]]()
    var v0 = List[Scalar[DT]]()
    for l in range(NL):
        var s = 1.0 if l == 0 else -0.7
        # free box: pos (3), quat wxyz (4); the two hinges; then the ball,
        # at its model pose in both lanes (the connect's anchor is derived
        # there) and thrown differently in each.
        var qs: List[Float64] = [0.02 * s, 0.01, 0.12, 1.0, 0.0, 0.0, 0.0,
                                 0.6 + 0.2 * s, 0.3 * s,
                                 0.0, 0.6, 0.6, 1.0, 0.0, 0.0, 0.0]
        var vs: List[Float64] = [0.2 * s, 0.05, -0.3, 2.0 * s, 3.0, 1.0 * s,
                                 0.5 * s, 4.0 * s,
                                 0.3 * s, 0.2, 0.0, 1.5, -2.0 * s, 3.0]
        for k in range(NQ):
            q0.append(Scalar[DT](qs[k]))
        for k in range(NV):
            v0.append(Scalar[DT](vs[k]))

    # CPU, discrete
    var dc = Data[DT, MD, NL]()
    for i in range(NL * NQ):
        dc.qpos.data[i] = q0[i]
    for i in range(NL * NV):
        dc.qvel.data[i] = v0[i]
    # The tendon servo's row, switched on in every lane (one actuator).
    for l in range(NL):
        dc.actdamp_act.data[l] = Scalar[DT](1)
    var ic = Disc()
    var ncon_max = 0
    for _ in range(STEPS):
        ic.step["cpu"](dc, mf)
        for l in range(NL):
            var n = Int(Float64(dc.meta.data[l * METADATA_SIZE + META_IDX_NUM_CONTACTS]))
            if n > ncon_max:
                ncon_max = n

    # CPU, discrete, the servo's flag OFF — the control of that row
    var dn = Data[DT, MD, NL]()
    for i in range(NL * NQ):
        dn.qpos.data[i] = q0[i]
    for i in range(NL * NV):
        dn.qvel.data[i] = v0[i]
    var inn = Disc()
    for _ in range(STEPS):
        inn.step["cpu"](dn, mf)

    # CPU, Euler — the control
    var de = Data[DT, MD, NL]()
    for i in range(NL * NQ):
        de.qpos.data[i] = q0[i]
    for i in range(NL * NV):
        de.qvel.data[i] = v0[i]
    var ie = Eul()
    for _ in range(STEPS):
        ie.step["cpu"](de, mf)

    # device, discrete
    var dg = Data[DT, MD, NL]()
    for i in range(NL * NQ):
        dg.qpos.data[i] = q0[i]
    for i in range(NL * NV):
        dg.qvel.data[i] = v0[i]
    for l in range(NL):
        dg.actdamp_act.data[l] = Scalar[DT](1)
    dg.upload_all(ctx)
    var ig = Disc()
    ig.prepare_gpu(ctx)
    for _ in range(STEPS):
        ig.step["gpu"](dg, mf, ctx)
    dg.qpos.download(ctx)
    dg.qvel.download(ctx)

    var gap_row = 0.0
    for i in range(NL * NV):
        var er = abs(Float64(dc.qvel.data[i]) - Float64(dn.qvel.data[i]))
        if er > gap_row:
            gap_row = er
    var gap_dev = 0.0
    var gap_eul = 0.0
    var lanes = 0.0
    var nan = 0
    for i in range(NL * NV):
        var a = Float64(dc.qvel.data[i])
        var g = Float64(dg.qvel.data[i])
        if g != g or a != a:
            nan += 1
        var e = abs(a - g)
        if e > gap_dev:
            gap_dev = e
        var e2 = abs(a - Float64(de.qvel.data[i]))
        if e2 > gap_eul:
            gap_eul = e2
    for k in range(NV):
        var e = abs(Float64(dc.qvel.data[k]) - Float64(dc.qvel.data[NV + k]))
        if e > lanes:
            lanes = e
    var gap_q = 0.0
    for i in range(NL * NQ):
        var e = abs(Float64(dc.qpos.data[i]) - Float64(dg.qpos.data[i]))
        if e > gap_q:
            gap_q = e
    print("    after", STEPS, "steps: device vs CPU  |d qvel|", gap_dev,
          " |d qpos|", gap_q)
    print("    CPU discrete vs CPU Euler |d qvel|", gap_eul,
          "  lane 0 vs lane 1 |d qvel|", lanes, "  most contacts", ncon_max)
    # The connect holds on the CPU side: the ball's anchor (0.12 along its x)
    # is still at its world point, where the same throw without the equality
    # carries it more than 0.1 m away in 0.2 s. So the rows the device is
    # compared on exist.
    var anchor_err = 0.0
    for l in range(NL):
        var o = l * NQ + 9
        var qw = Float64(dc.qpos.data[o + 3])
        var qx = Float64(dc.qpos.data[o + 4])
        var qy = Float64(dc.qpos.data[o + 5])
        var qz = Float64(dc.qpos.data[o + 6])
        var ax = Float64(dc.qpos.data[o]) + 0.12 * (
            1.0 - 2.0 * (qy * qy + qz * qz)
        )
        var ay = Float64(dc.qpos.data[o + 1]) + 0.12 * 2.0 * (qx * qy + qw * qz)
        var az = Float64(dc.qpos.data[o + 2]) + 0.12 * 2.0 * (qx * qz - qw * qy)
        var e = abs(ax - 0.12) + abs(ay - 0.6) + abs(az - 0.6)
        if e > anchor_err:
            anchor_err = e
    print("    the ball's anchor is", anchor_err, "from its world point")
    print("    CPU, the tendon servo's row on vs off: |d qvel|", gap_row)
    t.check(nan == 0, label + ": no NaN on either side")
    t.check(
        gap_row > 1e-3,
        label + ": the servo's row of the metric is live (" + String(gap_row)
        + " between the flag on and off), so the comptime model build filled"
        " its record",
    )
    t.check(
        anchor_err < 0.02,
        label + ": the connect holds the ball's anchor (" + String(anchor_err)
        + " m off; unconstrained it would be past 0.1)",
    )
    t.check(
        ncon_max >= 3,
        label + ": the lanes reached contact (" + String(ncon_max)
        + " at most), so contact rows were built",
    )
    t.check(
        lanes > 1e-2,
        label + ": the two lanes end in different states (" + String(lanes)
        + ")",
    )
    t.check(
        gap_eul > 1e-3,
        label + ": discrete and Euler differ on the CPU (" + String(gap_eul)
        + ") — the control the device run is read against",
    )
    t.check(
        gap_dev < 0.02 * gap_eul and gap_q < 1e-4,
        label + ": the device follows the CPU's discrete (" + String(gap_dev)
        + " on qvel, " + String(gap_q) + " on qpos) far closer than discrete"
        " is to Euler (" + String(gap_eul) + ")",
    )


def main() raises:
    var t = Tally()
    var ctx = DeviceContext()
    print("=== discrete: device kernels vs the CPU path, float32, 2 lanes ===")
    run_fixture[MP, ConeType.PYRAMIDAL](t, ctx, String("pyramidal"))
    run_fixture[ME, ConeType.ELLIPTIC](t, ctx, String("elliptic, impratio 10"))
    print("===", t.ok, "/", t.total, "passed ===")
    if t.ok != t.total:
        raise Error(
            "test_discrete_gpu_vs_cpu: " + String(t.total - t.ok) + " failed"
        )
