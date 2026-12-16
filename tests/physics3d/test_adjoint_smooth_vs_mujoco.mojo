"""The backward pass of an Euler step with no contact and no limit pushing,
against central differences of MuJoCo's own step (float64, host).

    pixi run mojo run -I . tests/physics3d/test_adjoint_smooth_vs_mujoco.mojo

The loss is a random direction on the state after the step, `gq . qpos' + gv .
qvel'`. Its derivative with respect to the state before it and to the control
is computed twice: by `EulerVJP` then `actuation_vjp` (or `pd_vjp`), and by
moving each dof, velocity and control of MuJoCo's step by +-1e-6. MuJoCo's
constraints are switched off, so states can be drawn anywhere.

Three models: HalfCheetah (springs, dampers, implicit damping), the mjlab G1
(a free joint and 29 hinges), and one written here for what those two lack:
a ball joint under a free one and one at a root, slides, three joints on one
body, springs and dampers off the axes, servos, force clamps, two trees.

MEASURED (16 Dec 2026), |ours - difference| over the largest component, worst
of the states, qpos / qvel / control:

    HalfCheetah   1.7e-9  3.0e-9  1.3e-9
    G1, torques   4.7e-9  2.4e-9  3.1e-9
    G1, PD        5.8e-9  9.3e-9  3.0e-10
    mixed         8.8e-8  1.2e-8  4.5e-9

The bands are ten to a hundred times that: what is left is the differences'
own error.
"""

from std.math import abs
from std.python import Python, PythonObject
from std.testing import assert_true, assert_raises, TestSuite

from noeira.nn.core.ptr import mptr
from noeira.physics3d.adjoint.actuation import actuation_vjp, pd_vjp
from noeira.physics3d.adjoint.euler import EulerVJP
from noeira.physics3d.adjoint.integrate import qpos_to_tangent, tangent_to_qpos
from noeira.physics3d.dynamics.actuation import apply_actions_fields
from noeira.physics3d.fields import Data, Model, DynDims, SpecFields
from noeira.physics3d.gpu.constants import (
    MODEL_ACTUATOR_SIZE, ACT_IDX_TRN_DADR_0, ACT_IDX_TRN_QADR_0,
    ACT_IDX_CTRL_MAX,
)
from noeira.physics3d.parser.expander import expand_mjcf
from noeira.physics3d.parser.full_parser import parse_xml_full
from noeira.physics3d.parser.runtime_load import (
    dims_from_flat, build_model_runtime, spec_fields_runtime,
    read_model_source,
)

comptime DT = DType.float64
comptime S = Scalar[DT]
comptime CHEETAH = "noeira/envs/half_cheetah/assets/half_cheetah.xml"
comptime G1 = "noeira/envs/robots/assets/unitree_g1_mjlab.xml"
comptime MIXED = """<mujoco>
<compiler angle="radian"/>
<option timestep="0.004" gravity="0.7 -0.4 -9.81" integrator="Euler"/>
<default><geom contype="0" conaffinity="0"/></default>
<worldbody>
 <body name="A" pos="0 0 2">
  <joint name="root" type="free" damping="0.15" armature="0.03"/>
  <geom type="box" size=".1 .2 .15" pos=".05 .02 -.03" euler=".3 .2 .1" mass="2"/>
  <body name="B" pos=".2 .1 0" euler=".2 0 .4">
   <joint name="ball" type="ball" pos=".03 -.02 .05" damping=".3"/>
   <geom type="capsule" size=".04" fromto="0 0 0 .3 .1 0" mass="1"/>
   <body name="C" pos=".3 .1 0">
    <joint name="s" type="slide" axis="1 .5 .2" stiffness="20" springref=".1" damping=".5" armature=".02"/>
    <joint name="h1" type="hinge" axis="0 1 .3" pos=".02 .01 0" stiffness="3" springref="-.2" damping=".2"/>
    <joint name="h2" type="hinge" axis="1 0 0" armature=".01"/>
    <geom type="box" size=".05 .08 .03" pos=".02 .1 .01" euler=".5 .1 0" mass=".6"/>
    <body name="D" pos="0 .2 .05">
     <joint name="h3" type="hinge" axis="0 0 1" pos="0 -.02 0" actuatorfrclimited="true" actuatorfrcrange="-1 1"/>
     <geom type="capsule" size=".03" fromto="0 0 0 .1 .2 .05" mass=".4"/>
    </body>
   </body>
  </body>
  <body name="W" pos="-.1 -.2 .1"><geom type="sphere" size=".07" mass=".5"/>
   <body name="E" pos="-.1 0 -.1">
    <joint name="h4" type="hinge" axis=".2 1 0" damping=".1"/>
    <geom type="box" size=".03 .04 .1" pos="0 0 -.1" mass=".7"/>
   </body>
  </body>
 </body>
 <body name="R" pos="1 0 1">
  <joint name="rball" type="ball" pos=".1 0 .1"/>
  <geom type="box" size=".1 .05 .07" pos=".03 .04 .05" mass="1.5"/>
  <body name="F" pos=".2 0 0"><joint name="h5" type="hinge" axis="0 1 1"/>
   <geom type="capsule" size=".03" fromto="0 0 0 .2 0 .1" mass=".3"/></body>
 </body>
 <body name="Q" pos="-1 0 1">
  <joint name="s2" type="slide" axis="0 .3 1" damping="1"/>
  <geom type="sphere" size=".1" mass="1"/>
  <body name="P" pos="0 0 -.2"><joint name="h6" type="hinge" axis="0 1 0"/>
   <geom type="capsule" size=".02" fromto="0 0 0 .1 0 -.3" mass=".2"/></body>
 </body>
</worldbody>
<actuator>
 <motor joint="h1" gear="3" ctrllimited="true" ctrlrange="-1 1"/>
 <motor joint="h3" gear="2"/>
 <position joint="h4" kp="30" kv="2" gear="1.5" forcelimited="true" forcerange="-12 12"/>
 <velocity joint="h5" kv="1.3"/>
 <position joint="s2" kp="50" kv="4"/>
 <motor joint="h6" gear="-1.5"/>
</actuator></mujoco>"""

comptime ORACLE = """
import numpy as np, mujoco as mj
E = 1e-6
def load(src, path, free):
    m = mj.MjModel.from_xml_path(src) if path else mj.MjModel.from_xml_string(src)
    m.opt.integrator = mj.mjtIntegrator.mjINT_EULER
    if free: m.opt.disableflags |= int(mj.mjtDisableBit.mjDSBL_CONSTRAINT)
    return m
def moved(m, q, w):
    q = q.copy(); mj.mj_integratePos(m, q, np.asarray(w, float), 1.0); return q
def sample(m, k, u_scale):
    # 0: at rest at the reference; 1: the same, moving; then anywhere
    r = np.random.default_rng(k); s = 0.0 if k < 2 else 0.5
    q = moved(m, m.qpos0, s * r.normal(size=m.nv)); v = (0.0 if k == 0 else 2.0) * r.normal(size=m.nv)
    return q, v, u_scale * r.normal(size=m.nu), r.normal(size=m.nq), r.normal(size=m.nv)
def step(m, d, q, v, u):
    mj.mj_resetData(m, d); d.qpos[:], d.qvel[:], d.ctrl[:] = q, v, u; mj.mj_step(m, d)
    return d.qpos.copy(), d.qvel.copy()
def vjp(m, d, q, v, u, gq, gv, ctl):
    # central differences of gq.q' + gv.v' in q (dof directions), v and u
    def L(a, b, c):
        o = step(m, d, a, b, ctl(a, b, c)); return gq @ o[0] + gv @ o[1]
    def D(f, n):
        I = np.eye(n) * E; return [(f(x) - f(-x)) / (2 * E) for x in I]
    return (D(lambda x: L(moved(m, q, x), v, u), m.nv), D(lambda x: L(q, v + x, u), m.nv), D(lambda x: L(q, v, u + x), m.nu))
def plain(a, b, c): return c
def pd(m, kp, kd, frac):
    j = m.actuator_trnid[:, 0]; qa, da = m.jnt_qposadr[j], m.jnt_dofadr[j]; e = frac * m.actuator_ctrlrange[:, 1]
    return lambda a, b, c: np.clip(kp * (c - a[qa]) - kd * b[da], -e, e)
def near(m, q, u): return u + q[m.jnt_qposadr[m.actuator_trnid[:, 0]]]
def data(m): return mj.MjData(m)
"""


def _oracle() raises -> PythonObject:
    var mod = Python.import_module("types").ModuleType("adjoint_oracle")
    _ = Python.import_module("builtins").exec(ORACLE, mod.__dict__)
    return mod


def _list(o: PythonObject) raises -> List[S]:
    var out = List[S]()
    for x in o:
        out.append(S(Float64(py=x)))
    return out^


def _off(a: List[S], b: List[S]) -> Float64:
    """Worst difference, over the largest component of `b`."""
    var w = Float64(0)
    var s = Float64(1e-12)
    for i in range(len(b)):
        w = max(w, Float64(abs(a[i] - b[i])))
        s = max(s, Float64(abs(b[i])))
    return w / s


struct Sim(Movable):
    var dims: DynDims
    var m: Model[DT, DynDims]
    var d: Data[DT, DynDims, 1]
    var sf: SpecFields[DT, DynDims]
    var back: EulerVJP[DT, DynDims]
    var h: Float64

    def __init__(out self, xml: String, base: String) raises:
        var fmd = parse_xml_full(expand_mjcf(xml, base), base)
        self.dims = dims_from_flat(fmd, max_contacts=8, nmesh_verts=262144)
        self.m = Model[DT, DynDims](self.dims)
        build_model_runtime[DT](fmd, self.dims, self.m)
        self.sf = spec_fields_runtime[DT](fmd, self.dims, self.m)
        self.d = Data[DT, DynDims, 1](self.dims)
        self.back = EulerVJP[DT, DynDims](self.dims)
        self.h = fmd.timestep

    def set(mut self, q: List[S], v: List[S], u: List[S]) raises:
        for i in range(len(q)):
            self.d.qpos.data[i] = q[i]
        for i in range(len(v)):
            self.d.qvel.data[i] = v[i]
        var act = List[S](length=1, fill=0)
        var c = List[Float64]()
        for x in u:
            c.append(Float64(x))
        apply_actions_fields[DT](self.sf, self.d, c, act, self.h)


def _run(
    name: String, xml: String, base: String, src: String, is_path: Bool,
    n: Int, u_scale: Float64, band: Float64, pd: Bool = False,
) raises:
    var ref_ = _oracle()
    var mm = ref_.load(src, is_path, True)
    var md = ref_.data(mm)
    var s = Sim(xml, base)
    var nq = s.dims.get_nq()
    var nv = s.dims.get_nv()
    var nu = s.dims.get_nact()
    assert_true(
        nq == Int(py=mm.nq) and nv == Int(py=mm.nv) and nu == Int(py=mm.nu),
        name + ": not the same model in the two engines",
    )
    comptime KP = 60.0
    comptime KD = 4.0
    comptime FRAC = 0.4
    var ctl = ref_.pd(mm, KP, KD, FRAC) if pd else ref_.plain
    var worst = List[Float64](length=4, fill=0.0)
    var dead = 0
    for k in range(n):
        var st = ref_.sample(mm, k, u_scale)
        var pu = ref_.near(mm, st[0], st[2]) if pd else st[2]
        var after = ref_.step(mm, md, st[0], st[1], ctl(st[0], st[1], pu))
        var fd = ref_.vjp(mm, md, st[0], st[1], pu, st[3], st[4], ctl)
        var q = _list(st[0])
        var v = _list(st[1])
        var u = _list(pu)
        var torque = _list(ctl(st[0], st[1], pu))
        var q1 = _list(after[0])
        var v1 = _list(after[1])
        var gq = _list(st[3])
        var gv = _list(st[4])
        var acc = List[S]()
        for i in range(nv):
            acc.append((v1[i] - v[i]) / S(s.h))
        # the loss's gradient, in the dofs' directions and back
        var gt = List[S](length=nv, fill=0)
        var gt2 = List[S](length=nv, fill=0)
        var gb = List[S](length=nq, fill=0)
        var jp = mptr(s.m.joints.data.unsafe_ptr())
        var nj = s.dims.get_njoint()
        qpos_to_tangent[DT](
            nj, jp, mptr(q1.unsafe_ptr()), mptr(gq.unsafe_ptr()),
            mptr(gt.unsafe_ptr()),
        )
        tangent_to_qpos[DT](
            nj, jp, mptr(q1.unsafe_ptr()), mptr(gt.unsafe_ptr()),
            mptr(gb.unsafe_ptr()),
        )
        qpos_to_tangent[DT](
            nj, jp, mptr(q1.unsafe_ptr()), mptr(gb.unsafe_ptr()),
            mptr(gt2.unsafe_ptr()),
        )
        worst[3] = max(worst[3], _off(gt2, gt))

        s.set(q, v, torque)
        s.back.vjp(s.d, s.m, acc, gt, gv)
        var oq = s.back.g_q.copy()
        var ov = s.back.g_v.copy()
        var ou = List[S](length=nu, fill=0)
        actuation_vjp[DT](
            s.sf, mptr(q.unsafe_ptr()), mptr(v.unsafe_ptr()),
            mptr(torque.unsafe_ptr()), mptr(s.back.g_tau.unsafe_ptr()),
            mptr(oq.unsafe_ptr()), mptr(ov.unsafe_ptr()),
            mptr(ou.unsafe_ptr()),
        )
        if pd:
            for i in range(nu):
                var o = i * MODEL_ACTUATOR_SIZE
                var da = Int(s.sf.actuators.data[o + ACT_IDX_TRN_DADR_0])
                var qa = Int(s.sf.actuators.data[o + ACT_IDX_TRN_QADR_0])
                var g = pd_vjp[DT](
                    KP, KD, S(FRAC) * s.sf.actuators.data[o + ACT_IDX_CTRL_MAX],
                    u[i], q[qa], v[da], ou[i],
                )
                ou[i] = g[0]
                oq[da] += g[1]
                ov[da] += g[2]
        for i in range(nu):
            if ou[i] == 0:
                dead += 1
        worst[0] = max(worst[0], _off(oq, _list(fd[0])))
        worst[1] = max(worst[1], _off(ov, _list(fd[1])))
        worst[2] = max(worst[2], _off(ou, _list(fd[2])))
        _ = (q1^, gq^, gb^, gt2^)
    print(
        "  ", name, n, "states, worst: qpos", worst[0], " qvel", worst[1],
        " ctrl", worst[2], " conversions", worst[3], "; clamped controls",
        dead, "of", n * nu,
    )
    assert_true(
        worst[0] < band and worst[1] < band and worst[2] < band,
        name + ": the backward pass and MuJoCo's differences disagree",
    )
    assert_true(worst[3] < 1e-14, name + ": qpos <-> dof directions")
    if u_scale > 0.5:
        assert_true(
            dead > 0 and dead < n * nu,
            name + ": the states reach no clamp, or nothing but clamps",
        )


def test_half_cheetah() raises:
    var src = read_model_source(CHEETAH)
    _run("HalfCheetah", src[0], src[1], CHEETAH, True, 30, 1.0, 1e-7)


def test_g1_motors_and_pd() raises:
    var src = read_model_source(G1)
    _run("G1, torques", src[0], src[1], G1, True, 10, 0.5, 1e-6)
    _run("G1, PD", src[0], src[1], G1, True, 10, 0.6, 1e-6, pd=True)


def test_ball_slide_servo_two_trees() raises:
    _run("mixed", MIXED, "", MIXED, False, 30, 1.0, 1e-6)


def test_a_step_with_a_contact_is_refused() raises:
    """The G1 at its reference pose, then 20 cm lower, constraints on: the
    feet push, and the unconstrained dynamics are not the step's."""
    var ref_ = _oracle()
    var mm = ref_.load(G1, True, False)
    var md = ref_.data(mm)
    var st = ref_.sample(mm, 0, 0.0)
    st[0][2] = st[0][2] - 0.2
    var after = ref_.step(mm, md, st[0], st[1], st[2])
    assert_true(Int(py=md.nefc) > 0, "no row: this leg tests nothing")
    var src = read_model_source(G1)
    var s = Sim(src[0], src[1])
    var v = _list(st[1])
    var v1 = _list(after[1])
    var acc = List[S]()
    for i in range(len(v)):
        acc.append((v1[i] - v[i]) / S(s.h))
    s.set(_list(st[0]), v, _list(st[2]))
    with assert_raises(contains="a contact or a limit"):
        s.back.vjp(s.d, s.m, acc, v, v1)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
