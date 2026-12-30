"""The backward pass of an Euler step, against central differences of MuJoCo's
own step (float64, host).

    pixi run mojo run -I . tests/physics3d/test_adjoint_euler_vs_mujoco.mojo

The loss is a random direction on the state after the step, `gq . qpos' + gv .
qvel'`. Its derivative with respect to the state before it and to the control
is computed twice: by `EulerVJP` then `actuation_vjp` (or `pd_vjp`), and by
moving each dof, velocity and control of MuJoCo's step by +-1e-6 and +-2e-6.

1. THE DYNAMICS ALONE: MuJoCo's constraints are switched off, so states can be
drawn anywhere. Three models: HalfCheetah (springs, dampers, implicit damping),
the mjlab G1 (a free joint and 29 hinges), and one written here for what those
two lack: a ball joint under a free one and one at a root, slides, three joints
on one body, springs and dampers off the axes, servos, force clamps, two trees.

MEASURED (16 Dec 2026), |ours - difference| over the largest component, worst
of the states, qpos / qvel / control:

    HalfCheetah   2.2e-9  4.3e-9  1.8e-9
    G1, torques   6.6e-9  3.2e-9  3.9e-9
    G1, PD        8.3e-9  1.2e-8  3.7e-10
    mixed         1.3e-7  1.5e-8  6.3e-9

2. WITH THE CONSTRAINTS, on states met by rolling random controls: HalfCheetah,
the G1 (its parts often touch one another), and one written here: spheres and capsules, condim 1 and 3, a tilted
plane, margins, limits on slides and hinges with their own solref and solimp;
and a pile of spheres and capsules on two rails, one capsule lying along
another (two contacts).
A state is left out when one of the moved steps has not the same pushing rows
as the step itself: there is no derivative there to compare with. Both counts
are printed, and so is what the states met. MEASURED (16 Dec 2026):

    HalfCheetah   9.3e-10  6.6e-9  1.3e-9   120 states
    G1            2.3e-8   8.3e-8  2.6e-7   59, and 1 left out
    rows          1.2e-8   9.7e-8  1.3e-6   60
    pile          9.0e-10  2.2e-9           53, and 7 left out

3. BOXES, the same way: a table that is free on the floor, with spheres and
capsules resting on its faces, edges and corners, and a ball sunk in a soft
pad; then boxes that move, under a rod, on rails, on three balls. No box
touches a box. Besides the kinds of contact, `EulerVJP.met` counts what each
one was on (a face, an edge, a corner, inside, a corner on the plane) and, for
a capsule, which of MuJoCo's rules placed its point along the axis; each scene
asserts the ones it is there for. MEASURED (19 Dec 2026):

    table         2.2e-9   2.9e-9            58, and 2 left out
    crates        6.8e-10  4.4e-9            58, and 2 left out

With one of these left out on purpose, the same states gave 0.007 to 1.2: a
capsule rule's term, the moment a face's normal puts on its box, an edge's
slide, a corner's on the plane.

And four capsules whose axis is in their box, which both engines move out of it
before they collide them (`rows.Exit`), by a face or across an edge. Under
MuJoCo 4.1 or later only: before, it had another contact. MEASURED (28 Dec
2026, under 4.1.0 and 4.2.0 alike), the states met with each way out:

    skewers           6.9e-10  4.3e-10           60          13 and 29
    skewers, elliptic 5.5e-10  1.0e-9            60          15 and 29

4. THE ELLIPTIC CONE, where a contact's rows push as one: it sticks, or slips,
or lets go, and a state where a moved step changes that is left out too. The
rows' scene, the table (at condim 4: the spin about the normal rubs as well) and
the crates (at 3) on that cone, with an impratio; a paddle of jointed bodies,
where the spin's moment moves joints on both sides of the contact; and the mjlab
G1 pressing its crate between its arms. MEASURED (26 Dec 2026), and how many
contacts stuck and slipped, which MuJoCo and we count alike:

    rows, elliptic    7.7e-9   1.0e-7  2.5e-6   60 states   152 and 25
    table, elliptic   1.8e-9   1.7e-9           60          661 and 27
    crates, elliptic  8.4e-10  3.4e-9           59, 1 out   660 and 34
    paddle            2.7e-10  1.2e-9           60           44 and 51
    G1 and its crate  4.7e-9   9.7e-9  9.0e-8   16

Sixteen errors planted in the cone's terms are each caught by the rows, the table
or the paddle. Two of them, the spin's moments on the second body, pass the first
two: a box that is free does not show them.

The bands are ten to a hundred times what was measured: what is left is the
differences' own error.
"""

from std.math import abs
from std.python import Python, PythonObject
from std.testing import assert_true, assert_raises, TestSuite

from noeira.nn.core.ptr import mptr
from noeira.physics3d.adjoint.actuation import actuation_vjp, pd_vjp
from noeira.physics3d.adjoint.euler import EulerVJP
from noeira.physics3d.adjoint.integrate import qpos_to_tangent, tangent_to_qpos
from tests.physics3d.adjoint_box_scenes import (
    TABLE, CRATES, PADDLE, SKEWERS, elliptic, held_crate,
)
from noeira.physics3d.adjoint.rows import (
    FEATURES, RULES, FEATURE_FACE, FEATURE_EDGE, FEATURE_CORNER,
    FEATURE_INSIDE, FEATURE_ON_PLANE, RULE_NONE, RULE_END, RULE_NEAR_EDGE,
    RULE_NEAR_CORNER, RULE_WIDTH, RULE_ALONG, RULE_CROSS,
)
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
comptime G1_CRATE = "noeira/envs/robots/assets/unitree_g1_mjlab_box.xml"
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

comptime ROWS = """<mujoco>
<compiler angle="radian"/>
<option timestep="0.004" gravity="0 0 -9.81" integrator="Euler" cone="pyramidal" impratio="1.7"/>
<worldbody>
 <geom name="floor" type="plane" size="5 5 1" pos="0 0 .02" euler=".15 -.1 .4" contype="2" conaffinity="1" friction=".7" condim="1"/>
 <body name="A" pos="0 0 .3">
  <joint name="root" type="free"/>
  <geom type="sphere" size=".1" pos=".05 .1 -.1" mass="2" contype="1" conaffinity="0" margin=".01"/>
  <geom type="capsule" size=".05" fromto="-.2 -.1 -.15 .2 -.1 -.1" mass="1" contype="1" conaffinity="0" friction=".9" solref=".015 .8" solimp=".7 .95 .01 .4 3"/>
  <body name="B" pos="-.2 .1 0">
   <joint name="h1" type="hinge" axis="0 1 .3" range="-.2 .3" damping=".1" solreflimit=".03 1.2" solimplimit=".5 .9 .05 .3 2" margin=".02"/>
   <geom type="capsule" size=".04" fromto="0 0 0 -.2 .1 -.3" mass=".5" contype="1" conaffinity="0" condim="1"/>
   <body name="C" pos="-.2 .1 -.25">
    <joint name="s1" type="slide" axis="1 0 .5" range="-.05 .05" damping="1"/>
    <geom type="sphere" size=".06" mass=".4" contype="1" conaffinity="0" condim="1" gap=".004" margin=".006"/>
   </body>
  </body>
 </body>
 <body name="R" pos="1 0 .45">
  <joint name="ball" type="ball" damping=".05"/>
  <geom type="capsule" size=".05" fromto="0 0 0 .1 .05 -.35" mass="1" contype="1" conaffinity="0"/>
  <body name="F" pos=".1 .05 -.35"><joint name="h2" type="hinge" axis="0 1 1" range="-.4 .4"/>
   <geom type="capsule" size=".04" fromto="0 0 0 .25 0 0" mass=".3" contype="1" conaffinity="0" priority="2" friction="1.1"/>
   <geom type="sphere" size=".06" pos=".27 0 0" mass=".1" contype="1" conaffinity="0" condim="1"/></body>
 </body>
</worldbody>
<actuator>
 <motor joint="h1" gear="3"/><motor joint="s1" gear="20"/><motor joint="h2" gear="2"/>
</actuator></mujoco>"""

comptime PILE = """<mujoco>
<compiler angle="radian"/>
<option timestep="0.004" gravity="0 0 -9.81" integrator="Euler" cone="pyramidal"/>
<default><geom friction=".6" solimp=".8 .95 .01"/></default>
<worldbody>
 <geom type="capsule" size=".06" fromto="-.6 -.22 .05 .6 -.2 .1"/>
 <geom type="capsule" size=".06" fromto="-.6 .22 .1 .6 .2 .05"/>
 <geom type="plane" size="3 3 1" pos="0 0 -.05"/>
 <body pos="-.2 0 .3"><freejoint/>
  <geom type="capsule" size=".05" fromto="0 -.3 0 0 .3 .03" mass="1"/>
  <body pos="0 .3 .03"><joint type="hinge" axis="1 0 .2" range="-2 2"/>
   <geom type="capsule" size=".04" fromto="0 .02 .06 .1 -.25 .16" mass=".3"/></body></body>
 <body pos=".15 0 .32" euler=".1 .2 .3"><freejoint/><geom type="capsule" size=".05" fromto="0 -.3 0 0 .3 0" mass="1"/></body>
 <body pos="0 0 .45"><freejoint/><geom type="sphere" size=".09" mass=".5"/></body>
 <body pos=".02 .12 .6"><freejoint/><geom type="sphere" size=".07" mass=".4"/></body>
 <body pos="-.05 -.1 .62" euler=".3 1.2 0"><freejoint/><geom type="capsule" size=".04" fromto="-.15 0 0 .15 0 0" mass=".5"/></body>
 <body pos="2 0 .2">
  <joint type="slide" axis="0 0 1" damping=".5"/><joint type="slide" axis="1 0 0" damping=".5"/><joint type="slide" axis="0 1 0" damping="5" stiffness="300"/>
  <joint type="hinge" axis="0 1 .3" armature="1e4" damping="1e9"/>
  <geom type="capsule" size=".05" fromto="-.2 0 0 .2 0 0" mass="1"/></body>
 <geom type="capsule" size=".05" fromto="1.9 .02 .05 2.4 .02 .05"/>
</worldbody></mujoco>"""

comptime ORACLE = """
import numpy as np, mujoco as mj
E = 1e-6
def load(src, path, free):
    m = mj.MjModel.from_xml_path(src) if path else mj.MjModel.from_xml_string(src)
    m.opt.integrator = mj.mjtIntegrator.mjINT_EULER
    m.opt.solver = mj.mjtSolver.mjSOL_NEWTON; m.opt.jacobian = mj.mjtJacobian.mjJAC_DENSE
    m.opt.tolerance, m.opt.iterations, m.opt.ls_iterations, m.opt.ls_tolerance = 0.0, 100, 100, 1e-10
    if free: m.opt.disableflags |= int(mj.mjtDisableBit.mjDSBL_CONSTRAINT)
    return m
def moved(m, q, w):
    q = q.copy(); mj.mj_integratePos(m, q, np.asarray(w, float), 1.0); return q
def sample(m, k, u_scale):
    # 0: at rest at the reference; 1: the same, moving; then anywhere
    r = np.random.default_rng(k); s = 0.0 if k < 2 else 0.5
    q = moved(m, m.qpos0, s * r.normal(size=m.nv)); v = (0.0 if k == 0 else 2.0) * r.normal(size=m.nv)
    return q, v, u_scale * r.normal(size=m.nu), r.normal(size=m.nq), r.normal(size=m.nv)
def rolled(m, k, u_scale):
    # a state met under random controls, from the model's start
    r = np.random.default_rng(1000 + k); d = mj.MjData(m)
    if m.nkey: mj.mj_resetDataKeyframe(m, d, 0)
    d.qvel[:] = 0.3 * r.normal(size=m.nv)
    for t in range(int(r.integers(5, 120))):
        if t % 5 == 0: d.ctrl[:] = u_scale * (r.uniform(-1, 1, m.nu) if m.nu < 10 else r.normal(size=m.nu))
        mj.mj_step(m, d)
    return d.qpos.copy(), d.qvel.copy(), d.ctrl.copy(), r.normal(size=m.nq), r.normal(size=m.nv)
def held(m, k, u_scale, q0):
    # the G1 with its crate in its arms, which press on it, 2 to 25 steps later
    r = np.random.default_rng(3000 + k); d = mj.MjData(m); d.qpos[:] = list(q0); d.qvel[:] = 0.3 * r.normal(size=m.nv)
    j = m.actuator_trnid[:, 0]; qa, da = m.jnt_qposadr[j], m.jnt_dofadr[j]; to = d.qpos[qa].copy()
    press = r.uniform(0.2, 1.2); to[qa == 23] -= press; to[qa == 30] += press; noise = u_scale * r.normal(size=m.nu)
    for t in range(int(r.integers(2, 26))):
        d.ctrl[:] = 60 * (to - d.qpos[qa]) - 2 * d.qvel[da] + noise; mj.mj_step(m, d)
    return d.qpos.copy(), d.qvel.copy(), d.ctrl.copy(), r.normal(size=m.nq), r.normal(size=m.nv)
def pushing(m, d):
    # the rows that push, by what they are: NOT d.efc_state, which is stale with islands on (4.0.1)
    n = d.nefc; J = d.efc_J.reshape(-1, m.nv)[:n] if n else np.zeros((0, m.nv)); jar = J @ d.qacc - d.efc_aref[:n]; on = jar < 0
    def what(e):
        if d.efc_type[e] == mj.mjtConstraint.mjCNSTR_LIMIT_JOINT: return 'limit', int(d.efc_id[e]), int(J[e].sum())
        c = d.contact[d.efc_id[e]]; return 'contact', int(c.geom[1]), int(c.dim), e - c.efc_address, int(d.efc_id[e]), int(c.geom[0])
    if m.opt.cone == mj.mjtCone.mjCONE_PYRAMIDAL: return [what(e) for e in range(n) if on[e]]
    # an elliptic contact is one entry, its zone (1 sticks, 2 slips) for the row, and whether the spin counts
    out = [what(e) for e in range(n) if on[e] and d.efc_type[e] != mj.mjtConstraint.mjCNSTR_CONTACT_ELLIPTIC]
    for i in range(d.ncon):
        c = d.contact[i]; e = c.efc_address
        if e < 0 or d.efc_type[e] != mj.mjtConstraint.mjCNSTR_CONTACT_ELLIPTIC: continue
        u = jar[e:e + c.dim] * np.r_[c.mu, c.friction[:c.dim - 1]]; T = np.linalg.norm(u[1:])
        if u[0] >= c.mu * T: continue
        out.append(('contact', int(c.geom[1]), int(c.dim), 1 if c.mu * u[0] + T <= 0 else 2, i, int(c.geom[0])))
    return out
def spins(m, d, share):
    # condim 4 contacts that push and whose spin is more than `share` of their tangential part
    d2 = [r for r in pushing(m, d) if r[0] == 'contact' and r[2] == 4]; k = 0
    jar = d.efc_J.reshape(-1, m.nv)[:d.nefc] @ d.qacc - d.efc_aref[:d.nefc]
    for r in d2:
        c = d.contact[r[4]]; u = jar[c.efc_address + 1:c.efc_address + 4] * c.friction[:3]; k += abs(u[2]) > share * np.linalg.norm(u)
    return int(k)
def smooth_here(m, d, q, v, u, ctl):
    # the same rows push in every step `vjp` takes
    step(m, d, q, v, ctl(q, v, u)); p = pushing(m, d); I = np.eye(m.nv) * E; K = np.eye(m.nu) * E
    def same(a, b, c): step(m, d, a, b, ctl(a, b, c)); return pushing(m, d) == p
    return (all(same(moved(m, q, s * x), v, u) and same(q, v + s * x, u) for x in I for s in (1, -1, 2, -2))
            and all(same(q, v, u + s * x) for x in K for s in (1, -1, 2, -2)))
def count(rows, m, kind):
    # contacts that push, by kind: the two geoms' letters and the condim, or 'contact' for all, or
    # 'parallel' for those that are two between the same two capsules
    if kind == 'limit': return sum(r[0] == 'limit' for r in rows)
    L = {0: 'p', 2: 's', 3: 'c', 6: 'b'}; con = {r[4]: r for r in rows if r[0] == 'contact'}.values()
    if kind == 'contact': return len(con)
    if kind == 'slip': return sum(r[3] == 2 for r in con)
    if kind[:-1] in ('stick', 'slip'): return sum(r[2] == int(kind[-1]) and r[3] == (1 if kind[:-1] == 'stick' else 2) for r in con)
    is_ = [L[int(m.geom_type[r[5]])] + L[int(m.geom_type[r[1]])] + str(r[2]) for r in con]
    if kind == 'parallel':
        g = [(r[5], r[1]) for r, k in zip(con, is_) if k[:2] == 'cc']; return sum(g.count(x) > 1 for x in g)
    return is_.count(kind)
def solved(m, d, q, v, u):
    # the constraint solver's accelerations
    mj.mj_resetData(m, d); d.qpos[:], d.qvel[:], d.ctrl[:] = q, v, u; mj.mj_forward(m, d); return d.qacc.copy()
def step(m, d, q, v, u):
    mj.mj_resetData(m, d); d.qpos[:], d.qvel[:], d.ctrl[:] = q, v, u; mj.mj_step(m, d)
    return d.qpos.copy(), d.qvel.copy()
def vjp(m, d, q, v, u, gq, gv, ctl):
    # central differences of gq.q' + gv.v' in q (dof directions), v and u
    def L(a, b, c):
        o = step(m, d, a, b, ctl(a, b, c)); return gq @ o[0] + gv @ o[1]
    def D(f, n):
        # fourth order: the second order's own error is 3e-6 just after a touch, where the impedance bends
        I = np.eye(n) * E; return [(8 * (f(x) - f(-x)) - f(2 * x) + f(-2 * x)) / (12 * E) for x in I]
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
        self.dims = dims_from_flat(fmd, max_contacts=64, nmesh_verts=262144)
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


def _on(feature: Int, rule: Int) -> Int:
    """`EulerVJP.met`'s index."""
    return feature * RULES + rule


def _on_name(code: Int) -> String:
    var what = [
        "no box", "a face", "an edge", "a corner", "inside", "the plane",
    ]
    var rule = [
        "a sphere or a corner", "a capsule's end", "nearest to an edge",
        "nearest to a corner", "a width further", "along the edge",
        "where the axis leaves",
    ]
    return what[code // RULES] + ", " + rule[code % RULES]


def _run(
    name: String, xml: String, base: String, src: String, is_path: Bool,
    n: Int, u_scale: Float64, band: Float64, pd: Bool = False,
    # with the constraints, and what the states must have met
    rows: Bool = False, kinds: List[String] = [],
    # and of a box, as `EulerVJP.met` counts it: `_on(feature, rule)`
    boxes: List[Int] = [],
    cone: Bool = False,  # the model has the elliptic one
    spin: Bool = False,  # and contacts of condim 4
    start: List[Float64] = [],  # `held`'s states, from this `qpos`
    exits: Bool = False,  # and capsules whose axis is in a box
) raises:
    var ref_ = _oracle()
    var mm = ref_.load(src, is_path, not rows)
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
    var used = 0
    var kinks = 0
    var seen = List[Int](length=len(kinds), fill=0)
    var spins = 0
    var on = List[Int](length=FEATURES * RULES, fill=0)
    var out = [0, 0]
    for k in range(n):
        var st: PythonObject
        if len(start) > 0:
            var q0 = Python.list()
            for x in start:
                q0.append(x)
            st = ref_.held(mm, k, u_scale, q0)
        elif rows:
            st = ref_.rolled(mm, k, u_scale)
        else:
            st = ref_.sample(mm, k, u_scale)
        var pu = ref_.near(mm, st[0], st[2]) if pd else st[2]
        var after = ref_.step(mm, md, st[0], st[1], ctl(st[0], st[1], pu))
        var met = ref_.pushing(mm, md)
        if rows:
            if not Bool(py=ref_.smooth_here(mm, md, st[0], st[1], pu, ctl)):
                kinks += 1
                continue
            for i in range(len(kinds)):
                seen[i] += Int(py=ref_.count(met, mm, kinds[i]))
            if spin:
                spins += Int(py=ref_.spins(mm, md, 0.3))
        used += 1
        var acc = _list(
            ref_.solved(mm, md, st[0], st[1], ctl(st[0], st[1], pu))
        )
        var fd = ref_.vjp(mm, md, st[0], st[1], pu, st[3], st[4], ctl)
        var q = _list(st[0])
        var v = _list(st[1])
        var u = _list(pu)
        var torque = _list(ctl(st[0], st[1], pu))
        var q1 = _list(after[0])
        var gq = _list(st[3])
        var gv = _list(st[4])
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
        s.back.vjp(s.d, s.m, acc, gt, gv, constraints=rows)
        assert_true(
            s.back.n_limits == Int(py=ref_.count(met, mm, "limit")),
            name + ": not the same limits push in the two engines",
        )
        assert_true(
            s.back.n_contacts == Int(py=ref_.count(met, mm, "contact")),
            name + ": not the same contacts push in the two engines",
        )
        if cone:
            assert_true(
                s.back.n_slips == Int(py=ref_.count(met, mm, "slip")),
                name + ": not the same contacts slip in the two engines",
            )
        for i in range(len(on)):
            on[i] += s.back.met[i]
        for i in range(2):
            out[i] += s.back.exits[i]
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
        "  ", name, used, "states, worst: qpos", worst[0], " qvel", worst[1],
        " ctrl", worst[2], " conversions", worst[3], "; clamped controls",
        dead, "of", used * nu,
    )
    if rows:
        var line = String("     pushing:")
        for i in range(len(kinds)):
            line += " " + kinds[i] + " " + String(seen[i])
        print(
            line, "; left out at a kink:", kinks,
        )
        if spin:
            print("     where the spin is over 0.3 of what slides:", spins)
            assert_true(spins > 0, name + ": the spin never matters")
        for i in range(len(kinds)):
            assert_true(
                seen[i] > 0, name + ": the states never met: " + kinds[i]
            )
        for i in range(len(on)):
            if on[i] > 0 and i >= RULES:
                print("     on a box:", _on_name(i), on[i])
        for code in boxes:
            assert_true(
                on[code] > 0,
                name + ": the states never met, on a box: " + _on_name(code),
            )
        if exits:
            print("     axis in the box: out by a face", out[0],
                  " across an edge", out[1])
            assert_true(out[0] > 0 and out[1] > 0,
                        name + ": the states never met one of the ways out")
        assert_true(kinks * 4 <= n, name + ": too many states left out")
    assert_true(
        worst[0] < band and worst[1] < band and worst[2] < band,
        name + ": the backward pass and MuJoCo's differences disagree",
    )
    assert_true(worst[3] < 1e-14, name + ": qpos <-> dof directions")
    if u_scale > 0.5 and not rows:
        assert_true(
            dead > 0 and dead < used * nu,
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


def test_rows_half_cheetah() raises:
    var src = read_model_source(CHEETAH)
    _run(
        "HalfCheetah, rows", src[0], src[1], CHEETAH, True, 120, 1.0, 1e-7,
        rows=True, kinds=["limit", "pc3"],
    )


def test_rows_g1() raises:
    var src = read_model_source(G1)
    _run(
        "G1, rows", src[0], src[1], G1, True, 60, 8.0, 1e-6, rows=True,
        kinds=["limit", "pc3", "cc1"],
    )


def test_rows_spheres_condims_tilted_plane() raises:
    _run(
        "rows", ROWS, "", ROWS, False, 60, 1.0, 1e-5, rows=True,
        kinds=["limit", "ps3", "pc3", "ps1", "pc1"],
    )


def test_rows_pile() raises:
    _run(
        "pile", PILE, "", PILE, False, 60, 1.0, 1e-5, rows=True,
        kinds=["ss3", "sc3", "cc3", "pc3", "parallel"],
    )


def test_the_wrong_accelerations_are_refused() raises:
    """The G1 at its reference pose, then 3 cm lower. The feet push: the
    accelerations are refused when the contacts are left out, and when one
    of them is off by a thousandth."""
    var ref_ = _oracle()
    var mm = ref_.load(G1, True, False)
    var md = ref_.data(mm)
    var st = ref_.sample(mm, 0, 0.0)
    st[0][2] = st[0][2] - 0.03
    var src = read_model_source(G1)
    var s = Sim(src[0], src[1])
    var v = _list(st[1])
    var acc = _list(ref_.solved(mm, md, st[0], st[1], st[2]))
    assert_true(
        Int(py=ref_.count(ref_.pushing(mm, md), mm, "pc3")) > 0,
        "nothing pushes: this leg tests nothing",
    )
    s.set(_list(st[0]), v, _list(st[2]))
    s.back.vjp(s.d, s.m, acc, v, v)
    assert_true(s.back.n_contacts > 0, "the feet were not seen")
    with assert_raises(contains="do not solve"):
        s.back.vjp(s.d, s.m, acc, v, v, constraints=False)
    acc[7] += abs(acc[7]) * 1e-3 + 1e-3
    with assert_raises(contains="do not solve"):
        s.back.vjp(s.d, s.m, acc, v, v)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()


def test_rows_table() raises:
    _run(
        "table", TABLE, "", TABLE, False, 60, 1.0, 1e-5, rows=True,
        kinds=["pb3", "sb3", "sb1", "cb3", "cb1"],
        boxes=[
            _on(FEATURE_ON_PLANE, RULE_NONE), _on(FEATURE_FACE, RULE_NONE),
            _on(FEATURE_EDGE, RULE_NONE), _on(FEATURE_CORNER, RULE_NONE),
            _on(FEATURE_INSIDE, RULE_NONE), _on(FEATURE_FACE, RULE_END),
            _on(FEATURE_FACE, RULE_CROSS), _on(FEATURE_EDGE, RULE_NEAR_EDGE),
            _on(FEATURE_CORNER, RULE_NEAR_CORNER),
        ],
    )


def test_rows_crates() raises:
    _run(
        "crates", CRATES, "", CRATES, False, 60, 1.0, 1e-5, rows=True,
        kinds=["pb3", "pb1", "sb3", "cb3", "cb1"],
        boxes=[
            _on(FEATURE_ON_PLANE, RULE_NONE), _on(FEATURE_FACE, RULE_NONE),
            _on(FEATURE_FACE, RULE_WIDTH), _on(FEATURE_FACE, RULE_ALONG),
            _on(FEATURE_EDGE, RULE_NEAR_EDGE), _on(FEATURE_EDGE, RULE_ALONG),
        ],
    )


def test_rows_skewers() raises:
    """A capsule whose axis is in a box, on both cones. MuJoCo collides it as
    we do from 4.1 on; under an older one there is nothing to compare with, and
    `test_adjoint_window` has the same scene against our own steps."""
    var mj = Python.import_module("mujoco")
    var v = String(py=mj.__version__).split(".")
    if (Int(v[0]), Int(v[1])) < (4, 1):
        print("   skewers: SKIPPED, MuJoCo", String(py=mj.__version__), "< 4.1")
        return
    _run(
        "skewers", SKEWERS, "", SKEWERS, False, 60, 1.0, 1e-5, rows=True,
        kinds=["cb3", "cb1"], exits=True,
    )
    var xml = elliptic(SKEWERS, 4)
    _run(
        "skewers, elliptic", xml, "", xml, False, 60, 1.0, 1e-5, rows=True,
        cone=True, spin=True, kinds=["cb4", "cb1", "stick4", "slip4"],
        exits=True,
    )


def test_cone_g1_holds_its_crate() raises:
    """The model of the crate policy: feet of condim 3, a crate of condim 4."""
    var src = read_model_source(G1_CRATE)
    _run(
        "G1 and its crate", src[0], src[1], G1_CRATE, True, 16, 1.0, 1e-6,
        rows=True, cone=True, spin=True, start=held_crate(),
        kinds=["pc3", "cb4", "stick3", "slip3", "stick4", "slip4"],
        boxes=[_on(FEATURE_FACE, RULE_END)],
    )


def test_cone_paddle() raises:
    """The spin's moment on two bodies that both hang from other joints."""
    _run(
        "paddle", PADDLE, "", PADDLE, False, 60, 1.0, 1e-6, rows=True,
        cone=True, spin=True, kinds=["sb4", "cb4", "stick4", "slip4"],
    )


def test_cone_rows() raises:
    """Condim 1 and 3 on a tilted plane, `impratio` 1.7."""
    var xml = String(ROWS).replace('cone="pyramidal"', 'cone="elliptic"')
    _run(
        "rows, elliptic", xml, "", xml, False, 60, 1.0, 1e-5, rows=True,
        cone=True,
        kinds=["limit", "ps3", "pc3", "ps1", "pc1", "stick3", "slip3"],
    )


def test_cone_table() raises:
    var xml = elliptic(TABLE, 4)
    _run(
        "table, elliptic", xml, "", xml, False, 60, 1.0, 1e-5, rows=True,
        cone=True, spin=True,
        kinds=["pb4", "sb4", "sb1", "cb4", "cb1", "stick4", "slip4"],
    )


def test_cone_crates() raises:
    var xml = elliptic(CRATES, 3)
    _run(
        "crates, elliptic", xml, "", xml, False, 60, 1.0, 1e-5, rows=True,
        cone=True, kinds=["pb3", "pb1", "sb3", "cb3", "stick3", "slip3"],
    )
