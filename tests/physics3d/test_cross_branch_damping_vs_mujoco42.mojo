"""A servo on a tendon across branches is damped explicitly, as in MuJoCo 4.2.

    pixi run mojo run -I . tests/physics3d/test_cross_branch_damping_vs_mujoco42.mojo

MuJoCo 4.2 (`5a4880ce3`) leaves the velocity derivative of an actuator out of
`qDeriv` when its tendon's dofs are on several branches. Before, the diagonal of
`kv * moment' moment` stayed in, without the coupling, and acted as inertia.

  1. The flag (`ACT_IDX_ACROSS`) against the rule read from MuJoCo's own
     `ten_J_colind`, on random trees with fixed and spatial tendons.
  2. 100 steps against `mj_step`: across branches by a fixed tendon, by a
     spatial one, with a servo at its `forcerange`, beside a joint at its
     `actuatorfrcrange` (the damping is then summed a second time), and on one
     chain, where nothing changes.

Under a MuJoCo older than 4.2 the rollouts are printed and not compared.
"""

from std.math import abs
from std.python import Python, PythonObject
from std.testing import assert_true, TestSuite

from noeira.physics3d.parser.full_parser import parse_xml_full
from noeira.physics3d.parser.expander import expand_mjcf
from noeira.physics3d.parser.runtime_load import (
    dims_from_flat, build_model_runtime, spec_fields_runtime,
)
from noeira.physics3d.fields import Data, Model, DynDims
from noeira.physics3d.fields.dynamics_scratch import DynamicsScratch
from noeira.physics3d.dynamics.actuation import apply_actions_fields
from noeira.physics3d.dynamics.pose_transmission import apply_pose_transmission
from noeira.physics3d.studio.stepping import StudioImpFastPyr
from noeira.physics3d.gpu.constants import MODEL_ACTUATOR_SIZE, ACT_IDX_ACROSS

comptime DT = DType.float64

comptime HELPER = """
import random
import numpy as np
import mujoco

VERSION = tuple(int(x) for x in mujoco.__version__.split('.')[:2])


def random_tree(seed):
    '''A random tree and six tendons over it, one servo on each.'''
    r = random.Random(seed)
    n = r.randint(3, 9)
    parent = [-1] + [r.randint(-1, k - 1) for k in range(1, n)]
    # Bodies without a joint, so that a chain can pass through a weld. The
    # first two keep one: a fixed tendon needs a joint to hold.
    jointed = [k < 2 or r.random() < 0.75 for k in range(n)]

    def body(k):
        s = f'<body name="b{k}" pos="{0.1 + 0.05 * k} {0.07 * k} 0.1">'
        if jointed[k]:
            s += f'<joint name="j{k}" type="hinge" axis="0 1 0"/>'
            if r.random() < 0.3:
                s += f'<joint name="i{k}" type="slide" axis="1 0 0"/>'
        s += '<geom type="sphere" size="0.03" contype="0" conaffinity="0"/>'
        s += f'<site name="s{k}" pos="0 0.02 0.03"/>'
        s += ''.join(body(c) for c in range(n) if parent[c] == k)
        return s + '</body>'

    world = '<site name="sw" pos="0 0 2"/>'
    world += ''.join(body(k) for k in range(n) if parent[k] == -1)
    joints = [f'j{k}' for k in range(n) if jointed[k]]
    ten, act = '', ''
    for t in range(6):
        if t < 3:
            pick = r.sample(joints, r.randint(1, min(3, len(joints))))
            ten += f'<fixed name="t{t}">'
            ten += ''.join(f'<joint joint="{j}" coef="{r.choice([1, -0.5, 0])}"/>'
                           for j in pick) + '</fixed>'
        else:
            pick = r.sample([f's{k}' for k in range(n)] + ['sw'],
                            r.randint(2, 3))
            ten += f'<spatial name="t{t}">'
            ten += ''.join(f'<site site="{s}"/>' for s in pick) + '</spatial>'
        act += f'<position name="a{t}" tendon="t{t}" kp="1" kv="1"/>'
    return (f'<mujoco><option integrator="implicitfast"/><worldbody>{world}'
            f'</worldbody><tendon>{ten}</tendon><actuator>{act}</actuator></mujoco>')


def across(xml):
    '''isSingleChain, negated, on the compiled model's own dof lists.'''
    m = mujoco.MjModel.from_xml_string(xml)
    out = []
    for t in range(m.ntendon):
        a = m.ten_J_rowadr[t]
        dofs = sorted(set(int(x) for x in m.ten_J_colind[a:a + m.ten_J_rownnz[t]]))
        bad = 0
        d = dofs[-1] if dofs else 0
        for c in reversed(dofs[:-1]):
            while d > c:
                d = int(m.dof_parentid[d])
            if d < c:
                bad = 1
                break
        out.append(bad)
    return out


def rollout(xml, ctrl, steps):
    '''qpos after each step, and the same with the servos' kv in the diagonal.'''
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    d.ctrl[:] = list(ctrl)
    out = []
    for _ in range(steps):
        mujoco.mj_step(m, d)
        out.append([float(x) for x in d.qpos])
    return out
"""

comptime HEAD = """<mujoco><compiler angle="radian"/>
<option timestep="0.004" integrator="implicitfast" gravity="0 0 -9.81"/>
<default><geom contype="0" conaffinity="0"/></default>
"""

# Two fingers of one palm, which itself hangs from a hinge.
comptime FINGERS = """<worldbody>
  <site name="above" pos="0 0 1.5"/>
  <body name="palm" pos="0 0 1"><joint name="wrist" type="hinge" axis="0 1 0" damping="0.05"/>
    <geom type="box" size=".05 .05 .03" mass=".5"/>
    <body name="fa" pos="0 .06 0"><joint name="ja" type="hinge" axis="0 1 0" damping="0.01"/>
      <geom type="capsule" fromto="0 0 0 .1 0 0" size=".01" mass=".1"/>
      <site name="sa" pos=".1 0 0"/>
      <body name="ta" pos=".1 0 0"><joint name="ka" type="hinge" axis="0 1 0" damping="0.01"/>
        <geom type="capsule" fromto="0 0 0 .06 0 0" size=".01" mass=".05"/></body></body>
    <body name="fb" pos="0 -.06 0"><joint name="jb" type="hinge" axis="0 1 0" damping="0.01"/>
      <geom type="capsule" fromto="0 0 0 .1 0 0" size=".01" mass=".1"/>
      <site name="sb" pos=".1 0 .02"/></body>
  </body></worldbody>
"""


def _py() raises -> PythonObject:
    return Python.evaluate(HELPER, file=True)


def _ours(
    xml: String, ctrl: List[Float64], steps: Int
) raises -> List[List[Float64]]:
    var fmd = parse_xml_full(expand_mjcf(xml, String("")), String(""))
    var dims = dims_from_flat(fmd, max_contacts=8, nmesh_verts=0)
    var m = Model[DT, DynDims](dims)
    build_model_runtime[DT](fmd, dims, m)
    var sf = spec_fields_runtime[DT](fmd, dims, m)
    var d = Data[DT, DynDims, 1](dims)
    for i in range(dims.get_nq()):
        d.qpos.data[i] = sf.qpos0.data[i]
    for i in range(dims.get_nv()):
        d.qvel.data[i] = Scalar[DT](0)
    var act = List[Scalar[DT]](length=max(1, dims.get_nact()), fill=0)
    var sc = DynamicsScratch[DT, DynDims, 1](dims)
    var integ = StudioImpFastPyr(dims)
    var out = List[List[Float64]]()
    for _ in range(steps):
        apply_actions_fields[DT](sf, d, ctrl, act, fmd.timestep)
        apply_pose_transmission[DT](sf, m, d, sc, ctrl, act, fmd.timestep)
        integ.step["cpu"](d, m)
        var q = List[Float64]()
        for i in range(dims.get_nq()):
            q.append(Float64(d.qpos.data[i]))
        out.append(q^)
    return out^


def _compare(
    label: String, body: String, ctrl: List[Float64], tol: Float64
) raises:
    var py = _py()
    var xml = String(HEAD) + body + "</mujoco>"
    comptime STEPS = 100
    var pc = Python.list()
    for i in range(len(ctrl)):
        pc.append(ctrl[i])
    var want = py.rollout(xml, pc, STEPS)
    var got = _ours(xml, ctrl, STEPS)
    var worst1 = 0.0
    var worst = 0.0
    var moved = 0.0
    for s in range(STEPS):
        for i in range(len(got[s])):
            var w = Float64(py=want[s][i])
            var e = abs(got[s][i] - w)
            worst = max(worst, e)
            moved = max(moved, abs(w))
            if s == 0:
                worst1 = max(worst1, e)
    print("  ", label, "| worst |d qpos| after 1 step", worst1, ", over", STEPS,
          "steps", worst, "| moved", moved)
    assert_true(moved > 0.05, label + ": the scene does not move")
    if Bool(py=py.VERSION < Python.tuple(4, 2)):
        return
    assert_true(
        worst < tol, label + ": " + String(worst) + " from MuJoCo's rollout"
    )


def test_the_flag_is_mujocos_rule() raises:
    print("=== which tendons are across branches, on 300 random trees ===")
    var py = _py()
    # Until 4.1 a spatial tendon's dof list went up to the world.
    var spatial_too = not Bool(py=py.VERSION < Python.tuple(4, 1))
    var n = 0
    var n_across = 0
    var n_spatial_across = 0
    for seed in range(300):
        var xml = String(py=py.random_tree(seed))
        var want = py.across(xml)
        var fmd = parse_xml_full(expand_mjcf(xml, String("")), String(""))
        var dims = dims_from_flat(fmd, max_contacts=8, nmesh_verts=0)
        var m = Model[DT, DynDims](dims)
        build_model_runtime[DT](fmd, dims, m)
        var sf = spec_fields_runtime[DT](fmd, dims, m)
        for t in range(6 if spatial_too else 3):
            var w = Int(py=want[t])
            var g = Int(
                sf.actuators.data[t * MODEL_ACTUATOR_SIZE + ACT_IDX_ACROSS]
            )
            n += 1
            n_across += w
            if t >= 3:
                n_spatial_across += w
            assert_true(
                g == w,
                "seed " + String(seed) + ", tendon " + String(t) + ": ours "
                + String(g) + ", MuJoCo's dof list says " + String(w) + "\n" + xml,
            )
    print("  ", n, "tendons,", n_across, "across branches, of them",
          n_spatial_across, "spatial")
    assert_true(n_across > 100 and n - n_across > 100, "one side is empty")
    assert_true(
        not spatial_too or n_spatial_across > 50, "no spatial tendon is across"
    )


def test_rollouts() raises:
    print("=== 100 steps against mj_step ===")
    _compare(
        "fixed tendon, two fingers",
        String(FINGERS) + """<tendon><fixed name="t"><joint joint="ja" coef="1"/>
        <joint joint="jb" coef="-1"/></fixed></tendon>
        <actuator><position tendon="t" kp="0.4" kv="0.02"/></actuator>""",
        [0.5], 1e-10,
    )
    _compare(
        "the same at its force range",
        String(FINGERS) + """<tendon><fixed name="t"><joint joint="ja" coef="1"/>
        <joint joint="jb" coef="-1"/></fixed></tendon>
        <actuator><position tendon="t" kp="0.4" kv="0.02" forcerange="-.05 .05"/></actuator>""",
        [0.5], 1e-10,
    )
    _compare(
        "beside a joint at its actuator force range",
        String(FINGERS).replace(
            'name="wrist" type="hinge"',
            'name="wrist" type="hinge" actuatorfrcrange="-.02 .02"',
        ) + """<tendon><fixed name="t"><joint joint="ja" coef="1"/>
        <joint joint="jb" coef="-1"/></fixed></tendon>
        <actuator><position tendon="t" kp="0.4" kv="0.02"/>
        <position joint="wrist" kp="5" kv="0.5"/><position joint="ka" kp=".1" kv="0.01"/></actuator>""",
        [0.5, 0.4, 0.2], 1e-10,
    )
    _compare(
        "spatial tendon between the fingertips",
        String(FINGERS) + """<tendon><spatial name="t"><site site="sa"/>
        <site site="sb"/></spatial></tendon>
        <actuator><position tendon="t" kp="20" kv="1"/></actuator>""",
        [0.05], 1e-10,
    )
    _compare(
        "fixed tendon along one finger",
        String(FINGERS) + """<tendon><fixed name="t"><joint joint="wrist" coef="1"/>
        <joint joint="ja" coef="1"/><joint joint="ka" coef="-0.5"/></fixed></tendon>
        <actuator><position tendon="t" kp="0.4" kv="0.02"/></actuator>""",
        [0.5], 1e-10,
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
