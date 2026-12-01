"""A 2D flex (a towel) stepped under `discrete`, against MuJoCo 4.0.1.

WHAT IS HELD

A towel (`flexcomp type="grid" dim="2"`, membrane and bending), deformed and
moving, falls in the air under `integrator="discrete"` with Newton: every
step's vertex positions and velocities against MuJoCo's, in both cones (no
contact here, so the cone only selects the Newton leg).

What it holds together: the shell's force (`flex/shell.mojo`, its own gate
is `test_flex_shell_vs_mujoco`) and its stiffness IN THE METRIC: `FlexWorld`
hands `(h^2 + h damping) K` to the sparse metric as entries and `-h K qvel`
as the start's shift (`metric_shift`), MuJoCo's `efm_K` and `efm_c`.

The model is MuJoCo's compiled one, written out as plain bodies on slides for
our loader; the shell's arrays are MuJoCo's compiled ones.

NON-VACUITY. MuJoCo's own Euler on the same scene must end elsewhere (it
blows up on a cloth: the metric is what holds it), and the towel must
deform: its edges' lengths must move off the rest lengths by a measured
amount.

Run with:
    pixi run mojo run -I . tests/physics3d/test_flex_shell_step_vs_mujoco.mojo
"""

from std.math import abs
from std.python import Python, PythonObject
from std.testing import assert_true, TestSuite

from noeira.physics3d.fields import Data, Model, DynDims
from noeira.physics3d.types import ConeType
from noeira.physics3d.parser.full_parser import parse_xml_full
from noeira.physics3d.parser.runtime_load import (
    dims_from_flat, build_model_runtime, spec_fields_runtime,
)
from noeira.physics3d.integrator.euler import EulerIntegrator
from noeira.physics3d.flex import FlexWorld, FlexShell, ShellBody

comptime DT = DType.float64
comptime S = Scalar[DT]

comptime PY = String("""
import numpy as np
def verts_of(m):
    nv = int(m.flex_vertnum[0])
    return [int(b) for b in m.flex_vertbodyid[:nv]]
def plain_xml(m, cone):
    vb = set(verts_of(m))
    o = m.opt
    s = ('<mujoco>\\\\n  <option timestep="%r" integrator="Euler" cone="%s" gravity="%r %r %r"'
         ' tolerance="%r" iterations="%d"/>\\\\n  <worldbody>\\\\n') % (
        float(o.timestep), cone, float(o.gravity[0]), float(o.gravity[1]), float(o.gravity[2]),
        float(o.tolerance), int(o.iterations))
    for b in range(1, m.nbody):
        p = m.body_pos[b]; i = m.body_inertia[b]
        assert b in vb
        s += '    <body pos="%r %r %r">\\\\n      <inertial pos="0 0 0" mass="%r" diaginertia="%r %r %r"/>\\\\n' % (
            float(p[0]), float(p[1]), float(p[2]), float(m.body_mass[b]), float(i[0]), float(i[1]), float(i[2]))
        s += ('      <joint type="slide" axis="1 0 0"/>\\\\n      <joint type="slide" axis="0 1 0"/>\\\\n'
              '      <joint type="slide" axis="0 0 1"/>\\\\n    </body>\\\\n')
    return s + '  </worldbody>\\\\n</mujoco>\\\\n'
def assumptions(m):
    vb = np.array(verts_of(m)); n = len(vb)
    return bool(m.nflex == 1 and m.flex_dim[0] == 2 and m.flex_interp[0] == 0 and m.ngeom == 0
                and m.nv == 3 * n and m.nq == m.nv and m.nbody == n + 1
                and np.all(vb == np.arange(1, n + 1)) and np.all(m.body_parentid[1:] == 0)
                and np.all(m.jnt_type == 2) and np.allclose(m.jnt_axis.reshape(-1, 3, 3), np.eye(3))
                and np.all(m.body_quat[1:] == np.array([1.0, 0, 0, 0])) and np.all(m.body_ipos[1:] == 0)
                and np.all(m.qpos0 == 0) and np.all(m.dof_damping == 0) and np.all(m.jnt_stiffness == 0)
                and np.all(m.dof_armature == 0))
""")

# Measured with the routines in place, both sides at tolerance 1e-14, over
# 300 steps: positions 1.1e-14 to 1.8e-14, velocities 1.1e-13 to 2.4e-13.
comptime TOL: Float64 = 2e-12


def _floats(o: PythonObject) raises -> List[S]:
    var n = Int(py=o.size)
    var l = o.flatten().tolist()
    var out = List[S](capacity=n)
    for i in range(n):
        out.append(S(Float64(py=l[i])))
    return out^


def _ints(o: PythonObject) raises -> List[Int]:
    var n = Int(py=o.size)
    var l = o.flatten().tolist()
    var out = List[Int](capacity=n)
    for i in range(n):
        out.append(Int(py=l[i]))
    return out^


def _towel(n: Int, elastic2d: String, damping: String) -> String:
    var sp = 0.14 / Float64(n - 1)
    return (
        String('<flexcomp type="grid" count="') + String(n) + " " + String(n) + ' 1" spacing="'
        + String(sp) + " " + String(sp) + " " + String(sp)
        + '" pos="0 0 0.5" dim="2" radius=".002" mass="0.0075" name="towel">'
        + '<elasticity young="1e6" poisson="0.3" thickness="3e-4" damping="' + damping
        + '" elastic2d="' + elastic2d + '"/><contact selfcollide="none"/></flexcomp>'
    )


def _case[CONE: Int](
    label: String, n: Int, elastic2d: String, steps: Int,
    damping: String = "1e-2", h: String = "2e-3", tolerance: String = "1e-14",
    tol: Float64 = TOL, at_least: Float64 = 0.0,
) raises:
    var mujoco = Python.import_module("mujoco")
    var np = Python.import_module("numpy")
    var ns = Python.dict()
    _ = Python.evaluate("exec")(PY, ns)
    var cone = String("pyramidal")
    comptime if CONE == ConeType.ELLIPTIC:
        cone = String("elliptic")
    var scene = (
        String('<mujoco>\n  <option solver="Newton" timestep="') + h + '" integrator="INTEGRATOR" cone="' + cone
        + '" tolerance="' + tolerance + '" iterations="500"/>\n  <worldbody>\n    '
        + _towel(n, elastic2d, damping) + '\n  </worldbody>\n</mujoco>\n'
    )
    var mm = mujoco.MjModel.from_xml_string(scene.replace("INTEGRATOR", "discrete"))
    var md = mujoco.MjData(mm)
    var me_ = mujoco.MjModel.from_xml_string(scene.replace("INTEGRATOR", "Euler"))
    var de_ = mujoco.MjData(me_)
    assert_true(Bool(py=ns["assumptions"](mm)), "MuJoCo's compiled towel is not what this fixture assumes")
    var nvert = Int(py=mm.flex_vertnum[0])
    var nv = Int(py=mm.nv)

    var xml = String(py=ns["plain_xml"](mm, cone))
    var fmd = parse_xml_full(xml, String("."))
    var dims = dims_from_flat(fmd, max_contacts=8, nmesh_verts=8)
    assert_true(dims.get_nv() == nv, "the plain model does not have MuJoCo's nv")
    var m = Model[DT, DynDims](dims)
    build_model_runtime[DT](fmd, dims, m)
    var sf = spec_fields_runtime[DT](fmd, dims, m)
    var d = Data[DT, DynDims, 1](dims)

    var ne = Int(py=mm.flex_edgenum[0])
    var nel = Int(py=mm.flex_elemnum[0])
    var stiff = List[S]()
    if Int(py=mm.flex_stiffnessadr[0]) >= 0:
        var k = _floats(mm.flex_stiffness)
        if k[0] != S(0):
            for t in range(nel):
                for q in range(6):
                    stiff.append(k[21 * t + q])
    var bend = List[S]()
    if Int(py=mm.flex_bendingadr[0]) >= 0:
        bend = _floats(mm.flex_bending)
    var shell = FlexShell[DT](
        nvert, _ints(mm.flex_elem), _ints(mm.flex_elemedge), _ints(mm.flex_edge),
        _ints(mm.flex_edgeflap), stiff^, bend^, _floats(mm.flexedge_length0),
        S(Float64(py=mm.flex_damping[0])),
    )
    var qadr = List[Int]()
    var dofadr = List[Int]()
    for i in range(nvert):
        qadr.append(3 * i)
        dofadr.append(3 * i)
    var vert0 = List[S]()
    var bp = _floats(mm.body_pos)
    for i in range(nvert):
        for r in range(3):
            vert0.append(bp[3 * (i + 1) + r])
    var integ = EulerIntegrator[
        DT, DynDims, CONE, 1, "newton", MAX_CONDIM=3, NOSLIP_ITER=0,
        CRBA_TREEWALK=True, FLEX=FlexWorld[DT], DISCRETE=True,
    ](dims)
    integ.flex.add_shell(ShellBody[DT](shell^, vert0^, qadr^, dofadr^, S(Float64(py=mm.opt.timestep))))

    # deformed and moving: a few mm of noise, a spin and a kick
    var rng = np.random.default_rng(7)
    var q0 = rng.standard_normal(nv) * 0.002
    var v0 = rng.standard_normal(nv) * 0.05
    var q0l = q0.tolist()
    var v0l = v0.tolist()
    md.qpos[:] = q0
    md.qvel[:] = v0
    de_.qpos[:] = q0
    de_.qvel[:] = v0
    for i in range(nv):
        d.qpos.data[i] = sf.qpos0.data[i] + S(Float64(py=q0l[i]))
        d.qvel.data[i] = S(Float64(py=v0l[i]))

    var l0 = _floats(mm.flexedge_length0)
    var worst_q = 0.0
    var worst_v = 0.0
    var first_bad = -1
    var euler_apart = 0.0
    var most_strain = 0.0
    for s in range(steps):
        for i in range(nv):
            d.qfrc.data[i] = S(0)
        integ.flex.apply_passive[DynDims, 1](d)
        integ.step["cpu"](d, m)
        mujoco.mj_step(mm, md)
        mujoco.mj_step(me_, de_)
        var mq = md.qpos.flatten().tolist()
        var mv = md.qvel.flatten().tolist()
        var eq_ = de_.qpos.flatten().tolist()
        for i in range(nv):
            var de = abs(Float64(py=mq[i]) - Float64(py=eq_[i]))
            if not (de <= euler_apart):
                euler_apart = de
            var eq = abs(Float64(d.qpos.data[i]) - Float64(py=mq[i]))
            var ev = abs(Float64(d.qvel.data[i]) - Float64(py=mv[i]))
            if eq > worst_q:
                worst_q = eq
            if ev > worst_v:
                worst_v = ev
            if first_bad < 0 and (eq > tol or ev > tol):
                first_bad = s
        var ll = md.flexedge_length.flatten().tolist()
        for e in range(ne):
            var st = abs(Float64(py=ll[e]) / Float64(l0[e]) - 1.0)
            if st > most_strain:
                most_strain = st
    print(" ", label, cone, "| steps", steps, "| worst |d qpos|", worst_q, " worst |d qvel|", worst_v,
          "| first step past the bound", first_bad)
    print("    largest edge strain", most_strain, "| MuJoCo's Euler ends this far from its discrete:", euler_apart,
          "| metric entries", len(integ.flex.ment_i))
    assert_true(not (euler_apart <= 1e3 * TOL), "Euler and discrete are the same motion: the metric is not exercised")
    assert_true(most_strain > 1e-3, "the towel hardly deformed")
    assert_true(worst_q <= tol, "the vertices' positions are not MuJoCo's")
    assert_true(worst_v <= tol, "the vertices' velocities are not MuJoCo's")
    if at_least > 0.0:
        assert_true(
            worst_v >= at_least,
            "closer to MuJoCo than its own conjugate gradient's residual: has its solve changed?",
        )


def test_falling_towel_elliptic() raises:
    print("--- shell under discrete: a towel in the air ---")
    _case[ConeType.ELLIPTIC]("7x7 both", 7, "both", 300)


def test_falling_towel_pyramidal() raises:
    _case[ConeType.PYRAMIDAL]("7x7 both", 7, "both", 300)


def test_membrane_alone() raises:
    _case[ConeType.ELLIPTIC]("7x7 stretch", 7, "stretch", 300)


def test_bending_alone() raises:
    _case[ConeType.ELLIPTIC]("7x7 bend", 7, "bend", 300)


def test_at_mujocos_default_tolerance() raises:
    """Both sides at `tolerance="1e-8"`. MuJoCo then stops its conjugate
    gradient for `qacc_smooth` (`mj_effSolve`) at a relative residual of
    1e-8, where this engine solves the same system directly. Measured: the
    two end 3.892082478e-08 apart in velocity, and MuJoCo at 1e-8 ends
    3.892082523e-08 from MuJoCo at 1e-14 (`tol_third.py` in the D4 notes;
    MuJoCo at 1e-14 against itself with one ulp on a velocity: 0): the
    whole gap is MuJoCo's stopping rule. Held within 1e-6, and above 1e-9,
    so that a MuJoCo whose solve became exact, or a change here that made
    the two agree by accident, is seen."""
    _case[ConeType.ELLIPTIC](
        "9x9 both, tolerance 1e-8", 9, "both", 200, tolerance="1e-8", tol=1e-6, at_least=1e-9,
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
