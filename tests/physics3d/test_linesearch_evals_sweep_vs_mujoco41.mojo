"""The line search (`solver/line_search.mojo`) against MuJoCo 4.1's, by its counts.

    pixi run mojo run -I . tests/physics3d/test_linesearch_evals_sweep_vs_mujoco41.mojo

A search that takes other points reaches the same minimum, so the answer does not
tell two searches apart; the number of points does (see
`test_elliptic_linesearch_evals_vs_mujoco`, one scene, elliptic). Here: a heap of
boxes and capsules with joint limits and friction, thrown at the floor, for both
cones, `impratio` 1 and 20, and `ls_iterations` of 50, 4 and 2, where the search
ends on its budget (its results 3, 4 and 5) as often as on its threshold.

Every step starts from MuJoCo's own state and warm start, so a difference is that
step's. Compared: the Newton iterations, the evaluations of every step, and the
velocity after it. Needs MuJoCo 4.1 or later: 4.0's search is another one.

Two allowances, both measured (28 Dec 2026):
- A search that finds no better point ends the solve, and MuJoCo leaves before it
  records that search; ours counts it. So a step may have up to one budget more,
  if MuJoCo's own last record had not converged.
- With 4 points and `impratio` 20, MuJoCo's counts themselves move when its start
  moves by 1e-15 (12 or 24 evaluations for the same step). Such a step has no
  count to compare: 2 of the 480 differ there, and no more may.
"""

from std.math import abs
from std.python import Python, PythonObject
from std.testing import assert_true, TestSuite

from noeira.physics3d.fields import Model, Data, DynDims
from noeira.physics3d.parser.full_parser import parse_xml_full
from noeira.physics3d.parser.runtime_load import (
    dims_from_flat,
    build_model_runtime,
    spec_fields_runtime,
)
from noeira.physics3d.gpu.constants import (
    META_IDX_LS_EVAL,
    META_IDX_NEWTON_ITER,
)
from noeira.physics3d.studio.stepping import StudioIntegPyr, StudioIntegEll

comptime DT = DType.float64
comptime STEPS = 40


def _scene(cone: String, impratio: String, budget: Int) -> String:
    var s = String("<mujoco><option timestep=\"0.004\" cone=\"") + cone
    s += String("\" impratio=\"") + impratio + "\" ls_iterations=\"" + String(budget)
    s += String("\"><flag island=\"disable\"/></option><worldbody>")
    s += String("""<geom type="plane" size="5 5 .1"/>
    <body pos="0 0 .3" euler="10 20 0"><freejoint/>
      <geom type="box" size=".1 .08 .05" friction=".8 .02 .001"/>
      <body pos=".12 0 0"><joint type="hinge" axis="0 1 0" range="-40 30" limited="true" frictionloss=".2"/>
        <geom type="capsule" fromto="0 0 0 .2 0 0" size=".03"/></body></body>
    <body pos=".1 .05 .6" euler="0 40 10"><freejoint/>
      <geom type="box" size=".07 .07 .07" mass="8" friction=".3"/></body>
    <body pos="-.1 0 .8" euler="70 0 30"><freejoint/>
      <geom type="capsule" size=".05 .12" mass=".3"/></body>
  </worldbody></mujoco>""")
    return s^


def _counts(md: PythonObject) raises -> Tuple[Int, Int]:
    """MuJoCo's Newton iterations and evaluations of its last solve."""
    var n = Int(py=md.solver_niter[0])
    var e = 0
    for k in range(n):
        e += Int(py=md.solver[k].neval)
    return (n, e)


def _ended_on_a_failed_search(md: PythonObject, tol: Float64) raises -> Bool:
    var n = Int(py=md.solver_niter[0])
    if n == 0:
        return True
    var last = md.solver[n - 1]
    return Float64(py=last.improvement) > tol and Float64(py=last.gradient) > tol


def _same(ni: Int, ne: Int, budget: Int, tol: Float64, md: PythonObject) raises -> Bool:
    var c = _counts(md)
    if ni != c[0]:
        return False
    if ne == c[1]:
        return True
    return ne > c[1] and ne <= c[1] + budget and _ended_on_a_failed_search(md, tol)


def _mujocos_own_moves(
    mm: PythonObject, before: PythonObject, scratch: PythonObject, md: PythonObject
) raises -> Bool:
    """Whether MuJoCo's own counts change when its start moves by 1e-15."""
    var mujoco = Python.import_module("mujoco")
    var np = Python.import_module("numpy")
    var rng = np.random.default_rng(0)
    var c = _counts(md)
    for _ in range(32):
        _ = mujoco.mj_copyData(scratch, mm, before)
        np.multiply(scratch.qvel, rng.integers(-2, 3, mm.nv) * 1e-15 + 1.0, out=scratch.qvel)
        np.multiply(
            scratch.qacc_warmstart, rng.integers(-2, 3, mm.nv) * 1e-15 + 1.0,
            out=scratch.qacc_warmstart,
        )
        _ = mujoco.mj_step(mm, scratch)
        var o = _counts(scratch)
        if o[0] != c[0] or o[1] != c[1]:
            return True
    return False


def _sweep[ELL: Bool](impratio: String, budget: Int) raises:
    var mujoco = Python.import_module("mujoco")
    var cone = String("elliptic") if ELL else String("pyramidal")
    var xml = _scene(cone, impratio, budget)
    var mm = mujoco.MjModel.from_xml_string(xml)
    var md = mujoco.MjData(mm)
    md.qvel[2] = -9.0
    md.qvel[0] = 3.0
    md.qvel[9] = -12.0
    md.qvel[15] = -15.0
    md.qvel[17] = 6.0
    var fmd = parse_xml_full(xml, String("."))
    var dims = dims_from_flat(fmd, max_contacts=64, nmesh_verts=64)
    var m = Model[DT, DynDims](dims)
    build_model_runtime[DT](fmd, dims, m)
    var d = Data[DT, DynDims, 1](dims)
    var pyr = StudioIntegPyr(dims)
    var ell = StudioIntegEll(dims)
    var nq = dims.get_nq()
    var nv = dims.get_nv()
    var before = mujoco.MjData(mm)
    var scratch = mujoco.MjData(mm)
    var tol = Float64(py=mm.opt.tolerance)
    var loose = 0
    var ours = 0
    var theirs = 0
    var it_o = 0
    var it_m = 0
    var off = 0
    var at_budget = 0
    var worst = 0.0
    for _ in range(STEPS):
        for i in range(nq):
            d.qpos.data[i] = Scalar[DT](Float64(py=md.qpos[i]))
        for i in range(nv):
            d.qvel.data[i] = Scalar[DT](Float64(py=md.qvel[i]))
            d.qacc_warmstart.data[i] = Scalar[DT](Float64(py=md.qacc_warmstart[i]))
            d.qfrc.data[i] = Scalar[DT](0)
        _ = mujoco.mj_copyData(before, mm, md)
        comptime if ELL:
            ell.step["cpu"](d, m)
        else:
            pyr.step["cpu"](d, m)
        mujoco.mj_step(mm, md)
        var ne = Int(Float64(d.meta.data[META_IDX_LS_EVAL]))
        var ni = Int(Float64(d.meta.data[META_IDX_NEWTON_ITER]))
        var c = _counts(md)
        for k in range(c[0]):
            if Int(py=md.solver[k].neval) >= budget:
                at_budget += 1
        ours += ne
        theirs += c[1]
        it_o += ni
        it_m += c[0]
        if not _same(ni, ne, budget, tol, md):
            if _mujocos_own_moves(mm, before, scratch, md):
                loose += 1
            else:
                off += 1
        for i in range(nv):
            worst = max(worst, abs(Float64(d.qvel.data[i]) - Float64(py=md.qvel[i])))
    print(
        " ", cone, "impratio", impratio, "budget", budget, ": evaluations", ours, "/", theirs,
        "iterations", it_o, "/", it_m, "| at the budget", at_budget, "| steps that differ", off, "and where MuJoCo's own move", loose,
        "| worst |d qvel|", worst,
    )
    assert_true(theirs > 2 * STEPS, "the scene does not make the search work")
    if budget < 10:
        assert_true(at_budget > 0, "no search ended on its budget")
    assert_true(loose <= 2, "too many steps are taken for MuJoCo's own spread")
    assert_true(off == 0, "the search does not take MuJoCo's points")
    assert_true(worst < 1e-8, "the step is not MuJoCo's")


def _old() raises -> Bool:
    var parts = Python.import_module("mujoco").__version__.split(".")
    var old = 100 * atol(String(parts[0])) + atol(String(parts[1])) < 401
    if old:
        print("  NOT COMPARED: the search is 4.1's")
    return old


def test_pyramidal() raises:
    if _old():
        return
    for b in [50, 4, 2]:
        _sweep[False]("1", b)
        _sweep[False]("20", b)


def test_elliptic() raises:
    if _old():
        return
    for b in [50, 4, 2]:
        _sweep[True]("1", b)
        _sweep[True]("20", b)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
