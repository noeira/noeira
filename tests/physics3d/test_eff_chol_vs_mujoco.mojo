"""The smooth acceleration's preconditioner (`solver/eff_chol.mojo`) against
MuJoCo's own (`effChol`, read back from `d.efm_L` by
`eff_chol_ref.py`), on D0's towel fold with the SO-101 (`d0_fold_ref.py`,
D0's settings, islands off).

Both engines are stepped together for `STEPS` steps (the state agrees to
round-off there: `test_d0_fold_vs_mujoco`). Then, on the last step's
factor:
- `test_the_order_and_the_pattern_are_mujocos`:
  - the same 225 vertices;
  - each vertex at MuJoCo's position, both the compile-time order
    (`m.efmC_perm`) and the step's;
  - the blocked pattern entry for entry: `L`'s rows and columns, and the
    block transpose the numeric factor walks.
- `test_the_factor_is_mujocos`: `L`'s values within 1e-9 of MuJoCo's
  largest. The factor is assembled from this engine's `Mtilde`, with the
  pairs off the pattern lumped onto the diagonal.
  These two run under 4.0 only: since 4.1 MuJoCo's Newton solves the smooth
  acceleration by a Cholesky factor of the whole metric, and only when a step
  has no constraint. The answer is the same, which the rest checks.
- `test_a_step_with_a_row_skips_the_smooth_solve`: D0 has a constraint row
  on every step (the arm's dry friction), so none solves for `qacc_smooth`.
- `test_the_pcg_reaches_mujocos_qacc_smooth`: on `b = Mtilde *
  qacc_smooth` (MuJoCo's), the PCG returns MuJoCo's `qacc_smooth` to the
  scene's tolerance, in one iteration.
- `test_the_pcg_is_mj_effsolve`: at a tolerance of 1e-14, with the metric
  moved off its factor (several iterations; D0's own takes one), `solve_smooth` against `mj_effSolve`
  transcribed here on the same operator and preconditioner: the same
  iterations, the same `x` bit for bit.

Run with:
    pixi run mojo run -I . tests/physics3d/test_eff_chol_vs_mujoco.mojo
"""

from std.math import abs, sqrt
from std.python import Python, PythonObject
from std.testing import assert_true, TestSuite

from noeira.physics3d.fields import Model, Data, DynDims
from noeira.physics3d.types import ConeType
from noeira.physics3d.parser.full_parser import parse_xml_full
from noeira.physics3d.parser.expander import expand_mjcf, flexcomps_of_mjcf
from noeira.physics3d.parser.runtime_load import (
    dims_from_flat,
    build_model_runtime,
    spec_fields_runtime,
)
from noeira.physics3d.integrator.euler import EulerIntegrator
from noeira.physics3d.dynamics.actuation import apply_actions_fields
from noeira.physics3d.flex import FlexWorld, add_flexes

comptime DT = DType.float64
comptime S = Scalar[DT]
comptime STEPS: Int = 300
comptime TOL: Float64 = 1e-6
comptime ITERS: Int = 100


def _ints(o: PythonObject) raises -> List[Int]:
    var r = List[Int]()
    for k in range(Int(py=len(o))):
        r.append(Int(py=o[k]))
    return r^


def _nums(o: PythonObject) raises -> List[Float64]:
    var r = List[Float64]()
    for k in range(Int(py=len(o))):
        r.append(Float64(py=o[k]))
    return r^


def _differ(a: List[Int], b: List[Int]) -> Int:
    if len(a) != len(b):
        return max(len(a), len(b))
    var n = 0
    for i in range(len(a)):
        if a[i] != b[i]:
            n += 1
    return n


struct _Run(Movable):
    """Both engines after `STEPS` steps of D0's fold."""

    var ref_: PythonObject
    var qs: List[Float64]
    var integ: EulerIntegrator[
        DT, DynDims, ConeType.ELLIPTIC, 1, "newton", MAX_CONDIM=3, NOSLIP_ITER=0,
        CRBA_TREEWALK=True, FLEX=FlexWorld[DT], DISCRETE=True,
    ]

    def __init__(out self) raises:
        var sys = Python.import_module("sys")
        sys.path.insert(0, "tests/physics3d")
        var d0r = Python.import_module("d0_fold_ref")
        var ecr = Python.import_module("eff_chol_ref")
        var mujoco = Python.import_module("mujoco")
        var scene = String(py=d0r.scene_xml(TOL, ITERS))
        var opt_end = String('iterations="') + String(ITERS) + '"/>'
        assert_true(scene.count(opt_end) == 1, "the scene's <option> is not where it is expected")
        scene = scene.replace(opt_end, String('iterations="') + String(ITERS) + '"><flag island="disable"/></option>')
        var mm = mujoco.MjModel.from_xml_string(scene)
        var md = mujoco.MjData(mm)
        var tq = d0r.targets(mm)
        var ts = tq[0]
        var qs = tq[1]
        for j in range(6):
            md.qpos[j] = qs[0][j]
            md.ctrl[j] = qs[0][j]
        mujoco.mj_forward(mm, md)
        var nv = Int(py=mm.nv)
        var nq = Int(py=mm.nq)
        var flat = expand_mjcf(scene, String("."))
        var fmd = parse_xml_full(flat, String("."))
        var dims = dims_from_flat(fmd, max_contacts=2048, nmesh_verts=20000)
        assert_true(dims.get_nv() == nv and dims.get_nq() == nq, "the loaded model does not have MuJoCo's nq, nv")
        var m = Model[DT, DynDims](dims)
        build_model_runtime[DT](fmd, dims, m)
        var sf = spec_fields_runtime[DT](fmd, dims, m)
        var d = Data[DT, DynDims, 1](dims)
        self.integ = EulerIntegrator[
            DT, DynDims, ConeType.ELLIPTIC, 1, "newton", MAX_CONDIM=3, NOSLIP_ITER=0,
            CRBA_TREEWALK=True, FLEX=FlexWorld[DT], DISCRETE=True,
        ](dims)
        # ⚠ Set before the loops (filled at the end): Mojo 1.3 destroys an unset field when a nested loop in
        # `__init__` touches `self`, which frees garbage (noeira-docs
        # MOJO_1_3_MAX_26_8_UPGRADE.md §1).
        self.ref_ = PythonObject(None)
        self.qs = List[Float64]()
        var specs = flexcomps_of_mjcf(scene, String("."))
        add_flexes[DT, DynDims](self.integ.flex, specs, fmd, m, dims)
        var q0 = md.qpos.tolist()
        for i in range(nq):
            d.qpos.data[i] = S(Float64(py=q0[i]))
        for i in range(nv):
            d.qvel.data[i] = S(0)
        var act = List[S](length=6, fill=S(0))
        var h = Float64(py=mm.opt.timestep)
        for s in range(STEPS):
            var c = d0r.ctrl(Float64(s) * h, ts, qs)
            var ctrl = List[Float64]()
            for j in range(6):
                ctrl.append(Float64(py=c[j]))
                md.ctrl[j] = c[j]
            for i in range(nv):
                d.qfrc.data[i] = S(0)
            apply_actions_fields[DT](sf, d, ctrl, act, fmd.timestep)
            self.integ.flex.apply_passive[DynDims, 1](d)
            self.integ.step["cpu"](d, m)
            mujoco.mj_step(mm, md)
        var worst = 0.0
        var mq = md.qpos.tolist()
        for i in range(nq):
            worst = max(worst, abs(Float64(d.qpos.data[i]) - Float64(py=mq[i])))
        print("  after", STEPS, "steps: max |qpos - MuJoCo's|", worst)
        assert_true(worst < 1e-10, "the two runs are not at round-off: nothing below is comparable")
        # Since 4.1 a constrained `discrete` Newton step leaves `qacc_smooth` at 0
        # and does not build the factor; this computes the last step's.
        mujoco.mj_fwdAcceleration(mm, md)
        var parts = mujoco.__version__.split(".")
        if 100 * atol(String(parts[0])) + atol(String(parts[1])) < 401:
            self.ref_ = ecr.decode(mm, md)
        self.qs = _nums(md.qacc_smooth.tolist())


def test_the_order_and_the_pattern_are_mujocos() raises:
    var run = _Run()
    if run.ref_ is PythonObject(None):
        print("  NOT COMPARED: since 4.1 Newton factors the whole metric, with another pattern")
        return
    ref e = run.integ.flex.spm[].eff
    assert_true(run.integ.flex.spm[].eff_on, "the cover was not analysed")
    var r = run.ref_
    assert_true(Float64(py=r["status"]) == 1.0, "MuJoCo's factor is not full-rank")
    var nb = Int(py=r["nb"])
    print("  vertices", e.nb, "(MuJoCo", nb, ") nL", len(e.colind), "(MuJoCo", Int(py=r["nL"]), ")")
    assert_true(e.nb == nb, "the number of covered vertices")
    assert_true(_differ(e.dof0, _ints(r["dofid"])) == 0, "the covered vertices")
    var order = _ints(r["order"])
    var off = 0
    for k in range(nb):
        if order[e.perm[k]] != e.dof0[k]:
            off += 1
    print("  vertices off MuJoCo's compile-time order:", off)
    assert_true(off == 0, "the order is not MuJoCo's")
    assert_true(_differ(e.perm, _ints(r["perm"])) == 0, "the step's order is not MuJoCo's")
    var nd = (
        _differ(e.rownnz, _ints(r["rownnz"])) + _differ(e.rowadr, _ints(r["rowadr"]))
        + _differ(e.colind, _ints(r["colind"])) + _differ(e.btadr, _ints(r["btadr"]))
        + _differ(e.btrow, _ints(r["btrow"])) + _differ(e.btoff, _ints(r["btoff"]))
    )
    print("  pattern entries that differ:", nd)
    assert_true(nd == 0, "the blocked pattern is not MuJoCo's")


def test_the_factor_is_mujocos() raises:
    var run = _Run()
    if run.ref_ is PythonObject(None):
        print("  NOT COMPARED: since 4.1 Newton factors the whole metric, with another pattern")
        return
    # (the run itself never builds it: `test_a_step_with_a_row_skips_the_smooth_solve`)
    var zero = List[Float64](length=len(run.qs), fill=0.0)
    var z = List[Float64]()
    _ = run.integ.flex.spm[].solve_smooth(zero, z, TOL, ITERS)
    ref e = run.integ.flex.spm[].eff
    assert_true(run.integ.flex.spm[].eff_ok, "the factor is not full-rank")
    var r = run.ref_
    var L = _nums(r["L"])
    assert_true(len(L) == len(e.L), "the factor's size")
    var worst = 0.0
    var scale = 0.0
    for k in range(len(L)):
        worst = max(worst, abs(e.L[k] - L[k]))
        scale = max(scale, abs(L[k]))
    print("  lumped pairs", len(e.lump_a), "| max |L - MuJoCo's|", worst, "max |L|", scale)
    assert_true(len(e.lump_a) > 0, "D0 must lump pairs off the pattern")
    assert_true(worst <= 1e-9 * scale, "the factor's values are not MuJoCo's")


def test_a_step_with_a_row_skips_the_smooth_solve() raises:
    """MuJoCo 4.2's `mj_effSkipQaccSmooth`: the arm's dry friction gives D0 a
    row on every step, so no step solves for `qacc_smooth`."""
    var run = _Run()
    ref spm = run.integ.flex.spm[]
    print("  smooth solves", spm.smooth_solves, "exact", spm.smooth_exact,
          "PCG iterations", spm.smooth_iters)
    assert_true(spm.smooth_solves == 0, "a step with a constraint row solved for qacc_smooth")


def test_the_pcg_reaches_mujocos_qacc_smooth() raises:
    var run = _Run()
    var b = List[Float64]()
    run.integ.flex.spm[].mul(run.qs, b)
    var x = List[Float64]()
    var it = run.integ.flex.spm[].solve_smooth(b, x, TOL, ITERS)
    var dn = 0.0
    var qn = 0.0
    for i in range(len(x)):
        dn += (x[i] - run.qs[i]) * (x[i] - run.qs[i])
        qn += run.qs[i] * run.qs[i]
    print("  iterations", it, "| |x - qacc_smooth| / |qacc_smooth|", sqrt(dn / qn))
    assert_true(run.integ.flex.spm[].smooth_exact == 0, "the smooth solve fell back to the exact factor")
    # D0's preconditioner is close enough to `Mtilde` that the solve ends in
    # one iteration at its tolerance (a wrong block of it takes several)
    assert_true(it == 1, "the smooth solve takes one PCG iteration on D0")
    assert_true(sqrt(dn / qn) <= TOL, "the PCG did not reach the tolerance")


def _off_its_factor(mut run: _Run) raises:
    """Build the last step's factor, then move the metric's diagonal by 0, 20
    or 40 %, so that the PCG has work: D0's factor is exact (since 4.2's
    bending no pair is lumped), and one iteration would test little."""
    ref spm = run.integ.flex.spm[]
    var zero = List[Float64](length=len(run.qs), fill=0.0)
    var z = List[Float64]()
    _ = spm.solve_smooth(zero, z, TOL, ITERS)
    assert_true(spm.eff_ok, "the factor is not full-rank")
    for i in range(spm.n):
        for q in range(spm.op[i], spm.op[i + 1]):
            if Int(spm.oc[q]) == i:
                spm.ov[q] *= 1.0 + 0.2 * Float64(i % 3)


def test_a_zero_tolerance_ends() raises:
    """At a tolerance of 0 the PCG stops at round-off, with a finite answer
    (4.1, `6c5d58cf9`: it ran to its cap, or divided 0 by 0). On the right-hand
    side of the next test, which takes several iterations."""
    var run = _Run()
    _off_its_factor(run)
    ref spm = run.integ.flex.spm[]
    var n = len(run.qs)
    var b = List[Float64]()
    spm.mul(run.qs, b)
    for i in range(n):
        b[i] += 1e-3 * Float64((i * 7) % 5 - 2)
    var want = List[Float64]()
    var it14 = spm.solve_smooth(b, want, 1e-14, ITERS)
    var x = List[Float64]()
    var it = spm.solve_smooth(b, x, 0.0, 1000)
    var dn = 0.0
    var qn = 0.0
    for i in range(n):
        dn += (x[i] - want[i]) * (x[i] - want[i])
        qn += want[i] * want[i]
    # a residual of 0 from the start
    var zero = List[Float64](length=n, fill=0.0)
    var z = List[Float64]()
    _ = spm.solve_smooth(zero, z, 0.0, 1000)
    var zn = 0.0
    for i in range(n):
        zn = max(zn, abs(z[i]))
    print("  iterations at tolerance 0:", it, "(at 1e-14:", it14, ") | relative distance", sqrt(dn / qn))
    assert_true(it >= it14 and it < 50, "the PCG ran on at a tolerance of 0")
    assert_true(sqrt(dn / qn) < 1e-12, "the PCG's answer at a tolerance of 0")
    assert_true(zn == 0.0, "the answer to 0 is 0")


def _dot(a: List[Float64], b: List[Float64]) -> Float64:
    var s = 0.0
    for i in range(len(a)):
        s += a[i] * b[i]
    return s


def test_the_pcg_is_mj_effsolve() raises:
    var run = _Run()
    _off_its_factor(run)
    ref spm = run.integ.flex.spm[]
    var n = len(run.qs)
    var b = List[Float64]()
    spm.mul(run.qs, b)
    for i in range(n):
        b[i] += 1e-3 * Float64((i * 7) % 5 - 2)
    var x = List[Float64]()
    var it = spm.solve_smooth(b, x, 1e-14, ITERS)
    # mj_effSolve (engine_metric.c), on the same products
    var r = b.copy()
    var xr = List[Float64](length=n, fill=0.0)
    var tol = 1e-14 * 1e-14 * _dot(r, r)
    var z = List[Float64](length=n, fill=0.0)
    spm.eff.apply(r, z)
    var p = z.copy()
    var rz = _dot(r, z)
    var ap = List[Float64]()
    var itr = 0
    for k in range(ITERS):
        itr = k + 1
        spm.mul(p, ap)
        var pap = _dot(p, ap)
        if pap <= 0.0:
            break
        var alpha = rz / pap
        for i in range(n):
            xr[i] += alpha * p[i]
            r[i] -= alpha * ap[i]
        if _dot(r, r) < tol:
            break
        spm.eff.apply(r, z)
        var rznew = _dot(r, z)
        for i in range(n):
            p[i] = z[i] + p[i] * (rznew / rz)
        rz = rznew
    var nd = 0
    for i in range(n):
        if x[i] != xr[i]:
            nd += 1
    print("  iterations", it, "(transcription", itr, ") | entries of x that differ:", nd)
    assert_true(it >= 5, "the tolerance must take more than one iteration")
    assert_true(it == itr and nd == 0, "solve_smooth is not mj_effSolve")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
