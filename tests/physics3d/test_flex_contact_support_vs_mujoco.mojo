"""A contact's rows on their support (`_contact_support`, `ROWS_AT` in
`_newton_solve_env`), this engine against MuJoCo 4.0.1 on the same MJCF.

Under `discrete` with a flex, the host Newton builds, stores and reads each
contact's rows on the dofs of the joints on its sides' body chains only.
Two cases are not reached by D0's fold or by the other flex gates, and
this scene holds both:

  * a contact between two bodies of ONE tree. A frame lies on the desk on
    a free joint; an arm hinged on it carries a hinged finger, which falls
    onto the frame. The finger's chain and the frame's chain share the
    frame's six dofs. Those dofs move both contact points alike, so their
    entries cancel to exactly zero in every row (`x - x`; MuJoCo's
    `mj_jacDifPair` skips them). The support lists them once; listing them twice
    changes nothing here: every reader skips a zero entry. Measured: the
    mutant without the deduplication passes this gate bit for bit. The
    deduplication matters for a weighted flex side, whose weights sum to
    one only within rounding;
  * a contact in the gap band (`margin` 0.01, `gap` 0.006 on a falling
    block): detected, then left out of the solve, which skips a contact
    with `dist >= 0` everywhere. Its row is zeroed on its support for the
    workspace's other readers.

A towel (`flexcomp dim="2"`) lies beside them, so the flex path runs.

WHAT IS HELD, at tolerance 1e-14 and in both cones, over 300 steps:
  * the same number of contacts as MuJoCo on every step;
  * every velocity within 1e-11 of MuJoCo's while MuJoCo stays within
    1e-11 of itself under 1e-15 kicks (+, -, random); past that, within
    three times MuJoCo's own distance (running maxima);
  * the Newton's iteration count equal to MuJoCo's on every step where
    MuJoCo's own count holds under the kicks.

NON-VACUITY: MuJoCo must report a contact between two bodies of the
frame's tree on at least 200 steps, and an excluded (gap-band) contact on
at least 5.

Run with:
    pixi run mojo run -I . tests/physics3d/test_flex_contact_support_vs_mujoco.mojo
"""

from std.math import abs
from std.python import Python, PythonObject
from std.testing import assert_true, TestSuite

from noeira.physics3d.fields import Model, Data, DynDims
from noeira.physics3d.types import ConeType
from noeira.physics3d.parser.full_parser import parse_xml_full
from noeira.physics3d.parser.expander import expand_mjcf, flexcomps_of_mjcf
from noeira.physics3d.parser.runtime_load import dims_from_flat, build_model_runtime
from noeira.physics3d.integrator.euler import EulerIntegrator
from noeira.physics3d.gpu.constants import META_IDX_NUM_CONTACTS, META_IDX_SOLVER_ACC_ITER
from noeira.physics3d.flex import FlexWorld, add_flexes

comptime DT = DType.float64
comptime S = Scalar[DT]

comptime STEPS: Int = 300
comptime TOL: Float64 = 1e-11


def _scene(cone: String) raises -> String:
    return (
        String('<mujoco>\n  <option timestep="0.002" integrator="discrete" solver="Newton" cone="') + cone
        + '" impratio="10" tolerance="1e-14" iterations="100"/>\n'
        + '  <size memory="50M"/>\n  <worldbody>\n'
        + '    <geom name="desk" type="plane" size="1 1 0.05" friction="0.5"/>\n'
        + '    <flexcomp name="towel" type="grid" dim="2" count="5 5 1" spacing="0.02 0.02 0.02"'
        + ' pos="-0.3 0 0.006" radius="0.002" mass="0.0075">\n'
        + '      <contact condim="3" friction="0.3" solref="0.01 1" solimp=".95 .99 .0001" selfcollide="none"/>\n'
        + '      <edge equality="false"/>\n'
        + '      <elasticity young="1e6" poisson="0.3" thickness="3e-4" elastic2d="both" damping="0.01"/>\n'
        + '    </flexcomp>\n'
        + '    <body name="frame" pos="0 0 0.0205"><freejoint/>\n'
        + '      <geom name="frame" type="box" size="0.1 0.1 0.02" mass="1" friction="0.6"/>\n'
        + '      <body name="arm" pos="0 0 0.1"><joint name="shoulder" type="hinge" axis="0 1 0" damping="0.002"/>\n'
        + '        <geom type="capsule" fromto="0 0 0 0.07 0 0" size="0.01" mass="0.1"/>\n'
        + '        <body name="finger" pos="0.07 0 0"><joint name="knuckle" type="hinge" axis="0 1 0" damping="0.002"/>\n'
        + '          <geom name="finger" type="capsule" fromto="0 0 0 0 0 -0.05" size="0.008" mass="0.05"/>\n'
        + '        </body>\n      </body>\n    </body>\n'
        + '    <body name="block" pos="0.3 0.05 0.06"><freejoint/>'
        + '<geom type="box" size="0.04 0.04 0.04" mass="0.5" friction="0.6" margin="0.01" gap="0.006"/></body>\n'
        + '  </worldbody>\n</mujoco>\n'
    )


def _run[CONE: Int]() raises:
    var mujoco = Python.import_module("mujoco")
    var np = Python.import_module("numpy")
    var cone = String("pyramidal") if CONE == ConeType.PYRAMIDAL else String("elliptic")
    var scene = _scene(cone)
    var mm = mujoco.MjModel.from_xml_string(scene)
    var md = mujoco.MjData(mm)
    mujoco.mj_forward(mm, md)
    var nv = Int(py=mm.nv)
    var nq = Int(py=mm.nq)
    var kicked = Python.list()
    var rng = np.random.default_rng(0)
    for k in range(3):
        var dk = mujoco.MjData(mm)
        mujoco.mj_forward(mm, dk)
        if k == 0:
            dk.qvel[:] = md.qvel + 1e-15
        elif k == 1:
            dk.qvel[:] = md.qvel - 1e-15
        else:
            dk.qvel[:] = md.qvel + rng.choice(Python.list(-1e-15, 1e-15), nv)
        kicked.append(dk)
    var gb = mm.geom_bodyid.tolist()
    var root = mm.body_rootid.tolist()

    var flat = expand_mjcf(scene, String("."))
    var fmd = parse_xml_full(flat, String("."))
    var dims = dims_from_flat(fmd, max_contacts=512)
    assert_true(dims.get_nv() == nv and dims.get_nq() == nq, "the loaded model does not have MuJoCo's nq, nv")
    var m = Model[DT, DynDims](dims)
    build_model_runtime[DT](fmd, dims, m)
    var d = Data[DT, DynDims, 1](dims)
    var integ = EulerIntegrator[
        DT, DynDims, CONE, 1, "newton", MAX_CONDIM=3, NOSLIP_ITER=0,
        CRBA_TREEWALK=True, FLEX=FlexWorld[DT], DISCRETE=True,
    ](dims)
    var specs = flexcomps_of_mjcf(scene, String("."))
    add_flexes[DT, DynDims](integ.flex, specs, fmd, m, dims)
    var q0 = md.qpos.tolist()
    for i in range(nq):
        d.qpos.data[i] = S(Float64(py=q0[i]))
    for i in range(nv):
        d.qvel.data[i] = S(0)

    var worst_v = 0.0
    var first_bad = -1
    var count_off = 0
    var iter_off = 0
    var iter_checked = 0
    var same_tree = 0
    var gap_band = 0
    var ours_max = 0.0
    var self_max = 0.0
    var worst_ratio = 0.0
    for s in range(STEPS):
        for i in range(nv):
            d.qfrc.data[i] = S(0)
        integ.flex.apply_passive[DynDims, 1](d)
        var it0 = Int(Float64(d.meta.data[META_IDX_SOLVER_ACC_ITER]))
        integ.step["cpu"](d, m)
        var it_ours = Int(Float64(d.meta.data[META_IDX_SOLVER_ACC_ITER])) - it0
        mujoco.mj_step(mm, md)
        var it_mj = Int(py=md.solver_niter[0])
        var nisl = Int(py=md.nisland)
        if nisl > 1:
            it_mj = 0
            for k in range(nisl):
                it_mj += Int(py=md.solver_niter[k])
        var sp = 0.0
        var it_holds = True
        for k in range(3):
            mujoco.mj_step(mm, kicked[k])
            var e = Float64(py=np.abs(md.qvel - kicked[k].qvel).max())
            sp = e if e > sp else sp
            var it_k = 0
            var nk = Int(py=kicked[k].nisland)
            for q in range(nk if nk > 1 else 1):
                it_k += Int(py=kicked[k].solver_niter[q])
            if it_k != it_mj:
                it_holds = False
        var st = False
        var gp = False
        for c in range(Int(py=md.ncon)):
            var con = md.contact[c]
            var g1 = Int(py=con.geom1)
            var g2 = Int(py=con.geom2)
            if Int(py=con.exclude) == 1:
                gp = True
            if g1 >= 0 and g2 >= 0:
                var b1 = Int(py=gb[g1])
                var b2 = Int(py=gb[g2])
                if b1 > 0 and b2 > 0 and Int(py=root[b1]) == Int(py=root[b2]):
                    st = True
        same_tree += 1 if st else 0
        gap_band += 1 if gp else 0
        var mv = md.qvel.tolist()
        var ev = 0.0
        for i in range(nv):
            var e = abs(Float64(d.qvel.data[i]) - Float64(py=mv[i]))
            ev = e if e > ev else ev
        worst_v = ev if ev > worst_v else worst_v
        ours_max = ev if ev > ours_max else ours_max
        self_max = sp if sp > self_max else self_max
        if self_max <= TOL:
            if first_bad < 0 and ev > TOL:
                first_bad = s
        else:
            var r = ours_max / self_max
            worst_ratio = r if r > worst_ratio else worst_ratio
        if Int(Float64(d.meta.data[META_IDX_NUM_CONTACTS])) != Int(py=md.ncon):
            count_off += 1
        if it_holds:
            iter_checked += 1
            if it_ours != it_mj:
                iter_off += 1
                if iter_off <= 3:
                    print("    step", s, "Newton iterations ours", it_ours, "MuJoCo", it_mj)
    print("  ", cone, "| steps with a same-tree contact", same_tree, "| with a gap-band contact", gap_band)
    print("  worst |d qvel|", worst_v, "| first past", TOL, "while MuJoCo holds:", first_bad,
          "| MuJoCo vs itself", self_max, "| worst ratio past it", worst_ratio)
    print("  steps with another count: contacts", count_off, "| Newton iterations", iter_off, "of", iter_checked, "compared")
    assert_true(same_tree >= 200, "MuJoCo saw too few contacts within one tree: the shared dofs are not exercised")
    assert_true(gap_band >= 5, "MuJoCo saw too few gap-band contacts: the excluded row is not exercised")
    assert_true(count_off == 0, "not MuJoCo's number of contacts on some step")
    assert_true(first_bad < 0, "a velocity is not MuJoCo's while MuJoCo is within round-off of itself")
    assert_true(worst_ratio <= 3.0, "this engine leaves MuJoCo faster than MuJoCo leaves itself")
    assert_true(iter_checked >= 150, "too few steps had their iteration count compared")
    assert_true(iter_off == 0, "not MuJoCo's number of Newton iterations where MuJoCo's own holds")


def test_contact_support_elliptic() raises:
    print("--- a finger on its own frame, a block in its gap band, a towel: elliptic ---")
    _run[ConeType.ELLIPTIC]()


def test_contact_support_pyramidal() raises:
    print("--- the same scene, pyramidal ---")
    _run[ConeType.PYRAMIDAL]()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
