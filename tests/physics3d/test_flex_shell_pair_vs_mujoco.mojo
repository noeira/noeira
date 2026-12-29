"""Two towels against each other (G6e3: MuJoCo's flex : flex pair,
`FlexWorld._shell_pair_contacts`), loaded from MJCF by this engine alone and
stepped against MuJoCo 4.2.0 loading the same text.

WHAT IS HELD

Every vertex's position and velocity after every step, and the number of
contacts of every step (MuJoCo's: the towels against the floor, against
each other, and, where enabled, against themselves).
Each step starts from MuJoCo's own state, and is held to round-off, or to
ten times MuJoCo's own one-step spread where a state 1e-15 off already leads it
elsewhere (`flex_spread.py`: which copy of a merged contact it keeps).
Before G6e3 this
engine built no contact between two flexes and raised nothing: a towel fell
through another.

Cases, all under `discrete` and island off:
- a towel (9 x 9, 10 cm) dropped across another lying on the floor, turned
  30 degrees and offset, Newton, both cones;
- the same under CG;
- the two towels' contact parameters different (friction, solref, solimp,
  a priority on one; the pair's are mixed by `mj_contactParam`) and a
  margin and a gap on each (the box filter and the convex routine take the
  margins' sum plus the gaps', `includemargin` the margins' sum);
- the lower towel pinned by an edge (a pinned vertex is on the world: two
  triangles each with one are not tested);
- bitmasks that let only the floor collide with the towels: no contact
  between the two (`canCollide2`), the upper falls through the lower;
- three towels stacked, so that the pairs' contacts sort by their bodyflex
  signatures among the floor's (`_mujoco_order`).

Tolerance 1e-11 (Newton at solver tolerance 1e-14).

Run with:
    pixi run mojo run -I . tests/physics3d/test_flex_shell_pair_vs_mujoco.mojo
"""

from std.math import abs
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
from noeira.physics3d.gpu.constants import META_IDX_NUM_CONTACTS
from noeira.physics3d.flex import FlexWorld, add_flexes

comptime DT = DType.float64
comptime S = Scalar[DT]

comptime TOL: Float64 = 1e-11

comptime FLOOR = String('    <geom name="floor" type="plane" size="3 3 .1" friction="0.7 0.01 0.001"/>\n')


def _towel(
    name: String, pos: String, euler: String, contact: String = String(""), pin: String = String(""),
    n: Int = 9,
) -> String:
    """A towel of n x n vertices, 10 cm a side, D0's material."""
    var sp = String(0.1 / Float64(n - 1))
    var c = contact
    if c.byte_length() == 0:
        c = String('condim="3" solref="0.01 1" solimp=".95 .99 .0001" friction="0.3" selfcollide="none"')
    return (
        String('    <flexcomp type="grid" count="') + String(n) + " " + String(n) + ' 1" spacing="' + sp + " " + sp
        + " " + sp + '" pos="' + pos + '" euler="' + euler + '" dim="2" radius=".002" mass="0.0075" name="' + name
        + '"><elasticity young="1e6" poisson="0.3" thickness="3e-4" damping="1e-2" elastic2d="both"/><contact '
        + c + "/>" + pin + "</flexcomp>\n"
    )


def _scene(solver: String, cone: String, body: String) -> String:
    return (
        String('<mujoco>\n  <option solver="') + solver + '" timestep="2e-3" integrator="discrete" cone="' + cone
        + '" tolerance="1e-14" iterations="500"><flag island="disable"/></option>\n  <worldbody>\n'
        + body + "  </worldbody>\n</mujoco>\n"
    )


def _case[CONE: Int, SOLVER: StaticString](
    label: String, body: String, nshell: Int, steps: Int, min_pair: Int, tol: Float64 = TOL,
) raises:
    """`min_pair`: the least number of contacts between two flexes MuJoCo
    must make over the run (0: it must make none)."""
    var mujoco = Python.import_module("mujoco")
    var np = Python.import_module("numpy")
    var cone = String("elliptic") if CONE == ConeType.ELLIPTIC else String("pyramidal")
    var solver = String("CG") if SOLVER == "cg" else String("Newton")
    var scene = _scene(solver, cone, body)
    var mm = mujoco.MjModel.from_xml_string(scene.replace("<worldbody>", '<size memory="200M"/>\n  <worldbody>'))
    var md = mujoco.MjData(mm)
    var sys = Python.import_module("sys")
    sys.path.insert(0, "tests/physics3d")
    var own = Python.import_module("flex_spread").Spread(mm)
    var nv = Int(py=mm.nv)

    var flat = expand_mjcf(scene, String("."))
    var fmd = parse_xml_full(flat, String("."))
    var dims = dims_from_flat(fmd, max_contacts=4096, nmesh_verts=8)
    assert_true(dims.get_nv() == nv and dims.get_nq() == Int(py=mm.nq), "the loaded model does not have MuJoCo's nq, nv")
    var m = Model[DT, DynDims](dims)
    build_model_runtime[DT](fmd, dims, m)
    var sf = spec_fields_runtime[DT](fmd, dims, m)
    var d = Data[DT, DynDims, 1](dims)
    var integ = EulerIntegrator[
        DT, DynDims, CONE, 1, SOLVER, MAX_CONDIM=3, NOSLIP_ITER=0,
        CRBA_TREEWALK=True, FLEX=FlexWorld[DT], DISCRETE=True,
    ](dims)
    var specs = flexcomps_of_mjcf(scene, String("."))
    add_flexes[DT, DynDims](integ.flex, specs, fmd, m, dims)
    assert_true(len(integ.flex.shells) == nshell and Int(py=mm.nflex) == nshell, "not MuJoCo's shells")

    for i in range(nv):
        d.qvel.data[i] = S(0)
    for i in range(Int(py=mm.nq)):
        d.qpos.data[i] = sf.qpos0.data[i]

    var worst_q = 0.0
    var worst_v = 0.0
    var first_bad = -1
    var count_mismatch = 0
    var pair_mj = 0
    var pair_ours = 0
    var most = 0
    var own_steps = 0  # steps on which MuJoCo leaves itself
    var worst_own = 0.0
    var ratio = 0.0
    for s in range(steps):
        var rq = md.qpos.tolist()
        var rv = md.qvel.tolist()
        for i in range(Int(py=mm.nq)):
            d.qpos.data[i] = S(Float64(py=rq[i]))
        var rw = md.qacc_warmstart.tolist()
        for i in range(nv):
            d.qvel.data[i] = S(Float64(py=rv[i]))
            d.qacc_warmstart.data[i] = S(Float64(py=rw[i]))
        var o = own.step(md)
        var sp = max(Float64(py=o[0]), Float64(py=o[1]))
        for i in range(nv):
            d.qfrc.data[i] = S(0)
        integ.flex.apply_passive[DynDims, 1](d)
        integ.step["cpu"](d, m)
        mujoco.mj_step(mm, md)
        var ours_v = Python.list()
        for i in range(nv):
            ours_v.append(Float64(d.qvel.data[i]))
        o = own.recheck(md, ours_v, tol)
        sp = max(Float64(py=o[0]), Float64(py=o[1]))
        var own_n = Bool(py=o[2])
        worst_own = max(worst_own, sp)
        var loose = sp > tol
        if loose:
            own_steps += 1
        var nc_mj = Int(py=md.ncon)
        var nc = Int(Float64(d.meta.data[META_IDX_NUM_CONTACTS]))
        if nc != nc_mj and own_n:
            if count_mismatch < 3:
                print("    step", s, "contacts", nc, "MuJoCo", nc_mj)
            count_mismatch += 1
        var npair = 0
        for c in range(nc_mj):
            var f0 = Int(py=md.contact[c].flex[0])
            var f1 = Int(py=md.contact[c].flex[1])
            if f0 >= 0 and f1 >= 0 and f0 != f1:
                npair += 1
        pair_mj += npair
        pair_ours += integ.flex.npair_contacts if own_n else npair
        if npair > most:
            most = npair
        var mq = md.qpos.flatten().tolist()
        var mv = md.qvel.flatten().tolist()
        for i in range(nv):
            var eq = abs(Float64(d.qpos.data[i]) - Float64(py=mq[i]))
            var ev = abs(Float64(d.qvel.data[i]) - Float64(py=mv[i]))
            if loose:
                ratio = max(ratio, max(eq, ev) / sp)
                continue
            worst_q = max(worst_q, eq)
            worst_v = max(worst_v, ev)
            if first_bad < 0 and (eq > tol or ev > tol):
                first_bad = s
    print(" ", label, cone, SOLVER, "| nv", nv, "| steps", steps, "| contacts between two flexes: MuJoCo", pair_mj,
          "ours", pair_ours, "(up to", most, "a step)")
    print("    worst |d qpos|", worst_q, " worst |d qvel|", worst_v, "| first step past the bound", first_bad,
          "| steps with another contact count", count_mismatch)
    if min_pair > 0:
        assert_true(pair_mj >= min_pair, "the towels hardly touched each other in MuJoCo")
    else:
        assert_true(pair_mj == 0, "MuJoCo made contacts between the towels the case forbids")
    assert_true(pair_ours == pair_mj, "not MuJoCo's number of contacts between two flexes")
    assert_true(count_mismatch == 0, "not MuJoCo's number of contacts on some step")
    print("    steps where MuJoCo leaves itself", own_steps, "(by up to", worst_own,
          ") | this engine there, over MuJoCo's own spread", ratio)
    assert_true(ratio <= 10.0, "further from MuJoCo than ten times its own spread")
    assert_true(worst_q <= tol, "the vertices' positions are not MuJoCo's")
    assert_true(worst_v <= tol, "the vertices' velocities are not MuJoCo's")


comptime LOWER = "0 0 0.004"
comptime UPPER = "0.02 0.01 0.02"


def test_dropped_across_newton_elliptic() raises:
    print("--- two towels ---")
    _case[ConeType.ELLIPTIC, "newton"](
        "dropped across", FLOOR + _towel("a", LOWER, "0 0 0") + _towel("b", UPPER, "0 0 30"), 2, 300, 1000
    )


def test_dropped_across_newton_pyramidal() raises:
    _case[ConeType.PYRAMIDAL, "newton"](
        "dropped across", FLOOR + _towel("a", LOWER, "0 0 0") + _towel("b", UPPER, "0 0 30"), 2, 300, 1000
    )


def test_dropped_across_cg() raises:
    _case[ConeType.ELLIPTIC, "cg"](
        "dropped across", FLOOR + _towel("a", LOWER, "0 0 0") + _towel("b", UPPER, "0 0 30"), 2, 300, 1000
    )


def test_mixed_parameters_margins_and_gaps() raises:
    var ca = String(
        'condim="3" solref="0.02 1" solimp=".9 .98 .001" friction="0.6" margin="0.001" gap="0.0004"'
        + ' priority="1" selfcollide="none"'
    )
    var cb = String('condim="3" solref="0.01 0.8" solimp=".95 .99 .0001" friction="0.2" margin="0.0005" gap="0.0002" selfcollide="none"')
    _case[ConeType.ELLIPTIC, "newton"](
        "different parameters, margins and gaps",
        FLOOR + _towel("a", LOWER, "0 0 0", ca) + _towel("b", UPPER, "0 0 30", cb), 2, 300, 1000,
    )


def test_lower_towel_pinned() raises:
    _case[ConeType.ELLIPTIC, "newton"](
        "onto a towel pinned by an edge",
        FLOOR + _towel("a", "0 0 0.01", "0 0 0", String(""), String('<pin gridrange="0 0 0 8"/>'))
        + _towel("b", UPPER, "0 0 30"),
        2, 300, 500,
    )


def test_bitmasks_let_them_pass() raises:
    # the floor collides with both (contype 1, conaffinity 1); a's contype 2
    # meets neither b's conaffinity (4) nor is b's contype (4) in a's (1|2)
    var ca = String('condim="3" solref="0.01 1" friction="0.3" contype="2" conaffinity="1" selfcollide="none"')
    var cb = String('condim="3" solref="0.01 1" friction="0.3" contype="4" conaffinity="5" selfcollide="none"')
    _case[ConeType.ELLIPTIC, "newton"](
        "bitmasks that keep them apart",
        FLOOR.replace('friction=', 'contype="1" conaffinity="7" friction=')
        + _towel("a", LOWER, "0 0 0", ca) + _towel("b", UPPER, "0 0 30", cb),
        2, 300, 0,
    )


def test_three_stacked() raises:
    _case[ConeType.ELLIPTIC, "newton"](
        "three stacked",
        FLOOR + _towel("a", LOWER, "0 0 0") + _towel("b", UPPER, "0 0 30")
        + _towel("c", "-0.01 0.015 0.04", "0 0 -20", String(""), String(""), 7),
        3, 300, 1500,
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
