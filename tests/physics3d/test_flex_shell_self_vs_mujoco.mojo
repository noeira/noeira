"""A towel's self-collision (`<flexcomp dim="2">` with `selfcollide`, MuJoCo's
default "auto"), loaded from MJCF by this engine alone, against MuJoCo 4.0.1
loading the same text.

WHAT IS HELD

1. THE DETECTION, on MuJoCo's own states: MuJoCo steps, and before each step
   this engine is handed the same vertex positions and finds the shell's
   self-contacts (`flex/selfcollide.mojo`'s SAP, `mjc_ElemElem`'s filters,
   the two triangles through the convex routine). Compared, contact by
   contact and IN ORDER: the element pair (MuJoCo's `elem[0]`, `elem[1]`),
   the distance, the position and the normal.
2. THE STEP, rollouts compared after every step: every vertex's position and
   velocity, the number of contacts and of self-contacts. The rows of a
   self-contact have a flex on both sides (`constraints/contact_sides.mojo`).

Scenes, D0's towel (15 x 15, 1 cm, radius 2 mm, D0's contact parameters)
under `discrete`, tolerance 1e-14:
- draped over a small box: the hanging sides fold and touch from step 51,
  one to four self-contacts from then on (measured, `probe_self2.py`);
- dropped across a thin bar, on its edge (and, under MuJoCo 4.1, a rod: a
  capsule collides with a cloth as there): the two halves fall together under it, up to
  hundreds of self-contacts a step (967 at the worst, measured).

Run with:
    pixi run mojo run -I . tests/physics3d/test_flex_shell_self_vs_mujoco.mojo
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
from noeira.physics3d.gpu.constants import (
    META_IDX_NUM_CONTACTS,
    CONTACT_SIZE,
    CONTACT_IDX_DIST,
    CONTACT_IDX_POS_X,
    CONTACT_IDX_NX,
)
from noeira.physics3d.flex import FlexWorld, add_flexes

comptime DT = DType.float64
comptime S = Scalar[DT]

comptime TOL: Float64 = 1e-11
# the detection on the same positions: the same arithmetic, EPA on the same
# path (its tolerance, 1e-6, is what a different path would show)
comptime DET_TOL: Float64 = 1e-12

comptime FLOOR = String('    <geom name="floor" type="plane" size="3 3 .1" euler="6 -9 0" friction="0.7 0.01 0.001"/>\n')
comptime SMALL_BOX = String('    <geom type="box" size=".02 .02 .02" pos="0.003 -0.002 0.02" euler="0 0 20"/>\n')
# neither lies along a row of vertices nor stands on its edge: there the last
# bit decides which contacts there are, in the two engines apart
comptime BAR = String('    <geom type="box" pos="0 .0007 .05" euler="38 .5 1.3" size=".1 .003 .003"/>\n')
comptime ROD = String('    <geom type="capsule" fromto="-.1 .0013 .05 .1 -.0021 .051" size=".004"/>\n')


def _towel(z: String, selfcollide: String, orient: String = String("")) -> String:
    """D0's towel; `selfcollide` "" leaves MuJoCo's default (auto)."""
    var sc = String("") if selfcollide.byte_length() == 0 else String(' selfcollide="') + selfcollide + '"'
    return (
        String('    <flexcomp ') + orient + ' type="grid" count="15 15 1" spacing=".01 .01 .01" pos="0 0 ' + z
        + '" dim="2" radius=".002" mass="0.0075" name="towel"><elasticity young="1e6" poisson="0.3"'
        + ' thickness="3e-4" damping="1e-2" elastic2d="both"/><contact condim="3" solref="0.01 1"'
        + ' solimp=".95 .99 .0001" friction="0.3"' + sc + '/></flexcomp>\n'
    )


def _scene(solver: String, cone: String, geoms: String, flexcomp: String, flags: String = String('island="disable"')) -> String:
    return (
        String('<mujoco>\n  <size memory="80M"/>\n  <option solver="') + solver
        + '" timestep="2e-3" integrator="discrete" cone="' + cone
        + '" tolerance="1e-14" iterations="500"><flag ' + flags + '/></option>\n  <worldbody>\n'
        + geoms + flexcomp + '  </worldbody>\n</mujoco>\n'
    )


def _capsules_like_ours(mujoco: PythonObject) raises -> Bool:
    """Whether this MuJoCo collides a capsule with a cloth as we do: 4.1's way
    (`flex/tri.mojo`). An older one lets it through between the vertices; 4.2
    drops the second copy of a contact on an edge two triangles share."""
    return String(py=mujoco.__version__).startswith("4.1.")


def _mj_self(md: PythonObject) raises -> List[Int]:
    """MuJoCo's self-contacts of this step: their indices in `contact`."""
    var out = List[Int]()
    var nc = Int(py=md.ncon)
    if nc == 0:
        return out^
    var fl = md.contact.flex.tolist()
    var ge = md.contact.geom.tolist()
    for c in range(nc):
        if Int(py=fl[c][0]) >= 0 and Int(py=fl[c][0]) == Int(py=fl[c][1]) and Int(py=ge[c][0]) < 0:
            out.append(c)
    return out^


def _detection(
    label: String, geoms: String, flexcomp: String, steps: Int, min_self: Int,
    flags: String = String('island="disable"'),
) raises:
    var mujoco = Python.import_module("mujoco")
    var scene = _scene(String("Newton"), String("elliptic"), geoms, flexcomp, flags)
    var mm = mujoco.MjModel.from_xml_string(scene)
    var md = mujoco.MjData(mm)
    var nq = Int(py=mm.nq)

    var flat = expand_mjcf(scene, String("."))
    var fmd = parse_xml_full(flat, String("."))
    var dims = dims_from_flat(fmd, max_contacts=2048, nmesh_verts=8)
    var m = Model[DT, DynDims](dims)
    build_model_runtime[DT](fmd, dims, m)
    var d = Data[DT, DynDims, 1](dims)
    var world = FlexWorld[DT]()
    var specs = flexcomps_of_mjcf(scene, String("."))
    add_flexes[DT, DynDims](world, specs, fmd, m, dims)
    assert_true(len(world.shells) == 1, "not MuJoCo's one shell")

    var total = 0
    var most = 0
    var wrong_count = 0
    var wrong_pair = 0
    var worst_dist = 0.0
    var worst_pos = 0.0
    var worst_nrm = 0.0
    var wrong_total = 0
    var worst_geom = 0.0
    var geom_total = 0
    for s in range(steps):
        var q = md.qpos.tolist()
        mujoco.mj_step(mm, md)
        # MuJoCo's contacts of this step are the positions it started from
        for i in range(nq):
            d.qpos.data[i] = S(Float64(py=q[i]))
        d.meta.data[META_IDX_NUM_CONTACTS] = S(0)
        world.after_detection[DT, DynDims, 1](d, m)
        # every contact before the self-contacts (the shell against the
        # geoms), in MuJoCo's order
        var ncm = Int(py=md.ncon)
        var ncu = Int(Float64(d.meta.data[META_IDX_NUM_CONTACTS]))
        if ncm != ncu:
            wrong_total += 1
            continue
        if ncm > 0:
            var gdi = md.contact.dist.tolist()
            var gpo = md.contact.pos.tolist()
            for c in range(ncu - world.nself):
                geom_total += 1
                var o = c * CONTACT_SIZE
                var e = abs(Float64(d.contacts.data[o + CONTACT_IDX_DIST]) - Float64(py=gdi[c]))
                for r in range(3):
                    var ep = abs(Float64(d.contacts.data[o + CONTACT_IDX_POS_X + r]) - Float64(py=gpo[c][r]))
                    if ep > e:
                        e = ep
                if e > worst_geom:
                    worst_geom = e
        var mine = _mj_self(md)
        if len(mine) != world.nself:
            wrong_count += 1
            if wrong_count <= 3:
                print("    step", s, "MuJoCo", len(mine), "self-contacts, this engine", world.nself)
            continue
        total += len(mine)
        if len(mine) > most:
            most = len(mine)
        if len(mine) == 0:
            continue
        var el = md.contact.elem.tolist()
        var di = md.contact.dist.tolist()
        var po = md.contact.pos.tolist()
        var fr = md.contact.frame.tolist()
        var nc = Int(Float64(d.meta.data[META_IDX_NUM_CONTACTS]))
        var first = nc - world.nself
        for k in range(len(mine)):
            var c = mine[k]
            if Int(py=el[c][0]) != world.self_pairs[2 * k] or Int(py=el[c][1]) != world.self_pairs[2 * k + 1]:
                wrong_pair += 1
                if wrong_pair <= 3:
                    print("    step", s, "contact", k, "MuJoCo", el[c], "this engine",
                          world.self_pairs[2 * k], world.self_pairs[2 * k + 1])
                continue
            var o = (first + k) * CONTACT_SIZE
            var dd = abs(Float64(d.contacts.data[o + CONTACT_IDX_DIST]) - Float64(py=di[c]))
            if dd > worst_dist:
                worst_dist = dd
            for r in range(3):
                var dp = abs(Float64(d.contacts.data[o + CONTACT_IDX_POS_X + r]) - Float64(py=po[c][r]))
                var dn = abs(Float64(d.contacts.data[o + CONTACT_IDX_NX + r]) - Float64(py=fr[c][r]))
                if dp > worst_pos:
                    worst_pos = dp
                if dn > worst_nrm:
                    worst_nrm = dn
    print(" ", label, "| steps", steps, "| self-contacts", total, "(up to", most, "a step) | geom contacts", geom_total,
          "worst |d|", worst_geom, "| steps with another total", wrong_total)
    print("    steps with another count", wrong_count, "| pairs not MuJoCo's", wrong_pair,
          "| worst |d dist|", worst_dist, " |d pos|", worst_pos, " |d normal|", worst_nrm)
    assert_true(total >= min_self, "the towel hardly touched itself: the gate measures nothing")
    assert_true(wrong_total == 0, "not MuJoCo's number of contacts on some step")
    assert_true(worst_geom <= DET_TOL, "a contact with a geom is not MuJoCo's, or not in MuJoCo's order")
    assert_true(wrong_count == 0, "not MuJoCo's number of self-contacts on some step")
    assert_true(wrong_pair == 0, "not MuJoCo's element pairs, or not in MuJoCo's order")
    # 4.1's GJK and EPA end on other last bits (up to 2.6e-9 here), not built yet
    var pinned = String(py=mujoco.__version__).startswith("4.0.")
    assert_true(worst_dist <= DET_TOL and worst_pos <= DET_TOL and worst_nrm <= (DET_TOL if pinned else 1e-8),
                "a self-contact is not MuJoCo's")


def _rollout[CONE: Int, SOLVER: StaticString](
    label: String, geoms: String, flexcomp: String, steps: Int, min_self: Int, tol: Float64 = TOL,
) raises:
    var mujoco = Python.import_module("mujoco")
    var np = Python.import_module("numpy")
    var cone = String("elliptic") if CONE == ConeType.ELLIPTIC else String("pyramidal")
    var solver = String("CG") if SOLVER == "cg" else String("Newton")
    var scene = _scene(solver, cone, geoms, flexcomp)
    var mm = mujoco.MjModel.from_xml_string(scene)
    var md = mujoco.MjData(mm)
    # MuJoCo against itself, every velocity 1e-15 off: the scene's own spread
    var dp = mujoco.MjData(mm)
    var nv = Int(py=mm.nv)

    var flat = expand_mjcf(scene, String("."))
    var fmd = parse_xml_full(flat, String("."))
    var dims = dims_from_flat(fmd, max_contacts=2048, nmesh_verts=8)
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
    for i in range(Int(py=mm.nq)):
        d.qpos.data[i] = sf.qpos0.data[i]
    for i in range(nv):
        d.qvel.data[i] = S(0)
        dp.qvel[i] = 1e-15

    var worst_q = 0.0
    var worst_v = 0.0
    var first_bad = -1
    var count_mismatch = 0
    var self_mismatch = 0
    var self_total = 0
    var most_self = 0
    var spread = 0.0
    var spread_at_bad = 0.0
    for s in range(steps):
        for i in range(nv):
            d.qfrc.data[i] = S(0)
        integ.flex.apply_passive[DynDims, 1](d)
        integ.step["cpu"](d, m)
        mujoco.mj_step(mm, md)
        mujoco.mj_step(mm, dp)
        var sp = Float64(py=np.abs(md.qvel - dp.qvel).max())
        if sp > spread:
            spread = sp
        var nc = Int(Float64(d.meta.data[META_IDX_NUM_CONTACTS]))
        if nc != Int(py=md.ncon):
            count_mismatch += 1
        var ns = len(_mj_self(md))
        if ns != integ.flex.nself:
            self_mismatch += 1
        self_total += ns
        if ns > most_self:
            most_self = ns
        var mq = md.qpos.flatten().tolist()
        var mv = md.qvel.flatten().tolist()
        var step_v = 0.0
        for i in range(nv):
            var eq = abs(Float64(d.qpos.data[i]) - Float64(py=mq[i]))
            var ev = abs(Float64(d.qvel.data[i]) - Float64(py=mv[i]))
            if eq > worst_q:
                worst_q = eq
            if ev > worst_v:
                worst_v = ev
            if ev > step_v:
                step_v = ev
            if first_bad < 0 and (eq > tol or ev > tol):
                first_bad = s
                spread_at_bad = sp
        if s % 50 == 49:
            print("    step", s + 1, "| contacts", nc, "self", ns, "| |d qvel|", step_v, "| MuJoCo vs itself", sp)
    print(" ", label, cone, SOLVER, "| nv", nv, "| steps", steps, "| self-contacts", self_total,
          "(up to", most_self, "a step)")
    print("    worst |d qpos|", worst_q, " worst |d qvel|", worst_v, "| first step past the bound", first_bad,
          "(MuJoCo vs itself then", spread_at_bad, ") | steps with another count: contacts", count_mismatch,
          "self", self_mismatch)
    print("    MuJoCo against itself, velocities 1e-15 off: worst", spread)
    assert_true(self_total >= min_self, "the towel hardly touched itself: the gate measures nothing")
    assert_true(count_mismatch == 0, "not MuJoCo's number of contacts on some step")
    assert_true(self_mismatch == 0, "not MuJoCo's number of self-contacts on some step")
    assert_true(worst_q <= tol, "the vertices' positions are not MuJoCo's")
    assert_true(worst_v <= tol, "the vertices' velocities are not MuJoCo's")


def test_detection_draped_over_a_box() raises:
    print("--- a towel's self-contacts on MuJoCo's states ---")
    _detection("draped over a small box", FLOOR + SMALL_BOX, _towel(String("0.05"), String("")), 600, 200)


def test_detection_across_a_bar() raises:
    _detection("across a thin bar", FLOOR + BAR, _towel(String("0.07"), String("")), 160, 2000)


def test_detection_dropped_upright() raises:
    # rotated a quarter turn (`euler`): it lands on its edge, buckles and
    # folds onto itself from step 83 (up to 126 self-contacts, measured)
    _detection("dropped upright", FLOOR, _towel(String("0.09"), String(""), String('euler="90 0 0"')), 200, 1000)


def test_detection_geom_order_and_no_midphase() raises:
    # the box declared before the plane: MuJoCo's tree walk sorts the
    # plane's pairs first; without the midphase it keeps the geoms' order,
    # filters a geom against an element by its bounding sphere alone, and
    # pairs a shell with itself directly (every e1 < e2)
    _detection("box before plane", SMALL_BOX + FLOOR, _towel(String("0.05"), String("")), 300, 100)
    _detection(
        "box before plane, midphase disabled", SMALL_BOX + FLOOR, _towel(String("0.05"), String("")), 300, 100,
        String('island="disable" midphase="disable"'),
    )


def test_detection_sap_and_narrow() raises:
    # "sap" is "auto"'s path for a 2D flex; "narrow" pairs every e1 < e2 in
    # order, another order of the same contacts
    _detection("across a thin bar, sap", FLOOR + BAR, _towel(String("0.07"), String("sap")), 120, 1000)
    _detection("across a thin bar, narrow", FLOOR + BAR, _towel(String("0.07"), String("narrow")), 120, 1000)


def test_draped_over_a_box_elliptic() raises:
    print("--- a towel touching itself, step for step ---")
    _rollout[ConeType.ELLIPTIC, "newton"]("draped over a small box", FLOOR + SMALL_BOX, _towel(String("0.05"), String("")), 300, 100)


def test_draped_over_a_box_pyramidal() raises:
    _rollout[ConeType.PYRAMIDAL, "newton"]("draped over a small box", FLOOR + SMALL_BOX, _towel(String("0.05"), String("")), 300, 100)


def test_dropped_upright() raises:
    _rollout[ConeType.ELLIPTIC, "newton"]("dropped upright", FLOOR, _towel(String("0.09"), String(""), String('euler="90 0 0"')), 200, 1000)


def test_across_a_bar() raises:
    _rollout[ConeType.ELLIPTIC, "newton"]("across a thin bar", FLOOR + BAR, _towel(String("0.07"), String("")), 120, 500)


def test_across_a_rod() raises:
    """The bar's scene with a capsule, which collides as MuJoCo 4.1's does."""
    var mujoco = Python.import_module("mujoco")
    if not _capsules_like_ours(mujoco):
        print("  across a thin rod: SKIPPED, MuJoCo", String(py=mujoco.__version__), "has another capsule")
        return
    _detection("across a thin rod", FLOOR + ROD, _towel(String("0.07"), String("")), 160, 2000)
    _rollout[ConeType.ELLIPTIC, "newton"]("across a thin rod", FLOOR + ROD, _towel(String("0.07"), String("")), 120, 500)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
