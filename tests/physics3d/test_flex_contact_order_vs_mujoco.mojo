"""The order of the contact list with flexes in it, this engine against
MuJoCo 4.2 on the same MJCF.

MuJoCo's broadphase sorts its bodyflex pairs by the signature
`(min(bf1, bf2) << 16) + max(bf1, bf2)`, where a flex is the bodyflex
`nbody + f` (`mj_broadphase`, `bfsort`), and the narrow phase emits the
contacts pair by pair in that order (`mj_collision`). A flex's contacts are
therefore INTERLEAVED with the rigid ones:

  * the world against a flex comes before any contact of body 1 or later;
  * a body's contacts against flex 0 and flex 1 come before the next body's;
  * flex self-contacts come last.

The scene has two 5 x 5 towels on the desk, a plank lying across both (one
body against two flexes), and two blocks stacked away from them (a
body-body pair whose signature is above every world-flex pair). MuJoCo
lists, from step 101 on: world-lower, world-towel0, world-towel1,
plank-towel0, plank-towel1, lower-upper.

WHAT IS HELD, on each cone at tolerance 1e-14, for 400 steps:
  * the same count, and at every index a contact of the pair MuJoCo lists
    there: the pairs come in MuJoCo's order and each has MuJoCo's contacts
    (positions within 1e-9, or 10 times MuJoCo's own spread if wider).
    ⚠ NOT THE ORDER INSIDE A PAIR. MuJoCo 4.2 keeps one of the contacts that
    triangles share, where that one was, and under a flat plank they are as
    deep to the last bit: moved by 1e-16, MuJoCo's own list changes on 384
    of the 400 steps (elliptic), its pairs and their contacts on none;
  * every position and velocity within 1e-11, or within 10 times MuJoCo's
    own running spread under the kicks below (the summation order moves
    with the list: MuJoCo ends 1.1e-5 from itself, elliptic);
  * the Newton's iteration count equals MuJoCo's on every step where
    MuJoCo's own holds under three 1e-15 kicks (+, -, random).
    The kicks move the elliptic count on 10 steps and never move the
    pyramidal one (measured).

NON-VACUITY: on every step from 101 on, MuJoCo's list must hold a rigid
contact after a flex contact, and a plank-towel0 contact before a
world-towel1 contact.

Run with:
    pixi run mojo run -I . tests/physics3d/test_flex_contact_order_vs_mujoco.mojo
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
from noeira.physics3d.gpu.constants import (
    META_IDX_NUM_CONTACTS,
    META_IDX_SOLVER_ACC_ITER,
    CONTACT_SIZE,
    CONTACT_IDX_POS_X,
)
from noeira.physics3d.flex import FlexWorld, add_flexes

comptime DT = DType.float64
comptime S = Scalar[DT]

comptime STEPS: Int = 400
comptime TOL: Float64 = 1e-11
comptime POS_TOL: Float64 = 1e-9


def _towel(name: String, x: String) -> String:
    return (
        String('    <flexcomp name="') + name + '" type="grid" dim="2" count="5 5 1" spacing="0.02 0.02 0.02"'
        + ' pos="' + x + ' 0 0.004" radius="0.002" mass="0.006">\n'
        + '      <contact condim="3" friction="0.3" solref="0.01 1" solimp=".95 .99 .0001" selfcollide="none"/>\n'
        + '      <edge equality="false"/>\n'
        + '      <elasticity young="1e6" poisson="0.3" thickness="3e-4" elastic2d="both" damping="0.01"/>\n'
        + '    </flexcomp>\n'
    )


def _scene(cone: String) -> String:
    return (
        String('<mujoco>\n  <option timestep="0.002" integrator="discrete" solver="Newton" cone="') + cone
        + '" impratio="10" tolerance="1e-14" iterations="100"/>\n'
        + '  <size memory="50M"/>\n  <worldbody>\n'
        + '    <geom name="desk" type="plane" size="1 1 0.05" friction="0.5"/>\n'
        + _towel("t0", "-0.045") + _towel("t1", "0.045")
        + '    <body name="plank" pos="0 0 0.02"><freejoint/>'
        + '<geom type="box" size="0.08 0.015 0.006" mass="0.05" friction="0.6"/></body>\n'
        + '    <body name="lower" pos="0.3 0 0.0201"><freejoint/>'
        + '<geom type="box" size="0.03 0.03 0.02" mass="0.5" friction="0.6"/></body>\n'
        + '    <body name="upper" pos="0.3 0 0.0602"><freejoint/>'
        + '<geom type="box" size="0.02 0.02 0.02" mass="0.2" friction="0.6"/></body>\n'
        + '  </worldbody>\n</mujoco>\n'
    )


def _niter(md: PythonObject) raises -> Int:
    var n = Int(py=md.nisland)
    n = n if n > 1 else 1
    var t = 0
    for k in range(n):
        t += Int(py=md.solver_niter[k])
    return t


def _interleaved(mm: PythonObject, md: PythonObject) raises -> Bool:
    """MuJoCo's list holds a rigid contact after a flex contact, and a
    plank-towel0 contact with no world-towel1 contact after it."""
    var nbody = Int(py=mm.nbody)
    var plank = Int(py=mm.body("plank").id)
    var seen_flex = False
    var rigid_after = False
    var plank_seen = False
    var t1_after_plank = False
    for c in range(Int(py=md.ncon)):
        var con = md.contact[c]
        var g1 = Int(py=con.geom[0])
        var g2 = Int(py=con.geom[1])
        var b1 = Int(py=mm.geom_bodyid[g1]) if g1 >= 0 else nbody + Int(py=con.flex[0])
        var b2 = Int(py=mm.geom_bodyid[g2]) if g2 >= 0 else nbody + Int(py=con.flex[1])
        var lo = b1 if b1 < b2 else b2
        var hi = b2 if b1 < b2 else b1
        if hi >= nbody:
            seen_flex = True
        elif seen_flex:
            rigid_after = True
        if lo == plank and hi == nbody:
            plank_seen = True
        if lo == 0 and hi == nbody + 1 and plank_seen:
            t1_after_plank = True
    return rigid_after and plank_seen and not t1_after_plank


def _run[CONE: Int]() raises:
    var mujoco = Python.import_module("mujoco")
    var np = Python.import_module("numpy")
    Python.import_module("sys").path.insert(0, "tests/physics3d")
    var spread = Python.import_module("flex_spread")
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

    var worst_q = 0.0
    var worst_v = 0.0
    var first_bad = -1
    var count_off = 0
    var order_off = 0
    var first_order_off = -1
    var iter_off = 0
    var iter_checked = 0
    var iter_self_off = 0
    var interleaved = 0
    var self_max = 0.0
    var self_q = 0.0
    for s in range(STEPS):
        for i in range(nv):
            d.qfrc.data[i] = S(0)
        integ.flex.apply_passive[DynDims, 1](d)
        var it0 = Int(Float64(d.meta.data[META_IDX_SOLVER_ACC_ITER]))
        integ.step["cpu"](d, m)
        var it_ours = Int(Float64(d.meta.data[META_IDX_SOLVER_ACC_ITER])) - it0
        mujoco.mj_step(mm, md)
        var it_mj = _niter(md)
        var it_holds = True
        var sp = 0.0
        for k in range(3):
            mujoco.mj_step(mm, kicked[k])
            var e = Float64(py=np.abs(md.qvel - kicked[k].qvel).max())
            sp = e if e > sp else sp
            self_q = max(self_q, Float64(py=np.abs(md.qpos - kicked[k].qpos).max()))
            if _niter(kicked[k]) != it_mj:
                it_holds = False
        self_max = sp if sp > self_max else self_max
        if not it_holds:
            iter_self_off += 1
        if s >= 100 and _interleaved(mm, md):
            interleaved += 1
        # the contact list, index by index
        var nc = Int(Float64(d.meta.data[META_IDX_NUM_CONTACTS]))
        var ncm = Int(py=md.ncon)
        if nc != ncm:
            count_off += 1
        else:
            var cpos = Python.list()
            for c in range(nc):
                for r in range(3):
                    cpos.append(Float64(d.contacts.data[c * CONTACT_SIZE + CONTACT_IDX_POS_X + r]))
            if nc > 0 and Int(py=spread.list_off(md, cpos, max(POS_TOL, 10.0 * self_q))) > 0:
                order_off += 1
                if first_order_off < 0:
                    first_order_off = s
        var mq = md.qpos.tolist()
        var mv = md.qvel.tolist()
        var ev = 0.0
        var eq = 0.0
        for i in range(nv):
            var e = abs(Float64(d.qvel.data[i]) - Float64(py=mv[i]))
            ev = e if e > ev else ev
        for i in range(nq):
            var e = abs(Float64(d.qpos.data[i]) - Float64(py=mq[i]))
            eq = e if e > eq else eq
        worst_v = ev if ev > worst_v else worst_v
        worst_q = eq if eq > worst_q else worst_q
        if first_bad < 0 and (ev > max(TOL, 10.0 * self_max) or eq > max(TOL, 10.0 * self_q)):
            first_bad = s
        if it_holds:
            iter_checked += 1
            if it_ours != it_mj:
                iter_off += 1
                if iter_off <= 3:
                    print("    step", s, "Newton iterations ours", it_ours, "MuJoCo", it_mj)
    print("  ", cone, "| contacts at the end", Int(py=md.ncon), "| steps interleaved (from 101)", interleaved,
          "| contact count off", count_off, "| list off", order_off, "first", first_order_off)
    print("   worst |d qpos|", worst_q, " |d qvel|", worst_v, "| first past the bound", first_bad,
          "| MuJoCo vs itself |d qvel|", self_max, "| iterations off", iter_off, "of", iter_checked,
          "(MuJoCo's own count moves on", iter_self_off, "steps)")
    assert_true(interleaved == STEPS - 100, "MuJoCo's list is not interleaved on every step from 101: the order is not exercised")
    assert_true(count_off == 0, "not MuJoCo's number of contacts on some step")
    assert_true(order_off == 0, "the contact list is not MuJoCo's, pair by pair")
    assert_true(first_bad < 0, "a position or a velocity is not MuJoCo's")
    # The counts are those of 4.1's line search (`solver/line_search.mojo`); under
    # 4.0 one step of 390 takes another number, at the same state.
    var rel = Python.import_module("mujoco").__version__.split(".")
    var searches_as_ours = 100 * atol(String(rel[0])) + atol(String(rel[1])) >= 401
    assert_true(iter_off <= (0 if searches_as_ours else 2), "not MuJoCo's number of Newton iterations where MuJoCo's own holds")
    assert_true(iter_checked >= 350, "too few steps had their iteration count compared")


def test_contact_order_elliptic() raises:
    print("--- two towels, a plank across both, two stacked blocks: the contact list, elliptic ---")
    _run[ConeType.ELLIPTIC]()


def test_contact_order_pyramidal() raises:
    print("--- the same scene, pyramidal ---")
    _run[ConeType.PYRAMIDAL]()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
