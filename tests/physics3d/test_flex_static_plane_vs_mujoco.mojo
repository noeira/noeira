"""A shell against planes that are not the world's, this engine against
MuJoCo 4.0.1 on the same MJCF.

MuJoCo allows a plane only on a STATIC body ("plane only allowed in static
bodies"): a child of the world with no joint, or a mocap body. Both are
ordinary bodies of their own in the contact list: the pair is
`(body, nbody + f)` in the broadphase's order, and side B of the contact is
that body. `mjc_PlaneFlex` reads the plane's pose from `geom_xpos` and
`geom_xmat`, so a mocap plane moves with its body.

The scene:
  * a table: a static body, offset and tilted (euler 4 3 0), carrying a
    plane on which a 6 x 6 towel lies;
  * a paddle: a mocap body carrying a plane that faces down (euler 180 0 0).
    It comes down onto the towel from step 100, presses it from about step
    250 to 400, and lifts.

The paddle's pose is set before every step, in MuJoCo (`mocap_pos`) and
here (`mocap_pos`, `xpos`, `xipos`; FK skips a mocap body).

WHAT IS HELD, on each cone at tolerance 1e-14, for 600 steps:
  * the contacts are MuJoCo's, index by index: the same count, and the
    same position at every index (within 1e-9);
  * every position and velocity within 1e-11;
  * the Newton's iteration count equals MuJoCo's on every step. MuJoCo's
    own count never moves under three 1e-15 kicks, and its own spread stays
    at 4.3e-15 (measured).

NON-VACUITY: the paddle touches the towel on at least 150 steps (MuJoCo:
169 elliptic, 177 pyramidal, up to 18 contacts), and the table on every
step.

Run with:
    pixi run mojo run -I . tests/physics3d/test_flex_static_plane_vs_mujoco.mojo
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
from noeira.physics3d.kinematics.mocap import reset_mocap_from_model
from noeira.physics3d.gpu.constants import (
    META_IDX_NUM_CONTACTS,
    META_IDX_SOLVER_ACC_ITER,
    CONTACT_SIZE,
    CONTACT_IDX_POS_X,
)
from noeira.physics3d.flex import FlexWorld, add_flexes

comptime DT = DType.float64
comptime S = Scalar[DT]

comptime STEPS: Int = 600
comptime TOL: Float64 = 1e-11
comptime POS_TOL: Float64 = 1e-9


def _scene(cone: String) -> String:
    return (
        String('<mujoco>\n  <option timestep="0.002" integrator="discrete" solver="Newton" cone="') + cone
        + '" impratio="10" tolerance="1e-14" iterations="100"/>\n'
        + '  <size memory="50M"/>\n  <worldbody>\n'
        + '    <body name="table" pos="0.01 0.005 0.1" euler="4 3 0"><geom name="top" type="plane"'
        + ' size=".3 .3 .01" contype="2" conaffinity="0" friction="0.5"/></body>\n'
        + '    <body name="paddle" mocap="true" pos="0 0 0.14" euler="180 0 0"><geom name="pad" type="plane"'
        + ' size=".2 .2 .01" contype="2" conaffinity="0" friction="0.8"/></body>\n'
        + '    <flexcomp name="towel" type="grid" dim="2" count="6 6 1" spacing="0.02 0.02 0.02"'
        + ' pos="0 0 0.106" radius="0.002" mass="0.0075">\n'
        + '      <contact condim="3" friction="0.3" solref="0.01 1" solimp=".95 .99 .0001" selfcollide="none"'
        + ' contype="1" conaffinity="2"/>\n'
        + '      <edge equality="false"/>\n'
        + '      <elasticity young="1e6" poisson="0.3" thickness="3e-4" elastic2d="both" damping="0.01"/>\n'
        + '    </flexcomp>\n'
        + '  </worldbody>\n</mujoco>\n'
    )


def _paddle_z(s: Int) -> Float64:
    """Down from 0.14 over steps 100..280, held, up from step 400."""
    var z0 = 0.14
    if s < 100:
        return z0
    if s < 280:
        return z0 - Float64(s - 100) * 0.0002
    if s < 400:
        return z0 - 180.0 * 0.0002
    var z = z0 - 180.0 * 0.0002 + Float64(s - 400) * 0.0002
    return z if z < z0 else z0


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
    var table = Int(py=mm.body("table").id)
    var paddle = Int(py=mm.body("paddle").id)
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
    var dims = dims_from_flat(fmd, max_contacts=256)
    assert_true(dims.get_nv() == nv and dims.get_nq() == nq, "the loaded model does not have MuJoCo's nq, nv")
    assert_true(dims.get_nbody() == Int(py=mm.nbody), "the loaded model does not have MuJoCo's bodies")
    var m = Model[DT, DynDims](dims)
    build_model_runtime[DT](fmd, dims, m)
    var d = Data[DT, DynDims, 1](dims)
    assert_true(reset_mocap_from_model[DT, DynDims, 1](m, d) == 1, "the paddle is not a mocap body here")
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
    var worst_pos = 0.0
    var iter_off = 0
    var iter_self_off = 0
    var pad_steps = 0
    var top_steps = 0
    var most_pad = 0
    var self_max = 0.0
    for s in range(STEPS):
        var z = _paddle_z(s)
        md.mocap_pos[0][2] = z
        for k in range(3):
            kicked[k].mocap_pos[0][2] = z
        d.mocap_pos.data[3 * paddle + 2] = S(z)
        d.xpos.data[3 * paddle + 2] = S(z)
        d.xipos.data[3 * paddle + 2] = S(z)
        for i in range(nv):
            d.qfrc.data[i] = S(0)
        integ.flex.apply_passive[DynDims, 1](d)
        var it0 = Int(Float64(d.meta.data[META_IDX_SOLVER_ACC_ITER]))
        integ.step["cpu"](d, m)
        var it_ours = Int(Float64(d.meta.data[META_IDX_SOLVER_ACC_ITER])) - it0
        mujoco.mj_step(mm, md)
        var it_mj = Int(py=md.solver_niter[0])
        var sp = 0.0
        for k in range(3):
            mujoco.mj_step(mm, kicked[k])
            var e = Float64(py=np.abs(md.qvel - kicked[k].qvel).max())
            sp = e if e > sp else sp
            if Int(py=kicked[k].solver_niter[0]) != it_mj:
                iter_self_off += 1
        self_max = sp if sp > self_max else self_max
        var npad = 0
        var ntop = 0
        for c in range(Int(py=md.ncon)):
            var con = md.contact[c]
            var g = Int(py=con.geom[0])
            if g < 0:
                g = Int(py=con.geom[1])
            var b = Int(py=mm.geom_bodyid[g])
            if b == paddle:
                npad += 1
            elif b == table:
                ntop += 1
        if npad > 0:
            pad_steps += 1
        most_pad = npad if npad > most_pad else most_pad
        if ntop > 0:
            top_steps += 1
        var nc = Int(Float64(d.meta.data[META_IDX_NUM_CONTACTS]))
        if nc != Int(py=md.ncon):
            count_off += 1
        else:
            var bad = False
            var cpos = md.contact.pos.tolist()
            for c in range(nc):
                for r in range(3):
                    var e = abs(
                        Float64(d.contacts.data[c * CONTACT_SIZE + CONTACT_IDX_POS_X + r])
                        - Float64(py=cpos[c][r])
                    )
                    worst_pos = e if e > worst_pos else worst_pos
                    if e > POS_TOL:
                        bad = True
            if bad:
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
        if first_bad < 0 and (ev > TOL or eq > TOL):
            first_bad = s
            print("    first past", TOL, "at step", s, "|d qpos|", eq, "|d qvel|", ev,
                  "contacts ours", nc, "MuJoCo", Int(py=md.ncon))
        if it_ours != it_mj:
            iter_off += 1
            if iter_off <= 3:
                print("    step", s, "Newton iterations ours", it_ours, "MuJoCo", it_mj)
    print("  ", cone, "| steps the paddle touches", pad_steps, "(most", most_pad, ") | the table", top_steps,
          "| contact count off", count_off, "| list off", order_off, "first", first_order_off,
          "| worst contact position", worst_pos)
    print("   worst |d qpos|", worst_q, " |d qvel|", worst_v, "| first past", TOL, first_bad,
          "| MuJoCo vs itself |d qvel|", self_max, "| iterations off", iter_off,
          "| MuJoCo's own count moved", iter_self_off, "times")
    assert_true(pad_steps >= 150, "the paddle touched the towel on too few steps: the moving plane is not exercised")
    assert_true(top_steps == STEPS, "the towel left the table")
    assert_true(iter_self_off == 0, "MuJoCo's own iteration count moves under the kick: not a round-off case")
    assert_true(count_off == 0, "not MuJoCo's number of contacts on some step")
    assert_true(order_off == 0, "the contact list is not MuJoCo's, index by index")
    assert_true(first_bad < 0, "a position or a velocity is not MuJoCo's")
    assert_true(iter_off == 0, "not MuJoCo's number of Newton iterations")


def test_static_planes_elliptic() raises:
    print("--- a towel on a static table plane, pressed by a mocap paddle plane, elliptic ---")
    _run[ConeType.ELLIPTIC]()


def test_static_planes_pyramidal() raises:
    print("--- the same scene, pyramidal ---")
    _run[ConeType.PYRAMIDAL]()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
