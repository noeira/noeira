"""A soft block (a trilinear flex) grasped from the side by two moving jaws
and lifted, from MJCF, step for step against MuJoCo 4.0.1 loading the same
text.

WHAT IS HELD: an interpolated flex against geoms of MOVING bodies
(`flex/world.mojo`): the geom's pose from its body now, side B of the
contact its body, the contacts sorted by body as MuJoCo's broadphase sorts
its pairs (the world's first) and, within a body, by geom (one filter group
a geom); the box against every tetrahedron by the convex routine, the
contacts of a geom reduced to MuJoCo's 50. Under `discrete`, with the
flex's stiffness rows in the solve. Compared after every step: every
position and velocity (the 18 nodes and the two slides), the number of
contacts, and the Newton's iteration count where MuJoCo's own holds under a
1e-15 kick.

The scene (`g6e4/probe_grasp.py` in the notes): a 4 cm block of 2x1x2
trilinear cells stands on the floor between two plates; the left plate
rides a carriage on a vertical servo slide, the right one a horizontal
servo slide on the carriage. The right plate closes (step 100) and squeezes
the block against the left one, the carriage lifts (from step 300) and
holds it ~5.7 cm up (the lift ends at step 600), by friction alone (no
floor contact left), slipping 0.7 mm (elliptic) or 1.3 mm (pyramidal) in
the last 300 steps. The plates touch nothing but the block
(`contype` 2, `conaffinity` 0; the block's `conaffinity` 3), so no rigid
contact sits between the flex contacts in MuJoCo's list.

THE MESH CASES: the same scene with mesh plates, `mjc_ConvexElem` with a
mesh as object 1 (`flex/convex.mojo`, `convex_tetrahedron_mesh`): the left
plate the 8-vertex `mc_cube.stl` scaled (support by brute force), the
right a 200-vertex disc `ngon100_prism.stl` scaled (MuJoCo's hill-climbing
support past `mjMESH_HILLCLIMB_MIN` = 10 vertices). Both meshes come back
from MuJoCo's compiler turned to their principal axes.

Run with:
    pixi run mojo run -I . tests/physics3d/test_flex_interp_grasp_vs_mujoco.mojo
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
from noeira.physics3d.dynamics.actuation import apply_actions_fields
from noeira.physics3d.gpu.constants import META_IDX_NUM_CONTACTS, META_IDX_SOLVER_ACC_ITER
from noeira.physics3d.flex import FlexWorld, add_flexes

comptime DT = DType.float64
comptime S = Scalar[DT]


comptime BOX_LEFT = String('type="box" size=".004 .03 .025"')
comptime BOX_RIGHT = String('type="box" size=".004 .03 .025"')
comptime MESH_ASSET = String(
    '  <asset>\n    <mesh name="plate" file="tests/physics3d/assets/mc_cube.stl" scale="0.08 0.6 0.5"/>\n'
    + '    <mesh name="pad" file="tests/physics3d/assets/ngon100_prism.stl" scale="0.4 0.6 0.6"/>\n  </asset>\n'
)
comptime MESH_LEFT = String('type="mesh" mesh="plate"')
comptime MESH_RIGHT = String('type="mesh" mesh="pad"')


def _scene(
    cone: String, tol: String = String("1e-14"), asset: String = String(""),
    left: String = BOX_LEFT, right: String = BOX_RIGHT,
) -> String:
    return (
        String('<mujoco>\n  <size memory="80M"/>\n  <option solver="Newton" timestep="2e-3" integrator="discrete" cone="')
        + cone + '" tolerance="' + tol + '" iterations="500"><flag island="disable"/></option>\n' + asset + '  <worldbody>\n'
        + '    <geom name="floor" type="plane" size="3 3 .1" euler="2 -3 0" friction="0.7 0.01 0.001"/>\n'
        + '    <body name="carriage" pos="0 0 0.03">\n'
        + '      <joint name="lift" type="slide" axis="0 0 1" damping="10"/>\n'
        + '      <geom name="left" ' + left + ' pos="-0.0245 0 0" contype="2" conaffinity="0" friction="1 0.01 0.001" mass="0.1"/>\n'
        + '      <body name="right" pos="0.05 0 0">\n'
        + '        <joint name="close" type="slide" axis="1 0 0" damping="2"/>\n'
        + '        <geom name="rightg" ' + right + ' contype="2" conaffinity="0" friction="1 0.01 0.001" mass="0.05"/>\n'
        + '      </body>\n    </body>\n'
        + '    <flexcomp type="grid" count="5 5 5" spacing=".01 .01 .01" pos="0 0.002 0.0215" dim="3" radius=".001"'
        + ' mass="0.03" name="block" dof="trilinear" cellcount="2 1 2"><elasticity young="3e4" poisson="0.3"'
        + ' damping="0.002"/><contact condim="3" solref="0.01 1" solimp=".95 .99 .0001" friction="0.5"'
        + ' contype="1" conaffinity="3" selfcollide="none"/></flexcomp>\n'
        + '  </worldbody>\n  <actuator><position joint="lift" kp="300"/><position joint="close" kp="100"/></actuator>\n'
        + '</mujoco>\n'
    )


def _ctrl(s: Int) -> List[Float64]:
    """The script: close the right plate at step 100, lift from step 300."""
    var lift = 0.0
    if s >= 300:
        lift = Float64(s - 300) * 0.0002
        if lift > 0.06:
            lift = 0.06
    return [lift, 0.0 if s < 100 else -0.035]


def _grasp[CONE: Int](
    steps: Int, tol: Float64, solver_tol: String = String("1e-14"), mesh: Bool = False,
    min_left: Int = 50, min_right: Int = 40, want_slip: Bool = True,
) raises:
    var mujoco = Python.import_module("mujoco")
    var np = Python.import_module("numpy")
    var cone = String("elliptic") if CONE == ConeType.ELLIPTIC else String("pyramidal")
    var scene = _scene(cone, solver_tol)
    if mesh:
        scene = _scene(cone, solver_tol, MESH_ASSET, MESH_LEFT, MESH_RIGHT)
    var mm = mujoco.MjModel.from_xml_string(scene)
    var md = mujoco.MjData(mm)
    var dp = mujoco.MjData(mm)
    var nv = Int(py=mm.nv)

    var flat = expand_mjcf(scene, String("."))
    var fmd = parse_xml_full(flat, String("."))
    var dims = dims_from_flat(fmd, max_contacts=512, nmesh_verts=256)
    assert_true(dims.get_nv() == nv and dims.get_nq() == Int(py=mm.nq), "the loaded model does not have MuJoCo's nq, nv")
    var m = Model[DT, DynDims](dims)
    build_model_runtime[DT](fmd, dims, m)
    var sf = spec_fields_runtime[DT](fmd, dims, m)
    var d = Data[DT, DynDims, 1](dims)
    var integ = EulerIntegrator[
        DT, DynDims, CONE, 1, "newton", MAX_CONDIM=3, NOSLIP_ITER=0,
        CRBA_TREEWALK=True, FLEX=FlexWorld[DT], DISCRETE=True,
    ](dims)
    var specs = flexcomps_of_mjcf(scene, String("."))
    add_flexes[DT, DynDims](integ.flex, specs, fmd, m, dims)
    for i in range(Int(py=mm.nq)):
        d.qpos.data[i] = sf.qpos0.data[i]
    for i in range(nv):
        d.qvel.data[i] = S(0)
        dp.qvel[i] = 1e-15
    var act = List[S](length=2, fill=S(0))

    var worst_q = 0.0
    var worst_v = 0.0
    var first_bad = -1
    var count_mismatch = 0
    var first_count_mismatch = -1
    var left_total = 0
    var right_total = 0
    var floor_after_lift = 0
    var spread = 0.0
    var bottom_end = 0.0
    var bottom_at_700 = 0.0
    var iter_mismatch = 0
    for s in range(steps):
        var ctrl = _ctrl(s)
        for k in range(2):
            md.ctrl[k] = ctrl[k]
            dp.ctrl[k] = ctrl[k]
        for i in range(nv):
            d.qfrc.data[i] = S(0)
        apply_actions_fields[DT](sf, d, ctrl, act, fmd.timestep)
        integ.flex.apply_passive[DynDims, 1](d)
        var it0 = Int(Float64(d.meta.data[META_IDX_SOLVER_ACC_ITER]))
        integ.step["cpu"](d, m)
        var it_ours = Int(Float64(d.meta.data[META_IDX_SOLVER_ACC_ITER])) - it0
        mujoco.mj_step(mm, md)
        mujoco.mj_step(mm, dp)
        var it_mj = Int(py=md.solver_niter[0])
        if it_mj == Int(py=dp.solver_niter[0]) and it_ours != it_mj:
            iter_mismatch += 1
            if iter_mismatch <= 3:
                print("    step", s, "Newton iterations ours", it_ours, "MuJoCo", it_mj)
        var sp = Float64(py=np.abs(md.qvel - dp.qvel).max())
        if sp > spread:
            spread = sp
        var nc = Int(Float64(d.meta.data[META_IDX_NUM_CONTACTS]))
        var ncm = Int(py=md.ncon)
        if nc != ncm:
            count_mismatch += 1
            if first_count_mismatch < 0:
                first_count_mismatch = s
                print("    step", s, "contacts ours", nc, "MuJoCo", ncm)
        var nl = 0
        var nr = 0
        var nf = 0
        if ncm > 0:
            var ge = md.contact.geom.tolist()
            for c in range(ncm):
                var g0 = Int(py=ge[c][0])
                if g0 == 1:
                    nl += 1
                elif g0 == 2:
                    nr += 1
                else:
                    nf += 1
        left_total += nl
        right_total += nr
        if s >= 600:
            floor_after_lift += nf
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
        var zlow = Float64(py=md.flexvert_xpos.min(axis=0)[2])
        if s == 699:
            bottom_at_700 = zlow
        bottom_end = zlow
        if s % 100 == 99:
            print("    step", s + 1, "| contacts", nc, "left", nl, "right", nr, "floor", nf, "| |d qvel|", step_v,
                  "| MuJoCo vs itself", sp, "| block bottom", zlow)
    print("  grasp and lift", cone, "mesh plates" if mesh else "box plates", "| nv", nv, "| steps", steps, "| plate contacts", left_total, right_total,
          "| floor contacts after step 600", floor_after_lift, "| block bottom", bottom_end,
          "slipped", bottom_at_700 - bottom_end, "after step 700")
    print("    worst |d qpos|", worst_q, " worst |d qvel|", worst_v, "| first step past the bound", first_bad,
          "| steps with another contact count", count_mismatch, "| Newton iterations off", iter_mismatch)
    print("    MuJoCo against itself, velocities 1e-15 off: worst", spread)
    assert_true(
        left_total >= 200 * min_left and right_total >= 200 * min_right,
        "the plates hardly held the block: the gate measures nothing",
    )
    assert_true(floor_after_lift == 0 and bottom_end > 0.04, "the block was not lifted off the floor: friction did not hold it")
    if want_slip:
        assert_true(bottom_at_700 - bottom_end > 1e-4, "the block did not slip: the friction cone's edge is not exercised")
    assert_true(count_mismatch == 0, "not MuJoCo's number of contacts on some step")
    assert_true(iter_mismatch == 0, "not MuJoCo's number of Newton iterations on a step where MuJoCo's own holds")
    var bound = tol if tol > 10.0 * spread else 10.0 * spread
    assert_true(worst_q <= bound, "the positions are not MuJoCo's")
    assert_true(worst_v <= bound, "the velocities are not MuJoCo's")


def test_grasp_and_lift_elliptic() raises:
    print("--- a soft block grasped from the side and lifted by moving plates ---")
    _grasp[ConeType.ELLIPTIC](1000, 1e-11)


def test_grasp_and_lift_pyramidal() raises:
    _grasp[ConeType.PYRAMIDAL](1000, 1e-11)


def test_grasp_and_lift_mesh_elliptic() raises:
    print("--- the same with mesh plates: 8 vertices on the left, a 200-vertex disc on the right ---")
    _grasp[ConeType.ELLIPTIC](1000, 1e-11, mesh=True, min_right=10)


def test_grasp_and_lift_mesh_pyramidal() raises:
    # this one sticks: the block rises 0.1 mm after step 700 (measured), so
    # the slip is asked of the three other cases only
    _grasp[ConeType.PYRAMIDAL](1000, 1e-11, mesh=True, min_right=10, want_slip=False)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
