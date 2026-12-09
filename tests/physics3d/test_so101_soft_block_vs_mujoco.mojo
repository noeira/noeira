"""The SO-101 picking a soft block (`so101_block_ref.py`): D0's rig (the arm,
meshes for the links, boxes for the jaws, servo joints with damping,
armature and dry friction) and a 3 cm trilinear block on the desk; the
script comes down beside it, closes, lifts it 5 cm and holds. This engine
against MuJoCo 4.0.1 on the same MJCF and the same joint targets every
step, `discrete`, Newton at tolerance 1e-14, islands off.

WHAT IS HELD, over the 2250 steps: every position and velocity within
1e-11 or ten times MuJoCo's worst distance to itself under three 1e-15
kicks (+, -, random signs) over the run; on every step the same number of
contacts and the Newton's iteration count equal to MuJoCo's wherever
MuJoCo's own holds under the + kick.

⚠ THE BAND IS THE RUN'S, NOT A RUNNING ONE. The lift's start (step ~1220)
amplifies round-off, and WHEN a 1e-15 kick grows depends on its direction
(D0 measured the same). Measured, pyramidal: this engine 3.05e-11 at step
1221 while MuJoCo's three kicks were still at 2.85e-12, then MuJoCo's own
reached 7.0e-11 (step ~1500) and this engine's stayed at 3.2e-11. The
first step past the running band is printed, not asserted.
Not vacuous: both jaws touch the block for hundreds of steps, and the
block is held above 2 cm with no desk contact for the whole hold (steps
1800 to 2250), in MuJoCo and here.

What it adds to `test_flex_interp_grasp_vs_mujoco`: the jaws on the arm's
chain (their Jacobians through five servo joints and the gripper's), the
arm's meshes in the scene, the volume against the desk and both jaws at
once.

Run with:
    pixi run mojo run -I . tests/physics3d/test_so101_soft_block_vs_mujoco.mojo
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


def _pick[CONE: Int]() raises:
    var sys = Python.import_module("sys")
    sys.path.insert(0, "tests/physics3d")
    var ref_ = Python.import_module("so101_block_ref")
    var d0r = Python.import_module("d0_fold_ref")
    var mujoco = Python.import_module("mujoco")
    var np = Python.import_module("numpy")
    var cone = String("elliptic") if CONE == ConeType.ELLIPTIC else String("pyramidal")
    var scene = String(py=ref_.scene_xml(1e-14, 500, cone))
    var mm = mujoco.MjModel.from_xml_string(scene)
    var md = mujoco.MjData(mm)
    var dp = mujoco.MjData(mm)
    var dm = mujoco.MjData(mm)
    var dr = mujoco.MjData(mm)
    var tq = ref_.targets(mm)
    var ts = tq[0]
    var qs = tq[1]
    for j in range(6):
        md.qpos[j] = qs[0][j]
        md.ctrl[j] = qs[0][j]
    mujoco.mj_forward(mm, md)
    dp.qpos[:] = md.qpos
    dp.qvel[:] = md.qvel + 1e-15
    dm.qpos[:] = md.qpos
    dm.qvel[:] = md.qvel - 1e-15
    dr.qpos[:] = md.qpos
    var rng = np.random.default_rng(0)
    dr.qvel[:] = md.qvel + rng.choice(Python.list(-1e-15, 1e-15), Int(py=mm.nv))
    var nv = Int(py=mm.nv)
    var nq = Int(py=mm.nq)
    var names = List[String]()
    for g in range(Int(py=mm.ngeom)):
        names.append(String(py=mujoco.mj_id2name(mm, mujoco.mjtObj.mjOBJ_GEOM, g)))

    var flat = expand_mjcf(scene, String("."))
    var fmd = parse_xml_full(flat, String("."))
    var dims = dims_from_flat(fmd, max_contacts=1024, nmesh_verts=20000)
    assert_true(dims.get_nv() == nv and dims.get_nq() == nq, "the loaded model does not have MuJoCo's nq, nv")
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
    var q0 = md.qpos.tolist()
    for i in range(nq):
        d.qpos.data[i] = S(Float64(py=q0[i]))
    for i in range(nv):
        d.qvel.data[i] = S(0)
    var act = List[S](length=6, fill=S(0))
    var h = Float64(py=mm.opt.timestep)
    var steps = Int(Float64(py=ref_.T_END) / h + 0.5)

    var worst_q = 0.0
    var worst_v = 0.0
    var spread = 0.0
    var first_bad = -1
    var count_off = 0
    var iter_off = 0
    var fixed_steps = 0
    var moving_steps = 0
    var held_mj = 0
    var held_us = 0
    var desk_in_hold = 0
    for s in range(steps):
        var c = d0r.ctrl(Float64(s) * h, ts, qs)
        var ctrl = List[Float64]()
        for j in range(6):
            ctrl.append(Float64(py=c[j]))
            md.ctrl[j] = c[j]
            dp.ctrl[j] = c[j]
            dm.ctrl[j] = c[j]
            dr.ctrl[j] = c[j]
        for i in range(nv):
            d.qfrc.data[i] = S(0)
        apply_actions_fields[DT](sf, d, ctrl, act, fmd.timestep)
        integ.flex.apply_passive[DynDims, 1](d)
        var it0 = Int(Float64(d.meta.data[META_IDX_SOLVER_ACC_ITER]))
        integ.step["cpu"](d, m)
        var it_ours = Int(Float64(d.meta.data[META_IDX_SOLVER_ACC_ITER])) - it0
        mujoco.mj_step(mm, md)
        mujoco.mj_step(mm, dp)
        mujoco.mj_step(mm, dm)
        mujoco.mj_step(mm, dr)
        var sp = Float64(py=np.abs(md.qvel - dp.qvel).max())
        var sp2 = Float64(py=np.abs(md.qvel - dm.qvel).max())
        var sp3 = Float64(py=np.abs(md.qvel - dr.qvel).max())
        sp = max(sp, max(sp2, sp3))
        if sp > spread:
            spread = sp
        var mq = md.qpos.tolist()
        var mv = md.qvel.tolist()
        for i in range(nv):
            var e = abs(Float64(d.qvel.data[i]) - Float64(py=mv[i]))
            if e > worst_v:
                worst_v = e
            if first_bad < 0 and e > max(1e-11, 10.0 * spread):
                first_bad = s
        for i in range(nq):
            var e = abs(Float64(d.qpos.data[i]) - Float64(py=mq[i]))
            if e > worst_q:
                worst_q = e
        var nc = Int(Float64(d.meta.data[META_IDX_NUM_CONTACTS]))
        var ncm = Int(py=md.ncon)
        if nc != ncm:
            count_off += 1
            if count_off <= 3:
                print("    step", s, "contacts ours", nc, "MuJoCo", ncm)
        var it_mj = Int(py=d0r.niter(md))
        if it_mj == Int(py=d0r.niter(dp)) and it_ours != it_mj:
            iter_off += 1
            if iter_off <= 3:
                print("    step", s, "Newton iterations ours", it_ours, "MuJoCo", it_mj)
        var nfix = 0
        var nmov = 0
        var ndesk = 0
        if ncm > 0:
            var ge = md.contact.geom.tolist()
            for k in range(ncm):
                var g0 = Int(py=ge[k][0])
                if g0 < 0:
                    continue
                if names[g0].startswith("fixed_finger"):
                    nfix += 1
                elif names[g0].startswith("moving_jaw"):
                    nmov += 1
                elif names[g0] == "desk":
                    ndesk += 1
        if nfix > 0:
            fixed_steps += 1
        if nmov > 0:
            moving_steps += 1
        if s >= 1800:
            desk_in_hold += ndesk
            if Float64(py=md.flexvert_xpos.min(axis=0)[2]) > 0.02:
                held_mj += 1
            # this engine's block: its nodes on their slides, the vertices
            # of one trilinear cell are its nodes' (the corners)
            var low = 1e9
            for k in range(Int(py=mm.flex_nodenum[0])):
                var b = Int(py=mm.flex_nodebodyid[k])
                var za = Int(py=mm.jnt_qposadr[mm.body_jntadr[b]]) + 2
                var z = Float64(py=mm.body_pos[b][2]) + Float64(d.qpos.data[za])
                if z < low:
                    low = z
            if low > 0.02:
                held_us += 1
        if s % 250 == 249:
            print("    step", s + 1, "| contacts", nc, "fixed", nfix, "moving", nmov, "desk", ndesk,
                  "| |d qvel|", worst_v, "| MuJoCo vs itself", spread)
    print("  SO-101 picks a soft block,", cone, "| nv", nv, "| steps", steps,
          "| steps touching: fixed finger", fixed_steps, "moving jaw", moving_steps,
          "| held above 2 cm, steps of 450: MuJoCo", held_mj, "ours", held_us, "| desk contacts in the hold", desk_in_hold)
    print("    worst |d qpos|", worst_q, " worst |d qvel|", worst_v, "| first step past the RUNNING band (not asserted)", first_bad,
          "| steps with another contact count", count_off, "| Newton iterations off", iter_off)
    print("    MuJoCo against itself, velocities 1e-15 off: worst", spread)
    assert_true(fixed_steps > 300 and moving_steps > 300, "the jaws hardly touched the block: the gate measures nothing")
    assert_true(held_mj == 450 and desk_in_hold == 0, "MuJoCo did not hold the block up: the scene is not a pick")
    assert_true(held_us == 450, "this engine did not hold the block up")
    assert_true(count_off == 0, "not MuJoCo's number of contacts on some step")
    assert_true(iter_off == 0, "not MuJoCo's number of Newton iterations on a step where MuJoCo's own holds")
    var bound = max(1e-11, 10.0 * spread)
    assert_true(worst_v <= bound, "the velocities are not MuJoCo's")
    assert_true(worst_q <= bound, "the positions are not MuJoCo's")


def test_pick_elliptic() raises:
    print("--- the SO-101 picks a soft block (D0's rig) ---")
    _pick[ConeType.ELLIPTIC]()


def test_pick_pyramidal() raises:
    _pick[ConeType.PYRAMIDAL]()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
