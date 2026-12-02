"""D0's towel fold with the SO-101 (`d0_fold_ref.py`), this engine against
MuJoCo 4.0.1 on the same MJCF and the same joint targets every step.

The scene is the rig's arm (meshes for the links, boxes for the jaws, servo
joints with damping, armature and dry friction) and D0's towel (15 x 15,
self-collision on) on the desk; the script pinches the near corner, lifts
it, folds it over and opens. Each check runs twice: with
`<flag island="disable">` on both engines (one solve), and with MuJoCo's
default, constraint islands (`solver/islands.mojo`): the arm and the towel
are solved apart until the jaw joins them, each with its own exit scale.
The two differ: at D0's tolerance the towel is released with islands and
not without (both engines). The islands' own gate, with an island of no
row and an unconstrained dof, is `test_flex_islands_vs_mujoco`.

WHAT IS HELD, three ways, because the scene amplifies its own round-off
from step ~870 (the moving jaw rubbing the towel on the desk; measured,
MuJoCo against itself with every velocity 1e-15 off: 2.6e-14 at step 860,
3.1e-10 at 900, 1.3e-5 at 984, 2.7e-2 at 992):

1. Round-off, to step 860 (approach, descent, the towel landing): every
   position and velocity within 1e-11, the same number of contacts and of
   self-contacts on every step, the Newton's iteration count equal to
   MuJoCo's wherever MuJoCo's own holds under the kick.
2. MuJoCo's own band, steps 860 to 988: this engine's distance to MuJoCo
   stays within three times MuJoCo's distance to itself (running maxima).
3. The task, the whole fold at D0's settings (tolerance 1e-6, 100
   iterations): D0's measures (vertices held after the hold, the far half's
   drift, the near half's distance to its mirror image, the top) within
   twice MuJoCo's own spread under the kick, or 5 mm and 5 vertices.

Run with:
    pixi run mojo run -I . tests/physics3d/test_d0_fold_vs_mujoco.mojo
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

comptime ROUND_OFF_STEPS: Int = 860
comptime BAND_STEPS: Int = 988


def _fold(tol: Float64, iters: Int, steps: Int, check_round_off: Bool, check_task: Bool, islands: Bool = False) raises:
    var sys = Python.import_module("sys")
    sys.path.insert(0, "tests/physics3d")
    var d0r = Python.import_module("d0_fold_ref")
    var mujoco = Python.import_module("mujoco")
    var np = Python.import_module("numpy")
    var scene = String(py=d0r.scene_xml(tol, iters))
    var opt_end = String('iterations="') + String(iters) + '"/>'
    assert_true(scene.count(opt_end) == 1, "the scene's <option> is not where it is expected")
    if not islands:
        scene = scene.replace(opt_end, String('iterations="') + String(iters) + '"><flag island="disable"/></option>')

    var mm = mujoco.MjModel.from_xml_string(scene)
    var md = mujoco.MjData(mm)
    var dp = mujoco.MjData(mm)
    # MuJoCo against itself under three 1e-15 kicks (+, -, random signs):
    # in a chaotic stretch the amplification depends on the kick's
    # direction, and one kick is one point of the band (measured, islands
    # on, step 960: + 1.7e-7, - 8.9e-6, random 6e-7 to 2.8e-6)
    var dm = mujoco.MjData(mm)
    var dr = mujoco.MjData(mm)
    var tq = d0r.targets(mm)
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
    var dv = mujoco.MjData(mm)
    dv.qpos[:] = md.qpos
    mujoco.mj_fwdPosition(mm, dv)
    var v0 = dv.flexvert_xpos.copy()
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
    var integ = EulerIntegrator[
        DT, DynDims, ConeType.ELLIPTIC, 1, "newton", MAX_CONDIM=3, NOSLIP_ITER=0,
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
    var t_hold = Float64(py=d0r.T_HOLD) - 0.01
    var held_mj = -1
    var held_dp = -1
    var held_us = -1
    var held_spread = 0
    var dk = mujoco.MjData(mm)

    var worst_q = 0.0
    var worst_v = 0.0
    var first_bad = -1
    var count_off = 0
    var self_off = 0
    var iter_off = 0
    var ours_max = 0.0
    var self_max = 0.0
    var worst_ratio = 0.0
    var ratio_at = -1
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
        sp = sp if sp > sp2 else sp2
        sp = sp if sp > sp3 else sp3
        var mq = md.qpos.tolist()
        var mv = md.qvel.tolist()
        var ev = 0.0
        var eq = 0.0
        for i in range(nv):
            var e = abs(Float64(d.qvel.data[i]) - Float64(py=mv[i]))
            if e > ev:
                ev = e
        for i in range(nq):
            var e = abs(Float64(d.qpos.data[i]) - Float64(py=mq[i]))
            if e > eq:
                eq = e
        if check_round_off and s < ROUND_OFF_STEPS:
            if ev > worst_v:
                worst_v = ev
            if eq > worst_q:
                worst_q = eq
            if first_bad < 0 and (ev > 1e-11 or eq > 1e-11):
                first_bad = s
            if Int(Float64(d.meta.data[META_IDX_NUM_CONTACTS])) != Int(py=md.ncon):
                count_off += 1
            var nself = 0
            var ncm = Int(py=md.ncon)
            if ncm > 0:
                var fl = md.contact.flex.tolist()
                for k in range(ncm):
                    if Int(py=fl[k][0]) == 0 and Int(py=fl[k][1]) == 0:
                        nself += 1
            if nself != integ.flex.nself:
                self_off += 1
            # summed over MuJoCo's islands, as this engine counts them
            var it_mj = Int(py=d0r.niter(md))
            if it_mj == Int(py=d0r.niter(dp)) and it_ours != it_mj:
                iter_off += 1
                if iter_off <= 3:
                    print("    step", s, "Newton iterations ours", it_ours, "MuJoCo", it_mj)
        if check_round_off and s >= ROUND_OFF_STEPS and s < BAND_STEPS:
            # the running maxima of the two distances, compared once
            # MuJoCo's own has left round-off
            ours_max = ev if ev > ours_max else ours_max
            self_max = sp if sp > self_max else self_max
            if self_max > 1e-13:
                var r = ours_max / self_max
                if r > worst_ratio:
                    worst_ratio = r
                    ratio_at = s
        if check_round_off and (s == ROUND_OFF_STEPS - 1 or s % 32 == 31) and s < BAND_STEPS:
            print("    step", s + 1, "| contacts", Int(py=md.ncon), "self", integ.flex.nself, "| |d qvel| ours", ev,
                  "| MuJoCo vs itself", sp)
        if check_task and abs(Float64(s) * h - t_hold) < h / 2:
            held_mj = Int(py=d0r.held(md.flexvert_xpos))
            held_dp = Int(py=d0r.held(dp.flexvert_xpos))
            var h2 = Int(py=d0r.held(dm.flexvert_xpos))
            var h3 = Int(py=d0r.held(dr.flexvert_xpos))
            held_spread = abs(held_dp - held_mj)
            held_spread = held_spread if held_spread > abs(h2 - held_mj) else abs(h2 - held_mj)
            held_spread = held_spread if held_spread > abs(h3 - held_mj) else abs(h3 - held_mj)
            for i in range(nq):
                dk.qpos[i] = Float64(d.qpos.data[i])
            mujoco.mj_fwdPosition(mm, dk)
            held_us = Int(py=d0r.held(dk.flexvert_xpos))
    if check_round_off:
        print("  round-off, steps 0 to", ROUND_OFF_STEPS, "| worst |d qpos|", worst_q, " |d qvel|", worst_v,
              "| first past 1e-11", first_bad, "| steps with another count: contacts", count_off, "self", self_off,
              "Newton iterations", iter_off)
        print("  MuJoCo's band, steps", ROUND_OFF_STEPS, "to", BAND_STEPS, "| running max ours", ours_max,
              "MuJoCo vs itself", self_max, "| worst ratio", worst_ratio, "at step", ratio_at)
        assert_true(first_bad < 0, "a position or a velocity is not MuJoCo's before the scene amplifies its round-off")
        assert_true(count_off == 0, "not MuJoCo's number of contacts on some step")
        assert_true(self_off == 0, "not MuJoCo's number of self-contacts on some step")
        assert_true(iter_off == 0, "not MuJoCo's number of Newton iterations where MuJoCo's own holds")
        assert_true(self_max > 1e-9, "MuJoCo did not leave round-off in the band: it measures nothing")
        assert_true(worst_ratio <= 3.0, "this engine leaves MuJoCo faster than MuJoCo leaves itself")
    if check_task:
        for i in range(nq):
            dk.qpos[i] = Float64(d.qpos.data[i])
        mujoco.mj_fwdPosition(mm, dk)
        var mo = d0r.metrics(mm, v0, md.flexvert_xpos)
        var po = d0r.metrics(mm, v0, dp.flexvert_xpos)
        var po2 = d0r.metrics(mm, v0, dm.flexvert_xpos)
        var po3 = d0r.metrics(mm, v0, dr.flexvert_xpos)
        var oo = d0r.metrics(mm, v0, dk.flexvert_xpos)
        var top_mj = Float64(py=d0r.top(md.flexvert_xpos))
        var top_dp = Float64(py=d0r.top(dp.flexvert_xpos))
        var top_dm = Float64(py=d0r.top(dm.flexvert_xpos))
        var top_dr = Float64(py=d0r.top(dr.flexvert_xpos))
        var top_us = Float64(py=d0r.top(dk.flexvert_xpos))
        print("  the fold, tolerance", tol, "| held after the hold, far half's drift, near half to its mirror, top")
        print("    MuJoCo          ", held_mj, Float64(py=mo[0]), Float64(py=mo[1]), top_mj)
        print("    MuJoCo, kicked +", held_dp, Float64(py=po[0]), Float64(py=po[1]), top_dp)
        print("    MuJoCo, kicked -", Int(py=d0r.held(dm.flexvert_xpos)), Float64(py=po2[0]), Float64(py=po2[1]), top_dm)
        print("    MuJoCo, kicked r", Int(py=d0r.held(dr.flexvert_xpos)), Float64(py=po3[0]), Float64(py=po3[1]), top_dr)
        print("    this engine     ", held_us, Float64(py=oo[0]), Float64(py=oo[1]), top_us)
        var band_h = 2 * held_spread
        band_h = band_h if band_h > 5 else 5
        assert_true(abs(held_us - held_mj) <= band_h, "not MuJoCo's grasp")
        for k in range(2):
            var sk = abs(Float64(py=po[k]) - Float64(py=mo[k]))
            var s2k = abs(Float64(py=po2[k]) - Float64(py=mo[k]))
            var s3k = abs(Float64(py=po3[k]) - Float64(py=mo[k]))
            sk = sk if sk > s2k else s2k
            sk = sk if sk > s3k else s3k
            var b = 2.0 * sk
            b = b if b > 0.005 else 0.005
            assert_true(abs(Float64(py=oo[k]) - Float64(py=mo[k])) <= b, "not MuJoCo's fold")
        var st = abs(top_dp - top_mj)
        st = st if st > abs(top_dm - top_mj) else abs(top_dm - top_mj)
        st = st if st > abs(top_dr - top_mj) else abs(top_dr - top_mj)
        var bt = 2.0 * st
        bt = bt if bt > 0.005 else 0.005
        assert_true(abs(top_us - top_mj) <= bt, "not MuJoCo's towel at the end")
        if islands:
            # D0's task, both engines: grasped (5 % of the vertices above
            # 15 mm at the end of the hold) and released (nothing above
            # 30 mm at the end)
            assert_true(held_mj >= 12 and held_us >= 12, "the towel was not grasped")
            assert_true(top_mj < 0.03 and top_us < 0.03, "the towel was not released")


def test_round_off_then_mujocos_band() raises:
    print("--- D0's fold: round-off, then MuJoCo's own band (tolerance 1e-14) ---")
    _fold(1e-14, 500, BAND_STEPS, True, False)


def test_the_fold_at_d0s_settings() raises:
    print("--- D0's fold: the task, whole (tolerance 1e-6, 100 iterations) ---")
    _fold(1e-6, 100, 5300, False, True)


def test_islands_round_off_then_mujocos_band() raises:
    print("--- D0's fold with MuJoCo's islands: round-off, then MuJoCo's own band (tolerance 1e-14) ---")
    _fold(1e-14, 500, BAND_STEPS, True, False, True)


def test_islands_the_fold_at_d0s_settings() raises:
    # MuJoCo's default: the arm and the towel are islands until the jaw
    # joins them, each solved alone (`solver/islands.mojo`); at D0's loose
    # tolerance that is what releases the towel
    print("--- D0's fold with MuJoCo's islands: the task, whole (tolerance 1e-6, 100 iterations) ---")
    _fold(1e-6, 100, 5300, False, True, True)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
