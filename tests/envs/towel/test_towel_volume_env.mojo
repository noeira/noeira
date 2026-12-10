"""`volume_env.SoftBlockBatchedGpuEnv` (G6e4) against the same env definition
on the CPU engine, on the SO-101 picking a soft block
(`tests/physics3d/so101_block_ref.py`). NVIDIA, a volume build:

    pixi run mojo build -I . -D NOEIRA_TOWEL_VOLUME=1 [-D NOEIRA_TOWEL_F64] \\
        tests/envs/towel/test_towel_volume_env.mojo -o <bin>

THE REFERENCE is written here, from MuJoCo's model where it can be (not
from the env's tables): the reset state (MuJoCo's `qpos0`, the arm at the
script's first targets, at rest), the action of policy step p (the
script's targets at its time, mapped into [-1, 1] by MuJoCo's
`ctrlrange` and rounded to the slab's `DT`), its ctrl (the action mapped back, held `FS` physics steps,
each `apply_actions_fields`, the flex's passive force, `integ.step`), the
block's centre and velocity (the nodes' bodies' MuJoCo positions plus
their slides, averaged) and the task's observation and reward
(`LiftBlockTask`'s functions). The CPU runs the episode's `P` policy
steps from the reset.

THE DEVICE: a world every `EVERY` policy steps, loaded with the CPU's
state, warm start and step count there (the count modulo `MS`), then `K`
policy steps at the CPU's actions.

  [1] each step: the observation and the reward in float64 against the
      CPU's (`TOL_OBS`, `TOL_REW`), and the `DT` slabs the cast of them;
  [2] `done` where the time limit falls (`MS` policy steps), and only
      there; after `selective_reset_batch` a done world's observation is
      the reset state's (`TOL_RESET`), the others untouched;
  [3] `reset_batch`: every world's observation the reset state's;
  [4] no flag; not vacuous: the episode lifts the block (the CPU's reward
      rises from -LIFT past -0.03) and some worlds' rewards moved.
"""

from std.math import abs, sqrt
from std.testing import assert_true
from std.python import Python, PythonObject
from max.gpu.host import DeviceContext

from noeira.physics3d.fields import Model, Data, DynDims
from noeira.physics3d.types import ConeType
from noeira.physics3d.parser.full_parser import parse_xml_full
from noeira.physics3d.parser.expander import expand_mjcf, flexcomps_of_mjcf
from noeira.physics3d.parser.runtime_load import dims_from_flat, build_model_runtime, spec_fields_runtime
from noeira.physics3d.integrator.euler import EulerIntegrator
from noeira.physics3d.dynamics.actuation import apply_actions_fields
from noeira.physics3d.flex import FlexWorld, add_flexes
from noeira.nn.constants import DT as FDT
from noeira.envs.towel.gpu.config import TOWEL_F64
from noeira.envs.towel.gpu.volume_env import SoftBlockBatchedGpuEnv
from noeira.envs.towel.volume_tasks import LiftBlockTask, V3

comptime DT = DType.float64
comptime S = Scalar[DT]
comptime FS = 10  # physics steps a policy step
comptime MS = 100  # policy steps an episode
comptime EVERY = 3
comptime K = 6
comptime NU = 6
# measured on an RTX 5090 (10 Dec 2026), 74 worlds x 6 policy steps:
# float64 obs 8.0e-10, reward 7.7e-12; float32 obs 2.1e-3 and 1.3e-3 on
# two runs (a node's velocity where a jaw touches, `test_towel_volume_chain`;
# the float32 chain is not bit-reproducible run to run), reward 4.8e-6
comptime TOL_OBS = 1e-7 if TOWEL_F64 else 1e-2
comptime TOL_REW = 1e-9 if TOWEL_F64 else 5e-5
comptime TOL_RESET = 1e-15


def main() raises:
    var sys = Python.import_module("sys")
    sys.path.insert(0, "tests/physics3d")
    var ref_ = Python.import_module("so101_block_ref")
    var d0r = Python.import_module("d0_fold_ref")
    var mujoco = Python.import_module("mujoco")
    var scene = String(py=ref_.scene_xml(1e-10, 100, "elliptic"))
    var mm = mujoco.MjModel.from_xml_string(scene)
    var tq = ref_.targets(mm)
    var ts = tq[0]
    var qs = tq[1]
    var h = Float64(py=mm.opt.timestep)
    var P = Int(Float64(py=ref_.T_END) / (h * Float64(FS)) + 0.5)
    var lo = List[Float64]()
    var hi = List[Float64]()
    var arm_q0 = List[Float64]()
    for a in range(NU):
        lo.append(Float64(py=mm.actuator_ctrlrange[a][0]))
        hi.append(Float64(py=mm.actuator_ctrlrange[a][1]))
        arm_q0.append(Float64(py=qs[0][a]))
    var nn = Int(py=mm.flex_nodenum[0])
    var nb0 = List[Float64]()
    for k in range(nn):
        var bp = mm.body_pos[Int(py=mm.flex_nodebodyid[k])]
        for r in range(3):
            nb0.append(Float64(py=bp[r]))

    # ---- the CPU's env
    var flat = expand_mjcf(scene, String("."))
    var fmd = parse_xml_full(flat, String("."))
    var dims = dims_from_flat(fmd, max_contacts=1024, nmesh_verts=20000)
    var m = Model[DT, DynDims](dims)
    build_model_runtime[DT](fmd, dims, m)
    var sf = spec_fields_runtime[DT](fmd, dims, m)
    var d = Data[DT, DynDims, 1](dims)
    var integ = EulerIntegrator[
        DT, DynDims, ConeType.ELLIPTIC, 1, "newton", MAX_CONDIM=3, NOSLIP_ITER=0,
        CRBA_TREEWALK=True, FLEX=FlexWorld[DT], DISCRETE=True,
    ](dims)
    add_flexes[DT, DynDims](integ.flex, flexcomps_of_mjcf(scene, String(".")), fmd, m, dims)
    var nq = dims.get_nq()
    var nv = dims.get_nv()
    var NOB = 2 * NU + LiftBlockTask.NOBS
    var q0 = mm.qpos0.tolist()
    var reset_state = List[Float64]()
    for i in range(nq):
        reset_state.append(arm_q0[i] if i < NU else Float64(py=q0[i]))
    for _ in range(nv):
        reset_state.append(0.0)

    def centre(st: List[Float64], b: Int, nq: Int, nb0: List[Float64], vel: Bool) -> V3:
        var nn = len(nb0) // 3
        var c = V3(fill=0.0)
        for k in range(nn):
            for r in range(3):
                c[r] += st[b + nq + 6 + 3 * k + r] if vel else nb0[3 * k + r] + st[b + 6 + 3 * k + r]
        for r in range(3):
            c[r] = c[r] / Float64(nn)
        return c^

    def obs_rew(st: List[Float64], b: Int, nq: Int, nb0: List[Float64], c0: V3, mut out: List[Float64]) -> Float64:
        for i in range(6):
            out.append(st[b + i])
        for i in range(6):
            out.append(st[b + nq + i])
        var c = centre(st, b, nq, nb0, False)
        var v = centre(st, b, nq, nb0, True)
        for k in range(LiftBlockTask.NOBS):
            out.append(LiftBlockTask.obs(c, v, c0, k))
        return LiftBlockTask.reward(c, v, c0)

    var c0 = centre(reset_state, 0, nq, nb0, False)
    var reset_obs = List[Float64]()
    _ = obs_rew(reset_state, 0, nq, nb0, c0, reset_obs)
    for i in range(nq):
        d.qpos.data[i] = S(reset_state[i])
    var act = List[S](length=NU, fill=S(0))
    var STATE = List[Float64]()  # by policy step: qpos, qvel
    var QWS = List[Float64]()
    var ACT = List[Float64]()
    var OBS = List[Float64]()
    var REW = List[Float64]()
    for p in range(P + 1):
        var b = len(STATE)
        for i in range(nq):
            STATE.append(Float64(d.qpos.data[i]))
        for i in range(nv):
            STATE.append(Float64(d.qvel.data[i]))
            QWS.append(Float64(d.qacc_warmstart.data[i]))
        REW.append(obs_rew(STATE, b, nq, nb0, c0, OBS))
        if p == P:
            break
        var c = d0r.ctrl(Float64(p * FS) * h, ts, qs)
        var ctrl = List[Float64]()
        for a in range(NU):
            # the action as the slab holds it (`DT`)
            var x = Float64(Scalar[FDT](2.0 * (Float64(py=c[a]) - lo[a]) / (hi[a] - lo[a]) - 1.0))
            ACT.append(x)
            var xc = min(1.0, max(-1.0, x))
            ctrl.append(lo[a] + 0.5 * (xc + 1.0) * (hi[a] - lo[a]))
        for _ in range(FS):
            for i in range(nv):
                d.qfrc.data[i] = S(0)
            apply_actions_fields[DT](sf, d, ctrl, act, fmd.timestep)
            integ.flex.apply_passive[DynDims, 1](d)
            integ.step["cpu"](d, m)
    var rmax = -1e9
    for p in range(P + 1):
        rmax = max(rmax, REW[p])
    print("CPU env:", P, "policy steps | reward at the reset", REW[0], "| best", rmax, "| at the end", REW[P])

    # ---- the device
    var starts = List[Int]()
    var p0 = 0
    while p0 + K <= P:
        starts.append(p0)
        p0 += EVERY
    var nw = len(starts)
    var ctx = DeviceContext()
    var env = SoftBlockBatchedGpuEnv[LiftBlockTask](ctx, nw, scene, arm_q0, FS, MS)
    var snw = nq + nv

    # [3] the reset
    var e_reset = 0.0
    var ob = env.obs64_host(ctx)
    for w in range(nw):
        for k in range(NOB):
            e_reset = max(e_reset, abs(ob[w * NOB + k] - reset_obs[k]))
    print("[3] the reset's observation against the reference's:", e_reset)


    # [1] [2] K policy steps from each world's start
    var st = List[Float64]()
    var ws = List[Float64]()
    var stp = List[Int]()
    for w in range(nw):
        var p = starts[w]
        for i in range(snw):
            st.append(STATE[p * snw + i])
        for i in range(nv):
            ws.append(QWS[p * nv + i])
        stp.append(p % MS)
    env.load_states(ctx, st, ws, stp)
    var live = List[Bool](length=nw, fill=True)
    var e_obs = 0.0
    var e_rew = 0.0
    var e_slab = 0.0
    var e_rst = 0.0
    var done_off = 0
    var n_done = 0
    var moved = 0
    for j in range(K):
        var a = List[Float64]()
        for w in range(nw):
            for i in range(NU):
                a.append(ACT[(starts[w] + j) * NU + i])
        env.set_actions(ctx, a)
        env.step(ctx)
        var o64 = env.obs64_host(ctx)
        var osl = env.obs_host(ctx)
        var r64 = env.reward64_host(ctx)
        var dn = env.done_host(ctx)
        for w in range(nw):
            if not live[w]:
                continue
            var p = starts[w] + j + 1
            for k in range(NOB):
                e_obs = max(e_obs, abs(o64[w * NOB + k] - OBS[p * NOB + k]))
                e_slab = max(e_slab, abs(osl[w * NOB + k] - Float64(Scalar[FDT](o64[w * NOB + k]))))
            e_rew = max(e_rew, abs(r64[w] - REW[p]))
            if abs(REW[p] - REW[starts[w]]) > 1e-3:
                moved += 1
            var want = (starts[w] % MS) + j + 1 >= MS
            if dn[w] != want:
                done_off += 1
            if dn[w]:
                n_done += 1
                live[w] = False
        env.reset_done(ctx)
        var o2 = env.obs64_host(ctx)
        for w in range(nw):
            if dn[w]:
                for k in range(NOB):
                    e_rst = max(e_rst, abs(o2[w * NOB + k] - reset_obs[k]))
            elif live[w]:
                for k in range(NOB):
                    if o2[w * NOB + k] != o64[w * NOB + k]:
                        e_rst = max(e_rst, 1.0)
    var fl = env.flags(ctx)
    var nflag = 0
    for w in range(nw):
        if fl[w] != 0:
            nflag += 1
    print("[1]", nw, "worlds,", K, "policy steps | obs", e_obs, "| reward", e_rew, "| the DT slab against obs64's cast", e_slab)
    print("[2] done where the time limit falls: off", done_off, "| worlds done", n_done,
          "| after the selective reset, against the reset obs (others untouched)", e_rst)
    print("[4] worlds with a flag", nflag, "| world-steps whose reward moved", moved)
    print("BOUNDS obs", TOL_OBS, "| reward", TOL_REW, "| reset", TOL_RESET)
    var ok = True
    if not (e_obs <= TOL_OBS and e_rew <= TOL_REW and e_slab == 0.0):
        print("FAIL [1] the observation or the reward is not the CPU's")
        ok = False
    if done_off != 0 or n_done == 0 or e_rst > TOL_RESET:
        print("FAIL [2] done or the selective reset")
        ok = False
    if e_reset > TOL_RESET:
        print("FAIL [3] the reset")
        ok = False
    if nflag != 0 or rmax < -0.03 or moved < 50:
        print("FAIL [4] a flag, or the episode lifts nothing")
        ok = False
    assert_true(ok, "test_towel_volume_env")
    print("test_towel_volume_env: ALL PASS")
