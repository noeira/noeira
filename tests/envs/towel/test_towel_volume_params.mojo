"""Per-world block parameters of `SoftBlockBatchedGpuEnv` (G6e4,
`volume_params.mojo`) against the CPU engine built from the scene with the
values scaled (`so101_block_ref.scene_xml(young=, damping=, mass=,
friction=, size=)`). NVIDIA, a volume build:

    pixi run mojo build -I . -D NOEIRA_TOWEL_VOLUME=1 [-D NOEIRA_TOWEL_F64] \\
        tests/envs/towel/test_towel_volume_params.mojo -o <bin>

One world a parameter set (the scene's, each factor alone at two values
where it acts, all five together), every world running the scripted pick
of `test_towel_volume_env` from the reset: 225 policy steps of 10 physics
steps at the same actions. Each set's CPU reference runs the same episode
on its own scaled scene (the reset state, the actions, the observation and
the reward are `test_towel_volume_env`'s, from MuJoCo's model of that
scene).

  [1] the reset: each world's observation the CPU's of its scene;
  [2] the episode: each world's observation and reward against its own
      scene's CPU at every policy step (float64: `TOL_OBS`, `TOL_REW`);
      float32: the reward (the block's place) within `TOL_REW`;
  [3] NOT VACUOUS: each set's CPU episode moves away from the scene's
      (by more than `MOVED`), and each world is at least `SEP` times
      closer to its own scene's CPU than to the scene's: a factor the
      device ignored would sit on the scene's run. In float32 a whole
      episode may take another path at the jaws' first touch
      (`test_towel_volume_chain` [5]), so the worlds are FOLLOWED: before
      every policy step the set's CPU and the scene's both start from the
      device's state, and the device must end `SEP` times closer to its own;
  [4] the staging: `set_params` changes no world until its reset, then
      each world's slots are its set's (`pack_block_params`); no flag.
"""

from std.math import abs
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
from noeira.envs.towel.gpu.params import NPW
from noeira.envs.towel.gpu.volume_env import SoftBlockBatchedGpuEnv
from noeira.envs.towel.gpu.volume_params import BlockParams, pack_block_params
from noeira.envs.towel.volume_tasks import LiftBlockTask, V3

comptime DT = DType.float64
comptime S = Scalar[DT]
comptime FS = 10
comptime NU = 6
comptime NOB = 2 * NU + LiftBlockTask.NOBS
# measured on an RTX 5090 (10 Dec 2026), the worst set:
#   the reset              2.8e-17 (the CPU's nodes at the scaled spacing)
#   float64 obs            1.6e-8 (size x1.1), reward 1.0e-10
#   float32 obs            0.16 (size x0.9: a node's velocity where a jaw
#                          touches, `test_towel_volume_chain`), reward 6.4e-5
#   a set's CPU away from the scene's: 3.3e-4 (mass x0.6) to 5.3e-3 (young x3)
#   a world's reward against the scene's run over its own CPU's: float64
#   above 1e6, float32 7.8 (size x0.9)
comptime TOL_RESET = 1e-12
comptime TOL_OBS = 1e-7 if TOWEL_F64 else 1e30  # float32: the observation is reported, not held
comptime TOL_REW = 1e-9 if TOWEL_F64 else 5e-4
comptime MOVED = 1e-4  # a set's CPU reward away from the scene's, somewhere in the episode
comptime SEP = 1e4 if TOWEL_F64 else 30.0  # float32: 160 at least (friction x0.5)


def _centre(st: List[Float64], nq: Int, nb0: List[Float64], vel: Bool) -> V3:
    var nn = len(nb0) // 3
    var c = V3(fill=0.0)
    for k in range(nn):
        for r in range(3):
            c[r] += st[nq + 6 + 3 * k + r] if vel else nb0[3 * k + r] + st[6 + 3 * k + r]
    for r in range(3):
        c[r] = c[r] / Float64(nn)
    return c^


def _obs_rew(st: List[Float64], nq: Int, nb0: List[Float64], c0: V3, mut out: List[Float64]) -> Float64:
    for i in range(NU):
        out.append(st[i])
    for i in range(NU):
        out.append(st[nq + i])
    var c = _centre(st, nq, nb0, False)
    var v = _centre(st, nq, nb0, True)
    for k in range(LiftBlockTask.NOBS):
        out.append(LiftBlockTask.obs(c, v, c0, k))
    return LiftBlockTask.reward(c, v, c0)


def cpu_episode(
    scene: String, arm_q0: List[Float64], acts: List[Float64], lo: List[Float64], hi: List[Float64], P: Int,
    mut OBS: List[Float64], mut REW: List[Float64]
) raises:
    """The env's episode on the CPU engine, on `scene`: the reset state,
    then P policy steps at `acts` (NU a step, as the slab holds them); the
    observation and reward at the reset and after each step."""
    var mujoco = Python.import_module("mujoco")
    var mm = mujoco.MjModel.from_xml_string(scene)
    var nn = Int(py=mm.flex_nodenum[0])
    var nb0 = List[Float64]()
    for k in range(nn):
        var bp = mm.body_pos[Int(py=mm.flex_nodebodyid[k])]
        for r in range(3):
            nb0.append(Float64(py=bp[r]))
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
    var q0 = mm.qpos0.tolist()
    for i in range(nq):
        d.qpos.data[i] = S(arm_q0[i] if i < NU else Float64(py=q0[i]))
    var act = List[S](length=NU, fill=S(0))
    var c0 = V3(fill=0.0)
    for p in range(P + 1):
        var st = List[Float64]()
        for i in range(nq):
            st.append(Float64(d.qpos.data[i]))
        for i in range(nv):
            st.append(Float64(d.qvel.data[i]))
        if p == 0:
            c0 = _centre(st, nq, nb0, False)
        REW.append(_obs_rew(st, nq, nb0, c0, OBS))
        if p == P:
            break
        var ctrl = List[Float64]()
        for a in range(NU):
            var xc = min(1.0, max(-1.0, acts[p * NU + a]))
            ctrl.append(lo[a] + 0.5 * (xc + 1.0) * (hi[a] - lo[a]))
        for _ in range(FS):
            for i in range(nv):
                d.qfrc.data[i] = S(0)
            apply_actions_fields[DT](sf, d, ctrl, act, fmd.timestep)
            integ.flex.apply_passive[DynDims, 1](d)
            integ.step["cpu"](d, m)


def follow(
    scene: String, dev: List[Float64], acts: List[Float64], lo: List[Float64], hi: List[Float64], P: Int,
) raises -> Float64:
    """The CPU on `scene` from each of the device's states (`dev`, `qpos` then
    `qvel` by policy step), one policy step on: its worst position error against the
    device's next state (m), the value 9 steps in 10 are below. Not the worst:
    a step whose contacts merge the other way is a yes or a no, not a
    parameter. Not the median: friction acts while something slips."""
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
    var act = List[S](length=NU, fill=S(0))
    var errs = List[Float64]()
    for p in range(P):
        var b = p * (nq + nv)
        for i in range(nq):
            d.qpos.data[i] = S(dev[b + i])
        for i in range(nv):
            d.qvel.data[i] = S(dev[b + nq + i])
            d.qacc_warmstart.data[i] = S(0)
        var ctrl = List[Float64]()
        for a in range(NU):
            var xc = min(1.0, max(-1.0, acts[p * NU + a]))
            ctrl.append(lo[a] + 0.5 * (xc + 1.0) * (hi[a] - lo[a]))
        for _ in range(FS):
            for i in range(nv):
                d.qfrc.data[i] = S(0)
            apply_actions_fields[DT](sf, d, ctrl, act, fmd.timestep)
            integ.flex.apply_passive[DynDims, 1](d)
            integ.step["cpu"](d, m)
        var e = 0.0
        for i in range(nq):
            e = max(e, abs(Float64(d.qpos.data[i]) - dev[b + nq + nv + i]))
        var k = len(errs)
        errs.append(e)
        while k > 0 and errs[k - 1] > e:
            errs[k] = errs[k - 1]
            k -= 1
        errs[k] = e
    print("       the CPU off the device: median", errs[P // 2], "| 3 steps in 4", errs[(3 * P) // 4], "| 9 in 10",
          errs[(9 * P) // 10], "| 19 in 20", errs[(19 * P) // 20], "| worst", errs[P - 1])
    return errs[(9 * P) // 10]


def main() raises:
    var sys = Python.import_module("sys")
    sys.path.insert(0, "tests/physics3d")
    var ref_ = Python.import_module("so101_block_ref")
    var d0r = Python.import_module("d0_fold_ref")
    var mujoco = Python.import_module("mujoco")
    var scene = String(py=ref_.scene_xml(1e-10, 100, "elliptic"))
    var mm = mujoco.MjModel.from_xml_string(scene)
    var tq = ref_.targets(mm)
    var h = Float64(py=mm.opt.timestep)
    var P = Int(Float64(py=ref_.T_END) / (h * Float64(FS)) + 0.5)
    var lo = List[Float64]()
    var hi = List[Float64]()
    var arm_q0 = List[Float64]()
    for a in range(NU):
        lo.append(Float64(py=mm.actuator_ctrlrange[a][0]))
        hi.append(Float64(py=mm.actuator_ctrlrange[a][1]))
        arm_q0.append(Float64(py=tq[1][0][a]))
    var acts = List[Float64]()
    for p in range(P):
        var c = d0r.ctrl(Float64(p * FS) * h, tq[0], tq[1])
        for a in range(NU):
            acts.append(Float64(Scalar[FDT](2.0 * (Float64(py=c[a]) - lo[a]) / (hi[a] - lo[a]) - 1.0)))

    # the sets: young, damping, mass, friction, size
    var sets: List[BlockParams] = [
        BlockParams(),
        BlockParams(3.0, 1.0, 1.0, 1.0, 1.0),
        BlockParams(0.4, 1.0, 1.0, 1.0, 1.0),
        BlockParams(1.0, 5.0, 1.0, 1.0, 1.0),
        BlockParams(1.0, 1.0, 2.0, 1.0, 1.0),
        BlockParams(1.0, 1.0, 0.6, 1.0, 1.0),
        BlockParams(1.0, 1.0, 1.0, 2.0, 1.0),
        BlockParams(1.0, 1.0, 1.0, 0.5, 1.0),
        BlockParams(1.0, 1.0, 1.0, 1.0, 1.1),
        BlockParams(1.0, 1.0, 1.0, 1.0, 0.9),
        BlockParams(0.7, 2.0, 0.8, 1.5, 1.05),
    ]
    var names: List[String] = [
        "scene", "young x3", "young x0.4", "damping x5", "mass x2", "mass x0.6", "friction x2", "friction x0.5",
        "size x1.1", "size x0.9", "all five",
    ]
    var nw = len(sets)
    var OBS = List[List[Float64]]()
    var REW = List[List[Float64]]()
    var scenes = List[String]()
    for k in range(nw):
        var sk = String(py=ref_.scene_xml(
            1e-10, 100, "elliptic", young=sets[k].young, damping=sets[k].damping, mass=sets[k].mass,
            friction=sets[k].friction, size=sets[k].size))
        scenes.append(sk)
        var o = List[Float64]()
        var r = List[Float64]()
        cpu_episode(sk, arm_q0, acts, lo, hi, P, o, r)
        OBS.append(o^)
        REW.append(r^)
    var rbest0 = -1e9
    for p in range(P + 1):
        rbest0 = max(rbest0, REW[0][p])
    print("CPU:", nw, "sets,", P, "policy steps | the scene's best reward", rbest0)

    # ---- the device
    var ctx = DeviceContext()
    var env = SoftBlockBatchedGpuEnv[LiftBlockTask](ctx, nw, scene, arm_q0, FS, 1000000)
    var pw_before = env.params_host(ctx)
    env.set_params(ctx, sets)
    var pw_staged = env.params_host(ctx)
    var staged_moved = 0
    for k in range(nw * NPW):
        if pw_staged[k] != pw_before[k]:
            staged_moved += 1
    env.reset_all(ctx)
    var pw_after = env.params_host(ctx)
    var pw_off = 0
    var base = env.ch.base.copy()
    for w in range(nw):
        var want = pack_block_params(sets[w], base[0], base[1], base[2])
        for k in range(NPW):
            if pw_after[w * NPW + k] != want[k]:
                pw_off += 1
    var e_reset = 0.0
    var ob = env.obs64_host(ctx)
    for w in range(nw):
        for k in range(NOB):
            e_reset = max(e_reset, abs(ob[w * NOB + k] - OBS[w][k]))

    var e_obs = List[Float64](length=nw, fill=0.0)
    var e_rew = List[Float64](length=nw, fill=0.0)
    var e_id = List[Float64](length=nw, fill=0.0)  # the reward against the scene's CPU
    var moved = List[Float64](length=nw, fill=0.0)  # the set's CPU reward against the scene's
    var rlast = List[Float64](length=nw, fill=0.0)
    var DEV = List[List[Float64]]()  # each world's states, by policy step
    var st0 = env.ch.states(ctx)
    var ns = len(st0) // nw
    for w in range(nw):
        var x = List[Float64]()
        for i in range(ns):
            x.append(st0[w * ns + i])
        DEV.append(x^)
    for p in range(P):
        var a = List[Float64]()
        for _w in range(nw):
            for i in range(NU):
                a.append(acts[p * NU + i])
        env.set_actions(ctx, a)
        env.step(ctx)
        comptime if not TOWEL_F64:
            var st = env.ch.states(ctx)
            for w in range(nw):
                for i in range(ns):
                    DEV[w].append(st[w * ns + i])
        var o64 = env.obs64_host(ctx)
        var r64 = env.reward64_host(ctx)
        for w in range(nw):
            for k in range(NOB):
                e_obs[w] = max(e_obs[w], abs(o64[w * NOB + k] - OBS[w][(p + 1) * NOB + k]))
            e_rew[w] = max(e_rew[w], abs(r64[w] - REW[w][p + 1]))
            e_id[w] = max(e_id[w], abs(r64[w] - REW[0][p + 1]))
            moved[w] = max(moved[w], abs(REW[w][p + 1] - REW[0][p + 1]))
            rlast[w] = r64[w]
    var fl = env.flags(ctx)
    var nflag = 0
    var ok = True
    for w in range(nw):
        if fl[w] != 0:
            nflag += 1
        print("  ", names[w], "| obs", e_obs[w], "| reward", e_rew[w], "| against the scene's run", e_id[w],
              "| its CPU away from the scene's", moved[w], "| reward at the end", rlast[w], "(CPU", REW[w][P], ")")
        if not (e_obs[w] <= TOL_OBS and e_rew[w] <= TOL_REW):
            print("FAIL [2]", names[w], "is not its scene's CPU")
            ok = False
        var mine = e_rew[w]
        var other = e_id[w]
        comptime if not TOWEL_F64:
            if w > 0:
                mine = follow(scenes[w], DEV[w], acts, lo, hi, P)
                other = follow(scenes[0], DEV[w], acts, lo, hi, P)
                print("       a policy step from the device's state: its CPU off by", mine, "| the scene's", other)
        if w > 0 and not (moved[w] > MOVED and mine * SEP <= other):
            print("FAIL [3]", names[w], "does not move the episode, or the device sits on the scene's run")
            ok = False
    print("[1] the reset's observations against each scene's CPU:", e_reset)
    print("[4] slots changed by set_params before a reset:", staged_moved, "| off their set's after it:", pw_off,
          "| worlds with a flag", nflag)
    print("BOUNDS reset", TOL_RESET, "| obs", TOL_OBS, "| reward", TOL_REW, "| moved", MOVED, "| separation", SEP)
    if e_reset > TOL_RESET:
        print("FAIL [1] the reset")
        ok = False
    if staged_moved != 0 or pw_off != 0 or nflag != 0:
        print("FAIL [4] the staging, or a flag")
        ok = False
    assert_true(ok, "test_towel_volume_params")
    print("test_towel_volume_params: ALL PASS")
