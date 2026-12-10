"""The towel environment (`noeira/envs/towel`) under the parallel batched
env (`BatchedCpuParallelEnv`): what a policy step means, and that stepping
environments in parallel changes nothing.

Each environment is D0's scene (`d0_fold_ref.py`: the SO-101 and a 15x15
towel on the desk), started at the arm's pose of D0's script at `T0` (the
towel at rest) and driven by the script from there, read at the policy rate
(one policy step = `FS` physics steps, the action held), with every arm joint's
target offset by 3 mrad times the environment's index so that no two
trajectories are the same.

- `test_initial_pose_is_mujocos`: the environment's first `qpos` is
  MuJoCo's `qpos0` with the arm at the given pose, bit for bit.
- `test_parallel_equals_serial`: eight environments in the batched env,
  stepped by one `parallelize` per policy step, give at every policy step
  the obs, reward and done that the same environments give stepped one
  after the other, and the same final `qpos` and `qvel`, bit for bit. Not
  vacuous: the eight final states differ, and the reward moves.
- `test_frame_skip_is_held_physics_steps`: an environment with `FS`
  physics steps per policy step ends where an environment with one ends
  after `FS` times as many policy steps, each action given `FS` times.
- `test_selective_reset_replays_a_fresh_episode`: after its episode ends, a
  lane reset by `selective_reset_batch` starts from its first obs and
  replays its first episode bit for bit (nothing survives a reset); a lane
  whose episode has not ended is left as it was.

Run: pixi run mojo run -I . tests/physics3d/test_towel_batched_env.mojo
"""

from std.python import Python
from std.testing import assert_true, TestSuite

from noeira.nn.constants import DT
from noeira.envs.towel import So101TowelEnv, TOWEL_OBS_DIM, TOWEL_ACT_DIM
from noeira.deep_agents.training.batched_env import BatchedCpuParallelEnv

comptime NENV = 8
comptime FS = 10
comptime K = 30  # policy steps: K * FS = 300 physics steps, 0.6 s
# the script's time at the first step: the jaw closes on the towel's corner
# from 1.4 to 2.2 s, so the window holds the gripper's contacts with the
# towel (before them the towel only settles, and the reward does not move)
comptime T0 = 1.7
comptime OBS = TOWEL_OBS_DIM
comptime ACT = TOWEL_ACT_DIM


struct Setup(Movable):
    """D0's scene, the arm's pose at `T0`, MuJoCo's initial `qpos` and each
    environment's normalised actions (`acts[k][s]`), computed once."""

    var scene: String
    var arm_q0: List[Float64]
    var q0: List[Float64]
    var acts: List[List[List[Float64]]]

    def __init__(out self) raises:
        var sys = Python.import_module("sys")
        sys.path.insert(0, "tests/physics3d")
        var d0r = Python.import_module("d0_fold_ref")
        var mujoco = Python.import_module("mujoco")
        self.scene = String(py=d0r.scene_xml(1e-6, 100))
        var mm = mujoco.MjModel.from_xml_string(self.scene)
        var md = mujoco.MjData(mm)
        var tq = d0r.targets(mm)
        var ts = tq[0]
        var qs = tq[1]
        var c0 = d0r.ctrl(T0, ts, qs)
        self.arm_q0 = List[Float64]()
        for j in range(ACT):
            self.arm_q0.append(Float64(py=c0[j]))
            md.qpos[j] = c0[j]
        self.q0 = List[Float64]()
        var ql = md.qpos.tolist()
        for i in range(Int(py=mm.nq)):
            self.q0.append(Float64(py=ql[i]))
        var h = Float64(py=mm.opt.timestep)
        var lo = List[Float64]()
        var hi = List[Float64]()
        for j in range(ACT):
            lo.append(Float64(py=mm.actuator_ctrlrange[j][0]))
            hi.append(Float64(py=mm.actuator_ctrlrange[j][1]))
        self.acts = List[List[List[Float64]]]()
        for k in range(NENV):
            var ak = List[List[Float64]]()
            for s in range(K):
                var c = d0r.ctrl(T0 + Float64(s * FS) * h, ts, qs)
                var row = List[Float64]()
                for j in range(ACT):
                    var v = Float64(py=c[j])
                    if j < 5:
                        v += 0.003 * Float64(k)
                    # through float32: the batched env's action slab is
                    # `DT` (float32), so this is what both legs are given
                    row.append(Float64(Float32(2.0 * (v - lo[j]) / (hi[j] - lo[j]) - 1.0)))
                ak.append(row^)
            self.acts.append(ak^)


def _same_bits(a: List[Float64], b: List[Float64]) -> Bool:
    if len(a) != len(b):
        return False
    for i in range(len(a)):
        if a[i].to_bits() != b[i].to_bits():
            return False
    return True


def _state(env: So101TowelEnv) -> List[Float64]:
    var out = List[Float64]()
    for i in range(env.nq):
        out.append(Float64(env.d.qpos.data[i]))
    for i in range(env.nv):
        out.append(Float64(env.d.qvel.data[i]))
    return out^


def _f32r(x: List[Scalar[DType.float64]]) -> List[Float64]:
    """Each value rounded to float32, as the batched env's `DT` slabs hold
    it."""
    var out = List[Float64]()
    for v in x:
        out.append(Float64(Float32(v)))
    return out^


def _env(setup: Setup, frame_skip: Int, max_steps: Int) raises -> So101TowelEnv:
    return So101TowelEnv(setup.scene, setup.arm_q0, frame_skip, max_steps)


def test_initial_pose_is_mujocos() raises:
    var setup = Setup()
    var env = _env(setup, FS, K)
    var q = List[Float64]()
    for i in range(env.nq):
        q.append(Float64(env.d.qpos.data[i]))
    print("initial qpos bit-equal to MuJoCo's:", _same_bits(q, setup.q0), "(nq", env.nq, ")")
    assert_true(_same_bits(q, setup.q0), "the initial qpos is not D0's")


def test_parallel_equals_serial() raises:
    var setup = Setup()
    # serial: the obs, reward and done of every policy step, and the end state
    var s_obs = List[List[Float64]]()  # [s * NENV + k]
    var s_rew = List[Float64]()
    var s_done = List[Bool]()
    var s_end = List[List[Float64]]()
    var s_obs0 = List[List[Float64]]()
    var ser = List[So101TowelEnv]()
    for _ in range(NENV):
        ser.append(_env(setup, FS, K))
    for k in range(NENV):
        s_obs0.append(_f32r(ser[k].reset_obs_list()))
    for s in range(K):
        for k in range(NENV):
            var r = ser[k].step_continuous_vec[DType.float64](setup.acts[k][s])
            s_obs.append(_f32r(r[0]))
            s_rew.append(Float64(Float32(r[1])))
            s_done.append(r[2])
    for k in range(NENV):
        s_end.append(_state(ser[k]))
        assert_true(not ser[k].failed(), "a serial environment's physics raised")
    ser = List[So101TowelEnv]()

    var distinct = 0
    for k in range(1, NENV):
        if not _same_bits(s_end[k], s_end[0]):
            distinct += 1
    var r_first = s_rew[0]
    var r_last = s_rew[(K - 1) * NENV]
    print("serial: final states differing from env 0:", distinct, "of", NENV - 1,
          "| env 0 reward, first and last policy step:", r_first, r_last)
    assert_true(distinct == NENV - 1, "the environments must not repeat one another")
    assert_true(r_first != r_last, "the reward did not move")

    var envs = List[So101TowelEnv]()
    for _ in range(NENV):
        envs.append(_env(setup, FS, K))
    var b = BatchedCpuParallelEnv[So101TowelEnv, NENV, OBS, ACT](envs^)
    b.reset_batch[NENV](None, 0)
    var op = b.obs_ptr()
    var ap = b.action_ptr()
    var rp = b.reward_ptr()
    var dp = b.done_ptr()
    var bad = 0
    for k in range(NENV):
        for d in range(OBS):
            if Float64(op[unsafe_offset=k * OBS + d]).to_bits() != s_obs0[k][d].to_bits():
                bad += 1
    var ndone = 0
    for s in range(K):
        for k in range(NENV):
            for j in range(ACT):
                ap[unsafe_offset=k * ACT + j] = Scalar[DT](setup.acts[k][s][j])
        b.step_batch[NENV](None, 0)
        for k in range(NENV):
            var q = s * NENV + k
            for d in range(OBS):
                if Float64(op[unsafe_offset=k * OBS + d]).to_bits() != s_obs[q][d].to_bits():
                    bad += 1
            if Float64(rp[unsafe_offset=k]).to_bits() != s_rew[q].to_bits():
                bad += 1
            var done = Float64(dp[unsafe_offset=k]) > 0.5
            if done != s_done[q]:
                bad += 1
            if done:
                ndone += 1
    var nend = 0
    for k in range(NENV):
        if _same_bits(_state(b.envs[k]), s_end[k]):
            nend += 1
    print("parallel: obs/reward/done entries differing from serial:", bad,
          "| final states bit-equal:", nend, "of", NENV, "| lanes done at the last step:", ndone)
    assert_true(bad == 0, "a parallel step differs from its serial twin")
    assert_true(nend == NENV, "a parallel environment ended elsewhere")
    assert_true(ndone == NENV, "every lane's episode ends at its K-th policy step")


def test_frame_skip_is_held_physics_steps() raises:
    var setup = Setup()
    var a = _env(setup, FS, K)
    var b = _env(setup, 1, K * FS)
    for s in range(K):
        _ = a.step_continuous_vec[DType.float64](setup.acts[1][s])
        for _ in range(FS):
            _ = b.step_continuous_vec[DType.float64](setup.acts[1][s])
    var same = _same_bits(_state(a), _state(b))
    print("FS =", FS, "x", K, "policy steps vs 1 x", K * FS, ": end states bit-equal:", same,
          "| obs equal:", _same_bits(_f32r(a.get_obs_list()), _f32r(b.get_obs_list())))
    assert_true(same, "a policy step is not FS held physics steps")
    assert_true(not a.failed() and not b.failed(), "a physics step raised")


def test_selective_reset_replays_a_fresh_episode() raises:
    var setup = Setup()
    comptime N = 2
    comptime E0 = 3  # lane 0's episode, in policy steps
    var envs = List[So101TowelEnv]()
    envs.append(_env(setup, FS, E0))
    envs.append(_env(setup, FS, 2 * E0 + 1))
    var b = BatchedCpuParallelEnv[So101TowelEnv, N, OBS, ACT](envs^)
    b.reset_batch[N](None, 0)
    var op = b.obs_ptr()
    var ap = b.action_ptr()
    var rp = b.reward_ptr()
    var dp = b.done_ptr()
    var first0 = List[Float64]()
    for d in range(OBS):
        first0.append(Float64(op[unsafe_offset=d]))
    var ep_obs = List[List[Float64]]()
    var ep_rew = List[Float64]()
    for s in range(E0):
        for k in range(N):
            for j in range(ACT):
                ap[unsafe_offset=k * ACT + j] = Scalar[DT](setup.acts[k][s][j])
        b.step_batch[N](None, 0)
        var o = List[Float64]()
        for d in range(OBS):
            o.append(Float64(op[unsafe_offset=d]))
        ep_obs.append(o^)
        ep_rew.append(Float64(rp[unsafe_offset=0]))
    var d0 = Float64(dp[unsafe_offset=0]) > 0.5
    var d1 = Float64(dp[unsafe_offset=1]) > 0.5
    var lane1 = List[Float64]()
    for d in range(OBS):
        lane1.append(Float64(op[unsafe_offset=OBS + d]))
    var lane1_state = _state(b.envs[1])
    b.selective_reset_batch[N](None, 0)
    var again0 = List[Float64]()
    var after1 = List[Float64]()
    for d in range(OBS):
        again0.append(Float64(op[unsafe_offset=d]))
        after1.append(Float64(op[unsafe_offset=OBS + d]))
    var kept1 = _same_bits(after1, lane1) and _same_bits(_state(b.envs[1]), lane1_state)
    print("after", E0, "steps: lane 0 done", d0, "| lane 1 done", d1,
          "| lane 0 back at its first obs:", _same_bits(again0, first0), "| lane 1 untouched:", kept1)
    assert_true(d0 and not d1, "lane 0's episode ends after E0 steps, lane 1's does not")
    assert_true(_same_bits(again0, first0), "the reset lane is not at its first obs")
    assert_true(kept1, "selective_reset_batch touched a lane whose episode had not ended")
    var bad = 0
    for s in range(E0):
        for k in range(N):
            for j in range(ACT):
                ap[unsafe_offset=k * ACT + j] = Scalar[DT](setup.acts[k][s if k == 0 else E0 + s][j])
        b.step_batch[N](None, 0)
        for d in range(OBS):
            if Float64(op[unsafe_offset=d]).to_bits() != ep_obs[s][d].to_bits():
                bad += 1
        if Float64(rp[unsafe_offset=0]).to_bits() != ep_rew[s].to_bits():
            bad += 1
    print("lane 0's second episode: entries differing from its first:", bad)
    assert_true(bad == 0, "the second episode does not replay the first")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
