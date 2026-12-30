"""SuperMimic's symmetric policy (`-D SM_POLICY_SYM=1`): a = (f(x) + M f(M x)) / 2.

    pixi run mojo build -I . -D SM_POLICY_SYM=1 -D SM_POLICY_ORI=1 tests/deep_agents/supermimic/test_supermimic_sym.mojo -o t && pixi run ./t

Without the define, [1] and [2] check the plain policy instead: it is NOT
symmetric, so the bound of [1] can fail. The device path is
`test_supermimic_gpu.mojo` built with `-D SM_MJLAB=1 -D SM_POLICY_SYM=1`.

WHAT EACH SECTION CAN CATCH
===========================
[1] THE SYMMETRY, from physical states: histories, goal windows and
    orientations are built by the env's own feature functions from random
    states and from their mirror images (`lanes._mirror_state`, which
    `test_supermimic_mirror.mojo` checks against the simulator). The action
    of the mirrored situation is the mirrored action. The mirror of the
    INPUTS is the code under test and builds nothing here, so a wrong sign
    or offset anywhere in it shows. A wrong joint sign in the table is shown
    to miss.
[2] the first imagined action is the acting step's, to the bit.
[3] the policy's gradient through a 4-step rollout against central
    differences of J: all the weights, then the odd entries.
[4] a checkpoint of this build loads in this build, and the actions are the
    same.
"""

from std.math import abs, sqrt
from std.random import random_float64, seed

from noeira.deep_agents.supermimic.agent import sm_agent
from noeira.deep_agents.supermimic.config import SMConfig
from noeira.deep_agents.supermimic.heads import sm_observation_lane
from noeira.deep_agents.supermimic.imagination import sm_imagine
from noeira.deep_agents.supermimic.kinematics import FP, Q4
from noeira.deep_agents.supermimic.lanes import _mirror_joints, _mirror_state, sm_rel_ori_lane, tp
from noeira.deep_agents.supermimic.motion_library import sm_goal_window_lane
from noeira.deep_agents.supermimic.params import sm_restore, sm_snapshot
from noeira.deep_agents.supermimic.prompt_eval import sm_stand_library
from noeira.deep_agents.supermimic.robot import SM_POLICY_SYM, G1MjlabRobot, SMDims
from noeira.deep_agents.supermimic.tables import sm_mirror_table
from noeira.nn.constants import DT
from noeira.nn.core.tensor import TensorImpl


comptime R = G1MjlabRobot
comptime D = SMDims[R]
comptime n = R.NDOF
comptime H = 4
comptime N = 8
comptime C = SMConfig["cpu", R, 32, 16, 32, 32, 32, 32, 32, 32, 32, 32, 32, 16, 8, 8, N, H]


struct Tally:
    var checks: Int
    var fails: Int

    def __init__(out self):
        self.checks = 0
        self.fails = 0

    def truth(mut self, ok: Bool, msg: String):
        self.checks += 1
        if ok:
            print("  ok:", msg)
        else:
            self.fails += 1
            print("  FAIL:", msg)


def _random_state(s: FP[DT]):
    """Any pose and velocity: a unit root quaternion, everything else U(-1, 1)."""
    for i in range(D.S):
        s[unsafe_offset=i] = Scalar[DT](random_float64(-1, 1))
    var q = Q4[DT](s[unsafe_offset=3], s[unsafe_offset=4], s[unsafe_offset=5], s[unsafe_offset=6])
    q = q / sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
    for c in range(4):
        s[unsafe_offset=3 + c] = q[c]


def _worst(a: List[Scalar[DT]], b: List[Scalar[DT]]) -> Float64:
    var m = 0.0
    for i in range(N * n):
        m = max(m, abs(Float64(a[i]) - Float64(b[i])))
    return m


def main() raises:
    var t = Tally()
    seed(11)
    var sim0 = R.SIM.create()
    # a few updates first: the world model's last layer starts at zero, and no action moves the state until it has
    var agent = sm_agent[C](sm_stand_library[R](2, 200, 0.05, sim0.qpos(2)), 2000, False, 0, utd=1.0, warmup=14)
    agent.train(24, 0)
    var tabl = sm_mirror_table[DT, R]()
    var tab = tabl.unsafe_ptr().as_unsafe_any_origin()
    # the decoder's last layer starts 100 times smaller: actions of order 1, and a world model that answers them
    var w = sm_snapshot["cpu"](agent.trainer.pol, None)
    var touched = 0
    for i in range(len(w)):
        if len(w[i]) == 32 * n:
            touched += 1
            for j in range(len(w[i])):
                w[i][j] = w[i][j] * 100
    sm_restore["cpu"](agent.trainer.pol, w^, None)
    var wm = sm_snapshot["cpu"](agent.trainer.wm, None)
    for i in range(len(wm)):
        for j in range(len(wm[i])):
            wm[i][j] += Scalar[DT](random_float64(-0.2, 0.2))
    sm_restore["cpu"](agent.trainer.wm, wm^, None)
    t.truth(touched == 1, "the decoder's last matrix found")

    print("\n[1] the mirrored situation's action is the mirrored action")
    agent.trainer.set_ref_skip(True)
    var hist = List[TensorImpl[DT]]()
    var goals = List[TensorImpl[DT]]()
    var ori = List[TensorImpl[DT]]()
    for _ in range(2):                 # 0 the situation, 1 its mirror image
        hist.append(TensorImpl[DT].alloc(N * D.HIST * D.OBS))
        goals.append(TensorImpl[DT].alloc(N * D.GOAL))
        ori.append(TensorImpl[DT].alloc(N * 6))
    var table = agent.trainer.tables.head_ptr()
    var q0 = List[Scalar[DT]](length=n, fill=0)
    for j in range(n):
        q0[j] = Scalar[DT](R.default_joint_pos(j))
    for b in range(N):
        var ss = List[Scalar[DT]](length=D.HIST * D.S, fill=0)
        var aa = List[Scalar[DT]](length=D.HIST * n, fill=0)
        var rows = List[Scalar[DT]](length=D.GOAL_K * D.S, fill=0)
        var xi = List[Scalar[DT]](length=D.X, fill=0)
        for h in range(D.HIST):
            _random_state(ss.unsafe_ptr().unsafe_offset(h * D.S).as_unsafe_any_origin())
            _random_state(rows.unsafe_ptr().unsafe_offset(h * D.S).as_unsafe_any_origin())
            for j in range(n):
                aa[h * n + j] = Scalar[DT](random_float64(-1, 1))
        for j in range(n):
            xi[1 + j] = Scalar[DT](random_float64(-0.1, 0.1))         # the encoder biases
        for side in range(2):
            if side == 1:
                for h in range(D.HIST):
                    _mirror_state[R](ss.unsafe_ptr().unsafe_offset(h * D.S).as_unsafe_any_origin(), tab)
                    _mirror_state[R](rows.unsafe_ptr().unsafe_offset(h * D.S).as_unsafe_any_origin(), tab)
                    _mirror_joints[R](aa.unsafe_ptr().unsafe_offset(h * n).as_unsafe_any_origin(), tab)
                _mirror_joints[R](xi.unsafe_ptr().unsafe_offset(1).as_unsafe_any_origin(), tab)
            for h in range(D.HIST):
                sm_observation_lane[DT, R](
                    table, ss.unsafe_ptr().unsafe_offset(h * D.S).as_unsafe_any_origin(),
                    aa.unsafe_ptr().unsafe_offset(h * n).as_unsafe_any_origin(), xi.unsafe_ptr().as_unsafe_any_origin(),
                    tp["cpu"](hist[side]).unsafe_offset((b * D.HIST + h) * D.OBS),
                )
            sm_goal_window_lane[R](
                rows.unsafe_ptr().as_unsafe_any_origin(), 0, D.GOAL_K - 1, q0.unsafe_ptr().as_unsafe_any_origin(),
                tp["cpu"](goals[side]).unsafe_offset(b * D.GOAL),
            )
            var o = (D.HIST - 1) * D.S + 3
            sm_rel_ori_lane[DT](
                Q4[DT](ss[o], ss[o + 1], ss[o + 2], ss[o + 3]), Q4[DT](rows[3], rows[4], rows[5], rows[6]),
                tp["cpu"](ori[side]).unsafe_offset(b * 6),
            )
    var a = agent.trainer.act[N](hist[0], goals[0], ori=tp["cpu"](ori[0]))
    var am = agent.trainer.act[N](hist[1], goals[1], ori=tp["cpu"](ori[1]))
    var size = 0.0
    for i in range(N * n):
        size = max(size, abs(Float64(a.data[i])))
    var moved = _worst(a.data, am.data)
    for b in range(N):
        _mirror_joints[R](am.data.unsafe_ptr().unsafe_offset(b * n).as_unsafe_any_origin(), tab)
    var miss = _worst(a.data, am.data)
    print("    largest action", size, "| the mirrored situation's differs by up to", moved, "| after mirroring it back:", miss)
    comptime if SM_POLICY_SYM:
        t.truth(miss < 2e-5 * size and moved > 0.1 * size, "equal, to float32")
        agent.trainer.tables.mirror[n + 1] = 1             # a wrong table: hip roll keeps its sign
        agent.trainer.tables.mirror[n + 7] = 1
        var b0 = agent.trainer.act[N](hist[0], goals[0], ori=tp["cpu"](ori[0]))
        var b1 = agent.trainer.act[N](hist[1], goals[1], ori=tp["cpu"](ori[1]))
        for b in range(N):
            _mirror_joints[R](b1.data.unsafe_ptr().unsafe_offset(b * n).as_unsafe_any_origin(), tab)
        var bad = _worst(b0.data, b1.data)
        t.truth(bad > 1e-3 * size, "a wrong hip-roll sign in the policy's table misses, by " + String(bad))
        agent.trainer.tables.mirror[n + 1] = -1
        agent.trainer.tables.mirror[n + 7] = -1
    else:
        t.truth(miss > 1e-3 * size, "the plain policy is not symmetric, by " + String(miss))

    print("\n[2] the rollout's first action and the acting step's")
    agent.trainer.set_ref_skip(False)
    var ib = agent.start_batch()
    var h1 = TensorImpl[DT].alloc(N * D.HIST * D.OBS)
    var g1 = TensorImpl[DT].alloc(N * D.GOAL)
    var o1 = TensorImpl[DT].alloc(N * 6)
    for b in range(N):
        for hh in range(D.HIST):
            for k in range(D.OBS):
                h1.data[(b * D.HIST + hh) * D.OBS + k] = ib.hist0.data[(hh * N + b) * D.OBS + k]
        var s = b * D.S + 3
        var r = b * D.REF + D.N_TRACKED * D.REF_BODY + 3
        sm_rel_ori_lane[DT](
            Q4[DT](ib.state.data[s], ib.state.data[s + 1], ib.state.data[s + 2], ib.state.data[s + 3]),
            Q4[DT](ib.refs.data[r], ib.refs.data[r + 1], ib.refs.data[r + 2], ib.refs.data[r + 3]),
            tp["cpu"](o1).unsafe_offset(b * 6),
        )
    for i in range(N * D.GOAL):
        g1.data[i] = ib.goals.data[i]
    var act = agent.trainer.act[N](h1, g1, ori=tp["cpu"](o1))
    agent.trainer.pol.zero_grad["cpu"](None)
    var o0 = sm_imagine[C, N, "cpu"](agent.trainer.wm, agent.trainer.pol, agent.trainer.critic, agent.trainer.tables, ib, 0.98, True)
    var g = sm_snapshot["cpu"](agent.trainer.pol, None, True)
    size = 0.0
    for i in range(N * n):
        size = max(size, abs(Float64(act.data[i])))
    t.truth(_worst(act.data, o0.actions.data) == 0.0 and size > 0.01, "equal, bit for bit (largest action " + String(size) + ")")

    print("\n[3] the policy's gradient")
    var w0 = sm_snapshot["cpu"](agent.trainer.pol, None)
    for which in range(2):
        var dot = 0.0
        for i in range(len(g)):
            for j in range(len(g[i])):
                if which == 0 or j % 2 == 1:
                    dot += Float64(g[i][j]) * Float64(g[i][j])
        var eps = 5e-4 / sqrt(dot)
        var js = List[Float64]()
        for side in range(2):
            var wp = List[List[Scalar[DT]]]()
            for i in range(len(g)):
                var row = w0[i].copy()
                for j in range(len(row)):
                    if which == 0 or j % 2 == 1:
                        row[j] += Scalar[DT](eps * (1.0 if side == 0 else -1.0)) * g[i][j]
                wp.append(row^)
            sm_restore["cpu"](agent.trainer.pol, wp^, None)
            js.append(sm_imagine[C, N, "cpu"](
                agent.trainer.wm, agent.trainer.pol, agent.trainer.critic, agent.trainer.tables, ib, 0.98, False
            ).j)
        var fd = -(js[0] - js[1]) / (2.0 * eps * Float64(H))       # the scan's loss is -J / H
        var rel = abs(fd - dot) / dot
        t.truth(rel < 1e-3, ("along the gradient" if which == 0 else "along its odd entries") + String(": ") + String(fd) + " against " + String(dot) + " (" + String(rel) + " apart)")
    sm_restore["cpu"](agent.trainer.pol, w0^, None)

    print("\n[4] the checkpoint")
    var path = String("/tmp/test_supermimic_sym.ckpt")
    agent.trainer.save_state(path, 3, 2)
    _ = agent.trainer.load_state(path)
    var again = agent.trainer.act[N](h1, g1, ori=tp["cpu"](o1))
    t.truth(_worst(act.data, again.data) == 0.0, "loads in this build, same actions")

    print("\n===", t.checks - t.fails, "/", t.checks, "passed ===")
    if t.fails > 0:
        raise Error("test_supermimic_sym: " + String(t.fails) + " failed")
