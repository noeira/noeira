"""SuperMimic's orientation input (`-D SM_POLICY_ORI=1`): the decoder sees the
reference root's orientation relative to the robot's own.

    pixi run mojo run -I . tests/deep_agents/supermimic/test_supermimic_ori.mojo
    pixi run mojo build -I . -D SM_POLICY_ORI=1 tests/deep_agents/supermimic/test_supermimic_ori.mojo -o t && pixi run ./t
    (NVIDIA: add -D ORI_GPU=1 for [6])

WHAT EACH SECTION CAN CATCH
===========================
[1] known answers: the identity when both face the same way; a robot turned 90
    degrees left of the reference sees the reference's x axis on its right; the
    same turn given to both changes nothing (the input is heading-free).
[2] the VJP into the robot's quaternion against central differences (float64),
    the quaternion not normalised, as in the scan.
Only in a build with the option:
[3] the first imagined action is the action `ActStep` gives for the same state,
    history and goals: the env's path and the rollout's agree on the input, its
    place and its reference frame. Another reference heading changes the action.
[4] the policy's gradient through a 4-step rollout against central differences
    of J, with the weights set so that the path through s_t's quaternion
    carries a share the bound can see: 2e-5 and 4e-5 apart as it is, 7 % and 6 %
    with `sm_ori_back` removed (16 December 2026).
[5] the CPU env: at a reset on the reference, the identity.
[6] the device env: after random steps, the host's value from the same state
    and frame; with noise, within its half-width and not equal.
"""

from std.math import abs, cos, sin, sqrt
from std.random import random_float64, seed
from std.sys import get_defined_int

from max.gpu.host import DeviceContext

from noeira.deep_agents.supermimic.agent import sm_agent
from noeira.deep_agents.supermimic.config import SMConfig
from noeira.deep_agents.supermimic.env import SMTrackingEnv
from noeira.deep_agents.supermimic.env_gpu import SMReplayGpuOf, SMTrackingEnvGpu
from noeira.deep_agents.supermimic.imagination import SMImagBatch, sm_imagine
from noeira.deep_agents.supermimic.kinematics import Q4, qmul
from noeira.deep_agents.supermimic.lanes import SM_ORI_NOISE, sm_rel_ori_lane, sm_rel_ori_vjp_lane, talloc, tp
from noeira.deep_agents.supermimic.params import sm_restore, sm_snapshot
from noeira.deep_agents.supermimic.prompt_eval import sm_stand_library
from noeira.deep_agents.supermimic.robot import SM_POLICY_ORI, G1MjlabBatchedSim, G1MjlabRobot, SMDims
from noeira.nn.constants import DT
from noeira.nn.core.tensor import TensorImpl


comptime R = G1MjlabRobot
comptime D = SMDims[R]
comptime H = 4
comptime N = 8
comptime C = SMConfig["cpu", R, 32, 16, 32, 32, 32, 32, 32, 32, 32, 32, 32, 16, 8, 8, N, H]
comptime GPU = get_defined_int["ORI_GPU", 0]() != 0
comptime F64 = DType.float64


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


def _yaw(a: Float64) -> Q4[F64]:
    return Q4[F64](cos(a / 2), 0, 0, sin(a / 2))


def _ori(q: Q4[F64], qr: Q4[F64]) -> List[Float64]:
    var o = List[Float64](length=6, fill=0.0)
    sm_rel_ori_lane[F64](q, qr, o.unsafe_ptr().as_unsafe_any_origin())
    return o^


def _dist(a: List[Float64], b: List[Float64]) -> Float64:
    var m = 0.0
    for i in range(len(a)):
        m = max(m, abs(a[i] - b[i]))
    return m


def _rq() -> Q4[F64]:
    return Q4[F64](random_float64(-1, 1), random_float64(-1, 1), random_float64(-1, 1), random_float64(-1, 1))


def _unit(q: Q4[F64]) -> Q4[F64]:
    return q / sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])


def main() raises:
    var t = Tally()
    seed(5)

    print("\n[1] known answers")
    var same: List[Float64] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    t.truth(_dist(_ori(_yaw(0.7), _yaw(0.7)), same) < 1e-14, "both facing the same way: the identity")
    var left: List[Float64] = [0.0, -1.0, 0.0, 1.0, 0.0, 0.0]
    t.truth(_dist(_ori(_yaw(1.5707963267948966), _yaw(0.0)), left) < 1e-14, "the robot 90 degrees left of the reference")
    var q = _unit(_rq())
    var qr = _unit(_rq())
    var turn = _yaw(2.1)
    t.truth(_dist(_ori(qmul(turn, q), qmul(turn, qr)), _ori(q, qr)) < 1e-14, "the same turn given to both changes nothing")

    print("\n[2] the VJP")
    var worst = 0.0
    var size = 0.0
    for _ in range(50):
        q = _rq()
        qr = _unit(_rq())
        var g = List[Float64](length=6, fill=0.0)
        for k in range(6):
            g[k] = random_float64(-1, 1)
        var an = sm_rel_ori_vjp_lane[F64](q, qr, g.unsafe_ptr().as_unsafe_any_origin())
        for c in range(4):
            var qp = q
            var qm = q
            qp[c] = q[c] + 1e-6
            qm[c] = q[c] - 1e-6
            var op = _ori(qp, qr)
            var om = _ori(qm, qr)
            var fd = 0.0
            for k in range(6):
                fd += g[k] * (op[k] - om[k]) / 2e-6
            worst = max(worst, abs(fd - an[c]))
            size = max(size, abs(an[c]))
    t.truth(worst < 1e-7 and size > 0.5, "50 cases against central differences: worst " + String(worst) + " (largest entry " + String(size) + ")")

    comptime if not SM_POLICY_ORI:
        t.truth(D.ORI == 0 and D.DEC_IN == D.LATENT + D.HIST_FLAT, "this build has no orientation input: the decoder's width is the reproduction's")
    else:
        t.truth(D.ORI == 6 and D.DEC_IN == D.LATENT + D.HIST_FLAT + 6, "the decoder's input is 6 wider")
        # a few updates first: the world model's last layer starts at zero, and no action moves the state until it has
        var sim0 = R.SIM.create()
        var agent = sm_agent[C](sm_stand_library[R](2, 200, 0.05, sim0.qpos(2)), 2000, False, 0, utd=1.0, warmup=14)
        agent.train(24, 0)
        var ib = agent.start_batch()
        # references turned against the robot, so the input is far from the identity
        for r in range((H + 1) * N):
            var o = r * D.REF + D.N_TRACKED * D.REF_BODY + 3
            var y = _yaw(random_float64(-0.1, 0.1))
            for c in range(4):
                ib.refs.data[o + c] = Scalar[DT](y[c])

        print("\n[3] the rollout's first action and the acting step's")
        var w = sm_snapshot["cpu"](agent.trainer.pol, None)
        # A fresh policy's actions are tiny and a young world model's states hardly answer them, so as they stand the
        # path s_t -> input -> a_t carries 0.004 % of the gradient and [4] passes without it (it did). So: the weights
        # on the new input x WIN, the decoder's last layer x WOUT, the world model's weights moved by U(-WWM, WWM).
        # Weight matrices are found by their size.
        comptime WIN = 300
        comptime WOUT = 100
        comptime WWM = 0.2
        var wm = sm_snapshot["cpu"](agent.trainer.wm, None)
        for i in range(len(wm)):
            for j in range(len(wm[i])):
                wm[i][j] += Scalar[DT](random_float64(-WWM, WWM))
        sm_restore["cpu"](agent.trainer.wm, wm^, None)
        var touched = 0
        for i in range(len(w)):
            if len(w[i]) == D.DEC_IN * 32:
                for a in range(D.DEC_IN - 6, D.DEC_IN):
                    for b in range(32):
                        w[i][a * 32 + b] = w[i][a * 32 + b] * Scalar[DT](WIN)
                touched += 1
            if len(w[i]) == 32 * R.NDOF:
                for j in range(len(w[i])):
                    w[i][j] = w[i][j] * Scalar[DT](WOUT)
                touched += 10
        t.truth(touched == 11, "the decoder's first and last matrices found")
        sm_restore["cpu"](agent.trainer.pol, w^, None)
        var hist = TensorImpl[DT].alloc(N * D.HIST * D.OBS)
        for b in range(N):
            for hh in range(D.HIST):
                for k in range(D.OBS):
                    hist.data[(b * D.HIST + hh) * D.OBS + k] = ib.hist0.data[(hh * N + b) * D.OBS + k]
        var goals = TensorImpl[DT].alloc(N * D.GOAL)
        for i in range(N * D.GOAL):
            goals.data[i] = ib.goals.data[i]
        var ori = TensorImpl[DT].alloc(N * 6)
        for b in range(N):
            var s = b * D.S + 3
            var r = b * D.REF + D.N_TRACKED * D.REF_BODY + 3
            sm_rel_ori_lane[DT](
                Q4[DT](ib.state.data[s], ib.state.data[s + 1], ib.state.data[s + 2], ib.state.data[s + 3]),
                Q4[DT](ib.refs.data[r], ib.refs.data[r + 1], ib.refs.data[r + 2], ib.refs.data[r + 3]),
                tp["cpu"](ori).unsafe_offset(b * 6),
            )
        var act = agent.trainer.act[N](hist, goals, ori=tp["cpu"](ori))
        agent.trainer.pol.zero_grad["cpu"](None)
        var o0 = sm_imagine[C, N, "cpu"](agent.trainer.wm, agent.trainer.pol, agent.trainer.critic, agent.trainer.tables, ib, 0.98, True)
        var g = sm_snapshot["cpu"](agent.trainer.pol, None, True)
        worst = 0.0
        size = 0.0
        for i in range(N * R.NDOF):
            worst = max(worst, abs(Float64(act.data[i] - o0.actions.data[i])))
            size = max(size, abs(Float64(act.data[i])))
        t.truth(worst == 0.0 and size > 0.0, "equal, bit for bit (largest action " + String(size) + ")")
        for b in range(N):
            for k in range(6):
                ori.data[b * 6 + k] = Scalar[DT](same[k])
        var act2 = agent.trainer.act[N](hist, goals, ori=tp["cpu"](ori))
        worst = 0.0
        for i in range(N * R.NDOF):
            worst = max(worst, abs(Float64(act.data[i] - act2.data[i])))
        t.truth(worst > 1e-4, "the reference facing the robot gives another action (by up to " + String(worst) + ")")
        var refused = False
        try:
            _ = agent.trainer.act[N](hist, goals)
        except:
            refused = True
        t.truth(refused, "acting without the input is refused")

        print("\n[4] the policy's gradient")
        var w0 = sm_snapshot["cpu"](agent.trainer.pol, None)
        for which in range(2):
            # along the gradient, then along its odd entries only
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

        print("\n[5] the CPU env")
        var env = SMTrackingEnv[R](2, sm_stand_library[R](2, 200, 0.05, sim0.qpos(2)), dr=False, obs_noise=False, reset_noise=False)
        var h2 = TensorImpl[DT].alloc(2 * D.HIST * D.OBS)
        var g2 = TensorImpl[DT].alloc(2 * D.GOAL)
        env.policy_inputs(h2, g2)
        worst = 0.0
        for i in range(12):
            worst = max(worst, abs(Float64(env.ori[i]) - same[i % 6]))
        t.truth(worst < 1e-6, "the identity on the reference (worst " + String(worst) + ")")

        comptime if GPU:
            print("\n[6] the device env")
            comptime NL = 8
            var ctx = DeviceContext()
            for noisy in range(2):
                var ge = SMTrackingEnvGpu[R, G1MjlabBatchedSim[NL]](
                    ctx, sm_stand_library[R](2, 200, 0.05, sim0.qpos(2)), G1MjlabBatchedSim[NL].create(ctx),
                    dr=False, obs_noise=noisy == 1, reset_noise=True,
                )
                var rb = SMReplayGpuOf[R](ctx, NL, 64)
                var gg = talloc["gpu"](NL * D.GOAL, Optional(ctx))
                for _ in range(15):
                    var a = TensorImpl[DT].alloc(NL * R.NDOF)
                    for i in range(NL * R.NDOF):
                        a.data[i] = Scalar[DT](random_float64(-2, 2))
                    a.upload_resident(ctx)
                    _ = ge.step(ctx, a, rb)
                ge.policy_inputs(ctx, gg)
                ge.ori.download(ctx)
                ge.s.download(ctx)
                var hf = ctx.enqueue_create_host_buffer[DType.int32](NL)
                ctx.enqueue_copy(hf, ge.frame)
                ctx.synchronize()
                worst = 0.0
                size = 0.0
                for l in range(NL):
                    var rp = ge.lib.rows_ptr().unsafe_offset(Int(hf[l]) * D.S)
                    var s = l * D.S + 3
                    var o = List[Scalar[DT]](length=6, fill=0)
                    sm_rel_ori_lane[DT](
                        Q4[DT](ge.s.data[s], ge.s.data[s + 1], ge.s.data[s + 2], ge.s.data[s + 3]),
                        Q4[DT](rp[unsafe_offset=3], rp[unsafe_offset=4], rp[unsafe_offset=5], rp[unsafe_offset=6]),
                        o.unsafe_ptr().as_unsafe_any_origin(),
                    )
                    for k in range(6):
                        worst = max(worst, abs(Float64(ge.ori.data[l * 6 + k] - o[k])))
                        size = max(size, abs(Float64(o[k]) - same[k]))
                if noisy == 0:
                    t.truth(worst < 1e-6 and size > 0.02, "the host's value (worst " + String(worst) + ", up to " + String(size) + " from the identity)")
                else:
                    t.truth(worst > 0.5 * SM_ORI_NOISE and worst <= SM_ORI_NOISE + 1e-6, "with noise, up to " + String(worst) + " away")

    print("\n===", t.checks - t.fails, "/", t.checks, "passed ===")
    if t.fails > 0:
        raise Error("test_supermimic_ori: " + String(t.fails) + " failed")
