"""SuperMimic R1 (test-time action refinement) and T1 (the factored critic):
the two new reverse passes against central finite differences.

    pixi run mojo run -I . tests/deep_agents/supermimic/test_supermimic_refine_factored.mojo

Answers by construction, no reference implementation. CPU, tiny widths, a
world model trained for a few updates on a 2-clip stand library (as in
test_supermimic_fast.mojo), H = 8.

WHAT EACH SECTION CAN CATCH
===========================
[1] the given first action (`sm_imagine`'s `a0`): J with a0 = the policy's
    own first action equals J without a0 (the substitution is exact); the
    per-lane J (`j_lane`) averages to J; `g_a0` equals a central finite
    difference of −J/H in a0 on 8 (lane, joint) entries, which exercises the
    action-rate term at t = 0, the world-model step and every later policy
    step through the history; one normalised step against `g_a0` raises J.
[2] the factored value's product rule (`sm_factor_v_back`): gu and gφ equal
    finite differences of (1 − σ(φ))·softplus(u) at 6 points.
[3] the factored critic in imagination: with V(s_H) = (1 − F)·softplus(V_alive)
    and γ = 0.98 (V_alive lifted to ~10 and F made state-dependent, so the
    value term weighs as in training), the policy gradient on three decoder biases equals a
    central finite difference of −J/H; the scalar critic's gradient at the
    same weights does not (the check has power).
[4] a CPU policy update with the factored critic on (TD(λ) targets through
    the product, the critic fit through `sm_fmse`) runs and stays finite.

NOT COVERED: F's BCE step (`FailureFitStep`) is device only; its labels are
checked by the stats the trainer prints on the box (mean F, mean label,
share of windows with a fall).
"""

from std.math import abs, exp, log, sqrt

from noeira.deep_agents.supermimic.agent import SuperMimicAgent, sm_agent
from noeira.deep_agents.supermimic.config import SMConfig
from noeira.deep_agents.supermimic.factored import sm_factor_v, sm_factor_v_back
from noeira.deep_agents.supermimic.imagination import SMImagBatch, sm_imagine, sm_imagine_v
from noeira.deep_agents.supermimic.lanes import tp
from noeira.deep_agents.supermimic.params import sm_restore, sm_snapshot
from noeira.deep_agents.supermimic.prompt_eval import sm_stand_library
from noeira.deep_agents.supermimic.robot import G1MjlabRobot, SMDims
from noeira.nn.constants import DT
from noeira.nn.core.tensor import TensorImpl


comptime R = G1MjlabRobot
comptime D = SMDims[R]
comptime LANES = 8
comptime H = 8
comptime NA = R.NDOF
comptime C = SMConfig["cpu", R, 32, 16, 32, 32, 32, 32, 32, 32, 32, 32, 32, 16, LANES, 8, 8, H]
comptime EPS = 0.02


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


def _j_a0(mut agent: SuperMimicAgent[C], mut ib: SMImagBatch[R], mut a0: TensorImpl[DT]) raises -> Float64:
    var o = sm_imagine[C, LANES, "cpu"](
        agent.trainer.wm, agent.trainer.pol, agent.trainer.critic, agent.trainer.tables, ib, 0.99, False, 0, None, None,
        False, 0.0, tp["cpu"](a0),
    )
    return o.j


def _j_fact(mut agent: SuperMimicAgent[C], mut ib: SMImagBatch[R], factored: Bool, grad: Bool) raises -> Float64:
    var o = sm_imagine_v[C, LANES, "cpu"](
        agent.trainer.wm, agent.trainer.pol, agent.trainer.critic, agent.trainer.fnet, factored, agent.trainer.tables, ib,
        0.98, grad,
    )
    return o.j


def _sig(x: Float64) -> Float64:
    return 1.0 / (1.0 + exp(-x))


def _sp(x: Float64) -> Float64:
    return log(1.0 + exp(x))


def main() raises:
    var t = Tally()
    var sim0 = R.SIM.create()
    var agent = sm_agent[C](sm_stand_library[R](2, 200, 0.05, sim0.qpos(2)), 2000, False, 0, utd=1.0, warmup=14)
    agent.train(20, 0)                       # 7 updates: the world model answers to actions
    var ib = agent.start_batch()

    print("\n[1] the given first action (R1)")
    var o0 = sm_imagine[C, LANES, "cpu"](agent.trainer.wm, agent.trainer.pol, agent.trainer.critic, agent.trainer.tables, ib, 0.99, False)
    var a0 = TensorImpl[DT].alloc(LANES * NA)
    for i in range(LANES * NA):
        a0.data[i] = o0.actions.data[i]      # t-major: the first N·n entries are a_0
    var jl = TensorImpl[DT].alloc(LANES)
    var oa = sm_imagine[C, LANES, "cpu"](
        agent.trainer.wm, agent.trainer.pol, agent.trainer.critic, agent.trainer.tables, ib, 0.99, False, 0, None, None,
        False, 0.0, tp["cpu"](a0), None, tp["cpu"](jl),
    )
    var jm = 0.0
    for b in range(LANES):
        jm += Float64(jl.data[b])
    jm /= Float64(LANES)
    t.truth(abs(oa.j - o0.j) <= 1e-6 * abs(o0.j), "a0 = the policy's action: J " + String(oa.j) + " = " + String(o0.j))
    t.truth(abs(jm - oa.j) <= 1e-6 * abs(oa.j), "mean of the per-lane J " + String(jm) + " = J")

    var ga = TensorImpl[DT].alloc(LANES * NA)
    agent.trainer.pol.zero_grad["cpu"](None)
    _ = sm_imagine[C, LANES, "cpu"](
        agent.trainer.wm, agent.trainer.pol, agent.trainer.critic, agent.trainer.tables, ib, 0.99, True, 0, None, None,
        False, 0.0, tp["cpu"](a0), tp["cpu"](ga),
    )
    var fd_err = 0.0
    var fd_scale = 0.0
    var gnorm = 0.0
    for i in range(LANES * NA):
        gnorm += Float64(ga.data[i]) ** 2
    for e in range(8):
        var b = e
        var j = [0, 3, 7, 12, 15, 20, 24, 28][e] % NA
        var k = b * NA + j
        var base = a0.data[k]
        a0.data[k] = base + Scalar[DT](EPS)
        var jp = _j_a0(agent, ib, a0)
        a0.data[k] = base - Scalar[DT](EPS)
        var jn = _j_a0(agent, ib, a0)
        a0.data[k] = base
        var fd = -(jp - jn) / (2.0 * EPS * Float64(H))
        print("    lane", b, "joint", j, ": finite difference", fd, "| g_a0", Float64(ga.data[k]))
        fd_err = max(fd_err, abs(fd - Float64(ga.data[k])))
        fd_scale = max(fd_scale, abs(fd))
    t.truth(fd_scale > 0.0 and fd_err <= 0.03 * fd_scale, "g_a0 is the finite difference of -J/H (worst " + String(fd_err) + " of " + String(fd_scale) + ")")
    # one normalised step per lane, as `SMRefiner` takes it (a -= eta g/|g|)
    var a1 = TensorImpl[DT].alloc(LANES * NA)
    for b in range(LANES):
        var nb = 0.0
        for j in range(NA):
            nb += Float64(ga.data[b * NA + j]) ** 2
        nb = sqrt(nb) + 1e-12
        for j in range(NA):
            a1.data[b * NA + j] = a0.data[b * NA + j] - Scalar[DT](0.05 * Float64(ga.data[b * NA + j]) / nb)
    var j1 = _j_a0(agent, ib, a1)
    t.truth(j1 > oa.j, "one normalised step (eta 0.05) raises J: " + String(oa.j) + " -> " + String(j1))

    print("\n[2] the product rule")
    var u = TensorImpl[DT].alloc(6)
    var f = TensorImpl[DT].alloc(6)
    var v = TensorImpl[DT].alloc(6)
    var gv = TensorImpl[DT].alloc(6)
    var gu = TensorImpl[DT].alloc(6)
    var gp = TensorImpl[DT].alloc(6)
    var us: List[Float64] = [-3.0, -0.5, 0.0, 0.7, 2.0, 6.0]
    var ps: List[Float64] = [-4.0, 1.5, 0.0, -0.3, 3.0, -1.0]
    for i in range(6):
        u.data[i] = Scalar[DT](us[i])
        f.data[i] = Scalar[DT](_sig(ps[i]))
        gv.data[i] = Scalar[DT](0.5 + 0.25 * Float64(i))
    sm_factor_v["cpu"](None, 6, tp["cpu"](u), tp["cpu"](f), tp["cpu"](v))
    sm_factor_v_back["cpu"](None, 6, tp["cpu"](u), tp["cpu"](f), tp["cpu"](gv), tp["cpu"](gu), tp["cpu"](gp))
    var ev = 0.0
    var eg = 0.0
    for i in range(6):
        comptime h = 1e-4
        var w = Float64(gv.data[i])
        var want_v = (1.0 - _sig(ps[i])) * _sp(us[i])
        var fu = w * ((1.0 - _sig(ps[i])) * _sp(us[i] + h) - (1.0 - _sig(ps[i])) * _sp(us[i] - h)) / (2.0 * h)
        var fp = w * ((1.0 - _sig(ps[i] + h)) * _sp(us[i]) - (1.0 - _sig(ps[i] - h)) * _sp(us[i])) / (2.0 * h)
        ev = max(ev, abs(Float64(v.data[i]) - want_v) / max(abs(want_v), 1e-3))
        eg = max(eg, abs(Float64(gu.data[i]) - fu) / max(abs(fu), 1e-3))
        eg = max(eg, abs(Float64(gp.data[i]) - fp) / max(abs(fp), 1e-3))
    t.truth(ev <= 1e-5, "v = (1 - F) softplus(u) at 6 points (worst relative " + String(ev) + ")")
    t.truth(eg <= 1e-4, "gu and gphi are its finite differences (worst relative " + String(eg) + ")")

    print("\n[3] the factored critic in imagination (T1)")
    agent.trainer.set_factored(True)
    # make V(s_H) weigh as it does in training (V ~ r / (1 - gamma), not the
    # young critic's ~0.2) and F depend on the state: V_alive's last bias + 10,
    # F's last weights x 4
    var cw = sm_snapshot["cpu"](agent.trainer.critic, None)
    cw[len(cw) - 1][0] += Scalar[DT](10.0)
    sm_restore["cpu"](agent.trainer.critic, cw^, None)
    var fw = sm_snapshot["cpu"](agent.trainer.fnet, None)
    for i in range(len(fw[len(fw) - 2])):
        fw[len(fw) - 2][i] *= Scalar[DT](4.0)
    sm_restore["cpu"](agent.trainer.fnet, fw^, None)
    agent.trainer.pol.zero_grad["cpu"](None)
    var jf = _j_fact(agent, ib, True, True)
    var g_fact = sm_snapshot["cpu"](agent.trainer.pol, None, True)
    agent.trainer.pol.zero_grad["cpu"](None)
    var js = _j_fact(agent, ib, False, True)
    var g_scal = sm_snapshot["cpu"](agent.trainer.pol, None, True)
    print("    J factored", jf, "| J scalar critic", js)
    var w0 = sm_snapshot["cpu"](agent.trainer.pol, None)
    var last = len(w0) - 1                   # the decoder's last bias: one entry per joint
    var f_err = 0.0
    var f_scale = 0.0
    var s_err = 0.0
    for e in range(3):
        var k = [0, 7, 20][e]
        var wp = w0.copy()
        wp[last][k] += Scalar[DT](EPS)
        sm_restore["cpu"](agent.trainer.pol, wp^, None)
        var jp = _j_fact(agent, ib, True, False)
        var wn = w0.copy()
        wn[last][k] -= Scalar[DT](EPS)
        sm_restore["cpu"](agent.trainer.pol, wn^, None)
        var jn = _j_fact(agent, ib, True, False)
        var fd = -(jp - jn) / (2.0 * EPS * Float64(H))
        print("    decoder bias", k, ": finite difference", fd, "| factored", Float64(g_fact[last][k]), "| scalar", Float64(g_scal[last][k]))
        f_err = max(f_err, abs(fd - Float64(g_fact[last][k])))
        s_err = max(s_err, abs(fd - Float64(g_scal[last][k])))
        f_scale = max(f_scale, abs(fd))
    sm_restore["cpu"](agent.trainer.pol, w0.copy(), None)
    t.truth(f_scale > 0.0 and f_err <= 0.03 * f_scale, "the factored gradient is the finite difference of -J/H (worst " + String(f_err) + " of " + String(f_scale) + ")")
    t.truth(s_err > 0.2 * f_scale, "the scalar critic's gradient is not (worst " + String(s_err) + "): the check has power")

    print("\n[4] policy updates with the factored critic")
    var u0 = agent.updates
    agent.train(23, 0)
    var o2 = sm_imagine_v[C, LANES, "cpu"](
        agent.trainer.wm, agent.trainer.pol, agent.trainer.critic, agent.trainer.fnet, True, agent.trainer.tables, ib, 0.98, False,
    )
    var finite = o2.j == o2.j and abs(o2.j) < 1e6
    t.truth(agent.updates == u0 + 3 and finite, String(agent.updates - u0) + " updates, J after them " + String(o2.j))

    print("\n===", t.checks - t.fails, "/", t.checks, "passed ===")
    if t.fails != 0:
        raise Error("test_supermimic_refine_factored: " + String(t.fails) + " failed")
