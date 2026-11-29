"""The rewards' torque cost (`heads.SM_TORQUE_COST_MILLI`, `prompt.SM_P_TORQUE_COST_MILLI`), on Berkeley
Humanoid Lite.

    pixi run mojo run -I . -D SM_TORQUE_COST_MILLI=100 -D SM_P_TORQUE_COST_MILLI=100 -D BHL_EFFORT_PCT=150 \\
        tests/deep_agents/supermimic/test_supermimic_torque_cost.mojo

No dump: every reference is computed here, by another route than the code under test.

WHAT EACH SECTION CAN CATCH
===========================
[1] the sum, against the ENV'S OWN servo law: `bhl_pd_torque(bhl_pd_target(a), q, q̇)` is the function the
    simulator calls at every substep, and it is not the code of `sm_torque_cost_lane`. 64 random states and
    actions, with joints at their limit and joints inside it (both counted). 1e-12.
[2] the cost's VJP against central differences of the cost, on states with no joint within 1e-3 N·m of a
    limit: 8 random directions of (s, a) each. 1e-7 relative.
[3] a joint at its limit gives no gradient, and a joint inside it does.
[4] in the tracker's reward (`sm_heads_lane`): changing only the action, with `a_prev = a` so that the action
    rate is 0 on both sides, moves the total by dt · w · (the cost's change) and nothing else; and the reward's
    VJP equals central differences of the reward along 16 directions, on a reference near the state (the six
    tracking terms then have gradients of their own). The cost's share of the directional derivative is
    printed: a VJP that left the cost out would be wrong by that share.
[5] the same two checks in the interface's reward (`sm_prompt_reward_lane`).

WHAT IT CANNOT CATCH
====================
That the cost is the right one to train with: it is the torque at the END of a control step under the action
that led there, not the mean over the step's 10 substeps, and it leaves out the encoder bias and the env's
speed-limit rule. [1] draws joint speeds under the speed limit, where that rule does nothing.
"""

from std.math import sqrt
from std.random import random_float64, seed

from noeira.deep_agents.supermimic.heads import (
    SM_DT, SM_N_TERMS, SM_TORQUE_COST_MILLI, SM_TORQUE_REF, SM_W_TORQUE, SMHeadLayout, sm_heads_lane, sm_heads_vjp_lane,
    sm_torque_cost_lane, sm_torque_cost_vjp_lane,
)
from noeira.deep_agents.supermimic.prompt import (
    SM_P_DT, SM_P_TORQUE_COST_MILLI, SM_P_W_TORQUE, SMPromptScratch, SMSpec, sm_prompt_reward_lane, sm_prompt_reward_vjp_lane,
)
from noeira.deep_agents.supermimic.robot import BhlRobot, SMDims
from noeira.deep_agents.supermimic.tables import SMTables, sm_tables
from noeira.envs.robots.berkeley_humanoid_lite_config import bhl_effort_limit, bhl_pd_target, bhl_pd_torque


comptime R = BhlRobot
comptime D = SMDims[R]
comptime L = SMHeadLayout[R]
comptime SC = SMPromptScratch[R]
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


@always_inline
def _p(mut l: List[Float64]) -> Pointer[Float64, MutAnyOrigin]:
    return l.unsafe_ptr().as_unsafe_any_origin()


def _state(spread: Float64, speed: Float64) -> List[Float64]:
    """A state about the stand: the root upright near (0, 0, 0.5), the joints within `spread` of their default
    angles (inside the soft limits' kinks for the spreads used here), speeds within `speed`."""
    var s = List[Float64](length=D.S, fill=0.0)
    s[2] = 0.5 + random_float64(-0.02, 0.02)
    var q = [1.0, random_float64(-0.05, 0.05), random_float64(-0.05, 0.05), random_float64(-0.3, 0.3)]
    var n = sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
    for c in range(4):
        s[3 + c] = q[c] / n
    for j in range(D.NDOF):
        s[7 + j] = R.default_joint_pos(j) + random_float64(-spread, spread)
    for i in range(D.NV):
        s[D.NQ + i] = random_float64(-speed, speed)
    return s^


def _action(amp: Float64) -> List[Float64]:
    var a = List[Float64](length=D.NDOF, fill=0.0)
    for j in range(D.NDOF):
        a[j] = random_float64(-amp, amp)
    return a^


def _env_cost(s: List[Float64], a: List[Float64]) -> Float64:
    """Σ (τ / SM_TORQUE_REF)² with the env's servo law."""
    var c = 0.0
    for j in range(D.NDOF):
        var tau = bhl_pd_torque(j, bhl_pd_target(j, a[j]), s[7 + j], s[D.NQ + 6 + j])
        c += (tau / SM_TORQUE_REF) * (tau / SM_TORQUE_REF)
    return c


def _free_of_limits(s: List[Float64], a: List[Float64], margin: Float64) -> Bool:
    """No joint's unclipped torque within `margin` of ± its limit."""
    for j in range(D.NDOF):
        var raw = R.pd_kp(j) * (bhl_pd_target(j, a[j]) - s[7 + j]) - R.pd_kd(j) * s[D.NQ + 6 + j]
        if abs(abs(raw) - bhl_effort_limit(j)) < margin:
            return False
    return True


def _cost(mut s: List[Float64], mut a: List[Float64]) -> Float64:
    return sm_torque_cost_lane[F64, R](_p(s), _p(a))


def _near_reference(mut tb: SMTables[F64], mut s: List[Float64], mut a: List[Float64]) -> List[Float64]:
    """A reference frame a few centimetres from the state's own body poses: the FK that `sm_heads_lane` leaves
    in its scratch, plus noise."""
    var rf = List[Float64](length=D.REF, fill=0.0)
    for k in range(D.N_TRACKED):
        rf[k * D.REF_BODY + 3] = 1.0
    rf[D.N_TRACKED * D.REF_BODY + 3] = 1.0
    var xi = List[Float64](length=D.X, fill=0.0)
    var terms = List[Float64](length=SM_N_TERMS, fill=0.0)
    var feat = List[Float64](length=2, fill=0.0)
    var obs = List[Float64](length=D.OBS, fill=0.0)
    var sc = List[Float64](length=L.SCRATCH, fill=0.0)
    _ = sm_heads_lane[F64, R](tb.tree_ptr(), tb.head_ptr(), _p(s), _p(a), _p(a), _p(xi), _p(rf), _p(terms), _p(feat), _p(obs), _p(sc))
    for k in range(D.N_TRACKED):
        var b = Int(tb.head[L.TRACKED + k])
        for c in range(3):
            rf[k * D.REF_BODY + c] = sc[b * 3 + c] + random_float64(-0.05, 0.05)
            rf[k * D.REF_BODY + 7 + c] = sc[D.NB * 7 + b * 3 + c] + random_float64(-0.2, 0.2)
            rf[k * D.REF_BODY + 10 + c] = sc[D.NB * 10 + b * 3 + c] + random_float64(-0.5, 0.5)
        for c in range(4):
            rf[k * D.REF_BODY + 3 + c] = sc[D.NB * 3 + b * 4 + c] + random_float64(-0.03, 0.03)
    var rr = D.N_TRACKED * D.REF_BODY
    for c in range(3):
        rf[rr + c] = s[c] + random_float64(-0.03, 0.03)
    for c in range(4):
        rf[rr + 3 + c] = s[3 + c]
    return rf^


def _tracker_reward(mut tb: SMTables[F64], mut s: List[Float64], mut a: List[Float64], mut ap: List[Float64], mut rf: List[Float64], mut sc: List[Float64]) -> Float64:
    var xi = List[Float64](length=D.X, fill=0.0)
    var terms = List[Float64](length=SM_N_TERMS, fill=0.0)
    var feat = List[Float64](length=2, fill=0.0)
    var obs = List[Float64](length=D.OBS, fill=0.0)
    return sm_heads_lane[F64, R](tb.tree_ptr(), tb.head_ptr(), _p(s), _p(a), _p(ap), _p(xi), _p(rf), _p(terms), _p(feat), _p(obs), _p(sc))


def _prompt_reward(mut tb: SMTables[F64], mut s: List[Float64], mut a: List[Float64], mut ap: List[Float64], mut spec: List[Float64], mut sc: List[Float64]) -> Float64:
    return sm_prompt_reward_lane[F64, R](tb.tree_ptr(), tb.head_ptr(), _p(s), _p(a), _p(ap), _p(spec), _p(sc))


def _cost_derivative(mut s: List[Float64], mut a: List[Float64], ds: List[Float64], da: List[Float64]) -> Float64:
    """The cost's own directional derivative, by its VJP."""
    var gs = List[Float64](length=D.S, fill=0.0)
    var ga = List[Float64](length=D.NDOF, fill=0.0)
    sm_torque_cost_vjp_lane[F64, R](_p(s), _p(a), 1.0, _p(gs), _p(ga))
    var d = 0.0
    for i in range(D.S):
        d += gs[i] * ds[i]
    for j in range(D.NDOF):
        d += ga[j] * da[j]
    return d


def main() raises:
    comptime assert SM_TORQUE_COST_MILLI != 0 and SM_P_TORQUE_COST_MILLI != 0, (
        "build with -D SM_TORQUE_COST_MILLI=100 -D SM_P_TORQUE_COST_MILLI=100: at 0 the cost is not compiled"
    )
    var t = Tally()
    seed(29)
    print("torque cost: tracker", SM_W_TORQUE, ", interface", SM_P_W_TORQUE, ", per (τ /", SM_TORQUE_REF, "N·m)²; knee limit", bhl_effort_limit(13), "N·m")

    print("\n[1] the sum against the env's servo law")
    var worst = 0.0
    var at_limit = 0
    var inside = 0
    for n in range(64):
        var s = _state(0.3, 3.0)
        var a = _action(2.0 if n % 2 == 0 else 0.4)
        for j in range(D.NDOF):
            var tau = bhl_pd_torque(j, bhl_pd_target(j, a[j]), s[7 + j], s[D.NQ + 6 + j])
            if abs(tau) >= bhl_effort_limit(j):
                at_limit += 1
            else:
                inside += 1
        var want = _env_cost(s, a)
        worst = max(worst, abs(_cost(s, a) - want) / max(1.0, want))
    t.truth(worst <= 1e-12, "64 lanes: max rel err " + String(worst))
    t.truth(at_limit > 100 and inside > 100, String(at_limit) + " joint-lanes at their limit, " + String(inside) + " inside it")

    print("\n[2] the cost's VJP against central differences")
    var h = 1e-6
    worst = 0.0
    var done = 0
    while done < 16:
        var s = _state(0.2, 2.0)
        var a = _action(0.8)
        if not _free_of_limits(s, a, 1e-3):
            continue
        done += 1
        for _ in range(8):
            var ds = List[Float64](length=D.S, fill=0.0)
            var da = List[Float64](length=D.NDOF, fill=0.0)
            for i in range(D.S):
                ds[i] = random_float64(-1, 1)
            for j in range(D.NDOF):
                da[j] = random_float64(-1, 1)
            var sp = s.copy()
            var sm = s.copy()
            var apl = a.copy()
            var ami = a.copy()
            for i in range(D.S):
                sp[i] += h * ds[i]
                sm[i] -= h * ds[i]
            for j in range(D.NDOF):
                apl[j] += h * da[j]
                ami[j] -= h * da[j]
            var fd = (_cost(sp, apl) - _cost(sm, ami)) / (2 * h)
            var an = _cost_derivative(s, a, ds, da)
            worst = max(worst, abs(fd - an) / max(abs(fd), 1e-3))
    t.truth(worst <= 1e-7, "16 lanes × 8 directions: max rel err " + String(worst))

    print("\n[3] a joint at its limit gives no gradient")
    var s3 = _state(0.0, 0.0)
    var a3 = List[Float64](length=D.NDOF, fill=0.0)
    a3[13] = 4.0                                   # the left knee's target 1 rad away: 20 N·m asked
    a3[10] = 0.5                                   # the left hip roll: 2.5 N·m
    var gs3 = List[Float64](length=D.S, fill=0.0)
    var ga3 = List[Float64](length=D.NDOF, fill=0.0)
    sm_torque_cost_vjp_lane[F64, R](_p(s3), _p(a3), 1.0, _p(gs3), _p(ga3))
    t.truth(ga3[13] == 0.0 and gs3[7 + 13] == 0.0 and gs3[D.NQ + 6 + 13] == 0.0, "the knee at its limit: zero")
    var want10 = 2.0 * 2.5 / (SM_TORQUE_REF * SM_TORQUE_REF) * R.pd_kp(10) * R.action_scale(10)
    t.truth(abs(ga3[10] - want10) <= 1e-12 and gs3[7 + 10] < 0.0 and gs3[D.NQ + 6 + 10] < 0.0, "the hip roll at 2.5 N·m: ∂/∂a = " + String(ga3[10]) + " (2·τ/ref²·kp·scale = " + String(want10) + ")")
    var lim13 = bhl_effort_limit(13)
    t.truth(abs(_cost(s3, a3) - (lim13 * lim13 + 2.5 * 2.5) / (SM_TORQUE_REF * SM_TORQUE_REF)) <= 1e-12, "its cost is (limit² + 2.5²) / ref²")

    var sim = R.SIM.create()
    var q0 = List[Float64](length=D.NDOF, fill=0.0)
    for j in range(D.NDOF):
        q0[j] = R.default_joint_pos(j)
    var tb = sm_tables[F64, R](sim, q0)

    print("\n[4] in the tracker's reward")
    var sc4 = List[Float64](length=L.SCRATCH, fill=0.0)
    worst = 0.0
    var worst_fd = 0.0
    var share = 0.0
    done = 0
    while done < 16:
        var s = _state(0.2, 2.0)
        var a = _action(0.8)
        var a2 = _action(0.8)
        if not (_free_of_limits(s, a, 1e-3) and _free_of_limits(s, a2, 1e-3)):
            continue
        done += 1
        var rf = _near_reference(tb, s, a)
        # only the action changes, the action rate is 0 on both sides
        var same = a.copy()
        var same2 = a2.copy()
        var r_a = _tracker_reward(tb, s, a, same, rf, sc4)
        var r_a2 = _tracker_reward(tb, s, a2, same2, rf, sc4)
        var want = SM_DT * SM_W_TORQUE * (_env_cost(s, a) - _env_cost(s, a2))
        worst = max(worst, abs((r_a - r_a2) - want))
        # the VJP of the whole reward
        var ap = _action(0.8)
        _ = _tracker_reward(tb, s, a, ap, rf, sc4)
        var gf = List[Float64](length=2, fill=0.0)
        var go = List[Float64](length=D.OBS, fill=0.0)
        var gs = List[Float64](length=D.S, fill=0.0)
        var ga = List[Float64](length=D.NDOF, fill=0.0)
        var gap = List[Float64](length=D.NDOF, fill=0.0)
        sm_heads_vjp_lane[F64, R](
            tb.tree_ptr(), tb.head_ptr(), _p(s), _p(a), _p(ap), _p(rf), 1.0, _p(gf), _p(go), _p(sc4), _p(gs), _p(ga), _p(gap),
        )
        var ds = List[Float64](length=D.S, fill=0.0)
        var da = List[Float64](length=D.NDOF, fill=0.0)
        var dap = List[Float64](length=D.NDOF, fill=0.0)
        var an = 0.0
        for i in range(D.S):
            ds[i] = random_float64(-1, 1)
            an += gs[i] * ds[i]
        for j in range(D.NDOF):
            da[j] = random_float64(-1, 1)
            dap[j] = random_float64(-1, 1)
            an += ga[j] * da[j] + gap[j] * dap[j]
        var sp = s.copy()
        var sm = s.copy()
        var apl = a.copy()
        var ami = a.copy()
        var appl = ap.copy()
        var apmi = ap.copy()
        for i in range(D.S):
            sp[i] += h * ds[i]
            sm[i] -= h * ds[i]
        for j in range(D.NDOF):
            apl[j] += h * da[j]
            ami[j] -= h * da[j]
            appl[j] += h * dap[j]
            apmi[j] -= h * dap[j]
        var fd = (_tracker_reward(tb, sp, apl, appl, rf, sc4) - _tracker_reward(tb, sm, ami, apmi, rf, sc4)) / (2 * h)
        worst_fd = max(worst_fd, abs(fd - an) / max(abs(fd), 1e-3))
        share = max(share, abs(SM_DT * SM_W_TORQUE * _cost_derivative(s, a, ds, da)) / max(abs(fd), 1e-3))
    t.truth(worst <= 1e-13, "a change of action alone moves the reward by dt·w·Δcost: max abs err " + String(worst))
    t.truth(worst_fd <= 1e-6, "∂reward / ∂(s, a, a_prev), 16 lanes: max rel err " + String(worst_fd))
    t.truth(share >= 1e-2, "the cost's share of a directional derivative reaches " + String(share) + ": the check above sees it")

    print("\n[5] in the interface's reward")
    var sc5 = List[Float64](length=SC.SIZE, fill=0.0)
    worst = 0.0
    worst_fd = 0.0
    share = 0.0
    done = 0
    while done < 16:
        var s = _state(0.2, 2.0)
        var a = _action(0.8)
        var a2 = _action(0.8)
        if not (_free_of_limits(s, a, 1e-3) and _free_of_limits(s, a2, 1e-3)):
            continue
        done += 1
        var spec = List[Float64](length=SMSpec.SIZE, fill=0.0)
        var same = a.copy()
        var same2 = a2.copy()
        _ = _prompt_reward(tb, s, a, same, spec, sc5)          # leaves the state's atoms in the scratch
        for k in range(SMSpec.ATOMS):
            spec[SMSpec.T + k] = sc5[SC.ATOMS + k] + random_float64(-0.2, 0.2)
            spec[SMSpec.IW + k] = random_float64(1.0, 8.0)
        for g in range(SMSpec.GROUPS):
            spec[SMSpec.W + g] = random_float64(0.5, 2.0)
        spec[SMSpec.LEAN] = 4.0
        var r_a = _prompt_reward(tb, s, a, same, spec, sc5)
        var r_a2 = _prompt_reward(tb, s, a2, same2, spec, sc5)
        var want = SM_P_DT * SM_P_W_TORQUE * (_env_cost(s, a) - _env_cost(s, a2))
        worst = max(worst, abs((r_a - r_a2) - want))
        var ap = _action(0.8)
        _ = _prompt_reward(tb, s, a, ap, spec, sc5)
        var go = List[Float64](length=D.OBS, fill=0.0)
        var gs = List[Float64](length=D.S, fill=0.0)
        var ga = List[Float64](length=D.NDOF, fill=0.0)
        var gap = List[Float64](length=D.NDOF, fill=0.0)
        sm_prompt_reward_vjp_lane[F64, R](
            tb.tree_ptr(), tb.head_ptr(), _p(s), _p(a), _p(ap), _p(spec), 1.0, 0.0, _p(go), _p(sc5), _p(gs), _p(ga), _p(gap),
        )
        var ds = List[Float64](length=D.S, fill=0.0)
        var da = List[Float64](length=D.NDOF, fill=0.0)
        var dap = List[Float64](length=D.NDOF, fill=0.0)
        var an = 0.0
        for i in range(D.S):
            ds[i] = random_float64(-1, 1)
            an += gs[i] * ds[i]
        for j in range(D.NDOF):
            da[j] = random_float64(-1, 1)
            dap[j] = random_float64(-1, 1)
            an += ga[j] * da[j] + gap[j] * dap[j]
        var sp = s.copy()
        var sm = s.copy()
        var apl = a.copy()
        var ami = a.copy()
        var appl = ap.copy()
        var apmi = ap.copy()
        for i in range(D.S):
            sp[i] += h * ds[i]
            sm[i] -= h * ds[i]
        for j in range(D.NDOF):
            apl[j] += h * da[j]
            ami[j] -= h * da[j]
            appl[j] += h * dap[j]
            apmi[j] -= h * dap[j]
        var fd = (_prompt_reward(tb, sp, apl, appl, spec, sc5) - _prompt_reward(tb, sm, ami, apmi, spec, sc5)) / (2 * h)
        worst_fd = max(worst_fd, abs(fd - an) / max(abs(fd), 1e-3))
        share = max(share, abs(SM_P_DT * SM_P_W_TORQUE * _cost_derivative(s, a, ds, da)) / max(abs(fd), 1e-3))
    t.truth(worst <= 1e-13, "a change of action alone moves the reward by dt·w·Δcost: max abs err " + String(worst))
    t.truth(worst_fd <= 2e-6, "∂reward / ∂(s, a, a_prev), 16 lanes: max rel err " + String(worst_fd))
    t.truth(share >= 1e-2, "the cost's share of a directional derivative reaches " + String(share) + ": the check above sees it")

    print("\n===", t.checks - t.fails, "/", t.checks, "passed ===")
    if t.fails > 0:
        raise Error("test_supermimic_torque_cost: " + String(t.fails) + " failed")
