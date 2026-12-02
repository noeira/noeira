"""The interface's joystick options (`prompt.SM_P_STAND_COST_MILLI`, `prompt.SM_P_IW_V_PCT`,
`prompt_bank.SM_P_JOY`), on Berkeley Humanoid Lite.

    pixi run mojo run -I . -D SM_P_STAND_COST_MILLI=100 -D SM_P_JOY=1 -D SM_P_IW_V_PCT=400 \\
        tests/deep_agents/supermimic/test_supermimic_joystick_recipe.mojo

No dump: the references are the env's servo law and the draw's own probabilities.

WHAT EACH SECTION CAN CATCH
===========================
[1] the stand cost in the interface's reward: with `a_prev = a` (no action rate) and the state fixed, a change
    of action alone moves the reward by dt · w · Δ(Σ (τ / ref)²) under command zero, also with a height group on
    beside it, and by EXACTLY 0 under a moving command, under a stand whose yaw group is off, and under a posture
    with no velocity group: the cost reaches the stand and nothing else.
[2] the reward's VJP against central differences under command zero, with the cost's share of the directional
    derivative printed: a VJP that left the stand cost out would be wrong by that share.
[3] the joystick family: 40,000 draws against the shares the option promises (velocity alone 60 %, command
    zero 15 % of the velocity parts, a pure backward command 0.45 · 0.30 · 0.75/1.75 of them), every target
    within its range, a single-axis yaw rate within 1.5 rad/s. Bands of 4 to 5 binomial standard deviations.
[4] the velocity kernel's width: `SMPromptScale.IW_V` and the spec `sm_spec_velocity` writes, at
    `SM_P_IW_V_PCT` % of Table A.6's.

WHAT IT CANNOT CATCH
====================
That these options make an interface that walks backward or stands cooler: only a training run says so. That
the default build is unchanged: the existing gates (`test_supermimic_prompt_data`, `test_supermimic_prompt`,
`test_supermimic_torque_cost`) run without the options for that.
"""

from std.math import sqrt
from std.random import random_float64, seed

from noeira.deep_agents.supermimic.heads import SM_TORQUE_REF, sm_torque_cost_vjp_lane
from noeira.deep_agents.supermimic.prompt import (
    SM_P_DT, SM_P_IW_V, SM_P_IW_V_PCT, SM_P_STAND_COST_MILLI, SM_P_TORQUE_COST_MILLI, SM_P_W_STAND_TORQUE,
    SMPromptScale, SMPromptScratch, SMSpec, sm_prompt_reward_lane, sm_prompt_reward_vjp_lane, sm_spec_is_stand,
    sm_spec_velocity,
)
from noeira.deep_agents.supermimic.prompt_bank import SM_B_JOY_WZ, SM_P_JOY, SMBankScale, sm_draw_spec
from noeira.deep_agents.supermimic.robot import BhlRobot, SMDims
from noeira.deep_agents.supermimic.tables import SMTables, sm_tables
from noeira.envs.robots.berkeley_humanoid_lite_config import bhl_effort_limit, bhl_pd_target, bhl_pd_torque
from noeira.nn.constants import DT


comptime R = BhlRobot
comptime D = SMDims[R]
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
    """A state about the stand, as `test_supermimic_torque_cost`'s."""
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
    for j in range(D.NDOF):
        var raw = R.pd_kp(j) * (bhl_pd_target(j, a[j]) - s[7 + j]) - R.pd_kd(j) * s[D.NQ + 6 + j]
        if abs(abs(raw) - bhl_effort_limit(j)) < margin:
            return False
    return True


def _reward(mut tb: SMTables[F64], mut s: List[Float64], mut a: List[Float64], mut ap: List[Float64], mut spec: List[Float64], mut sc: List[Float64]) -> Float64:
    return sm_prompt_reward_lane[F64, R](tb.tree_ptr(), tb.head_ptr(), _p(s), _p(a), _p(ap), _p(spec), _p(sc))


def _velocity_spec(vx: Float64, vy: Float64, wz: Float64) -> List[Float64]:
    var spec = List[Float64](length=SMSpec.SIZE, fill=0.0)
    sm_spec_velocity[F64, R](_p(spec), vx, vy, wz)
    return spec^


def main() raises:
    comptime assert SM_P_STAND_COST_MILLI != 0 and SM_P_JOY != 0 and SM_P_IW_V_PCT != 100, (
        "build with -D SM_P_STAND_COST_MILLI=100 -D SM_P_JOY=1 -D SM_P_IW_V_PCT=400: the defaults compile nothing"
    )
    comptime assert SM_P_TORQUE_COST_MILLI == 0, "[1] reads the stand cost alone: build without SM_P_TORQUE_COST_MILLI"
    var t = Tally()
    seed(31)
    print("stand cost", SM_P_W_STAND_TORQUE, "per (τ /", SM_TORQUE_REF, "N·m)²; velocity kernel at", SM_P_IW_V_PCT, "%; joystick family on")

    var sim = R.SIM.create()
    var q0 = List[Float64](length=D.NDOF, fill=0.0)
    for j in range(D.NDOF):
        q0[j] = R.default_joint_pos(j)
    var tb = sm_tables[F64, R](sim, q0)
    var sc = List[Float64](length=SC.SIZE, fill=0.0)

    print("\n[1] the stand cost reaches command zero and nothing else")
    var stand = _velocity_spec(0.0, 0.0, 0.0)
    var stand_h = stand.copy()
    stand_h[SMSpec.T + SMSpec.A_H] = 0.45
    stand_h[SMSpec.IW + SMSpec.A_H] = 100.0
    stand_h[SMSpec.W + SMSpec.G_H] = 1.0
    var moving = _velocity_spec(-0.25, 0.0, 0.0)
    var no_yaw = stand.copy()
    no_yaw[SMSpec.W + SMSpec.G_YAW] = 0.0
    var posture = List[Float64](length=SMSpec.SIZE, fill=0.0)
    posture[SMSpec.T + SMSpec.A_H] = 0.45
    posture[SMSpec.IW + SMSpec.A_H] = 100.0
    posture[SMSpec.W + SMSpec.G_H] = 4.0
    posture[SMSpec.LEAN] = 4.0
    t.truth(
        sm_spec_is_stand(_p(stand)) and sm_spec_is_stand(_p(stand_h)) and not sm_spec_is_stand(_p(moving))
        and not sm_spec_is_stand(_p(no_yaw)) and not sm_spec_is_stand(_p(posture)),
        "sm_spec_is_stand: the stand and the stand at a height yes; back 0.25, no yaw group, a posture no",
    )
    var worst_stand = 0.0
    var worst_other = 0.0
    var biggest = 0.0
    var done = 0
    while done < 16:
        var s = _state(0.2, 2.0)
        var a = _action(0.8)
        var a2 = _action(0.8)
        if not (_free_of_limits(s, a, 1e-3) and _free_of_limits(s, a2, 1e-3)):
            continue
        done += 1
        var want = SM_P_DT * SM_P_W_STAND_TORQUE * (_env_cost(s, a) - _env_cost(s, a2))
        biggest = max(biggest, abs(want))
        for which in range(2):
            var spec = stand.copy() if which == 0 else stand_h.copy()
            var same = a.copy()
            var same2 = a2.copy()
            var d = _reward(tb, s, a, same, spec, sc) - _reward(tb, s, a2, same2, spec, sc)
            worst_stand = max(worst_stand, abs(d - want))
        for which in range(3):
            var spec = moving.copy() if which == 0 else (no_yaw.copy() if which == 1 else posture.copy())
            var same = a.copy()
            var same2 = a2.copy()
            var d = _reward(tb, s, a, same, spec, sc) - _reward(tb, s, a2, same2, spec, sc)
            worst_other = max(worst_other, abs(d))
    t.truth(worst_stand <= 1e-13, "command zero, alone and with a height: Δreward = dt·w·Δcost, max abs err " + String(worst_stand) + " (Δ up to " + String(biggest) + ")")
    t.truth(worst_other == 0.0, "back 0.25, no yaw group, a posture: a change of action alone moves nothing, max " + String(worst_other))
    t.truth(biggest >= 1e-3, "the cost's change is large enough for the first check to see it: " + String(biggest))

    print("\n[2] the reward's VJP under command zero")
    var h = 1e-6
    var worst_fd = 0.0
    var share = 0.0
    done = 0
    while done < 16:
        var s = _state(0.2, 2.0)
        var a = _action(0.8)
        if not _free_of_limits(s, a, 1e-3):
            continue
        done += 1
        var spec = stand.copy()
        var ap = _action(0.8)
        _ = _reward(tb, s, a, ap, spec, sc)
        var go = List[Float64](length=D.OBS, fill=0.0)
        var gs = List[Float64](length=D.S, fill=0.0)
        var ga = List[Float64](length=D.NDOF, fill=0.0)
        var gap = List[Float64](length=D.NDOF, fill=0.0)
        sm_prompt_reward_vjp_lane[F64, R](
            tb.tree_ptr(), tb.head_ptr(), _p(s), _p(a), _p(ap), _p(spec), 1.0, 0.0, _p(go), _p(sc), _p(gs), _p(ga), _p(gap),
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
        var fd = (_reward(tb, sp, apl, appl, spec, sc) - _reward(tb, sm, ami, apmi, spec, sc)) / (2 * h)
        worst_fd = max(worst_fd, abs(fd - an) / max(abs(fd), 1e-3))
        # the cost's own share, by its VJP
        var cs = List[Float64](length=D.S, fill=0.0)
        var ca = List[Float64](length=D.NDOF, fill=0.0)
        sm_torque_cost_vjp_lane[F64, R](_p(s), _p(a), 1.0, _p(cs), _p(ca))
        var cd = 0.0
        for i in range(D.S):
            cd += cs[i] * ds[i]
        for j in range(D.NDOF):
            cd += ca[j] * da[j]
        share = max(share, abs(SM_P_DT * SM_P_W_STAND_TORQUE * cd) / max(abs(fd), 1e-3))
    t.truth(worst_fd <= 2e-6, "∂reward / ∂(s, a, a_prev), 16 lanes: max rel err " + String(worst_fd))
    t.truth(share >= 1e-2, "the stand cost's share of a directional derivative reaches " + String(share) + ": the check above sees it")

    print("\n[3] the joystick family")
    comptime K = SMBankScale[R]
    comptime NP = 16
    comptime N = 40000
    var pool = List[Scalar[DT]](length=NP * SMSpec.ATOMS, fill=0)
    for i in range(NP * SMSpec.ATOMS):
        pool[i] = Scalar[DT](random_float64(-0.3, 0.3))
    var spec = List[Scalar[DT]](length=SMSpec.SIZE, fill=0)
    var sp = spec.unsafe_ptr().as_unsafe_any_origin()
    var vel_alone = 0
    var vel_parts = 0
    var zero = 0
    var pure_back = 0
    var in_range = True
    var axis_wz_ok = True
    for _ in range(N):
        sm_draw_spec[R](sp, pool.unsafe_ptr().as_unsafe_any_origin(), NP)
        var on = 0
        for g in range(SMSpec.GROUPS):
            if spec[SMSpec.W + g] > 0:
                on += 1
        var has_vel = spec[SMSpec.W + SMSpec.G_VEL] > 0
        if not has_vel:
            continue
        vel_parts += 1
        if on == 2:
            vel_alone += 1
        var vx = Float64(spec[SMSpec.T + SMSpec.A_VX])
        var vy = Float64(spec[SMSpec.T + SMSpec.A_VY])
        var wz = Float64(spec[SMSpec.T + SMSpec.A_WZ])
        in_range = in_range and vx >= K.VX_LO - 1e-6 and vx <= K.VX_HI + 1e-6 and abs(vy) <= K.VY + 1e-6 and abs(wz) <= K.WZ + 1e-6
        if vx == 0 and vy == 0 and wz == 0:
            zero += 1
        if vx < 0 and vy == 0 and wz == 0:
            pure_back += 1
        if vx == 0 and vy == 0 and wz != 0:
            axis_wz_ok = axis_wz_ok and abs(wz) <= SM_B_JOY_WZ + 1e-6
    var f_alone = Float64(vel_alone) / Float64(N)
    var f_zero = Float64(zero) / Float64(vel_parts)
    var p_back = 0.45 * 0.30 * (-K.VX_LO) / (K.VX_HI - K.VX_LO)
    var f_back = Float64(pure_back) / Float64(vel_parts)
    # velocity parts: 60 % alone, and compounds 20 % × (40 % + 30 %) of the draws
    var p_parts = 0.6 + 0.2 * 0.7
    var f_parts = Float64(vel_parts) / Float64(N)
    t.truth(abs(f_alone - 0.6) <= 0.012, "velocity alone: " + String(f_alone) + " of the draws (0.60)")
    t.truth(abs(f_parts - p_parts) <= 0.011, "a velocity part: " + String(f_parts) + " of the draws (" + String(p_parts) + ")")
    t.truth(abs(f_zero - 0.15) <= 0.01, "command zero: " + String(f_zero) + " of the velocity parts (0.15)")
    t.truth(abs(f_back - p_back) <= 0.0065, "a pure backward command: " + String(f_back) + " of the velocity parts (" + String(p_back) + ")")
    t.truth(in_range, "every target within the family's ranges")
    t.truth(axis_wz_ok, "a yaw rate alone within " + String(SM_B_JOY_WZ) + " rad/s")

    print("\n[4] the velocity kernel's width")
    var want_iw = SM_P_IW_V / (R.PROMPT_SPEED * R.PROMPT_SPEED) * Float64(SM_P_IW_V_PCT) / 100.0
    var vs = _velocity_spec(0.3, 0.0, 0.0)
    t.truth(abs(SMPromptScale[R].IW_V - want_iw) <= 1e-12 * want_iw and abs(vs[SMSpec.IW + SMSpec.A_VX] - want_iw) <= 1e-12 * want_iw,
            "IW_V = " + String(SMPromptScale[R].IW_V) + " = Table A.6's / speed² × " + String(SM_P_IW_V_PCT) + " %, and the spec carries it")

    print("\n===", t.checks - t.fails, "/", t.checks, "passed ===")
    if t.fails > 0:
        raise Error(String(t.fails) + " checks failed")
