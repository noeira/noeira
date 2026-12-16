"""SuperMimic's per-lane clip of the action gradient (`action_clip.mojo`).

    pixi run mojo run -I . tests/deep_agents/supermimic/test_supermimic_act_clip.mojo
    pixi run mojo build -I . -D CLIP_GPU=1 tests/deep_agents/supermimic/test_supermimic_act_clip.mojo -o t && pixi run ./t

WHAT EACH SECTION CAN CATCH
===========================
[1] the clip of five rows with norms 3, 1, 0, 100, 2: the median is over the
    four that carry a gradient (2.5, not 2), only the row above 3 x 2.5 moves,
    the others keep their bits; the counts.
[2] where it sits in the reverse scan: for ONE lane over ONE step the median
    is the lane's own norm, so K = 0.5 halves the policy's whole gradient and
    K = 2 leaves it.
[3] in an 8-lane, 4-step rollout: a huge K gives the unclipped gradient bit
    for bit (the gate the training arm rests on); K = 1 clips some lanes,
    changes the gradient, and never J.
[4] with -D CLIP_GPU=1: the device clips 2,048 random rows as the host does.
"""

from std.math import abs, sqrt
from std.random import random_float64
from std.sys import get_defined_int

from max.gpu.host import DeviceContext

from noeira.deep_agents.supermimic.action_clip import SMClipStats, sm_clip_rows
from noeira.deep_agents.supermimic.agent import SuperMimicAgent, sm_agent
from noeira.deep_agents.supermimic.config import SMConfig
from noeira.deep_agents.supermimic.imagination import SMImagBatch, sm_imagine_v
from noeira.deep_agents.supermimic.lanes import tp
from noeira.deep_agents.supermimic.params import sm_snapshot
from noeira.deep_agents.supermimic.prompt_eval import sm_stand_library
from noeira.deep_agents.supermimic.robot import G1MjlabRobot, SMDims
from noeira.nn.constants import DT
from noeira.nn.core.tensor import TensorImpl


comptime R = G1MjlabRobot
comptime D = SMDims[R]
comptime H = 4
comptime C = SMConfig["cpu", R, 32, 16, 32, 32, 32, 32, 32, 32, 32, 32, 32, 16, 8, 8, 8, H]
comptime GPU = get_defined_int["CLIP_GPU", 0]() != 0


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


def _grads[N: Int](mut agent: SuperMimicAgent[C], mut ib: SMImagBatch[R], k: Float64, mut st: SMClipStats, mut j: Float64) raises -> List[List[Scalar[DT]]]:
    agent.trainer.pol.zero_grad["cpu"](None)
    var o = sm_imagine_v[C, N, "cpu"](
        agent.trainer.wm, agent.trainer.pol, agent.trainer.critic, agent.trainer.fnet, False, agent.trainer.tables, ib, 0.98, True, act_clip=k,
    )
    st = o.clip.copy()
    j = o.j
    return sm_snapshot["cpu"](agent.trainer.pol, None, True)


def _diff(a: List[List[Scalar[DT]]], b: List[List[Scalar[DT]]], kb: Float64) -> Float64:
    """max |a − kb·b|."""
    var m = 0.0
    for i in range(len(a)):
        for j in range(len(a[i])):
            m = max(m, abs(Float64(a[i][j]) - kb * Float64(b[i][j])))
    return m


def _largest(a: List[List[Scalar[DT]]]) -> Float64:
    var m = 0.0
    for i in range(len(a)):
        for j in range(len(a[i])):
            m = max(m, abs(Float64(a[i][j])))
    return m


def main() raises:
    var t = Tally()

    print("\n[1] five rows")
    var g = TensorImpl[DT].alloc(15)
    var norms: List[Float64] = [3.0, 1.0, 0.0, 100.0, 2.0]
    for b in range(5):                       # the direction (2, -2, 1) / 3
        g.data[3 * b] = Scalar[DT](norms[b] * 2.0 / 3.0)
        g.data[3 * b + 1] = Scalar[DT](-norms[b] * 2.0 / 3.0)
        g.data[3 * b + 2] = Scalar[DT](norms[b] / 3.0)
    var before = g.data.copy()
    var nrm = TensorImpl[DT].alloc(5)
    var scl = TensorImpl[DT].alloc(5)
    var st = SMClipStats(0, 0, 0.0, 0.0)
    sm_clip_rows["cpu", 3](None, 5, 3.0, tp["cpu"](g), nrm, scl, st)
    var kept = True
    for i in range(15):
        if i // 3 != 3:
            kept = kept and g.data[i] == before[i]
    t.truth(kept, "the rows under 3 x the median keep their bits")
    t.truth(abs(Float64(g.data[9]) - 5.0) < 1e-5 and abs(Float64(g.data[10]) + 5.0) < 1e-5 and abs(Float64(g.data[11]) - 2.5) < 1e-5, "the row of norm 100 has norm 3 x 2.5, same direction")
    t.truth(st.rows == 4 and st.clipped == 1 and abs(st.cut_share() - 92.5 / 106.0) < 1e-6, "1 of 4 rows clipped, 92.5 of 106 cut")

    # a few updates first: the world model's last layer starts at zero, and no action has a gradient until it moves
    var sim0 = R.SIM.create()
    var agent = sm_agent[C](sm_stand_library[R](2, 200, 0.05, sim0.qpos(2)), 2000, False, 0, utd=1.0, warmup=14)
    agent.train(24, 0)
    var ib = agent.start_batch()
    var j = 0.0

    print("\n[2] one lane, one step")
    var one = SMImagBatch[R](1, 1)
    for i in range(D.S):
        one.state.data[i] = ib.state.data[i]
    for i in range(R.NDOF):
        one.prev_action.data[i] = ib.prev_action.data[i]
    for i in range(D.X):
        one.xi.data[i] = ib.xi.data[i]
    for h in range(D.HIST):
        for i in range(D.OBS):
            one.hist0.data[h * D.OBS + i] = ib.hist0.data[h * 8 * D.OBS + i]
    for h in range(2):
        for i in range(D.GOAL):
            one.goals.data[h * D.GOAL + i] = ib.goals.data[h * 8 * D.GOAL + i]
        for i in range(D.REF):
            one.refs.data[h * D.REF + i] = ib.refs.data[h * 8 * D.REF + i]
    var off1 = _grads[1](agent, one, 0.0, st, j)
    t.truth(_largest(off1) > 0.0 and st.rows == 0, "unclipped, the gradient is not zero (largest " + String(_largest(off1)) + ")")
    var half = _grads[1](agent, one, 0.5, st, j)
    t.truth(st.clipped == 1 and _diff(half, off1, 0.5) <= 1e-5 * _largest(off1), "K = 0.5 halves it (worst " + String(_diff(half, off1, 0.5)) + ")")
    var two = _grads[1](agent, one, 2.0, st, j)
    t.truth(st.clipped == 0 and _diff(two, off1, 1.0) == 0.0, "K = 2 leaves it")

    print("\n[3] eight lanes, four steps")
    var j_off = 0.0
    var off = _grads[8](agent, ib, 0.0, st, j_off)
    var huge = _grads[8](agent, ib, 1e30, st, j)
    t.truth(st.rows == 8 * H and st.clipped == 0 and _diff(huge, off, 1.0) == 0.0 and j == j_off, "a huge K: every row counted, the same gradient bit for bit")
    var tight = _grads[8](agent, ib, 1.0, st, j)
    t.truth(st.clipped > 0 and st.clipped < st.rows, "K = 1 clips " + String(st.clipped) + " of " + String(st.rows) + " rows")
    t.truth(_diff(tight, off, 1.0) > 1e-3 * _largest(off), "and changes the gradient (by up to " + String(_diff(tight, off, 1.0)) + " of " + String(_largest(off)) + ")")
    t.truth(j == j_off, "not J")

    comptime if GPU:
        print("\n[4] the device")
        var ctx = DeviceContext()
        comptime NB = 2048
        var gh = TensorImpl[DT].alloc(NB * 29)
        for b in range(NB):
            var size = 10.0 ** random_float64(-4.0, 2.0) if b % 7 != 0 else 0.0
            for i in range(29):
                gh.data[b * 29 + i] = Scalar[DT](size * random_float64(-1.0, 1.0))
        gh.upload_resident(ctx)              # the device's copy of the same rows
        var nh = TensorImpl[DT].alloc(NB)
        var sh = TensorImpl[DT].alloc(NB)
        var st_h = SMClipStats(0, 0, 0.0, 0.0)
        sm_clip_rows["cpu", 29](None, NB, 3.0, tp["cpu"](gh), nh, sh, st_h)
        var host = gh.data.copy()
        var nd = TensorImpl[DT].make["gpu"](NB, Optional(ctx))
        var sd = TensorImpl[DT].make["gpu"](NB, Optional(ctx))
        var st_d = SMClipStats(0, 0, 0.0, 0.0)
        sm_clip_rows["gpu", 29](Optional(ctx), NB, 3.0, tp["gpu"](gh), nd, sd, st_d)
        gh.download(ctx)
        var worst = 0.0
        for i in range(NB * 29):
            worst = max(worst, abs(Float64(gh.data[i]) - Float64(host[i])) / max(abs(Float64(host[i])), 1e-12))
        t.truth(st_h.clipped > 100 and st_d.clipped == st_h.clipped and st_d.rows == st_h.rows, "the same " + String(st_d.clipped) + " of " + String(st_d.rows) + " rows clipped")
        t.truth(worst <= 1e-5, "to the same values (worst relative " + String(worst) + ")")

    print("\n===", t.checks - t.fails, "/", t.checks, "passed ===")
    if t.fails > 0:
        raise Error("test_supermimic_act_clip: " + String(t.fails) + " failed")
