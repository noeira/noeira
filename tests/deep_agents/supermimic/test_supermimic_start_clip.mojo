"""SuperMimic's `--pi-clip-div` and `--start-room` (both off by default).

    pixi run mojo run -I . tests/deep_agents/supermimic/test_supermimic_start_clip.mojo
    pixi run mojo build -I . -D START_GPU=1 tests/deep_agents/supermimic/test_supermimic_start_clip.mojo -o t && pixi run ./t

WHAT EACH SECTION CAN CATCH
===========================
[1] the gradients the actor step leaves behind, against the raw gradient of
    the same rollout put through the two clips by hand (norm, then value):
    with the divisor at 1 nothing here reaches a limit; with the norm limit at
    half the raw norm every element moves.
[2] with -D START_GPU=1: the kernel that picks imagination starts, against a
    host loop, over clips of 5 to 400 frames: the first candidate with room
    is taken, the first candidate when none has room, -1 stays -1.
"""

from std.math import abs, sqrt
from std.random import random_float64, seed
from std.sys import get_defined_int

from max.gpu.host import DeviceContext

from noeira.deep_agents.supermimic.agent import SuperMimicAgent, sm_agent
from noeira.deep_agents.supermimic.agent_gpu import SM_START_TRIES, _k_roomy_starts
from noeira.deep_agents.supermimic.config import SMConfig
from noeira.deep_agents.supermimic.imagination import SMImagBatch, sm_imagine_v
from noeira.deep_agents.supermimic.params import sm_snapshot
from noeira.deep_agents.supermimic.prompt_eval import sm_stand_library
from noeira.deep_agents.supermimic.robot import G1MjlabRobot
from noeira.nn.constants import DT
from noeira.nn.core.ptr import mptr


comptime R = G1MjlabRobot
comptime C = SMConfig["cpu", R, 32, 16, 32, 32, 32, 32, 32, 32, 32, 32, 32, 16, 8, 8, 8, 4]
comptime GPU = get_defined_int["START_GPU", 0]() != 0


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


def _raw(mut agent: SuperMimicAgent[C], mut ib: SMImagBatch[R]) raises -> List[List[Scalar[DT]]]:
    agent.trainer.pol.zero_grad["cpu"](None)
    _ = sm_imagine_v[C, 8, "cpu"](
        agent.trainer.wm, agent.trainer.pol, agent.trainer.critic, agent.trainer.fnet, False, agent.trainer.tables, ib, 0.98, True,
    )
    return sm_snapshot["cpu"](agent.trainer.pol, None, True)


def _norm(a: List[List[Scalar[DT]]]) -> Float64:
    var s = 0.0
    for i in range(len(a)):
        for j in range(len(a[i])):
            s += Float64(a[i][j]) * Float64(a[i][j])
    return sqrt(s)


def _worst(step: List[List[Scalar[DT]]], raw: List[List[Scalar[DT]]], div: Float64, mut clamped: Int) -> Float64:
    """max |step − clips(raw)| over the raw gradient's largest element."""
    var k = min(1.0, (1.0 / div) / max(_norm(raw), 1e-6))     # `grad_clip.mojo`'s; torch's norm + 1e-6 is 0.7 % off at this fixture's norm of 1.5e-4
    var lim = 0.1 / div
    var m = 0.0
    var big = 0.0
    clamped = 0
    for i in range(len(raw)):
        for j in range(len(raw[i])):
            var g = Float64(raw[i][j]) * k
            if abs(g) > lim:
                clamped += 1
            m = max(m, abs(Float64(step[i][j]) - min(max(g, -lim), lim)))
            big = max(big, abs(Float64(raw[i][j])))
    return m / big


def _step(mut agent: SuperMimicAgent[C], mut ib: SMImagBatch[R], div: Float64) raises -> Float64:
    agent.trainer.actor_blk.clip_div = div
    var o = agent.trainer.actor_blk.step_v["cpu", 8](
        agent.trainer.wm, agent.trainer.pol, agent.trainer.critic, agent.trainer.fnet, False, 0.98, agent.trainer.tables, ib, False,
    )
    return o[1]


def main() raises:
    var t = Tally()
    seed(0)

    print("\n[1] the policy step's two clips")
    # a few updates first: the world model's last layer starts at zero, and no action has a gradient until it moves
    var sim0 = R.SIM.create()
    var agent = sm_agent[C](sm_stand_library[R](2, 200, 0.05, sim0.qpos(2)), 2000, False, 0, utd=1.0, warmup=14)
    t.truth(agent.trainer.actor_blk.clip_div == 1.0, "off by default")
    agent.train(24, 0)
    var ib = agent.start_batch()
    var nc = 0
    for half in range(2):
        var raw = _raw(agent, ib)
        var n = _norm(raw)
        var div = 1.0 if half == 0 else 2.0 / n
        var gn = _step(agent, ib, div)
        var got = sm_snapshot["cpu"](agent.trainer.pol, None, True)
        var w = _worst(got, raw, div, nc)
        t.truth(n > 0.0 and abs(gn - n) <= 1e-4 * n, "divisor " + String(div) + ": the norm reported is the unclipped one (" + String(gn) + ")")
        t.truth(w <= 1e-4, "the gradients left are the raw ones through both clips (worst " + String(w) + ", " + String(nc) + " elements at the value limit)")
        if half == 0:
            t.truth(n < 1.0 and abs(_norm(got) - n) <= 1e-4 * n, "and nothing was clipped")
        else:
            t.truth(_norm(got) <= 0.5001 * n and _norm(got) > 0.0, "and the norm is at most half (" + String(_norm(got) / n) + " of it)")

    comptime if GPU:
        print("\n[2] the starts")
        var ctx = DeviceContext()
        comptime NB = 1000
        comptime ROWS = 5000
        comptime M = SM_START_TRIES * NB
        comptime ROOM = 32
        var lasts = List[Int32]()
        while len(lasts) < 20000:              # clips of 5 to 400 frames, half of them short
            var ln = 5 + Int(random_float64(0.0, 30.0 if len(lasts) % 2 == 0 else 395.0))
            var e = Int32(len(lasts) + ln - 1)
            for _ in range(ln):
                lasts.append(e)
        var hl = ctx.enqueue_create_host_buffer[DType.int32](len(lasts))
        for i in range(len(lasts)):
            hl[i] = lasts[i]
        var hf = ctx.enqueue_create_host_buffer[DType.int32](ROWS)
        for i in range(ROWS):
            hf[i] = Int32(Int(random_float64(0.0, Float64(len(lasts) - 1))))
        var hc = ctx.enqueue_create_host_buffer[DType.int32](M)
        for i in range(M):
            hc[i] = Int32(Int(random_float64(0.0, Float64(ROWS - 1))))
        # start 0: no candidate has room; start 1: nothing eligible
        hf[Int(hc[0])] = lasts[0]
        for k in range(SM_START_TRIES):
            hc[k * NB] = hc[0]
            hc[k * NB + 1] = -1
        var dl = ctx.enqueue_create_buffer[DType.int32](len(lasts))
        var df = ctx.enqueue_create_buffer[DType.int32](ROWS)
        var dc = ctx.enqueue_create_buffer[DType.int32](M)
        var di = ctx.enqueue_create_buffer[DType.int32](NB)
        ctx.enqueue_copy(dl, hl)
        ctx.enqueue_copy(df, hf)
        ctx.enqueue_copy(dc, hc)
        ctx.enqueue_function[_k_roomy_starts](
            Int64(NB), Int64(SM_START_TRIES), Int64(ROOM), mptr(dc.unsafe_ptr()), mptr(df.unsafe_ptr()), mptr(dl.unsafe_ptr()), mptr(di.unsafe_ptr()),
            grid_dim=(NB + 63) // 64, block_dim=64,
        )
        var hi = ctx.enqueue_create_host_buffer[DType.int32](NB)
        ctx.enqueue_copy(hi, di)
        ctx.synchronize()
        var same = True
        var moved = 0
        var none = 0
        var roomy = True
        for b in range(2, NB):
            var want = Int(hc[b])
            var found = False
            for k in range(SM_START_TRIES):
                var row = Int(hc[k * NB + b])
                var f = Int(hf[row])
                if f + ROOM <= Int(lasts[f]):
                    want = row
                    found = True
                    moved += 1 if k > 0 else 0
                    break
            none += 0 if found else 1
            same = same and Int(hi[b]) == want
            var g = Int(hf[Int(hi[b])])
            roomy = roomy and (not found or g + ROOM <= Int(lasts[g]))
        t.truth(same, "the host loop's pick for every start (" + String(moved) + " moved past their first candidate, " + String(none) + " without any)")
        t.truth(moved > 50 and roomy, "every start that can has " + String(ROOM) + " frames left")
        t.truth(hi[0] == hc[0], "no candidate with room: the first one")
        t.truth(hi[1] == -1, "nothing eligible stays -1")

    print("\n===", t.checks - t.fails, "/", t.checks, "passed ===")
    if t.fails > 0:
        raise Error("test_supermimic_start_clip: " + String(t.fails) + " failed")
