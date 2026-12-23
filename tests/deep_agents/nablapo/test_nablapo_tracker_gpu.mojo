"""Gate: the tracker's learner (`NablaPOTracker`, `NablaPOConfig.for_tracking`)
on the box env, a few worlds and four updates.

    pixi run -e apple mojo build -D WARP_ON_METAL=1 -I . \\
        tests/deep_agents/nablapo/test_nablapo_tracker_gpu.mojo -o /tmp/tr
    /tmp/tr <clip>          # the unpacked clip (noeira/envs/g1_hoi/clip.mojo)

What the schedules are is `test_nablapo_schedules.mojo`'s, Muon's step
`tests/nn/test_muon.mojo`'s, the learner's update `test_nablapo_gpu.mojo`'s.
Here: that the agent is BUILT of them, and that one update USES them.

  networks   the policy's first answer is no action and the critic's last layer
             is zero; the first matrix of each stack has twice the variance of
             the others, none has a weight past the cut, and the layers'
             normalisations start as the identity.
  Muon       the six hidden matrices of the policy, and no other, are left
             alone by Adam (its moments of them stay zero) and move. The
             largest singular value of the move of one is that of a Muon step
             at the BOOSTED rate and the tracker's size (0.1), between 0.6
             and 1.21 of rate x size x sqrt(512): Newton-Schulz leaves the
             singular values around 1, and its polynomial is never above
             1.2025. The rate as built would give a third of it, torch's size
             (0.2) twice. (With the last layer at zero the hidden matrices
             have no gradient at the first step of a fit: the update here has
             two.)
  restarts   after an update the env's levels are what the window's returns
             make them, as parts of `cfg.most_return`; after the next, what
             that makes of the first's. The shares of the restarts are the
             original's rule of them (`samplers/reset.py`, written again here
             in float64), and 1,024 restarts, of this env and of one that
             follows it, land where the shares say: a stretch with one start
             frame gets a tenth of them at least, where frames as likely as
             each other would give it a fiftieth.

  the critic its fit here is ONE Adam step (one epoch, one batch), from a last
             matrix at zero: Adam's first step moves every weight by the rate,
             so the last matrix is at `critic_last` (2) times the rate, the
             last bias at once the rate, and nothing before them has moved.
             From zero a step twice as long is also twice where it ends: so
             the two kernels are given a step that begins elsewhere (from 3
             to 4, and from -1 to 1: 5 and 3).
  Nesterov   the flag is the policy's Adam's (and Muon's `debias` Muon's):
             what they do is `tests/nn/test_optax_steps.mojo`'s. And a second
             agent, with one step a fit: the decoder's last matrix, from zero,
             is at (1 + 2 b1) / (1 + b1) = 1.4737 times the rate, which is
             Nesterov's first step and not Adam's (1).
  captured   the third update is captured and the fourth is its replay (on
             NVIDIA; elsewhere they are run as the others). The levels and the
             shares are held against the host after each. The fourth has a
             third of the rate (the boost is taken away before it): the move
             of a Muon matrix in it, two steps, cannot be above 2 x 1.2025 of
             a step at that rate, and at the rate the graph was captured with
             it would be three times what it is.

On Metal Muon's step is the host's; on NVIDIA it is the device's, with the rate
read there.
"""

from std.math import exp, sqrt
from std.random import seed
from std.sys import argv

from max.gpu.host import DeviceContext

from noeira.cuda.graph import CUDAGraph
from noeira.deep_agents.nablapo import NablaPOConfig, NablaPOTracker
from noeira.deep_agents.nablapo.kernels import F, keep_k, stretch_k
from noeira.deep_agents.training.diff_env import P
from noeira.envs.g1_hoi.clip import load_hoi_clip
from noeira.envs.g1_hoi.env import G1HoiEnv, HOI_INFO, I_FRAME
from noeira.envs.g1_hoi.task import HOI_ACTOR, HOI_GOAL, hoi_max_reward
from noeira.nn.constants import DT
from noeira.nn.core.param import ParamVisitor
from noeira.nn.core.tensor import Tensor

comptime N = 16
comptime H = 4
comptime BATCH = 32
comptime Env = G1HoiEnv[N, H, 500]
comptime Follower = G1HoiEnv[32, 1, 500]
comptime TOLD = HOI_ACTOR + HOI_GOAL
comptime BIN = 50  # frames in a second of the clip


struct Look(ParamVisitor):
    """Every param by name: its values, and Adam's moments of it."""

    var names: List[String]
    var vals: List[List[Float64]]
    var moments: List[Float64]  # the largest of |m| and |v|

    def __init__(out self):
        self.names = List[String]()
        self.vals = List[List[Float64]]()
        self.moments = List[Float64]()

    def visit[target: StaticString, N: Int](
        mut self, name: String, mut param: Tensor, mut grad: Tensor,
        mut m: Tensor, mut v: Tensor, apply_decay: Bool,
        ctx: Optional[DeviceContext[]],
    ) raises:
        param.download(ctx.value())
        var l = List[Float64](capacity=N)
        for i in range(N):
            l.append(Float64(param.data[i]))
        var most = 0.0
        if m.dev and v.dev:
            m.download(ctx.value())
            v.download(ctx.value())
            for i in range(N):
                most = max(most, abs(Float64(m.data[i])))
                most = max(most, abs(Float64(v.data[i])))
        self.names.append(name.copy())
        self.vals.append(l^)
        self.moments.append(most)

    def at(self, name: String) raises -> Int:
        for i in range(len(self.names)):
            if self.names[i] == name:
                return i
        raise Error("no param named " + name)


def variance(x: List[Float64]) -> Float64:
    var s = 0.0
    for i in range(len(x)):
        s += x[i] * x[i]
    return s / Float64(len(x))


def largest(x: List[Float64]) -> Float64:
    var m = 0.0
    for i in range(len(x)):
        m = max(m, abs(x[i]))
    return m


def top_singular(d: List[Float64], rows: Int, cols: Int) -> Float64:
    """Of `d` [rows, cols], by the power method on dᵀd."""
    var v = List[Float64](length=cols, fill=0)
    for j in range(cols):
        v[j] = 1.0 + 0.37 * Float64((j * 7919) % 13)
    var size = 0.0
    for _ in range(60):
        var u = List[Float64](length=rows, fill=0)
        for i in range(rows):
            var s = 0.0
            for j in range(cols):
                s += d[i * cols + j] * v[j]
            u[i] = s
        var w = List[Float64](length=cols, fill=0)
        for i in range(rows):
            for j in range(cols):
                w[j] += d[i * cols + j] * u[i]
        var norm_v = 0.0
        var norm_w = 0.0
        for j in range(cols):
            norm_v += v[j] * v[j]
            norm_w += w[j] * w[j]
        if norm_w == 0:
            return 0
        size = sqrt(sqrt(norm_w / norm_v))  # |dᵀd v| / |v|: a singular value squared
        for j in range(cols):
            v[j] = w[j] / sqrt(norm_w)
    return size


def shares(
    level: List[Float64], mut past: List[Float64], held: List[Int],
    start: List[Bool],
) -> List[Float64]:
    """The original's rule (`BinResetSampler.probs`, `update`): half of the
    restarts over the stretches evenly, four tenths by the softmax of -25 times
    the level, a tenth by `past`, which moves by 0.005 towards that softmax;
    within a stretch, evenly over its start frames. Returns the share of the
    restarts at each frame or before it."""
    var nb = len(held)
    var used = 0
    var least = 1e30
    for b in range(nb):
        if held[b] > 0:
            used += 1
            least = min(least, level[b])
    var soft = List[Float64](length=nb, fill=0)
    var whole = 0.0
    for b in range(nb):
        if held[b] > 0:
            soft[b] = exp(-25.0 * (level[b] - least))
            whole += soft[b]
    var all_past = 0.0
    for b in range(nb):
        soft[b] /= whole
        past[b] = 0.995 * past[b] + 0.005 * soft[b]
        all_past += past[b]
    var cdf = List[Float64](capacity=len(start))
    var up = 0.0
    for f in range(len(start)):
        var b = f // BIN
        if start[f]:
            up += (
                0.5 / Float64(used) + 0.4 * soft[b] + 0.1 * past[b] / all_past
            ) / Float64(held[b])
        cdf.append(up)
    return cdf^


def main() raises:
    var args = argv()
    if len(args) < 2:
        raise Error("the folder of the unpacked clip, please")
    var clip = load_hoi_clip(String(args[1]))
    seed(3)
    var fails = 0
    with DeviceContext() as ctx:
        var cfg = NablaPOConfig.for_tracking(
            N * H * 1000, hoi_max_reward(), seed=3
        )
        cfg.warmup = 0
        cfg.regressions = 2
        cfg.epochs = 1  # with one batch (below): the critic's fit is one step
        var scale = 1 / cfg.most_return
        var rate = cfg.lr_actor * cfg.policy_rate(0, 1000)
        var built = cfg.lr_actor
        var rate_critic = cfg.lr_critic * cfg.critic_rate(0, 1000)
        var longer = cfg.critic_last
        var agent = NablaPOTracker[Env, TOLD, BATCH, 1](ctx, cfg^)
        var env = Env(ctx, clip)
        # stretches with 40, 2, 11 and 1 start frames
        var frames = List[Int]()
        for f in range(40):
            frames.append(f)
        frames.append(100)
        frames.append(101)
        for f in range(300, 311):
            frames.append(f)
        frames.append(470)
        env.start_at(frames)
        env.weigh_starts()
        var nb = (clip.frames + BIN - 1) // BIN
        var held = List[Int](length=nb, fill=0)
        var start = List[Bool](length=clip.frames, fill=False)
        for i in range(len(frames)):
            held[frames[i] // BIN] += 1
            start[frames[i]] = True

        # ── the networks as built ──────────────────────────────────────────
        var before = Look()
        agent.trainer.actor.for_each_param["gpu"](before, Optional(ctx))
        var critic = Look()
        agent.trainer.critic.for_each_param["gpu"](critic, Optional(ctx))
        var history = Env.OBS_DIM - TOLD
        var ins = [TOLD, 2048, 1024, 512, 256, 32 + history, 2048, 1024, 512, 256]
        var names = [
            String("0.0.1.0.weight"), String("0.0.1.2.weight"),
            String("0.0.1.4.weight"), String("0.0.1.6.weight"),
            String("0.0.1.8.weight"), String("1.0.weight"),
            String("1.2.weight"), String("1.4.weight"), String("1.6.weight"),
            String("1.8.weight"),
        ]
        var spread = 0.0
        var past_cut = 0.0
        for i in range(9):  # the tenth, the decoder's last, is zero: below
            var k = before.at(names[i])
            var first = i == 0 or i == 5
            var want = (2.0 if first else 1.0) / Float64(ins[i])
            spread = max(spread, abs(variance(before.vals[k]) / want - 1))
            past_cut = max(
                past_cut, largest(before.vals[k]) / (2 * 1.1368 * sqrt(want))
            )
        var last = largest(before.vals[before.at(names[9])])
        var last_critic = largest(critic.vals[critic.at(String("4.weight"))])
        var first_critic = (
            variance(critic.vals[critic.at(String("0.weight"))])
            * Float64(Env.CRITIC_DIM) / 2
        )
        var gains = 0.0
        var norms = 0
        for i in range(len(before.names)):
            if before.names[i].endswith(".gamma"):
                norms += 1
                for k in range(len(before.vals[i])):
                    gains = max(gains, abs(before.vals[i][k] - 1))
            if before.names[i].endswith(".beta"):
                gains = max(gains, largest(before.vals[i]))

        agent.trainer.start(env)
        var obs = List[Scalar[DT]](capacity=Env.OBS_DIM)
        for i in range(Env.OBS_DIM):
            obs.append(Scalar[DT](0.3 * Float64((i * 31) % 17) - 2.0))
        var answer = List[Scalar[DT]](length=Env.ACT_DIM, fill=1)
        agent.select_greedy_action(obs, answer)
        var loud = 0.0
        for j in range(Env.ACT_DIM):
            loud = max(loud, abs(Float64(answer[j])))
        var ok = (
            loud == 0 and last == 0 and last_critic == 0 and spread < 0.05
            and past_cut <= 1.0 + 1e-6 and past_cut > 0.9 and gains == 0
            and norms == 8 and abs(first_critic - 1) < 0.05
        )
        if not ok:
            fails += 1
        print(
            "PASS" if ok else "FAIL", "the networks as built | first answer",
            loud, "| last layers", last, last_critic, "| variances off by",
            spread, "| the largest weight, of the cut", past_cut,
            "| normalisations", norms, "off the identity by", gains,
            "| the critic's first, of 2 / fan_in", first_critic,
        )

        # ── one update ─────────────────────────────────────────────────────
        var graph: Optional[CUDAGraph] = None
        agent.trainer.update[False](env, graph)
        ctx.synchronize()
        var after = Look()
        agent.trainer.actor.for_each_param["gpu"](after, Optional(ctx))
        var critic_after = Look()
        agent.trainer.critic.for_each_param["gpu"](critic_after, Optional(ctx))
        var muons = 0
        var adams = 0
        var still = 0
        for i in range(len(after.names)):
            var mine = False
            for h in [1, 2, 3, 6, 7, 8]:
                if after.names[i] == names[h]:
                    mine = True
            var moved = False
            for k in range(len(after.vals[i])):
                if after.vals[i][k] != before.vals[i][k]:
                    moved = True
                    break
            if not moved:
                still += 1
            elif after.moments[i] == 0:
                muons += 1 if mine else 100  # left alone by Adam: Muon's only
            else:
                adams += 100 if mine else 1
        var k6 = after.at(names[8])
        var d = List[Float64](capacity=512 * 256)
        for k in range(512 * 256):
            d.append(after.vals[k6][k] - before.vals[k6][k])
        var top = top_singular(d, 512, 256) / (rate * 0.1 * sqrt(512.0))
        ok = (
            muons == 6 and adams == len(after.names) - 6 and still == 0
            and top > 0.6 and top < 1.21 and agent.trainer.muon.steps == 2
            and abs(rate / built - 3) < 1e-9
        )
        if not ok:
            fails += 1
        print(
            "PASS" if ok else "FAIL", "Muon's matrices | moved without Adam",
            muons, "of 6 | moved by Adam", adams, "of", len(after.names) - 6,
            "| not moved", still, "| the largest singular value of a move,",
            "of a Muon step's at the boosted rate:", top, "| rate", rate,
            "built", built, "| Muon steps", agent.trainer.muon.steps,
        )

        # ── the critic's last matrix ───────────────────────────────────────
        var at_rate = 0
        var beyond = 0.0
        var kl = critic_after.at(String("4.weight"))
        for i in range(len(critic_after.vals[kl])):
            var part = abs(critic_after.vals[kl][i]) / (longer * rate_critic)
            beyond = max(beyond, part)
            if part > 0.99:
                at_rate += 1
        var bias = 0.0
        var others = 0.0
        for i in range(len(critic_after.names)):
            if critic_after.names[i] == "4.bias":
                bias = abs(critic_after.vals[i][0]) / rate_critic
            elif i != kl:
                for k in range(len(critic_after.vals[i])):
                    others = max(
                        others, abs(critic_after.vals[i][k] - critic.vals[i][k])
                    )
        var w = Tensor.alloc(2)
        var was = Tensor.alloc_gpu(ctx, 2)
        w.data[0] = 3
        w.data[1] = -1
        w.upload_resident(ctx)
        ctx.enqueue_function[keep_k](
            rebind[P](w.dev.value().unsafe_ptr()),
            rebind[P](was.dev.value().unsafe_ptr()), Int64(2),
            grid_dim=1, block_dim=32,
        )
        w.data[0] = 4
        w.data[1] = 1
        w.upload_resident(ctx)
        ctx.enqueue_function[stretch_k](
            rebind[P](w.dev.value().unsafe_ptr()),
            rebind[P](was.dev.value().unsafe_ptr()), Int64(2), F(2),
            grid_dim=1, block_dim=32,
        )
        w.download(ctx)
        ok = (
            longer == 2 and at_rate >= 120 and beyond < 1.0001
            and abs(bias - 1) < 0.01 and others == 0
            and len(critic_after.vals[kl]) == 128
            and w.data[0] == 5 and w.data[1] == 3
        )
        if not ok:
            fails += 1
        print(
            "PASS" if ok else "FAIL", "the critic's last matrix after one",
            "step | weights at", longer, "times the rate:", at_rate, "of 128",
            "| the furthest, of that:", beyond, "| the last bias, of the rate:",
            bias, "| the rest moved by", others, "| steps from 3 to 4 and",
            "from -1 to 1, twice as long:", w.data[0], w.data[1],
        )

        # ── the restarts follow the returns ────────────────────────────────
        var level = List[Float64](length=nb, fill=1)
        var past = List[Float64](length=nb, fill=0)
        for b in range(nb):
            if held[b] > 0:
                past[b] = 0.25
        var worst_level = 0.0
        var worst_share = 0.0
        var visited = 0
        var away = 0.0
        var top_slow = 0.0
        for round in range(4):
            var was = List[Float64]()
            if round == 3:
                agent.trainer.cfg.boost = 1  # this update's rate is `built`
                var now = Look()
                agent.trainer.actor.for_each_param["gpu"](now, Optional(ctx))
                was = now.vals[now.at(names[8])].copy()
            if round == 1:
                agent.trainer.update[False](env, graph)
            elif round >= 2:
                agent.trainer.update[True](env, graph)
            ctx.synchronize()
            if round == 3:
                var now = Look()
                agent.trainer.actor.for_each_param["gpu"](now, Optional(ctx))
                var k = now.at(names[8])
                var moved = List[Float64](capacity=512 * 256)
                for i in range(512 * 256):
                    moved.append(now.vals[k][i] - was[i])
                top_slow = top_singular(moved, 512, 256) / (
                    built * 0.1 * sqrt(512.0)
                )
            agent.trainer.td.download(ctx)
            env.infos.download(ctx)
            var sums = List[Float64](length=nb, fill=0)
            var count = List[Float64](length=nb, fill=0)
            for r in range(N * H):
                var b = Int(env.infos.data[r * HOI_INFO + I_FRAME]) // BIN
                sums[b] += Float64(agent.trainer.td.data[r])
                count[b] += 1
            visited = 0
            for b in range(nb):
                if count[b] > 0:
                    visited += 1
                    level[b] = 0.9 * level[b] + 0.1 * scale * sums[b] / count[b]
                    away = max(away, abs(level[b] - 1))
            var want = shares(level, past, held, start)
            env.level.download(ctx)
            env.chance.download(ctx)
            for b in range(nb):
                worst_level = max(
                    worst_level, abs(Float64(env.level.data[b]) - level[b])
                )
            for f in range(clip.frames):
                worst_share = max(
                    worst_share, abs(Float64(env.chance.data[f]) - want[f])
                )
        var shares_now = List[Float64](capacity=clip.frames)
        for f in range(clip.frames):
            shares_now.append(Float64(env.chance.data[f]))
        ok = (
            worst_level < 2e-6 and worst_share < 5e-6 and visited >= 2
            and away > 1e-3
        )
        if not ok:
            fails += 1
        print(
            "PASS" if ok else "FAIL", "the levels and the shares after each",
            "of four updates | levels off by", worst_level, "| shares off by",
            worst_share, "| stretches seen", visited,
            "| the furthest level from where it began", away,
        )
        ok = top_slow > 0.6 and top_slow <= 2.41
        if not ok:
            fails += 1
        print(
            "PASS" if ok else "FAIL", "an update after the capture, at a",
            "third of the rate | the largest singular value of a Muon",
            "matrix's move, of a step's at that rate:", top_slow,
        )

        # ── and the restarts land where the shares say ─────────────────────
        var other = Follower(ctx, clip)
        other.start_at(frames)
        other.follow_starts(env.start_chances())
        var ones = Tensor.alloc_gpu(ctx, 32)
        ones.dev.value().enqueue_fill(1)
        var tick = agent.trainer.tick_ptr()
        var into = rebind[P](ones.dev.value().unsafe_ptr())
        for who in range(2):
            var landed = List[Int](length=nb, fill=0)
            var astray = 0
            var total = 0
            for k in range(64 if who == 0 else 32):
                var got = List[Int]()
                if who == 0:
                    env.restart(into, tick, 77, 100000 * (k + 1))
                    env.info.download(ctx)
                    for w in range(N):
                        got.append(Int(env.info.data[w * HOI_INFO + I_FRAME]))
                else:
                    other.restart(into, tick, 78, 100000 * (k + 1))
                    other.info.download(ctx)
                    for w in range(32):
                        got.append(Int(other.info.data[w * HOI_INFO + I_FRAME]))
                for i in range(len(got)):
                    if not start[got[i]]:
                        astray += 1
                    landed[got[i] // BIN] += 1
                    total += 1
            var far = 0.0
            var lone = 0.0
            for b in range(nb):
                var hi = shares_now[min((b + 1) * BIN, clip.frames) - 1]
                var lo = shares_now[b * BIN - 1] if b > 0 else 0.0
                var p = hi - lo
                var sd = sqrt(max(p * (1 - p), 1e-12) / Float64(total))
                far = max(far, abs(Float64(landed[b]) / Float64(total) - p) / sd)
                if held[b] == 1:
                    lone = Float64(landed[b]) / Float64(total)
            ok = astray == 0 and far < 4.5 and lone > 0.1 and total == 1024
            if not ok:
                fails += 1
            print(
                "PASS" if ok else "FAIL",
                "restarts of the env" if who == 0 else "restarts of its follower",
                "|", total, "| at a frame that is no start", astray,
                "| the furthest stretch from its share, in deviations", far,
                "| the stretch with one start frame got", lone,
            )
        # ── Nesterov's momentum in the policy's Adam ───────────────────────
        var cfg2 = NablaPOConfig.for_tracking(
            N * H * 1000, hoi_max_reward(), seed=4
        )
        cfg2.warmup = 0
        cfg2.regressions = 1
        cfg2.epochs = 1
        var first = cfg2.lr_actor * cfg2.policy_rate(0, 1000)
        var b1 = 0.9
        var second = NablaPOTracker[Env, TOLD, BATCH, 1](ctx, cfg2^)
        second.trainer.start(env)
        var graph2: Optional[CUDAGraph] = None
        second.trainer.update[False](env, graph2)
        ctx.synchronize()
        var once = Look()
        second.trainer.actor.for_each_param["gpu"](once, Optional(ctx))
        var ko = once.at(names[9])
        var most = 0.0
        var there = 0
        for i in range(len(once.vals[ko])):
            var part = abs(once.vals[ko][i]) / first
            most = max(most, part)
            if part > 0.99 * (1 + 2 * b1) / (1 + b1):
                there += 1
        ok = (
            agent.trainer.actor_opt.nesterov and agent.trainer.muon.debias
            and not agent.trainer.critic_opt.nesterov
            and most < 1.0001 * (1 + 2 * b1) / (1 + b1)
            and there * 2 >= len(once.vals[ko])  # a small gradient is short of it (eps)
        )
        if not ok:
            fails += 1
        print(
            "PASS" if ok else "FAIL", "Nesterov in the policy's Adam | the",
            "flags", agent.trainer.actor_opt.nesterov, agent.trainer.muon.debias,
            agent.trainer.critic_opt.nesterov, "| the decoder's last matrix",
            "after one step: the furthest weight at", most, "times the rate",
            "(1.4737), and", there, "of", len(once.vals[ko]), "there",
        )
    if fails > 0:
        raise Error(String(fails) + " failures")
    print("ALL PASS")
