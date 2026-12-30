"""SuperMimic's failure-directed resets (`SMResetSampler.set_fail_reset`, the
trainer's `--fail-reset`).

    pixi run mojo run -I . tests/deep_agents/supermimic/test_supermimic_fail_reset.mojo

WHAT EACH SECTION CAN CATCH
===========================
A twin sampler without the option folds the same episodes throughout, so every
expected distribution is (1 − share) x the twin's + share x the failure part.

[1] the bin before: b − 1 inside a clip, b itself at a clip's start (never the
    previous clip's last bin).
[2] on, with nothing failed yet: the twin's distribution, bit for bit.
[3] one fall in bin 3: its rate is 0.1 and 30 % of the mass sits on bin 2.
[4] three episodes ending in one bin at once, one of them a fall: ONE step
    toward 1/3; a fall on a clip's first bin sends resets to that bin.
[5] a step where nothing ended changes no rate; a step where an episode ended
    elsewhere fades them all by 0.999; an ending without a fall lowers its bin's.
[6] the draws themselves: 100,000 of them against the distribution.
[7] a share outside [0, 1) and a wrong bin list are refused.
"""

from std.math import abs
from std.random import random_float64, seed

from noeira.deep_agents.supermimic.motion_library import SMEpisodeLog, SMResetSampler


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


def _ep(bins: List[Int], terminated: Bool) -> SMEpisodeLog:
    """An episode of 10 steps of reward 0.05 in each of `bins`, in order."""
    var e = SMEpisodeLog()
    for b in bins:
        for _ in range(10):
            e.rewards.append(0.05)
            e.bins.append(b)
    e.terminated = terminated
    e.clip_end = not terminated
    return e^


def _worst(p: List[Float64], base: List[Float64], share: Float64, fail: List[Float64]) -> Float64:
    var m = 0.0
    for b in range(len(p)):
        m = max(m, abs(p[b] - ((1.0 - share) * base[b] + share * fail[b])))
    return m


def main() raises:
    var t = Tally()
    var clips: List[Int] = [0, 0, 0, 0, 0, 1, 1]        # a 5-bin clip, a 2-bin clip
    var on = SMResetSampler(7)
    var off = SMResetSampler(7)
    on.set_fail_reset(0.3, clips)

    print("\n[1] the bin before")
    var want: List[Int] = [0, 0, 1, 2, 3, 5, 5]
    var ok = True
    for b in range(7):
        ok = ok and on.bin_prev[b] == want[b]
    t.truth(ok, "b - 1 inside a clip, b at its start")

    print("\n[2] nothing failed yet")
    var eps = List[SMEpisodeLog]()
    eps.append(_ep([1, 2], False))
    on.finalize(eps)
    off.finalize(eps)
    var p = on.probabilities()
    var q = off.probabilities()
    ok = True
    for b in range(7):
        ok = ok and p[b] == q[b]
    t.truth(ok, "the estimator's distribution, bit for bit")

    print("\n[3] a fall in bin 3")
    eps = List[SMEpisodeLog]()
    eps.append(_ep([2, 3], True))
    on.finalize(eps)
    off.finalize(eps)
    t.truth(abs(on.bin_fail[3] - 0.1) < 1e-15 and on.fail_stats()[0] == 1, "its rate is 0.1, the only one")
    p = on.probabilities()
    q = off.probabilities()
    var f: List[Float64] = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    t.truth(_worst(p, q, 0.3, f) < 1e-15 and p[2] > 0.3, "30 % of the draws on bin 2 (" + String(p[2]) + ")")

    print("\n[4] several endings in one bin; a clip's first bin")
    eps = List[SMEpisodeLog]()
    eps.append(_ep([3], False))
    eps.append(_ep([2, 3], True))
    eps.append(_ep([4, 5], True))
    eps.append(_ep([3], False))
    on.finalize(eps)
    off.finalize(eps)
    var r3 = 0.9 * 0.1 * 0.999 + 0.1 / 3.0
    t.truth(abs(on.bin_fail[3] - r3) < 1e-15, "bin 3 took one step toward 1/3 (" + String(on.bin_fail[3]) + ")")
    t.truth(abs(on.bin_fail[5] - 0.1) < 1e-15, "bin 5 at 0.1")
    p = on.probabilities()
    q = off.probabilities()
    f = [0.0, 0.0, r3 / (r3 + 0.1), 0.0, 0.0, 0.1 / (r3 + 0.1), 0.0]
    t.truth(_worst(p, q, 0.3, f) < 1e-15, "shared by the rates; the clip's first bin keeps its own")

    print("\n[5] fading")
    var none = List[SMEpisodeLog]()
    on.finalize(none)
    t.truth(abs(on.bin_fail[3] - r3) < 1e-15, "nothing ended: nothing moves")
    eps = List[SMEpisodeLog]()
    eps.append(_ep([5], False))
    on.finalize(eps)
    t.truth(abs(on.bin_fail[3] - 0.999 * r3) < 1e-15, "an ending elsewhere: x 0.999")
    t.truth(abs(on.bin_fail[5] - 0.9 * 0.999 * 0.1) < 1e-15, "an ending without a fall: x 0.9 more")

    print("\n[6] the draws")
    seed(3)
    p = on.probabilities()
    var cdf = List[Float64](length=7, fill=0.0)
    var acc = 0.0
    for b in range(7):
        acc += p[b]
        cdf[b] = acc
    t.truth(abs(acc - 1.0) < 1e-12, "the distribution sums to 1")
    var n = List[Int](length=7, fill=0)
    for _ in range(100000):
        n[SMResetSampler.bin_from_cdf(cdf, random_float64(0.0, acc))] += 1
    var worst = 0.0
    for b in range(7):
        worst = max(worst, abs(Float64(n[b]) / 100000.0 - p[b]))
    t.truth(worst < 0.006, "100,000 draws follow it (worst " + String(worst) + ")")

    print("\n[7] refusals")
    var refused = 0
    try:
        on.set_fail_reset(1.0, clips)
    except:
        refused += 1
    try:
        on.set_fail_reset(0.3, [0, 0])
    except:
        refused += 1
    t.truth(refused == 2, "a share of 1 and a wrong bin list")

    print("\n===", t.checks - t.fails, "/", t.checks, "passed ===")
    if t.fails > 0:
        raise Error("test_supermimic_fail_reset: " + String(t.fails) + " failed")
