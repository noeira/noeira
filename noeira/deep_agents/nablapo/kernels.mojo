"""∇PO's kernels. Rows are [HORIZON, N]: row t * N + w is world w at step t.

One thread a world, a row or an element, except `sums_k`, `used_k`, `norm_k` and
`log_k`: one warp, whose lanes share the rows (`warp_chol.wsum`)."""

from std.math import abs, sqrt
from std.random.philox import Random as PhiloxRandom

from max.gpu import WARP_SIZE, block_dim, block_idx, thread_idx

from noeira.nn.constants import DT, TPB
from noeira.physics3d.dynamics.warp_chol import wsum

from ..training.diff_env import P, PU

comptime F = Scalar[DT]
comptime PI = Pointer[Int32, MutAnyOrigin]
comptime PK = Pointer[UInt32, MutAnyOrigin]

comptime OBS_EPS = F(1e-8)

# `sums`, one update's
comptime SUM_CUT = 0  # the size a gradient is cut at
comptime SUM_ETA = 1  # a gradient's step in the action
comptime SUM_CLIPPED = 2
comptime SUM_MEDIAN = 3
comptime SUM_USED = 4  # rows of the regression batch that count
comptime SUMS = 5
# `log`, since it was last read
comptime LOG_UPDATES = 0
comptime LOG_REWARD = 1
comptime LOG_RESIDUAL = 2
comptime LOG_BAD = 3
comptime LOG_DEAD = 4
comptime LOG_CLIPPED = 5
comptime LOG_MEDIAN = 6
comptime LOG_FIT = 7
comptime LOG_ERROR = 8
comptime LOGS = 9
# `sched`, written by the host before an update
comptime SCHED_STEP = 0
comptime SCHED_FOLLOW = 1
comptime SCHEDS = 2


@always_inline
def grid(n: Int) -> Int:
    return (n + TPB - 1) // TPB


@always_inline
def _i() -> Int:
    return Int(block_dim.x * block_idx.x + thread_idx.x)


@always_inline
def _clamp(x: F, b: F) -> F:
    return max(-b, min(b, x))


@always_inline
def seen(raw: F, i: Int, mean: P, var_: P, clip: F) -> F:
    """What the networks see of observation `i`."""
    return _clamp(
        (raw - mean[unsafe_offset=i]) / sqrt(var_[unsafe_offset=i] + OBS_EPS),
        clip,
    )


@always_inline
def _slope(raw: F, i: Int, mean: P, var_: P, clip: F) -> F:
    var k = 1 / sqrt(var_[unsafe_offset=i] + OBS_EPS)
    return k if abs((raw - mean[unsafe_offset=i]) * k) < clip else F(0)


# ── buffers ─────────────────────────────────────────────────────────────────
def scale_k(x: P, by: F, n: Int64):
    var i = _i()
    if i < Int(n):
        x[unsafe_offset=i] *= by


def set_k(x: P, to: F, n: Int64):
    var i = _i()
    if i < Int(n):
        x[unsafe_offset=i] = to


def see_k[N: Int, OBS: Int](raw: P, x: P, mean: P, var_: P, clip: F):
    var e = _i()
    if e < N * OBS:
        x[unsafe_offset=e] = seen(
            raw[unsafe_offset=e], e % OBS, mean, var_, clip
        )


# ── the window ──────────────────────────────────────────────────────────────
def begin_k[N: Int](gam: P, bad: P, resid: P):
    var w = _i()
    if w < N:
        gam[unsafe_offset=w] = 1
        bad[unsafe_offset=w] = 0
        resid[unsafe_offset=w] = 0


def act_k[N: Int, ACT: Int](y: P, noise: P, a_pi: P, a: P, bound: F):
    var o = _i()
    if o < N * ACT:
        a_pi[unsafe_offset=o] = y[unsafe_offset=o]
        a[unsafe_offset=o] = _clamp(
            y[unsafe_offset=o] + noise[unsafe_offset=o], bound
        )


def value_k[N: Int](
    val: P, reward: P, dead: P, done: P, v2: P, weight: P, gam: P, age: P,
    ret: P, ended: P, bad: P, gamma: F, episode: Int32,
):
    """The value of the state a step ended in, and the episode's end."""
    var w = _i()
    if w >= N:
        return
    var gone = dead[unsafe_offset=w] != 0
    if gone:
        bad[unsafe_offset=w] = 1
    v2[unsafe_offset=w] = F(0) if gone else val[unsafe_offset=w]
    weight[unsafe_offset=w] = gam[unsafe_offset=w]
    ret[unsafe_offset=w] += reward[unsafe_offset=w]
    age[unsafe_offset=w] += 1
    gam[unsafe_offset=w] *= gamma
    done[unsafe_offset=w] = 0
    if gone or age[unsafe_offset=w] >= F(episode):
        done[unsafe_offset=w] = 1
        ended[unsafe_offset=2 * w] += ret[unsafe_offset=w]
        ended[unsafe_offset=2 * w + 1] += 1
        ret[unsafe_offset=w] = 0
        age[unsafe_offset=w] = 0
        gam[unsafe_offset=w] = 1


# ── its backward pass ───────────────────────────────────────────────────────
def cut_k[N: Int](done: P, by: P, gamma: F, last: Int32):
    """What the later steps' cotangent is multiplied by."""
    var w = _i()
    if w < N:
        var ends = last != 0 or done[unsafe_offset=w] != 0
        by[unsafe_offset=w] = F(0) if ends else gamma


def bootstrap_k[N: Int, OBS: Int](
    gx: P, post: P, done: P, dead: P, g_obs: P, mean: P, var_: P, gamma: F,
    clip: F, last: Int32,
):
    """The critic's, where the window or the episode ends."""
    var e = _i()
    if e >= N * OBS:
        return
    var w = e // OBS
    var ends = last != 0 or done[unsafe_offset=w] != 0
    g_obs[unsafe_offset=e] = F(0)
    if ends and dead[unsafe_offset=w] == 0:
        g_obs[unsafe_offset=e] = gamma * gx[unsafe_offset=e] * _slope(
            post[unsafe_offset=e], e % OBS, mean, var_, clip
        )


def through_k[N: Int, OBS: Int](
    gx: P, pre: P, g_obs: P, mean: P, var_: P, clip: F
):
    """The policy's, for the raw observation."""
    var e = _i()
    if e < N * OBS:
        g_obs[unsafe_offset=e] = gx[unsafe_offset=e] * _slope(
            pre[unsafe_offset=e], e % OBS, mean, var_, clip
        )


# ── the policy's targets and fit ────────────────────────────────────────────
def size_k[ROWS: Int, ACT: Int](g_a: P, weight: P, size: P):
    """Applies the discount at the step."""
    var r = _i()
    if r >= ROWS:
        return
    var s = F(0)
    for j in range(ACT):
        g_a[unsafe_offset=r * ACT + j] *= weight[unsafe_offset=r]
        s += g_a[unsafe_offset=r * ACT + j] ** 2
    size[unsafe_offset=r] = sqrt(s)


def median_k[ROWS: Int](size: P, mid: P):
    """The two middle sizes of the rows that have a gradient, by their ranks."""
    var r = _i()
    if r >= ROWS:
        return
    var s = size[unsafe_offset=r]
    if not (s > 0):
        return
    var n = 0
    var below = 0
    for k in range(ROWS):
        var o = size[unsafe_offset=k]
        n += Int(o > 0)
        below += Int(o > 0 and (o < s or (o == s and k < r)))
    if below == (n - 1) // 2:
        mid[unsafe_offset=0] = s
    if below == n // 2:
        mid[unsafe_offset=1] = s


def sums_k[ROWS: Int, ACT: Int](size: P, mid: P, sched: P, sums: P, clip: F):
    var med = (mid[unsafe_offset=0] + mid[unsafe_offset=1]) / 2
    var cut = clip * med
    var n = F(0)
    var n_cut = F(0)
    var ss = F(0)
    for r in range(Int(thread_idx.x), ROWS, WARP_SIZE):
        var s = size[unsafe_offset=r]
        n += F(1) if s > 0 else F(0)
        n_cut += F(1) if s > cut else F(0)
        ss += min(s, cut) ** 2
    n = max(F(1), wsum(n))
    n_cut = wsum(n_cut)
    ss = wsum(ss)
    if thread_idx.x == 0:
        sums[unsafe_offset=SUM_CUT] = cut
        sums[unsafe_offset=SUM_ETA] = sched[unsafe_offset=SCHED_STEP] / sqrt(
            ss / (n * F(ACT)) + F(1e-30)
        )
        sums[unsafe_offset=SUM_CLIPPED] = n_cut / n
        sums[unsafe_offset=SUM_MEDIAN] = med


def target_k[ROWS: Int, ACT: Int](
    g_a: P, a_pi: P, size: P, sums: P, target: P, use: P
):
    """A row counts if it has a gradient, or an action to bring back in range."""
    var r = _i()
    if r >= ROWS:
        return
    var s = size[unsafe_offset=r]
    var cut = sums[unsafe_offset=SUM_CUT]
    var k = cut / s if s > cut else F(1)
    var used = s > 0
    for j in range(ACT):
        var o = r * ACT + j
        g_a[unsafe_offset=o] *= k
        var p = a_pi[unsafe_offset=o]
        target[unsafe_offset=o] = _clamp(
            _clamp(p, 1) + sums[unsafe_offset=SUM_ETA] * g_a[unsafe_offset=o], 1
        )
        used = used or abs(p) > 1
    use[unsafe_offset=r] = F(1) if used else F(0)


def pick_k[ROWS: Int, OBS: Int, ACT: Int](
    pre: P, target: P, use: P, x: P, want: P, counts: P, mean: P, var_: P,
    clip: F, tick: PU, key: UInt64, base: Int64,
):
    """Rows drawn with replacement."""
    var b = _i()
    if b >= ROWS:
        return
    var rng = PhiloxRandom(
        seed=key, offset=tick[unsafe_offset=0] + UInt64(base) + UInt64(b)
    )
    var r = Int(rng.step()[0] % UInt32(ROWS))
    for i in range(OBS):
        x[unsafe_offset=b * OBS + i] = seen(
            pre[unsafe_offset=r * OBS + i], i, mean, var_, clip
        )
    for j in range(ACT):
        want[unsafe_offset=b * ACT + j] = target[unsafe_offset=r * ACT + j]
    counts[unsafe_offset=b] = use[unsafe_offset=r]


def used_k[ROWS: Int](counts: P, sums: P):
    var n = F(0)
    for b in range(Int(thread_idx.x), ROWS, WARP_SIZE):
        n += counts[unsafe_offset=b]
    n = wsum(n)
    if thread_idx.x == 0:
        sums[unsafe_offset=SUM_USED] = max(F(1), n)


def actor_error_k[ROWS: Int, ACT: Int](
    y: P, want: P, counts: P, sums: P, gy: P
):
    var o = _i()
    if o < ROWS * ACT:
        gy[unsafe_offset=o] = counts[unsafe_offset=o // ACT] * 2 * (
            y[unsafe_offset=o] - want[unsafe_offset=o]
        ) / (F(ACT) * sums[unsafe_offset=SUM_USED])


def follow_k(to: P, of: P, sched: P, n: Int64):
    var i = _i()
    if i < Int(n):
        to[unsafe_offset=i] += sched[unsafe_offset=SCHED_FOLLOW] * (
            of[unsafe_offset=i] - to[unsafe_offset=i]
        )


# ── the critic's ────────────────────────────────────────────────────────────
def td_k[N: Int, HORIZON: Int](
    reward: P, v2: P, done: P, dead: P, td: P, gamma: F, lam: F
):
    var w = _i()
    if w >= N:
        return
    var g = v2[unsafe_offset=(HORIZON - 1) * N + w]
    for t in range(HORIZON - 1, -1, -1):
        var r = t * N + w
        var v = v2[unsafe_offset=r]
        var later = v if done[unsafe_offset=r] != 0 else g
        g = reward[unsafe_offset=r]
        if dead[unsafe_offset=r] == 0:
            g += gamma * ((1 - lam) * v + lam * later)
        td[unsafe_offset=r] = g


def keys_k(keys: PK, n: Int64, tick: PU, key: UInt64, base: Int64):
    var i = _i()
    if i < Int(n):
        var rng = PhiloxRandom(
            seed=key, offset=tick[unsafe_offset=0] + UInt64(base) + UInt64(i)
        )
        keys[unsafe_offset=i] = rng.step()[0]


def order_k[ROWS: Int](keys: PK, order: PI, n: Int64):
    """A permutation of the rows for each epoch: a row's place is its key's
    rank."""
    var i = _i()
    if i >= Int(n):
        return
    var e = i // ROWS * ROWS
    var mine = keys[unsafe_offset=i]
    var place = 0
    for k in range(e, e + ROWS):
        var o = keys[unsafe_offset=k]
        place += Int(o < mine or (o == mine and k < i))
    order[unsafe_offset=e + place] = Int32(i - e)


def batch_k[MB: Int, OBS: Int](
    pre: P, td: P, order: PI, x: P, want: P, mean: P, var_: P, clip: F,
    base: Int64,
):
    var b = _i()
    if b >= MB:
        return
    var r = Int(order[unsafe_offset=Int(base) + b])
    for i in range(OBS):
        x[unsafe_offset=b * OBS + i] = seen(
            pre[unsafe_offset=r * OBS + i], i, mean, var_, clip
        )
    want[unsafe_offset=b] = td[unsafe_offset=r]


def critic_error_k[MB: Int](y: P, want: P, gy: P, err: P, base: Int64):
    """`base`: where the first epoch's errors go, or negative."""
    var b = _i()
    if b >= MB:
        return
    var e = y[unsafe_offset=b] - want[unsafe_offset=b]
    gy[unsafe_offset=b] = 2 * e / F(MB)
    if base >= 0:
        err[unsafe_offset=Int(base) + b] = e


# ── the observations' statistics, the log ───────────────────────────────────
def norm_k[ROWS: Int, OBS: Int](pre: P, mean: P, var_: P, count: P):
    """One warp an observation, each with its own copy of the count. The exact
    running mean and variance, as `obs_norm.RunningMeanStd`."""
    var i = Int(block_idx.x)
    if i >= OBS:
        return
    var lane = Int(thread_idx.x)
    var m = F(0)
    # from the old mean, so that the sums stay small
    var old = mean[unsafe_offset=i]
    for r in range(lane, ROWS, WARP_SIZE):
        m += pre[unsafe_offset=r * OBS + i] - old
    m = wsum(m) / F(ROWS)
    var s = F(0)
    for r in range(lane, ROWS, WARP_SIZE):
        s += (pre[unsafe_offset=r * OBS + i] - old - m) ** 2
    s = wsum(s) / F(ROWS)
    if lane == 0:
        var c = count[unsafe_offset=i]
        var part = F(ROWS) / (c + F(ROWS))
        var v = var_[unsafe_offset=i]
        mean[unsafe_offset=i] = old + m * part
        var_[unsafe_offset=i] = v + (s - v) * part + m * m * part * (1 - part)
        count[unsafe_offset=i] = c + F(ROWS)


def log_k[N: Int, ROWS: Int](
    reward: P, dead: P, bad: P, resid: P, td: P, err: P, sums: P, log: P
):
    var lane = Int(thread_idx.x)
    var r_sum = F(0)
    var n_dead = F(0)
    var t_sum = F(0)
    var e_sum = F(0)
    for r in range(lane, ROWS, WARP_SIZE):
        r_sum += reward[unsafe_offset=r]
        n_dead += dead[unsafe_offset=r]
        t_sum += td[unsafe_offset=r]
        e_sum += err[unsafe_offset=r] ** 2
    var mean = wsum(t_sum) / F(ROWS)
    var spread = F(0)
    for r in range(lane, ROWS, WARP_SIZE):
        spread += (td[unsafe_offset=r] - mean) ** 2
    var n_bad = F(0)
    var worst = F(0)
    for w in range(N):  # every lane the same
        worst = max(worst, resid[unsafe_offset=w])
        n_bad += bad[unsafe_offset=w]
    r_sum = wsum(r_sum)
    n_dead = wsum(n_dead)
    e_sum = wsum(e_sum)
    spread = wsum(spread)
    if lane == 0:
        log[unsafe_offset=LOG_UPDATES] += 1
        log[unsafe_offset=LOG_REWARD] += r_sum / F(ROWS)
        log[unsafe_offset=LOG_RESIDUAL] = max(
            log[unsafe_offset=LOG_RESIDUAL], worst
        )
        log[unsafe_offset=LOG_BAD] += n_bad
        log[unsafe_offset=LOG_DEAD] += n_dead
        log[unsafe_offset=LOG_CLIPPED] = sums[unsafe_offset=SUM_CLIPPED]
        log[unsafe_offset=LOG_MEDIAN] = sums[unsafe_offset=SUM_MEDIAN]
        log[unsafe_offset=LOG_FIT] = 1 - e_sum / (spread + F(1e-12))
        log[unsafe_offset=LOG_ERROR] += e_sum / F(ROWS)


# ── evaluation ──────────────────────────────────────────────────────────────
def greedy_k[N: Int, ACT: Int](y: P, a: P, bound: F):
    var o = _i()
    if o < N * ACT:
        a[unsafe_offset=o] = _clamp(y[unsafe_offset=o], bound)


def tally_k[N: Int](reward: P, dead: P, alive: P, total: P):
    var w = _i()
    if w < N:
        total[unsafe_offset=w] += (
            alive[unsafe_offset=w] * reward[unsafe_offset=w]
        )
        if dead[unsafe_offset=w] != 0:
            alive[unsafe_offset=w] = 0
