"""∇PO's kernels. Rows are [HORIZON, N]: row t * N + w is world w at step t.

One thread a world, a row or an element, except `sums_k`, `used_k`, `norm_k` and
`log_k`: one warp, whose lanes share the rows (`warp_chol.wsum`), and `median_k`:
one block."""

from std.math import abs, sqrt
from std.memory import bitcast, stack_allocation
from std.random.philox import Random as PhiloxRandom

from max.gpu import WARP_SIZE, barrier, block_dim, block_idx, thread_idx
from max.gpu.memory import AddressSpace

from noeira.nn.constants import DT, TPB
from noeira.physics3d.dynamics.warp_chol import wsum

from ..training.diff_env import P, PI, PU

comptime F = Scalar[DT]

# `sums`, one update's
comptime SUM_CUT = 0  # the size a gradient is cut at
comptime SUM_ETA = 1  # a gradient's step in the action
comptime SUM_CLIPPED = 2
comptime SUM_MEDIAN = 3
comptime SUM_USED = 4  # rows of the regression batch that count
comptime SUM_PAIRS = 5  # and those whose mirror image does
comptime SUMS = 6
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


comptime MEDIAN_BLOCK = 1024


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
def seen(raw: F, i: Int, mean: P, var_: P, clip: F, eps: F) -> F:
    """What a network sees of observation `i`: as it is if `clip` is 0."""
    if clip <= 0:
        return raw
    return _clamp(
        (raw - mean[unsafe_offset=i]) / sqrt(var_[unsafe_offset=i] + eps), clip
    )


@always_inline
def _slope(raw: F, i: Int, mean: P, var_: P, clip: F, eps: F) -> F:
    if clip <= 0:
        return 1
    var k = 1 / sqrt(var_[unsafe_offset=i] + eps)
    return k if abs((raw - mean[unsafe_offset=i]) * k) < clip else F(0)


# ── buffers ─────────────────────────────────────────────────────────────────
def scale_k(x: P, by: F, n: Int64):
    var i = _i()
    if i < Int(n):
        x[unsafe_offset=i] *= by


def advance_k(tick: PU, by: UInt64):
    tick[unsafe_offset=0] += by


def set_k(x: P, to: F, n: Int64):
    var i = _i()
    if i < Int(n):
        x[unsafe_offset=i] = to


def clamp_k(x: P, to: F, n: Int64):
    var i = _i()
    if i < Int(n):
        x[unsafe_offset=i] = _clamp(x[unsafe_offset=i], to)


def see_k[N: Int, OBS: Int](
    raw: P, x: P, mean: P, var_: P, clip: F, eps: F
):
    var e = _i()
    if e < N * OBS:
        x[unsafe_offset=e] = seen(
            raw[unsafe_offset=e], e % OBS, mean, var_, clip, eps
        )


# ── the window ──────────────────────────────────────────────────────────────
def begin_k[N: Int](gam: P, bad: P, lost: P, resid: P):
    var w = _i()
    if w < N:
        gam[unsafe_offset=w] = 1
        bad[unsafe_offset=w] = 0
        lost[unsafe_offset=w] = 0
        resid[unsafe_offset=w] = 0


@always_inline
def _bounded(x: F, b: F) -> F:
    """0: no bound."""
    return _clamp(x, b) if b > 0 else x


def act_k[N: Int, ACT: Int](y: P, noise: P, a_pi: P, a: P, bound: F):
    var o = _i()
    if o < N * ACT:
        a_pi[unsafe_offset=o] = y[unsafe_offset=o]
        a[unsafe_offset=o] = _bounded(
            y[unsafe_offset=o] + noise[unsafe_offset=o], bound
        )


@always_inline
def ends(dead: F, over: F, age: F, episode: Int32) -> Bool:
    """Is a step its episode's last: the episode failed, its env closed it (a
    clip with no frame left, `DiffBatchedEnv.closed`), or it is as long as an
    episode may be. `age` counts this step."""
    return dead != 0 or over != 0 or age >= F(episode)


def value_k[N: Int](
    val: P, reward: P, dead: P, over: P, done: P, v2: P, weight: P, gam: P,
    age: P, ret: P, ended: P, gamma: F, most: F, episode: Int32,
):
    """The value of the state a step ended in, and the episode's end. `over`:
    the env's `closed`, zeros where it never closes one."""
    var w = _i()
    if w >= N:
        return
    var gone = dead[unsafe_offset=w] != 0
    v2[unsafe_offset=w] = F(0) if gone else _bounded(
        val[unsafe_offset=w], most
    )
    weight[unsafe_offset=w] = gam[unsafe_offset=w]
    ret[unsafe_offset=w] += reward[unsafe_offset=w]
    age[unsafe_offset=w] += 1
    gam[unsafe_offset=w] *= gamma
    done[unsafe_offset=w] = 0
    if ends(
        dead[unsafe_offset=w], over[unsafe_offset=w], age[unsafe_offset=w],
        episode,
    ):
        done[unsafe_offset=w] = 1
        ended[unsafe_offset=2 * w] += ret[unsafe_offset=w]
        ended[unsafe_offset=2 * w + 1] += 1
        ret[unsafe_offset=w] = 0
        age[unsafe_offset=w] = 0
        gam[unsafe_offset=w] = 1


# ── its backward pass ───────────────────────────────────────────────────────
def cut_k[N: Int](
    done: P, by: P, bad: P, lost: P, gamma: F, last: Int32
):
    """What the later steps' cotangent is multiplied by. Where an episode ends,
    a world that has no gradient in the next one has one again: `lost` keeps
    that it had none."""
    var w = _i()
    if w >= N:
        return
    var over = done[unsafe_offset=w] != 0
    by[unsafe_offset=w] = F(0) if over or last != 0 else gamma
    if over and bad[unsafe_offset=w] != 0:
        lost[unsafe_offset=w] = 1
        bad[unsafe_offset=w] = 0


def bootstrap_k[N: Int, OBS: Int](
    gx: P, post: P, val: P, done: P, dead: P, g_obs: P, mean: P, var_: P,
    gamma: F, most: F, clip: F, eps: F, last: Int32,
):
    """The critic's, where the window or the episode ends. None past the largest
    value there can be (`most`, if it is not 0)."""
    var e = _i()
    if e >= N * OBS:
        return
    var w = e // OBS
    var ends = last != 0 or done[unsafe_offset=w] != 0
    g_obs[unsafe_offset=e] = F(0)
    ends = ends and (most <= 0 or abs(val[unsafe_offset=w]) < most)
    if ends and dead[unsafe_offset=w] == 0:
        g_obs[unsafe_offset=e] = gamma * gx[unsafe_offset=e] * _slope(
            post[unsafe_offset=e], e % OBS, mean, var_, clip, eps
        )


def cot_size_k[N: Int, ACT: Int](g: P, size: P):
    var w = _i()
    if w >= N:
        return
    var s = F(0)
    for j in range(ACT):
        s += g[unsafe_offset=w * ACT + j] ** 2
    size[unsafe_offset=w] = sqrt(s)


def cot_cut_k[N: Int, ACT: Int](g: P, size: P, mid: P, clip: F):
    """Before it goes into the policy: no world's is more than `clip` times the
    median size."""
    var o = _i()
    if o >= N * ACT:
        return
    var cut = clip * (mid[unsafe_offset=0] + mid[unsafe_offset=1]) / 2
    var s = size[unsafe_offset=o // ACT]
    if s > cut:
        g[unsafe_offset=o] *= cut / s


def through_k[N: Int, OBS: Int](
    gx: P, pre: P, g_obs: P, mean: P, var_: P, clip: F, eps: F
):
    """The policy's, for the raw observation."""
    var e = _i()
    if e < N * OBS:
        g_obs[unsafe_offset=e] = gx[unsafe_offset=e] * _slope(
            pre[unsafe_offset=e], e % OBS, mean, var_, clip, eps
        )


# ── the policy's targets and fit ────────────────────────────────────────────
def size_k[ROWS: Int, ACT: Int](
    g_a: P, weight: P, scale: P, size: P, worth: P
):
    """Applies the discount at the step. `size` is the gradient's, `worth` that
    of the step it makes: each action in its own unit."""
    var r = _i()
    if r >= ROWS:
        return
    var s = F(0)
    var u = F(0)
    for j in range(ACT):
        g_a[unsafe_offset=r * ACT + j] *= weight[unsafe_offset=r]
        var g = g_a[unsafe_offset=r * ACT + j]
        s += g ** 2
        u += (g * scale[unsafe_offset=j]) ** 2
    size[unsafe_offset=r] = sqrt(s)
    worth[unsafe_offset=r] = sqrt(u)


def median_k[ROWS: Int](size: P, mid: P):
    """The two middle sizes of the rows that have a gradient; leaves `mid` alone
    if none has.

    One block of MEDIAN_BLOCK. The order of positive floats is the order of their
    bits, so each is found from its highest bit down: the largest number that no
    more rows are below than its rank."""
    comptime BLOCK = MEDIAN_BLOCK
    comptime WARPS = BLOCK // WARP_SIZE
    var sums = stack_allocation[
        2 * WARPS, UInt32, address_space=AddressSpace.shared
    ]()
    var me = Int(thread_idx.x)
    var warp = me // WARP_SIZE
    var lane = me % WARP_SIZE

    @always_inline
    def total(x: UInt32, y: UInt32) {imm} -> Tuple[UInt32, UInt32]:
        """Over the block."""
        var a = wsum(x)
        var b = wsum(y)
        barrier()
        if lane == 0:
            sums[unsafe_offset=2 * warp] = a
            sums[unsafe_offset=2 * warp + 1] = b
        barrier()
        var p = UInt32(0)
        var q = UInt32(0)
        for i in range(lane, WARPS, WARP_SIZE):
            p += sums[unsafe_offset=2 * i]
            q += sums[unsafe_offset=2 * i + 1]
        return (wsum(p), wsum(q))

    var have = UInt32(0)
    for r in range(me, ROWS, BLOCK):
        have += UInt32(1) if size[unsafe_offset=r] > 0 else UInt32(0)
    var n = total(have, 0)[0]
    if n == 0:
        return
    var lo_rank = (n - 1) // 2
    var hi_rank = n // 2
    var lo = UInt32(0)
    var hi = UInt32(0)
    for bit in range(30, -1, -1):
        var a = lo | (UInt32(1) << UInt32(bit))
        var b = hi | (UInt32(1) << UInt32(bit))
        var below_a = UInt32(0)
        var below_b = UInt32(0)
        for r in range(me, ROWS, BLOCK):
            var s = size[unsafe_offset=r]
            if s > 0:
                var k = bitcast[DType.uint32](s)
                below_a += UInt32(1) if k < a else UInt32(0)
                below_b += UInt32(1) if k < b else UInt32(0)
        var below = total(below_a, below_b)
        if below[0] <= lo_rank:
            lo = a
        if below[1] <= hi_rank:
            hi = b
    if me == 0:
        mid[unsafe_offset=0] = bitcast[DT](lo)
        mid[unsafe_offset=1] = bitcast[DT](hi)


def sums_k[ROWS: Int, ACT: Int](
    size: P, worth: P, mid: P, sched: P, sums: P, clip: F
):
    var med = (mid[unsafe_offset=0] + mid[unsafe_offset=1]) / 2
    var cut = clip * med
    var n = F(0)
    var n_cut = F(0)
    var ss = F(0)
    for r in range(Int(thread_idx.x), ROWS, WARP_SIZE):
        var s = size[unsafe_offset=r]
        n += F(1) if s > 0 else F(0)
        n_cut += F(1) if s > cut else F(0)
        ss += (worth[unsafe_offset=r] * (cut / s if s > cut else F(1))) ** 2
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
    g_a: P, a_pi: P, size: P, sums: P, target: P, use: P, bound: F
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
        var by = sums[unsafe_offset=SUM_ETA] * g_a[unsafe_offset=o]
        if bound > 0:
            target[unsafe_offset=o] = _clamp(_clamp(p, 1) + by, 1)
            used = used or abs(p) > 1
        else:
            target[unsafe_offset=o] = p + by
    use[unsafe_offset=r] = F(1) if used else F(0)


def pick_k[ROWS: Int, BATCH: Int, OBS: Int, ACT: Int](
    pre: P, target: P, use: P, level: P, x: P, want: P, counts: P, pairs: P,
    mean: P, var_: P, clip: F, eps: F, tick: PU, key: UInt64, base: Int64,
):
    """Rows drawn with replacement. `level`: the rows whose mirror image
    counts, all 0 where there is none."""
    var b = _i()
    if b >= BATCH:
        return
    var rng = PhiloxRandom(
        seed=key, offset=tick[unsafe_offset=0] + UInt64(base) + UInt64(b)
    )
    var r = Int(rng.step()[0] % UInt32(ROWS))
    for i in range(OBS):
        x[unsafe_offset=b * OBS + i] = seen(
            pre[unsafe_offset=r * OBS + i], i, mean, var_, clip, eps
        )
    for j in range(ACT):
        want[unsafe_offset=b * ACT + j] = target[unsafe_offset=r * ACT + j]
    counts[unsafe_offset=b] = use[unsafe_offset=r]
    pairs[unsafe_offset=b] = use[unsafe_offset=r] * level[unsafe_offset=r]


def used_k[BATCH: Int](counts: P, pairs: P, sums: P):
    var n = F(0)
    var m = F(0)
    for b in range(Int(thread_idx.x), BATCH, WARP_SIZE):
        n += counts[unsafe_offset=b]
        m += pairs[unsafe_offset=b]
    n = wsum(n)
    m = wsum(m)
    if thread_idx.x == 0:
        sums[unsafe_offset=SUM_USED] = max(F(1), n)
        sums[unsafe_offset=SUM_PAIRS] = max(F(1), m)


def actor_error_k[BATCH: Int, ACT: Int](
    y: P, want: P, counts: P, sums: P, scale: P, gy: P
):
    """Of the mean over the rows that count of the squared distance to the
    target, each action in its own unit."""
    var o = _i()
    if o < BATCH * ACT:
        gy[unsafe_offset=o] = counts[unsafe_offset=o // ACT] * 2 * (
            y[unsafe_offset=o] - want[unsafe_offset=o]
        ) * scale[unsafe_offset=o % ACT] ** 2 / (
            F(ACT) * sums[unsafe_offset=SUM_USED]
        )


def mirror_error_k[BATCH: Int, ACT: Int](
    y: P, image: P, pairs: P, sums: P, scale: P, gy: P, by: F
):
    """Adds that of `by` times the squared distance between the answer to a row
    and the mirror image of the answer to its image. Rows BATCH .. 2 BATCH - 1
    are the images of the first; `image` is every answer's, so the two halves
    say the same thing of each other."""
    var o = _i()
    if o >= 2 * BATCH * ACT:
        return
    var r = o // ACT
    var first = r < BATCH
    var other = o + BATCH * ACT if first else o - BATCH * ACT
    var g = by * pairs[unsafe_offset=r if first else r - BATCH] * 2 * (
        y[unsafe_offset=o] - image[unsafe_offset=other]
    ) * scale[unsafe_offset=o % ACT] ** 2 / (
        F(ACT) * sums[unsafe_offset=SUM_PAIRS]
    )
    gy[unsafe_offset=o] = gy[unsafe_offset=o] + g if first else g


def follow_k(to: P, of: P, sched: P, n: Int64):
    var i = _i()
    if i < Int(n):
        to[unsafe_offset=i] += sched[unsafe_offset=SCHED_FOLLOW] * (
            of[unsafe_offset=i] - to[unsafe_offset=i]
        )


# ── the critic's ────────────────────────────────────────────────────────────
def keep_k(of: P, to: P, n: Int64):
    """A matrix before a step: `stretch_k` goes on from it."""
    var i = _i()
    if i < Int(n):
        to[unsafe_offset=i] = of[unsafe_offset=i]


def stretch_k(w: P, was: P, n: Int64, by: F):
    """The step that `w` has just taken from `was`, `by` times as long."""
    var i = _i()
    if i < Int(n):
        w[unsafe_offset=i] = was[unsafe_offset=i] + by * (
            w[unsafe_offset=i] - was[unsafe_offset=i]
        )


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


@always_inline
def shuffled(i: Int, n: Int, key: SIMD[DType.uint32, 4]) -> Int:
    """Where a permutation of 0 .. n - 1 takes `i`. A Feistel network on the next
    even number of bits, gone through again until it lands below n."""
    var half = 1
    while (1 << (2 * half)) < n:
        half += 1
    var bits = UInt32(half)
    var mask = (UInt32(1) << bits) - 1
    var x = UInt32(i)
    while True:
        var left = x >> bits
        var right = x & mask
        for k in range(8):
            var h = (right ^ key[k & 3]) + UInt32(k) * 0x9E3779B9
            h = (h ^ (h >> 16)) * 0x85EBCA6B
            h = (h ^ (h >> 13)) * 0xC2B2AE35
            h ^= h >> 16
            var new = left ^ (h & mask)
            left = right
            right = new
        x = left << bits | right
        if Int(x) < n:
            return Int(x)


def order_k[ROWS: Int](
    order: PI, n: Int64, tick: PU, key: UInt64, base: Int64
):
    """A permutation of the rows for each epoch."""
    var i = _i()
    if i >= Int(n):
        return
    var rng = PhiloxRandom(
        seed=key,
        offset=tick[unsafe_offset=0] + UInt64(base) + UInt64(i // ROWS),
    )
    order[unsafe_offset=i] = Int32(shuffled(i % ROWS, ROWS, rng.step()))


def batch_k[MB: Int, OBS: Int](
    pre: P, td: P, order: PI, x: P, want: P, mean: P, var_: P, clip: F, eps: F,
    base: Int64,
):
    var b = _i()
    if b >= MB:
        return
    var r = Int(order[unsafe_offset=Int(base) + b])
    for i in range(OBS):
        x[unsafe_offset=b * OBS + i] = seen(
            pre[unsafe_offset=r * OBS + i], i, mean, var_, clip, eps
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
def norm_k[ROWS: Int, OBS: Int](
    pre: P, mean: P, var_: P, count: P, rate: F
):
    """One warp an observation, each with its own copy of the count. The exact
    running mean and variance, as `obs_norm.RunningMeanStd`; or with a `rate`,
    the average that moves by that much to each update's."""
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
    if lane != 0:
        return
    if rate > 0:
        mean[unsafe_offset=i] = old + rate * m
        var_[unsafe_offset=i] += rate * (
            max(s, F(1e-6)) - var_[unsafe_offset=i]
        )
    else:
        var c = count[unsafe_offset=i]
        var part = F(ROWS) / (c + F(ROWS))
        var v = var_[unsafe_offset=i]
        mean[unsafe_offset=i] = old + m * part
        var_[unsafe_offset=i] = v + (s - v) * part + m * m * part * (1 - part)
        count[unsafe_offset=i] = c + F(ROWS)


def log_k[N: Int, ROWS: Int](
    reward: P, dead: P, bad: P, lost: P, resid: P, td: P, err: P, sums: P,
    log: P,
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
        n_bad += max(bad[unsafe_offset=w], lost[unsafe_offset=w])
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
        a[unsafe_offset=o] = _bounded(y[unsafe_offset=o], bound)


def tally_k[N: Int](reward: P, dead: P, over: P, alive: P, total: P):
    var w = _i()
    if w < N:
        total[unsafe_offset=w] += (
            alive[unsafe_offset=w] * reward[unsafe_offset=w]
        )
        if dead[unsafe_offset=w] != 0 or over[unsafe_offset=w] != 0:
            alive[unsafe_offset=w] = 0
