"""The kernels of `deep_agents/nablapo` that HalfCheetah's settings leave out
(`test_nablapo_gpu.mojo` has the others), against the same thing on the host.

    pixi run -e nvidia mojo run -I . tests/deep_agents/nablapo/test_nablapo_pieces_gpu.mojo
"""

from std.math import abs, sqrt

from max.gpu import WARP_SIZE
from max.gpu.host import DeviceContext

from noeira.deep_agents.nablapo.kernels import (
    MEDIAN_BLOCK, SUMS, SUM_ETA, SUM_PAIRS, SUM_USED, actor_error_k,
    cot_cut_k, cot_size_k, cut_k, grid, median_k, mirror_error_k, norm_k, order_k,
    size_k, sums_k, tally_k, target_k, used_k, value_k,
)
from noeira.deep_agents.nablapo.starts import _count_k
from noeira.deep_agents.training.diff_env import P, PI, PU
from noeira.nn.constants import DT, TPB
from noeira.nn.core.tensor import Tensor, TensorImpl

comptime F = Scalar[DT]
comptime H = Float64


struct Dice(Copyable, Movable):
    var s: UInt64

    def __init__(out self, seed: Int):
        self.s = UInt64(seed) * 0x9E3779B97F4A7C15 + 1

    def next(mut self) -> H:
        """In [0, 1)."""
        self.s ^= self.s << 13
        self.s ^= self.s >> 7
        self.s ^= self.s << 17
        return H(self.s >> 11) / H(1 << 53)


def at(mut t: Tensor, o: Int = 0) -> P:
    return rebind[P](t.dev.value().unsafe_ptr()).unsafe_offset(o)


def up(ctx: DeviceContext[], var x: List[F]) raises -> Tensor:
    var t = Tensor.alloc_gpu(ctx, len(x))
    t.data = x^
    t.upload_resident(ctx)
    return t^


def draws(n: Int, seed: Int, size: H = 1) -> List[F]:
    var d = Dice(seed)
    var out_ = List[F](capacity=n)
    for _ in range(n):
        out_.append(F((2 * d.next() - 1) * size))
    return out_^


def near(name: String, got: H, want: H, tol: H = 1e-5) -> Int:
    if abs(got - want) <= tol * max(H(1), abs(want)):
        return 0
    print("FAIL", name, got, "not", want)
    return 1


def median[ROWS: Int](ctx: DeviceContext[], seed: Int, live: H) raises -> Int:
    """`live`: the part of the rows that have a size."""
    var d = Dice(seed)
    var x = List[F](capacity=ROWS)
    var some = List[F]()
    for _ in range(ROWS):
        var v = F(0)
        if d.next() < live:
            # over many powers of two, with equal ones
            v = F(H(1 + Int(d.next() * 50)) * H(2) ** (40 * d.next() - 20))
            some.append(v)
        x.append(v)
    sort(some)
    var size = up(ctx, x^)
    var mid = up(ctx, [F(-1), F(-1)])
    ctx.enqueue_function[median_k[ROWS]](
        at(size), at(mid), grid_dim=1, block_dim=MEDIAN_BLOCK
    )
    mid.download(ctx)
    var n = len(some)
    var lo = some[(n - 1) // 2] if n > 0 else F(-1)
    var hi = some[n // 2] if n > 0 else F(-1)
    if mid.data[0] != lo or mid.data[1] != hi:
        print("FAIL median of", n, "in", ROWS, mid.data[0], mid.data[1],
              "not", lo, hi)
        return 1
    return 0


def order[ROWS: Int](ctx: DeviceContext[]) raises -> Int:
    comptime EPOCHS = 5
    var o = TensorImpl[DType.int32].alloc_gpu(ctx, EPOCHS * ROWS)
    var tick = TensorImpl[DType.uint64].alloc_gpu(ctx, 1)
    tick.dev.value().enqueue_fill(12345)
    ctx.enqueue_function[order_k[ROWS]](
        rebind[PI](o.dev.value().unsafe_ptr()), Int64(EPOCHS * ROWS),
        rebind[PU](tick.dev.value().unsafe_ptr()), UInt64(9), Int64(7),
        grid_dim=grid(EPOCHS * ROWS), block_dim=TPB,
    )
    o.download(ctx)
    var fails = 0
    for e in range(EPOCHS):
        var met = List[Bool](length=ROWS, fill=False)
        var stay = 0
        var as_before = 0
        var ms = H(0)  # of the place with where it goes: no trend
        var half = H(ROWS - 1) / 2
        for i in range(ROWS):
            var k = Int(o.data[e * ROWS + i])
            if k < 0 or k >= ROWS or met[k]:
                print("FAIL not a permutation of", ROWS, "epoch", e, "at", i)
                return 1
            met[k] = True
            stay += 1 if k == i else 0
            if e > 0:
                as_before += 1 if o.data[(e - 1) * ROWS + i] == o.data[
                    e * ROWS + i
                ] else 0
            ms += (H(i) - half) * (H(k) - half)
        var trend = ms / (H(ROWS) * (H(ROWS) ** 2 - 1) / 12)
        if ROWS >= 512 and (
            stay > 12 or as_before > 12 or abs(trend) > 5 / sqrt(H(ROWS))
        ):
            print("FAIL order of", ROWS, "epoch", e, "| stay", stay,
                  "| as the last", as_before, "| trend", trend)
            fails += 1
    return fails


def steps(ctx: DeviceContext[]) raises -> Int:
    """Unbounded actions, each with its own unit: size, cut, step, target."""
    comptime ROWS = 1000
    comptime ACT = 5
    comptime STEP = 0.03
    var fails = 0
    var g = draws(ROWS * ACT, 3)
    for i in range(ROWS):
        if i % 7 == 0:  # a dead row, and some large ones
            for j in range(ACT):
                g[i * ACT + j] = 0
        elif i % 11 == 0:
            for j in range(ACT):
                g[i * ACT + j] *= 40
    var weight = List[F]()
    for i in range(ROWS):
        weight.append(F(0.99) ** (i % 64))
    var scale: List[F] = [0.4, 0.1, 0.25, 0.07, 0.55]
    var a_pi = draws(ROWS * ACT, 4, 3)
    # the host's
    var size = List[H]()
    var worth = List[H]()
    var live = List[H]()
    for r in range(ROWS):
        var s = H(0)
        var u = H(0)
        for j in range(ACT):
            var x = H(g[r * ACT + j]) * H(weight[r])
            s += x * x
            u += (x * H(scale[j])) ** 2
        size.append(sqrt(s))
        worth.append(sqrt(u))
        if s > 0:
            live.append(sqrt(s))
    sort(live)
    var cut = 3 * (live[(len(live) - 1) // 2] + live[len(live) // 2]) / 2
    var ss = H(0)
    var n_cut = 0
    for r in range(ROWS):
        var k = cut / size[r] if size[r] > cut else H(1)
        n_cut += 1 if size[r] > cut else 0
        ss += (worth[r] * k) ** 2
    var eta = STEP / sqrt(ss / H(len(live) * ACT))

    var dg = up(ctx, g.copy())
    var dw = up(ctx, weight.copy())
    var dsc = up(ctx, scale.copy())
    var da = up(ctx, a_pi.copy())
    var dsize = Tensor.alloc_gpu(ctx, ROWS)
    var dworth = Tensor.alloc_gpu(ctx, ROWS)
    var mid = up(ctx, [F(0), F(0)])
    var sched = up(ctx, [F(STEP), F(0)])
    var sums = Tensor.alloc_gpu(ctx, SUMS)
    var target = Tensor.alloc_gpu(ctx, ROWS * ACT)
    var use = Tensor.alloc_gpu(ctx, ROWS)
    ctx.enqueue_function[size_k[ROWS, ACT]](
        at(dg), at(dw), at(dsc), at(dsize), at(dworth), grid_dim=grid(ROWS),
        block_dim=TPB,
    )
    ctx.enqueue_function[median_k[ROWS]](
        at(dsize), at(mid), grid_dim=1, block_dim=MEDIAN_BLOCK
    )
    ctx.enqueue_function[sums_k[ROWS, ACT]](
        at(dsize), at(dworth), at(mid), at(sched), at(sums), F(3), grid_dim=1,
        block_dim=WARP_SIZE,
    )
    ctx.enqueue_function[target_k[ROWS, ACT]](
        at(dg), at(da), at(dsize), at(sums), at(target), at(use), F(0),
        grid_dim=grid(ROWS), block_dim=TPB,
    )
    sums.download(ctx)
    target.download(ctx)
    use.download(ctx)
    fails += near("eta", H(sums.data[SUM_ETA]), eta)
    if n_cut == 0:
        print("FAIL no gradient was cut")
        fails += 1
    var worst = H(0)
    var rms = H(0)
    for r in range(ROWS):
        var k = cut / size[r] if size[r] > cut else H(1)
        fails += near("use", H(use.data[r]), H(1) if size[r] > 0 else H(0))
        for j in range(ACT):
            var by = eta * k * H(g[r * ACT + j]) * H(weight[r])
            var got = H(target.data[r * ACT + j]) - H(a_pi[r * ACT + j])
            worst = max(worst, abs(got - by))
            rms += (got * H(scale[j])) ** 2
    fails += near("a target", worst, 0, 2e-6)
    # the meaning of `step`
    fails += near("the steps' size", sqrt(rms / H(len(live) * ACT)), STEP, 1e-5)
    return fails


def mirrored(ctx: DeviceContext[]) raises -> Int:
    """The gradient of the policy's loss with the mirror's, by differences."""
    comptime B = 64
    comptime ACT = 4
    comptime BY = 0.1
    var fails = 0
    # left and right swapped, one sign changed: an image's image is itself
    var perm: List[Int] = [1, 0, 2, 3]
    var sign: List[H] = [1, 1, 1, -1]
    var scale: List[F] = [0.4, 0.4, 0.25, 0.07]
    var y = draws(2 * B * ACT, 5)
    var want = draws(B * ACT, 6)
    var counts = List[F]()
    var pairs = List[F]()
    var n = H(0)
    var m = H(0)
    for b in range(B):
        counts.append(F(0) if b % 5 == 0 else F(1))
        pairs.append(F(0) if b % 5 == 0 or b % 3 == 0 else F(1))
        n += H(counts[b])
        m += H(pairs[b])
    var image = List[F]()
    for r in range(2 * B):
        for j in range(ACT):
            image.append(y[r * ACT + perm[j]] * F(sign[j]))

    def loss(z: List[H]) {imm} -> H:
        var s = H(0)
        for b in range(B):
            for j in range(ACT):
                var e = (z[b * ACT + j] - H(want[b * ACT + j])) * H(scale[j])
                s += H(counts[b]) * e * e / (n * ACT)
                var f = (
                    z[b * ACT + j] - sign[j] * z[(B + b) * ACT + perm[j]]
                ) * H(scale[j])
                s += BY * H(pairs[b]) * f * f / (m * ACT)
        return s

    var dy = up(ctx, y.copy())
    var di = up(ctx, image^)
    var dw = up(ctx, want.copy())
    var dc = up(ctx, counts.copy())
    var dp = up(ctx, pairs.copy())
    var ds = up(ctx, scale.copy())
    var sums = Tensor.alloc_gpu(ctx, SUMS)
    var gy = Tensor.alloc_gpu(ctx, 2 * B * ACT)
    ctx.enqueue_function[used_k[B]](
        at(dc), at(dp), at(sums), grid_dim=1, block_dim=WARP_SIZE
    )
    ctx.enqueue_function[actor_error_k[B, ACT]](
        at(dy), at(dw), at(dc), at(sums), at(ds), at(gy),
        grid_dim=grid(B * ACT), block_dim=TPB,
    )
    ctx.enqueue_function[mirror_error_k[B, ACT]](
        at(dy), at(di), at(dp), at(sums), at(ds), at(gy), F(BY),
        grid_dim=grid(2 * B * ACT), block_dim=TPB,
    )
    sums.download(ctx)
    gy.download(ctx)
    fails += near("rows", H(sums.data[SUM_USED]), n)
    fails += near("pairs", H(sums.data[SUM_PAIRS]), m)
    var z = List[H]()
    for i in range(2 * B * ACT):
        z.append(H(y[i]))
    var worst = H(0)
    var most = H(0)
    for i in range(2 * B * ACT):
        var was = z[i]
        z[i] = was + 1e-4
        var up_ = loss(z)
        z[i] = was - 1e-4
        var d = (up_ - loss(z)) / 2e-4
        z[i] = was
        worst = max(worst, abs(d - H(gy.data[i])))
        most = max(most, abs(d))
    if not (worst < 1e-5 * most):
        print("FAIL mirror's gradient off by", worst, "of", most)
        fails += 1
    return fails


def backward_cut(ctx: DeviceContext[]) raises -> Int:
    comptime N = 300
    comptime ACT = 3
    var fails = 0
    var g = draws(N * ACT, 8)
    for w in range(0, N, 9):
        for j in range(ACT):
            g[w * ACT + j] *= 50
    for j in range(ACT):
        g[4 * ACT + j] = 0
    var sizes = List[H]()
    var live = List[H]()
    for w in range(N):
        var s = H(0)
        for j in range(ACT):
            s += H(g[w * ACT + j]) ** 2
        sizes.append(sqrt(s))
        if s > 0:
            live.append(sqrt(s))
    sort(live)
    var cut = 3 * (live[(len(live) - 1) // 2] + live[len(live) // 2]) / 2
    var dg = up(ctx, g.copy())
    var size = Tensor.alloc_gpu(ctx, N)
    var mid = up(ctx, [F(0), F(0)])
    ctx.enqueue_function[cot_size_k[N, ACT]](
        at(dg), at(size), grid_dim=grid(N), block_dim=TPB
    )
    ctx.enqueue_function[median_k[N]](
        at(size), at(mid), grid_dim=1, block_dim=MEDIAN_BLOCK
    )
    ctx.enqueue_function[cot_cut_k[N, ACT]](
        at(dg), at(size), at(mid), F(3), grid_dim=grid(N * ACT), block_dim=TPB
    )
    dg.download(ctx)
    var n_cut = 0
    for w in range(N):
        var k = cut / sizes[w] if sizes[w] > cut else H(1)
        n_cut += 1 if k < 1 else 0
        for j in range(ACT):
            fails += near(
                "a cotangent", H(dg.data[w * ACT + j]), H(g[w * ACT + j]) * k
            )
    if n_cut == 0 or n_cut > N // 4:
        print("FAIL cut", n_cut, "of", N)
        fails += 1
    return fails


def moving(ctx: DeviceContext[]) raises -> Int:
    """Statistics that move by a part to each update's."""
    comptime ROWS = 500
    comptime OBS = 3
    var fails = 0
    var x = draws(ROWS * OBS, 10, 2)
    for r in range(ROWS):
        x[r * OBS + 1] = 3  # never moves: the variance has a floor
    var dx = up(ctx, x.copy())
    var mean = up(ctx, [F(0.5), F(0), F(-2)])
    # from zero where it never moves: beside a larger one, the floor is lost
    var var_ = up(ctx, [F(1), F(0), F(3)])
    var count = up(ctx, [F(0), F(0), F(0)])
    ctx.enqueue_function[norm_k[ROWS, OBS]](
        at(dx), at(mean), at(var_), at(count), F(0.01), grid_dim=OBS,
        block_dim=WARP_SIZE,
    )
    mean.download(ctx)
    var_.download(ctx)
    var m0: List[H] = [0.5, 0, -2]
    var v0: List[H] = [1, 0, 3]
    for i in range(OBS):
        var m = H(0)
        for r in range(ROWS):
            m += H(x[r * OBS + i]) / ROWS
        var v = H(0)
        for r in range(ROWS):
            v += (H(x[r * OBS + i]) - m) ** 2 / ROWS
        fails += near("mean", H(mean.data[i]), 0.99 * m0[i] + 0.01 * m)
        var want = 0.99 * v0[i] + 0.01 * max(v, 1e-6)
        fails += near("variance, of what it must be", H(var_.data[i]) / want, 1)
    return fails


def episodes(ctx: DeviceContext[]) raises -> Int:
    """A world without a gradient has one again in the episode before."""
    var fails = 0
    # whether it ends there, whether it had no gradient after
    var done = up(ctx, [F(0), F(0), F(1), F(1)])
    var bad = up(ctx, [F(0), F(1), F(0), F(1)])
    var lost = up(ctx, [F(0), F(0), F(0), F(0)])
    var by = up(ctx, [F(7), F(7), F(7), F(7)])
    var want_bad: List[H] = [0, 1, 0, 0]
    var want_lost: List[H] = [0, 0, 0, 1]
    for last in range(2):
        ctx.enqueue_function[cut_k[4]](
            at(done), at(by), at(bad), at(lost), F(0.5), Int32(last),
            grid_dim=1, block_dim=TPB,
        )
        bad.download(ctx)
        lost.download(ctx)
        by.download(ctx)
        for w in range(4):
            var goes_on = w < 2 and last == 0
            fails += near("by", H(by.data[w]), 0.5 if goes_on else 0.0)
            fails += near("bad", H(bad.data[w]), want_bad[w])
            fails += near("lost", H(lost.data[w]), want_lost[w])
    return fails


def all(x: H) -> List[F]:
    return List[F](length=5, fill=F(x))


def of(x: List[H]) -> List[F]:
    var out_ = List[F](capacity=len(x))
    for e in x:
        out_.append(F(e))
    return out_^


def closing(ctx: DeviceContext[]) raises -> Int:
    """An episode ends where it failed, where its env closed it, and where it is
    as long as one may be; a closed one keeps the value of the state it ends
    in. The learner's window, the replay's collector and the evaluator."""
    var fails = 0
    comptime W = 5  # goes on; failed; closed; at its length; failed and closed
    var dead: List[H] = [0, 1, 0, 0, 1]
    var over: List[H] = [0, 0, 1, 0, 1]
    var age: List[H] = [3, 3, 3, 9, 3]
    var last: List[H] = [0, 1, 1, 1, 1]
    comptime EPISODE = 10

    for which in range(2):  # the window's kernel, then the collector's
        var d = up(ctx, of(dead))
        var o = up(ctx, of(over))
        var a = up(ctx, of(age))
        var val = up(ctx, all(2))
        var reward = up(ctx, all(1))
        var done = up(ctx, all(7))
        var v2 = up(ctx, all(7))
        var weight = up(ctx, all(7))
        var gam = up(ctx, all(0.5))
        var ret = up(ctx, all(10))
        var ended = up(ctx, List[F](length=2 * W, fill=F(0)))
        if which == 0:
            ctx.enqueue_function[value_k[W]](
                at(val), at(reward), at(d), at(o), at(done), at(v2),
                at(weight), at(gam), at(a), at(ret), at(ended), F(0.9), F(0),
                Int32(EPISODE), grid_dim=1, block_dim=TPB,
            )
        else:
            ctx.enqueue_function[_count_k[W]](
                at(reward), at(d), at(o), at(done), at(a), at(ret), at(ended),
                Int32(EPISODE), grid_dim=1, block_dim=TPB,
            )
        done.download(ctx)
        v2.download(ctx)
        gam.download(ctx)
        a.download(ctx)
        ret.download(ctx)
        ended.download(ctx)
        for w in range(W):
            fails += near("done", H(done.data[w]), last[w])
            fails += near("age", H(a.data[w]), 0.0 if last[w] != 0 else age[w] + 1)
            fails += near("return so far", H(ret.data[w]), 0.0 if last[w] != 0 else 11.0)
            fails += near("returns ended", H(ended.data[2 * w]), 11 * last[w])
            fails += near("episodes ended", H(ended.data[2 * w + 1]), last[w])
            if which == 0:
                # a failure has no value after it; a closed episode has
                fails += near("value after", H(v2.data[w]), 0.0 if dead[w] != 0 else 2.0)
                fails += near("discount", H(gam.data[w]), 1.0 if last[w] != 0 else 0.45)

    # the evaluator: the step's reward counts, and none after it
    var d = up(ctx, of(dead))
    var o = up(ctx, of(over))
    var reward = up(ctx, all(1))
    var alive = up(ctx, all(1))
    var total = up(ctx, all(0))
    for _ in range(3):
        ctx.enqueue_function[tally_k[W]](
            at(reward), at(d), at(o), at(alive), at(total), grid_dim=1,
            block_dim=TPB,
        )
    total.download(ctx)
    for w in range(W):
        fails += near("total", H(total.data[w]), 1.0 if dead[w] + over[w] != 0 else 3.0)
    return fails


def main() raises:
    var ctx = DeviceContext()
    var fails = 0
    for s in range(4):
        fails += median[1](ctx, s, 0.7)
        fails += median[64](ctx, s, 0.9)
        fails += median[1537](ctx, s, 0.5)
        fails += median[98304](ctx, s, 0.97)
    fails += median[200](ctx, 1, 0)  # none
    fails += order[2](ctx)
    fails += order[1000](ctx)
    fails += order[4096](ctx)
    fails += order[98304](ctx)
    fails += steps(ctx)
    fails += mirrored(ctx)
    fails += backward_cut(ctx)
    fails += moving(ctx)
    fails += episodes(ctx)
    fails += closing(ctx)
    if fails > 0:
        raise Error(String(fails) + " failures")
    print("test_nablapo_pieces_gpu: ALL PASS")
