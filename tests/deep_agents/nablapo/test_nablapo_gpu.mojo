"""∇PO's agent on the device against a float64 learner on the host
(`host_learner.mojo`, whose own gradient is checked against differences).

    pixi run -e nvidia mojo build -I . \\
        tests/deep_agents/nablapo/test_nablapo_gpu.mojo -o /tmp/t && /tmp/t [seed]

NVIDIA; or Metal, with the one-warp route switched on there
(`-D WARP_ON_METAL=1`). `-D WORLDS=512` is the size that is trained.

THE UPDATE  both start from the same networks, statistics, worlds and noise,
            after three updates of the host's. The window, dJ/da, the targets,
            both fits (over the batches that the device drew) and the statistics
            are compared, a piece at a time. Some episodes end in the window.
JUMPS       dJ/da jumps where a foot lands a substep earlier. A row that is off
            must be what the host itself finds when it starts a hair away.
A DEAD WORLD  leaves no mark on the networks, and starts again.
CHECKPOINT  a new agent that loads one gives the same evaluation, and
            `select_greedy_action` the action the evaluation takes.

⚠ On NVIDIA, build it with `-D NN_CUBLAS_FP32=1 -D NN_GEMM_PATH=cublas`, as the
manifest does; it refuses to run otherwise. By default the large matrix products
are TF32, which moves the state by 1e-4 where float32 moves it by 1e-6: more feet
land in another substep, and nothing here can tell that from an error.
"""

from std.math import abs, sqrt
from std.os import remove
from std.random import randn_float64, seed
from std.random.philox import Random as PhiloxRandom
from std.sys import argv
from std.sys.defines import get_defined_int

from max.gpu.host import DeviceContext

from noeira.cuda import CUDAGraph
from noeira.deep_agents.nablapo import (
    NablaPO, NablaPOActorNet, NablaPOConfig, NablaPOCriticNet,
    NablaPOEvaluator, NablaPOTrainer,
)
from noeira.deep_agents.nablapo.kernels import (
    LOG_FIT, SUM_CLIPPED, SUM_MEDIAN, grid, size_k,
)
from noeira.deep_agents.nablapo.trainer import at
from noeira.deep_agents.training.diff_env import DiffBatchedEnv, P, PU
from noeira.envs.diff_physics_env import DiffPhysicsEnv
from noeira.envs.half_cheetah.half_cheetah_diff import HalfCheetahDiff
from noeira.nn.constants import DT, TPB
from noeira.nn.core.param import ParamVisitor, ParamVisitorRT, walk_params
from noeira.nn.core.tensor import Tensor
from noeira.nn.optimizer.adam import Adam
from noeira.physics3d.solver.newton_solve import newton_warp_live

from host_learner import (
    ACT, EPISODE, HORIZON, Learner, MB, NQ, NV, OBS, ROWS, S, Settings, WORLDS,
)

comptime F = Scalar[DT]
comptime Cheetah = DiffPhysicsEnv[HalfCheetahDiff, WORLDS, HORIZON]
comptime EvalEnv = DiffPhysicsEnv[HalfCheetahDiff, 16, 1, 64]
comptime Agent = NablaPOTrainer[
    Env, NablaPOActorNet[OBS, ACT], NablaPOCriticNet[OBS], MB
]
comptime TOTAL = 1000  # updates
comptime LOST = 2  # the step at which a world is lost


struct Env(DiffBatchedEnv):
    """The task's env, that can lose a world: its state stops being a number
    within a control step."""

    comptime OBS_DIM: Int = Cheetah.OBS_DIM
    comptime ACT_DIM: Int = Cheetah.ACT_DIM
    comptime N_ENVS: Int = Cheetah.N_ENVS
    comptime HORIZON: Int = Cheetah.HORIZON
    comptime MAX_STEPS: Int = Cheetah.MAX_STEPS

    var of: Cheetah
    var lose: Int

    def __init__(out self, ctx: DeviceContext[]) raises:
        self.of = Cheetah(ctx)
        self.lose = -1

    def observe(mut self, obs: P) raises:
        self.of.observe(obs)

    def step(
        mut self, t: Int, action: P, reward: P, after: P, dead: P
    ) raises:
        if self.lose >= 0 and t == LOST:
            self.of.win.d.qpos.dev.value().create_sub_buffer[DT](
                self.lose * NQ, 1
            ).enqueue_fill(F(0) / F(0))
        self.of.step(t, action, reward, after, dead)

    def restart(mut self, ended: P, draw: PU, key: UInt64, base: Int) raises:
        self.of.restart(ended, draw, key, base)

    def begin_vjp(mut self) raises:
        self.of.begin_vjp()

    def end_vjp(mut self) raises:
        self.of.end_vjp()

    def scale_vjp(mut self, by: P) raises:
        self.of.scale_vjp(by)

    def after_vjp(mut self, t: Int, g_after: P) raises:
        self.of.after_vjp(t, g_after)

    def observe_vjp(mut self, t: Int, g_obs: P) raises:
        self.of.observe_vjp(t, g_obs)

    def step_vjp(
        mut self, t: Int, action: P, g_action: P, bad: P, residual: P
    ) raises:
        self.of.step_vjp(t, action, g_action, bad, residual)


def _write(mut t: Tensor, x: List[F], ctx: DeviceContext[]) raises:
    """Into the buffer it has: a captured graph holds its address."""
    t.data = x.copy()
    t.n = len(x)
    t.upload_resident(ctx)


struct _Weights(ParamVisitor, ParamVisitorRT):
    """A network's parameters, in order: out of one, into another."""

    var x: List[F]
    var put: Bool
    var down: Bool  # read from the device
    var rest: Bool  # and clear Adam's averages, which a host's network holds
    var o: Int

    def __init__(out self):
        self.x = List[F]()
        self.put = False
        self.down = False
        self.rest = False
        self.o = 0

    def visit_rt[target: StaticString](
        mut self, name: String, mut param: Tensor, mut grad: Tensor,
        mut m: Tensor, mut v: Tensor, n: Int, apply_decay: Bool,
        ctx: Optional[DeviceContext[]],
    ) raises:
        if self.put:
            var part = List[F](capacity=n)
            for i in range(n):
                part.append(self.x[self.o + i])
            self.o += n
            _write(param, part, ctx.value())
        else:
            if self.down:
                param.download(ctx.value())
            for i in range(n):
                self.x.append(param.data[i])
                if self.rest:
                    m.data[i] = 0
                    v.data[i] = 0

    def visit[target: StaticString, N: Int](
        mut self, name: String, mut param: Tensor, mut grad: Tensor,
        mut m: Tensor, mut v: Tensor, apply_decay: Bool,
        ctx: Optional[DeviceContext[]],
    ) raises:
        self.visit_rt[target](name, param, grad, m, v, N, apply_decay, ctx)


def _load(mut g: Agent, mut env: Env, mut l: Learner) raises:
    """The host learner's networks, statistics and worlds."""
    var c = g.ctx
    for k in range(3):
        var w = _Weights()
        if k == 0:
            walk_params["cpu"](l.actor, w, None)
        elif k == 1:
            walk_params["cpu"](l.ema, w, None)
        else:
            walk_params["cpu"](l.critic, w, None)
        w.put = True
        if k == 0:
            walk_params["gpu"](g.actor, w, c)
        elif k == 1:
            walk_params["gpu"](g.ema, w, c)
        else:
            walk_params["gpu"](g.critic, w, c)
        if w.o != len(w.x):
            raise Error("the networks are not the same")

    var mean = List[F]()
    var var_ = List[F]()
    for i in range(OBS):
        mean.append(F(l.norm.mean[i]))
        var_.append(F(l.norm.var_[i]))
    _write(g.mean, mean, c)
    _write(g.var_, var_, c)
    _write(g.count, List[F](length=OBS, fill=F(l.norm.count)), c)
    var q = List[F]()
    var v = List[F]()
    var warm = List[F]()
    var age = List[F]()
    var ret = List[F]()
    for w in range(WORLDS):
        for i in range(NQ):
            q.append(F(l.q[w * NQ + i]))
        for i in range(NV):
            v.append(F(l.v[w * NV + i]))
            warm.append(F(l.warm[w * NV + i]))
        age.append(F(l.age[w]))
        ret.append(F(l.ret[w]))
    _write(env.of.win.d.qpos, q, c)
    _write(env.of.win.d.qvel, v, c)
    _write(env.of.win.d.qacc_warmstart, warm, c)
    _write(g.age, age, c)
    _write(g.ret, ret, c)
    g.updates = l.updates
    c.synchronize()


def _compare(
    name: String, mut t: Tensor, want: List[Float64], width: Int,
    live: List[Bool], bar: Float64, ctx: DeviceContext[],
) raises -> Bool:
    """Rows of `width`: a row's largest difference over the typical row's
    largest number. `bar` is on the 95th percentile: float32 and float64 part
    company where a foot lands a step earlier in one of them."""
    t.download(ctx)
    var off = List[Float64]()
    var size = List[Float64]()
    var most = -1.0
    var at = 0
    for r in range(len(live)):
        if not live[r]:
            continue
        var d = Float64(0)
        var m = Float64(0)
        for j in range(width):
            var x = Float64(t.data[r * width + j])
            var e = abs(x - want[r * width + j])
            d = max(d, e if e == e else 1e30)
            m = max(m, abs(want[r * width + j]))
        off.append(d)
        size.append(m)
        if d > most:
            most = d
            at = r
    sort(off)
    sort(size)
    var n = len(off)
    var typical = size[n // 2] + 1e-12
    var p95 = off[min(n - 1, n * 95 // 100)] / typical
    var ok = p95 < bar
    print(
        "  ok  " if ok else "  FAIL", name, " rows", n, " typical", typical,
        " error: median", off[n // 2] / typical, " p95", p95, " worst",
        off[n - 1] / typical, " at row", at,
    )
    return ok


def _wide[T: DType](x: List[Scalar[T]]) -> List[Float64]:
    var o = List[Float64](capacity=len(x))
    for i in range(len(x)):
        o.append(Float64(x[i]))
    return o^


def _check(mut l: Learner, mut g: Agent, mut env: Env) raises:
    """One update of both from the same networks, worlds and noise."""
    var c = g.ctx
    comptime bar_fit = 1e-4
    # some episodes end inside the window
    for w in range(0, WORLDS, 4):
        l.age[w] = EPISODE - 1 - (w // 4) % HORIZON
    _load(g, env, l)
    g.schedule()
    var start: List[List[S]] = [
        l.q.copy(), l.v.copy(), l.warm.copy(), l.ret.copy()
    ]
    var age = l.age.copy()
    l.draw_noise()
    var noise = List[F]()
    for i in range(ROWS * ACT):
        noise.append(F(l.noise[i]))
    _write(g.noise, noise, c)
    l.rollout()
    l.backward()
    g.rollout(env)
    g.backward(env)
    c.synchronize()

    # after its episode's end a world starts from another state in each
    var live = List[Bool](length=ROWS, fill=True)
    var ended = 0
    for w in range(WORLDS):
        var over = False
        for t in range(HORIZON):
            live[t * WORLDS + w] = not over and not l.bad[w]
            if l.done[t * WORLDS + w] and not over:
                over = True
                ended += 1
    print(ended, "episodes end inside the window")
    var ok = ended > 0
    ok = _compare("actions  ", g.a, _wide(l.a), ACT, live, 1e-3, c) and ok
    ok = _compare("reward   ", g.reward, _wide(l.reward), 1, live, 1e-3, c) and ok
    ok = _compare("states   ", g.post, _wide(l.post), OBS, live, 1e-3, c) and ok
    ok = _compare("values   ", g.v2, _wide(l.v2), 1, live, 1e-3, c) and ok
    ok = _compare("discount ", g.weight, _wide(l.weight), 1, live, 1e-5, c) and ok
    g.resid.download(c)
    g.bad.download(c)
    var worst = F(0)
    var n_bad = 0
    var theirs = 0
    for w in range(WORLDS):
        worst = max(worst, g.resid.data[w])
        n_bad += Int(g.bad.data[w])
        theirs += Int(l.bad[w])
    print("  residual", worst, " worlds without a gradient", n_bad, "the host's", theirs)
    ok = ok and n_bad <= theirs + WORLDS // 100

    c.enqueue_function[size_k[ROWS, ACT]](
        at(g.g_a), at(g.weight), at(g.scale), at(g.size), at(g.worth),
        grid_dim=grid(ROWS), block_dim=TPB,
    )
    ok = _compare("dJ/da    ", g.g_a, _wide(l.g_a), ACT, live, 1e-2, c) and ok
    ok = _jumps(l, g, live, 0.05, start, age) and ok

    # the rest from the host's numbers, so that every row can be compared
    _write(g.g_a, _narrow(l.g_a), c)  # already discounted
    _write(g.weight, List[F](length=ROWS, fill=1), c)
    _write(g.a_pi, _narrow(l.a_pi), c)
    _write(g.pre, _narrow(l.pre), c)
    _write(g.reward, _narrow(l.reward), c)
    _write(g.v2, _narrow(l.v2), c)
    var done = List[F]()
    var dead = List[F]()
    for r in range(ROWS):
        done.append(F(1) if l.done[r] else F(0))
        dead.append(F(1) if l.dead[r] else F(0))
    _write(g.done, done, c)
    _write(g.dead, dead, c)
    g.tick.download(c)
    var tick = g.tick.data[0]
    var before = _weights(l)
    g.targets()
    g.fit_actor(env)
    g.fit_critic()
    g.close()

    # the host goes through the batches the device drew
    l.picks = List[Int]()
    for i in range(l.set.regressions * ROWS):
        var rng = PhiloxRandom(
            seed=g.key, offset=tick + UInt64(Agent.DRAW_PICK) + UInt64(i)
        )
        l.picks.append(Int(rng.step()[0] % UInt32(ROWS)))
    g.order.download(c)
    l.orders = List[Int]()
    for e in range(g.cfg.epochs):
        var seen = List[Bool](length=ROWS, fill=False)
        var same = 0
        for i in range(ROWS):
            var r = Int(g.order.data[e * ROWS + i])
            if r < 0 or r >= ROWS or seen[r]:
                raise Error("an epoch's order is not a permutation")
            seen[r] = True
            same += Int(r == i)
            l.orders.append(r)
        ok = ok and same < ROWS // 8
    var clear = _Weights()
    clear.rest = True
    walk_params["cpu"](l.actor, clear, None)
    walk_params["cpu"](l.critic, clear, None)
    l.actor_opt = Adam(lr=F(l.set.lr_actor), beta2=0.95)
    l.critic_opt = Adam(lr=F(l.set.lr_critic), beta2=0.95)
    l.fit_actor()
    l.fit_critic()
    l.norm.update(l.pre, ROWS)

    var all = List[Bool](length=ROWS, fill=True)
    ok = _compare("targets  ", g.target, _wide(l.target), ACT, all, 1e-4, c) and ok
    ok = _compare("td, all  ", g.td, _wide(l.td), 1, all, 1e-5, c) and ok
    g.sums.download(c)
    g.log.download(c)
    print("  median size", g.sums.data[SUM_MEDIAN], "the host's", l.med,
          " cut", g.sums.data[SUM_CLIPPED], "the host's", l.clipped,
          " value fit", g.log.data[LOG_FIT], "the host's", l.explained)
    ok = ok and abs(Float64(g.sums.data[SUM_MEDIAN]) / Float64(l.med) - 1) < 1e-5
    ok = ok and abs(Float64(g.sums.data[SUM_CLIPPED]) - Float64(l.clipped)) < 1e-5
    ok = ok and abs(Float64(g.log.data[LOG_FIT]) - Float64(l.explained)) < 1e-3
    var each = List[Bool](length=OBS, fill=True)
    ok = _compare("mean     ", g.mean, _wide(l.norm.mean), 1, each, 1e-4, c) and ok
    ok = _compare("variance ", g.var_, _wide(l.norm.var_), 1, each, 1e-4, c) and ok

    var after = _weights(l)
    for k in range(3):
        var w = _Weights()
        w.down = True
        if k == 0:
            walk_params["gpu"](g.actor, w, c)
        elif k == 1:
            walk_params["gpu"](g.ema, w, c)
        else:
            walk_params["gpu"](g.critic, w, c)
        if len(w.x) != len(after[k]):
            raise Error("the networks are not the same")
        var d = Float64(0)
        var m = Float64(0)
        for i in range(len(w.x)):
            d += Float64(w.x[i] - after[k][i]) ** 2
            m += Float64(after[k][i] - before[k][i]) ** 2
        var e = sqrt(d / m)
        ok = ok and e < bar_fit and m > 0
        print("  ok  " if e < bar_fit else "  FAIL",
              "actor" if k == 0 else ("averaged" if k == 1 else "critic"),
              " change of the weights", sqrt(m), " error", e)
    if not ok:
        raise Error("the agent is not the host's learner")


def _narrow(x: List[Float64]) -> List[F]:
    var o = List[F](capacity=len(x))
    for i in range(len(x)):
        o.append(F(x[i]))
    return o^


def _weights(mut l: Learner) raises -> List[List[F]]:
    var o = List[List[F]]()
    var a = _Weights()
    walk_params["cpu"](l.actor, a, None)
    o.append(a.x.copy())
    var e = _Weights()
    walk_params["cpu"](l.ema, e, None)
    o.append(e.x.copy())
    var v = _Weights()
    walk_params["cpu"](l.critic, v, None)
    o.append(v.x.copy())
    return o^


def _jumps(
    mut l: Learner, mut g: Agent, live: List[Bool], bar: Float64,
    start: List[List[S]], age: List[Int],
) raises -> Bool:
    """The rows whose gradient is off by more than `bar`. dJ/da jumps where a
    contact or a limit starts or ends within a substep, and float32 can fall on
    the other side of it. Such a row is not an error if the host's own gradient
    takes the device's value when its worlds start a hair away."""
    comptime TRIES = 12
    var mine = _wide(g.g_a.data)
    var host = l.g_a.copy()
    var rows = List[Int]()
    for r in range(ROWS):
        var d = Float64(0)
        for j in range(ACT):
            d = max(d, abs(mine[r * ACT + j] - host[r * ACT + j]))
        if live[r] and d > bar:
            rows.append(r)
    var near = List[Float64](length=len(rows), fill=1e30)
    var moved = List[Float64](length=len(rows), fill=0)
    var calm = Float64(0)  # how far a row that agrees moves, at the median
    for k in range(TRIES + 1):
        # the last one starts where the first did, for what follows
        var by = S(0) if k == TRIES else S(10) ** (-7 + k // 4)
        for i in range(len(l.q)):
            l.q[i] = start[0][i] + by * S(randn_float64())
        for i in range(len(l.v)):
            l.v[i] = start[1][i] + by * S(randn_float64())
            l.warm[i] = start[2][i]
        for w in range(WORLDS):
            l.age[w] = age[w]
            l.ret[w] = start[3][w]
        l.rollout()
        l.backward()
        if k == TRIES:
            break
        for n in range(len(rows)):
            var to = Float64(0)
            var off = Float64(0)
            for j in range(ACT):
                var o = rows[n] * ACT + j
                to = max(to, abs(l.g_a[o] - mine[o]))
                off = max(off, abs(l.g_a[o] - host[o]))
            near[n] = min(near[n], to)
            moved[n] = max(moved[n], off)
        var all = List[Float64]()
        for r in range(ROWS):
            var off = Float64(0)
            for j in range(ACT):
                off = max(off, abs(l.g_a[r * ACT + j] - host[r * ACT + j]))
            if live[r]:
                all.append(off)
        sort(all)
        calm = max(calm, all[len(all) // 2])
    var ok = True
    for n in range(len(rows)):
        var r = rows[n]
        var d = Float64(0)
        var m = Float64(0)
        for j in range(ACT):
            d = max(d, abs(mine[r * ACT + j] - host[r * ACT + j]))
            m = max(m, abs(host[r * ACT + j]))
        var fine = near[n] < max(bar, 0.05 * d)
        ok = ok and fine
        print(
            "  jump" if fine else "  FAIL", " step", r // WORLDS, "world",
            r % WORLDS, " size", m, " device - host", d,
            " host moves by", moved[n], " and comes within", near[n],
        )
    print("  rows off:", len(rows), " a typical row moves by", calm)
    return ok


def _finite(mut g: Agent) raises -> Bool:
    var w = _Weights()
    w.down = True
    walk_params["gpu"](g.actor, w, g.ctx)
    walk_params["gpu"](g.ema, w, g.ctx)
    walk_params["gpu"](g.critic, w, g.ctx)
    g.mean.download(g.ctx)
    g.var_.download(g.ctx)
    for i in range(OBS):
        w.x.append(g.mean.data[i])
        w.x.append(g.var_.data[i])
    for i in range(len(w.x)):
        if not abs(w.x[i]) < 1e6:
            return False
    return True


def _dead_world(mut g: Agent, mut env: Env) raises:
    comptime W = 3
    var c = g.ctx
    g.start(env)
    _ = g.flush_metrics()
    env.lose = W
    var none: Optional[CUDAGraph] = None
    g.update[USE_GRAPH=False](env, none)
    env.lose = -1
    g.dead.download(c)
    g.bad.download(c)
    g.reward.download(c)
    g.g_a.download(c)
    g.age.download(c)
    env.of.win.d.qpos.download(c)
    var fine = True
    var given = 0
    for w in range(WORLDS):
        var any = False
        for t in range(HORIZON):
            var dead = g.dead.data[t * WORLDS + w] != 0
            fine = fine and dead == (w == W and t == LOST)
            # what the lost world does in its next episode counts again
            for j in range(ACT if w != W or t <= LOST else 0):
                any = any or g.g_a.data[(t * WORLDS + w) * ACT + j] != 0
        if w == W:
            fine = fine and not any and g.bad.data[w] != 0
        else:
            given += Int(any)
        for i in range(NQ):
            fine = fine and abs(env.of.win.d.qpos.data[w * NQ + i]) < 1e6
    fine = fine and g.reward.data[LOST * WORLDS + W] == 0
    fine = fine and g.age.data[W] == F(HORIZON - 1 - LOST)
    fine = fine and given > WORLDS * 9 // 10
    fine = fine and _finite(g)
    var m = g.flush_metrics()
    fine = fine and m.dead_worlds.v == 1
    # and the window after it is a whole one
    g.update[USE_GRAPH=False](env, none)
    var n = g.flush_metrics()
    fine = fine and n.dead_worlds.v == 0 and n.bad_worlds.v < F(WORLDS) / 20
    print(
        "  ok  " if fine else "  FAIL", "a dead world: dead", m.dead_worlds.v,
        " without a gradient", m.bad_worlds.v, " then", n.bad_worlds.v,
    )
    if not fine:
        raise Error("a dead world left its mark")


def _checkpoint(mut g: Agent) raises:
    var c = g.ctx
    var path = String("/tmp/test_nablapo_gpu.ckpt")
    g.save_state(path)
    var b = NablaPO[Env](c, NablaPOConfig(total_steps=TOTAL * ROWS, seed=99))
    var env = EvalEnv(c)
    var e = NablaPOEvaluator[EvalEnv](c)
    var unlike = e.run[USE_GRAPH=False](b.trainer, env)
    b.load(path)
    remove(path)
    # the same starting states
    b.trainer.key = g.key
    c.enqueue_copy(b.trainer.tick.dev.value(), g.tick.dev.value())
    var want = e.run[USE_GRAPH=False](g, env)
    var got = e.run[USE_GRAPH=False](b.trainer, env)
    var same = b.trainer.updates == g.updates
    var other = False
    for w in range(len(want)):
        same = same and want[w] == got[w]
        other = other or want[w] != unlike[w]
    # the last action of the evaluation, from the last observation
    e.raw.download(c)
    e.a.download(c)
    var obs = List[F](capacity=OBS)
    for i in range(OBS):
        obs.append(e.raw.data[5 * OBS + i])
    var a = List[F](length=ACT, fill=0)
    b.select_greedy_action(obs, a)
    var off = F(0)
    for j in range(ACT):
        off = max(off, abs(a[j] - e.a.data[5 * ACT + j]))
    var ok = same and other and off < 1e-3
    print(
        "  ok  " if ok else "  FAIL", "checkpoint: returns", want[0], got[0],
        " before it was loaded", unlike[0], " greedy action off by", off,
    )
    if not ok:
        raise Error("a loaded agent is not the one that was saved")


def main() raises:
    if not newton_warp_live():
        print(
            "SKIP test_nablapo_gpu: the one-warp route is off here (Metal: -D"
            " WARP_ON_METAL=1)"
        )
        return
    var args = argv()
    var run_seed = Int(String(args[1])) if len(args) > 1 else 1
    seed(run_seed)
    var ctx = DeviceContext()
    if ctx.api() == "cuda" and get_defined_int["NN_CUBLAS_FP32", 0]() == 0:
        raise Error(
            "test_nablapo_gpu: build with -D NN_CUBLAS_FP32=1"
            " -D NN_GEMM_PATH=cublas (see the header)"
        )
    var host = Learner(TOTAL, Settings())
    for _ in range(3):
        host.update()
    var env = Env(ctx)
    var g = Agent(ctx, NablaPOConfig(total_steps=TOTAL * ROWS, seed=run_seed))
    _check(host, g, env)
    _dead_world(g, env)
    _checkpoint(g)
    print("test_nablapo_gpu: ALL PASS")
