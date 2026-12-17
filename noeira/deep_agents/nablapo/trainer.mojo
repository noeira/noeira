"""∇PO's update on the device. After NablaPO (its published configuration).

One update, for N worlds and a window of HORIZON control steps:

  1. `rollout`: the worlds go on under the policy plus noise. The window's
     return is the discounted rewards, then the critic's value of the state
     each world (or episode) ends in.
  2. `backward`: through critic, reward, physics, observation and policy, to
     dJ/da for each action.
  3. `targets`: each gradient is cut at `clip` times the median size, all are
     scaled to a root-mean-square step, and an action's target is
     `action + step`. The critic's are the window's TD(lambda) returns.
  4. `fit_actor`, `fit_critic`: Adam steps towards them. The policy that is
     evaluated and saved is a running average of the trained one.

`update` is all of it: one fixed sequence of launches with no wait for the host,
which NVIDIA captures as one CUDA graph. What changes from an update to the
next (rates, the step, the average's) is written to the device before it
(`schedule`), and the draws come from a counter on the device.

⚠ The networks run under `capture_recast`: a replay does not see that a weight
has changed, so the padded copies of the weights are made again at every use.

Held against a float64 host learner, piece by piece, by
`tests/deep_agents/nablapo/test_nablapo_gpu.mojo`.
"""

from max.gpu.host import DeviceContext

from max.gpu import WARP_SIZE

from noeira.core.logger import Logger, NoOpLogger
from noeira.cuda import CUDAGraph, maybe_capture_replay
from noeira.nn.constants import DT, TPB
from noeira.nn.core.call import call_forward, call_vjp
from noeira.nn.core.checkpoint import (
    CheckpointScalars, load_params_multi, save_params_multi,
)
from noeira.nn.core.initializer import Kaiming
from noeira.nn.core.log_bundle import log_bundle
from noeira.nn.core.metric import LogScalar
from noeira.nn.core.module import Module
from noeira.nn.core.tensor import Tensor, TensorImpl
from noeira.nn.core.tensor_refs import TensorRefs
from noeira.nn.optimizer.adam import Adam
from noeira.nn.optimizer.param_arena import ParamArena
from noeira.nn.random.box_muller import box_muller_normal_gpu_dev

from ..training.diff_env import DiffBatchedEnv, P, PU
from .kernels import (
    F, PI, PK, LOGS, LOG_BAD, LOG_CLIPPED, LOG_DEAD, LOG_ERROR, LOG_FIT, LOG_MEDIAN,
    LOG_RESIDUAL, LOG_REWARD, LOG_UPDATES, SCHEDS, SCHED_FOLLOW, SCHED_STEP,
    SUMS, act_k, actor_error_k, batch_k, begin_k, bootstrap_k, critic_error_k,
    cut_k, follow_k, greedy_k, grid, keys_k, log_k, median_k, norm_k, order_k,
    pick_k, scale_k, see_k, seen, set_k, size_k, sums_k, tally_k, target_k,
    td_k, through_k, used_k, value_k,
)
from .metrics import NablaPOMetrics
from .options import NablaPOConfig


@always_inline
def at(mut t: Tensor, o: Int = 0) -> P:
    return rebind[P](t.dev.value().unsafe_ptr()).unsafe_offset(o)


def advance_k(tick: PU, by: UInt64):
    tick[unsafe_offset=0] += by


struct NablaPOTrainer[
    E: DiffBatchedEnv, ACTOR: Module, CRITIC: Module, MINIBATCH: Int
](Movable):
    comptime N: Int = Self.E.N_ENVS
    comptime HORIZON: Int = Self.E.HORIZON
    comptime OBS: Int = Self.E.OBS_DIM
    comptime ACT: Int = Self.E.ACT_DIM
    comptime ROWS: Int = Self.N * Self.HORIZON
    comptime MINIBATCHES: Int = Self.ROWS // Self.MINIBATCH

    # An update's draws, from one counter: each use has its own stretch of it.
    comptime DRAW_RESET = 0
    comptime DRAW_PICK: Int = Self.ROWS

    var ctx: DeviceContext
    var cfg: NablaPOConfig
    var updates: Int
    var total_updates: Int
    var key: UInt64
    var tick: TensorImpl[DType.uint64]

    var actor: Self.ACTOR
    var ema: Self.ACTOR
    var critic: Self.CRITIC
    var actor_opt: Adam
    var critic_opt: Adam
    var ema_arena: ParamArena
    var mean: Tensor
    var var_: Tensor
    var count: Tensor

    # a world's
    var age: Tensor
    var ret: Tensor
    var ended: Tensor  # the sum of the returns, and how many
    var gam: Tensor
    var bad: Tensor
    var resid: Tensor
    var by: Tensor
    var g_obs: Tensor
    # a window's, [HORIZON, N, ...]
    var noise: Tensor
    var a_pi: Tensor
    var a: Tensor
    var reward: Tensor
    var done: Tensor
    var dead: Tensor
    var weight: Tensor  # the discount at the step
    var pre: Tensor
    var post: Tensor
    var v2: Tensor
    var g_a: Tensor
    var size: Tensor
    var target: Tensor
    var use: Tensor
    var td: Tensor
    var err: Tensor
    var keys: TensorImpl[DType.uint32]
    var order: TensorImpl[DType.int32]
    var mid: Tensor
    var sums: Tensor
    var sched: Tensor
    var log: Tensor
    # what goes in and out of the networks: a batch of worlds, and of rows
    var x: Tensor
    var y: Tensor
    var val: Tensor
    var ones: Tensor
    var gx: Tensor
    var gy: Tensor
    var rx: Tensor
    var ry: Tensor
    var rgx: Tensor
    var rgy: Tensor
    var want: Tensor
    var counts: Tensor

    def __init__(out self, ctx: DeviceContext, var cfg: NablaPOConfig) raises:
        """The networks' first weights come from the host's generator."""
        comptime assert Self.ACTOR.ARITY == 1 and Self.CRITIC.ARITY == 1, (
            "NablaPO: networks of one input"
        )
        comptime assert Self.ACTOR.IN_DIMS[0] == Self.OBS, "the policy's input"
        comptime assert Self.ACTOR.OUT_DIM == Self.ACT, "the policy's output"
        comptime assert Self.CRITIC.IN_DIMS[0] == Self.OBS, "the critic's input"
        comptime assert Self.CRITIC.OUT_DIM == 1, "the critic's output"
        comptime assert Self.ROWS % Self.MINIBATCH == 0, (
            "MINIBATCH must divide N_ENVS * HORIZON"
        )
        comptime N = Self.N
        comptime ROWS = Self.ROWS
        self.ctx = ctx
        self.cfg = cfg^
        self.updates = 0
        self.total_updates = max(1, self.cfg.total_steps // ROWS)
        self.key = UInt64(self.cfg.seed) * 0x9E3779B97F4A7C15 + 1
        self.tick = TensorImpl[DType.uint64].alloc_gpu(ctx, 1)

        self.actor = Self.ACTOR.make["gpu", Kaiming](ctx)
        self.ema = Self.ACTOR.make["gpu", Kaiming](ctx)
        self.critic = Self.CRITIC.make["gpu", Kaiming](ctx)
        self.actor_opt = Adam(
            lr=F(self.cfg.lr_actor), beta2=F(self.cfg.beta2)
        )
        self.critic_opt = Adam(
            lr=F(self.cfg.lr_critic), beta2=F(self.cfg.beta2)
        )
        self.actor_opt.adopt["gpu"](self.actor, ctx)
        self.critic_opt.adopt["gpu"](self.critic, ctx)
        self.ema_arena = ParamArena()
        self.ema_arena.adopt["gpu"](self.ema, ctx)
        if self.ema_arena.total != self.actor_opt.arena.total:
            raise Error("the averaged policy is not laid out as the trained one")
        self.actor.set_attr["capture_recast"](1)
        self.ema.set_attr["capture_recast"](1)
        self.critic.set_attr["capture_recast"](1)
        self.mean = Tensor.alloc_gpu(ctx, Self.OBS)
        self.var_ = Tensor.alloc_gpu(ctx, Self.OBS)
        self.count = Tensor.alloc_gpu(ctx, Self.OBS)

        self.age = Tensor.alloc_gpu(ctx, N)
        self.ret = Tensor.alloc_gpu(ctx, N)
        self.ended = Tensor.alloc_gpu(ctx, 2 * N)
        self.gam = Tensor.alloc_gpu(ctx, N)
        self.bad = Tensor.alloc_gpu(ctx, N)
        self.resid = Tensor.alloc_gpu(ctx, N)
        self.by = Tensor.alloc_gpu(ctx, N)
        self.g_obs = Tensor.alloc_gpu(ctx, N * Self.OBS)
        self.noise = Tensor.alloc_gpu(ctx, ROWS * Self.ACT)
        self.a_pi = Tensor.alloc_gpu(ctx, ROWS * Self.ACT)
        self.a = Tensor.alloc_gpu(ctx, ROWS * Self.ACT)
        self.reward = Tensor.alloc_gpu(ctx, ROWS)
        self.done = Tensor.alloc_gpu(ctx, ROWS)
        self.dead = Tensor.alloc_gpu(ctx, ROWS)
        self.weight = Tensor.alloc_gpu(ctx, ROWS)
        self.pre = Tensor.alloc_gpu(ctx, ROWS * Self.OBS)
        self.post = Tensor.alloc_gpu(ctx, ROWS * Self.OBS)
        self.v2 = Tensor.alloc_gpu(ctx, ROWS)
        self.g_a = Tensor.alloc_gpu(ctx, ROWS * Self.ACT)
        self.size = Tensor.alloc_gpu(ctx, ROWS)
        self.target = Tensor.alloc_gpu(ctx, ROWS * Self.ACT)
        self.use = Tensor.alloc_gpu(ctx, ROWS)
        self.td = Tensor.alloc_gpu(ctx, ROWS)
        self.err = Tensor.alloc_gpu(ctx, ROWS)
        var sorted_ = self.cfg.epochs * ROWS
        self.keys = TensorImpl[DType.uint32].alloc_gpu(ctx, sorted_)
        self.order = TensorImpl[DType.int32].alloc_gpu(ctx, sorted_)
        self.mid = Tensor.alloc_gpu(ctx, 2)
        self.sums = Tensor.alloc_gpu(ctx, SUMS)
        self.sched = Tensor.alloc_gpu(ctx, SCHEDS)
        self.log = Tensor.alloc_gpu(ctx, LOGS)
        self.x = Tensor.alloc_gpu(ctx, N * Self.OBS)
        self.y = Tensor.alloc_gpu(ctx, N * Self.ACT)
        self.val = Tensor.alloc_gpu(ctx, N)
        self.ones = Tensor.alloc_gpu(ctx, N)
        self.gx = Tensor.alloc_gpu(ctx, N * Self.OBS)
        self.gy = Tensor.alloc_gpu(ctx, N * Self.ACT)
        self.rx = Tensor.alloc_gpu(ctx, ROWS * Self.OBS)
        self.ry = Tensor.alloc_gpu(ctx, ROWS * Self.ACT)
        self.rgx = Tensor.alloc_gpu(ctx, ROWS * Self.OBS)
        self.rgy = Tensor.alloc_gpu(ctx, ROWS * Self.ACT)
        self.want = Tensor.alloc_gpu(ctx, ROWS * Self.ACT)
        self.counts = Tensor.alloc_gpu(ctx, ROWS)

        # said, not left to what a fresh buffer reads as
        self.tick.dev.value().enqueue_fill(0)
        self.mean.dev.value().enqueue_fill(0)
        self.var_.dev.value().enqueue_fill(1)
        self.count.dev.value().enqueue_fill(1e-4)
        self.ret.dev.value().enqueue_fill(0)
        self.ended.dev.value().enqueue_fill(0)
        self.mid.dev.value().enqueue_fill(0)
        self.log.dev.value().enqueue_fill(0)
        self.ones.dev.value().enqueue_fill(1)
        self._average_is_the_policy()

    def tick_ptr(mut self) -> PU:
        return rebind[PU](self.tick.dev.value().unsafe_ptr())

    def _keys(mut self) -> PK:
        return rebind[PK](self.keys.dev.value().unsafe_ptr())

    def _order(mut self) -> PI:
        return rebind[PI](self.order.dev.value().unsafe_ptr())

    def _average_is_the_policy(mut self) raises:
        self.ctx.enqueue_copy(
            self.ema_arena.val.dev.value(), self.actor_opt.arena.val.dev.value()
        )

    def start(mut self, mut env: Self.E) raises:
        """Every world begins an episode, at ages spread over its length: they
        must not all be cut in the same update."""
        self.by.dev.value().enqueue_fill(1)
        env.restart(
            at(self.by), self.tick_ptr(), self.key + 3, 0
        )
        var age = List[F](capacity=Self.N)
        for w in range(Self.N):
            age.append(F(w * Self.E.MAX_STEPS // Self.N))
        self.age.data = age^
        self.age.upload_resident(self.ctx)
        self.ret.dev.value().enqueue_fill(0)
        self.ctx.synchronize()

    # ── one update, as launches ────────────────────────────────────────────
    def draw_noise(mut self) raises:
        comptime SIZE = Self.ROWS * Self.ACT
        box_muller_normal_gpu_dev[SIZE](
            self.ctx, at(self.noise), self.key + 1, self.tick.tt["gpu", 1]()
        )
        self.ctx.enqueue_function[scale_k](
            at(self.noise), F(self.cfg.noise), Int64(SIZE),
            grid_dim=grid(SIZE), block_dim=TPB,
        )

    def _see(mut self, raw: P) raises:
        """`x`: what the networks see of a batch of worlds."""
        self.ctx.enqueue_function[see_k[Self.N, Self.OBS]](
            raw, at(self.x), at(self.mean), at(self.var_),
            F(self.cfg.obs_clip), grid_dim=grid(Self.N * Self.OBS),
            block_dim=TPB,
        )

    def rollout(mut self, mut env: Self.E) raises:
        var c = self.ctx
        comptime N = Self.N
        c.enqueue_function[begin_k[N]](
            at(self.gam), at(self.bad), at(self.resid),
            grid_dim=grid(N), block_dim=TPB,
        )
        for t in range(Self.HORIZON):
            var r = t * N
            env.observe(t, at(self.pre, r * Self.OBS))
            self._see(at(self.pre, r * Self.OBS))
            call_forward["gpu", N](self.actor, TensorRefs[1](self.x), self.y, c)
            c.enqueue_function[act_k[N, Self.ACT]](
                at(self.y), at(self.noise, r * Self.ACT),
                at(self.a_pi, r * Self.ACT), at(self.a, r * Self.ACT),
                F(self.cfg.bound), grid_dim=grid(N * Self.ACT), block_dim=TPB,
            )
            env.step(
                t, at(self.a, r * Self.ACT), at(self.reward, r),
                at(self.post, r * Self.OBS), at(self.dead, r),
            )
            self._see(at(self.post, r * Self.OBS))
            call_forward["gpu", N](
                self.critic, TensorRefs[1](self.x), self.val, c
            )
            c.enqueue_function[value_k[N]](
                at(self.val), at(self.reward, r), at(self.dead, r),
                at(self.done, r), at(self.v2, r), at(self.weight, r),
                at(self.gam), at(self.age), at(self.ret), at(self.ended),
                at(self.bad), F(self.cfg.gamma), Int32(Self.E.MAX_STEPS),
                grid_dim=grid(N), block_dim=TPB,
            )
            env.restart(
                at(self.done, r), self.tick_ptr(), self.key,
                Self.DRAW_RESET + r,
            )

    def backward(mut self, mut env: Self.E) raises:
        """`g_a`: dJ/da of every action of the window, the later policy's
        answers included (before the discount, which `targets` applies)."""
        var c = self.ctx
        comptime N = Self.N
        env.begin_vjp()
        for t in range(Self.HORIZON - 1, -1, -1):
            var r = t * N
            var last = Int32(1 if t == Self.HORIZON - 1 else 0)
            # at every step, whether a world ends there or not: the sequence of
            # launches must not depend on the data
            self._see(at(self.post, r * Self.OBS))
            call_forward["gpu", N](
                self.critic, TensorRefs[1](self.x), self.val, c
            )
            call_vjp["gpu", N](
                self.critic, TensorRefs[1](self.x), self.ones,
                TensorRefs[1](self.gx), c
            )
            c.enqueue_function[cut_k[N]](
                at(self.done, r), at(self.by), F(self.cfg.gamma), last,
                grid_dim=grid(N), block_dim=TPB,
            )
            env.scale_vjp(at(self.by))
            c.enqueue_function[bootstrap_k[N, Self.OBS]](
                at(self.gx), at(self.post, r * Self.OBS), at(self.done, r),
                at(self.dead, r), at(self.g_obs), at(self.mean), at(self.var_),
                F(self.cfg.gamma), F(self.cfg.obs_clip), last,
                grid_dim=grid(N * Self.OBS), block_dim=TPB,
            )
            env.observe_vjp(t, True, at(self.g_obs))
            env.step_vjp(
                t, at(self.a, r * Self.ACT), at(self.g_a, r * Self.ACT),
                at(self.bad), at(self.resid),
            )
            if t > 0:
                c.enqueue_copy(
                    self.gy.dev.value(),
                    self.g_a.dev.value().create_sub_buffer[DT](
                        r * Self.ACT, N * Self.ACT
                    ),
                )
                self._see(at(self.pre, r * Self.OBS))
                # its vjp reads what its LAST forward left: run that again
                call_forward["gpu", N](
                    self.actor, TensorRefs[1](self.x), self.y, c
                )
                call_vjp["gpu", N](
                    self.actor, TensorRefs[1](self.x), self.gy,
                    TensorRefs[1](self.gx), c
                )
                c.enqueue_function[through_k[N, Self.OBS]](
                    at(self.gx), at(self.pre, r * Self.OBS), at(self.g_obs),
                    at(self.mean), at(self.var_), F(self.cfg.obs_clip),
                    grid_dim=grid(N * Self.OBS), block_dim=TPB,
                )
                env.observe_vjp(t, False, at(self.g_obs))
        env.end_vjp()

    def targets(mut self) raises:
        var c = self.ctx
        comptime ROWS = Self.ROWS
        comptime ACT = Self.ACT
        c.enqueue_function[size_k[ROWS, ACT]](
            at(self.g_a), at(self.weight), at(self.size),
            grid_dim=grid(ROWS), block_dim=TPB,
        )
        # no row may have a gradient: the median is then 0
        c.enqueue_function[set_k](
            at(self.mid), F(0), Int64(2), grid_dim=1, block_dim=TPB
        )
        c.enqueue_function[median_k[ROWS]](
            at(self.size), at(self.mid), grid_dim=grid(ROWS), block_dim=TPB
        )
        c.enqueue_function[sums_k[ROWS, ACT]](
            at(self.size), at(self.mid), at(self.sched), at(self.sums),
            F(self.cfg.clip), grid_dim=1, block_dim=WARP_SIZE,
        )
        c.enqueue_function[target_k[ROWS, ACT]](
            at(self.g_a), at(self.a_pi), at(self.size), at(self.sums),
            at(self.target), at(self.use), grid_dim=grid(ROWS), block_dim=TPB,
        )
        c.enqueue_function[td_k[Self.N, Self.HORIZON]](
            at(self.reward), at(self.v2), at(self.done), at(self.dead),
            at(self.td), F(self.cfg.gamma), F(self.cfg.lam),
            grid_dim=grid(Self.N), block_dim=TPB,
        )

    def fit_actor(mut self) raises:
        var c = self.ctx
        comptime ROWS = Self.ROWS
        comptime ACT = Self.ACT
        for i in range(self.cfg.regressions):
            c.enqueue_function[pick_k[ROWS, Self.OBS, ACT]](
                at(self.pre), at(self.target), at(self.use), at(self.rx),
                at(self.want), at(self.counts), at(self.mean), at(self.var_),
                F(self.cfg.obs_clip), self.tick_ptr(),
                self.key, Int64(Self.DRAW_PICK + i * ROWS),
                grid_dim=grid(ROWS), block_dim=TPB,
            )
            c.enqueue_function[used_k[ROWS]](
                at(self.counts), at(self.sums), grid_dim=1, block_dim=WARP_SIZE
            )
            self.actor_opt.zero_grad["gpu"](self.actor, c)
            call_forward["gpu", ROWS](
                self.actor, TensorRefs[1](self.rx), self.ry, c
            )
            c.enqueue_function[actor_error_k[ROWS, ACT]](
                at(self.ry), at(self.want), at(self.counts), at(self.sums),
                at(self.rgy), grid_dim=grid(ROWS * ACT), block_dim=TPB,
            )
            call_vjp["gpu", ROWS](
                self.actor, TensorRefs[1](self.rx), self.rgy,
                TensorRefs[1](self.rgx), c
            )
            self.actor_opt.step_captured(c)
        c.enqueue_function[follow_k](
            at(self.ema_arena.val), at(self.actor_opt.arena.val),
            at(self.sched), Int64(self.ema_arena.total),
            grid_dim=grid(self.ema_arena.total), block_dim=TPB,
        )

    def fit_critic(mut self) raises:
        var c = self.ctx
        comptime ROWS = Self.ROWS
        comptime MB = Self.MINIBATCH
        var n = self.cfg.epochs * ROWS
        c.enqueue_function[keys_k](
            self._keys(), Int64(n),
            self.tick_ptr(), self.key,
            Int64(self._draw_order()), grid_dim=grid(n), block_dim=TPB,
        )
        c.enqueue_function[order_k[ROWS]](
            self._keys(),
            self._order(), Int64(n),
            grid_dim=grid(n), block_dim=TPB,
        )
        for e in range(self.cfg.epochs):
            for m in range(Self.MINIBATCHES):
                c.enqueue_function[batch_k[MB, Self.OBS]](
                    at(self.pre), at(self.td),
                    self._order(), at(self.rx),
                    at(self.want), at(self.mean), at(self.var_),
                    F(self.cfg.obs_clip), Int64(e * ROWS + m * MB),
                    grid_dim=grid(MB), block_dim=TPB,
                )
                self.critic_opt.zero_grad["gpu"](self.critic, c)
                call_forward["gpu", MB](
                    self.critic, TensorRefs[1](self.rx), self.ry, c
                )
                c.enqueue_function[critic_error_k[MB]](
                    at(self.ry), at(self.want), at(self.rgy), at(self.err),
                    Int64(m * MB if e == 0 else -1),
                    grid_dim=grid(MB), block_dim=TPB,
                )
                call_vjp["gpu", MB](
                    self.critic, TensorRefs[1](self.rx), self.rgy,
                    TensorRefs[1](self.rgx), c
                )
                self.critic_opt.clip_grads_device["gpu"](
                    self.critic, F(self.cfg.max_grad_norm), c
                )
                self.critic_opt.step_captured(c)

    def _draw_order(self) -> Int:
        return Self.DRAW_PICK + self.cfg.regressions * Self.ROWS

    def _draws(self) -> Int:
        """An update's, with the noise's: two normals a draw at least."""
        return self._draw_order() + self.cfg.epochs * Self.ROWS + (
            Self.ROWS * Self.ACT
        )

    def close(mut self) raises:
        """The statistics, the log and the counter of draws."""
        var c = self.ctx
        c.enqueue_function[norm_k[Self.ROWS, Self.OBS]](
            at(self.pre), at(self.mean), at(self.var_), at(self.count),
            grid_dim=Self.OBS, block_dim=WARP_SIZE,
        )
        c.enqueue_function[log_k[Self.N, Self.ROWS]](
            at(self.reward), at(self.dead), at(self.bad), at(self.resid),
            at(self.td), at(self.err), at(self.sums), at(self.log),
            grid_dim=1, block_dim=WARP_SIZE,
        )
        c.enqueue_function[advance_k](
            self.tick_ptr(), UInt64(self._draws()),
            grid_dim=1, block_dim=1,
        )

    def _left(self, floor: Float64) -> Float64:
        return self.cfg.cosine(floor, self.updates, self.total_updates)

    def schedule(mut self) raises:
        """What changes from an update to the next, written to the device."""
        var s = self.sched.dev.value()
        s.create_sub_buffer[DT](SCHED_STEP, 1).enqueue_fill(
            F(self.cfg.step * self._left(self.cfg.step_floor))
        )
        s.create_sub_buffer[DT](SCHED_FOLLOW, 1).enqueue_fill(
            F(self.cfg.follow(self.updates))
        )
        var rate = self._left(self.cfg.lr_floor)
        self.actor_opt.push_lr_device["gpu"](
            F(self.cfg.lr_actor * rate), self.ctx
        )
        self.critic_opt.push_lr_device["gpu"](
            F(self.cfg.lr_critic * rate), self.ctx
        )

    def update[
        USE_GRAPH: Bool = True
    ](mut self, mut env: Self.E, mut graph: Optional[CUDAGraph]) raises:
        """One update. `graph` must be empty at the first and the caller's to
        keep; the same trainer and env every time."""
        self.schedule()
        var c = self.ctx

        def body() capturing raises -> None:
            self.draw_noise()
            self.rollout(env)
            self.backward(env)
            self.targets()
            self.fit_actor()
            self.fit_critic()
            self.close()

        comptime if USE_GRAPH:
            maybe_capture_replay[body](graph, c)
        else:
            body()
        self.updates += 1

    # ── what it says ───────────────────────────────────────────────────────
    def flush_metrics[
        L: Logger = NoOpLogger
    ](
        mut self,
        logger: Optional[Pointer[L, MutAnyOrigin]] = None,
        step: Int = 0,
    ) raises -> NablaPOMetrics:
        """Waits for the device, reads the log and starts it again."""
        self.log.download(self.ctx)
        self.log.dev.value().enqueue_fill(0)
        self.ended.download(self.ctx)
        self.ended.dev.value().enqueue_fill(0)
        var total = F(0)
        var n = F(0)
        for w in range(Self.N):
            total += self.ended.data[2 * w]
            n += self.ended.data[2 * w + 1]
        var u = max(F(1), self.log.data[LOG_UPDATES])
        var m = NablaPOMetrics(
            reward_mean=LogScalar[DT](self.log.data[LOG_REWARD] / u),
            critic_loss=LogScalar[DT](self.log.data[LOG_ERROR] / u),
            explained_variance=LogScalar[DT](self.log.data[LOG_FIT]),
            grad_size_median=LogScalar[DT](self.log.data[LOG_MEDIAN]),
            grad_cut_frac=LogScalar[DT](self.log.data[LOG_CLIPPED]),
            action_step=LogScalar[DT](
                F(self.cfg.step * self._left(self.cfg.step_floor))
            ),
            lr=LogScalar[DT](
                F(self.cfg.lr_actor * self._left(self.cfg.lr_floor))
            ),
            physics_residual=LogScalar[DT](self.log.data[LOG_RESIDUAL]),
            bad_worlds=LogScalar[DT](self.log.data[LOG_BAD]),
            dead_worlds=LogScalar[DT](self.log.data[LOG_DEAD]),
            episode_return=LogScalar[DT](total / max(F(1), n)),
            episodes=LogScalar[DT](n),
        )
        if logger:
            log_bundle(logger.value()[], m, step)
        return m^

    # ── checkpoints ────────────────────────────────────────────────────────
    def save_state(mut self, path: String) raises:
        """One v3 file: the policy, its average, the critic, and as scalars the
        observations' statistics and the count of updates. Not Adam's averages:
        a resumed run warms them again."""
        self.mean.download(self.ctx)
        self.var_.download(self.ctx)
        self.count.download(self.ctx)
        var sc = CheckpointScalars()
        sc.set_int("updates", self.updates)
        sc.set("obs_count", Float64(self.count.data[0]))
        for i in range(Self.OBS):
            sc.set("obs_mean." + String(i), Float64(self.mean.data[i]))
            sc.set("obs_var." + String(i), Float64(self.var_.data[i]))
        save_params_multi["gpu"](
            path, Optional(self.ctx), False, self.actor, self.ema, self.critic,
            scalars=sc,
        )

    def load_state(mut self, path: String) raises:
        var sc = load_params_multi["gpu"](
            path, Optional(self.ctx), self.actor, self.ema, self.critic
        )
        if not sc.has("obs_var." + String(Self.OBS - 1)) or sc.has(
            "obs_var." + String(Self.OBS)
        ):
            raise Error("not a NablaPO checkpoint for this observation: " + path)
        self.updates = sc.get_int("updates", 0)
        self.set_stats(sc)

    def set_stats(mut self, sc: CheckpointScalars) raises:
        var mean = List[F]()
        var var_ = List[F]()
        for i in range(Self.OBS):
            mean.append(F(sc.get("obs_mean." + String(i), 0)))
            var_.append(F(sc.get("obs_var." + String(i), 1)))
        self.mean.data = mean^
        self.var_.data = var_^
        self.count.data = List[F](
            length=Self.OBS, fill=F(sc.get("obs_count", 1e-4))
        )
        self.mean.upload_resident(self.ctx)
        self.var_.upload_resident(self.ctx)
        self.count.upload_resident(self.ctx)
        self.ctx.synchronize()

    def greedy_action(
        mut self, ref obs: List[F], mut action: List[F]
    ) raises:
        """The averaged policy's answer to one raw observation, on the host."""
        self.mean.download(self.ctx)
        self.var_.download(self.ctx)
        var x = Tensor.alloc_gpu(self.ctx, Self.OBS)
        var y = Tensor.alloc_gpu(self.ctx, Self.ACT)
        var row = List[F](capacity=Self.OBS)
        for i in range(Self.OBS):
            row.append(
                seen(
                    obs[i], i,
                    rebind[P](self.mean.data.unsafe_ptr()),
                    rebind[P](self.var_.data.unsafe_ptr()),
                    F(self.cfg.obs_clip),
                )
            )
        x.data = row^
        x.upload_resident(self.ctx)
        call_forward["gpu", 1](self.ema, TensorRefs[1](x), y, self.ctx)
        y.download(self.ctx)
        for j in range(Self.ACT):
            action[j] = max(
                -F(self.cfg.bound), min(F(self.cfg.bound), y.data[j])
            )


struct NablaPOEvaluator[EE: DiffBatchedEnv](Movable):
    """Whole episodes of the averaged policy without noise, one a world of an
    env of its own (HORIZON 1 is enough). A world that dies stops counting."""

    comptime N: Int = Self.EE.N_ENVS

    var ctx: DeviceContext
    var raw: Tensor
    var x: Tensor
    var y: Tensor
    var a: Tensor
    var reward: Tensor
    var after: Tensor
    var dead: Tensor
    var alive: Tensor
    var total: Tensor
    var graph: Optional[CUDAGraph]

    def __init__(out self, ctx: DeviceContext) raises:
        self.ctx = ctx
        self.raw = Tensor.alloc_gpu(ctx, Self.N * Self.EE.OBS_DIM)
        self.x = Tensor.alloc_gpu(ctx, Self.N * Self.EE.OBS_DIM)
        self.y = Tensor.alloc_gpu(ctx, Self.N * Self.EE.ACT_DIM)
        self.a = Tensor.alloc_gpu(ctx, Self.N * Self.EE.ACT_DIM)
        self.reward = Tensor.alloc_gpu(ctx, Self.N)
        self.after = Tensor.alloc_gpu(ctx, Self.N * Self.EE.OBS_DIM)
        self.dead = Tensor.alloc_gpu(ctx, Self.N)
        self.alive = Tensor.alloc_gpu(ctx, Self.N)
        self.total = Tensor.alloc_gpu(ctx, Self.N)
        self.graph = None

    def run[
        E: DiffBatchedEnv, ACTOR: Module, CRITIC: Module, MB: Int, //,
        USE_GRAPH: Bool = True,
    ](
        mut self, mut t: NablaPOTrainer[E, ACTOR, CRITIC, MB], mut env: Self.EE
    ) raises -> List[F]:
        """Each world's return. The same trainer and env every time."""
        comptime assert (
            Self.EE.OBS_DIM == E.OBS_DIM and Self.EE.ACT_DIM == E.ACT_DIM
        ), "not the env the policy was trained for"
        var c = self.ctx
        comptime N = Self.N
        comptime OBS = Self.EE.OBS_DIM
        comptime ACT = Self.EE.ACT_DIM
        self.alive.dev.value().enqueue_fill(1)
        self.total.dev.value().enqueue_fill(0)
        env.restart(
            at(self.alive), t.tick_ptr(), t.key + 2, 0
        )

        def body() capturing raises -> None:
            env.observe(0, at(self.raw))
            c.enqueue_function[see_k[N, OBS]](
                at(self.raw), at(self.x), at(t.mean), at(t.var_),
                F(t.cfg.obs_clip), grid_dim=grid(N * OBS), block_dim=TPB,
            )
            call_forward["gpu", N](t.ema, TensorRefs[1](self.x), self.y, c)
            c.enqueue_function[greedy_k[N, ACT]](
                at(self.y), at(self.a), F(t.cfg.bound),
                grid_dim=grid(N * ACT), block_dim=TPB,
            )
            env.step(
                0, at(self.a), at(self.reward), at(self.after), at(self.dead)
            )
            c.enqueue_function[tally_k[N]](
                at(self.reward), at(self.dead), at(self.alive), at(self.total),
                grid_dim=grid(N), block_dim=TPB,
            )

        for _ in range(Self.EE.MAX_STEPS):
            comptime if USE_GRAPH:
                maybe_capture_replay[body, VERBOSE=False](self.graph, c)
            else:
                body()
        self.total.download(c)
        return self.total.data.copy()
