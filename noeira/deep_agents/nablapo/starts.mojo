"""Where the worlds of a window start: `GoOn`, where the last one left them, or
`StateReplay`, anywhere the policy has been lately.

With long windows and few worlds, worlds that go on from a window to the next see
little of what the policy does, and all of it at the same time. The replay is
filled by worlds of its own, many and cheap: they only go forwards, under the
policy with more noise. After NablaPO's `core/collector.py`.
"""

from std.random.philox import Random as PhiloxRandom

from max.gpu.host import DeviceContext

from noeira.cuda import CUDAGraph, maybe_capture_replay
from noeira.nn.constants import DT, TPB
from noeira.nn.core.call import call_forward
from noeira.nn.core.module import Module
from noeira.nn.core.tensor import Tensor, TensorImpl
from noeira.nn.core.tensor_refs import TensorRefs
from noeira.nn.random.box_muller import box_muller_normal_gpu_dev

from ..training.diff_env import DiffBatchedEnv, P, PI, PU
from .kernels import F, _i, act_k, advance_k, ends, grid, scale_k, see_k


trait WindowStarts(Deinitable, Movable):
    comptime MOVES: Bool
    """Whether `place` does anything."""

    def begin(mut self) raises:
        """Before the first update."""
        ...

    def collect[
        ACTOR: Module, USE_GRAPH: Bool
    ](
        mut self, mut actor: ACTOR, mean: P, var_: P, clip: F, eps: F,
        bound: F, updates: Int,
    ) raises:
        """Before update number `updates`, outside of its graph."""
        ...

    def place[
        E: DiffBatchedEnv
    ](mut self, mut env: E, age: P, draw: PU, key: UInt64) raises:
        """Puts every world of `env` somewhere, and its `age` (control steps
        since its episode began) with it. A fixed sequence of launches."""
        ...

    def episodes(mut self) raises -> Tuple[F, F]:
        """The sum of the returns of the episodes that ended since the last
        call, and how many: of the replay's worlds, which play whole ones."""
        ...


struct GoOn(WindowStarts):
    comptime MOVES: Bool = False

    def __init__(out self):
        pass

    def begin(mut self) raises:
        pass

    def collect[
        ACTOR: Module, USE_GRAPH: Bool
    ](
        mut self, mut actor: ACTOR, mean: P, var_: P, clip: F, eps: F,
        bound: F, updates: Int,
    ) raises:
        pass

    def place[
        E: DiffBatchedEnv
    ](mut self, mut env: E, age: P, draw: PU, key: UInt64) raises:
        pass

    def episodes(mut self) raises -> Tuple[F, F]:
        return (F(0), F(0))


# ── the replay ──────────────────────────────────────────────────────────────
comptime _NEWEST = 0  # `ring`: the row written last, and how many are filled
comptime _FILLED = 1


def _turn_k(ring: PI, rows: Int32, keep: Int32):
    ring[unsafe_offset=_NEWEST] = (ring[unsafe_offset=_NEWEST] + 1) % rows
    ring[unsafe_offset=_FILLED] = min(ring[unsafe_offset=_FILLED] + 1, keep)


def _store_k[N: Int, DIM: Int](
    state: P, age: P, states: P, ages: P, ring: PI
):
    var e = _i()
    if e >= N * DIM:
        return
    var row = Int(ring[unsafe_offset=_NEWEST])
    states[unsafe_offset=row * N * DIM + e] = state[unsafe_offset=e]
    if e < N:
        ages[unsafe_offset=row * N + e] = age[unsafe_offset=e]


def _count_k[N: Int](
    reward: P, dead: P, over: P, done: P, age: P, ret: P, ended: P,
    episode: Int32,
):
    var w = _i()
    if w >= N:
        return
    ret[unsafe_offset=w] += reward[unsafe_offset=w]
    age[unsafe_offset=w] += 1
    var last = ends(
        dead[unsafe_offset=w], over[unsafe_offset=w], age[unsafe_offset=w],
        episode,
    )
    done[unsafe_offset=w] = F(1) if last else F(0)
    if last:
        ended[unsafe_offset=2 * w] += ret[unsafe_offset=w]
        ended[unsafe_offset=2 * w + 1] += 1
        ret[unsafe_offset=w] = 0
        age[unsafe_offset=w] = 0


def _pick_k[N: Int, WORLDS: Int, RING: Int](
    ages: P, ring: PI, pick: PI, age: P, draw: PU, key: UInt64
):
    var w = _i()
    if w >= N:
        return
    var rng = PhiloxRandom(
        seed=key, offset=draw[unsafe_offset=0] + UInt64(w)
    )
    var u = rng.step()
    var back = Int(u[0] % UInt32(ring[unsafe_offset=_FILLED]))
    var row = (Int(ring[unsafe_offset=_NEWEST]) - back + RING) % RING
    var place = row * WORLDS + Int(u[1] % UInt32(WORLDS))
    pick[unsafe_offset=w] = Int32(place)
    age[unsafe_offset=w] = ages[unsafe_offset=place]


struct StateReplay[CE: DiffBatchedEnv, KEEP: Int, WINDOWS: Int](WindowStarts):
    """The last KEEP states of each of CE's worlds (HORIZON 1 is enough), drawn
    from uniformly. WINDOWS: the worlds to place."""

    comptime MOVES: Bool = True
    comptime N: Int = Self.CE.N_ENVS
    comptime DIM: Int = Self.CE.STATE_DIM
    comptime OBS: Int = Self.CE.OBS_DIM
    comptime ACT: Int = Self.CE.ACT_DIM
    comptime RING: Int = Self.KEEP + Self.CE.STATE_BACK

    var ctx: DeviceContext[]
    var env: Self.CE
    var steps: Float64
    """Control steps before an update, on average."""
    var noise: Float64
    var key: UInt64
    var tick: TensorImpl[DType.uint64]
    var ring: TensorImpl[DType.int32]
    var pick: TensorImpl[DType.int32]
    var states: Tensor
    var ages: Tensor
    var state: Tensor
    var age: Tensor
    var ret: Tensor
    var ended: Tensor
    var raw: Tensor
    var x: Tensor
    var y: Tensor
    var draws: Tensor
    var a_pi: Tensor
    var a: Tensor
    var reward: Tensor
    var after: Tensor
    var dead: Tensor
    var over: Tensor  # the env's `closed`: zeros, if it never closes one
    var done: Tensor
    var graph: Optional[CUDAGraph]

    def __init__(
        out self, ctx: DeviceContext[], var env: Self.CE, seed: Int = 1,
        steps: Float64 = 2.5, noise: Float64 = 0.1,
    ) raises:
        comptime assert Self.DIM > 0, "StateReplay: the env cannot save its state"
        comptime N = Self.N
        self.ctx = ctx
        self.env = env^
        self.steps = steps
        self.noise = noise
        self.key = UInt64(seed) * 0x9E3779B97F4A7C15 + 0x5EED
        self.tick = TensorImpl[DType.uint64].alloc_gpu(ctx, 1)
        self.ring = TensorImpl[DType.int32].alloc_gpu(ctx, 2)
        self.pick = TensorImpl[DType.int32].alloc_gpu(ctx, Self.WINDOWS)
        self.states = Tensor.alloc_gpu(ctx, Self.RING * N * Self.DIM)
        self.ages = Tensor.alloc_gpu(ctx, Self.RING * N)
        self.state = Tensor.alloc_gpu(ctx, N * Self.DIM)
        self.age = Tensor.alloc_gpu(ctx, N)
        self.ret = Tensor.alloc_gpu(ctx, N)
        self.ended = Tensor.alloc_gpu(ctx, 2 * N)
        self.raw = Tensor.alloc_gpu(ctx, N * Self.OBS)
        self.x = Tensor.alloc_gpu(ctx, N * Self.OBS)
        self.y = Tensor.alloc_gpu(ctx, N * Self.ACT)
        self.draws = Tensor.alloc_gpu(ctx, N * Self.ACT)
        self.a_pi = Tensor.alloc_gpu(ctx, N * Self.ACT)
        self.a = Tensor.alloc_gpu(ctx, N * Self.ACT)
        self.reward = Tensor.alloc_gpu(ctx, N)
        self.after = Tensor.alloc_gpu(ctx, N * Self.CE.CRITIC_DIM)
        self.dead = Tensor.alloc_gpu(ctx, N)
        self.over = Tensor.alloc_gpu(ctx, N)
        self.over.dev.value().enqueue_fill(0)
        self.done = Tensor.alloc_gpu(ctx, N)
        self.graph = None
        self.tick.dev.value().enqueue_fill(0)
        self.ret.dev.value().enqueue_fill(0)
        self.ended.dev.value().enqueue_fill(0)

    @staticmethod
    def _p(mut t: Tensor) -> P:
        return rebind[P](t.dev.value().unsafe_ptr())

    @staticmethod
    def _n(mut t: TensorImpl[DType.int32]) -> PI:
        return rebind[PI](t.dev.value().unsafe_ptr())

    def _tick(mut self) -> PU:
        return rebind[PU](self.tick.dev.value().unsafe_ptr())

    def _store(mut self) raises:
        """The worlds as they are, in the next row."""
        self.ctx.enqueue_function[_turn_k](
            Self._n(self.ring), Int32(Self.RING), Int32(Self.KEEP),
            grid_dim=1, block_dim=1,
        )
        self.env.save_state(Self._p(self.state))
        self.ctx.enqueue_function[_store_k[Self.N, Self.DIM]](
            Self._p(self.state), Self._p(self.age), Self._p(self.states),
            Self._p(self.ages), Self._n(self.ring),
            grid_dim=grid(Self.N * Self.DIM), block_dim=TPB,
        )

    def begin(mut self) raises:
        """Every world begins an episode, at ages drawn over its length."""
        self.done.dev.value().enqueue_fill(1)
        self.env.restart(Self._p(self.done), self._tick(), self.key + 1, 0)
        var age = List[F](capacity=Self.N)
        for w in range(Self.N):
            age.append(F(w * Self.CE.MAX_STEPS // Self.N))
        self.age.data = age^
        self.age.upload_resident(self.ctx)
        self.ring.dev.value().enqueue_fill(0)
        self._store()
        self.ctx.synchronize()

    def collect[
        ACTOR: Module, USE_GRAPH: Bool
    ](
        mut self, mut actor: ACTOR, mean: P, var_: P, clip: F, eps: F,
        bound: F, updates: Int,
    ) raises:
        comptime assert (
            ACTOR.IN_DIMS[0] == Self.OBS and ACTOR.OUT_DIM == Self.ACT
        ), "StateReplay: not the env the policy is for"
        comptime N = Self.N
        comptime ALL = Self.N * Self.ACT
        var c = self.ctx

        def body() raises {imm, mut self, mut actor} -> None:
            self.env.observe(Self._p(self.raw))
            c.enqueue_function[see_k[N, Self.OBS]](
                Self._p(self.raw), Self._p(self.x), mean, var_, clip, eps,
                grid_dim=grid(N * Self.OBS), block_dim=TPB,
            )
            call_forward["gpu", N](actor, TensorRefs[1](self.x), self.y, c)
            box_muller_normal_gpu_dev[ALL](
                c, Self._p(self.draws), self.key, self.tick.tt["gpu", 1]()
            )
            c.enqueue_function[scale_k](
                Self._p(self.draws), F(self.noise), Int64(ALL),
                grid_dim=grid(ALL), block_dim=TPB,
            )
            c.enqueue_function[act_k[N, Self.ACT]](
                Self._p(self.y), Self._p(self.draws), Self._p(self.a_pi),
                Self._p(self.a), bound, grid_dim=grid(ALL), block_dim=TPB,
            )
            self.env.step(
                0, Self._p(self.a), Self._p(self.reward), Self._p(self.after),
                Self._p(self.dead),
            )
            comptime if Self.CE.CLOSES:
                self.env.closed(0, Self._p(self.over))
            c.enqueue_function[_count_k[N]](
                Self._p(self.reward), Self._p(self.dead), Self._p(self.over),
                Self._p(self.done), Self._p(self.age), Self._p(self.ret),
                Self._p(self.ended), Int32(Self.CE.MAX_STEPS),
                grid_dim=grid(N), block_dim=TPB,
            )
            self.env.restart(Self._p(self.done), self._tick(), self.key + 1, 0)
            self._store()
            c.enqueue_function[advance_k](
                self._tick(), UInt64(ALL + N), grid_dim=1, block_dim=1
            )

        var first = Int(self.steps * Float64(updates))
        for _ in range(first, Int(self.steps * Float64(updates + 1))):
            comptime if USE_GRAPH:
                # The closure captures `self` mutably, so the graph slot is moved
                # out for the call rather than passed as a field of `self`.
                var g = Optional[CUDAGraph](None)
                if self.graph:
                    g = Optional[CUDAGraph](self.graph.take())
                maybe_capture_replay[VERBOSE=False](g, c, body)
                self.graph = g^
            else:
                body()

    def place[
        E: DiffBatchedEnv
    ](mut self, mut env: E, age: P, draw: PU, key: UInt64) raises:
        comptime assert E.N_ENVS == Self.WINDOWS, "StateReplay: WINDOWS"
        comptime assert (
            E.STATE_DIM == Self.DIM and E.STATE_BACK == Self.CE.STATE_BACK
        ), "StateReplay: the two envs do not have the same state"
        self.ctx.enqueue_function[_pick_k[Self.WINDOWS, Self.N, Self.RING]](
            Self._p(self.ages), Self._n(self.ring), Self._n(self.pick), age,
            draw, key, grid_dim=grid(Self.WINDOWS), block_dim=TPB,
        )
        env.load_state[Self.RING, Self.N](
            Self._p(self.states), Self._n(self.pick)
        )

    def episodes(mut self) raises -> Tuple[F, F]:
        self.ended.download(self.ctx)
        self.ended.dev.value().enqueue_fill(0)
        var total = F(0)
        var n = F(0)
        for w in range(Self.N):
            total += self.ended.data[2 * w]
            n += self.ended.data[2 * w + 1]
        return (total, n)
