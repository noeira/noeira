"""∇PO on HalfCheetah, on the CPU with float64 physics: the reference that
`test_nablapo_gpu.mojo` holds `noeira/deep_agents/nablapo` against, and the
learning test of `noeira/physics3d/adjoint`. Use the agent to train.

One update (after ∇PO, github.com NablaPO, its benchmark configuration):

  1. WORLDS worlds go on for HORIZON control steps under the policy plus noise.
     The window's return: discounted rewards, then the critic's value of the
     last state (and of the state an episode was cut at).
  2. Back through the window: critic, reward, physics (`EulerVJP`, 5 substeps
     a control step), observation and policy. It gives dJ/da for each action.
  3. Each of those is cut at 3 times the median size, all are scaled to a
     root-mean-square step of 0.1, and the policy is regressed onto
     `action + step` for `regressions` Adam steps.
  4. The critic is fitted to the window's TD(lambda) returns.

The policy that is evaluated is a running average of the trained one.

    pixi run mojo build -I . -D WORLDS=64 \\
        tests/deep_agents/nablapo/host_learner.mojo -o host_learner
    ./host_learner train [seed=1] [env_steps=600000] [name=value ...]  # Settings
    ./host_learner check [seed=1] [updates before=20]   # dJ/da against differences
"""

from std.math import abs, cos, isfinite, pi, sqrt
from std.random import randn_float64, random_float64, random_si64, seed
from std.sys import argv
from std.sys.defines import get_defined_int
from std.time import perf_counter_ns

from max.algorithm import parallelize
from max.gpu.host import DeviceContext

from noeira.core.utils.shuffle import shuffle_indices
from noeira.envs.half_cheetah import HalfCheetahConfig, HalfCheetahModel
from noeira.envs.phyics3d_env import Phyics3dEnv
from noeira.nn.combinators.init_with import InitWith
from noeira.nn.combinators.sequential import Sequential
from noeira.nn.constants import DT
from noeira.nn.core.initializer import Kaiming, ScaledKaiming
from noeira.nn.core.ptr import mptr
from noeira.nn.core.tensor import Tensor
from noeira.nn.core.tensor_refs import TensorRefs
from noeira.nn.optimizer.adam import Adam
from noeira.nn.primitives.linear import Linear
from noeira.nn.primitives.silu import SiLU
from noeira.physics3d.adjoint.actuation import actuation_vjp
from noeira.physics3d.adjoint.euler import EulerVJP
from noeira.physics3d.fields.scratch_pool import scratch_pool

comptime PT = DType.float64
comptime S = Scalar[PT]
comptime F = Scalar[DT]

comptime WORLDS = get_defined_int["WORLDS", 64]()
comptime HORIZON = get_defined_int["HORIZON", 8]()
comptime THREADS = get_defined_int["THREADS", 6]()
comptime MINIBATCHES = 4
comptime ROWS = WORLDS * HORIZON
comptime MB = ROWS // MINIBATCHES
comptime EVAL_WORLDS = 10

comptime NQ = HalfCheetahModel.NQ
comptime NV = HalfCheetahModel.NV
comptime OBS = HalfCheetahConfig.OBS_DIM
comptime ACT = HalfCheetahConfig.ACTION_DIM
comptime SUB = HalfCheetahConfig.FRAME_SKIP
comptime REC = NQ + 2 * NV  # qpos, qvel, the solver's accelerations
comptime EPISODE = HalfCheetahConfig.MAX_STEPS

comptime GAMMA = S(0.99)
comptime BOUND = S(1.0 - 1e-4)


struct Settings(Copyable, Movable):
    """`name=value` on the command line."""

    var lam: Float64
    var noise: Float64
    var clip: Float64
    var step: Float64  # the targets' root-mean-square step
    var step_floor: Float64  # what the schedule leaves of it at the end
    var lr_actor: Float64
    var lr_critic: Float64
    var lr_floor: Float64
    var ema: Float64
    var regressions: Int
    var epochs: Int
    var evals: Int

    def __init__(out self):
        self.lam = 0.95
        self.noise = 0.2
        self.clip = 3.0
        self.step = 0.1
        self.step_floor = 0.3
        self.lr_actor = 6e-4
        self.lr_critic = 2e-4
        self.lr_floor = 0.1
        self.ema = 0.999
        self.regressions = 8
        self.epochs = 5
        self.evals = 24

    def take(mut self, arg: String) raises:
        var cut = arg.split("=")
        if len(cut) != 2:
            raise Error("not name=value: " + arg)
        var k = String(cut[0])
        var x = Float64(String(cut[1]))
        if k == "lam": self.lam = x
        elif k == "noise": self.noise = x
        elif k == "clip": self.clip = x
        elif k == "step": self.step = x
        elif k == "step_floor": self.step_floor = x
        elif k == "lr_actor": self.lr_actor = x
        elif k == "lr_critic": self.lr_critic = x
        elif k == "lr_floor": self.lr_floor = x
        elif k == "ema": self.ema = x
        elif k == "regressions": self.regressions = Int(x)
        elif k == "epochs": self.epochs = Int(x)
        elif k == "evals": self.evals = Int(x)
        else: raise Error("no setting named " + k)

    def cosine(self, floor: Float64, updates: Int, total: Int) -> Float64:
        """What is left of a rate after `updates` of `total`: 1 down to `floor`."""
        var f = min(1.0, Float64(updates) / Float64(total))
        return floor + (1 - floor) * 0.5 * (1 + cos(pi * f))

    def follow(self, updates: Int) -> Float64:
        """How far the averaged policy goes to the trained one in an update."""
        var n = Float64(updates)
        return 1 - min(self.ema, (1 + n) / (10 + n))


comptime EnvT = Phyics3dEnv[
    HalfCheetahModel, HalfCheetahConfig, PT, TERMINATE_ON_UNHEALTHY=False
]
comptime ActorNet = Sequential[
    Linear[OBS, 256], SiLU[256],
    Linear[256, 256], SiLU[256],
    Linear[256, 256], SiLU[256],
    InitWith[Linear[256, ACT], ScaledKaiming[1, 100]],
]
comptime CriticNet = Sequential[
    Linear[OBS, 256], SiLU[256],
    Linear[256, 128], SiLU[128],
    InitWith[Linear[128, 1], ScaledKaiming[1, 100]],
]
comptime P64 = Pointer[S, MutAnyOrigin]


def _at[T: Movable & Deinitable](
    mut x: List[T]
) -> Pointer[T, MutAnyOrigin]:
    """`mptr` for a list of anything: the threads write different elements."""
    return x.unsafe_ptr().unsafe_bitcast[T]().as_unsafe_any_origin()


def _clamp(x: S, b: S) -> S:
    return max(-b, min(b, x))


struct Engine(Movable):
    """One thread's simulator: takes a world's state, gives it back."""

    var env: EnvT
    var back: EulerVJP[PT, EnvT.MD]
    var u: List[Float64]
    var acc: List[S]
    var residual: S  # the worst met
    var failures: Int

    def __init__(out self, ctx: DeviceContext[]) raises:
        self.env = EnvT(ctx)
        self.back = EulerVJP[PT, EnvT.MD](self.env.d.dims)
        self.u = List[Float64](length=ACT, fill=0)
        self.acc = List[S](length=NV, fill=0)
        self.residual = 0
        self.failures = 0

    def _motors(mut self):
        HalfCheetahModel.apply_actions(
            self.env.sf, self.env.d, self.u, self.env.act
        )

    def forward(
        mut self, q: P64, v: P64, warm: P64, u: P64, tape: P64, record: Bool
    ) raises:
        """One control step in place; with `record`, SUB records on `tape`."""
        ref d = self.env.d
        for i in range(NQ):
            d.qpos.data[i] = q[unsafe_offset=i]
        for i in range(NV):
            d.qvel.data[i] = v[unsafe_offset=i]
            d.qacc_warmstart.data[i] = warm[unsafe_offset=i]
        for i in range(ACT):
            self.u[i] = Float64(u[unsafe_offset=i])
        for k in range(SUB):
            if record:
                for i in range(NQ):
                    tape[unsafe_offset=k * REC + i] = self.env.d.qpos.data[i]
                for i in range(NV):
                    tape[unsafe_offset=k * REC + NQ + i] = self.env.d.qvel.data[i]
            self._motors()
            self.env.integ_euler.step["cpu"](self.env.d, self.env.mf)
            if record:
                for i in range(NV):
                    tape[unsafe_offset=k * REC + NQ + NV + i] = (
                        self.env.d.qacc_warmstart.data[i]
                    )
        for i in range(NQ):
            q[unsafe_offset=i] = self.env.d.qpos.data[i]
        for i in range(NV):
            v[unsafe_offset=i] = self.env.d.qvel.data[i]
            warm[unsafe_offset=i] = self.env.d.qacc_warmstart.data[i]

    def backward(mut self, tape: P64, u: P64, lam: P64, g_u: P64) raises:
        """`lam` (qpos then qvel): from the state after the control step to the
        state before it. `g_u`: the control's cotangent, written. Every joint
        here is a slide or a hinge, so a position's cotangent and a dof's are
        the same numbers."""
        comptime assert NQ == NV, "a quaternion needs qpos_to_tangent"
        var g_q = List[S](length=NV, fill=0)
        var g_v = List[S](length=NV, fill=0)
        var g = List[S](length=ACT, fill=0)
        for i in range(NV):
            g_q[i] = lam[unsafe_offset=i]
            g_v[i] = lam[unsafe_offset=NV + i]
        for i in range(ACT):
            self.u[i] = Float64(u[unsafe_offset=i])
            g_u[unsafe_offset=i] = 0
        for k in range(SUB - 1, -1, -1):
            for i in range(NQ):
                self.env.d.qpos.data[i] = tape[unsafe_offset=k * REC + i]
            for i in range(NV):
                self.env.d.qvel.data[i] = tape[unsafe_offset=k * REC + NQ + i]
                self.acc[i] = tape[unsafe_offset=k * REC + NQ + NV + i]
            self._motors()
            self.back.vjp(
                self.env.d, self.env.mf, self.acc, g_q, g_v, tolerance=1e-3
            )
            self.residual = max(self.residual, self.back.residual)
            for i in range(NV):
                g_q[i] = self.back.g_q[i]
                g_v[i] = self.back.g_v[i]
            actuation_vjp[PT](
                self.env.sf,
                tape.unsafe_offset(k * REC),
                tape.unsafe_offset(k * REC + NQ), u,
                mptr(self.back.g_tau.unsafe_ptr()),
                mptr(g_q.unsafe_ptr()), mptr(g_v.unsafe_ptr()),
                mptr(g.unsafe_ptr()),
            )
            for i in range(ACT):
                g_u[unsafe_offset=i] += g[i]
        for i in range(NV):
            lam[unsafe_offset=i] = g_q[i]
            lam[unsafe_offset=NV + i] = g_v[i]


struct Norm(Movable):
    """Exact running mean and variance of the observations."""

    var mean: List[S]
    var var_: List[S]
    var count: S

    def __init__(out self):
        self.mean = List[S](length=OBS, fill=0)
        self.var_ = List[S](length=OBS, fill=1)
        self.count = 1e-4

    def scale(self, i: Int) -> S:
        return 1 / sqrt(self.var_[i] + 1e-8)

    def apply(self, raw: S, i: Int) -> F:
        return F(_clamp((raw - self.mean[i]) * self.scale(i), 10))

    def slope(self, raw: S, i: Int) -> S:
        var k = self.scale(i)
        return k if abs((raw - self.mean[i]) * k) < 10 else S(0)

    def update(mut self, x: List[S], rows: Int):
        var n = S(rows)
        var tot = self.count + n
        for i in range(OBS):
            var m = S(0)
            for r in range(rows):
                m += x[r * OBS + i]
            m /= n
            var w = S(0)
            for r in range(rows):
                w += (x[r * OBS + i] - m) ** 2
            w /= n
            var d = m - self.mean[i]
            self.mean[i] += d * n / tot
            self.var_[i] = (
                self.var_[i] * self.count + w * n + d * d * self.count * n / tot
            ) / tot
        self.count = tot


def _median(var x: List[S]) -> S:
    sort(x)
    var n = len(x)
    if n == 0:
        return 0
    return x[n // 2] if n % 2 == 1 else (x[n // 2 - 1] + x[n // 2]) / 2


def _zeros(n: Int) -> List[S]:
    return List[S](length=n, fill=0)


struct Learner(Movable):
    var set: Settings
    var engines: List[Engine]
    var actor: ActorNet
    var ema: ActorNet
    var critic: CriticNet
    var actor_opt: Adam
    var critic_opt: Adam
    var norm: Norm
    var updates: Int
    var total_updates: Int

    # the worlds
    var q: List[S]
    var v: List[S]
    var warm: List[S]
    var age: List[Int]
    var ret: List[S]
    var finished: List[S]  # returns of the episodes that ended

    # one window, [HORIZON, WORLDS, ...]
    var tape: List[S]
    var noise: List[S]
    var a_pi: List[S]
    var a: List[S]
    var reward: List[S]
    var done: List[Bool]
    var dead: List[Bool]
    var weight: List[S]  # the discount at the step
    var pre: List[S]
    var post: List[S]
    var v2: List[S]
    var ret_w: List[S]  # each world's J
    var g_a: List[S]
    var bad: List[Bool]  # a world whose backward pass failed
    var target: List[S]  # the policy's, [ROWS, ACT]
    var td: List[S]  # the critic's, [ROWS]
    # the rows of every batch, for a test that chooses them; drawn if empty
    var picks: List[Int]  # [regressions, ROWS]
    var orders: List[Int]  # [epochs, ROWS]

    # what the last update saw
    var med: S
    var clipped: S
    var explained: S
    var clock: List[Float64]

    def __init__(out self, total_updates: Int, var settings: Settings) raises:
        self.set = settings^
        var ctx = DeviceContext()
        _ = scratch_pool()  # its key is made on the main thread
        self.engines = List[Engine]()
        for _ in range(THREADS):
            self.engines.append(Engine(ctx))
        self.actor = ActorNet.make["cpu", Kaiming]()
        self.ema = ActorNet.make["cpu", Kaiming]()
        self.ema.polyak_from["cpu"](self.actor, 1.0, None)
        self.critic = CriticNet.make["cpu", Kaiming]()
        self.actor_opt = Adam(lr=F(self.set.lr_actor), beta2=0.95)
        self.critic_opt = Adam(lr=F(self.set.lr_critic), beta2=0.95)
        self.norm = Norm()
        self.updates = 0
        self.total_updates = total_updates
        self.q = _zeros(WORLDS * NQ)
        self.v = _zeros(WORLDS * NV)
        self.warm = _zeros(WORLDS * NV)
        self.age = List[Int](length=WORLDS, fill=0)
        self.ret = _zeros(WORLDS)
        self.finished = List[S]()
        self.tape = _zeros(ROWS * SUB * REC)
        self.noise = _zeros(ROWS * ACT)
        self.a_pi = _zeros(ROWS * ACT)
        self.a = _zeros(ROWS * ACT)
        self.reward = _zeros(ROWS)
        self.done = List[Bool](length=ROWS, fill=False)
        self.dead = List[Bool](length=ROWS, fill=False)
        self.weight = _zeros(ROWS)
        self.pre = _zeros(ROWS * OBS)
        self.post = _zeros(ROWS * OBS)
        self.v2 = _zeros(ROWS)
        self.ret_w = _zeros(WORLDS)
        self.g_a = _zeros(ROWS * ACT)
        self.bad = List[Bool](length=WORLDS, fill=False)
        self.target = _zeros(ROWS * ACT)
        self.td = _zeros(ROWS)
        self.picks = List[Int]()
        self.orders = List[Int]()
        self.med = 0
        self.clipped = 0
        self.explained = 0
        self.clock = List[Float64](length=4, fill=0)
        for w in range(WORLDS):
            self._reset(w)
            # not all cut at the same time
            self.age[w] = w * EPISODE // WORLDS

    def _reset(mut self, w: Int) raises:
        """The env's own reset."""
        _ = self.engines[0].env.reset()
        for i in range(NQ):
            self.q[w * NQ + i] = self.engines[0].env.d.qpos.data[i]
        for i in range(NV):
            self.v[w * NV + i] = self.engines[0].env.d.qvel.data[i]
            self.warm[w * NV + i] = 0
        self.age[w] = 0
        self.ret[w] = 0

    def _fraction(self, floor: Float64) -> Float64:
        return self.set.cosine(floor, self.updates, self.total_updates)

    def draw_noise(mut self):
        for i in range(ROWS * ACT):
            self.noise[i] = S(self.set.noise) * S(randn_float64())

    # ── forward ────────────────────────────────────────────────────────────
    def rollout(mut self, resets: Bool = True) raises:
        """One window from `q`, `v` under `noise`."""
        var x = Tensor.alloc(WORLDS * OBS)
        var y = Tensor.alloc(WORLDS * ACT)
        var val = Tensor.alloc(WORLDS)
        var gam = List[S](length=WORLDS, fill=1)
        for w in range(WORLDS):
            self.ret_w[w] = 0
            self.bad[w] = False
        comptime dt = HalfCheetahModel.TIMESTEP * Float64(SUB)
        for t in range(HORIZON):
            for w in range(WORLDS):
                for i in range(OBS):
                    var raw = (
                        self.q[w * NQ + 1 + i] if i < NQ - 1
                        else self.v[w * NV + i - (NQ - 1)]
                    )
                    self.pre[(t * WORLDS + w) * OBS + i] = raw
                    x.data[w * OBS + i] = self.norm.apply(raw, i)
            self.actor.forward["cpu", WORLDS](TensorRefs[1](x), y)
            for w in range(WORLDS):
                for j in range(ACT):
                    var o = (t * WORLDS + w) * ACT + j
                    self.a_pi[o] = S(y.data[w * ACT + j])
                    self.a[o] = _clamp(self.a_pi[o] + self.noise[o], BOUND)
            var before = List[S](length=WORLDS, fill=0)
            for w in range(WORLDS):
                before[w] = self.q[w * NQ]
            self._physics(t)
            for w in range(WORLDS):
                var r = t * WORLDS + w
                var cost = S(0)
                for j in range(ACT):
                    cost += self.a[r * ACT + j] ** 2
                self.reward[r] = (self.q[w * NQ] - before[w]) / S(dt) - (
                    S(HalfCheetahConfig.CTRL_COST_WEIGHT) * cost
                )
                var ok = isfinite(self.reward[r])
                for i in range(OBS):
                    var raw = (
                        self.q[w * NQ + 1 + i] if i < NQ - 1
                        else self.v[w * NV + i - (NQ - 1)]
                    )
                    ok = ok and isfinite(raw)
                    self.post[r * OBS + i] = raw
                if not ok:
                    self.reward[r] = 0
                    self.bad[w] = True
                    for i in range(OBS):
                        self.post[r * OBS + i] = 0
                self.dead[r] = not ok
                self.age[w] += 1
                self.done[r] = self.dead[r] or self.age[w] >= EPISODE
                for i in range(OBS):
                    x.data[w * OBS + i] = self.norm.apply(
                        self.post[r * OBS + i], i
                    )
            self.critic.forward["cpu", WORLDS](TensorRefs[1](x), val)
            for w in range(WORLDS):
                var r = t * WORLDS + w
                self.v2[r] = S(0) if self.dead[r] else S(val.data[w])
                self.weight[r] = gam[w]
                self.ret[w] += self.reward[r]
                self.ret_w[w] += gam[w] * self.reward[r]
                gam[w] *= GAMMA
                if self.done[r] or t == HORIZON - 1:
                    self.ret_w[w] += gam[w] * self.v2[r]
                if self.done[r]:
                    gam[w] = 1
                    if resets:
                        self.finished.append(self.ret[w])
                        self._reset(w)
        _ = x^

    def _physics(mut self, t: Int) raises:
        var eng = _at(self.engines)
        var q = mptr(self.q.unsafe_ptr())
        var v = mptr(self.v.unsafe_ptr())
        var warm = mptr(self.warm.unsafe_ptr())
        var a = mptr(self.a.unsafe_ptr())
        var tape = mptr(self.tape.unsafe_ptr())

        def one(k: Int) {imm}:
            for w in range(k, WORLDS, THREADS):
                var r = t * WORLDS + w
                try:
                    eng[unsafe_offset=k].forward(
                        q.unsafe_offset(w * NQ), v.unsafe_offset(w * NV), warm.unsafe_offset(w * NV), a.unsafe_offset(r * ACT),
                        tape.unsafe_offset(r * SUB * REC), True,
                    )
                except:
                    eng[unsafe_offset=k].failures += 1
                    q[unsafe_offset=w * NQ] = S(0) / S(0)  # seen as a dead world

        parallelize(one, THREADS)

    # ── backward ───────────────────────────────────────────────────────────
    def backward(mut self) raises:
        """`g_a`: dJ/da of every action of the window, later policy included."""
        var x = Tensor.alloc(WORLDS * OBS)
        var gx = Tensor.alloc(WORLDS * OBS)
        var y = Tensor.alloc(WORLDS * ACT)
        var gy = Tensor.alloc(WORLDS * ACT)
        var val = Tensor.alloc(WORLDS)
        var seed_v = Tensor.alloc(WORLDS)
        var lam = _zeros(WORLDS * 2 * NV)
        comptime dt = HalfCheetahModel.TIMESTEP * Float64(SUB)
        for t in range(HORIZON - 1, -1, -1):
            var ends = t == HORIZON - 1
            for w in range(WORLDS):
                ends = ends or self.done[t * WORLDS + w]
                for i in range(2 * NV):
                    lam[w * 2 * NV + i] *= GAMMA
            if ends:
                for w in range(WORLDS):
                    var r = t * WORLDS + w
                    seed_v.data[w] = 1
                    for i in range(OBS):
                        x.data[w * OBS + i] = self.norm.apply(
                            self.post[r * OBS + i], i
                        )
                self.critic.forward["cpu", WORLDS](TensorRefs[1](x), val)
                self.critic.vjp["cpu", WORLDS](
                    TensorRefs[1](x), seed_v, TensorRefs[1](gx)
                )
                for w in range(WORLDS):
                    var r = t * WORLDS + w
                    if not (self.done[r] or t == HORIZON - 1):
                        continue
                    lam[w * 2 * NV] = 0  # rootx is not observed
                    for i in range(OBS):
                        lam[w * 2 * NV + 1 + i] = S(0) if self.dead[r] else (
                            GAMMA * S(gx.data[w * OBS + i])
                            * self.norm.slope(self.post[r * OBS + i], i)
                        )
            for w in range(WORLDS):
                lam[w * 2 * NV] += 1 / S(dt)
            self._physics_back(t, lam)
            for w in range(WORLDS):
                var r = t * WORLDS + w
                lam[w * 2 * NV] -= 1 / S(dt)
                for j in range(ACT):
                    # the clamp passes the gradient unchanged
                    self.g_a[r * ACT + j] -= (
                        2 * S(HalfCheetahConfig.CTRL_COST_WEIGHT)
                        * self.a[r * ACT + j]
                    )
                var fine = not self.bad[w]
                for j in range(ACT):
                    fine = fine and isfinite(self.g_a[r * ACT + j])
                for i in range(2 * NV):
                    fine = fine and isfinite(lam[w * 2 * NV + i])
                if not fine:
                    self.bad[w] = True
                    for j in range(ACT):
                        self.g_a[r * ACT + j] = 0
                    for i in range(2 * NV):
                        lam[w * 2 * NV + i] = 0
                for j in range(ACT):
                    gy.data[w * ACT + j] = F(self.g_a[r * ACT + j])
                for i in range(OBS):
                    x.data[w * OBS + i] = self.norm.apply(
                        self.pre[r * OBS + i], i
                    )
            if t > 0:
                # its vjp reads what its LAST forward left: run that again
                self.actor.forward["cpu", WORLDS](TensorRefs[1](x), y)
                self.actor.vjp["cpu", WORLDS](
                    TensorRefs[1](x), gy, TensorRefs[1](gx)
                )
                for w in range(WORLDS):
                    for i in range(OBS):
                        lam[w * 2 * NV + 1 + i] += (
                            S(gx.data[w * OBS + i])
                            * self.norm.slope(
                                self.pre[(t * WORLDS + w) * OBS + i], i
                            )
                        )
        for r in range(ROWS):
            for j in range(ACT):
                self.g_a[r * ACT + j] *= self.weight[r]

    def _physics_back(mut self, t: Int, mut lam: List[S]) raises:
        var eng = _at(self.engines)
        var l = mptr(lam.unsafe_ptr())
        var a = mptr(self.a.unsafe_ptr())
        var g = mptr(self.g_a.unsafe_ptr())
        var tape = mptr(self.tape.unsafe_ptr())
        var bad = _at(self.bad)

        def one(k: Int) {imm}:
            for w in range(k, WORLDS, THREADS):
                var r = t * WORLDS + w
                if bad[unsafe_offset=w]:
                    continue
                try:
                    eng[unsafe_offset=k].backward(
                        tape.unsafe_offset(r * SUB * REC), a.unsafe_offset(r * ACT), l.unsafe_offset(w * 2 * NV),
                        g.unsafe_offset(r * ACT),
                    )
                except:
                    eng[unsafe_offset=k].failures += 1
                    bad[unsafe_offset=w] = True

        parallelize(one, THREADS)

    # ── learning ───────────────────────────────────────────────────────────
    def fit_actor(mut self) raises:
        var size = _zeros(ROWS)
        var live = List[S]()
        for r in range(ROWS):
            var s = S(0)
            for j in range(ACT):
                s += self.g_a[r * ACT + j] ** 2
            size[r] = sqrt(s)
            if size[r] > 0:
                live.append(size[r])
        var n_live = max(1, len(live))
        self.med = _median(live^)
        var cut = S(self.set.clip) * self.med
        var ss = S(0)
        var n_cut = 0
        for r in range(ROWS):
            if size[r] > cut:
                n_cut += 1
                for j in range(ACT):
                    self.g_a[r * ACT + j] *= cut / size[r]
            ss += min(size[r], cut) ** 2
        self.clipped = S(n_cut) / S(n_live)
        var eta = S(self.set.step) * S(self._fraction(self.set.step_floor)) / sqrt(
            ss / S(n_live * ACT) + 1e-30
        )
        var use = List[Bool](length=ROWS, fill=False)
        for r in range(ROWS):
            use[r] = size[r] > 0
            for j in range(ACT):
                var o = r * ACT + j
                self.target[o] = _clamp(
                    _clamp(self.a_pi[o], 1) + eta * self.g_a[o], 1
                )
                use[r] = use[r] or abs(self.a_pi[o]) > 1

        self.actor_opt.set_lr(F(self.set.lr_actor * self._fraction(self.set.lr_floor)))
        var x = Tensor.alloc(ROWS * OBS)
        var gx = Tensor.alloc(ROWS * OBS)
        var y = Tensor.alloc(ROWS * ACT)
        var gy = Tensor.alloc(ROWS * ACT)
        var pick = List[Int](length=ROWS, fill=0)
        for k in range(self.set.regressions):
            var n = 0
            for b in range(ROWS):
                var r = Int(random_si64(0, Int64(ROWS - 1)))
                if len(self.picks) > 0:
                    r = self.picks[k * ROWS + b]
                pick[b] = r
                n += Int(use[r])
                for i in range(OBS):
                    x.data[b * OBS + i] = self.norm.apply(
                        self.pre[r * OBS + i], i
                    )
            self.actor.zero_grad["cpu"](None)
            self.actor.forward["cpu", ROWS](TensorRefs[1](x), y)
            for b in range(ROWS):
                for j in range(ACT):
                    var err = S(y.data[b * ACT + j]) - (
                        self.target[pick[b] * ACT + j]
                    )
                    gy.data[b * ACT + j] = F(
                        2 * err / S(ACT * max(1, n))
                    ) if use[pick[b]] else F(0)
            self.actor.vjp["cpu", ROWS](
                TensorRefs[1](x), gy, TensorRefs[1](gx)
            )
            self.actor_opt.step["cpu"](self.actor)
        self.ema.polyak_from["cpu"](
            self.actor, F(self.set.follow(self.updates)), None
        )

    def fit_critic(mut self) raises:
        for w in range(WORLDS):
            var g = self.v2[(HORIZON - 1) * WORLDS + w]
            for t in range(HORIZON - 1, -1, -1):
                var r = t * WORLDS + w
                var later = self.v2[r] if self.done[r] else g
                g = self.reward[r] + GAMMA * (
                    (1 - S(self.set.lam)) * self.v2[r] + S(self.set.lam) * later
                ) * S(0 if self.dead[r] else 1)
                self.td[r] = g
        self.critic_opt.set_lr(F(self.set.lr_critic * self._fraction(self.set.lr_floor)))
        var x = Tensor.alloc(MB * OBS)
        var gx = Tensor.alloc(MB * OBS)
        var y = Tensor.alloc(MB)
        var gy = Tensor.alloc(MB)
        var order = List[Int](length=ROWS, fill=0)
        var se = S(0)
        for e in range(self.set.epochs):
            shuffle_indices(ROWS, order)
            if len(self.orders) > 0:
                for i in range(ROWS):
                    order[i] = self.orders[e * ROWS + i]
            for m in range(MINIBATCHES):
                for b in range(MB):
                    for i in range(OBS):
                        x.data[b * OBS + i] = self.norm.apply(
                            self.pre[order[m * MB + b] * OBS + i], i
                        )
                self.critic.zero_grad["cpu"](None)
                self.critic.forward["cpu", MB](TensorRefs[1](x), y)
                for b in range(MB):
                    var err = S(y.data[b]) - self.td[order[m * MB + b]]
                    if e == 0:
                        se += err * err
                    gy.data[b] = F(2 * err / S(MB))
                self.critic.vjp["cpu", MB](
                    TensorRefs[1](x), gy, TensorRefs[1](gx)
                )
                _ = self.critic_opt.clip_grads["cpu"](self.critic, 1.0)
                self.critic_opt.step["cpu"](self.critic)
        var mean = S(0)
        for r in range(ROWS):
            mean += self.td[r] / S(ROWS)
        var spread = S(0)
        for r in range(ROWS):
            spread += (self.td[r] - mean) ** 2
        self.explained = 1 - se / (spread + 1e-12)

    def update(mut self) raises:
        var t0 = perf_counter_ns()
        self.draw_noise()
        self.rollout()
        var t1 = perf_counter_ns()
        self.backward()
        var t2 = perf_counter_ns()
        self.fit_actor()
        var t3 = perf_counter_ns()
        self.fit_critic()
        self.norm.update(self.pre, ROWS)
        self.updates += 1
        var t4 = perf_counter_ns()
        self.clock[0] += Float64(t1 - t0) / 1e9
        self.clock[1] += Float64(t2 - t1) / 1e9
        self.clock[2] += Float64(t3 - t2) / 1e9
        self.clock[3] += Float64(t4 - t3) / 1e9

    # ── evaluation ─────────────────────────────────────────────────────────
    def evaluate(mut self, averaged: Bool) raises -> S:
        """Mean return of EVAL_WORLDS whole episodes, without noise."""
        var q = _zeros(EVAL_WORLDS * NQ)
        var v = _zeros(EVAL_WORLDS * NV)
        var warm = _zeros(EVAL_WORLDS * NV)
        var a = _zeros(EVAL_WORLDS * ACT)
        var total = S(0)
        for w in range(EVAL_WORLDS):
            _ = self.engines[0].env.reset()
            for i in range(NQ):
                q[w * NQ + i] = self.engines[0].env.d.qpos.data[i]
            for i in range(NV):
                v[w * NV + i] = self.engines[0].env.d.qvel.data[i]
            total -= q[w * NQ]
        var x = Tensor.alloc(EVAL_WORLDS * OBS)
        var y = Tensor.alloc(EVAL_WORLDS * ACT)
        var eng = _at(self.engines)
        var pq = mptr(q.unsafe_ptr())
        var pv = mptr(v.unsafe_ptr())
        var pw = mptr(warm.unsafe_ptr())
        var pa = mptr(a.unsafe_ptr())

        def one(k: Int) {imm}:
            for w in range(k, EVAL_WORLDS, THREADS):
                try:
                    eng[unsafe_offset=k].forward(
                        pq.unsafe_offset(w * NQ), pv.unsafe_offset(w * NV), pw.unsafe_offset(w * NV), pa.unsafe_offset(w * ACT),
                        pq, False,
                    )
                except:
                    eng[unsafe_offset=k].failures += 1

        var cost = S(0)
        for _ in range(EPISODE):
            for w in range(EVAL_WORLDS):
                for i in range(OBS):
                    x.data[w * OBS + i] = self.norm.apply(
                        q[w * NQ + 1 + i] if i < NQ - 1
                        else v[w * NV + i - (NQ - 1)], i
                    )
            if averaged:
                self.ema.forward["cpu", EVAL_WORLDS](TensorRefs[1](x), y)
            else:
                self.actor.forward["cpu", EVAL_WORLDS](TensorRefs[1](x), y)
            for i in range(EVAL_WORLDS * ACT):
                a[i] = _clamp(S(y.data[i]), BOUND)
                cost += a[i] ** 2
            parallelize(one, THREADS)
        for w in range(EVAL_WORLDS):
            total += q[w * NQ]
        _ = v^
        _ = warm^
        comptime dt = HalfCheetahModel.TIMESTEP * Float64(SUB)
        return (
            total / S(dt) - S(HalfCheetahConfig.CTRL_COST_WEIGHT) * cost
        ) / S(EVAL_WORLDS)

    def residual(self) -> S:
        var w = S(0)
        for k in range(THREADS):
            w = max(w, self.engines[k].residual)
        return w

    def failures(self) -> Int:
        var n = 0
        for k in range(THREADS):
            n += self.engines[k].failures
        return n


def _check(mut l: Learner) raises:
    """dJ/da against central differences of the whole window: critic, reward,
    physics, observation and the policy's later answers. Worlds where a motor
    saturates are left out: the clamp's gradient is not the true one."""
    l.draw_noise()
    var q = l.q.copy()
    var v = l.v.copy()
    var warm = l.warm.copy()
    var age = l.age.copy()
    var ret = l.ret.copy()
    l.rollout(resets=False)
    l.backward()
    var g = l.g_a.copy()
    var free = List[Bool](length=WORLDS, fill=True)
    for r in range(ROWS):
        for j in range(ACT):
            if abs(l.a[r * ACT + j]) >= BOUND or l.done[r]:
                free[r % WORLDS] = False
    comptime e = S(1e-3)
    for t in [0, HORIZON // 2, HORIZON - 1]:
        var off = List[S]()
        var size = List[S]()
        for j in range(ACT):
            var up = List[S]()
            for side in range(2):
                for w in range(WORLDS):
                    l.noise[(t * WORLDS + w) * ACT + j] += (
                        e if side == 0 else -2 * e
                    )
                l.q = q.copy()
                l.v = v.copy()
                l.warm = warm.copy()
                l.age = age.copy()
                l.ret = ret.copy()
                l.rollout(resets=False)
                if side == 0:
                    up = l.ret_w.copy()
            for w in range(WORLDS):
                l.noise[(t * WORLDS + w) * ACT + j] += e
                if free[w]:
                    var fd = (up[w] - l.ret_w[w]) / (2 * e)
                    var ours = g[(t * WORLDS + w) * ACT + j]
                    off.append(abs(fd - ours))
                    size.append(abs(ours))
        var n = len(off)
        if n == 0:
            print("  every world saturates a motor: check after fewer updates")
            return
        var typical = _median(size^)
        sort(off)
        print(
            "  action", t, "of the window:", n, "derivatives, median size",
            typical, " error / median size: median", off[n // 2] / typical,
            " p90", off[n * 9 // 10] / typical,
        )


def main() raises:
    var args = argv()
    var mode = String(args[1]) if len(args) > 1 else String("train")
    var run_seed = Int(String(args[2])) if len(args) > 2 else 1
    var third = Int(String(args[3])) if len(args) > 3 else (
        600_000 if mode == "train" else 20
    )
    var settings = Settings()
    for i in range(4, len(args)):
        settings.take(String(args[i]))
    seed(run_seed)
    if mode == "check":
        var l = Learner(1000, settings^)
        for _ in range(third):
            l.update()
        print("after", third, "updates, residual", l.residual())
        _check(l)
        return
    if mode != "train":
        raise Error("train or check, not " + mode)

    var total = third // ROWS
    print(
        "worlds", WORLDS, "window", HORIZON, "seed", run_seed, "env steps",
        total * ROWS, "updates", total,
    )
    var every = max(1, total // settings.evals)
    var l = Learner(total, settings^)
    var t0 = perf_counter_ns()
    for u in range(total):
        l.update()
        if (u + 1) % every == 0 or u + 1 == total:
            var r = S(0)
            for i in range(ROWS):
                r += l.reward[i] / S(ROWS)
            print(
                "steps", (u + 1) * ROWS,
                " eval", Int(l.evaluate(True)), "raw", Int(l.evaluate(False)),
                " reward/step", r, " |g| median", l.med, " cut", l.clipped,
                " value fit", l.explained, " residual", l.residual(),
                " failures", l.failures(),
                " s", Int(Float64(perf_counter_ns() - t0) / 1e9),
            )
    print(
        "seconds: forward", l.clock[0], " backward", l.clock[1], " policy",
        l.clock[2], " critic", l.clock[3],
    )
    print(
        "RESULT seed", run_seed, "env_steps", total * ROWS, "wall_s",
        Float64(perf_counter_ns() - t0) / 1e9, "greedy_eval_10ep",
        l.evaluate(True),
    )
