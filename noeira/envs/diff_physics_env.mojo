"""`DiffPhysicsEnv`: a physics3d model as a `DiffBatchedEnv`, on the device.

The physics and its backward pass are the engine's (`physics3d/adjoint`: Euler,
one warp a world, what `euler_vjp_warp_refusal` and `motors_refusal` accept).
The task is a `DiffTask`: the observation, the reward, and their derivatives,
each a few lines for one world.

    comptime Env = DiffPhysicsEnv[HalfCheetahDiff, 512, 8]
    var env = Env(ctx)
    agent.train(env, ...)

An episode starts from one of POOL states that the env's own reset
(`Phyics3dEnv`, the host's) draws when this is built, so there is one reset rule.
"""

from std.math import abs
from std.random.philox import Random as PhiloxRandom

from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceContext

from noeira.core.tiles import tile
from noeira.deep_agents.training.diff_env import DiffBatchedEnv, P, PU
from noeira.envs.phyics3d_env import Phyics3dEnv
from noeira.envs.phyics3d_env_config import Phyics3dEnvConfig
from noeira.nn.constants import DT, TPB
from noeira.nn.core.tensor import Tensor
from noeira.physics3d.adjoint.actuation import motors_vjp_gpu
from noeira.physics3d.adjoint.euler_warp import (
    EulerTape, EulerVJPWarp, VJP_CLAMPED, VJP_RESIDUAL, VJP_STATS, VJP_UNKNOWN,
)
from noeira.physics3d.fields import Data, Model, SpecFields
from noeira.physics3d.gpu.constants import (
    JLIM_SIZE, METADATA_SIZE, MODEL_ACTUATOR_SIZE, MODEL_ACT_TENDON_SIZE,
)
from noeira.physics3d.integrator.euler import EulerIntegrator
from noeira.physics3d.model.model_def import ModelDefLike
from noeira.physics3d.model.model_dims import ModelDims

comptime F = Scalar[DT]

comptime TOLERANCE = F(1e-2)
"""The force left over, as a part of the largest, above which a physics step has
no gradient: the forward solver stopped too far from the solution. float32."""


trait DiffTask:
    """One world's observation and reward, and their derivatives. `q`, `v` point
    at the world's qpos and qvel; cotangents of a state are `g_q`, `g_v`, both by
    DOF. A `_vjp` ADDS to what it is given. Runs in a kernel: it cannot raise."""

    comptime MODEL: ModelDefLike
    comptime CONFIG: Phyics3dEnvConfig

    @staticmethod
    def observe(q: P, v: P, obs: P):
        ...

    @staticmethod
    def observe_vjp(q: P, v: P, g_obs: P, g_q: P, g_v: P):
        ...

    @staticmethod
    def reward(q0: P, v0: P, q1: P, v1: P, action: P) -> F:
        """Of the control step from (q0, v0) to (q1, v1)."""
        ...

    @staticmethod
    def reward_vjp_after(
        q0: P, v0: P, q1: P, v1: P, action: P, g_q1: P, g_v1: P
    ):
        ...

    @staticmethod
    def reward_vjp_before(
        q0: P, v0: P, q1: P, v1: P, action: P, g_q0: P, g_v0: P, g_action: P
    ):
        ...


@always_inline
def _world() -> Int:
    return Int(block_dim.x * block_idx.x + thread_idx.x)


@always_inline
def _finite(x: F) -> Bool:
    return x == x and abs(x) < F(1e30)


def _observe_k[T: DiffTask, N: Int](q: P, v: P, q0: P, v0: P, obs: P):
    var w = _world()
    if w >= N:
        return
    comptime NQ = T.MODEL.NQ
    comptime NV = T.MODEL.NV
    for i in range(NQ):
        q0[unsafe_offset=w * NQ + i] = q[unsafe_offset=w * NQ + i]
    for i in range(NV):
        v0[unsafe_offset=w * NV + i] = v[unsafe_offset=w * NV + i]
    T.observe(
        q.unsafe_offset(w * NQ), v.unsafe_offset(w * NV),
        obs.unsafe_offset(w * T.MODEL.OBS_DIM),
    )


def _finish_k[T: DiffTask, N: Int](
    q: P, v: P, q0: P, v0: P, q1: P, v1: P, action: P, reward: P, after: P,
    dead: P,
):
    var w = _world()
    if w >= N:
        return
    comptime NQ = T.MODEL.NQ
    comptime NV = T.MODEL.NV
    var a = q1.unsafe_offset(w * NQ)
    var b = v1.unsafe_offset(w * NV)
    var ok = True
    for i in range(NQ):
        a[unsafe_offset=i] = q[unsafe_offset=w * NQ + i]
        ok = ok and _finite(a[unsafe_offset=i])
    for i in range(NV):
        b[unsafe_offset=i] = v[unsafe_offset=w * NV + i]
        ok = ok and _finite(b[unsafe_offset=i])
    var r = T.reward(
        q0.unsafe_offset(w * NQ), v0.unsafe_offset(w * NV), a, b,
        action.unsafe_offset(w * T.MODEL.ACTION_DIM),
    )
    ok = ok and _finite(r)
    var o = after.unsafe_offset(w * T.MODEL.OBS_DIM)
    if ok:
        T.observe(a, b, o)
    else:
        for i in range(T.MODEL.OBS_DIM):
            o[unsafe_offset=i] = 0
    reward[unsafe_offset=w] = r if ok else F(0)
    dead[unsafe_offset=w] = F(0) if ok else F(1)


def _restart_k[N: Int, NQ: Int, NV: Int](
    ended: P, q: P, v: P, warm: P, pool: P, states: Int32, draw: PU,
    key: UInt64, base: Int64,
):
    var w = _world()
    if w >= N or ended[unsafe_offset=w] == 0:
        return
    var rng = PhiloxRandom(
        seed=key, offset=draw[unsafe_offset=0] + UInt64(base) + UInt64(w)
    )
    var s = Int(rng.step()[0] % UInt32(states)) * (NQ + NV)
    for i in range(NQ):
        q[unsafe_offset=w * NQ + i] = pool[unsafe_offset=s + i]
    for i in range(NV):
        v[unsafe_offset=w * NV + i] = pool[unsafe_offset=s + NQ + i]
        warm[unsafe_offset=w * NV + i] = 0


def _scale_k[N: Int, NV: Int](by: P, g_q: P, g_v: P):
    var w = _world()
    if w >= N:
        return
    var k = by[unsafe_offset=w]
    for i in range(w * NV, (w + 1) * NV):
        # not a product: a cotangent that is not a number is cleared too
        g_q[unsafe_offset=i] = k * g_q[unsafe_offset=i] if k != 0 else F(0)
        g_v[unsafe_offset=i] = k * g_v[unsafe_offset=i] if k != 0 else F(0)


def _observe_vjp_k[T: DiffTask, N: Int](
    q: P, v: P, g_obs: P, g_q: P, g_v: P
):
    var w = _world()
    if w < N:
        T.observe_vjp(
            q.unsafe_offset(w * T.MODEL.NQ), v.unsafe_offset(w * T.MODEL.NV),
            g_obs.unsafe_offset(w * T.MODEL.OBS_DIM),
            g_q.unsafe_offset(w * T.MODEL.NV),
            g_v.unsafe_offset(w * T.MODEL.NV),
        )


def _reward_after_k[T: DiffTask, N: Int](
    q0: P, v0: P, q1: P, v1: P, action: P, g_q: P, g_v: P, g_action: P
):
    var w = _world()
    if w >= N:
        return
    comptime NQ = T.MODEL.NQ
    comptime NV = T.MODEL.NV
    comptime ACT = T.MODEL.ACTION_DIM
    for j in range(ACT):
        g_action[unsafe_offset=w * ACT + j] = 0
    T.reward_vjp_after(
        q0.unsafe_offset(w * NQ), v0.unsafe_offset(w * NV),
        q1.unsafe_offset(w * NQ), v1.unsafe_offset(w * NV),
        action.unsafe_offset(w * ACT),
        g_q.unsafe_offset(w * NV), g_v.unsafe_offset(w * NV),
    )


def _judge_k[N: Int](stats: P, residual: P, bad: P):
    """After a physics step backward: can the world be trusted."""
    var w = _world()
    if w >= N or bad[unsafe_offset=w] != 0:
        return
    var s = stats.unsafe_offset(w * VJP_STATS)
    var r = s[unsafe_offset=VJP_RESIDUAL]
    if not (r <= TOLERANCE) or s[unsafe_offset=VJP_UNKNOWN] > 0 or (
        s[unsafe_offset=VJP_CLAMPED] > 0
    ):
        bad[unsafe_offset=w] = 1
    else:
        residual[unsafe_offset=w] = max(residual[unsafe_offset=w], r)


def _reward_before_k[T: DiffTask, N: Int](
    q0: P, v0: P, q1: P, v1: P, action: P, g_q: P, g_v: P, g_action: P, bad: P
):
    var w = _world()
    if w >= N:
        return
    comptime NQ = T.MODEL.NQ
    comptime NV = T.MODEL.NV
    comptime ACT = T.MODEL.ACTION_DIM
    var gq = g_q.unsafe_offset(w * NV)
    var gv = g_v.unsafe_offset(w * NV)
    var ga = g_action.unsafe_offset(w * ACT)
    T.reward_vjp_before(
        q0.unsafe_offset(w * NQ), v0.unsafe_offset(w * NV),
        q1.unsafe_offset(w * NQ), v1.unsafe_offset(w * NV),
        action.unsafe_offset(w * ACT), gq, gv, ga,
    )
    var fine = bad[unsafe_offset=w] == 0
    for j in range(ACT):
        fine = fine and _finite(ga[unsafe_offset=j])
    for i in range(NV):
        fine = fine and _finite(gq[unsafe_offset=i])
        fine = fine and _finite(gv[unsafe_offset=i])
    if not fine:
        bad[unsafe_offset=w] = 1
        for j in range(ACT):
            ga[unsafe_offset=j] = 0
        for i in range(NV):
            gq[unsafe_offset=i] = 0
            gv[unsafe_offset=i] = 0


struct DiffPhysicsEnv[TASK: DiffTask, N: Int, STEPS: Int, POOL: Int = 4096](
    DiffBatchedEnv
):
    comptime M = Self.TASK.MODEL
    comptime C = Self.TASK.CONFIG
    comptime MD = ModelDims[Self.M]
    comptime NQ: Int = Self.M.NQ
    comptime NV: Int = Self.M.NV
    comptime SUB: Int = Self.C.FRAME_SKIP

    comptime OBS_DIM: Int = Self.M.OBS_DIM
    comptime ACT_DIM: Int = Self.M.ACTION_DIM
    comptime N_ENVS: Int = Self.N
    comptime HORIZON: Int = Self.STEPS
    comptime MAX_STEPS: Int = Self.C.MAX_STEPS

    comptime GRID: Int = (Self.N + TPB - 1) // TPB

    var ctx: DeviceContext
    var mf: Model[DT, Self.MD]
    var sf: SpecFields[DT, Self.MD]
    var d: Data[DT, Self.MD, Self.N]
    var integ: EulerIntegrator[
        DT, Self.MD, Self.M.CONE_TYPE, Self.N, "newton", True, True,
        MAX_CONDIM=Self.M.MAX_CONDIM,
    ]
    var tape: EulerTape[DT, Self.MD, Self.N, Self.STEPS * Self.SUB]
    var back: EulerVJPWarp[DT, Self.MD, Self.N]
    var held: Tensor  # the worlds' qpos, while the backward pass uses `d`'s
    var activation: Tensor
    var pool: Tensor  # [POOL, nq + nv]
    # the states around each control step, [STEPS, N, ...]
    var q0: Tensor
    var v0: Tensor
    var q1: Tensor
    var v1: Tensor

    def __init__(out self, ctx: DeviceContext) raises:
        """The states that episodes start from come from the host's generator
        (`std.random.seed`). `restart` the worlds before the first step."""
        comptime assert Self.NQ == Self.NV, (
            "DiffPhysicsEnv: a quaternion needs qpos_to_tangent: not written yet"
        )
        comptime assert Self.C.INTEGRATOR == "euler", (
            "DiffPhysicsEnv: only an Euler step has a backward pass"
        )
        comptime assert not (
            Self.C.NORMALIZED_ACTIONS
            or Self.C.HAS_CUSTOM_ACTUATION_GPU
            or Self.C.HAS_ACTUATION_LANES_GPU
            or Self.C.HAS_OSC_CONTROLLER
            or Self.C.USES_MOCAP
        ), "DiffPhysicsEnv: the actions go to the model's motors as they are"
        self.ctx = ctx
        self.mf = Model[DT, Self.MD]()
        Self.M.init_fields[DT](ctx, self.mf)
        self.sf = SpecFields[DT, Self.MD]()
        Self.M.init_spec_fields[DT](ctx, self.sf)
        self.d = Data[DT, Self.MD, Self.N]()
        self.d.upload_all(ctx)
        self.integ = type_of(self.integ)()
        self.integ.prepare_gpu(ctx)
        self.tape = type_of(self.tape)(ctx)
        self.back = type_of(self.back)(ctx)
        self.held = Tensor.alloc_gpu(ctx, Self.N * Self.NQ)
        self.activation = Tensor.alloc_gpu(ctx, Self.N * Self.M.NA_F)
        self.pool = Tensor.alloc_gpu(ctx, Self.POOL * (Self.NQ + Self.NV))
        self.q0 = Tensor.alloc_gpu(ctx, Self.STEPS * Self.N * Self.NQ)
        self.v0 = Tensor.alloc_gpu(ctx, Self.STEPS * Self.N * Self.NV)
        self.q1 = Tensor.alloc_gpu(ctx, Self.STEPS * Self.N * Self.NQ)
        self.v1 = Tensor.alloc_gpu(ctx, Self.STEPS * Self.N * Self.NV)
        self._draw_pool()
        ctx.synchronize()

    def _draw_pool(mut self) raises:
        var host = Phyics3dEnv[Self.M, Self.C, DType.float64](self.ctx)
        var starts = List[F](capacity=Self.POOL * (Self.NQ + Self.NV))
        for _ in range(Self.POOL):
            _ = host.reset()
            for i in range(Self.NQ):
                starts.append(F(host.d.qpos.data[i]))
            for i in range(Self.NV):
                starts.append(F(host.d.qvel.data[i]))
        self.pool.data = starts^
        self.pool.upload_resident(self.ctx)

    @staticmethod
    def _p(mut t: Tensor, o: Int = 0) -> P:
        return rebind[P](t.dev.value().unsafe_ptr()).unsafe_offset(o)

    def observe(mut self, t: Int, obs: P) raises:
        self.ctx.enqueue_function[_observe_k[Self.TASK, Self.N]](
            Self._p(self.d.qpos), Self._p(self.d.qvel),
            Self._p(self.q0, t * Self.N * Self.NQ),
            Self._p(self.v0, t * Self.N * Self.NV), obs,
            grid_dim=Self.GRID, block_dim=TPB,
        )

    def step(
        mut self, t: Int, action: P, reward: P, after: P, dead: P
    ) raises:
        var c = self.ctx
        for k in range(Self.SUB):
            Self.M.apply_actions_kernel_gpu[DT, Self.N, Self.ACT_DIM](
                c, self.d.qfrc.tt["gpu", Self.N, Self.NV](),
                tile[Self.N, Self.ACT_DIM](action),
                self.d.qpos.tt["gpu", Self.N, Self.NQ](),
                self.d.qvel.tt["gpu", Self.N, Self.NV](),
                self.activation.tt["gpu", Self.N, Self.M.NA_F](),
                self.sf.actuators.tt[
                    "gpu", Self.M.NACT_F * MODEL_ACTUATOR_SIZE
                ](),
                self.sf.act_tendons.tt[
                    "gpu", Self.M.NTEN_F * MODEL_ACT_TENDON_SIZE
                ](),
                self.sf.joint_limits.tt["gpu", Self.M.NJOINT * JLIM_SIZE](),
                self.d.dof_actdamp.tt["gpu", Self.N, Self.NV](),
                self.d.actdamp_act.tt["gpu", Self.N, Self.M.NACT_F](),
                self.d.meta.tt["gpu", Self.N, METADATA_SIZE](),
            )
            self.tape.before(t * Self.SUB + k, self.d, c)
            self.integ.step["gpu"](self.d, self.mf, c)
            self.tape.after(t * Self.SUB + k, self.d, c)
        var q = t * Self.N * Self.NQ
        var v = t * Self.N * Self.NV
        c.enqueue_function[_finish_k[Self.TASK, Self.N]](
            Self._p(self.d.qpos), Self._p(self.d.qvel), Self._p(self.q0, q),
            Self._p(self.v0, v), Self._p(self.q1, q), Self._p(self.v1, v),
            action, reward, after, dead,
            grid_dim=Self.GRID, block_dim=TPB,
        )

    def restart(mut self, ended: P, draw: PU, key: UInt64, base: Int) raises:
        self.ctx.enqueue_function[_restart_k[Self.N, Self.NQ, Self.NV]](
            ended, Self._p(self.d.qpos), Self._p(self.d.qvel),
            Self._p(self.d.qacc_warmstart), Self._p(self.pool),
            Int32(Self.POOL), draw, key, Int64(base),
            grid_dim=Self.GRID, block_dim=TPB,
        )

    def begin_vjp(mut self) raises:
        self.ctx.enqueue_copy(
            self.held.dev.value(),
            self.d.qpos.dev.value().create_sub_buffer[DT](0, Self.N * Self.NQ),
        )

    def end_vjp(mut self) raises:
        self.ctx.enqueue_copy(
            self.d.qpos.dev.value().create_sub_buffer[DT](0, Self.N * Self.NQ),
            self.held.dev.value(),
        )

    def scale_vjp(mut self, by: P) raises:
        self.ctx.enqueue_function[_scale_k[Self.N, Self.NV]](
            by, Self._p(self.back.g_q), Self._p(self.back.g_v),
            grid_dim=Self.GRID, block_dim=TPB,
        )

    def observe_vjp(mut self, t: Int, after: Bool, g_obs: P) raises:
        var q = t * Self.N * Self.NQ
        var v = t * Self.N * Self.NV
        self.ctx.enqueue_function[_observe_vjp_k[Self.TASK, Self.N]](
            Self._p(self.q1, q) if after else Self._p(self.q0, q),
            Self._p(self.v1, v) if after else Self._p(self.v0, v),
            g_obs, Self._p(self.back.g_q), Self._p(self.back.g_v),
            grid_dim=Self.GRID, block_dim=TPB,
        )

    def step_vjp(
        mut self, t: Int, action: P, g_action: P, bad: P, residual: P
    ) raises:
        var c = self.ctx
        var q = t * Self.N * Self.NQ
        var v = t * Self.N * Self.NV
        c.enqueue_function[_reward_after_k[Self.TASK, Self.N]](
            Self._p(self.q0, q), Self._p(self.v0, v), Self._p(self.q1, q),
            Self._p(self.v1, v), action, Self._p(self.back.g_q),
            Self._p(self.back.g_v), g_action,
            grid_dim=Self.GRID, block_dim=TPB,
        )
        for k in range(Self.SUB - 1, -1, -1):
            self.back.vjp(self.tape, t * Self.SUB + k, self.d, self.mf, c)
            motors_vjp_gpu[DT, Self.MD, Self.N, Self.ACT_DIM](
                self.sf, tile[Self.N, Self.ACT_DIM](action),
                self.back.g_tau.tt["gpu", Self.N, Self.MD.NV](),
                tile[Self.N, Self.ACT_DIM](g_action), c,
            )
            c.enqueue_function[_judge_k[Self.N]](
                Self._p(self.back.stats), residual, bad,
                grid_dim=Self.GRID, block_dim=TPB,
            )
        c.enqueue_function[_reward_before_k[Self.TASK, Self.N]](
            Self._p(self.q0, q), Self._p(self.v0, v), Self._p(self.q1, q),
            Self._p(self.v1, v), action, Self._p(self.back.g_q),
            Self._p(self.back.g_v), g_action, bad,
            grid_dim=Self.GRID, block_dim=TPB,
        )
