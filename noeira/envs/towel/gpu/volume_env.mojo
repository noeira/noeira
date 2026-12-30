"""A robot and a soft block, N worlds stepped together on an NVIDIA GPU, as a
`BatchedEnv` (G6e4): the physics is `VolumeChain` (`volume_chain.mojo`),
the task a `volume_tasks.VolumeTask` (`LiftBlockTask` by default).

The definition is the towel env's (`towel_gpu_env.mojo`) with the block
in place of the towel:
- the action: NU values in [-1, 1], clamped, mapped onto the servos'
  `ctrlrange` (`env_kernels.actk`), held for `frame_skip` physics steps;
- the observation: the NU actuated joints' `qpos` and `qvel`, then the
  task's `NOBS` values from the block's centre and its velocity (2 NU +
  NOBS);
- the reward: the task's, from the state after the policy step;
- the episode: `max_steps` policy steps, then `done`; `terminated` stays
  0; a world whose chain raised a flag (`chain.FL_*`) ends its episode;
- the reset (`env_kernels.resetk`): the arm at `arm_q0`, every other
  coordinate at the model's `qpos0` (the block's nodes on their rest
  places, as the scene sets it), velocities and warm start 0;
- the block's physical parameters per world (`volume_params.BlockParams`:
  factors on its Young's modulus, damping, mass, friction and size):
  `set_params` stages them, a world takes them at its next reset, so an
  episode keeps its own. The task's reset centre is the world's (its
  size moves it, about the block's base).

The state is float64 on the device in every build, the chain's arithmetic
float32 unless built with `-D NOEIRA_TOWEL_F64`; the observation and the
reward are computed from the float64 state, kept in float64 (`obs64`,
`reward64`) and handed to the driver in the framework's `DT`.

Build: `-D NOEIRA_TOWEL_VOLUME=1` (a trilinear block). Gated against the
same definition on the CPU engine in
`tests/envs/towel/test_towel_volume_env.mojo`.
"""

from max.gpu import thread_idx, block_idx
from max.gpu.host import DeviceContext, DeviceBuffer

from noeira.nn.constants import DT
from noeira.nn.core.target_storage import require_ctx
from noeira.deep_agents.training.batched_env import BatchedEnv
from noeira.envs.towel.volume_tasks import VolumeTask, LiftBlockTask, V3
from .config import TOWEL_GDT, TOWEL_NU
from . import arm_rows as g5k
from .env_kernels import actk, resetk, ETPB
from .volume_chain import VolumeChain
from .params import NPW, PW_SIZE, PW_CX, rest_pos
from .volume_params import BlockParams, pack_block_params

comptime GDT = TOWEL_GDT
comptime F = Scalar[GDT]
comptime PD = Pointer[Scalar[DT], MutAnyOrigin]
comptime PXX = Pointer[Float64, MutAnyOrigin]
comptime PII = Pointer[Int32, MutAnyOrigin]
comptime PFF = Pointer[F, MutAnyOrigin]

# vobsk's modes (`env_kernels`' own)
comptime VOBS_STEP = 0  # after a policy step: obs, reward, step count, done
comptime VOBS_RESET_ALL = 1  # every world: obs only
comptime VOBS_RESET_DONE = 2  # the worlds whose done is set: their obs only


@always_inline
def block_centre(SX: PXX, N0: PXX, sw: Int, nq: Int, nn: Int, vel: Bool, PW: PXX, w: Int) -> V3:
    """The block's centre (the mean of its nodes' world positions, `node0 +
    qpos` on dofs NA + 3k, `node0` at world w's size) or its velocity (the
    mean of their `qvel`), from a world's float64 state at `sw`; the nodes
    summed in order, then divided."""
    var ssz = PW[unsafe_offset=w * NPW + PW_SIZE]
    var c = V3(fill=0.0)
    for k in range(nn):
        for r in range(3):
            if vel:
                c[r] += SX[unsafe_offset=sw + nq + g5k.NA + 3 * k + r]
            else:
                var x0 = rest_pos(N0[unsafe_offset=3 * k + r], PW[unsafe_offset=w * NPW + PW_CX + r], ssz)
                c[r] += x0 + SX[unsafe_offset=sw + g5k.NA + 3 * k + r]
    for r in range(3):
        c[r] = c[r] / Float64(nn)
    return c^


def vobsk[TASK: VolumeTask](
    SX: PXX, N0: PXX, C0: PXX, OBS64: PXX, REW64: PXX, OBS: PD, REW: PD, DONE: PD, TERM: PD, STEPS: PII,
    FLAG: PII, nq_: Int64, nv_: Int64, nn_: Int64, max_steps_: Int64, mode_: Int64, PW: PXX,
):
    """World w's observation, and after a step (`VOBS_STEP`) its reward,
    step count and `done` (the module's docstring); one thread a world's
    values. The nodes' rest positions and the reset centre C0 at the world's
    size."""
    comptime NOB = 2 * TOWEL_NU + TASK.NOBS
    var w = block_idx.x
    var t = thread_idx.x
    var mode = Int(mode_)
    if mode == VOBS_RESET_DONE and not (Float64(DONE[unsafe_offset=w]) > 0.5):
        return
    var nq = Int(nq_)
    var nn = Int(nn_)
    var sw = w * (nq + Int(nv_))
    var ob = w * NOB
    if t < TOWEL_NU:
        var q = SX[unsafe_offset=sw + t]
        var v = SX[unsafe_offset=sw + nq + t]
        OBS64[unsafe_offset=ob + t] = q
        OBS64[unsafe_offset=ob + TOWEL_NU + t] = v
        OBS[unsafe_offset=ob + t] = Scalar[DT](q)
        OBS[unsafe_offset=ob + TOWEL_NU + t] = Scalar[DT](v)
    if t != 0:
        return
    var c = block_centre(SX, N0, sw, nq, nn, False, PW, w)
    var v = block_centre(SX, N0, sw, nq, nn, True, PW, w)
    var ssz = PW[unsafe_offset=w * NPW + PW_SIZE]
    var c0 = V3(fill=0.0)
    for r in range(3):
        c0[r] = rest_pos(C0[unsafe_offset=r], PW[unsafe_offset=w * NPW + PW_CX + r], ssz)
    for k in range(TASK.NOBS):
        var x = TASK.obs(c, v, c0, k)
        OBS64[unsafe_offset=ob + 2 * TOWEL_NU + k] = x
        OBS[unsafe_offset=ob + 2 * TOWEL_NU + k] = Scalar[DT](x)
    if mode != VOBS_STEP:
        return
    var rw = TASK.reward(c, v, c0)
    REW64[unsafe_offset=w] = rw
    REW[unsafe_offset=w] = Scalar[DT](rw)
    var steps = Int(STEPS[unsafe_offset=w]) + 1
    STEPS[unsafe_offset=w] = Int32(steps)
    var done = steps >= Int(max_steps_) or FLAG[unsafe_offset=w] != 0
    DONE[unsafe_offset=w] = Scalar[DT](1.0) if done else Scalar[DT](0.0)
    TERM[unsafe_offset=w] = Scalar[DT](0.0)


struct SoftBlockBatchedGpuEnv[TASK: VolumeTask = LiftBlockTask](BatchedEnv):
    """See the module's docstring. `BATCH` in the trait's methods must be
    the `n_envs` the env was built with."""

    comptime ENV_TARGET: StaticString = "gpu"
    comptime OBS_DIM: Int = 2 * TOWEL_NU + Self.TASK.NOBS
    comptime ACT_DIM: Int = TOWEL_NU

    var ch: VolumeChain
    var n_envs: Int
    var frame_skip: Int
    var max_steps: Int
    var c0: List[Float64]  # the block's centre at the reset
    var _obs: DeviceBuffer[DT]
    var _action: DeviceBuffer[DT]
    var _reward: DeviceBuffer[DT]
    var _done: DeviceBuffer[DT]
    var _terminated: DeviceBuffer[DT]
    var obs64: DeviceBuffer[DType.float64]
    var reward64: DeviceBuffer[DType.float64]
    var steps: DeviceBuffer[DType.int32]
    var SX0: DeviceBuffer[DType.float64]
    var N0X: DeviceBuffer[DType.float64]
    var C0: DeviceBuffer[DType.float64]
    var LO: DeviceBuffer[DType.float64]
    var HI: DeviceBuffer[DType.float64]
    var PWN: DeviceBuffer[DType.float64]  # the parameters a world takes at its next reset

    def __init__(
        out self, ctx: DeviceContext[], n_envs: Int, scene: String, arm_q0: List[Float64], frame_skip: Int,
        max_steps: Int, pool_blocks: Int = 680, asset_dir: String = String("."),
    ) raises:
        """`n_envs` worlds of `scene` (see the module's docstring), every one
        at the reset state."""
        if frame_skip < 1 or max_steps < 1:
            raise Error("SoftBlockBatchedGpuEnv: frame_skip and max_steps must be at least 1")
        if len(arm_q0) != TOWEL_NU:
            raise Error("SoftBlockBatchedGpuEnv: arm_q0 needs one value per actuated joint")
        self.ch = VolumeChain(ctx, n_envs, scene, pool_blocks, asset_dir)
        self.n_envs = n_envs
        self.frame_skip = frame_skip
        self.max_steps = max_steps
        var nq = self.ch.nq
        var nv = self.ch.nv
        var nw = n_envs
        # the reset state: the arm at arm_q0, the rest at qpos0, at rest
        var sx0 = List[Float64](length=nq + nv, fill=0.0)
        for i in range(nq):
            sx0[i] = self.ch.qpos0[i]
        for i in range(TOWEL_NU):
            sx0[i] = arm_q0[i]
        var nn = self.ch.nn
        # ⚠ On locals: Mojo 1.3 destroys an unset field when a nested loop in
        # `__init__` touches `self`, which frees garbage (noeira-docs
        # MOJO_1_3_MAX_26_8_UPGRADE.md §1).
        var node0 = self.ch.node0.copy()
        var c0 = List[Float64](length=3, fill=0.0)
        for k in range(nn):
            for r in range(3):
                c0[r] += node0[3 * k + r] + sx0[g5k.NA + 3 * k + r]
        for r in range(3):
            c0[r] = c0[r] / Float64(nn)
        self.c0 = c0^
        self._obs = ctx.enqueue_create_buffer[DT](nw * Self.OBS_DIM)
        self._action = ctx.enqueue_create_buffer[DT](nw * Self.ACT_DIM)
        self._reward = ctx.enqueue_create_buffer[DT](nw)
        self._done = ctx.enqueue_create_buffer[DT](nw)
        self._terminated = ctx.enqueue_create_buffer[DT](nw)
        self._obs.enqueue_fill(Scalar[DT](0))
        self._action.enqueue_fill(Scalar[DT](0))
        self._reward.enqueue_fill(Scalar[DT](0))
        self._done.enqueue_fill(Scalar[DT](0))
        self._terminated.enqueue_fill(Scalar[DT](0))
        self.obs64 = ctx.enqueue_create_buffer[DType.float64](nw * Self.OBS_DIM)
        self.reward64 = ctx.enqueue_create_buffer[DType.float64](nw)
        self.obs64.enqueue_fill(0.0)
        self.reward64.enqueue_fill(0.0)
        self.steps = ctx.enqueue_create_buffer[DType.int32](nw)
        self.steps.enqueue_fill(0)
        self.SX0 = _xb(ctx, sx0)
        self.N0X = _xb(ctx, self.ch.node0)
        self.C0 = _xb(ctx, self.c0)
        self.LO = _xb(ctx, self.ch.ctrl_lo)
        self.HI = _xb(ctx, self.ch.ctrl_hi)
        self.PWN = ctx.enqueue_create_buffer[DType.float64](nw * NPW)
        var pw0 = pack_block_params(BlockParams(), self.ch.base[0], self.ch.base[1], self.ch.base[2])
        with self.PWN.map_to_host() as hb:
            for w in range(nw):
                for k in range(NPW):
                    hb[w * NPW + k] = pw0[k]
        self._reset(ctx, True)
        ctx.synchronize()

    # ── the device's steps ─────────────────────────────────────────────

    def _reset(mut self, ctx: DeviceContext[], all: Bool) raises:
        """Every world (`all`) or those whose `done` is set back at the
        reset state, and their observation."""
        ctx.enqueue_function[resetk](
            rebind[PD](self._done.unsafe_ptr()), Int64(1 if all else 0),
            rebind[PXX](self.SX0.unsafe_ptr()), rebind[PXX](self.ch.SX.unsafe_ptr()),
            rebind[PFF](self.ch.ST.unsafe_ptr()), rebind[PXX](self.ch.QP.unsafe_ptr()),
            rebind[PFF](self.ch.pf.unsafe_ptr().unsafe_offset(self.ch.nl.o_qws())),
            rebind[PII](self.steps.unsafe_ptr()), rebind[PII](self.ch.flag.unsafe_ptr()),
            Int64(self.ch.nq), Int64(self.ch.nv), Int64(self.ch.nl.pf()),
            rebind[PXX](self.ch.PW.unsafe_ptr()), rebind[PXX](self.PWN.unsafe_ptr()),
            grid_dim=self.n_envs, block_dim=ETPB)
        self._obs_kernel(ctx, VOBS_RESET_ALL if all else VOBS_RESET_DONE)

    def _obs_kernel(mut self, ctx: DeviceContext[], mode: Int) raises:
        ctx.enqueue_function[vobsk[Self.TASK]](
            rebind[PXX](self.ch.SX.unsafe_ptr()), rebind[PXX](self.N0X.unsafe_ptr()),
            rebind[PXX](self.C0.unsafe_ptr()), rebind[PXX](self.obs64.unsafe_ptr()),
            rebind[PXX](self.reward64.unsafe_ptr()), rebind[PD](self._obs.unsafe_ptr()),
            rebind[PD](self._reward.unsafe_ptr()), rebind[PD](self._done.unsafe_ptr()),
            rebind[PD](self._terminated.unsafe_ptr()), rebind[PII](self.steps.unsafe_ptr()),
            rebind[PII](self.ch.flag.unsafe_ptr()), Int64(self.ch.nq), Int64(self.ch.nv), Int64(self.ch.nn),
            Int64(self.max_steps), Int64(mode), rebind[PXX](self.ch.PW.unsafe_ptr()),
            grid_dim=self.n_envs, block_dim=32)

    # ── BatchedEnv ─────────────────────────────────────────────────────

    def _check_batch[BATCH: Int](self) raises:
        if BATCH != self.n_envs:
            raise Error("SoftBlockBatchedGpuEnv: BATCH must be the env's n_envs")

    def reset_batch[BATCH: Int](mut self, ctx: Optional[DeviceContext[]], rng_seed: UInt64) raises:
        """Every world at the reset state (deterministic: `rng_seed` unused)."""
        self._check_batch[BATCH]()
        self.reset_all(require_ctx["SoftBlockBatchedGpuEnv.reset_batch"](ctx))

    def step_batch[BATCH: Int](mut self, ctx: Optional[DeviceContext[]], rng_seed: UInt64) raises:
        """One policy step of every world: the action slab's targets held for
        `frame_skip` physics steps, then obs, reward, done."""
        self._check_batch[BATCH]()
        self.step(require_ctx["SoftBlockBatchedGpuEnv.step_batch"](ctx))

    def selective_reset_batch[BATCH: Int](mut self, ctx: Optional[DeviceContext[]], rng_seed: UInt64) raises:
        """The worlds whose `done` is set at the reset state, their obs
        refreshed; `done` and the reward are left as the step wrote them."""
        self._check_batch[BATCH]()
        self.reset_done(require_ctx["SoftBlockBatchedGpuEnv.selective_reset_batch"](ctx))

    # the same without the batch's compile-time size
    def reset_all(mut self, c: DeviceContext[]) raises:
        """`reset_batch`."""
        self._reset(c, True)

    def reset_done(mut self, c: DeviceContext[]) raises:
        """`selective_reset_batch`."""
        self._reset(c, False)

    def step(mut self, c: DeviceContext[]) raises:
        """`step_batch`."""
        c.enqueue_function[actk](
            rebind[PD](self._action.unsafe_ptr()), rebind[PXX](self.LO.unsafe_ptr()),
            rebind[PXX](self.HI.unsafe_ptr()), rebind[PXX](self.ch.CT.unsafe_ptr()), Int64(TOWEL_NU),
            grid_dim=self.n_envs, block_dim=32)
        for _ in range(self.frame_skip):
            self.ch.step(c)
        self._obs_kernel(c, VOBS_STEP)

    def obs_ptr(self) -> Pointer[Scalar[DT], MutAnyOrigin]:
        return rebind[PD](self._obs.unsafe_ptr())

    def action_ptr(self) -> Pointer[Scalar[DT], MutAnyOrigin]:
        return rebind[PD](self._action.unsafe_ptr())

    def reward_ptr(self) -> Pointer[Scalar[DT], MutAnyOrigin]:
        return rebind[PD](self._reward.unsafe_ptr())

    def done_ptr(self) -> Pointer[Scalar[DT], MutAnyOrigin]:
        return rebind[PD](self._done.unsafe_ptr())

    def terminated_ptr(self) -> Pointer[Scalar[DT], MutAnyOrigin]:
        return rebind[PD](self._terminated.unsafe_ptr())

    # ── host access ────────────────────────────────────────────────────

    def load_states(
        mut self, ctx: DeviceContext[], states: List[Float64], warm_starts: List[Float64], steps: List[Int],
    ) raises:
        """Every world at a given state, for tests and benches: `states`
        [n_envs, nq + nv] (`qpos` then `qvel`), `warm_starts` [n_envs, nv]
        (`qacc_warmstart`), `steps` the policy steps the episode has taken.
        The flags are cleared and the observation refreshed."""
        var nw = self.n_envs
        var nq = self.ch.nq
        var nv = self.ch.nv
        if len(states) != nw * (nq + nv) or len(steps) != nw:
            raise Error("SoftBlockBatchedGpuEnv.load_states: wrong sizes")
        var qp = List[Float64]()
        var qv = List[Float64]()
        for w in range(nw):
            for i in range(nq):
                qp.append(states[w * (nq + nv) + i])
            for i in range(nv):
                qv.append(states[w * (nq + nv) + nq + i])
        self.ch.load_states(ctx, qp, qv, warm_starts)
        with self.steps.map_to_host() as hb:
            for w in range(nw):
                hb[w] = Int32(steps[w])
        self._obs_kernel(ctx, VOBS_RESET_ALL)
        ctx.synchronize()

    def set_params(mut self, ctx: DeviceContext[], params: List[BlockParams]) raises:
        """Each world's block parameters (`volume_params.mojo`), one a world,
        taken by the world at its next reset (`reset_batch`, or
        `selective_reset_batch` once its episode is done)."""
        var nw = self.n_envs
        if len(params) != nw:
            raise Error("SoftBlockBatchedGpuEnv.set_params: one BlockParams a world")
        for w in range(nw):
            params[w].check()
        ctx.synchronize()
        with self.PWN.map_to_host() as hb:
            for w in range(nw):
                var o = pack_block_params(params[w], self.ch.base[0], self.ch.base[1], self.ch.base[2])
                for k in range(NPW):
                    hb[w * NPW + k] = o[k]

    def params_host(self, ctx: DeviceContext[]) raises -> List[Float64]:
        """The worlds' current parameter slots (`NPW` a world)."""
        var out = List[Float64](length=self.n_envs * NPW, fill=0.0)
        ctx.synchronize()
        with self.ch.PW.map_to_host() as hb:
            for k in range(self.n_envs * NPW):
                out[k] = hb[k]
        return out^

    def set_actions(mut self, ctx: DeviceContext[], actions: List[Float64]) raises:
        """The action slab from the host, [n_envs, ACT_DIM]."""
        if len(actions) != self.n_envs * Self.ACT_DIM:
            raise Error("SoftBlockBatchedGpuEnv.set_actions: wrong size")
        ctx.synchronize()
        with self._action.map_to_host() as hb:
            for k in range(len(actions)):
                hb[k] = Scalar[DT](actions[k])

    def flags(mut self, ctx: DeviceContext[]) raises -> List[Int]:
        """Per world, the chain's flags since its last reset."""
        return self.ch.flags(ctx)

    def obs64_host(mut self, ctx: DeviceContext[]) raises -> List[Float64]:
        """The last observation of every world in float64, [n_envs, OBS_DIM]."""
        ctx.synchronize()
        var o = List[Float64](capacity=self.n_envs * Self.OBS_DIM)
        with self.obs64.map_to_host() as hb:
            for k in range(self.n_envs * Self.OBS_DIM):
                o.append(hb[k])
        return o^

    def obs_host(mut self, ctx: DeviceContext[]) raises -> List[Float64]:
        """The observation slab the driver reads (`DT`), [n_envs, OBS_DIM]."""
        ctx.synchronize()
        var o = List[Float64](capacity=self.n_envs * Self.OBS_DIM)
        with self._obs.map_to_host() as hb:
            for k in range(self.n_envs * Self.OBS_DIM):
                o.append(Float64(hb[k]))
        return o^

    def reward64_host(mut self, ctx: DeviceContext[]) raises -> List[Float64]:
        """The last reward of every world in float64."""
        ctx.synchronize()
        var o = List[Float64](capacity=self.n_envs)
        with self.reward64.map_to_host() as hb:
            for k in range(self.n_envs):
                o.append(hb[k])
        return o^

    def done_host(mut self, ctx: DeviceContext[]) raises -> List[Bool]:
        """The `done` slab as the last step wrote it."""
        ctx.synchronize()
        var o = List[Bool](capacity=self.n_envs)
        with self._done.map_to_host() as hb:
            for k in range(self.n_envs):
                o.append(Float64(hb[k]) > 0.5)
        return o^


def _xb(ctx: DeviceContext[], l: List[Float64]) raises -> DeviceBuffer[DType.float64]:
    var b = ctx.enqueue_create_buffer[DType.float64](max(len(l), 1))
    with b.map_to_host() as hb:
        for i in range(len(l)):
            hb[i] = l[i]
    return b^
