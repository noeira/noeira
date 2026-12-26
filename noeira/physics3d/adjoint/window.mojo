"""`EulerWindow`: a batch of worlds stepped and recorded, then run backwards.

What every differentiable environment needs of the engine: the state, the Euler
integrator, the tape, the backward pass, and the verdict on each world's
gradient. The forces (`d.qfrc`) are the caller's before each `forward`, and what
they read of the state is the caller's after each `backward`.

    w.forward(k)                    # k = 0 .. STEPS - 1
    w.begin_vjp()
    w.backward(k, bad, residual)    # k = STEPS - 1 .. 0; back.g_q, g_v, g_tau
    w.end_vjp()                     # the worlds are as they were
"""

from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceContext

from noeira.nn.constants import DT, TPB
from noeira.nn.core.tensor import Tensor
from ..fields import Data, Model, SpecFields
from ..gpu.constants import MODEL_META_IDX_SOLVER_TOLERANCE
from ..integrator.euler import EulerIntegrator
from ..model.model_def import ModelDefLike
from ..model.model_dims import ModelDims
from ..types import ConeType
from .euler_warp import (
    EulerTape, EulerVJPWarp, VJP_CLAMPED, VJP_RESIDUAL, VJP_STATS, VJP_UNKNOWN,
)
from .spatial import Ptr

comptime TOLERANCE = Scalar[DT](1e-2)
"""The force left over, as a part of the largest, above which a physics step has
no gradient: the forward solver stopped too far from the solution. float32."""


def _judge_k[N: Int](stats: Ptr[DT], residual: Ptr[DT], bad: Ptr[DT]):
    """After a physics step backward: can the world be trusted."""
    var w = Int(block_dim.x * block_idx.x + thread_idx.x)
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


struct EulerWindow[
    M: ModelDefLike, N: Int, STEPS: Int, LANE_DR: Bool = False,
    BOXES: Bool = False,
](Movable):
    """LANE_DR: each world's own frictions and centres of mass, in `d.lane_dr`
    (`constraints/lane_dr.mojo`). `backward` reads it too: it must hold what the
    step was made with.

    BOXES: the model has a box that can touch something (`EulerVJPWarp`, which
    raises where it has one and this is not set)."""

    comptime MD = ModelDims[Self.M]

    var ctx: DeviceContext[]
    var mf: Model[DT, Self.MD]
    var sf: SpecFields[DT, Self.MD]
    var d: Data[DT, Self.MD, Self.N]
    var integ: EulerIntegrator[
        DT, Self.MD, Self.M.CONE_TYPE, Self.N, "newton", True, True,
        MAX_CONDIM=Self.M.MAX_CONDIM, LANE_DR=Self.LANE_DR,
    ]
    var tape: EulerTape[DT, Self.MD, Self.N, Self.STEPS]
    var back: EulerVJPWarp[
        DT, Self.MD, Self.N, Self.LANE_DR, Self.BOXES,
        Self.M.CONE_TYPE == ConeType.ELLIPTIC,
    ]
    var held: Tensor  # the worlds' qpos, while the backward pass uses `d`'s

    def __init__(out self, ctx: DeviceContext[]) raises:
        self.ctx = ctx
        self.mf = Model[DT, Self.MD]()
        Self.M.init_fields[DT](ctx, self.mf)
        # The model's own tolerance, without the float32 solver's floor (its sign
        # says so): the gradient needs the forces in balance, to a hundredth of
        # the largest (`TOLERANCE`), and at the floor one G1 window in ten is not.
        ref meta = self.mf.meta
        meta.data[MODEL_META_IDX_SOLVER_TOLERANCE] = -abs(
            meta.data[MODEL_META_IDX_SOLVER_TOLERANCE]
        )
        meta.upload_resident(ctx)
        self.sf = SpecFields[DT, Self.MD]()
        Self.M.init_spec_fields[DT](ctx, self.sf)
        self.d = Data[DT, Self.MD, Self.N]()
        self.d.upload_all(ctx)
        self.integ = type_of(self.integ)()
        self.integ.prepare_gpu(ctx)
        self.tape = type_of(self.tape)(ctx)
        self.back = type_of(self.back)(ctx)
        self.held = Tensor.alloc_gpu(ctx, Self.N * Self.M.NQ)
        # the pairs that can touch: built here and not at the first step, which
        # for an evaluation is in the middle of a training
        _ = self.integ.wpairs.ready[Self.MD](self.d.dims, self.mf, ctx)
        _ = self.back.wpairs.ready[Self.MD](self.d.dims, self.mf, ctx)
        # the collision's scratch: 1.5 MB a world, twice, and the host reads
        # none of it
        ctx.synchronize()
        self.d.ccd_ws.drop_host()
        self.d.coll_stage.drop_host()

    def forward(mut self, k: Int) raises:
        self.tape.before(k, self.d, self.ctx)
        self.integ.step["gpu"](self.d, self.mf, self.ctx)
        self.tape.after(k, self.d, self.ctx)

    def begin_vjp(mut self) raises:
        comptime SIZE = Self.N * Self.M.NQ
        self.ctx.enqueue_copy(
            self.held.dev.value(),
            self.d.qpos.dev.value().create_sub_buffer[DT](0, SIZE),
        )

    def end_vjp(mut self) raises:
        comptime SIZE = Self.N * Self.M.NQ
        self.ctx.enqueue_copy(
            self.d.qpos.dev.value().create_sub_buffer[DT](0, SIZE),
            self.held.dev.value(),
        )

    def backward(mut self, k: Int, bad: Ptr[DT], residual: Ptr[DT]) raises:
        """`bad` (a world's) is set where the gradient cannot be trusted,
        `residual` raised to the worst force left over where it can."""
        self.back.vjp(self.tape, k, self.d, self.mf, self.ctx)
        self.ctx.enqueue_function[_judge_k[Self.N]](
            self.back.stats.dev.value().unsafe_ptr().as_unsafe_any_origin(),
            residual, bad, grid_dim=(Self.N + TPB - 1) // TPB, block_dim=TPB,
        )
