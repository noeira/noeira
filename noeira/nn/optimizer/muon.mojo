"""Muon — orthogonalised momentum for hidden weight matrices.

`torch.optim.Muon` (Jordan et al. 2024; Liu et al. 2025, "Muon is Scalable for
LLM Training") with `adjust_lr_fn="match_rms_adamw"`, for the matrices a model
REGISTERS with it; every other parameter stays with the model's Adam:

    buf  ← buf + (1 − μ)(g − buf)                     momentum, as an EMA
    U    = g + μ(buf − g)                             Nesterov (or buf)
    X    = U / max(‖U‖_F, eps)
    5 ×  X ← a X + (b G + c G²) X,  G = X Xᵀ          Newton–Schulz, (a, b, c) =
                                                      (3.4445, −4.7750, 2.0315)
    W    ← W (1 − lr·wd) − lr · 0.2 √max(IN, OUT) · X

The iteration pushes every singular value of U towards 1 (it lands them in
about [0.7, 1.2], by design of the coefficients), so the step has the same
size in every direction of the weight matrix. The 0.2 √max(IN, OUT) factor
gives it Adam's update RMS, so Adam's learning rate is reused unchanged.

HOW IT SHARES A MODEL WITH ADAM. `step` runs AFTER the gradient clip and
BEFORE the model's Adam step. It walks the model's params, updates the
registered matrices from their (clipped) gradients and then ZEROES those
gradients. Adam's step over the whole model then leaves them alone: with a
gradient that is always zero its first moment is zero, and so is its update.
Adam must have no weight decay of its own on these matrices.

Weights are `[IN, OUT]` row-major (torch's transposed). Orthogonalisation
commutes with the transpose, so the Gram matrix is taken on the smaller side:
X Xᵀ when IN ≤ OUT, Xᵀ X otherwise.

TARGETS. CPU: `gemm_cpu` (Accelerate on macOS). NVIDIA: `cublas_gemm` in full
fp32, every buffer kept on the device, no host read. Other GPUs (Metal): the
step runs on the host from a download of the matrix and its gradient; that
path is for gates, not for speed.

Differences from torch: the Newton–Schulz products are fp32 here and bfloat16
there, so the two agree to bfloat16's noise, not to the bit
(`tests/nn/test_muon.mojo` gates against torch's algorithm run in float64, and
reports the distance to torch's own bfloat16 result).

IN A CAPTURED UPDATE (a CUDA graph replays the launches of one step, with the
scalars they were given): call `prepare` once before the capture, which
allocates what a first step would otherwise allocate and ZERO inside the graph,
at every replay; and give the rate with `push_lr_device` before each replay,
which a step then reads from the device.

`rms` is the 0.2 above. optax's `contrib.muon(consistent_rms=r)` is this
optimizer with `rms = r`, but for the weights of U's two terms in its first
steps: optax corrects the bias of each (`buf / (1 − μ^(t+1))`,
`g / (1 − μ^t)`), which changes their ratio by (1 − μ^t) / (1 − μ^(t+1)): 0.51
at the first step, 0.99 at the 44th. `debias = True` gives optax's weights
(`tests/nn/test_optax_steps.mojo`, against optax's own steps); μ^t is then on
the device too, so `prepare` before a capture as above.
"""

from std.math import sqrt
from max.gpu.host import default_accelerator

from max.gpu import global_idx, thread_idx, block_idx
from max.gpu.primitives import block
from max.gpu.host import DeviceBuffer, DeviceContext

from noeira.nn.constants import DT, TPB
from ..core.cpu_gemm import gemm_cpu
from ..core.cublas_gemm import cublas_gemm
from ..core.param import ParamVisitor, ParamWalkable
from ..core.tensor import Tensor


comptime MUON_NS_A: Float64 = 3.4445
comptime MUON_NS_B: Float64 = -4.7750
comptime MUON_NS_C: Float64 = 2.0315
comptime MUON_NS_STEPS: Int = 5
comptime MUON_EPS: Float64 = 1e-7
comptime MUON_RED_TPB: Int = 128          # the single-block reduction's width


# ── device kernels (NVIDIA path) ─────────────────────────────────────────────
def _muon_advance_pow_kernel(
    powbuf: Pointer[Scalar[DT], MutAnyOrigin], mu: Scalar[DT]
):
    """μᵗ, on the device: a replayed step is a later step (one thread)."""
    if Int(global_idx.x) == 0:
        powbuf[unsafe_offset=0] = powbuf[unsafe_offset=0] * mu


def _muon_momentum_debias_kernel(
    g: Pointer[Scalar[DT], MutAnyOrigin],
    buf: Pointer[Scalar[DT], MutAnyOrigin],
    x: Pointer[Scalar[DT], MutAnyOrigin],
    n_arg: Int64,
    mu: Scalar[DT],
    powbuf: Pointer[Scalar[DT], MutAnyOrigin],
    partials: Pointer[Scalar[DT], MutAnyOrigin],
):
    """`_muon_momentum_kernel` with Nesterov's update as optax has it, each
    term corrected for its own bias: U = μ·buf / (1 − μᵗ⁺¹) + (1 − μ)·g /
    (1 − μᵗ), with μᵗ read from `powbuf`."""
    var n = Int(n_arg)
    var i = Int(global_idx.x)
    var sq: Scalar[DT] = 0.0
    if i < n:
        var one = Scalar[DT](1.0)
        var p = powbuf[unsafe_offset=0]
        var gi = g[unsafe_offset=i]
        var b = buf[unsafe_offset=i]
        b = b + (one - mu) * (gi - b)
        buf[unsafe_offset=i] = b
        var u = mu * b / (one - p * mu) + (one - mu) * gi / (one - p)
        x[unsafe_offset=i] = u
        sq = u * u
    var tot = block.sum[block_size=TPB, broadcast=False](val=sq)
    if Int(thread_idx.x) == 0:
        partials[unsafe_offset=Int(block_idx.x)] = tot[0]


def _muon_momentum_kernel(
    g: Pointer[Scalar[DT], MutAnyOrigin],
    buf: Pointer[Scalar[DT], MutAnyOrigin],
    x: Pointer[Scalar[DT], MutAnyOrigin],
    n_arg: Int64,
    mu: Scalar[DT],
    nesterov: Int64,
    partials: Pointer[Scalar[DT], MutAnyOrigin],
):
    """buf ← buf + (1 − μ)(g − buf); x = the update U; partials[block] = Σ U²."""
    var n = Int(n_arg)
    var i = Int(global_idx.x)
    var sq: Scalar[DT] = 0.0
    if i < n:
        var gi = g[unsafe_offset=i]
        var b = buf[unsafe_offset=i]
        b = b + (Scalar[DT](1.0) - mu) * (gi - b)
        buf[unsafe_offset=i] = b
        var u = gi + mu * (b - gi) if nesterov != 0 else b
        x[unsafe_offset=i] = u
        sq = u * u
    var tot = block.sum[block_size=TPB, broadcast=False](val=sq)
    if Int(thread_idx.x) == 0:
        partials[unsafe_offset=Int(block_idx.x)] = tot[0]


def _muon_inv_norm_kernel(
    partials: Pointer[Scalar[DT], MutAnyOrigin],
    n_blocks_arg: Int64,
    inv: Pointer[Scalar[DT], MutAnyOrigin],
    eps: Scalar[DT],
):
    """inv[0] = 1 / max(√Σ partials, eps), one block."""
    var n_blocks = Int(n_blocks_arg)
    var t = Int(thread_idx.x)
    var my_sum: Scalar[DT] = 0.0
    var k = t
    while k < n_blocks:
        my_sum += partials[unsafe_offset=k]
        k += MUON_RED_TPB
    var s = block.sum[block_size=MUON_RED_TPB, broadcast=False](val=my_sum)
    if t == 0:
        var norm = sqrt(s[0])
        inv[unsafe_offset=0] = Scalar[DT](1.0) / (norm if norm > eps else eps)


def _muon_scale_kernel(x: Pointer[Scalar[DT], MutAnyOrigin], n_arg: Int64, inv: Pointer[Scalar[DT], MutAnyOrigin]):
    var i = Int(global_idx.x)
    if i < Int(n_arg):
        x[unsafe_offset=i] = x[unsafe_offset=i] * inv[unsafe_offset=0]


def _muon_apply_kernel(
    w: Pointer[Scalar[DT], MutAnyOrigin],
    x: Pointer[Scalar[DT], MutAnyOrigin],
    g: Pointer[Scalar[DT], MutAnyOrigin],
    n_arg: Int64,
    keep: Scalar[DT],
    step: Scalar[DT],
):
    """w ← w·keep − step·x, and the gradient is spent: g ← 0."""
    var i = Int(global_idx.x)
    if i < Int(n_arg):
        w[unsafe_offset=i] = w[unsafe_offset=i] * keep - step * x[unsafe_offset=i]
        g[unsafe_offset=i] = 0


def _muon_apply_dev_kernel(
    w: Pointer[Scalar[DT], MutAnyOrigin],
    x: Pointer[Scalar[DT], MutAnyOrigin],
    g: Pointer[Scalar[DT], MutAnyOrigin],
    n_arg: Int64,
    lr: Pointer[Scalar[DT], MutAnyOrigin],
    wd: Scalar[DT],
    size: Scalar[DT],
):
    """`_muon_apply_kernel` with the rate read from the device:
    w ← w (1 − lr·wd) − lr·size·x, g ← 0."""
    var i = Int(global_idx.x)
    if i < Int(n_arg):
        var rate = lr[unsafe_offset=0]
        w[unsafe_offset=i] = (
            w[unsafe_offset=i] * (Scalar[DT](1.0) - rate * wd)
            - rate * size * x[unsafe_offset=i]
        )
        g[unsafe_offset=i] = 0


# ── host Newton–Schulz ───────────────────────────────────────────────────────
def _ns_step_host(x: Tensor, mut out: Tensor, mut g: Tensor, mut g2: Tensor, r: Int, c: Int) raises:
    """One Newton–Schulz step of `x` [r, c] into `out`, with the Gram matrix
    on the smaller side (`g`, `g2`: [k, k], k = min(r, c))."""
    var k = min(r, c)
    comptime A = Float32(MUON_NS_A)
    comptime B = Float32(MUON_NS_B)
    comptime C = Float32(MUON_NS_C)
    if r <= c:
        gemm_cpu[False, True](r, r, c, 1.0, x, c, x, c, 0.0, g, r)            # G = X Xᵀ
    else:
        gemm_cpu[True, False](c, c, r, 1.0, x, c, x, c, 0.0, g, c)            # G = Xᵀ X
    for i in range(k * k):
        g2.data[i] = g.data[i]
    gemm_cpu[False, False](k, k, k, C, g, k, g, k, B, g2, k)                  # G2 = b G + c G G
    for i in range(r * c):
        out.data[i] = x.data[i]
    if r <= c:
        gemm_cpu[False, False](r, c, r, 1.0, g2, r, x, c, A, out, c)          # a X + G2 X
    else:
        gemm_cpu[False, False](r, c, c, 1.0, x, c, g2, c, A, out, c)          # a X + X G2


def muon_orthogonalize_host(mut x: Tensor, r: Int, c: Int, steps: Int = MUON_NS_STEPS) raises:
    """`x` [r, c] (already of Frobenius norm ≤ 1) ← its Newton–Schulz
    orthogonalisation, in place."""
    var k = min(r, c)
    var y = Tensor.alloc(r * c)
    var g = Tensor.alloc(k * k)
    var g2 = Tensor.alloc(k * k)
    var in_x = True
    for _ in range(steps):
        if in_x:
            _ns_step_host(x, y, g, g2, r, c)
        else:
            _ns_step_host(y, x, g, g2, r, c)
        in_x = not in_x
    if not in_x:
        for i in range(r * c):
            x.data[i] = y.data[i]


struct Muon(Movable, ParamVisitor):
    """Muon over the matrices added with `add`; see the module docstring."""
    var lr: Scalar[DT]            # Adam's lr for the same model (set it before every step)
    var momentum: Float64
    var nesterov: Bool
    var wd: Float64               # decoupled, with the UNADJUSTED lr: W ← W (1 − lr·wd); torch's default is 0.1
    var rms: Float64              # the update's root-mean-square at lr 1: torch's `match_rms_adamw` is 0.2
    var ns_steps: Int
    var lr_dev: Tensor            # the rate on the device, once `prepare` has run on NVIDIA: what a step reads
    var debias: Bool              # optax's Nesterov update, each term corrected for its bias (with `nesterov`); off: torch's
    var pow_dev: Tensor           # μᵗ on the device (NVIDIA, `debias`)
    var dry: Bool                 # the walk only counts the matrices (`prepare`)
    var names: List[String]       # the registered params' dotted names
    var rows: List[Int]           # IN of each [IN, OUT] row-major weight
    var cols: List[Int]           # OUT
    var bufs: List[Tensor]        # momentum, on the target the first step runs on
    # NVIDIA scratch, allocated at a matrix's first step and kept
    var xs: List[Tensor]
    var x2s: List[Tensor]
    var gs: List[Tensor]
    var g2s: List[Tensor]
    var parts: List[Tensor]
    var invs: List[Tensor]
    var hits: Int                 # registered params met in the current step's walk
    var steps: Int

    def __init__(out self, lr: Scalar[DT], momentum: Float64 = 0.95, nesterov: Bool = True, wd: Float64 = 0.0):
        self.lr = lr
        self.momentum = momentum
        self.nesterov = nesterov
        self.wd = wd
        self.rms = 0.2
        self.ns_steps = MUON_NS_STEPS
        self.lr_dev = Tensor()
        self.debias = False
        self.pow_dev = Tensor()
        self.dry = False
        self.names = List[String]()
        self.rows = List[Int]()
        self.cols = List[Int]()
        self.bufs = List[Tensor]()
        self.xs = List[Tensor]()
        self.x2s = List[Tensor]()
        self.gs = List[Tensor]()
        self.g2s = List[Tensor]()
        self.parts = List[Tensor]()
        self.invs = List[Tensor]()
        self.hits = 0
        self.steps = 0

    def __init__(out self, *, deinit move: Self):
        self.lr = move.lr
        self.momentum = move.momentum
        self.nesterov = move.nesterov
        self.wd = move.wd
        self.rms = move.rms
        self.ns_steps = move.ns_steps
        self.lr_dev = move.lr_dev^
        self.debias = move.debias
        self.pow_dev = move.pow_dev^
        self.dry = move.dry
        self.names = move.names^
        self.rows = move.rows^
        self.cols = move.cols^
        self.bufs = move.bufs^
        self.xs = move.xs^
        self.x2s = move.x2s^
        self.gs = move.gs^
        self.g2s = move.g2s^
        self.parts = move.parts^
        self.invs = move.invs^
        self.hits = move.hits
        self.steps = move.steps

    def add(mut self, name: String, rows: Int, cols: Int):
        """Register the weight `name` (its dotted name in the model's param
        walk), a `[rows, cols]` = `[IN, OUT]` row-major matrix."""
        self.names.append(name.copy())
        self.rows.append(rows)
        self.cols.append(cols)
        self.bufs.append(Tensor())
        self.xs.append(Tensor())
        self.x2s.append(Tensor())
        self.gs.append(Tensor())
        self.g2s.append(Tensor())
        self.parts.append(Tensor())
        self.invs.append(Tensor())

    def step[target: StaticString, M: ParamWalkable](mut self, mut model: M, ctx: Optional[DeviceContext[]] = None) raises:
        """One Muon step on every registered matrix of `model`, from its
        current gradients, which it then zeroes. Raises when a registered
        name is not among the model's params (a typo would otherwise leave
        that matrix to Adam, silently)."""
        self.hits = 0
        comptime if target == "gpu":
            comptime if default_accelerator().is_nvidia_gpu():
                if self.debias and self.nesterov:
                    var c = ctx.value()
                    self._alloc_pow(c)
                    c.enqueue_function[_muon_advance_pow_kernel](
                        self.pow_dev.dev.value(), Scalar[DT](self.momentum), grid_dim=1, block_dim=1,
                    )
        model.for_each_param[target](self, ctx)
        if self.hits != len(self.names):
            raise Error(
                "Muon.step: " + String(len(self.names)) + " matrices registered, " + String(self.hits)
                + " found in the model's params (check the names given to `add`)"
            )
        self.steps += 1

    def prepare[target: StaticString, M: ParamWalkable](mut self, mut model: M, ctx: Optional[DeviceContext[]] = None) raises:
        """Before a step is CAPTURED: checks that every registered matrix is
        among the model's params, and on NVIDIA allocates the momentum (zero),
        the scratch and the rate's place on the device. Steps then read the rate
        that `push_lr_device` wrote."""
        self.hits = 0
        self.dry = True
        model.for_each_param[target](self, ctx)
        self.dry = False
        if self.hits != len(self.names):
            raise Error(
                "Muon.prepare: " + String(len(self.names)) + " matrices registered, " + String(self.hits)
                + " found in the model's params (check the names given to `add`)"
            )
        comptime if target == "gpu":
            comptime if default_accelerator().is_nvidia_gpu():
                var c = ctx.value()
                for s in range(len(self.names)):
                    self._alloc_cuda(s, c)
                    self.bufs[s].dev.value().enqueue_fill(0)
                if not self.lr_dev.dev:
                    self.lr_dev = Tensor.alloc_gpu(c, 1)
                self.lr_dev.dev.value().enqueue_fill(self.lr)
                if self.debias and self.nesterov:
                    # the momentum is zero again (above): so is the count
                    self._alloc_pow(c)
                    self.pow_dev.dev.value().enqueue_fill(1)

    def push_lr_device(mut self, lr: Scalar[DT]) raises:
        """The rate of the next steps, the captured ones included (after
        `prepare`)."""
        self.lr = lr
        if self.lr_dev.dev:
            self.lr_dev.dev.value().enqueue_fill(lr)

    def _alloc_pow(mut self, ctx: DeviceContext[]) raises:
        """μ⁰ = 1, once: before the capture if steps are captured (`prepare`)."""
        if not self.pow_dev.dev:
            self.pow_dev = Tensor.alloc_gpu(ctx, 1)
            self.pow_dev.dev.value().enqueue_fill(1)

    def _alloc_cuda(mut self, s: Int, ctx: DeviceContext[]) raises:
        if self.bufs[s].dev:
            return
        var n = self.rows[s] * self.cols[s]
        var k = min(self.rows[s], self.cols[s])
        self.bufs[s] = Tensor.alloc_gpu(ctx, n)          # zero-filled
        self.xs[s] = Tensor.alloc_gpu(ctx, n)
        self.x2s[s] = Tensor.alloc_gpu(ctx, n)
        self.gs[s] = Tensor.alloc_gpu(ctx, k * k)
        self.g2s[s] = Tensor.alloc_gpu(ctx, k * k)
        self.parts[s] = Tensor.alloc_gpu(ctx, (n + TPB - 1) // TPB)
        self.invs[s] = Tensor.alloc_gpu(ctx, 1)

    def _slot(self, name: String) -> Int:
        for i in range(len(self.names)):
            if self.names[i] == name:
                return i
        return -1

    def visit[target: StaticString, N: Int](
        mut self, name: String, mut param: Tensor, mut grad: Tensor,
        mut m: Tensor, mut v: Tensor, apply_decay: Bool, ctx: Optional[DeviceContext[]],
    ) raises:
        var s = self._slot(name)
        if s < 0:
            return
        var r = self.rows[s]
        var c = self.cols[s]
        if r * c != N:
            raise Error("Muon: " + name + " was registered as [" + String(r) + ", " + String(c) + "], the param holds " + String(N))
        self.hits += 1
        if self.dry:
            return
        var keep = Scalar[DT](1.0 - Float64(self.lr) * self.wd)
        var step = Scalar[DT](Float64(self.lr) * self.rms * sqrt(Float64(max(r, c))))
        comptime if target == "gpu":
            comptime if default_accelerator().is_nvidia_gpu():
                self._step_cuda(s, r, c, param, grad, keep, step, ctx.value())
            else:
                # no BLAS-shaped device GEMM here: the step runs on the host
                param.download(ctx.value())
                grad.download(ctx.value())
                self._step_host(s, r, c, param, grad, keep, step)
                param.upload_resident(ctx.value())
                grad.upload_resident(ctx.value())
        else:
            self._step_host(s, r, c, param, grad, keep, step)
        param.version += 1          # the layers' derived weight caches rebuild

    def _step_host(mut self, s: Int, r: Int, c: Int, mut param: Tensor, mut grad: Tensor, keep: Scalar[DT], step: Scalar[DT]) raises:
        var n = r * c
        self.bufs[s].ensure(n)
        var x = Tensor.alloc(n)
        var mu = Scalar[DT](self.momentum)
        # optax's weights of the momentum and of the gradient at step t (the
        # walk is inside step t = `steps` + 1); torch's are μ and 1 − μ
        var w_b = mu
        var w_g = Scalar[DT](1.0) - mu
        if self.debias:
            var t = Float64(self.steps + 1)
            w_b = Scalar[DT](self.momentum / (1.0 - self.momentum ** (t + 1)))
            w_g = Scalar[DT]((1.0 - self.momentum) / (1.0 - self.momentum**t))
        var sq = 0.0
        for i in range(n):
            var gi = grad.data[i]
            var b = self.bufs[s].data[i]
            b = b + (Scalar[DT](1.0) - mu) * (gi - b)
            self.bufs[s].data[i] = b
            var u = w_b * b + w_g * gi if self.nesterov else b
            x.data[i] = u
            sq += Float64(u) * Float64(u)
        var inv = Scalar[DT](1.0 / max(sqrt(sq), MUON_EPS))
        for i in range(n):
            x.data[i] *= inv
        muon_orthogonalize_host(x, r, c, self.ns_steps)
        for i in range(n):
            param.data[i] = param.data[i] * keep - step * x.data[i]
            grad.data[i] = 0

    def _step_cuda(
        mut self, s: Int, r: Int, c: Int, mut param: Tensor, mut grad: Tensor, keep: Scalar[DT], step: Scalar[DT], ctx: DeviceContext[],
    ) raises:
        comptime if default_accelerator().is_nvidia_gpu():
            var n = r * c
            var k = min(r, c)
            var nblk = (n + TPB - 1) // TPB
            self._alloc_cuda(s, ctx)
            var cur = self.xs[s].dev.value()
            var nxt = self.x2s[s].dev.value()
            var g = self.gs[s].dev.value()
            var g2 = self.g2s[s].dev.value()
            if self.debias and self.nesterov:
                ctx.enqueue_function[_muon_momentum_debias_kernel](
                    grad.dev.value(), self.bufs[s].dev.value(), cur, Int64(n), Scalar[DT](self.momentum),
                    self.pow_dev.dev.value(), self.parts[s].dev.value(),
                    grid_dim=nblk, block_dim=TPB,
                )
            else:
                ctx.enqueue_function[_muon_momentum_kernel](
                    grad.dev.value(), self.bufs[s].dev.value(), cur, Int64(n), Scalar[DT](self.momentum),
                    Int64(1 if self.nesterov else 0), self.parts[s].dev.value(),
                    grid_dim=nblk, block_dim=TPB,
                )
            ctx.enqueue_function[_muon_inv_norm_kernel](
                self.parts[s].dev.value(), Int64(nblk), self.invs[s].dev.value(), Scalar[DT](MUON_EPS),
                grid_dim=1, block_dim=MUON_RED_TPB,
            )
            ctx.enqueue_function[_muon_scale_kernel](cur, Int64(n), self.invs[s].dev.value(), grid_dim=nblk, block_dim=TPB)
            comptime A = Float32(MUON_NS_A)
            comptime B = Float32(MUON_NS_B)
            comptime C = Float32(MUON_NS_C)
            for _ in range(self.ns_steps):
                if r <= c:
                    cublas_gemm[False, True, False](ctx, g, cur, cur, r, r, c, 0.0)          # G = X Xᵀ
                else:
                    cublas_gemm[True, False, False](ctx, g, cur, cur, c, c, r, 0.0)          # G = Xᵀ X
                ctx.enqueue_copy(g2, g)
                cublas_gemm[False, False, False](ctx, g2, g, g, k, k, k, B, C)               # G2 = b G + c G G
                ctx.enqueue_copy(nxt, cur)
                if r <= c:
                    cublas_gemm[False, False, False](ctx, nxt, g2, cur, r, c, r, A)          # a X + G2 X
                else:
                    cublas_gemm[False, False, False](ctx, nxt, cur, g2, r, c, c, A)          # a X + X G2
                var tmp = cur
                cur = nxt
                nxt = tmp
            if self.lr_dev.dev:
                ctx.enqueue_function[_muon_apply_dev_kernel](
                    param.dev.value(), cur, grad.dev.value(), Int64(n), self.lr_dev.dev.value(),
                    Scalar[DT](self.wd), Scalar[DT](self.rms * sqrt(Float64(max(r, c)))),
                    grid_dim=nblk, block_dim=TPB,
                )
            else:
                ctx.enqueue_function[_muon_apply_kernel](
                    param.dev.value(), cur, grad.dev.value(), Int64(n), keep, step, grid_dim=nblk, block_dim=TPB,
                )
        else:
            raise Error("Muon._step_cuda: not an NVIDIA build")
