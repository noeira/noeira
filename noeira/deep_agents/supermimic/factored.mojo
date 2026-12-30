# +--------------------------------------------------------------------------+ #
# | SuperMimic: the factored survival–tracking critic (T1)
# +--------------------------------------------------------------------------+ #
"""Taming First-Order Gradients (2612.05318) group (B), without its Sobolev
term (*Taming First-Order Gradients*, arXiv 2612.05318).

The critic is

    V(s) = (1 − F(s)) · softplus(V_alive(s))

V_alive is the critic network as before (its output is now a pre-softplus
value); F(s) = σ(φ(s)) is a second network of the critic's widths and
inputs, the DISCOUNTED probability of failing from s: F(s) ≈ E[γ_f^T], T the
step of the fall, γ_f = 0.995. The imagined objective and the TD(λ) targets
use the tracking discount γ = 0.98 instead of the config's 0.99.

Where the product shows:

- the bootstrap V(s_H) of the imagined return (`imagination.sm_imagine_v`):
  its gradient into s_H is, by the product rule,
      ∂V = (1 − F) σ(u) ∂u − softplus(u) F (1 − F) ∂φ,   u = V_alive(s)
  so the policy's gradient carries the fall risk beyond the horizon;
- the critic's fit (`blocks/critic_fit_step.sm_value_fit`): V on every
  imagined state is the product (F detached) and the MSE trains V_alive
  only, through (1 − F) σ(u);
- F's own fit (`FailureFitStep`), BCE on 16-step windows of REAL replay rows
  starting at s_0:
      y = γ_f^j                    the window's first done flag at step j
      y = γ_f^16 · F(s_16)         no done in the window (F detached)
  (the replay's `done` at window step j − 1 is the label of row t + j: a
  window that ends on a terminal row has its fall at j = 16 or, when the row
  before it carries the label too, at j = 15; the earlier one is taken).
"""

from std.math import ceildiv, exp, log

from max.gpu import global_idx
from max.gpu.host import DeviceContext

from noeira.deep_agents.supermimic.config import SMConfigT, SMCriticOf
from noeira.deep_agents.supermimic.heads import SMHeadLayout
from noeira.deep_agents.supermimic.kinematics import FP, Q4
from noeira.deep_agents.supermimic.lanes import sm_copy, sm_critic_in, talloc, tp
from noeira.deep_agents.supermimic.motion_library import sm_goal_window_lane
from noeira.deep_agents.supermimic.policy import sm_root_error_lane
from noeira.deep_agents.supermimic.robot import SMDims, TrackingRobot
from noeira.nn.constants import DT
from noeira.nn.core.tensor import TensorImpl
from noeira.nn.core.tensor_refs import TensorRefs
from noeira.nn.optimizer.adam import Adam


comptime SM_FACT_GAMMA: Float64 = 0.98       # tracking
comptime SM_FACT_GAMMA_F: Float64 = 0.995    # failure
comptime SM_FACT_K: Int = 16                 # F's real windows
comptime SM_FACT_CLIP: Float64 = 1.0

comptime FPi = Pointer[Int32, MutAnyOrigin]
comptime _TPB: Int = 64


@always_inline
def _sig(x: Scalar[DT]) -> Scalar[DT]:
    return Scalar[DT](1) / (Scalar[DT](1) + exp(-x)) if x >= 0 else exp(x) / (Scalar[DT](1) + exp(x))


@always_inline
def _softplus(x: Scalar[DT]) -> Scalar[DT]:
    return max(x, Scalar[DT](0)) + log(Scalar[DT](1) + exp(-abs(x)))


# ── σ in place ──────────────────────────────────────────────────────────────
def _k_sigmoid(n: Int64, p: FP[DT]):
    var i = Int(global_idx.x)
    if i < Int(n):
        p[unsafe_offset=i] = _sig(p[unsafe_offset=i])


def sm_sigmoid[target: StaticString](ctx: Optional[DeviceContext[]], n: Int, p: FP[DT]) raises:
    """Sigmoid in place: p = σ(p)."""
    comptime if target == "gpu":
        ctx.value().enqueue_function[_k_sigmoid](Int64(n), p, grid_dim=ceildiv(n, _TPB), block_dim=_TPB)
    else:
        for i in range(n):
            p[unsafe_offset=i] = _sig(p[unsafe_offset=i])


# ── the product and its VJP ─────────────────────────────────────────────────
@always_inline
def _factor_lane(i: Int, u: FP[DT], f: FP[DT], v: FP[DT]):
    v[unsafe_offset=i] = (Scalar[DT](1) - f[unsafe_offset=i]) * _softplus(u[unsafe_offset=i])


def _k_factor(n: Int64, u: FP[DT], f: FP[DT], v: FP[DT]):
    var i = Int(global_idx.x)
    if i < Int(n):
        _factor_lane(i, u, f, v)


def sm_factor_v[target: StaticString](ctx: Optional[DeviceContext[]], n: Int, u: FP[DT], f: FP[DT], v: FP[DT]) raises:
    """Computes v = (1 − F) · softplus(u); `f` holds F = σ(φ) (probabilities)."""
    comptime if target == "gpu":
        ctx.value().enqueue_function[_k_factor](Int64(n), u, f, v, grid_dim=ceildiv(n, _TPB), block_dim=_TPB)
    else:
        for i in range(n):
            _factor_lane(i, u, f, v)


@always_inline
def _factor_back_lane(i: Int, u: FP[DT], f: FP[DT], gv: FP[DT], gu: FP[DT], gphi: FP[DT]):
    var F = f[unsafe_offset=i]
    var x = u[unsafe_offset=i]
    var g = gv[unsafe_offset=i]
    gu[unsafe_offset=i] = g * (Scalar[DT](1) - F) * _sig(x)
    gphi[unsafe_offset=i] = -g * _softplus(x) * F * (Scalar[DT](1) - F)


def _k_factor_back(n: Int64, u: FP[DT], f: FP[DT], gv: FP[DT], gu: FP[DT], gphi: FP[DT]):
    var i = Int(global_idx.x)
    if i < Int(n):
        _factor_back_lane(i, u, f, gv, gu, gphi)


def sm_factor_v_back[target: StaticString](
    ctx: Optional[DeviceContext[]], n: Int, u: FP[DT], f: FP[DT], gv: FP[DT], gu: FP[DT], gphi: FP[DT]
) raises:
    """The product rule: gu = gv (1 − F) σ(u) (into V_alive's output), gφ =
    −gv softplus(u) F (1 − F) (into F's logit)."""
    comptime if target == "gpu":
        ctx.value().enqueue_function[_k_factor_back](Int64(n), u, f, gv, gu, gphi, grid_dim=ceildiv(n, _TPB), block_dim=_TPB)
    else:
        for i in range(n):
            _factor_back_lane(i, u, f, gv, gu, gphi)


def _k_add(n: Int64, dst: FP[DT], src: FP[DT]):
    var i = Int(global_idx.x)
    if i < Int(n):
        dst[unsafe_offset=i] += src[unsafe_offset=i]


def sm_add_p[target: StaticString](ctx: Optional[DeviceContext[]], n: Int, dst: FP[DT], src: FP[DT]) raises:
    """Accumulates in place: dst += src."""
    comptime if target == "gpu":
        ctx.value().enqueue_function[_k_add](Int64(n), dst, src, grid_dim=ceildiv(n, _TPB), block_dim=_TPB)
    else:
        for i in range(n):
            dst[unsafe_offset=i] += src[unsafe_offset=i]


# ── the critic's minibatch loss through the product (F detached) ────────────
@always_inline
def _fmse_lane(i: Int, mb: Int, idx: FP[DT], f: FP[DT], u: FP[DT], y: FP[DT], g: FP[DT], sq: FP[DT]):
    var F = f[unsafe_offset=Int(idx[unsafe_offset=i])]
    var x = u[unsafe_offset=i]
    var d = (Scalar[DT](1) - F) * _softplus(x) - y[unsafe_offset=i]
    sq[unsafe_offset=i] = d * d
    g[unsafe_offset=i] = Scalar[DT](2) * d / Scalar[DT](mb) * (Scalar[DT](1) - F) * _sig(x)


def _k_fmse(mb: Int64, idx: FP[DT], f: FP[DT], u: FP[DT], y: FP[DT], g: FP[DT], sq: FP[DT]):
    var i = Int(global_idx.x)
    if i < Int(mb):
        _fmse_lane(i, Int(mb), idx, f, u, y, g, sq)


def sm_fmse[target: StaticString](
    ctx: Optional[DeviceContext[]], mb: Int, idx: FP[DT], f: FP[DT], u: FP[DT], y: FP[DT], g: FP[DT], sq: FP[DT]
) raises:
    """`sm_mse` on V = (1 − F[idx]) softplus(u): the squared errors, and the
    gradient into u (V_alive's output); F of each row is read through the
    minibatch's row indices `idx` (exact floats)."""
    comptime if target == "gpu":
        ctx.value().enqueue_function[_k_fmse](Int64(mb), idx, f, u, y, g, sq, grid_dim=ceildiv(mb, _TPB), block_dim=_TPB)
    else:
        for i in range(mb):
            _fmse_lane(i, mb, idx, f, u, y, g, sq)


# ── F's fit: inputs, labels, BCE ────────────────────────────────────────────
def _k_f_inputs[R: TrackingRobot](
    nb: Int64, k: Int64, rows: FP[DT], table: FP[DT], last: FPi,
    states: FP[DT], frame: FPi, done: FP[DT],
    st2: FP[DT], g2: FP[DT], e2: FP[DT], fail: FP[DT],
):
    """Window c of nb (t-major `windows_at` outputs, k steps): rows c (s_0 at
    its frame) and nb + c (s_k at its frame) of the critic's input parts, and
    the window's first done step (0: none)."""
    comptime D = SMDims[R]
    comptime L = SMHeadLayout[R]
    var c = Int(global_idx.x)
    var N = Int(nb)
    if c >= N:
        return
    var K = Int(k)
    var f0 = Int(frame[unsafe_offset=c])
    var fl = Int(frame[unsafe_offset=(K - 1) * N + c])
    var fk = min(fl + 1, Int(last[unsafe_offset=fl]))
    for j in range(2):
        var r = j * N + c
        var f = f0 if j == 0 else fk
        var src = states.unsafe_offset(((0 if j == 0 else K) * N + c) * D.S)
        var dst = st2.unsafe_offset(r * D.S)
        for q in range(D.S):
            dst[unsafe_offset=q] = src[unsafe_offset=q]
        sm_goal_window_lane[R](rows, f, Int(last[unsafe_offset=f]), table.unsafe_offset(L.Q0), g2.unsafe_offset(r * D.GOAL))
        var rr = rows.unsafe_offset(f * D.S)
        sm_root_error_lane[DT](
            dst, Q4[DT](rr[unsafe_offset=0], rr[unsafe_offset=1], rr[unsafe_offset=2], 0),
            Q4[DT](rr[unsafe_offset=3], rr[unsafe_offset=4], rr[unsafe_offset=5], rr[unsafe_offset=6]),
            e2.unsafe_offset(r * D.EROOT),
        )
    var first = 0
    for j in range(1, K + 1):
        if first == 0 and done[unsafe_offset=(j - 1) * N + c] > Scalar[DT](0.5):
            first = j
    fail[unsafe_offset=c] = Scalar[DT](first)


def _k_f_bce(
    nb: Int64, k: Int64, gamma_f: Scalar[DT], fail: FP[DT], fk: FP[DT], phi0: FP[DT], g: FP[DT], stats: FP[DT],
):
    """y = γ_f^j (fall at j) or γ_f^k F(s_k); g = (σ(φ_0) − y) / nb; stats:
    [BCE, F(s_0), y, fallen] per window."""
    var c = Int(global_idx.x)
    if c >= Int(nb):
        return
    var j = Int(fail[unsafe_offset=c])
    var y: Scalar[DT]
    if j > 0:
        y = Scalar[DT](1)
        for _ in range(j):
            y *= gamma_f
    else:
        y = fk[unsafe_offset=c]
        for _ in range(Int(k)):
            y *= gamma_f
    var x = phi0[unsafe_offset=c]
    var p = _sig(x)
    g[unsafe_offset=c] = (p - y) / Scalar[DT](Int(nb))
    # BCE with logits, stable: max(x, 0) − x y + log(1 + e^{−|x|})
    stats[unsafe_offset=4 * c] = max(x, Scalar[DT](0)) - x * y + log(Scalar[DT](1) + exp(-abs(x)))
    stats[unsafe_offset=4 * c + 1] = p
    stats[unsafe_offset=4 * c + 2] = y
    stats[unsafe_offset=4 * c + 3] = Scalar[DT](1) if j > 0 else Scalar[DT](0)


@fieldwise_init
struct SMFailureFit(Copyable, Movable):
    var bce: Float64
    var f_mean: Float64
    var y_mean: Float64
    var fallen: Float64          # share of windows with a fall


struct FailureFitStep[C: SMConfigT](Movable):
    """F's BCE step on B real windows of SM_FACT_K steps (device). Holds its
    Adam (the critic's lr) and the input buffers."""
    var opt: Adam
    var adopted: Bool
    var st2: TensorImpl[DT]
    var g2: TensorImpl[DT]
    var e2: TensorImpl[DT]
    var cin: TensorImpl[DT]
    var cin0: TensorImpl[DT]
    var cink: TensorImpl[DT]
    var fail: TensorImpl[DT]
    var fk: TensorImpl[DT]
    var phi0: TensorImpl[DT]
    var g: TensorImpl[DT]
    var gin: TensorImpl[DT]
    var stats: TensorImpl[DT]
    var n: Int

    def __init__(out self):
        self.opt = Adam(lr=Scalar[DT](Self.C.DEF_LR))
        self.adopted = False
        self.st2 = TensorImpl[DT].alloc(1)
        self.g2 = TensorImpl[DT].alloc(1)
        self.e2 = TensorImpl[DT].alloc(1)
        self.cin = TensorImpl[DT].alloc(1)
        self.cin0 = TensorImpl[DT].alloc(1)
        self.cink = TensorImpl[DT].alloc(1)
        self.fail = TensorImpl[DT].alloc(1)
        self.fk = TensorImpl[DT].alloc(1)
        self.phi0 = TensorImpl[DT].alloc(1)
        self.g = TensorImpl[DT].alloc(1)
        self.gin = TensorImpl[DT].alloc(1)
        self.stats = TensorImpl[DT].alloc(1)
        self.n = 0

    def __init__(out self, *, deinit move: Self):
        self.opt = move.opt^
        self.adopted = move.adopted
        self.st2 = move.st2^
        self.g2 = move.g2^
        self.e2 = move.e2^
        self.cin = move.cin^
        self.cin0 = move.cin0^
        self.cink = move.cink^
        self.fail = move.fail^
        self.fk = move.fk^
        self.phi0 = move.phi0^
        self.g = move.g^
        self.gin = move.gin^
        self.stats = move.stats^
        self.n = move.n

    def _alloc[target: StaticString](mut self, B: Int, ctx: Optional[DeviceContext[]]) raises:
        comptime D = SMDims[Self.C.ROBOT]
        if self.n == B:
            return
        self.st2 = talloc[target](2 * B * D.S, ctx)
        self.g2 = talloc[target](2 * B * D.GOAL, ctx)
        self.e2 = talloc[target](2 * B * D.EROOT, ctx)
        self.cin = talloc[target](2 * B * D.CRITIC_IN, ctx)
        self.cin0 = talloc[target](B * D.CRITIC_IN, ctx)
        self.cink = talloc[target](B * D.CRITIC_IN, ctx)
        self.fail = talloc[target](B, ctx)
        self.fk = talloc[target](B, ctx)
        self.phi0 = talloc[target](B, ctx)
        self.g = talloc[target](B, ctx)
        self.gin = talloc[target](B * D.CRITIC_IN, ctx)
        self.stats = talloc[target](4 * B, ctx)
        self.n = B

    def step[B: Int](
        mut self, ctx: DeviceContext[], mut fnet: SMCriticOf[Self.C], rows: FP[DT], table: FP[DT], last: FPi,
        states: FP[DT], frame: FPi, done: FP[DT], xi: FP[DT], gamma_f: Float64, k: Int, want_stats: Bool = False,
    ) raises -> SMFailureFit:
        """One BCE step on B device windows (`windows_at`'s t-major outputs,
        `k` steps, frames of the k transition rows)."""
        comptime R = Self.C.ROBOT
        comptime D = SMDims[R]
        comptime T = "gpu"
        var octx = Optional(ctx)
        self._alloc[T](B, octx)
        if not self.adopted:
            self.opt.adopt[T](fnet, octx)
            self.adopted = True
        ctx.enqueue_function[_k_f_inputs[R]](
            Int64(B), Int64(k), rows, table, last, states, frame, done,
            tp[T](self.st2), tp[T](self.g2), tp[T](self.e2), tp[T](self.fail),
            grid_dim=ceildiv(B, _TPB), block_dim=_TPB,
        )
        sm_critic_in[T, R](octx, 2 * B, B, tp[T](self.st2), tp[T](self.g2), xi, tp[T](self.e2), tp[T](self.cin))
        sm_copy[T](octx, self.cin0, 0, self.cin, 0, B * D.CRITIC_IN)
        sm_copy[T](octx, self.cink, 0, self.cin, B * D.CRITIC_IN, B * D.CRITIC_IN)
        # F(s_k), detached
        fnet.forward[T, B](TensorRefs[1, _, DT](self.cink), self.fk, octx)
        sm_sigmoid[T](octx, B, tp[T](self.fk))
        fnet.forward[T, B](TensorRefs[1, _, DT](self.cin0), self.phi0, octx)
        ctx.enqueue_function[_k_f_bce](
            Int64(B), Int64(k), Scalar[DT](gamma_f), tp[T](self.fail), tp[T](self.fk), tp[T](self.phi0), tp[T](self.g), tp[T](self.stats),
            grid_dim=ceildiv(B, _TPB), block_dim=_TPB,
        )
        fnet.zero_grad[T](octx)
        fnet.vjp[T, B](TensorRefs[1, _, DT](self.cin0), self.g, TensorRefs[1, _, DT](self.gin), octx)
        _ = self.opt.clip_grads[T](fnet, Scalar[DT](SM_FACT_CLIP), octx)
        self.opt.step[T](fnet, octx)
        if not want_stats:
            return SMFailureFit(0, 0, 0, 0)
        self.stats.download(ctx)
        var s = List[Float64](length=4, fill=0.0)
        for c in range(B):
            for q in range(4):
                s[q] += Float64(self.stats.data[4 * c + q])
        return SMFailureFit(s[0] / Float64(B), s[1] / Float64(B), s[2] / Float64(B), s[3] / Float64(B))
