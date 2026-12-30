# +--------------------------------------------------------------------------+ #
# | SuperMimic: the per-lane clip of the action gradient
# +--------------------------------------------------------------------------+ #
"""The per-sample clip of ∇PO ("NablaPO", arXiv 2611.39503; `--act-clip K`).

In the imagined rollout's reverse scan, ∂(−J/H)/∂a_t of a few lanes can be
orders of magnitude above the others' (a fall ahead, a stiff contact), and
those lanes then are the batch's gradient. At EVERY step of the scan, each
lane's row of ∂/∂a_t is scaled down to at most K x the batch's median row
norm, before it enters the policy's reverse pass: so the clip also bounds
what reaches the earlier steps through the policy's inputs. The median is
over the rows that carry a gradient (an exactly zero row does not count).
The paper's K is 3. It is not the global norm clip of the update
(`ActorStep`), which scales all lanes together.

The norms are computed where the gradient lives; the median on the host (N
floats per step). With no row above the threshold the gradient is not touched.
"""

from std.math import ceildiv, sqrt

from max.gpu import global_idx
from max.gpu.host import DeviceContext

from noeira.deep_agents.supermimic.kinematics import FP
from noeira.deep_agents.supermimic.lanes import tp
from noeira.nn.constants import DT
from noeira.nn.core.tensor import TensorImpl


comptime _TPB: Int = 64


@fieldwise_init
struct SMClipStats(Copyable, Movable):
    """Sums over the steps of one scan."""
    var rows: Int             # rows with a gradient
    var clipped: Int          # of them, above the threshold
    var norm: Float64         # the rows' norms, summed
    var cut: Float64          # what the clip took off that sum

    def share(self) -> Float64:
        return Float64(self.clipped) / Float64(max(self.rows, 1))

    def cut_share(self) -> Float64:
        return self.cut / self.norm if self.norm > 0.0 else 0.0


@always_inline
def _norm_lane[n: Int](b: Int, g: FP[DT], nrm: FP[DT]):
    var s = Scalar[DT](0)
    for j in range(n):
        var x = g[unsafe_offset=b * n + j]
        s += x * x
    nrm[unsafe_offset=b] = sqrt(s)


def _k_norm[n: Int](nb: Int64, g: FP[DT], nrm: FP[DT]):
    var b = Int(global_idx.x)
    if b < Int(nb):
        _norm_lane[n](b, g, nrm)


@always_inline
def _scale_lane[n: Int](b: Int, g: FP[DT], k: FP[DT]):
    var s = k[unsafe_offset=b]
    if s < 1:
        for j in range(n):
            g[unsafe_offset=b * n + j] *= s


def _k_scale[n: Int](nb: Int64, g: FP[DT], k: FP[DT]):
    var b = Int(global_idx.x)
    if b < Int(nb):
        _scale_lane[n](b, g, k)


def sm_median_scales(nb: Int, kappa: Float64, nrm: TensorImpl[DT], mut scale: TensorImpl[DT], mut st: SMClipStats) -> Bool:
    """`scale[b] = min(1, kappa x median / nrm[b])`, the median over the
    positive norms (the mean of the middle two for an even count). Adds to
    `st`; returns whether any row is scaled."""
    if len(scale.data) < nb:         # a device tensor starts without host storage
        scale.data = List[Scalar[DT]](length=nb, fill=Scalar[DT](1))
    var live = List[Scalar[DT]]()
    for b in range(nb):
        if nrm.data[b] > 0:
            live.append(nrm.data[b])
    var m = len(live)
    if m == 0:
        return False
    sort(live)
    var med = 0.5 * (Float64(live[(m - 1) // 2]) + Float64(live[m // 2]))
    var thr = kappa * med
    var any = False
    for b in range(nb):
        var v = Float64(nrm.data[b])
        scale.data[b] = 1
        if not v > 0.0:
            continue
        st.rows += 1
        st.norm += v
        if v > thr:
            scale.data[b] = Scalar[DT](thr / v)
            st.clipped += 1
            st.cut += v - thr
            any = True
    return any


def sm_clip_rows[target: StaticString, n: Int](
    ctx: Optional[DeviceContext[]], nb: Int, kappa: Float64, g: FP[DT], mut nrm: TensorImpl[DT], mut scale: TensorImpl[DT],
    mut st: SMClipStats,
) raises:
    """Clip the `nb` rows of `g` [nb·n] in place (on `target`); `nrm` and
    `scale` [nb] are work tensors on `target`."""
    comptime if target == "gpu":
        ctx.value().enqueue_function[_k_norm[n]](Int64(nb), g, tp[target](nrm), grid_dim=ceildiv(nb, _TPB), block_dim=_TPB)
        nrm.download(ctx.value())
    else:
        for b in range(nb):
            _norm_lane[n](b, g, tp[target](nrm))
    if not sm_median_scales(nb, kappa, nrm, scale, st):
        return
    comptime if target == "gpu":
        scale.upload_resident(ctx.value())
        ctx.value().enqueue_function[_k_scale[n]](Int64(nb), g, tp[target](scale), grid_dim=ceildiv(nb, _TPB), block_dim=_TPB)
    else:
        for b in range(nb):
            _scale_lane[n](b, g, tp[target](scale))
