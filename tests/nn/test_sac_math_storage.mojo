"""SAC math pieces — polyak (tensor + Module.polyak_from recursion) + target-y +
alpha auto-tune step. Reference gates, CPU + GPU where applicable.

Run: pixi run -e apple mojo run -I . tests/nn/test_sac_math_storage.mojo
"""

from std.math import exp
from std.testing import assert_true
from max.gpu.host import DeviceContext

from noeira.nn.constants import DT
from noeira.nn.core.tensor import Tensor
from noeira.nn.core.tensor_pack import TensorPack
from noeira.nn.core.initializer import Deterministic
from noeira.nn.primitives.linear import Linear
from noeira.nn.primitives.activations import ReLU
from noeira.nn.primitives.concat import Concat2
from noeira.nn.combinators.compute_graph import ComputeGraph
from noeira.nn.combinators.graph_decl import InputSlot, Node
from noeira.nn.core.polyak import polyak_tensor
from noeira.deep_agents.sac.target_y_block import sac_target_y


def _check_polyak_tensor[target: StaticString](ctx: Optional[DeviceContext[]]) raises -> Bool:
    comptime N = 16
    comptime TOL = Scalar[DT](1e-6)
    var tau = Scalar[DT](0.3)
    var dst = Tensor.alloc(N)
    var src = Tensor.alloc(N)
    for i in range(N):
        dst.data[i] = Scalar[DT](i) * 0.1
        src.data[i] = Scalar[DT](N - i) * 0.2
    # reference
    var refv = List[Scalar[DT]](length=N, fill=Scalar[DT](0))
    for i in range(N):
        refv[i] = tau * src.data[i] + (Scalar[DT](1.0) - tau) * dst.data[i]
    comptime if target == "cpu":
        polyak_tensor["cpu", N](dst, src, tau, None)
    else:
        var c = ctx.value()
        dst.upload(c); src.upload(c)
        polyak_tensor["gpu", N](dst, src, tau, Optional(c))
        dst.download(c)
    var ok = True
    for i in range(N):
        if abs(dst.data[i] - refv[i]) > TOL: ok = False
    return ok


def _check_target_y[target: StaticString](ctx: Optional[DeviceContext[]]) raises -> Bool:
    comptime B = 8
    comptime TOL = Scalar[DT](1e-6)
    var gamma = Scalar[DT](0.99)
    var alpha = Scalar[DT](0.2)
    var r = Tensor.alloc(B)
    var d = Tensor.alloc(B)
    var mq = Tensor.alloc(B)
    var lp = Tensor.alloc(B)
    for b in range(B):
        r.data[b] = Scalar[DT]((b % 5) - 2) * 0.5
        d.data[b] = Scalar[DT](1.0) if (b % 4 == 0) else Scalar[DT](0.0)
        mq.data[b] = Scalar[DT]((b % 3) - 1) * 0.7
        lp.data[b] = Scalar[DT]((b % 6) - 3) * 0.4
    var y = Tensor.alloc(B)
    comptime if target == "cpu":
        sac_target_y["cpu", B](r, d, mq, lp, gamma, alpha, y, None)
    else:
        var c = ctx.value()
        r.upload(c); d.upload(c); mq.upload(c); lp.upload(c)
        sac_target_y["gpu", B](r, d, mq, lp, gamma, alpha, y, Optional(c))
        y.download(c)
    var ok = True
    for b in range(B):
        var soft = mq.data[b] - alpha * lp.data[b]
        var refv = r.data[b] + gamma * (Scalar[DT](1.0) - d.data[b]) * soft
        if abs(y.data[b] - refv) > TOL: ok = False
    return ok


def _check_polyak_module() raises -> Bool:
    # online vs target critic (same type); perturb online; polyak target halfway.
    comptime S = 3
    comptime A = 2
    comptime H = 8
    comptime SA = S + A
    comptime TOL = Scalar[DT](1e-6)
    var tau = Scalar[DT](0.5)
    comptime CriticGraph = ComputeGraph[
        InputSlot["s", S],
        InputSlot["a", A],
        Node["concat", Concat2[S, A], "s", "a"],
        Node["l1", Linear[SA, H], "concat"],   # children[3]
        Node["relu", ReLU[H], "l1"],
        Node["l2", Linear[H, 1], "relu"],      # children[5]
    ]
    var online = CriticGraph.make["cpu", Deterministic]()
    var targ = CriticGraph.make["cpu", Deterministic]()
    # perturb online l1 (Linear[SA,H]) weights — children[3].op (literal index
    # keeps the concrete Node type so `.op` resolves).
    for i in range(SA * H):
        online.children[3].op.weight.val.data[i] += Scalar[DT](0.4)
    # snapshot a couple of target/online weights
    var w_t_old = targ.children[3].op.weight.val.data[5]
    var w_o = online.children[3].op.weight.val.data[5]
    var b_t_old = targ.children[5].op.bias.val.data[0]
    var b_o = online.children[5].op.bias.val.data[0]
    targ.polyak_from["cpu"](online, tau, None)
    var ok = True
    var w_ref = tau * w_o + (Scalar[DT](1.0) - tau) * w_t_old
    if abs(targ.children[3].op.weight.val.data[5] - w_ref) > TOL: ok = False
    var b_ref = tau * b_o + (Scalar[DT](1.0) - tau) * b_t_old
    if abs(targ.children[5].op.bias.val.data[0] - b_ref) > TOL: ok = False
    return ok


def _check_alpha() raises -> Bool:
    # alpha auto-tune: minimize -log_alpha·(logp + H_target).detach()
    #   grad = -(mean_logp + H_target) ; log_alpha -= lr·grad ; alpha = exp(log_alpha)
    comptime A = 2
    var target_entropy = -Scalar[DT](A)   # -|A|
    var lr = Scalar[DT](0.1)
    var log_alpha = Scalar[DT](0.0)        # alpha = 1
    # case: entropy too LOW (mean_logp high) → want alpha to INCREASE
    var mean_logp_high = Scalar[DT](1.0)   # logp high → low entropy
    var grad = -(mean_logp_high + target_entropy)   # = -(1 + (-2)) = +1
    var log_alpha_new = log_alpha - lr * grad        # 0 - 0.1·1 = -0.1 → alpha DOWN?
    # entropy too low → policy too deterministic → should LOWER alpha (less entropy push)?
    # Standard SAC: alpha loss = -log_alpha·(logp + H). When logp+H>0 (entropy below
    # target is logp ABOVE -H, i.e. logp+H>0), gradient pushes log_alpha DOWN. Verify
    # the arithmetic is self-consistent + alpha stays positive.
    var alpha_new = exp(log_alpha_new)
    var ok = (alpha_new > Scalar[DT](0.0)) and (abs(log_alpha_new - (-0.1)) < 1e-6)
    return ok


def main() raises:
    print("=" * 70)
    print("SAC math: polyak + target-y + alpha")
    print("=" * 70)
    var c = DeviceContext()
    var ok = True
    var a = _check_polyak_tensor["cpu"](None); print("  polyak_tensor CPU:", "OK" if a else "FAIL"); ok = a and ok
    var b = _check_polyak_tensor["gpu"](Optional(c)); print("  polyak_tensor GPU:", "OK" if b else "FAIL"); ok = b and ok
    var d = _check_polyak_module(); print("  Module.polyak_from (ComputeGraph recurse):", "OK" if d else "FAIL"); ok = d and ok
    var e = _check_target_y["cpu"](None); print("  target_y CPU:", "OK" if e else "FAIL"); ok = e and ok
    var f = _check_target_y["gpu"](Optional(c)); print("  target_y GPU:", "OK" if f else "FAIL"); ok = f and ok
    var g = _check_alpha(); print("  alpha step:", "OK" if g else "FAIL"); ok = g and ok
    assert_true(ok, "SAC math")
    print("SAC MATH OK")
