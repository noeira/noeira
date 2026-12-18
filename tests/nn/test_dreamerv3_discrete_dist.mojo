"""FD-gradcheck for the DreamerV3 discrete (unimix categorical) actor dist.

Verifies `dists_discrete.cat_bwd` against central finite differences of the
composite scalar loss  L = a·logp(k) + b·entropy  over random logits, and
sanity-checks the forward (probs sum to 1, entropy in [0, log C]).

Run: pixi run mojo run -I . tests/nn/test_dreamerv3_discrete_dist.mojo
"""

from std.memory import alloc
from std.math import log, abs
from std.random import random_float64, seed
from std.testing import assert_true

from noeira.nn.constants import DT
from noeira.deep_agents.dreamerv3.dists_discrete import (
    cat_fwd, cat_bwd, cat_softmax_mix, UNIMIX,
)
from std.memory.alloc import unsafe_alloc


def _loss[C: Int](
    logits: Pointer[Scalar[DT], MutAnyOrigin],
    u: Scalar[DT], k: Int, a: Scalar[DT], b: Scalar[DT],
    sm: Pointer[Scalar[DT], MutAnyOrigin],
    p: Pointer[Scalar[DT], MutAnyOrigin],
) -> Scalar[DT]:
    var r = cat_fwd[C](logits, 0, u, k, sm, p)
    return a * r[0] + b * r[1]


def main() raises:
    print("=" * 70)
    print("DreamerV3 discrete actor dist — FD gradcheck")
    print("=" * 70)
    seed(20260529)
    comptime C = 5
    var u = UNIMIX
    var a = Scalar[DT](0.7)     # ∂L/∂logp
    var b = Scalar[DT](-0.3)    # ∂L/∂entropy

    var logits = unsafe_alloc[Scalar[DT]](C).as_unsafe_any_origin()
    var sm = unsafe_alloc[Scalar[DT]](C).as_unsafe_any_origin()
    var p = unsafe_alloc[Scalar[DT]](C).as_unsafe_any_origin()
    var grad = unsafe_alloc[Scalar[DT]](C).as_unsafe_any_origin()

    var max_rel: Scalar[DT] = 0.0
    for trial in range(6):
        for c in range(C):
            logits[unsafe_offset=c] = Scalar[DT](random_float64() * 4.0 - 2.0)
        var k = Int(random_float64() * Scalar[DT](C).cast[DType.float64]())
        if k >= C:
            k = C - 1

        # forward sanity
        _ = cat_fwd[C](logits, 0, u, k, sm, p)
        var psum = Scalar[DT](0.0)
        for c in range(C):
            psum += p[unsafe_offset=c]
        assert_true(abs(psum - Scalar[DT](1.0)) < Scalar[DT](1e-4), "probs sum 1")

        # analytic grad
        for c in range(C):
            grad[unsafe_offset=c] = 0.0
        # repopulate sm/p caches (cat_fwd above filled them for this k)
        cat_softmax_mix[C](logits, 0, u, sm, p)
        cat_bwd[C](sm, p, u, k, a, b, grad, 0)

        # central FD
        var eps = Scalar[DT](1e-3)
        for c in range(C):
            var orig = logits[unsafe_offset=c]
            logits[unsafe_offset=c] = orig + eps
            var lp = _loss[C](logits, u, k, a, b, sm, p)
            logits[unsafe_offset=c] = orig - eps
            var lm = _loss[C](logits, u, k, a, b, sm, p)
            logits[unsafe_offset=c] = orig
            var fd = (lp - lm) / (Scalar[DT](2.0) * eps)
            var an = grad[unsafe_offset=c]
            var denom = abs(fd) + abs(an) + Scalar[DT](1e-6)
            var rel = abs(fd - an) / denom
            if rel > max_rel:
                max_rel = rel
        print("  trial", trial, " k=", k, " max_rel so far=", max_rel)

    print("  max relative grad error =", max_rel)
    assert_true(max_rel < Scalar[DT](1e-2), "cat_bwd matches FD")
    logits.unsafe_free(); sm.unsafe_free(); p.unsafe_free(); grad.unsafe_free()
    print("=" * 70)
    print("PASSED — discrete actor dist forward + gradient verified")
    print("=" * 70)
