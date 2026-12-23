"""Initializer — storage-native weight/bias init (trait + structs).

The storage replacement for legacy `nn.core.initializer`: target-aware and
`Tensor`-based, with NO `Pointer`. Each initializer fills the param's host
`.data` (host RNG → reproducible) and, on GPU, uploads to the device buffer —
exactly the legacy "host-fill then upload" recipe, but expressed over `Tensor`
and parametrised by `target` so one method serves CPU and GPU.

Leaves call these from the unified `make[target, INIT]` factory (init at
construction — there is no separate `reinit` pass). `init_bias` defaults to zero.

Structs:
- `Kaiming` : He-uniform  U[-sqrt(6/fan_in), +…]            (default for ReLU)
- `Xavier`  : Glorot-uniform U[-sqrt(6/(fan_in+fan_out)), …](default for Tanh)
- `Zero`    : all zeros
- `Normal[MEAN, STD]` : N(MEAN, STD) via Box-Muller         (GPT-2 init)
- `Orthogonal[NUM, DEN]` : sqrt(2) NUM / DEN times a random orthogonal matrix
- `Deterministic` : the fixed `(i % 7 - 3) * 0.1` pattern — reproduces the old
                    leaf `_init_w` so parity spikes/gates stay bit-identical.
"""

from std.math import sqrt as fsqrt, log, cos, sin
from std.random import random_float64
from max.gpu.host import DeviceContext

from noeira.nn.constants import DT
from .tensor import Tensor


comptime _TWO_PI: Float64 = 6.283185307179586


trait Initializer:
    @staticmethod
    def init_weight[target: StaticString](
        mut w: Tensor, n: Int, fan_in: Int, fan_out: Int,
        ctx: Optional[DeviceContext[]],
    ) raises:
        ...

    @staticmethod
    def init_bias[target: StaticString](
        mut b: Tensor, n: Int, ctx: Optional[DeviceContext[]]
    ) raises:
        ...


def _zero_bias[target: StaticString](
    mut b: Tensor, n: Int, ctx: Optional[DeviceContext[]]
) raises:
    """Shared zero-bias fill (host) + upload on GPU."""
    for i in range(n):
        b.data[i] = Scalar[DT](0)
    comptime if target == "gpu":
        b.upload(ctx.value())


struct Kaiming(Initializer):
    @staticmethod
    def init_weight[target: StaticString](
        mut w: Tensor, n: Int, fan_in: Int, fan_out: Int,
        ctx: Optional[DeviceContext[]],
    ) raises:
        var bound = fsqrt(6.0 / Float64(fan_in))
        for i in range(n):
            w.data[i] = Scalar[DT]((random_float64() * 2.0 - 1.0) * bound)
        comptime if target == "gpu":
            w.upload(ctx.value())

    @staticmethod
    def init_bias[target: StaticString](
        mut b: Tensor, n: Int, ctx: Optional[DeviceContext[]]
    ) raises:
        _zero_bias[target](b, n, ctx)


struct ScaledKaiming[NUM: Int, DEN: Int](Initializer):
    """He-uniform with the bound scaled by `NUM/DEN` (a rational so it is a
    comptime param). `ScaledKaiming[0, 1]` == `Zero`; `ScaledKaiming[1, 10]`
    keeps a tenth of the Kaiming magnitude — the "near-neutral but keep a little
    asymmetry" output-head init (e.g. positive-reward tasks), without the brittle
    scale-after-make surgery: wrap the leaf with `InitWith[Linear[...],
    ScaledKaiming[1, 10]]`."""

    @staticmethod
    def init_weight[target: StaticString](
        mut w: Tensor, n: Int, fan_in: Int, fan_out: Int,
        ctx: Optional[DeviceContext[]],
    ) raises:
        var bound = fsqrt(6.0 / Float64(fan_in)) * (
            Float64(Self.NUM) / Float64(Self.DEN)
        )
        for i in range(n):
            w.data[i] = Scalar[DT]((random_float64() * 2.0 - 1.0) * bound)
        comptime if target == "gpu":
            w.upload(ctx.value())

    @staticmethod
    def init_bias[target: StaticString](
        mut b: Tensor, n: Int, ctx: Optional[DeviceContext[]]
    ) raises:
        _zero_bias[target](b, n, ctx)


def _trunc_normal[target: StaticString](
    mut w: Tensor, n: Int, scale: Float64, ctx: Optional[DeviceContext[]]
) raises:
    """`scale` times a standard normal cut at 2 (Box-Muller, the draws past it
    thrown away)."""
    var i = 0
    while i < n:
        var u1 = random_float64()
        var u2 = random_float64()
        if u1 < 1e-12:
            u1 = 1e-12
        var r = fsqrt(-2.0 * log(u1))
        var z1 = r * cos(_TWO_PI * u2)
        var z2 = r * sin(_TWO_PI * u2)
        if z1 > -2.0 and z1 < 2.0:
            w.data[i] = Scalar[DT](z1 * scale)
            i += 1
        if i < n and z2 > -2.0 and z2 < 2.0:
            w.data[i] = Scalar[DT](z2 * scale)
            i += 1
    comptime if target == "gpu":
        w.upload(ctx.value())


struct TruncNormalIn(Initializer):
    """The DreamerV3 reference default winit (`trunc_normal_in`,
    embodied/jax/nets.py Initializer): z ~ N(0,1) truncated to |z| <= 2, then
    scaled by 1.1368·sqrt(1/fan_in) (1.1368 restores unit variance after the
    ±2 truncation → effective σ = sqrt(1/fan_in)). Note this is √2 SMALLER
    than Kaiming's ReLU gain — a real init-scale difference on every hidden
    layer. Box-Muller with rejection; zero bias."""

    @staticmethod
    def init_weight[target: StaticString](
        mut w: Tensor, n: Int, fan_in: Int, fan_out: Int,
        ctx: Optional[DeviceContext[]],
    ) raises:
        _trunc_normal[target](w, n, 1.1368 * fsqrt(1.0 / Float64(fan_in)), ctx)

    @staticmethod
    def init_bias[target: StaticString](
        mut b: Tensor, n: Int, ctx: Optional[DeviceContext[]]
    ) raises:
        _zero_bias[target](b, n, ctx)


struct TruncNormalHe(Initializer):
    """`TruncNormalIn` with twice the variance, 2 / fan_in: jax's `he_normal`
    (a truncated normal too), where `TruncNormalIn` is its `lecun_normal`.
    Zero bias."""

    @staticmethod
    def init_weight[target: StaticString](
        mut w: Tensor, n: Int, fan_in: Int, fan_out: Int,
        ctx: Optional[DeviceContext[]],
    ) raises:
        _trunc_normal[target](w, n, 1.1368 * fsqrt(2.0 / Float64(fan_in)), ctx)

    @staticmethod
    def init_bias[target: StaticString](
        mut b: Tensor, n: Int, ctx: Optional[DeviceContext[]]
    ) raises:
        _zero_bias[target](b, n, ctx)


struct Xavier(Initializer):
    @staticmethod
    def init_weight[target: StaticString](
        mut w: Tensor, n: Int, fan_in: Int, fan_out: Int,
        ctx: Optional[DeviceContext[]],
    ) raises:
        var bound = fsqrt(6.0 / Float64(fan_in + fan_out))
        for i in range(n):
            w.data[i] = Scalar[DT]((random_float64() * 2.0 - 1.0) * bound)
        comptime if target == "gpu":
            w.upload(ctx.value())

    @staticmethod
    def init_bias[target: StaticString](
        mut b: Tensor, n: Int, ctx: Optional[DeviceContext[]]
    ) raises:
        _zero_bias[target](b, n, ctx)


struct Zero(Initializer):
    @staticmethod
    def init_weight[target: StaticString](
        mut w: Tensor, n: Int, fan_in: Int, fan_out: Int,
        ctx: Optional[DeviceContext[]],
    ) raises:
        for i in range(n):
            w.data[i] = Scalar[DT](0)
        comptime if target == "gpu":
            w.upload(ctx.value())

    @staticmethod
    def init_bias[target: StaticString](
        mut b: Tensor, n: Int, ctx: Optional[DeviceContext[]]
    ) raises:
        _zero_bias[target](b, n, ctx)


struct Normal[MEAN: Float64, STD: Float64](Initializer):
    """N(MEAN, STD) weights via Box-Muller (GPT-2 init = Normal[0.0, 0.02]).
    fan_in/fan_out accepted for trait conformance but ignored."""

    @staticmethod
    def init_weight[target: StaticString](
        mut w: Tensor, n: Int, fan_in: Int, fan_out: Int,
        ctx: Optional[DeviceContext[]],
    ) raises:
        var i = 0
        while i < n:
            var u1 = random_float64()
            var u2 = random_float64()
            if u1 < 1e-12:
                u1 = 1e-12
            var r = fsqrt(-2.0 * log(u1))
            w.data[i] = Scalar[DT](Self.MEAN + Self.STD * r * cos(_TWO_PI * u2))
            i += 1
            if i < n:
                w.data[i] = Scalar[DT](
                    Self.MEAN + Self.STD * r * sin(_TWO_PI * u2)
                )
                i += 1
        comptime if target == "gpu":
            w.upload(ctx.value())

    @staticmethod
    def init_bias[target: StaticString](
        mut b: Tensor, n: Int, ctx: Optional[DeviceContext[]]
    ) raises:
        _zero_bias[target](b, n, ctx)


struct Orthogonal[NUM: Int = 1, DEN: Int = 1](Initializer):
    """Orthogonal init: sqrt(2) * NUM / DEN times a random matrix whose rows (or columns, if they
    are fewer) are orthonormal: `jax.nn.initializers.orthogonal` and torch's
    `orthogonal_`, the usual start of an actor and a critic. `Orthogonal[1, 100]`
    is the policy's last layer. Zero bias.

    Gram-Schmidt on the host, in double: O(min^2 max) of the two fans, a second
    or so for 2048 x 1024."""

    @staticmethod
    def init_weight[target: StaticString](
        mut w: Tensor, n: Int, fan_in: Int, fan_out: Int,
        ctx: Optional[DeviceContext[]],
    ) raises:
        if n != fan_in * fan_out:
            raise Error("Orthogonal: for a matrix, [fan_in, fan_out]")
        comptime LANES = 8
        var few = min(fan_in, fan_out)
        var long = max(fan_in, fan_out)
        var q = List[Float64](length=few * long, fill=0)
        for i in range(few * long):
            var r = fsqrt(-2.0 * log(max(random_float64(), 1e-300)))
            q[i] = r * cos(_TWO_PI * random_float64())
        var p = q.unsafe_ptr()
        var whole = long // LANES * LANES

        def along(a: Int, b: Int) {imm} -> Float64:
            var s = SIMD[DType.float64, LANES](0)
            for k in range(0, whole, LANES):
                s += p.unsafe_load[width=LANES](a * long + k) * p.unsafe_load[
                    width=LANES
                ](b * long + k)
            var t = s.reduce_add()
            for k in range(whole, long):
                t += p[unsafe_offset=a * long + k] * p[unsafe_offset=b * long + k]
            return t

        for i in range(few):
            # what it has of the ones before it, one after the other
            for j in range(i):
                var c = along(i, j)
                for k in range(0, whole, LANES):
                    p.unsafe_store(
                        i * long + k,
                        p.unsafe_load[width=LANES](i * long + k)
                        - c * p.unsafe_load[width=LANES](j * long + k),
                    )
                for k in range(whole, long):
                    p[unsafe_offset=i * long + k] -= (
                        c * p[unsafe_offset=j * long + k]
                    )
            var by = 1 / fsqrt(along(i, i))
            for k in range(long):
                p[unsafe_offset=i * long + k] *= by
        var gain = fsqrt(2.0) * Float64(Self.NUM) / Float64(Self.DEN)
        for i in range(fan_in):
            for j in range(fan_out):
                var o = i * long + j if fan_in <= fan_out else j * long + i
                w.data[i * fan_out + j] = Scalar[DT](gain * q[o])
        comptime if target == "gpu":
            w.upload(ctx.value())

    @staticmethod
    def init_bias[target: StaticString](
        mut b: Tensor, n: Int, ctx: Optional[DeviceContext[]]
    ) raises:
        _zero_bias[target](b, n, ctx)


struct Deterministic(Initializer):
    """Fixed `(i % 7 - 3) * 0.1` weight pattern (bias 0) — reproduces the old
    leaf `_init_w`, so parity spikes/gates stay bit-identical. NOT for training
    (no randomness); training uses Kaiming/Xavier."""

    @staticmethod
    def init_weight[target: StaticString](
        mut w: Tensor, n: Int, fan_in: Int, fan_out: Int,
        ctx: Optional[DeviceContext[]],
    ) raises:
        for i in range(n):
            w.data[i] = Scalar[DT]((i % 7) - 3) * 0.1
        comptime if target == "gpu":
            w.upload(ctx.value())

    @staticmethod
    def init_bias[target: StaticString](
        mut b: Tensor, n: Int, ctx: Optional[DeviceContext[]]
    ) raises:
        _zero_bias[target](b, n, ctx)
