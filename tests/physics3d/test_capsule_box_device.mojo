"""`box_capsule_manifold` in a kernel against the host's, float32.

A capsule about and through a box, 8,192 poses; the host's is held against
MuJoCo by `test_capsule_box_sweep`. A pose may have another number of contacts
only at a threshold (`MAY_DIFFER`).

    pixi run -e apple mojo run -I . tests/physics3d/test_capsule_box_device.mojo

MEASURED (28 Dec 2026, Apple M1 Pro): the capsule touches in 5,583 poses, 4,454
contacts have its axis in the box, no pose has other contacts; the worst
distance 6.0e-8, position 2.4e-6, normal 2.2e-4. NOT RUN YET on NVIDIA.
"""

from std.math import abs, sqrt
from std.sys import has_accelerator
from std.testing import assert_true
from max.gpu import global_idx
from max.gpu.host import DeviceContext

from noeira.nn.core.ptr import mptr
from noeira.physics3d.collision.collision_primitives import (
    box_capsule_manifold, CB_MAX_POINTS,
)

comptime F = Float32
comptime P = Pointer[F, MutAnyOrigin]
comptime N = 8192
comptime IN = 7
comptime OUT = 1 + 7 * CB_MAX_POINTS
comptime TOL = 2e-5
comptime MAY_DIFFER = 8


@always_inline
def _one(x: P, o: P, i: Int):
    var dist = Array[F, CB_MAX_POINTS](fill=0)
    var pos = Array[F, 3 * CB_MAX_POINTS](fill=0)
    var nrm = Array[F, 3 * CB_MAX_POINTS](fill=0)
    var b = i * IN
    var n = box_capsule_manifold[DType.float32](
        0, 0, 0, 0, 0, 0, 1, 0.1, 0.06, 0.04,
        x[unsafe_offset=b], x[unsafe_offset=b + 1], x[unsafe_offset=b + 2],
        x[unsafe_offset=b + 3], x[unsafe_offset=b + 4],
        x[unsafe_offset=b + 5], x[unsafe_offset=b + 6],
        0.08, 0.02, 0.01, dist, pos, nrm,
    )
    var c = i * OUT
    o[unsafe_offset=c] = F(n)
    comptime for k in range(CB_MAX_POINTS):
        var there = F(1) if k < n else F(0)
        o[unsafe_offset=c + 1 + 7 * k] = dist[k] * there
        comptime for r in range(3):
            o[unsafe_offset=c + 2 + 7 * k + r] = pos[3 * k + r] * there
            o[unsafe_offset=c + 5 + 7 * k + r] = nrm[3 * k + r] * there


def _kernel(x: P, o: P):
    var i = Int(global_idx.x)
    if i < N:
        _one(x, o, i)


def main() raises:
    comptime if not has_accelerator():
        print("test_capsule_box_device: SKIPPED, no GPU")
        return
    var x = List[F](length=N * IN, fill=0)
    var s = UInt64(0x9E3779B97F4A7C15)
    for i in range(N):
        var q = F(0)
        for k in range(IN):
            s = s * 6364136223846793005 + 1442695040888963407
            var u = F(Float64(s >> 11) / 4503599627370496.0 - 1.0)
            x[i * IN + k] = u * 0.12 if k < 3 else u
            if k > 2:
                q += u * u
        for k in range(3, IN):
            x[i * IN + k] /= sqrt(q)
    var want = List[F](length=N * OUT, fill=0)
    for i in range(N):
        _one(rebind[P](x.unsafe_ptr()), rebind[P](want.unsafe_ptr()), i)

    var ctx = DeviceContext()
    var dx = ctx.enqueue_create_buffer[DType.float32](N * IN)
    var dy = ctx.enqueue_create_buffer[DType.float32](N * OUT)
    with dx.map_to_host() as h:
        for k in range(N * IN):
            h[k] = x[k]
    dy.enqueue_fill(-1)
    ctx.enqueue_function[_kernel](
        mptr(dx.unsafe_ptr()), mptr(dy.unsafe_ptr()),
        grid_dim=(N + 127) // 128, block_dim=128,
    )
    ctx.synchronize()

    var apart = 0
    var some = 0
    var sunk = 0
    var worst: List[Float64] = [0.0, 0.0, 0.0]
    with dy.map_to_host() as got:
        for i in range(N):
            var c = i * OUT
            var n = Int(want[c])
            some += 1 if n > 0 else 0
            var bad = got[c] != want[c]
            var e: List[Float64] = [0.0, 0.0, 0.0]
            for k in range(0 if bad else n):
                var d = c + 1 + 7 * k
                sunk += 1 if want[d] < -0.02 else 0
                e[0] = max(e[0], Float64(abs(got[d] - want[d])))
                for r in range(3):
                    e[1] = max(e[1], Float64(abs(got[d + 1 + r] - want[d + 1 + r])))
                    e[2] = max(e[2], Float64(abs(got[d + 4 + r] - want[d + 4 + r])))
            if bad or max(e[0], max(e[1], e[2] * 1e-2)) > TOL:
                apart += 1
                continue
            for j in range(3):
                worst[j] = max(worst[j], e[j])
    print(ctx.name(), "|", N, "poses, touching in", some, "; contacts with the axis in the box", sunk)
    print("  poses with other contacts:", apart, "| worst of the rest: dist", worst[0], "pos", worst[1], "normal", worst[2])
    assert_true(some > N // 3 and sunk > N // 10, "the poses do not reach the branches")
    assert_true(apart <= MAY_DIFFER, "the kernel's contacts are not the host's")
    print("test_capsule_box_device: PASS")
