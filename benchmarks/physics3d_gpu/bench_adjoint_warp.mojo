"""What the backward pass of a step costs beside the step: the G1 on the
ground, batched.

    pixi run -e nvidia mojo build -I . -D WORLDS=4096 \\
        benchmarks/physics3d_gpu/bench_adjoint_warp.mojo -o /tmp/b && /tmp/b

After `SETTLE` steps under random torques, a window of `STEPS` steps is stepped
(with and without the tape) and taken backward, `ROUNDS` times. Printed: the
least and the median milliseconds a step, and what the worlds report, so that
the time is of a backward pass that is right. The physics alone: no policy, no
actuators.
"""

from std.sys import get_defined_int
from std.time import perf_counter_ns
from max.gpu.host import DeviceContext

from noeira.envs.robots.unitree_g1_mjlab_config import UnitreeG1MjlabConfig
from noeira.envs.robots.unitree_g1_mjlab_xml import UnitreeG1MjlabModel
from noeira.physics3d.adjoint.euler_warp import (
    EulerTape, EulerVJPWarp, VJP_STATS, VJP_RESIDUAL, VJP_CONTACTS,
    VJP_LIMITS, VJP_PAIRS,
)
from noeira.physics3d.fields import Data, Model
from noeira.physics3d.integrator.euler import EulerIntegrator
from noeira.physics3d.model.model_dims import ModelDims
from noeira.physics3d.types import ConeType

comptime DT = DType.float32
comptime B: Int = get_defined_int["WORLDS", 4096]()
comptime STEPS: Int = get_defined_int["STEPS", 16]()
comptime SETTLE: Int = get_defined_int["SETTLE", 100]()
comptime ROUNDS: Int = get_defined_int["ROUNDS", 20]()
comptime G = UnitreeG1MjlabConfig
comptime MD = ModelDims[
    UnitreeG1MjlabModel, nmesh_verts=G.NMESH_VERTS,
    nhfield_data=G.NHFIELD_DATA, nmesh_tri=G.NMESH_TRI,
]


def _noise(k: Int) -> Float64:
    """In [-1, 1], the same on every machine."""
    var x = (k * 7919 + 104729) * 1103515245 % 2147483648
    return Float64(x) / 1073741824.0 - 1


def _print(name: String, mut ns: List[Int]):
    sort(ns)
    print(
        "  ", name, ": least", Float64(ns[0]) / 1e6 / Float64(STEPS), "median",
        Float64(ns[len(ns) // 2]) / 1e6 / Float64(STEPS), "ms a step",
    )


def main() raises:
    var ctx = DeviceContext()
    var m = Model[DT, MD]()
    UnitreeG1MjlabModel.init_fields[DT](ctx, m)
    var d = Data[DT, MD, B]()
    for w in range(B):
        for i in range(MD.NQ):
            d.qpos.data[w * MD.NQ + i] = 0 if i < 7 else Scalar[DT](
                0.15 * _noise(w * 64 + i)
            )
        d.qpos.data[w * MD.NQ + 2] = 0.78
        d.qpos.data[w * MD.NQ + 3] = 1
        for i in range(MD.NV):
            d.qfrc.data[w * MD.NV + i] = 0 if i < 6 else Scalar[DT](
                4 * _noise(w * 64 + i + 32)
            )
    d.upload_all(ctx)
    var step = EulerIntegrator[
        DT, MD, ConeType.PYRAMIDAL, B, "newton", True, True, MAX_CONDIM=3
    ]()
    step.prepare_gpu(ctx)
    for _ in range(SETTLE):
        step.step["gpu"](d, m, ctx)
    ctx.synchronize()

    var tape = EulerTape[DT, MD, B, STEPS](ctx)
    var back = EulerVJPWarp[DT, MD, B](ctx)
    var start = EulerTape[DT, MD, B, 1](ctx)
    start.before(0, d, ctx)
    start.after(0, d, ctx)
    var plain = List[Int]()
    var taped = List[Int]()
    var vjp = List[Int]()
    for _ in range(ROUNDS):
        for kind in range(2):
            _rewind(start, d, ctx)
            ctx.synchronize()
            var t0 = perf_counter_ns()
            for k in range(STEPS):
                if kind == 1:
                    tape.before(k, d, ctx)
                step.step["gpu"](d, m, ctx)
                if kind == 1:
                    tape.after(k, d, ctx)
            ctx.synchronize()
            var t = Int(perf_counter_ns() - t0)
            if kind == 0:
                plain.append(t)
            else:
                taped.append(t)
        back.g_q.dev.value().enqueue_fill(1)
        back.g_v.dev.value().enqueue_fill(1)
        ctx.synchronize()
        var t0 = perf_counter_ns()
        for k in range(STEPS - 1, -1, -1):
            back.vjp(tape, k, d, m, ctx)
        ctx.synchronize()
        vjp.append(Int(perf_counter_ns() - t0))
    print("the G1,", B, "worlds, windows of", STEPS, "steps:")
    _print("forward", plain)
    _print("forward with the tape", taped)
    _print("backward", vjp)
    var refused = back.check(ctx, allowed=1.0)
    var sums = List[Float64](length=VJP_STATS, fill=0)
    var res = List[Float64]()
    for w in range(B):
        for i in range(VJP_STATS):
            sums[i] += Float64(back.stats.data[w * VJP_STATS + i]) / Float64(B)
        res.append(Float64(back.stats.data[w * VJP_STATS + VJP_RESIDUAL]))
    sort(res)
    print(
        "  a world: contacts", sums[VJP_CONTACTS], "(", sums[VJP_PAIRS],
        "between two bodies) limits", sums[VJP_LIMITS], "; residual median",
        res[B // 2], "p99", res[B * 99 // 100], "worst", res[B - 1],
        "; worlds refused:", refused,
    )


def _rewind(
    mut start: EulerTape[DT, MD, B, 1], mut d: Data[DT, MD, B],
    ctx: DeviceContext[],
) raises:
    ctx.enqueue_copy(
        d.qpos.dev.value().create_sub_buffer[DT](0, B * MD.NQ),
        start.qpos.dev.value().create_sub_buffer[DT](0, B * MD.NQ),
    )
    ctx.enqueue_copy(
        d.qvel.dev.value().create_sub_buffer[DT](0, B * MD.NV),
        start.qvel.dev.value().create_sub_buffer[DT](0, B * MD.NV),
    )
    ctx.enqueue_copy(
        d.qacc_warmstart.dev.value().create_sub_buffer[DT](0, B * MD.NV),
        start.qacc.dev.value().create_sub_buffer[DT](0, B * MD.NV),
    )
