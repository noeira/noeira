"""The mjlab Unitree G1 on the GPU, timed from a corpus of contact states.

`UnitreeG1MjlabBatchedDR` (35 dofs, 34 collision primitives, pyramidal cone,
Newton, 4 substeps of 5 ms). Every timed call copies the corpus states into
the simulator and advances one control step, so every call solves the same
contacts: a robot that stumbles, falls and lies on the floor, not one that
stands still. The protocol is NablaEngine's (`benchmarks/README.md` there).

    # the corpus (MuJoCo on the CPU, about 15 s)
    pixi run python tools/g1/make_g1_state_corpus.py CORPUS_DIR
    # one binary per world count
    pixi run -e nvidia mojo build -I . -D WORLDS=4096 benchmarks/physics3d_gpu/bench_g1_corpus.mojo -o bench_g1_corpus_4096
    ./bench_g1_corpus_4096 CORPUS_DIR [warmup=20] [calls=200] [rounds=5] [iterations=0]

CORPUS_DIR holds 4,096 worlds in the layout `make_g1_state_corpus.py`
documents (a larger WORLDS tiles them, a smaller one takes the first rows).
Any corpus written in that layout runs, another engine's included.

A timed call is, on the device:
  - four copies: qpos, qvel, qacc_warmstart and the action;
  - `step_batch`: 4 substeps (explicit PD torque, Euler, Newton), then the
    env's own tail (kinematics in sync, the observation).
The friction and CoM overrides are uploaded once: they do not change between
calls. Each round is CALLS calls between two synchronisations; the figure is
the fastest round and the median.

Printed with it, from the solver's own counters over the timed calls: the
mean contacts and Newton iterations per solve, how many solves ran to the
iteration cap, and three histograms over the worlds (Newton iterations and
line-search evaluations of the last solve, contacts at the end). Without them
a fast figure could be a scene with no contact.

ITERATIONS above 0 replaces the model's Newton iteration budget on the
device before the run (0 keeps the model's 10). A sweep of it prices one
Newton iteration and, by its intercept, everything the solve does before the
first one, in the production kernel: nothing is compiled out, so nothing the
compiler could drop goes unmeasured.

MEASURED on one RTX 5090 (15 Dec 2026, float32, the corpus of seed 0, 20 +
5 x 200 calls, every kernel launched each step), ms per control step, beside
MuJoCo Warp on the same model file and corpus (`bench_g1_corpus_mjwarp.py`,
Euler, replayed as a CUDA graph):

| worlds | this env | MuJoCo Warp 4.1.0 |
|---|---|---|
| 512 | 1.98 | 2.37 |
| 1,024 | 2.12 | 2.46 |
| 4,096 | 3.28 | 3.79 |

`-D GRAPH=1` takes 0.1 ms off at 512 and at 4,096 worlds (measured on
another corpus: 1.98 to 1.88 and 3.50 to 3.39), with the same final `qpos`
sum. This env solves 6.1 contacts in 3.2 Newton iterations per solve; MuJoCo
Warp ends with 5.8 contacts per world and 3.3 iterations. The Newton kernel
is 55 % of this env's kernel time. On 14 Dec, at commit `f3ff6a583`, the step
took 28.46 ms at 4,096 worlds.
"""

from max.gpu.host import DeviceBuffer, DeviceContext
from std.sys import argv, get_defined_int
from std.time import perf_counter_ns

from noeira.cuda import CUDAGraph, maybe_capture_replay
from noeira.nn.constants import DT
from noeira.envs.robots import UnitreeG1MjlabBatchedDR
from noeira.envs.robots.unitree_g1_mjlab_xml import UnitreeG1MjlabModel
from noeira.envs.robots.unitree_g1_mjlab_config import UnitreeG1MjlabConfig
from noeira.envs.robots.unitree_g1_mjlab_pd import g1m_action_scale, g1m_default_pos
from noeira.physics3d.gpu.constants import (
    METADATA_SIZE, META_IDX_NUM_CONTACTS, META_IDX_SOLVER_ACC_CAPPED, META_IDX_SOLVER_ACC_ITER,
    META_IDX_SOLVER_ACC_LSEV, META_IDX_SOLVER_ACC_NCON, META_IDX_NEWTON_ITER, META_IDX_LS_EVAL,
    MODEL_META_IDX_SOLVER_ITERATIONS,
)


comptime N = get_defined_int["WORLDS", 4096]()
# `-D GRAPH=1`: `step_batch` captured once into a CUDA graph and replayed (the
# state copies stay eager). Needs the CUDA interceptor: run through `pixi run`.
comptime USE_GRAPH = get_defined_int["GRAPH", 0]() != 0
comptime CORPUS_WORLDS = 4096
comptime NQ = UnitreeG1MjlabModel.NQ
comptime NV = UnitreeG1MjlabModel.NV
comptime NBODY = UnitreeG1MjlabModel.NBODY
comptime ACT = UnitreeG1MjlabModel.ACTION_DIM
comptime ROOT_Q = 7


def read_f32(path: String, n: Int) raises -> List[Float32]:
    """The first n float32 of a raw little-endian file."""
    var bytes = open(path, "r").read_bytes()
    if len(bytes) < n * 4:
        raise Error(path + ": " + String(len(bytes)) + " bytes, " + String(n * 4) + " expected")
    var p = bytes.unsafe_ptr().unsafe_bitcast[Float32]()
    var out = List[Float32](length=n, fill=0.0)
    for i in range(n):
        out[i] = p[unsafe_offset=i]
    return out^


def staged(ctx: DeviceContext[], rows: List[Float32], width: Int) raises -> DeviceBuffer[DT]:
    """`rows` ([CORPUS_WORLDS, width]) as a device buffer of N worlds: world w holds corpus world w mod 4,096."""
    var host = ctx.enqueue_create_host_buffer[DT](N * width)
    var dev = ctx.enqueue_create_buffer[DT](N * width)
    ctx.synchronize()
    var h = host.unsafe_ptr()
    for w in range(N):
        var src = (w % CORPUS_WORLDS) * width
        for k in range(width):
            h[unsafe_offset=w * width + k] = Scalar[DT](rows[src + k])
    ctx.enqueue_copy(dev, host)
    ctx.synchronize()
    return dev


def meta_sum(env: UnitreeG1MjlabBatchedDR[N], word: Int) -> Float64:
    var s: Float64 = 0.0
    for e in range(N):
        s += Float64(env.d.meta.data[e * METADATA_SIZE + word])
    return s


def meta_hist(env: UnitreeG1MjlabBatchedDR[N], word: Int, name: String, bins: Int):
    """Worlds per value of one metadata word (the last solve's), the last bin holding everything above."""
    var h = List[Int](length=bins, fill=0)
    for e in range(N):
        var v = Int(env.d.meta.data[e * METADATA_SIZE + word])
        if v < 0:
            v = 0
        if v >= bins:
            v = bins - 1
        h[v] += 1
    var line = "HIST " + name + ":"
    for b in range(bins):
        line += " " + String(h[b])
    print(line)


def main() raises:
    var args = argv()
    if len(args) < 2:
        raise Error("usage: bench_g1_corpus CORPUS_DIR [warmup=20] [calls=200] [rounds=5] [iterations=0]")
    var dir = String(args[1])
    var warmup = Int(String(args[2])) if len(args) > 2 else 20
    var calls = Int(String(args[3])) if len(args) > 3 else 200
    var rounds = Int(String(args[4])) if len(args) > 4 else 5
    var iterations = Int(String(args[5])) if len(args) > 5 else 0

    var ctx = DeviceContext()
    print("device:", ctx.device().get_name(), "| worlds", N, "| warmup", warmup, "| calls", calls, "| rounds", rounds)
    print("model nq", NQ, "nv", NV, "nbody", NBODY, "act", ACT, "| substeps", UnitreeG1MjlabConfig.FRAME_SKIP)

    var env = UnitreeG1MjlabBatchedDR[N](ctx)
    env.reset_batch[N](ctx=ctx, rng_seed=UInt64(7))

    # the corpus, staged on the device
    var qpos_src = staged(ctx, read_f32(dir + "/qpos.f32", CORPUS_WORLDS * NQ), NQ)
    var qvel_src = staged(ctx, read_f32(dir + "/qvel.f32", CORPUS_WORLDS * NV), NV)
    var warm_src = staged(ctx, read_f32(dir + "/warm.f32", CORPUS_WORLDS * NV), NV)
    # the env's action for a position target: target = default + scale · a
    var ctrl = read_f32(dir + "/ctrl.f32", CORPUS_WORLDS * ACT)
    for w in range(CORPUS_WORLDS):
        for i in range(ACT):
            ctrl[w * ACT + i] = Float32((Float64(ctrl[w * ACT + i]) - g1m_default_pos(i)) / g1m_action_scale(i))
    var act_src = staged(ctx, ctrl, ACT)
    var dr_src = staged(ctx, read_f32(dir + "/lane_dr.f32", CORPUS_WORLDS * NBODY * 4), NBODY * 4)

    # where they go: the env's own device buffers, the exact logical sizes
    var qpos_dst = env.d.qpos.dev.value().create_sub_buffer[DT](0, N * NQ)
    var qvel_dst = env.d.qvel.dev.value().create_sub_buffer[DT](0, N * NV)
    var warm_dst = env.d.qacc_warmstart.dev.value().create_sub_buffer[DT](0, N * NV)
    var act_dst = DeviceBuffer[DT](ctx, env.action_ptr(), N * ACT, owning=False)
    var dr_dst = DeviceBuffer[DT](ctx, env.lane_dr_ptr(), N * NBODY * 4, owning=False)
    ctx.enqueue_copy(dr_dst, dr_src)
    ctx.synchronize()
    if iterations > 0:
        # the model's iteration budget, one word of the model metadata on the device
        var it_host = ctx.enqueue_create_host_buffer[DT](1)
        ctx.synchronize()
        it_host.unsafe_ptr()[unsafe_offset=0] = Scalar[DT](iterations)
        ctx.enqueue_copy(env.mf.meta.dev.value().create_sub_buffer[DT](MODEL_META_IDX_SOLVER_ITERATIONS, 1), it_host)
        ctx.synchronize()
        print("newton iteration budget set to", iterations)

    var graph: Optional[CUDAGraph] = None

    @always_inline
    def physics() raises {imm, mut env}:
        env.step_batch[N](ctx=ctx, rng_seed=UInt64(1))

    for _ in range(warmup):
        ctx.enqueue_copy(qpos_dst, qpos_src)
        ctx.enqueue_copy(qvel_dst, qvel_src)
        ctx.enqueue_copy(warm_dst, warm_src)
        ctx.enqueue_copy(act_dst, act_src)
        comptime if USE_GRAPH:
            maybe_capture_replay(graph, ctx, physics)
        else:
            physics()
    ctx.synchronize()

    env.d.meta.download(ctx)
    ctx.synchronize()
    var it0 = meta_sum(env, META_IDX_SOLVER_ACC_ITER)
    var ls0 = meta_sum(env, META_IDX_SOLVER_ACC_LSEV)
    var nc0 = meta_sum(env, META_IDX_SOLVER_ACC_NCON)
    var cap0 = meta_sum(env, META_IDX_SOLVER_ACC_CAPPED)

    var times = List[Float64]()
    for _ in range(rounds):
        ctx.synchronize()
        var t0 = perf_counter_ns()
        for _ in range(calls):
            ctx.enqueue_copy(qpos_dst, qpos_src)
            ctx.enqueue_copy(qvel_dst, qvel_src)
            ctx.enqueue_copy(warm_dst, warm_src)
            ctx.enqueue_copy(act_dst, act_src)
            comptime if USE_GRAPH:
                maybe_capture_replay(graph, ctx, physics)
            else:
                physics()
        ctx.synchronize()
        times.append(Float64(perf_counter_ns() - t0) / 1e6 / Float64(calls))

    env.d.meta.download(ctx)
    env.d.qpos.download(ctx)
    ctx.synchronize()
    var solves = Float64(N) * Float64(rounds * calls * UnitreeG1MjlabConfig.FRAME_SKIP)
    var end_contacts = meta_sum(env, META_IDX_NUM_CONTACTS)
    var checksum: Float64 = 0.0
    var bad = 0
    for k in range(N * NQ):
        var v = Float64(env.d.qpos.data[k])
        if v != v or v > 1e6 or v < -1e6:
            bad += 1
        else:
            checksum += v

    # fastest and median round
    var sorted_t = times.copy()
    for i in range(len(sorted_t)):
        for j in range(i + 1, len(sorted_t)):
            if sorted_t[j] < sorted_t[i]:
                var tmp = sorted_t[i]
                sorted_t[i] = sorted_t[j]
                sorted_t[j] = tmp
    var best = sorted_t[0]
    var med = sorted_t[len(sorted_t) // 2]
    var mode = String("graph") if USE_GRAPH else String("eager")
    if USE_GRAPH and graph and graph.value().is_disabled():
        mode = String("graph-DISABLED(ran eager)")
    print("MODE", mode)
    print(
        "RESULT side=noeira model=g1_mjlab integrator=euler worlds=" + String(N),
        "ms_per_control_step_best=" + String(best),
        "ms_per_control_step_median=" + String(med),
        "world_steps_per_s=" + String(Int(Float64(N) / best * 1e3)),
        "physics_steps_per_s=" + String(Int(Float64(N * UnitreeG1MjlabConfig.FRAME_SKIP) / best * 1e3)),
    )
    print(
        "CHECK contacts_per_solve=" + String((meta_sum(env, META_IDX_SOLVER_ACC_NCON) - nc0) / solves),
        "newton_iters_per_solve=" + String((meta_sum(env, META_IDX_SOLVER_ACC_ITER) - it0) / solves),
        "ls_evals_per_solve=" + String((meta_sum(env, META_IDX_SOLVER_ACC_LSEV) - ls0) / solves),
        "capped_solves=" + String(Int(meta_sum(env, META_IDX_SOLVER_ACC_CAPPED) - cap0)),
        "of=" + String(Int(solves)),
        "contacts_per_world_at_end=" + String(end_contacts / Float64(N)),
        "qpos_sum=" + String(checksum),
        "non_finite_qpos=" + String(bad),
    )
    # the LAST solve of every world
    meta_hist(env, META_IDX_NEWTON_ITER, "newton_iters_last_solve[0..12+]", 13)
    meta_hist(env, META_IDX_LS_EVAL, "ls_evals_last_solve[0..40+]", 41)
    meta_hist(env, META_IDX_NUM_CONTACTS, "contacts_at_end[0..32+]", 33)
    var rs = String("ROUNDS ms:")
    for t in times:
        rs += " " + String(t)
    print(rs)
