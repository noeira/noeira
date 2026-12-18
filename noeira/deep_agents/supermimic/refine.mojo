# +--------------------------------------------------------------------------+ #
# | SuperMimic: test-time action refinement through the world model (R1)
# +--------------------------------------------------------------------------+ #
"""Fast Muscle-Driven Tracking (2611.33460) §3.4 on our tracker, at test time,
no retraining (*Fast Muscle-Driven Tracking*, arXiv 2611.33460).

The loop:

    from the simulator's state s, a⁰ = π(s) (the deployed policy's action)
    for k in 0 .. K−1:
        J_b(aᵏ) = the imagined return over H steps through the world model,
                  aᵏ executed at the first step, the policy acting from the
                  second (`imagination.sm_imagine` with `a0`)
        aᵏ⁺¹    = aᵏ + η · ∇J_b / |∇J_b|        per lane, normalised
    execute, per lane, the iterate of highest J among a⁰ … aᴷ

K backward passes and K + 1 forward rollouts per control step (K = 0: the
policy's action, nothing imagined). J is the training objective's: the
trainer's γ, the learned (or analytic) termination, V(s_H) from the critic
(factored when the checkpoint's is).

The imagined start is built from the env's live lane, the replay's start
layout without a replay: the state `s`, ξ, the last clean action, the
observation history (lane-major in the env, t-major in imagination), the
goal windows and reference rows of frames min(frame + t, clip end), t = 0..H.

THE BENCHMARK (`sm_refined_benchmark_run`): `eval.sm_benchmark_run`'s
protocol (Appendix F), every action refined, plus four tracking errors per
step from the env's own heads (the FK of the state after the step and the
reference row of its target frame, `SMEnvGpuScratch`):
    global   mean over tracked bodies of |p_ref − p| in the WORLD frame
    local    the same after the heads' re-anchoring (the reward's MPJPE)
    root     |p_ref,anchor − p_anchor|  (the anchor's world drift)
    ori      the anchor's orientation error angle
"""

from std.math import ceildiv, sqrt
from std.time import perf_counter_ns

from max.gpu import global_idx
from max.gpu.host import DeviceContext

from noeira.deep_agents.supermimic.config import SMConfigT
from noeira.deep_agents.supermimic.env_gpu import ST_ENDING, ST_TERMINATED, SMEnvGpuScratch, SMReplayGpuOf, SMTrackingEnvGpu
from noeira.deep_agents.supermimic.eval import SM_MAX_STEP_REWARD
from noeira.deep_agents.supermimic.heads import SM_N_TERMS, SMHeadLayout, sq_quat_err, yaw_quat
from noeira.deep_agents.supermimic.imagination import SMImagBatch, sm_imagine_v
from noeira.deep_agents.supermimic.kinematics import FP, Q4, dot3, qapply, qconj, qmul
from noeira.deep_agents.supermimic.lanes import talloc, tp
from noeira.deep_agents.supermimic.motion_library import SM_REF_SCRATCH, sm_goal_window_lane, sm_reference_row_lane
from noeira.deep_agents.supermimic.robot import SMDims, TrackingBatchedSim, TrackingRobot
from noeira.deep_agents.supermimic.trainer import SuperMimicTrainer
from noeira.nn.constants import DT
from noeira.nn.core.ptr import mptr
from noeira.nn.core.tensor import TensorImpl


comptime FPi = Pointer[Int32, MutAnyOrigin]
comptime _TPB: Int = 64
comptime SM_N_ERR: Int = 4          # global, local, root, ori


def _k_refine_inputs[R: TrackingRobot](
    nb: Int64, h: Int64, rows: FP[DT], tree: FP[DT], table: FP[DT], last: FPi, frame: FPi,
    s: FP[DT], xi: FP[DT], a_last: FP[DT], hist: FP[DT], scratch: FP[DT],
    state0: FP[DT], xi0: FP[DT], prev0: FP[DT], hist0: FP[DT], goals: FP[DT], refs: FP[DT],
):
    """Lane b's imagined start from the env's live lane."""
    comptime D = SMDims[R]
    comptime n = R.NDOF
    comptime L = SMHeadLayout[R]
    var b = Int(global_idx.x)
    var N = Int(nb)
    if b >= N:
        return
    for k in range(D.S):
        state0[unsafe_offset=b * D.S + k] = s[unsafe_offset=b * D.S + k]
    for k in range(D.X):
        xi0[unsafe_offset=b * D.X + k] = xi[unsafe_offset=b * D.X + k]
    for k in range(n):
        prev0[unsafe_offset=b * n + k] = a_last[unsafe_offset=b * n + k]
    for hh in range(D.HIST):
        for k in range(D.OBS):
            hist0[unsafe_offset=(hh * N + b) * D.OBS + k] = hist[unsafe_offset=(b * D.HIST + hh) * D.OBS + k]
    var f0 = Int(frame[unsafe_offset=b])
    var lf = Int(last[unsafe_offset=f0])
    var sc = scratch.unsafe_offset(b * SM_REF_SCRATCH[R])
    for t in range(Int(h) + 1):
        var f = min(f0 + t, lf)
        sm_goal_window_lane[R](rows, f, lf, table.unsafe_offset(L.Q0), goals.unsafe_offset((t * N + b) * D.GOAL))
        sm_reference_row_lane[R](rows, f, tree, table, sc, refs.unsafe_offset((t * N + b) * D.REF))


def _k_select[n: Int](nb: Int64, first: Int64, j: FP[DT], a: FP[DT], best_j: FP[DT], best_a: FP[DT], best_k: FP[DT], k: Int64):
    """Keep, per lane, the iterate of highest J (the first one always)."""
    var b = Int(global_idx.x)
    if b >= Int(nb):
        return
    if first != 0 or j[unsafe_offset=b] > best_j[unsafe_offset=b]:
        best_j[unsafe_offset=b] = j[unsafe_offset=b]
        best_k[unsafe_offset=b] = Scalar[DT](Int(k))
        for i in range(n):
            best_a[unsafe_offset=b * n + i] = a[unsafe_offset=b * n + i]
    if first != 0:
        best_j[unsafe_offset=Int(nb) + b] = j[unsafe_offset=b]       # J of the policy's own action


def _k_ascend[n: Int](nb: Int64, eta: Scalar[DT], g: FP[DT], a: FP[DT]):
    """a += η · (−g) / |g| per lane: `g` is ∂(−J/(H·N))/∂a, so −g ascends J."""
    var b = Int(global_idx.x)
    if b >= Int(nb):
        return
    var ss = Scalar[DT](0)
    for i in range(n):
        var x = g[unsafe_offset=b * n + i]
        ss += x * x
    if ss <= Scalar[DT](0):
        return
    var k = eta / sqrt(ss)
    for i in range(n):
        a[unsafe_offset=b * n + i] -= k * g[unsafe_offset=b * n + i]


def _k_track_err[R: TrackingRobot](nb: Int64, table: FP[DT], scratch: FP[DT], dst: FP[DT]):
    """The four errors of lane l's last step (see the module docstring)."""
    comptime D = SMDims[R]
    comptime L = SMHeadLayout[R]
    comptime SC = SMEnvGpuScratch[R]
    var l = Int(global_idx.x)
    if l >= Int(nb):
        return
    var sc = scratch.unsafe_offset(l * SC.SIZE)
    var pos = sc
    var quat = sc.unsafe_offset(D.NB * 3)
    var rf = sc.unsafe_offset(SC.REF)
    var aslot = Int(table[unsafe_offset=L.ANCHOR])
    var ai = Int(table[unsafe_offset=L.TRACKED + aslot])
    var ra_p = Q4[DT](pos[unsafe_offset=ai * 3], pos[unsafe_offset=ai * 3 + 1], pos[unsafe_offset=ai * 3 + 2], 0)
    var ra_q = Q4[DT](quat[unsafe_offset=ai * 4], quat[unsafe_offset=ai * 4 + 1], quat[unsafe_offset=ai * 4 + 2], quat[unsafe_offset=ai * 4 + 3])
    var mb = aslot * D.REF_BODY
    var ma_p = Q4[DT](rf[unsafe_offset=mb], rf[unsafe_offset=mb + 1], rf[unsafe_offset=mb + 2], 0)
    var ma_q = Q4[DT](rf[unsafe_offset=mb + 3], rf[unsafe_offset=mb + 4], rf[unsafe_offset=mb + 5], rf[unsafe_offset=mb + 6])
    var dpos = Q4[DT](ra_p[0], ra_p[1], ma_p[2], 0)
    var maq_inv = qconj(ma_q) / max((ma_q * ma_q).reduce_add(), Scalar[DT](1e-9))
    var dori = yaw_quat(qmul(ra_q, maq_inv))
    var eg = Scalar[DT](0)
    var el = Scalar[DT](0)
    for k in range(D.N_TRACKED):
        var b = Int(table[unsafe_offset=L.TRACKED + k])
        var rb = k * D.REF_BODY
        var p_ref = Q4[DT](rf[unsafe_offset=rb], rf[unsafe_offset=rb + 1], rf[unsafe_offset=rb + 2], 0)
        var p = Q4[DT](pos[unsafe_offset=b * 3], pos[unsafe_offset=b * 3 + 1], pos[unsafe_offset=b * 3 + 2], 0)
        var dg = p_ref - p
        eg += sqrt(dot3(dg, dg))
        var dl = dpos + qapply(dori, p_ref - ma_p) - p
        el += sqrt(dot3(dl, dl))
    var dr = ma_p - ra_p
    var inv = Scalar[DT](1.0 / Float64(D.N_TRACKED))
    dst[unsafe_offset=l * SM_N_ERR + 0] = eg * inv
    dst[unsafe_offset=l * SM_N_ERR + 1] = el * inv
    dst[unsafe_offset=l * SM_N_ERR + 2] = sqrt(dot3(dr, dr))
    dst[unsafe_offset=l * SM_N_ERR + 3] = sqrt(max(sq_quat_err(qmul(ma_q, qconj(ra_q))), Scalar[DT](0)))


struct SMRefiner[C: SMConfigT, N: Int](Movable):
    """The refinement over N lanes (the env's lane count), its buffers
    allocated once. `k` = 0 returns the policy's action untouched."""
    var k: Int
    var eta: Float64
    var h: Int
    var ib: SMImagBatch[Self.C.ROBOT]
    var a: TensorImpl[DT]
    var g: TensorImpl[DT]
    var j: TensorImpl[DT]
    var best_a: TensorImpl[DT]
    var best_j: TensorImpl[DT]        # [2N]: the best J, then the policy action's J
    var best_k: TensorImpl[DT]
    var scratch: TensorImpl[DT]
    # statistics since the last `reset_stats`
    var calls: Int
    var picked: List[Int]            # lanes × steps whose executed iterate is k (index k)
    var gain_sum: Float64            # Σ over lanes × steps of J(best) − J(policy)
    var lane_steps: Int
    var secs: Float64

    def __init__(out self, ctx: DeviceContext[], k: Int, eta: Float64, h: Int) raises:
        comptime R = Self.C.ROBOT
        comptime n = R.NDOF
        self.k = k
        self.eta = eta
        self.h = h
        self.ib = SMImagBatch[R](Self.N, h)
        self.ib.to_device(ctx)
        self.a = talloc["gpu"](Self.N * n, Optional(ctx))
        self.g = talloc["gpu"](Self.N * n, Optional(ctx))
        self.j = talloc["gpu"](Self.N, Optional(ctx))
        self.best_a = talloc["gpu"](Self.N * n, Optional(ctx))
        self.best_j = talloc["gpu"](2 * Self.N, Optional(ctx))
        self.best_k = talloc["gpu"](Self.N, Optional(ctx))
        self.scratch = talloc["gpu"](Self.N * SM_REF_SCRATCH[R], Optional(ctx))
        self.calls = 0
        self.picked = List[Int](length=k + 1, fill=0)
        self.gain_sum = 0.0
        self.lane_steps = 0
        self.secs = 0.0

    def __init__(out self, *, deinit move: Self):
        self.k = move.k
        self.eta = move.eta
        self.h = move.h
        self.ib = move.ib^
        self.a = move.a^
        self.g = move.g^
        self.j = move.j^
        self.best_a = move.best_a^
        self.best_j = move.best_j^
        self.best_k = move.best_k^
        self.scratch = move.scratch^
        self.calls = move.calls
        self.picked = move.picked^
        self.gain_sum = move.gain_sum
        self.lane_steps = move.lane_steps
        self.secs = move.secs

    def reset_stats(mut self):
        self.calls = 0
        self.picked = List[Int](length=self.k + 1, fill=0)
        self.gain_sum = 0.0
        self.lane_steps = 0
        self.secs = 0.0

    def refine[BS: TrackingBatchedSim](
        mut self, ctx: DeviceContext[], mut trainer: SuperMimicTrainer[Self.C], mut env: SMTrackingEnvGpu[Self.C.ROBOT, BS],
        mut a_pol: TensorImpl[DT], stats: Bool = True,
    ) raises:
        """The refined actions for the env's current state into `best_a`
        (device [N·n]); `a_pol` is the policy's (device). Call only with
        `k` > 0. The trainer's policy grads are zeroed (the rollout's reverse
        pass adds into them)."""
        comptime R = Self.C.ROBOT
        comptime n = R.NDOF
        comptime T = Self.C.TARGET
        comptime assert T == "gpu", "SMRefiner runs on the device env"
        comptime assert BS.N == Self.N, "the refiner's lanes are the env's"
        if self.k <= 0:
            raise Error("SMRefiner.refine: K = 0 executes the policy's action; do not call")
        var t0 = perf_counter_ns()
        var octx = Optional(ctx)
        ctx.enqueue_function[_k_refine_inputs[R]](
            Int64(Self.N), Int64(self.h), mptr(env.lib.rows_dev.value().unsafe_ptr()), trainer.tables.tree_p["gpu"](),
            trainer.tables.head_p["gpu"](), mptr(env.lib.last_dev.value().unsafe_ptr()), mptr(env.frame.unsafe_ptr()),
            tp["gpu"](env.s), tp["gpu"](env.xi), tp["gpu"](env.a_last), tp["gpu"](env.hist), tp["gpu"](self.scratch),
            tp["gpu"](self.ib.state), tp["gpu"](self.ib.xi), tp["gpu"](self.ib.prev_action), tp["gpu"](self.ib.hist0),
            tp["gpu"](self.ib.goals), tp["gpu"](self.ib.refs),
            grid_dim=ceildiv(Self.N, _TPB), block_dim=_TPB,
        )
        ctx.enqueue_copy(self.a.dev.value(), a_pol.dev.value())
        var sk = trainer._skip()
        for it in range(self.k + 1):
            var grad = it < self.k
            if grad:
                trainer.pol.zero_grad[T](octx)
            _ = sm_imagine_v[Self.C, Self.N, T](
                trainer.wm, trainer.pol, trainer.critic, trainer.fnet, trainer.factored, trainer.tables, self.ib, trainer.gamma,
                grad, UInt32(0), octx,
                sk, trainer.analytic_term, trainer.v_max,
                a0=Optional(tp[T](self.a)), g_a0=Optional(tp[T](self.g)), j_lane=Optional(tp[T](self.j)),
            )
            ctx.enqueue_function[_k_select[n]](
                Int64(Self.N), Int64(1 if it == 0 else 0), tp[T](self.j), tp[T](self.a), tp[T](self.best_j),
                tp[T](self.best_a), tp[T](self.best_k), Int64(it),
                grid_dim=ceildiv(Self.N, _TPB), block_dim=_TPB,
            )
            if grad:
                ctx.enqueue_function[_k_ascend[n]](
                    Int64(Self.N), Scalar[DT](self.eta), tp[T](self.g), tp[T](self.a),
                    grid_dim=ceildiv(Self.N, _TPB), block_dim=_TPB,
                )
        if stats:
            self.best_j.download_enqueue(ctx)
            self.best_k.download_enqueue(ctx)
            ctx.synchronize()
            self.best_j.download_finalize()
            self.best_k.download_finalize()
            for b in range(Self.N):
                var kk = Int(self.best_k.data[b])
                if kk >= 0 and kk <= self.k:
                    self.picked[kk] += 1
                self.gain_sum += Float64(self.best_j.data[b]) - Float64(self.best_j.data[Self.N + b])
            self.lane_steps += Self.N
        else:
            ctx.synchronize()
        self.calls += 1
        self.secs += Float64(perf_counter_ns() - t0) * 1e-9


@fieldwise_init
struct SMRefinedClip(Copyable, Movable):
    var clip: Int
    var frames: Int
    var steps: Int
    var norm_return: Float64
    var failed: Bool
    var err: List[Float64]           # per-step means of the SM_N_ERR errors
    var err_end: List[Float64]       # the errors at the clip's last step


def sm_refined_benchmark_run[C: SMConfigT, BS: TrackingBatchedSim](
    ctx: DeviceContext[], mut trainer: SuperMimicTrainer[C], mut env: SMTrackingEnvGpu[C.ROBOT, BS],
    mut rb: SMReplayGpuOf[C.ROBOT], mut ref_: SMRefiner[C, BS.N], n_clips: Int, verbose: Bool = True,
) raises -> Tuple[List[SMRefinedClip], Float64]:
    """`eval.sm_benchmark_run` with every action refined; returns the clips
    and the wall-clock seconds per control step (all lanes)."""
    comptime R = C.ROBOT
    comptime N = BS.N
    var current = List[Int](length=N, fill=0)
    var nxt = List[Int](length=N, fill=0)
    var active = List[Bool](length=N, fill=False)
    var frames0 = List[Int](length=N, fill=0)
    for l in range(N):
        current[l] = l
        nxt[l] = l + N
        active[l] = l < n_clips
        frames0[l] = env.lib.clip_start[min(l, n_clips - 1)]
    env.restart(ctx, frames0)
    for l in range(N):
        env.next_frame[l] = env.lib.clip_start[min(nxt[l], n_clips - 1)]
    var ret = List[Float64](length=N, fill=0.0)
    var steps = List[Int](length=N, fill=0)
    var esum = List[Float64](length=N * SM_N_ERR, fill=0.0)
    var results = List[SMRefinedClip]()
    var goals = talloc["gpu"](N * SMDims[R].GOAL, Optional(ctx))
    var errs = talloc["gpu"](N * SM_N_ERR, Optional(ctx))
    var remaining = n_clips
    var n_steps = 0
    var t0 = perf_counter_ns()
    var next_report = 100
    while remaining > 0:
        env.policy_inputs(ctx, goals)
        var ori = env.ori_p()
        var a = trainer.act[N](env.hist, goals, resident=True, deployed=True, ori=ori)
        if ref_.k > 0:
            ref_.refine[BS](ctx, trainer, env, a)
            _ = env.step(ctx, ref_.best_a, rb)
        else:
            _ = env.step(ctx, a, rb)
        ctx.enqueue_function[_k_track_err[R]](
            Int64(N), trainer.tables.head_p["gpu"](), tp["gpu"](env.scratch), tp["gpu"](errs),
            grid_dim=ceildiv(N, _TPB), block_dim=_TPB,
        )
        errs.download(ctx)
        n_steps += 1
        for l in range(N):
            if not active[l]:
                continue
            ret[l] += env.last_reward[l]
            steps[l] += 1
            for k in range(SM_N_ERR):
                esum[l * SM_N_ERR + k] += Float64(errs.data[l * SM_N_ERR + k])
            var st = env.h_out_i[2 * l + 1]
            if (st & ST_ENDING) == 0:
                continue
            var c = current[l]
            var em = List[Float64](length=SM_N_ERR, fill=0.0)
            var ee = List[Float64](length=SM_N_ERR, fill=0.0)
            for k in range(SM_N_ERR):
                em[k] = esum[l * SM_N_ERR + k] / Float64(max(steps[l], 1))
                ee[k] = Float64(errs.data[l * SM_N_ERR + k])
            results.append(SMRefinedClip(
                c, env.lib.clip_len[c], steps[l], ret[l] / (SM_MAX_STEP_REWARD * Float64(max(steps[l], 1))),
                (st & ST_TERMINATED) != 0, em^, ee^,
            ))
            remaining -= 1
            current[l] = nxt[l]
            nxt[l] += N
            active[l] = current[l] < n_clips
            env.next_frame[l] = env.lib.clip_start[min(nxt[l], n_clips - 1)]
            ret[l] = 0.0
            steps[l] = 0
            for k in range(SM_N_ERR):
                esum[l * SM_N_ERR + k] = 0.0
        if verbose and n_steps >= next_report:
            print("  step", n_steps, "| clips done", len(results), "/", n_clips, "|", Float64(perf_counter_ns() - t0) * 1e-9 / Float64(n_steps), "s/step")
            next_report += 100
    return (results^, Float64(perf_counter_ns() - t0) * 1e-9 / Float64(max(n_steps, 1)))
