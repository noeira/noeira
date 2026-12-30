"""MountainCar Continuous CEM planning — MLP baseline w/ multi-step BPTT.

Strongest MLP defense: replaces the single-step reconstruction loss from
`test_mountain_car_mlp_baseline_cem.mojo` with K-step BPTT through the
imagined rollout. Encoder is used only once (at t=0) to bootstrap z_0; the
transition then rolls forward K steps and the decoder predicts each obs.
Loss = Σ_k ||μ_obs_{k+1} − obs_actual_{k+1}||² for k=0..K-1.

Backward sweeps from k=K-1 down to k=0:
  - d_mu_obs_k+1 = mu_obs_k+1 − obs_actual_k+1
  - decoder backward → +d_W_D, +d_b_D, d_mu_z_next_k_decoder
  - d_mu_z_next_k = d_mu_z_next_k_decoder + d_z_from_next  (chained from k+1)
  - transition backward → +d_W_T, +d_b_T, d_x_aug_k
  - d_z_from_next ← d_x_aug_k[0:HIDDEN]   (for the next iteration, lower k)
At k=0, d_x_aug_0[0:HIDDEN] feeds back through the encoder.

This is the strongest standard-MLP setup: the training objective matches the
planner's imagined-rollout use case exactly. If PCN still beats this, the
inductive-bias claim is much sharper.

Architecture and hyperparameters identical to the PCN test and the
single-step MLP baseline (12,866 total params).

Run:
    pixi run mojo run -I . tests/pcn/test_mountain_car_mlp_bptt_cem.mojo
"""

from std.math import sqrt, log, cos, sin, tanh, pi
from std.memory import alloc, unsafe_memset
from std.random.philox import Random as PhiloxRandom
from std.sys import argv
from std.time import perf_counter_ns
from noeira.core.tiles import tile

from noeira.nn.constants import DT as dtype
from noeira.experimental.pcn.pc_optimizer import PCAdam
from noeira.experimental.pcn.pc_scheduler import CosineWarmupSchedule
from noeira.experimental.pcn import PCEncoder, clip_grad_norm
from std.memory.alloc import unsafe_alloc


# MountainCar Continuous physics (Gymnasium defaults).
comptime MC_FORCE: Float64 = 0.0015
comptime MC_GRAVITY: Float64 = 0.0025
comptime MC_MAX_SPEED: Float64 = 0.07
comptime MC_MIN_POSITION: Float64 = -1.2
comptime MC_MAX_POSITION: Float64 = 0.6
comptime MC_GOAL_POSITION: Float64 = 0.45
comptime MC_POS_CENTER: Float64 = -0.3
comptime MC_POS_HALF_RANGE: Float64 = 0.9

# Architecture — identical to PCN and single-step MLP tests.
comptime BATCH = 32
comptime HIDDEN = 64
comptime ACTION_DIM = 1
comptime OBS_DIM = 2
comptime AUG_DIM = HIDDEN + ACTION_DIM
comptime SEQ_LEN = 20
comptime K_BPTT = SEQ_LEN  # Roll the full training rollout per BPTT pass.
comptime EPOCHS = 100
comptime N_BATCHES_PER_EPOCH = 100
comptime WARMUP_EPOCHS = 5
comptime LR_MIN_SCALE: Float64 = 0.1
comptime ADAM_LR: Float64 = 0.001
comptime GRAD_CLIP_NORM: Float64 = 1.0

comptime ENC_INPUT_DIM = HIDDEN + ACTION_DIM + OBS_DIM
comptime ENC_HIDDEN_DIM = 64
comptime ENC_OUTPUT_DIM = HIDDEN
comptime ENC = PCEncoder[ENC_INPUT_DIM, ENC_HIDDEN_DIM, ENC_OUTPUT_DIM]
comptime ENC_PARAM_SIZE = ENC.PARAM_SIZE

comptime T_PARAM_SIZE = AUG_DIM * HIDDEN + HIDDEN
comptime D_PARAM_SIZE = HIDDEN * OBS_DIM + OBS_DIM
comptime T_W_OFFSET = 0
comptime T_B_OFFSET = AUG_DIM * HIDDEN
comptime D_W_OFFSET = 0
comptime D_B_OFFSET = HIDDEN * OBS_DIM

# CEM planning — identical to the other tests.
comptime PLAN_HORIZON = 20
comptime N_SAMPLES = 128
comptime N_ELITES = 16
comptime N_CEM_ITERS = 2
comptime INITIAL_SIGMA: Float64 = 0.5
comptime MIN_SIGMA: Float64 = 0.05
comptime ACTION_PENALTY: Float64 = 0.001
comptime MAX_EPISODE_STEPS = 200
comptime N_EVAL_EPISODES = 5

comptime OPT = PCAdam[LR=ADAM_LR]
comptime SCHED = CosineWarmupSchedule[
    WARMUP_EPOCHS=WARMUP_EPOCHS, MIN_SCALE=LR_MIN_SCALE
]


def _step_mountain_car(
    position: Float64, velocity: Float64, action: Float64
) -> Tuple[Float64, Float64]:
    var u = action
    if u > 1.0:
        u = 1.0
    elif u < -1.0:
        u = -1.0
    var new_v = velocity + u * MC_FORCE - cos(3.0 * position) * MC_GRAVITY
    if new_v > MC_MAX_SPEED:
        new_v = MC_MAX_SPEED
    elif new_v < -MC_MAX_SPEED:
        new_v = -MC_MAX_SPEED
    var new_p = position + new_v
    if new_p < MC_MIN_POSITION:
        new_p = MC_MIN_POSITION
        new_v = 0.0
    elif new_p > MC_MAX_POSITION:
        new_p = MC_MAX_POSITION
        new_v = 0.0
    return (new_p, new_v)


def _gen_rollout_into[
    SEQ_LEN_T: Int
](
    mut rng: PhiloxRandom,
    actions_buf: Pointer[Scalar[dtype], origin=MutAnyOrigin],
    obs_buf: Pointer[Scalar[dtype], origin=MutAnyOrigin],
    actions_offset: Int,
    obs_offset: Int,
):
    var u0 = Float64(rng.step_uniform()[0])
    var position = -0.6 + u0 * 0.2
    var velocity = 0.0
    obs_buf[unsafe_offset=obs_offset + 0] = Scalar[dtype](
        (position - MC_POS_CENTER) / MC_POS_HALF_RANGE
    )
    obs_buf[unsafe_offset=obs_offset + 1] = Scalar[dtype](velocity / MC_MAX_SPEED)
    for t in range(SEQ_LEN_T):
        var ua = Float64(rng.step_uniform()[0])
        var action_norm = ua * 2.0 - 1.0
        actions_buf[unsafe_offset=actions_offset + t] = Scalar[dtype](action_norm)
        var stepped = _step_mountain_car(position, velocity, action_norm)
        position = stepped[0]
        velocity = stepped[1]
        obs_buf[unsafe_offset=obs_offset + (t + 1) * OBS_DIM + 0] = Scalar[dtype](
            (position - MC_POS_CENTER) / MC_POS_HALF_RANGE
        )
        obs_buf[unsafe_offset=obs_offset + (t + 1) * OBS_DIM + 1] = Scalar[dtype](
            velocity / MC_MAX_SPEED
        )


def _gauss_pair(mut rng: PhiloxRandom) -> Tuple[Float64, Float64]:
    var u1 = Float64(rng.step_uniform()[0])
    var u2 = Float64(rng.step_uniform()[0])
    if u1 < 1e-12:
        u1 = 1e-12
    var r = sqrt(-2.0 * log(u1))
    var theta = 2.0 * pi * u2
    return (r * cos(theta), r * sin(theta))


def _xavier_init_layer(
    params: Pointer[Scalar[dtype], origin=MutAnyOrigin],
    in_dim: Int,
    out_dim: Int,
    seed: UInt64,
):
    var rng = PhiloxRandom(seed=seed, offset=UInt64(0))
    var bound = sqrt(Float64(6.0) / Float64(in_dim + out_dim))
    for i in range(in_dim * out_dim):
        var u = Float64(rng.step_uniform()[0])
        params[unsafe_offset=i] = Scalar[dtype]((u * 2.0 - 1.0) * bound)
    for j in range(out_dim):
        params[unsafe_offset=in_dim * out_dim + j] = Scalar[dtype](0.0)


def _lt_forward[
    BATCH_T: Int, IN: Int, OUT: Int
](
    params: Pointer[Scalar[dtype], origin=MutAnyOrigin],
    x: Pointer[Scalar[dtype], origin=MutAnyOrigin],
    a: Pointer[Scalar[dtype], origin=MutAnyOrigin],
    mu: Pointer[Scalar[dtype], origin=MutAnyOrigin],
):
    """Forward: a = tanh(x); mu = a @ W + b. Caches `a` for backward."""
    for s in range(BATCH_T):
        for i in range(IN):
            a[unsafe_offset=s * IN + i] = Scalar[dtype](tanh(Float64(x[unsafe_offset=s * IN + i])))
        for j in range(OUT):
            var sum_j = Float64(params[unsafe_offset=IN * OUT + j])
            for i in range(IN):
                sum_j += Float64(a[unsafe_offset=s * IN + i]) * Float64(params[unsafe_offset=i * OUT + j])
            mu[unsafe_offset=s * OUT + j] = Scalar[dtype](sum_j)


def _lt_backward_accum[
    BATCH_T: Int, IN: Int, OUT: Int
](
    params: Pointer[Scalar[dtype], origin=MutAnyOrigin],
    a: Pointer[Scalar[dtype], origin=MutAnyOrigin],
    d_mu: Pointer[Scalar[dtype], origin=MutAnyOrigin],
    d_W: Pointer[Scalar[dtype], origin=MutAnyOrigin],
    d_b: Pointer[Scalar[dtype], origin=MutAnyOrigin],
    d_x: Pointer[Scalar[dtype], origin=MutAnyOrigin],
):
    """Backward through `μ = tanh(x) @ W + b`, ACCUMULATING into d_W and d_b
    (caller pre-zeros once before the BPTT sweep). Writes (overwrites) d_x.
    """
    for s in range(BATCH_T):
        for j in range(OUT):
            d_b[unsafe_offset=j] = Scalar[dtype](Float64(d_b[unsafe_offset=j]) + Float64(d_mu[unsafe_offset=s * OUT + j]))
        for i in range(IN):
            var a_i = Float64(a[unsafe_offset=s * IN + i])
            for j in range(OUT):
                var idx = i * OUT + j
                d_W[unsafe_offset=idx] = Scalar[dtype](
                    Float64(d_W[unsafe_offset=idx]) + a_i * Float64(d_mu[unsafe_offset=s * OUT + j])
                )
        for i in range(IN):
            var d_a_i: Float64 = 0
            for j in range(OUT):
                d_a_i += Float64(params[unsafe_offset=i * OUT + j]) * Float64(
                    d_mu[unsafe_offset=s * OUT + j]
                )
            var a_i = Float64(a[unsafe_offset=s * IN + i])
            d_x[unsafe_offset=s * IN + i] = Scalar[dtype](d_a_i * (1.0 - a_i * a_i))


def main() raises:
    # Optional `--seed N`. The default 0 reproduces the recorded single-seed
    # run exactly (init, data and eval streams all keep their old seeds).
    var run_seed: Int = 0
    var args = argv()
    if len(args) > 2 and String(args[1]) == "--seed":
        run_seed = Int(String(args[2]))
    var seed_off = UInt64(run_seed) * UInt64(1000)
    print("=" * 60)
    print("MountainCar Continuous — MLP w/ K-step BPTT + CEM planner")
    print("=" * 60)
    print("  Arch       : Encoder MLP (", ENC.PARAM_SIZE, " params)")
    print(
        "              + Linear[",
        AUG_DIM,
        "→",
        HIDDEN,
        "]+tanh transition (",
        T_PARAM_SIZE,
        ")",
    )
    print(
        "              + Linear[",
        HIDDEN,
        "→",
        OBS_DIM,
        "]+tanh decoder (",
        D_PARAM_SIZE,
        ")",
    )
    print(
        "  Total      :",
        ENC.PARAM_SIZE + T_PARAM_SIZE + D_PARAM_SIZE,
        " params",
    )
    print("  Training   : K-step BPTT, K =", K_BPTT, " (full-rollout)")
    print(
        "  CEM        : H=",
        PLAN_HORIZON,
        " N=",
        N_SAMPLES,
        " K=",
        N_ELITES,
        " iters=",
        N_CEM_ITERS,
    )

    # ── Model params + Adam state ─────────────────────────────────────────────
    var T_params_buf = unsafe_alloc[Scalar[dtype]](T_PARAM_SIZE).as_unsafe_any_origin()
    var T_grads_buf = unsafe_alloc[Scalar[dtype]](T_PARAM_SIZE).as_unsafe_any_origin()
    var T_opt_state_buf = unsafe_alloc[Scalar[dtype]](
        T_PARAM_SIZE * OPT.STATE_PER_PARAM
    ).as_unsafe_any_origin()
    var T_opt_global_buf = unsafe_alloc[Scalar[dtype]](OPT.GLOBAL_STATE_SIZE).as_unsafe_any_origin()
    unsafe_memset(T_params_buf, 0, T_PARAM_SIZE)
    unsafe_memset(T_grads_buf, 0, T_PARAM_SIZE)
    unsafe_memset(T_opt_state_buf, 0, T_PARAM_SIZE * OPT.STATE_PER_PARAM)
    unsafe_memset(T_opt_global_buf, 0, OPT.GLOBAL_STATE_SIZE)
    _xavier_init_layer(T_params_buf, AUG_DIM, HIDDEN, UInt64(7) + seed_off)
    var T_params = tile[T_PARAM_SIZE](T_params_buf)
    var T_grads = tile[T_PARAM_SIZE](T_grads_buf)
    var T_opt_state = tile[T_PARAM_SIZE, OPT.STATE_PER_PARAM](T_opt_state_buf)
    var T_opt_global = tile[OPT.GLOBAL_STATE_SIZE](T_opt_global_buf)

    var D_params_buf = unsafe_alloc[Scalar[dtype]](D_PARAM_SIZE).as_unsafe_any_origin()
    var D_grads_buf = unsafe_alloc[Scalar[dtype]](D_PARAM_SIZE).as_unsafe_any_origin()
    var D_opt_state_buf = unsafe_alloc[Scalar[dtype]](
        D_PARAM_SIZE * OPT.STATE_PER_PARAM
    ).as_unsafe_any_origin()
    var D_opt_global_buf = unsafe_alloc[Scalar[dtype]](OPT.GLOBAL_STATE_SIZE).as_unsafe_any_origin()
    unsafe_memset(D_params_buf, 0, D_PARAM_SIZE)
    unsafe_memset(D_grads_buf, 0, D_PARAM_SIZE)
    unsafe_memset(D_opt_state_buf, 0, D_PARAM_SIZE * OPT.STATE_PER_PARAM)
    unsafe_memset(D_opt_global_buf, 0, OPT.GLOBAL_STATE_SIZE)
    _xavier_init_layer(D_params_buf, HIDDEN, OBS_DIM, UInt64(8) + seed_off)
    var D_params = tile[D_PARAM_SIZE](D_params_buf)
    var D_grads = tile[D_PARAM_SIZE](D_grads_buf)
    var D_opt_state = tile[D_PARAM_SIZE, OPT.STATE_PER_PARAM](D_opt_state_buf)
    var D_opt_global = tile[OPT.GLOBAL_STATE_SIZE](D_opt_global_buf)

    var enc_params_buf = unsafe_alloc[Scalar[dtype]](ENC_PARAM_SIZE).as_unsafe_any_origin()
    var enc_grads_buf = unsafe_alloc[Scalar[dtype]](ENC_PARAM_SIZE).as_unsafe_any_origin()
    var enc_opt_state_buf = unsafe_alloc[Scalar[dtype]](
        ENC_PARAM_SIZE * OPT.STATE_PER_PARAM
    ).as_unsafe_any_origin()
    var enc_opt_global_buf = unsafe_alloc[Scalar[dtype]](OPT.GLOBAL_STATE_SIZE).as_unsafe_any_origin()
    unsafe_memset(enc_params_buf, 0, ENC_PARAM_SIZE)
    unsafe_memset(enc_grads_buf, 0, ENC_PARAM_SIZE)
    unsafe_memset(enc_opt_state_buf, 0, ENC_PARAM_SIZE * OPT.STATE_PER_PARAM)
    unsafe_memset(enc_opt_global_buf, 0, OPT.GLOBAL_STATE_SIZE)
    var enc_params = tile[ENC_PARAM_SIZE](enc_params_buf)
    var enc_grads = tile[ENC_PARAM_SIZE](enc_grads_buf)
    var enc_opt_state = tile[ENC_PARAM_SIZE, OPT.STATE_PER_PARAM](enc_opt_state_buf)
    var enc_opt_global = tile[OPT.GLOBAL_STATE_SIZE](enc_opt_global_buf)
    ENC.xavier_init[dtype](enc_params, UInt64(123) + seed_off)

    # ── Encoder scratch (BATCH=32 only used at t=0) ───────────────────────────
    var enc_input_buf = unsafe_alloc[Scalar[dtype]](BATCH * ENC_INPUT_DIM).as_unsafe_any_origin()
    var enc_hpre_buf = unsafe_alloc[Scalar[dtype]](BATCH * ENC_HIDDEN_DIM).as_unsafe_any_origin()
    var enc_hact_buf = unsafe_alloc[Scalar[dtype]](BATCH * ENC_HIDDEN_DIM).as_unsafe_any_origin()
    var enc_output_buf = unsafe_alloc[Scalar[dtype]](BATCH * ENC_OUTPUT_DIM).as_unsafe_any_origin()
    var enc_dz_buf = unsafe_alloc[Scalar[dtype]](BATCH * ENC_OUTPUT_DIM).as_unsafe_any_origin()
    var enc_input = tile[BATCH, ENC_INPUT_DIM](enc_input_buf)
    var enc_hpre = tile[BATCH, ENC_HIDDEN_DIM](enc_hpre_buf)
    var enc_hact = tile[BATCH, ENC_HIDDEN_DIM](enc_hact_buf)
    var enc_output = tile[BATCH, ENC_OUTPUT_DIM](enc_output_buf)
    var enc_dz = tile[BATCH, ENC_OUTPUT_DIM](enc_dz_buf)

    # ── BPTT cache (per-step activations, indexed by k) ───────────────────────
    var cache_x_aug_buf = unsafe_alloc[Scalar[dtype]](K_BPTT * BATCH * AUG_DIM).as_unsafe_any_origin()
    var cache_a_x_aug_buf = unsafe_alloc[Scalar[dtype]](K_BPTT * BATCH * AUG_DIM).as_unsafe_any_origin()
    var cache_mu_z_next_buf = unsafe_alloc[Scalar[dtype]](K_BPTT * BATCH * HIDDEN).as_unsafe_any_origin()
    var cache_a_z_next_buf = unsafe_alloc[Scalar[dtype]](K_BPTT * BATCH * HIDDEN).as_unsafe_any_origin()
    var cache_mu_obs_buf = unsafe_alloc[Scalar[dtype]](K_BPTT * BATCH * OBS_DIM).as_unsafe_any_origin()

    # Per-step backward buffers (reused across k).
    var d_mu_obs_buf = unsafe_alloc[Scalar[dtype]](BATCH * OBS_DIM).as_unsafe_any_origin()
    var d_mu_z_next_buf = unsafe_alloc[Scalar[dtype]](BATCH * HIDDEN).as_unsafe_any_origin()
    var d_z_from_next_buf = unsafe_alloc[Scalar[dtype]](BATCH * HIDDEN).as_unsafe_any_origin()
    var d_x_aug_buf = unsafe_alloc[Scalar[dtype]](BATCH * AUG_DIM).as_unsafe_any_origin()

    var actions_buf = unsafe_alloc[Scalar[dtype]](BATCH * SEQ_LEN).as_unsafe_any_origin()
    var obs_buf = unsafe_alloc[Scalar[dtype]](BATCH * (SEQ_LEN + 1) * OBS_DIM).as_unsafe_any_origin()

    # ── Train ────────────────────────────────────────────────────────────────
    print("\n  epoch | mean_loss | wall_t (s)")
    print("  ------+-----------+------------")
    var rng = PhiloxRandom(seed=UInt64(7) + seed_off, offset=UInt64(0))
    var step_num: Int = 0
    var t0 = perf_counter_ns()

    for epoch in range(EPOCHS):
        var lr_scale = SCHED.lr_scale_at(epoch, EPOCHS)
        var last_loss: Float64 = 0.0
        for batch_idx in range(N_BATCHES_PER_EPOCH):
            for b in range(BATCH):
                _gen_rollout_into[SEQ_LEN](
                    rng,
                    actions_buf,
                    obs_buf,
                    b * SEQ_LEN,
                    b * (SEQ_LEN + 1) * OBS_DIM,
                )

            # ── t=0 encoder: z_0 = enc(prev_z=0, prev_action=0, obs_0) ───────
            for b in range(BATCH):
                for j in range(HIDDEN):
                    enc_input_buf[unsafe_offset=b * ENC_INPUT_DIM + j] = Scalar[dtype](0.0)
                enc_input_buf[unsafe_offset=b * ENC_INPUT_DIM + HIDDEN] = Scalar[dtype](0.0)
                for d in range(OBS_DIM):
                    enc_input_buf[unsafe_offset=
                        b * ENC_INPUT_DIM + HIDDEN + ACTION_DIM + d
                    ] = obs_buf[unsafe_offset=b * (SEQ_LEN + 1) * OBS_DIM + d]
            ENC.forward[BATCH, dtype](
                enc_params, enc_input, enc_hpre, enc_hact, enc_output
            )

            # ── Forward: roll z forward through K_BPTT transitions ──────────
            # z_0 = encoder output. At step k, x_aug_k = [z_k, action_k];
            # z_{k+1} = transition(x_aug_k); obs_pred_{k+1} = decoder(z_{k+1}).
            # Cache (x_aug_k, a_x_aug_k, mu_z_next_k, a_z_next_k, mu_obs_k+1).
            for k in range(K_BPTT):
                # Build x_aug_k from current z (z_0 from encoder, or
                # mu_z_next_{k-1} for k > 0) and action_k.
                for b in range(BATCH):
                    if k == 0:
                        for j in range(HIDDEN):
                            cache_x_aug_buf[unsafe_offset=
                                k * BATCH * AUG_DIM + b * AUG_DIM + j
                            ] = enc_output_buf[unsafe_offset=b * ENC_OUTPUT_DIM + j]
                    else:
                        for j in range(HIDDEN):
                            cache_x_aug_buf[unsafe_offset=
                                k * BATCH * AUG_DIM + b * AUG_DIM + j
                            ] = cache_mu_z_next_buf[unsafe_offset=
                                (k - 1) * BATCH * HIDDEN + b * HIDDEN + j
                            ]
                    cache_x_aug_buf[unsafe_offset=
                        k * BATCH * AUG_DIM + b * AUG_DIM + HIDDEN
                    ] = actions_buf[unsafe_offset=b * SEQ_LEN + k]

                # Transition forward.
                _lt_forward[BATCH, AUG_DIM, HIDDEN](
                    T_params_buf,
                    cache_x_aug_buf.unsafe_offset(k * BATCH * AUG_DIM),
                    cache_a_x_aug_buf.unsafe_offset(k * BATCH * AUG_DIM),
                    cache_mu_z_next_buf.unsafe_offset(k * BATCH * HIDDEN),
                )
                # Decoder forward.
                _lt_forward[BATCH, HIDDEN, OBS_DIM](
                    D_params_buf,
                    cache_mu_z_next_buf.unsafe_offset(k * BATCH * HIDDEN),
                    cache_a_z_next_buf.unsafe_offset(k * BATCH * HIDDEN),
                    cache_mu_obs_buf.unsafe_offset(k * BATCH * OBS_DIM),
                )

            # ── Compute total loss (mean over batch × steps × dims) ─────────
            var sum_sq: Float64 = 0.0
            for k in range(K_BPTT):
                for b in range(BATCH):
                    for d in range(OBS_DIM):
                        var diff = Float64(
                            cache_mu_obs_buf[unsafe_offset=
                                k * BATCH * OBS_DIM + b * OBS_DIM + d
                            ]
                        ) - Float64(
                            obs_buf[unsafe_offset=
                                b * (SEQ_LEN + 1) * OBS_DIM
                                + (k + 1) * OBS_DIM
                                + d
                            ]
                        )
                        sum_sq += diff * diff
            last_loss = 0.5 * sum_sq / Float64(BATCH * K_BPTT)

            # ── Zero accumulating param gradients before backward sweep ─────
            unsafe_memset(T_grads_buf, 0, T_PARAM_SIZE)
            unsafe_memset(D_grads_buf, 0, D_PARAM_SIZE)
            # d_z_from_next starts at 0 for the last step (k=K-1).
            unsafe_memset(d_z_from_next_buf, 0, BATCH * HIDDEN)

            # ── Backward sweep: k = K-1 down to 0 ───────────────────────────
            for k_rev in range(K_BPTT):
                var k = K_BPTT - 1 - k_rev

                # 1. d_mu_obs_k+1 = mu_obs_k+1 − obs_actual_k+1
                for b in range(BATCH):
                    for d in range(OBS_DIM):
                        d_mu_obs_buf[unsafe_offset=b * OBS_DIM + d] = Scalar[dtype](
                            Float64(
                                cache_mu_obs_buf[unsafe_offset=
                                    k * BATCH * OBS_DIM + b * OBS_DIM + d
                                ]
                            )
                            - Float64(
                                obs_buf[unsafe_offset=
                                    b * (SEQ_LEN + 1) * OBS_DIM
                                    + (k + 1) * OBS_DIM
                                    + d
                                ]
                            )
                        )

                # 2. Decoder backward → d_W_D, d_b_D (accumulate);
                #    d_mu_z_next_k_decoder.
                _lt_backward_accum[BATCH, HIDDEN, OBS_DIM](
                    D_params_buf,
                    cache_a_z_next_buf.unsafe_offset(k * BATCH * HIDDEN),
                    d_mu_obs_buf,
                    D_grads_buf.unsafe_offset(D_W_OFFSET),
                    D_grads_buf.unsafe_offset(D_B_OFFSET),
                    d_mu_z_next_buf,
                )

                # 3. Add d_z_from_next (gradient flowing back from step k+1's
                # x_aug input) to d_mu_z_next_k.
                for b in range(BATCH):
                    for j in range(HIDDEN):
                        d_mu_z_next_buf[unsafe_offset=b * HIDDEN + j] = Scalar[dtype](
                            Float64(d_mu_z_next_buf[unsafe_offset=b * HIDDEN + j])
                            + Float64(d_z_from_next_buf[unsafe_offset=b * HIDDEN + j])
                        )

                # 4. Transition backward → d_W_T, d_b_T (accumulate);
                #    d_x_aug_k.
                _lt_backward_accum[BATCH, AUG_DIM, HIDDEN](
                    T_params_buf,
                    cache_a_x_aug_buf.unsafe_offset(k * BATCH * AUG_DIM),
                    d_mu_z_next_buf,
                    T_grads_buf.unsafe_offset(T_W_OFFSET),
                    T_grads_buf.unsafe_offset(T_B_OFFSET),
                    d_x_aug_buf,
                )

                # 5. d_z_from_next ← d_x_aug_k[0:HIDDEN] for next iteration
                #    (lower k). At k=0, this becomes d_z_0 for the encoder.
                for b in range(BATCH):
                    for j in range(HIDDEN):
                        d_z_from_next_buf[unsafe_offset=b * HIDDEN + j] = d_x_aug_buf[unsafe_offset=
                            b * AUG_DIM + j
                        ]
                # Action gradient (d_x_aug_k[HIDDEN]) is unused — actions are
                # observed inputs, not learned parameters here.

            # ── Encoder backward at k=0 ─────────────────────────────────────
            for b in range(BATCH):
                for j in range(HIDDEN):
                    enc_dz_buf[unsafe_offset=b * ENC_OUTPUT_DIM + j] = d_z_from_next_buf[unsafe_offset=
                        b * HIDDEN + j
                    ]
            ENC.backward[BATCH, dtype](
                enc_params, enc_input, enc_hact, enc_dz, enc_grads
            )

            # ── Grad clip + Adam step (all three modules, single update) ────
            clip_grad_norm[T_PARAM_SIZE, dtype](T_grads, GRAD_CLIP_NORM)
            clip_grad_norm[D_PARAM_SIZE, dtype](D_grads, GRAD_CLIP_NORM)
            clip_grad_norm[ENC_PARAM_SIZE, dtype](enc_grads, GRAD_CLIP_NORM)
            step_num += 1
            OPT.step[T_PARAM_SIZE, dtype](
                T_params,
                T_grads,
                T_opt_state,
                T_opt_global,
                step_num,
                lr_scale=lr_scale,
            )
            OPT.step[D_PARAM_SIZE, dtype](
                D_params,
                D_grads,
                D_opt_state,
                D_opt_global,
                step_num,
                lr_scale=lr_scale,
            )
            OPT.step[ENC_PARAM_SIZE, dtype](
                enc_params,
                enc_grads,
                enc_opt_state,
                enc_opt_global,
                step_num,
                lr_scale=lr_scale,
            )

        if epoch == 0 or (epoch + 1) % 10 == 0 or epoch == EPOCHS - 1:
            var elapsed = Float64(perf_counter_ns() - t0) / 1e9
            print(
                "    ep=",
                epoch,
                "  loss=",
                last_loss,
                "  lr_scale=",
                lr_scale,
                "  wall=",
                elapsed,
                "s",
            )

    var total_t = Float64(perf_counter_ns() - t0) / 1e9
    print("\n  total train time:", total_t, "s")

    # ── CEM imagination scratch (BATCH=N_SAMPLES) ─────────────────────────────
    var cem_z_buf = unsafe_alloc[Scalar[dtype]](N_SAMPLES * HIDDEN).as_unsafe_any_origin()
    var cem_x_aug_buf = unsafe_alloc[Scalar[dtype]](N_SAMPLES * AUG_DIM).as_unsafe_any_origin()
    var cem_a_x_aug_buf = unsafe_alloc[Scalar[dtype]](N_SAMPLES * AUG_DIM).as_unsafe_any_origin()
    var cem_mu_z_next_buf = unsafe_alloc[Scalar[dtype]](N_SAMPLES * HIDDEN).as_unsafe_any_origin()
    var cem_a_z_next_buf = unsafe_alloc[Scalar[dtype]](N_SAMPLES * HIDDEN).as_unsafe_any_origin()
    var cem_mu_obs_buf = unsafe_alloc[Scalar[dtype]](N_SAMPLES * OBS_DIM).as_unsafe_any_origin()
    var cem_actions_buf = unsafe_alloc[Scalar[dtype]](N_SAMPLES * PLAN_HORIZON).as_unsafe_any_origin()

    var cem_mu = List[Float64](capacity=PLAN_HORIZON)
    var cem_sigma = List[Float64](capacity=PLAN_HORIZON)
    var cem_scores = List[Float64](capacity=N_SAMPLES)
    var cem_max_pos = List[Float64](capacity=N_SAMPLES)
    var cem_indices = List[Int](capacity=N_SAMPLES)
    for _ in range(PLAN_HORIZON):
        cem_mu.append(0.0)
        cem_sigma.append(INITIAL_SIGMA)
    for _ in range(N_SAMPLES):
        cem_scores.append(0.0)
        cem_max_pos.append(-2.0)
        cem_indices.append(0)

    var agent_z_buf = unsafe_alloc[Scalar[dtype]](HIDDEN).as_unsafe_any_origin()

    print("\n  === CEM planning evaluation (MLP+BPTT baseline) ===")
    var eval_rng = PhiloxRandom(seed=UInt64(2027) + seed_off, offset=UInt64(0))
    var n_success: Int = 0
    var sum_steps_to_goal: Int = 0
    var t_eval_start = perf_counter_ns()

    var enc_input_1 = tile[1, ENC_INPUT_DIM](enc_input_buf)
    var enc_hpre_1 = tile[1, ENC_HIDDEN_DIM](enc_hpre_buf)
    var enc_hact_1 = tile[1, ENC_HIDDEN_DIM](enc_hact_buf)
    var enc_output_1 = tile[1, ENC_OUTPUT_DIM](enc_output_buf)

    for ep in range(N_EVAL_EPISODES):
        var u0 = Float64(eval_rng.step_uniform()[0])
        var position = -0.6 + u0 * 0.2
        var velocity = 0.0
        var max_position_seen: Float64 = position
        var reached_goal = False
        var step_at_goal: Int = -1

        unsafe_memset(agent_z_buf, 0, HIDDEN)
        for h in range(PLAN_HORIZON):
            cem_mu[h] = 0.0
            cem_sigma[h] = INITIAL_SIGMA

        # Bootstrap encode at episode start.
        for j in range(HIDDEN):
            enc_input_buf[unsafe_offset=j] = Scalar[dtype](0.0)
        enc_input_buf[unsafe_offset=HIDDEN] = Scalar[dtype](0.0)
        enc_input_buf[unsafe_offset=HIDDEN + ACTION_DIM + 0] = Scalar[dtype](
            (position - MC_POS_CENTER) / MC_POS_HALF_RANGE
        )
        enc_input_buf[unsafe_offset=HIDDEN + ACTION_DIM + 1] = Scalar[dtype](
            velocity / MC_MAX_SPEED
        )
        ENC.forward[1, dtype](
            enc_params, enc_input_1, enc_hpre_1, enc_hact_1, enc_output_1
        )
        for j in range(HIDDEN):
            agent_z_buf[unsafe_offset=j] = enc_output_buf[unsafe_offset=j]

        for step in range(MAX_EPISODE_STEPS):
            if position >= MC_GOAL_POSITION and not reached_goal:
                reached_goal = True
                step_at_goal = step
                n_success += 1
                sum_steps_to_goal += step
                break

            for cem_iter in range(N_CEM_ITERS):
                # Sample actions.
                var total = N_SAMPLES * PLAN_HORIZON
                var i = 0
                while i < total:
                    var pair = _gauss_pair(eval_rng)
                    var s0 = i // PLAN_HORIZON
                    var h0 = i % PLAN_HORIZON
                    var a0 = cem_mu[h0] + cem_sigma[h0] * pair[0]
                    if a0 > 1.0:
                        a0 = 1.0
                    elif a0 < -1.0:
                        a0 = -1.0
                    cem_actions_buf[unsafe_offset=s0 * PLAN_HORIZON + h0] = Scalar[dtype](a0)
                    i += 1
                    if i < total:
                        var s1 = i // PLAN_HORIZON
                        var h1 = i % PLAN_HORIZON
                        var a1 = cem_mu[h1] + cem_sigma[h1] * pair[1]
                        if a1 > 1.0:
                            a1 = 1.0
                        elif a1 < -1.0:
                            a1 = -1.0
                        cem_actions_buf[unsafe_offset=s1 * PLAN_HORIZON + h1] = Scalar[dtype](
                            a1
                        )
                        i += 1

                # Imagine.
                for s in range(N_SAMPLES):
                    for j in range(HIDDEN):
                        cem_z_buf[unsafe_offset=s * HIDDEN + j] = agent_z_buf[unsafe_offset=j]
                    cem_max_pos[s] = -2.0
                    cem_scores[s] = 0.0

                for h in range(PLAN_HORIZON):
                    for s in range(N_SAMPLES):
                        for j in range(HIDDEN):
                            cem_x_aug_buf[unsafe_offset=s * AUG_DIM + j] = cem_z_buf[unsafe_offset=
                                s * HIDDEN + j
                            ]
                        cem_x_aug_buf[unsafe_offset=s * AUG_DIM + HIDDEN] = cem_actions_buf[unsafe_offset=
                            s * PLAN_HORIZON + h
                        ]
                    _lt_forward[N_SAMPLES, AUG_DIM, HIDDEN](
                        T_params_buf,
                        cem_x_aug_buf,
                        cem_a_x_aug_buf,
                        cem_mu_z_next_buf,
                    )
                    _lt_forward[N_SAMPLES, HIDDEN, OBS_DIM](
                        D_params_buf,
                        cem_mu_z_next_buf,
                        cem_a_z_next_buf,
                        cem_mu_obs_buf,
                    )
                    for s in range(N_SAMPLES):
                        var pos_norm = Float64(cem_mu_obs_buf[unsafe_offset=s * OBS_DIM + 0])
                        var pos = pos_norm * MC_POS_HALF_RANGE + MC_POS_CENTER
                        if pos > cem_max_pos[s]:
                            cem_max_pos[s] = pos
                        var a = Float64(cem_actions_buf[unsafe_offset=s * PLAN_HORIZON + h])
                        cem_scores[s] -= ACTION_PENALTY * a * a
                    for s in range(N_SAMPLES):
                        for j in range(HIDDEN):
                            cem_z_buf[unsafe_offset=s * HIDDEN + j] = cem_mu_z_next_buf[unsafe_offset=
                                s * HIDDEN + j
                            ]

                for s in range(N_SAMPLES):
                    cem_scores[s] += cem_max_pos[s]

                # Top-K.
                for s in range(N_SAMPLES):
                    cem_indices[s] = s
                for k in range(N_ELITES):
                    var best_s = k
                    var best_score = cem_scores[cem_indices[k]]
                    for s in range(k + 1, N_SAMPLES):
                        if cem_scores[cem_indices[s]] > best_score:
                            best_score = cem_scores[cem_indices[s]]
                            best_s = s
                    if best_s != k:
                        var tmp = cem_indices[k]
                        cem_indices[k] = cem_indices[best_s]
                        cem_indices[best_s] = tmp

                # Refit.
                for h in range(PLAN_HORIZON):
                    var s_mu: Float64 = 0
                    for k in range(N_ELITES):
                        s_mu += Float64(
                            cem_actions_buf[unsafe_offset=cem_indices[k] * PLAN_HORIZON + h]
                        )
                    var new_mu = s_mu / Float64(N_ELITES)
                    var s_var: Float64 = 0
                    for k in range(N_ELITES):
                        var d = (
                            Float64(
                                cem_actions_buf[unsafe_offset=
                                    cem_indices[k] * PLAN_HORIZON + h
                                ]
                            )
                            - new_mu
                        )
                        s_var += d * d
                    var new_sigma = sqrt(s_var / Float64(N_ELITES))
                    if new_sigma < MIN_SIGMA:
                        new_sigma = MIN_SIGMA
                    cem_mu[h] = new_mu
                    cem_sigma[h] = new_sigma

            # Apply first action.
            var action = cem_mu[0]
            if action > 1.0:
                action = 1.0
            elif action < -1.0:
                action = -1.0
            var stepped = _step_mountain_car(position, velocity, action)
            position = stepped[0]
            velocity = stepped[1]
            if position > max_position_seen:
                max_position_seen = position

            # Filter agent latent (encoder forward, no settling).
            # Training only ever calls the encoder with prev_z = 0 and action = 0
            # (the t = 0 bootstrap), so the filter must call it the same way.
            # Feeding it `agent_z` and the action drove 65 of its 69 input
            # columns, which are still at their Xavier init, and that alone
            # took CartPole from 5/5 to 0/5.
            for j in range(HIDDEN):
                enc_input_buf[unsafe_offset=j] = Scalar[dtype](0.0)
            enc_input_buf[unsafe_offset=HIDDEN] = Scalar[dtype](0.0)
            enc_input_buf[unsafe_offset=HIDDEN + ACTION_DIM + 0] = Scalar[dtype](
                (position - MC_POS_CENTER) / MC_POS_HALF_RANGE
            )
            enc_input_buf[unsafe_offset=HIDDEN + ACTION_DIM + 1] = Scalar[dtype](
                velocity / MC_MAX_SPEED
            )
            ENC.forward[1, dtype](
                enc_params, enc_input_1, enc_hpre_1, enc_hact_1, enc_output_1
            )
            for j in range(HIDDEN):
                agent_z_buf[unsafe_offset=j] = enc_output_buf[unsafe_offset=j]

            # Shift μ window.
            for h in range(PLAN_HORIZON - 1):
                cem_mu[h] = cem_mu[h + 1]
                cem_sigma[h] = cem_sigma[h + 1]
            cem_mu[PLAN_HORIZON - 1] = 0.0
            cem_sigma[PLAN_HORIZON - 1] = INITIAL_SIGMA

        if not reached_goal:
            print(
                "    ep=",
                ep,
                " : MISS (max_position=",
                max_position_seen,
                ")",
            )
        else:
            print(
                "    ep=",
                ep,
                " : GOAL at step",
                step_at_goal,
                " (max_position=",
                max_position_seen,
                ")",
            )

    var t_eval = Float64(perf_counter_ns() - t_eval_start) / 1e9
    print("\n  eval wall time:", t_eval, "s")
    print("  success rate :", n_success, "/", N_EVAL_EPISODES)
    if n_success > 0:
        print(
            "  avg steps to goal (successful eps):",
            Float64(sum_steps_to_goal) / Float64(n_success),
        )

    print("\n  === MLP+BPTT baseline summary ===")
    print(
        "  Solved",
        n_success,
        "/",
        N_EVAL_EPISODES,
        " (PCN: 5/5 in avg 126.8 steps; MLP-1step: 0/5)",
    )

    # cleanup
    T_params_buf.unsafe_free()
    T_grads_buf.unsafe_free()
    T_opt_state_buf.unsafe_free()
    T_opt_global_buf.unsafe_free()
    D_params_buf.unsafe_free()
    D_grads_buf.unsafe_free()
    D_opt_state_buf.unsafe_free()
    D_opt_global_buf.unsafe_free()
    enc_params_buf.unsafe_free()
    enc_grads_buf.unsafe_free()
    enc_opt_state_buf.unsafe_free()
    enc_opt_global_buf.unsafe_free()
    enc_input_buf.unsafe_free()
    enc_hpre_buf.unsafe_free()
    enc_hact_buf.unsafe_free()
    enc_output_buf.unsafe_free()
    enc_dz_buf.unsafe_free()
    cache_x_aug_buf.unsafe_free()
    cache_a_x_aug_buf.unsafe_free()
    cache_mu_z_next_buf.unsafe_free()
    cache_a_z_next_buf.unsafe_free()
    cache_mu_obs_buf.unsafe_free()
    d_mu_obs_buf.unsafe_free()
    d_mu_z_next_buf.unsafe_free()
    d_z_from_next_buf.unsafe_free()
    d_x_aug_buf.unsafe_free()
    actions_buf.unsafe_free()
    obs_buf.unsafe_free()
    cem_z_buf.unsafe_free()
    cem_x_aug_buf.unsafe_free()
    cem_a_x_aug_buf.unsafe_free()
    cem_mu_z_next_buf.unsafe_free()
    cem_a_z_next_buf.unsafe_free()
    cem_mu_obs_buf.unsafe_free()
    cem_actions_buf.unsafe_free()
    agent_z_buf.unsafe_free()
    print("=== Done ===")
