"""CartPole-Continuous CEM planning demo using the PCN amortized world model.

Same training pipeline as the Pendulum amortized PC test (encoder + amortized
posterior + cosine LR + bootstrap refinement), then a CEM planner that uses
the world model in imagination to pick continuous forces. This is the third
real env in the world-model line, after MountainCar (PCN won) and Pendulum
(all approaches failed).

CartPole-Continuous (Gymnasium analytical dynamics, inlined):
- State / Obs (4D): [x, x_dot, θ, θ_dot] (cart pos, cart vel, pole angle, pole
  angular vel). Normalized to [-1, 1] for the world model:
  x/2.4, x_dot/3.0, θ/0.2, θ_dot/2.0.
- Action (1D continuous): force_norm ∈ [-1, 1]; applied force = action × 10 N.
- Reset: each state dim ∼ U(-0.05, 0.05).
- Termination: |x| > 2.4 or |θ| > 0.2 rad.
- Reward (env-native): +1 per surviving step; we use the planner score below.

Planner score: −Σ_h (θ_h² + 0.05·x_h² + 0.001·a_h²). Penalizes pole tilt and
cart drift; tiny action cost prevents wasted force.

Pass criterion: episode survives ≥ 195 of 200 steps without termination. Pass
if ≥ 3 of 5 eval episodes meet that bar.

Run:
    pixi run mojo run -I . tests/pcn/test_cartpole_cem_planning.mojo
"""

from std.math import sqrt, log, cos, sin, tanh, pi
from std.memory import alloc, unsafe_memset
from std.random.philox import Random as PhiloxRandom
from std.time import perf_counter_ns
from noeira.core.tiles import tile

from noeira.nn.constants import DT as dtype
from noeira.experimental.pcn.pc_initializer import PCXavier
from noeira.experimental.pcn.pc_optimizer import PCAdam
from noeira.experimental.pcn.pc_scheduler import CosineWarmupSchedule
from noeira.experimental.pcn import (
    PCBlock,
    PCEncoder,
    PCSequential,
    PCTanh,
    PCTrainer,
    clip_grad_norm,
)
from std.memory.alloc import unsafe_alloc


# CartPole-Continuous physics (Gymnasium defaults).
comptime CP_GRAVITY: Float64 = 9.8
comptime CP_MASSCART: Float64 = 1.0
comptime CP_MASSPOLE: Float64 = 0.1
comptime CP_TOTAL_MASS: Float64 = CP_MASSCART + CP_MASSPOLE  # 1.1
comptime CP_LENGTH: Float64 = 0.5  # half pole length
comptime CP_POLEMASS_LENGTH: Float64 = CP_MASSPOLE * CP_LENGTH  # 0.05
comptime CP_FORCE_MAG: Float64 = 10.0
comptime CP_TAU: Float64 = 0.02  # integration timestep
comptime CP_X_THRESHOLD: Float64 = 2.4
comptime CP_THETA_THRESHOLD: Float64 = 0.2  # ~12 deg
comptime CP_RESET_RANGE: Float64 = 0.05

# Obs normalization scales (denominators).
comptime CP_X_SCALE: Float64 = 2.4
comptime CP_XDOT_SCALE: Float64 = 3.0
comptime CP_THETA_SCALE: Float64 = 0.2
comptime CP_THETADOT_SCALE: Float64 = 2.0

# World-model architecture (PC) — same family as MC/Pendulum tests.
comptime BATCH = 32
comptime HIDDEN = 64
comptime ACTION_DIM = 1
comptime OBS_DIM = 4
comptime AUG_DIM = HIDDEN + ACTION_DIM
comptime SEQ_LEN = 20
comptime T_REFINE_BOOTSTRAP = 30
comptime EPOCHS = 100
comptime N_BATCHES_PER_EPOCH = 100
comptime T_REFINE = 10
comptime WARMUP_EPOCHS = 5
comptime LR_MIN_SCALE: Float64 = 0.1
comptime LR_X: Float64 = 0.01
comptime ADAM_LR_PC: Float64 = 0.001
comptime ADAM_LR_ENC: Float64 = 0.001
comptime GRAD_CLIP_NORM: Float64 = 1.0

comptime ENC_INPUT_DIM = HIDDEN + ACTION_DIM + OBS_DIM
comptime ENC_HIDDEN_DIM = 64
comptime ENC_OUTPUT_DIM = HIDDEN
comptime ENC = PCEncoder[ENC_INPUT_DIM, ENC_HIDDEN_DIM, ENC_OUTPUT_DIM]
comptime ENC_PARAM_SIZE = ENC.PARAM_SIZE

# CEM planning hyperparameters.
comptime PLAN_HORIZON = 20
comptime N_SAMPLES = 128
comptime N_ELITES = 16
comptime N_CEM_ITERS = 2
comptime INITIAL_SIGMA: Float64 = 0.5
comptime MIN_SIGMA: Float64 = 0.05
comptime ACTION_PENALTY: Float64 = 0.001
comptime POS_PENALTY: Float64 = 0.05  # x² coefficient in score
comptime MAX_EPISODE_STEPS = 200
comptime PASS_STEPS = 195  # episode "solved" if survives ≥ this many steps.
comptime N_EVAL_EPISODES = 5

comptime NET = PCSequential[
    PCBlock[AUG_DIM, HIDDEN, PCTanh],
    PCBlock[HIDDEN, OBS_DIM, PCTanh],
]
comptime TRAINER = PCTrainer[
    PCBlock[AUG_DIM, HIDDEN, PCTanh],
    PCBlock[HIDDEN, OBS_DIM, PCTanh],
    dtype=dtype,
]
comptime OPT_PC = PCAdam[LR=ADAM_LR_PC]
comptime OPT_ENC = PCAdam[LR=ADAM_LR_ENC]
comptime SCHED = CosineWarmupSchedule[
    WARMUP_EPOCHS=WARMUP_EPOCHS, MIN_SCALE=LR_MIN_SCALE
]


def _step_cartpole(
    x: Float64,
    x_dot: Float64,
    theta: Float64,
    theta_dot: Float64,
    action_norm: Float64,
) -> Tuple[Float64, Float64, Float64, Float64]:
    """One step of CartPole-Continuous dynamics (Gymnasium analytical Euler).

    Returns (x, x_dot, theta, theta_dot) AFTER one tau-second update.
    No termination check here — caller decides what to do at the boundary.
    """
    var u = action_norm
    if u > 1.0:
        u = 1.0
    elif u < -1.0:
        u = -1.0
    var force = u * CP_FORCE_MAG
    var ct = cos(theta)
    var st = sin(theta)
    var temp = (
        force + CP_POLEMASS_LENGTH * theta_dot * theta_dot * st
    ) / CP_TOTAL_MASS
    var theta_acc = (CP_GRAVITY * st - ct * temp) / (
        CP_LENGTH * (4.0 / 3.0 - CP_MASSPOLE * ct * ct / CP_TOTAL_MASS)
    )
    var x_acc = temp - CP_POLEMASS_LENGTH * theta_acc * ct / CP_TOTAL_MASS
    var new_x = x + CP_TAU * x_dot
    var new_x_dot = x_dot + CP_TAU * x_acc
    var new_theta = theta + CP_TAU * theta_dot
    var new_theta_dot = theta_dot + CP_TAU * theta_acc
    return (new_x, new_x_dot, new_theta, new_theta_dot)


def _gen_rollout_into[
    SEQ_LEN_T: Int
](
    mut rng: PhiloxRandom,
    actions_buf: Pointer[Scalar[dtype], origin=MutAnyOrigin],
    obs_buf: Pointer[Scalar[dtype], origin=MutAnyOrigin],
    actions_offset: Int,
    obs_offset: Int,
):
    """Generate one CartPole-Continuous rollout for training.

    Random actions ~ U(-1, 1). No early termination — the world model needs
    to see what happens past the upright threshold too.
    """
    var u0 = Float64(rng.step_uniform()[0])
    var u1 = Float64(rng.step_uniform()[0])
    var u2 = Float64(rng.step_uniform()[0])
    var u3 = Float64(rng.step_uniform()[0])
    var x = (u0 * 2.0 - 1.0) * CP_RESET_RANGE
    var x_dot = (u1 * 2.0 - 1.0) * CP_RESET_RANGE
    var theta = (u2 * 2.0 - 1.0) * CP_RESET_RANGE
    var theta_dot = (u3 * 2.0 - 1.0) * CP_RESET_RANGE

    obs_buf[unsafe_offset=obs_offset + 0] = Scalar[dtype](x / CP_X_SCALE)
    obs_buf[unsafe_offset=obs_offset + 1] = Scalar[dtype](x_dot / CP_XDOT_SCALE)
    obs_buf[unsafe_offset=obs_offset + 2] = Scalar[dtype](theta / CP_THETA_SCALE)
    obs_buf[unsafe_offset=obs_offset + 3] = Scalar[dtype](theta_dot / CP_THETADOT_SCALE)

    for t in range(SEQ_LEN_T):
        var ua = Float64(rng.step_uniform()[0])
        var action_norm = ua * 2.0 - 1.0
        actions_buf[unsafe_offset=actions_offset + t] = Scalar[dtype](action_norm)
        var stepped = _step_cartpole(x, x_dot, theta, theta_dot, action_norm)
        x = stepped[0]
        x_dot = stepped[1]
        theta = stepped[2]
        theta_dot = stepped[3]
        obs_buf[unsafe_offset=obs_offset + (t + 1) * OBS_DIM + 0] = Scalar[dtype](
            x / CP_X_SCALE
        )
        obs_buf[unsafe_offset=obs_offset + (t + 1) * OBS_DIM + 1] = Scalar[dtype](
            x_dot / CP_XDOT_SCALE
        )
        obs_buf[unsafe_offset=obs_offset + (t + 1) * OBS_DIM + 2] = Scalar[dtype](
            theta / CP_THETA_SCALE
        )
        obs_buf[unsafe_offset=obs_offset + (t + 1) * OBS_DIM + 3] = Scalar[dtype](
            theta_dot / CP_THETADOT_SCALE
        )


def _gauss_pair(mut rng: PhiloxRandom) -> Tuple[Float64, Float64]:
    var u1 = Float64(rng.step_uniform()[0])
    var u2 = Float64(rng.step_uniform()[0])
    if u1 < 1e-12:
        u1 = 1e-12
    var r = sqrt(-2.0 * log(u1))
    var theta = 2.0 * pi * u2
    return (r * cos(theta), r * sin(theta))


def main() raises:
    print("=" * 60)
    print("CartPole-Continuous — CEM planning demo (PCN world model)")
    print("=" * 60)
    print(
        "  PC arch    : PCBlock[",
        AUG_DIM,
        ",",
        HIDDEN,
        ",PCTanh] → PCBlock[",
        HIDDEN,
        ",",
        OBS_DIM,
        ",PCTanh]",
    )
    print("  PC params  :", NET.PARAM_SIZE)
    print(
        "  Enc arch   : MLP[",
        ENC_INPUT_DIM,
        "→",
        ENC_HIDDEN_DIM,
        "→",
        ENC_OUTPUT_DIM,
        "]",
    )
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
    print("  Score      : -Σ (θ² + 0.05·x² + 0.001·a²)  (normalized obs)")
    print(
        "  Pass       : survive ≥",
        PASS_STEPS,
        " of",
        MAX_EPISODE_STEPS,
        " steps",
    )

    # ── PC params + Adam state ────────────────────────────────────────────────
    var pc_params_buf = unsafe_alloc[Scalar[dtype]](NET.PARAM_SIZE).as_unsafe_any_origin()
    var pc_grads_buf = unsafe_alloc[Scalar[dtype]](NET.PARAM_SIZE).as_unsafe_any_origin()
    var pc_opt_state_buf = unsafe_alloc[Scalar[dtype]](
        NET.PARAM_SIZE * OPT_PC.STATE_PER_PARAM
    ).as_unsafe_any_origin()
    var pc_opt_global_buf = unsafe_alloc[Scalar[dtype]](OPT_PC.GLOBAL_STATE_SIZE).as_unsafe_any_origin()
    unsafe_memset(pc_params_buf, 0, NET.PARAM_SIZE)
    unsafe_memset(pc_grads_buf, 0, NET.PARAM_SIZE)
    unsafe_memset(pc_opt_state_buf, 0, NET.PARAM_SIZE * OPT_PC.STATE_PER_PARAM)
    unsafe_memset(pc_opt_global_buf, 0, OPT_PC.GLOBAL_STATE_SIZE)
    var pc_params = tile[NET.PARAM_SIZE](pc_params_buf)
    var pc_grads = tile[NET.PARAM_SIZE](pc_grads_buf)
    var pc_opt_state = tile[NET.PARAM_SIZE, OPT_PC.STATE_PER_PARAM](pc_opt_state_buf)
    var pc_opt_global = tile[OPT_PC.GLOBAL_STATE_SIZE](pc_opt_global_buf)
    NET.pc_init_params[PCXavier, dtype](pc_params)

    var enc_params_buf = unsafe_alloc[Scalar[dtype]](ENC_PARAM_SIZE).as_unsafe_any_origin()
    var enc_grads_buf = unsafe_alloc[Scalar[dtype]](ENC_PARAM_SIZE).as_unsafe_any_origin()
    var enc_opt_state_buf = unsafe_alloc[Scalar[dtype]](
        ENC_PARAM_SIZE * OPT_ENC.STATE_PER_PARAM
    ).as_unsafe_any_origin()
    var enc_opt_global_buf = unsafe_alloc[Scalar[dtype]](OPT_ENC.GLOBAL_STATE_SIZE).as_unsafe_any_origin()
    unsafe_memset(enc_params_buf, 0, ENC_PARAM_SIZE)
    unsafe_memset(enc_grads_buf, 0, ENC_PARAM_SIZE)
    unsafe_memset(enc_opt_state_buf, 0, ENC_PARAM_SIZE * OPT_ENC.STATE_PER_PARAM)
    unsafe_memset(enc_opt_global_buf, 0, OPT_ENC.GLOBAL_STATE_SIZE)
    var enc_params = tile[ENC_PARAM_SIZE](enc_params_buf)
    var enc_grads = tile[ENC_PARAM_SIZE](enc_grads_buf)
    var enc_opt_state = tile[ENC_PARAM_SIZE, OPT_ENC.STATE_PER_PARAM](enc_opt_state_buf)
    var enc_opt_global = tile[OPT_ENC.GLOBAL_STATE_SIZE](enc_opt_global_buf)
    ENC.xavier_init[dtype](enc_params, UInt64(123))

    # PC scratch (BATCH=32 training; BATCH=1 views for filter).
    var lat_buf = unsafe_alloc[Scalar[dtype]](BATCH * NET.LATENT_DIM).as_unsafe_any_origin()
    var mu_eps_buf_raw = unsafe_alloc[Scalar[dtype]](BATCH * NET.SCRATCH_OUT_DIM).as_unsafe_any_origin()
    var a_below_buf_raw = unsafe_alloc[Scalar[dtype]](BATCH * NET.SCRATCH_IN_DIM).as_unsafe_any_origin()
    var z_below_buf_raw = unsafe_alloc[Scalar[dtype]](BATCH * NET.SCRATCH_IN_DIM).as_unsafe_any_origin()
    var dx_buf_raw = unsafe_alloc[Scalar[dtype]](BATCH * NET.LATENT_DIM).as_unsafe_any_origin()
    unsafe_memset(lat_buf, 0, BATCH * NET.LATENT_DIM)
    var latents = tile[BATCH, NET.LATENT_DIM](lat_buf)
    var mu_eps_buf = tile[BATCH, NET.SCRATCH_OUT_DIM](mu_eps_buf_raw)
    var a_below_buf = tile[BATCH, NET.SCRATCH_IN_DIM](a_below_buf_raw)
    var z_below_buf = tile[BATCH, NET.SCRATCH_IN_DIM](z_below_buf_raw)
    var dx_buf = tile[BATCH, NET.LATENT_DIM](dx_buf_raw)

    var x_in_buf = unsafe_alloc[Scalar[dtype]](BATCH * AUG_DIM).as_unsafe_any_origin()
    var y_tgt_buf = unsafe_alloc[Scalar[dtype]](BATCH * OBS_DIM).as_unsafe_any_origin()
    unsafe_memset(x_in_buf, 0, BATCH * AUG_DIM)
    unsafe_memset(y_tgt_buf, 0, BATCH * OBS_DIM)
    var x_in = tile[BATCH, AUG_DIM](x_in_buf)
    var y_target = tile[BATCH, OBS_DIM](y_tgt_buf)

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

    var latents_1 = tile[1, NET.LATENT_DIM](lat_buf)
    var mu_eps_buf_1 = tile[1, NET.SCRATCH_OUT_DIM](mu_eps_buf_raw)
    var a_below_buf_1 = tile[1, NET.SCRATCH_IN_DIM](a_below_buf_raw)
    var z_below_buf_1 = tile[1, NET.SCRATCH_IN_DIM](z_below_buf_raw)
    var dx_buf_1 = tile[1, NET.LATENT_DIM](dx_buf_raw)
    var x_in_1 = tile[1, AUG_DIM](x_in_buf)
    var y_target_1 = tile[1, OBS_DIM](y_tgt_buf)
    var enc_input_1 = tile[1, ENC_INPUT_DIM](enc_input_buf)
    var enc_hpre_1 = tile[1, ENC_HIDDEN_DIM](enc_hpre_buf)
    var enc_hact_1 = tile[1, ENC_HIDDEN_DIM](enc_hact_buf)
    var enc_output_1 = tile[1, ENC_OUTPUT_DIM](enc_output_buf)

    var actions_buf = unsafe_alloc[Scalar[dtype]](BATCH * SEQ_LEN).as_unsafe_any_origin()
    var obs_buf = unsafe_alloc[Scalar[dtype]](BATCH * (SEQ_LEN + 1) * OBS_DIM).as_unsafe_any_origin()

    # ── Train ────────────────────────────────────────────────────────────────
    print("\n  epoch | last_step_loss | wall_t (s)")
    print("  ------+----------------+------------")
    var rng = PhiloxRandom(seed=UInt64(7), offset=UInt64(0))
    var pc_step_num: Int = 0
    var enc_step_num: Int = 0
    var prev_z_buf = unsafe_alloc[Scalar[dtype]](BATCH * HIDDEN).as_unsafe_any_origin()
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
            unsafe_memset(prev_z_buf, 0, BATCH * HIDDEN)
            for t in range(0, SEQ_LEN + 1):
                for b in range(BATCH):
                    for j in range(HIDDEN):
                        enc_input_buf[unsafe_offset=b * ENC_INPUT_DIM + j] = prev_z_buf[unsafe_offset=
                            b * HIDDEN + j
                        ]
                    var act_val = (
                        Scalar[dtype](0.0) if t
                        == 0 else actions_buf[unsafe_offset=b * SEQ_LEN + (t - 1)]
                    )
                    enc_input_buf[unsafe_offset=b * ENC_INPUT_DIM + HIDDEN] = act_val
                    for d in range(OBS_DIM):
                        enc_input_buf[unsafe_offset=
                            b * ENC_INPUT_DIM + HIDDEN + ACTION_DIM + d
                        ] = obs_buf[unsafe_offset=
                            b * (SEQ_LEN + 1) * OBS_DIM + t * OBS_DIM + d
                        ]
                    for j in range(HIDDEN):
                        x_in_buf[unsafe_offset=b * AUG_DIM + j] = prev_z_buf[unsafe_offset=b * HIDDEN + j]
                    x_in_buf[unsafe_offset=b * AUG_DIM + HIDDEN] = act_val
                    for d in range(OBS_DIM):
                        y_tgt_buf[unsafe_offset=b * OBS_DIM + d] = obs_buf[unsafe_offset=
                            b * (SEQ_LEN + 1) * OBS_DIM + t * OBS_DIM + d
                        ]
                ENC.forward[BATCH, dtype](
                    enc_params, enc_input, enc_hpre, enc_hact, enc_output
                )
                for b in range(BATCH):
                    for j in range(HIDDEN):
                        lat_buf[unsafe_offset=b * NET.LATENT_DIM + j] = enc_output_buf[unsafe_offset=
                            b * ENC_OUTPUT_DIM + j
                        ]
                var T_refine_step = T_REFINE_BOOTSTRAP if t == 0 else T_REFINE
                var result = TRAINER.compute_grads_from_latents[BATCH](
                    pc_params,
                    pc_grads,
                    latents,
                    mu_eps_buf,
                    a_below_buf,
                    z_below_buf,
                    dx_buf,
                    x_in,
                    y_target,
                    T_infer=T_refine_step,
                    lr_x=Scalar[dtype](LR_X),
                )
                clip_grad_norm[NET.PARAM_SIZE, dtype](pc_grads, GRAD_CLIP_NORM)
                pc_step_num += 1
                OPT_PC.step[NET.PARAM_SIZE, dtype](
                    pc_params,
                    pc_grads,
                    pc_opt_state,
                    pc_opt_global,
                    pc_step_num,
                    lr_scale=lr_scale,
                )
                last_loss = result.output_loss_final
                for b in range(BATCH):
                    for j in range(HIDDEN):
                        enc_dz_buf[unsafe_offset=b * ENC_OUTPUT_DIM + j] = (
                            enc_output_buf[unsafe_offset=b * ENC_OUTPUT_DIM + j]
                            - lat_buf[unsafe_offset=b * NET.LATENT_DIM + j]
                        )
                ENC.backward[BATCH, dtype](
                    enc_params, enc_input, enc_hact, enc_dz, enc_grads
                )
                clip_grad_norm[ENC_PARAM_SIZE, dtype](enc_grads, GRAD_CLIP_NORM)
                enc_step_num += 1
                OPT_ENC.step[ENC_PARAM_SIZE, dtype](
                    enc_params,
                    enc_grads,
                    enc_opt_state,
                    enc_opt_global,
                    enc_step_num,
                    lr_scale=lr_scale,
                )
                for b in range(BATCH):
                    for j in range(HIDDEN):
                        prev_z_buf[unsafe_offset=b * HIDDEN + j] = lat_buf[unsafe_offset=
                            b * NET.LATENT_DIM + j
                        ]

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

    comptime offset_b1 = NET._param_offset[1]()
    var params_b0 = tile[NET.block_types[0].PARAM_SIZE](pc_params_buf)
    var params_b1 = tile[NET.block_types[1].PARAM_SIZE](pc_params_buf.unsafe_offset(offset_b1))

    # ── CEM imagination scratch ──────────────────────────────────────────────
    var cem_z_buf = unsafe_alloc[Scalar[dtype]](N_SAMPLES * HIDDEN).as_unsafe_any_origin()
    var cem_z_next_buf = unsafe_alloc[Scalar[dtype]](N_SAMPLES * HIDDEN).as_unsafe_any_origin()
    var cem_x_in_buf = unsafe_alloc[Scalar[dtype]](N_SAMPLES * AUG_DIM).as_unsafe_any_origin()
    var cem_a_z_buf = unsafe_alloc[Scalar[dtype]](N_SAMPLES * AUG_DIM).as_unsafe_any_origin()
    var cem_a_s_buf = unsafe_alloc[Scalar[dtype]](N_SAMPLES * HIDDEN).as_unsafe_any_origin()
    var cem_obs_pred_buf = unsafe_alloc[Scalar[dtype]](N_SAMPLES * OBS_DIM).as_unsafe_any_origin()
    var cem_actions_buf = unsafe_alloc[Scalar[dtype]](N_SAMPLES * PLAN_HORIZON).as_unsafe_any_origin()
    var cem_x_in = tile[N_SAMPLES, AUG_DIM](cem_x_in_buf)
    var cem_a_z = tile[N_SAMPLES, AUG_DIM](cem_a_z_buf)
    var cem_z_next = tile[N_SAMPLES, HIDDEN](cem_z_next_buf)
    var cem_a_s = tile[N_SAMPLES, HIDDEN](cem_a_s_buf)
    var cem_obs_pred = tile[N_SAMPLES, OBS_DIM](cem_obs_pred_buf)

    var cem_mu = List[Float64](capacity=PLAN_HORIZON)
    var cem_sigma = List[Float64](capacity=PLAN_HORIZON)
    var cem_scores = List[Float64](capacity=N_SAMPLES)
    var cem_indices = List[Int](capacity=N_SAMPLES)
    for _ in range(PLAN_HORIZON):
        cem_mu.append(0.0)
        cem_sigma.append(INITIAL_SIGMA)
    for _ in range(N_SAMPLES):
        cem_scores.append(0.0)
        cem_indices.append(0)

    var agent_z_buf = unsafe_alloc[Scalar[dtype]](HIDDEN).as_unsafe_any_origin()

    # ── Eval loop ────────────────────────────────────────────────────────────
    print("\n  === CEM planning evaluation ===")
    var eval_rng = PhiloxRandom(seed=UInt64(2027), offset=UInt64(0))
    var n_success: Int = 0
    var sum_steps_survived: Int = 0
    var t_eval_start = perf_counter_ns()

    for ep in range(N_EVAL_EPISODES):
        var u0 = Float64(eval_rng.step_uniform()[0])
        var u1 = Float64(eval_rng.step_uniform()[0])
        var u2 = Float64(eval_rng.step_uniform()[0])
        var u3 = Float64(eval_rng.step_uniform()[0])
        var x = (u0 * 2.0 - 1.0) * CP_RESET_RANGE
        var x_dot = (u1 * 2.0 - 1.0) * CP_RESET_RANGE
        var theta = (u2 * 2.0 - 1.0) * CP_RESET_RANGE
        var theta_dot = (u3 * 2.0 - 1.0) * CP_RESET_RANGE

        unsafe_memset(agent_z_buf, 0, HIDDEN)
        for h in range(PLAN_HORIZON):
            cem_mu[h] = 0.0
            cem_sigma[h] = INITIAL_SIGMA

        # Bootstrap encode + refine.
        for j in range(HIDDEN):
            enc_input_buf[unsafe_offset=j] = Scalar[dtype](0.0)
        enc_input_buf[unsafe_offset=HIDDEN] = Scalar[dtype](0.0)
        enc_input_buf[unsafe_offset=HIDDEN + ACTION_DIM + 0] = Scalar[dtype](x / CP_X_SCALE)
        enc_input_buf[unsafe_offset=HIDDEN + ACTION_DIM + 1] = Scalar[dtype](
            x_dot / CP_XDOT_SCALE
        )
        enc_input_buf[unsafe_offset=HIDDEN + ACTION_DIM + 2] = Scalar[dtype](
            theta / CP_THETA_SCALE
        )
        enc_input_buf[unsafe_offset=HIDDEN + ACTION_DIM + 3] = Scalar[dtype](
            theta_dot / CP_THETADOT_SCALE
        )
        for j in range(HIDDEN):
            x_in_buf[unsafe_offset=j] = Scalar[dtype](0.0)
        x_in_buf[unsafe_offset=HIDDEN] = Scalar[dtype](0.0)
        y_tgt_buf[unsafe_offset=0] = Scalar[dtype](x / CP_X_SCALE)
        y_tgt_buf[unsafe_offset=1] = Scalar[dtype](x_dot / CP_XDOT_SCALE)
        y_tgt_buf[unsafe_offset=2] = Scalar[dtype](theta / CP_THETA_SCALE)
        y_tgt_buf[unsafe_offset=3] = Scalar[dtype](theta_dot / CP_THETADOT_SCALE)
        ENC.forward[1, dtype](
            enc_params, enc_input_1, enc_hpre_1, enc_hact_1, enc_output_1
        )
        for j in range(HIDDEN):
            lat_buf[unsafe_offset=j] = enc_output_buf[unsafe_offset=j]
        _ = TRAINER.compute_grads_from_latents[1](
            pc_params,
            pc_grads,
            latents_1,
            mu_eps_buf_1,
            a_below_buf_1,
            z_below_buf_1,
            dx_buf_1,
            x_in_1,
            y_target_1,
            T_infer=T_REFINE_BOOTSTRAP,
            lr_x=Scalar[dtype](LR_X),
        )
        for j in range(HIDDEN):
            agent_z_buf[unsafe_offset=j] = lat_buf[unsafe_offset=j]

        var steps_survived: Int = 0
        var terminated_at: Int = -1

        for step in range(MAX_EPISODE_STEPS):
            # Termination check.
            var x_abs = x if x > 0.0 else -x
            var th_abs = theta if theta > 0.0 else -theta
            if x_abs > CP_X_THRESHOLD or th_abs > CP_THETA_THRESHOLD:
                terminated_at = step
                break
            steps_survived = step + 1

            # ── CEM ─────────────────────────────────────────────────────────
            for cem_iter in range(N_CEM_ITERS):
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

                for s in range(N_SAMPLES):
                    for j in range(HIDDEN):
                        cem_z_buf[unsafe_offset=s * HIDDEN + j] = agent_z_buf[unsafe_offset=j]
                    cem_scores[s] = 0.0

                for h in range(PLAN_HORIZON):
                    for s in range(N_SAMPLES):
                        for j in range(HIDDEN):
                            cem_x_in_buf[unsafe_offset=s * AUG_DIM + j] = cem_z_buf[unsafe_offset=
                                s * HIDDEN + j
                            ]
                        cem_x_in_buf[unsafe_offset=s * AUG_DIM + HIDDEN] = cem_actions_buf[unsafe_offset=
                            s * PLAN_HORIZON + h
                        ]
                    NET.block_types[0].predict[N_SAMPLES, dtype](
                        cem_x_in, params_b0, cem_z_next, cem_a_z
                    )
                    NET.block_types[1].predict[N_SAMPLES, dtype](
                        cem_z_next, params_b1, cem_obs_pred, cem_a_s
                    )
                    # Score: -θ² - 0.05·x² - 0.001·a²  (normalized obs).
                    for s in range(N_SAMPLES):
                        var x_norm = Float64(cem_obs_pred_buf[unsafe_offset=s * OBS_DIM + 0])
                        var th_norm = Float64(cem_obs_pred_buf[unsafe_offset=s * OBS_DIM + 2])
                        var a = Float64(cem_actions_buf[unsafe_offset=s * PLAN_HORIZON + h])
                        cem_scores[s] -= (
                            th_norm * th_norm
                            + POS_PENALTY * x_norm * x_norm
                            + ACTION_PENALTY * a * a
                        )
                    for s in range(N_SAMPLES):
                        for j in range(HIDDEN):
                            cem_z_buf[unsafe_offset=s * HIDDEN + j] = cem_z_next_buf[unsafe_offset=
                                s * HIDDEN + j
                            ]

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
            var action_norm = cem_mu[0]
            if action_norm > 1.0:
                action_norm = 1.0
            elif action_norm < -1.0:
                action_norm = -1.0
            var stepped = _step_cartpole(
                x, x_dot, theta, theta_dot, action_norm
            )
            x = stepped[0]
            x_dot = stepped[1]
            theta = stepped[2]
            theta_dot = stepped[3]

            # Filter.
            for j in range(HIDDEN):
                enc_input_buf[unsafe_offset=j] = agent_z_buf[unsafe_offset=j]
            enc_input_buf[unsafe_offset=HIDDEN] = Scalar[dtype](action_norm)
            enc_input_buf[unsafe_offset=HIDDEN + ACTION_DIM + 0] = Scalar[dtype](
                x / CP_X_SCALE
            )
            enc_input_buf[unsafe_offset=HIDDEN + ACTION_DIM + 1] = Scalar[dtype](
                x_dot / CP_XDOT_SCALE
            )
            enc_input_buf[unsafe_offset=HIDDEN + ACTION_DIM + 2] = Scalar[dtype](
                theta / CP_THETA_SCALE
            )
            enc_input_buf[unsafe_offset=HIDDEN + ACTION_DIM + 3] = Scalar[dtype](
                theta_dot / CP_THETADOT_SCALE
            )
            for j in range(HIDDEN):
                x_in_buf[unsafe_offset=j] = agent_z_buf[unsafe_offset=j]
            x_in_buf[unsafe_offset=HIDDEN] = Scalar[dtype](action_norm)
            y_tgt_buf[unsafe_offset=0] = Scalar[dtype](x / CP_X_SCALE)
            y_tgt_buf[unsafe_offset=1] = Scalar[dtype](x_dot / CP_XDOT_SCALE)
            y_tgt_buf[unsafe_offset=2] = Scalar[dtype](theta / CP_THETA_SCALE)
            y_tgt_buf[unsafe_offset=3] = Scalar[dtype](theta_dot / CP_THETADOT_SCALE)
            ENC.forward[1, dtype](
                enc_params, enc_input_1, enc_hpre_1, enc_hact_1, enc_output_1
            )
            for j in range(HIDDEN):
                lat_buf[unsafe_offset=j] = enc_output_buf[unsafe_offset=j]
            _ = TRAINER.compute_grads_from_latents[1](
                pc_params,
                pc_grads,
                latents_1,
                mu_eps_buf_1,
                a_below_buf_1,
                z_below_buf_1,
                dx_buf_1,
                x_in_1,
                y_target_1,
                T_infer=T_REFINE,
                lr_x=Scalar[dtype](LR_X),
            )
            for j in range(HIDDEN):
                agent_z_buf[unsafe_offset=j] = lat_buf[unsafe_offset=j]

            for h in range(PLAN_HORIZON - 1):
                cem_mu[h] = cem_mu[h + 1]
                cem_sigma[h] = cem_sigma[h + 1]
            cem_mu[PLAN_HORIZON - 1] = 0.0
            cem_sigma[PLAN_HORIZON - 1] = INITIAL_SIGMA

        sum_steps_survived += steps_survived
        var passed = steps_survived >= PASS_STEPS
        if passed:
            n_success += 1
        if terminated_at == -1:
            print(
                "    ep=",
                ep,
                " : SURVIVED full ",
                MAX_EPISODE_STEPS,
                " steps (final |x|=",
                x if x > 0.0 else -x,
                " |θ|=",
                theta if theta > 0.0 else -theta,
                ")",
                " →",
                "PASS" if passed else "MISS",
            )
        else:
            print(
                "    ep=",
                ep,
                " : terminated at step ",
                terminated_at,
                " (|x|=",
                x if x > 0.0 else -x,
                " |θ|=",
                theta if theta > 0.0 else -theta,
                ")",
                " →",
                "PASS" if passed else "MISS",
            )

    var t_eval = Float64(perf_counter_ns() - t_eval_start) / 1e9
    print("\n  eval wall time:", t_eval, "s")
    print("  success rate :", n_success, "/", N_EVAL_EPISODES)
    print(
        "  avg steps survived (all eps):",
        Float64(sum_steps_survived) / Float64(N_EVAL_EPISODES),
    )

    var pass_threshold = (N_EVAL_EPISODES + 1) // 2
    if n_success >= pass_threshold:
        print(
            "\n  [PASS] CEM planner solved",
            n_success,
            "/",
            N_EVAL_EPISODES,
            " (threshold:",
            pass_threshold,
            ")",
        )
    else:
        print(
            "\n  [FAIL] CEM planner solved only",
            n_success,
            "/",
            N_EVAL_EPISODES,
            " (need ≥",
            pass_threshold,
            ")",
        )

    # cleanup
    pc_params_buf.unsafe_free()
    pc_grads_buf.unsafe_free()
    pc_opt_state_buf.unsafe_free()
    pc_opt_global_buf.unsafe_free()
    enc_params_buf.unsafe_free()
    enc_grads_buf.unsafe_free()
    enc_opt_state_buf.unsafe_free()
    enc_opt_global_buf.unsafe_free()
    lat_buf.unsafe_free()
    mu_eps_buf_raw.unsafe_free()
    a_below_buf_raw.unsafe_free()
    z_below_buf_raw.unsafe_free()
    dx_buf_raw.unsafe_free()
    x_in_buf.unsafe_free()
    y_tgt_buf.unsafe_free()
    enc_input_buf.unsafe_free()
    enc_hpre_buf.unsafe_free()
    enc_hact_buf.unsafe_free()
    enc_output_buf.unsafe_free()
    enc_dz_buf.unsafe_free()
    actions_buf.unsafe_free()
    obs_buf.unsafe_free()
    prev_z_buf.unsafe_free()
    cem_z_buf.unsafe_free()
    cem_z_next_buf.unsafe_free()
    cem_x_in_buf.unsafe_free()
    cem_a_z_buf.unsafe_free()
    cem_a_s_buf.unsafe_free()
    cem_obs_pred_buf.unsafe_free()
    cem_actions_buf.unsafe_free()
    agent_z_buf.unsafe_free()
    print("=== Done ===")
