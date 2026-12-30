"""∇PO's networks and the preset.

    comptime Env = DiffPhysicsEnv[HalfCheetahDiff, 512, 8]
    var agent = NablaPO[Env](ctx, NablaPOConfig(total_steps=100_000_000))
"""

from max.gpu.host import DeviceContext

from noeira.nn.combinators.init_with import InitWith
from noeira.nn.combinators.parallel import Parallel
from noeira.nn.combinators.sequential import Sequential
from noeira.nn.core.initializer import (
    Initializer, Orthogonal, ScaledKaiming, TruncNormalHe, TruncNormalIn, Zero,
)
from noeira.nn.primitives.activations import ELU, Tanh
from noeira.nn.primitives.layer_norm_act import LayerNormAct
from noeira.nn.primitives.linear import Linear
from noeira.nn.primitives.ops.swish_op import SwishOp
from noeira.nn.primitives.silu import SiLU
from noeira.nn.primitives.slice import Slice

from ..training.diff_env import DiffBatchedEnv
from .agent import NablaPOAgent
from .options import NablaPOConfig


comptime NablaPOActorNet[OBS: Int, ACT: Int, HIDDEN: Int = 256] = Sequential[
    Linear[OBS, HIDDEN], SiLU[HIDDEN],
    Linear[HIDDEN, HIDDEN], SiLU[HIDDEN],
    Linear[HIDDEN, HIDDEN], SiLU[HIDDEN],
    InitWith[Linear[HIDDEN, ACT], ScaledKaiming[1, 100]],
]
"""The policy: the action itself, no distribution. It starts near 0."""

comptime NablaPOCriticNet[OBS: Int, HIDDEN: Int = 256] = Sequential[
    Linear[OBS, HIDDEN], SiLU[HIDDEN],
    Linear[HIDDEN, HIDDEN // 2], SiLU[HIDDEN // 2],
    InitWith[Linear[HIDDEN // 2, 1], ScaledKaiming[1, 100]],
]
"""Smooth, as the policy is: its derivative ends every window."""


# ── the humanoid's ──────────────────────────────────────────────────────────
comptime _Wide[IN: Int, OUT: Int, LAST: Initializer] = InitWith[
    Sequential[
        Linear[IN, 2048], ELU[2048],
        Linear[2048, 1024], ELU[1024],
        Linear[1024, 512], ELU[512],
        Linear[512, 256], ELU[256],
        InitWith[Linear[256, OUT], LAST],
    ],
    Orthogonal[],
]

comptime NablaPOEncoderNet[
    HISTORY: Int, GOAL: Int, ACT: Int, LATENT: Int = 32
] = Sequential[
    Parallel[
        Sequential[
            Slice[HISTORY + GOAL, HISTORY, HISTORY + GOAL],
            _Wide[GOAL, LATENT, Orthogonal[]],
            Tanh[LATENT],
        ],
        Slice[HISTORY + GOAL, 0, HISTORY],
    ],
    _Wide[LATENT + HISTORY, ACT, Orthogonal[1, 100]],
]
"""A policy for an observation that is a history, then a goal: the goal goes
through a narrow code."""

comptime NablaPOValueNet[OBS: Int] = InitWith[
    Sequential[
        Linear[OBS, 256], ELU[256], Linear[256, 128], ELU[128], Linear[128, 1]
    ],
    Orthogonal[],
]


# ── the tracker's: normalised, SiLU, the last layer at zero ─────────────────
comptime _Normed[IN: Int, OUT: Int, LAST: Initializer] = InitWith[
    Sequential[
        InitWith[Linear[IN, 2048], TruncNormalHe], LayerNormAct[2048, SwishOp],
        Linear[2048, 1024], LayerNormAct[1024, SwishOp],
        Linear[1024, 512], LayerNormAct[512, SwishOp],
        Linear[512, 256], LayerNormAct[256, SwishOp],
        InitWith[Linear[256, OUT], LAST],
    ],
    TruncNormalIn,
]
"""The original's `mup_silu_layernorm` (`nets/mlp.py`): the first matrix a
normal of variance 2 / fan_in, the others 1 / fan_in, each hidden layer
normalised before its SiLU."""

comptime NablaPOTrackerNet[
    HISTORY: Int, GOAL: Int, ACT: Int, LATENT: Int = 32
] = Sequential[
    Parallel[
        Sequential[
            Slice[HISTORY + GOAL, HISTORY, HISTORY + GOAL],
            _Normed[GOAL, LATENT, TruncNormalIn],
            Tanh[LATENT],
        ],
        Slice[HISTORY + GOAL, 0, HISTORY],
    ],
    _Normed[LATENT + HISTORY, ACT, Zero],
]
"""`NablaPOEncoderNet` with those layers: its first answer is no action."""

comptime NablaPOTrackerValueNet[OBS: Int] = InitWith[
    Sequential[
        InitWith[Linear[OBS, 256], TruncNormalHe], LayerNormAct[256, SwishOp],
        Linear[256, 128], LayerNormAct[128, SwishOp],
        InitWith[Linear[128, 1], Zero],
    ],
    TruncNormalIn,
]


def NablaPOTracker[
    E: DiffBatchedEnv, GOAL: Int, BATCH: Int = 16384, MINIBATCHES: Int = 4
](ctx: DeviceContext[], var cfg: NablaPOConfig) raises -> NablaPOAgent[
    E,
    NablaPOTrackerNet[E.OBS_DIM - GOAL, GOAL, E.ACT_DIM],
    NablaPOTrackerValueNet[E.CRITIC_DIM],
    E.N_ENVS * E.HORIZON // MINIBATCHES,
    BATCH,
]:
    """The published networks of the G1 following a clip, with
    `NablaPOConfig.for_tracking`. Where `cfg.muon` is not 0, the six hidden
    matrices of the policy are Muon's."""
    var agent = NablaPOAgent[
        E,
        NablaPOTrackerNet[E.OBS_DIM - GOAL, GOAL, E.ACT_DIM],
        NablaPOTrackerValueNet[E.CRITIC_DIM],
        E.N_ENVS * E.HORIZON // MINIBATCHES,
        BATCH,
    ](ctx, cfg^)
    if agent.trainer.cfg.muon > 0:
        # Of each `_Normed`, the matrices that are neither its first nor its
        # last: its children 2, 4 and 6. The encoder's is the second child of
        # the first branch, the decoder's the net's second child. A name that
        # the net does not have is refused when the training starts.
        var widths = [2048, 1024, 512, 256]
        var parts = [String("0.0.1."), String("1.")]
        for p in range(2):
            for i in range(3):
                agent.trainer.muon.add(
                    parts[p] + String(2 * i + 2) + ".weight", widths[i],
                    widths[i + 1],
                )
    return agent^


def NablaPOHumanoid[
    E: DiffBatchedEnv, GOAL: Int, BATCH: Int = 16384, MINIBATCHES: Int = 4
](ctx: DeviceContext[], var cfg: NablaPOConfig) raises -> NablaPOAgent[
    E,
    NablaPOEncoderNet[E.OBS_DIM - GOAL, GOAL, E.ACT_DIM],
    NablaPOValueNet[E.CRITIC_DIM],
    E.N_ENVS * E.HORIZON // MINIBATCHES,
    BATCH,
]:
    """The published networks of the G1's tasks; `GOAL`: the last numbers of the
    policy's observation. With `NablaPOConfig.for_humanoid`."""
    return NablaPOAgent[
        E,
        NablaPOEncoderNet[E.OBS_DIM - GOAL, GOAL, E.ACT_DIM],
        NablaPOValueNet[E.CRITIC_DIM],
        E.N_ENVS * E.HORIZON // MINIBATCHES,
        BATCH,
    ](ctx, cfg^)


def NablaPO[
    E: DiffBatchedEnv, HIDDEN: Int = 256, MINIBATCHES: Int = 4
](ctx: DeviceContext[], var cfg: NablaPOConfig) raises -> NablaPOAgent[
    E,
    NablaPOActorNet[E.OBS_DIM, E.ACT_DIM, HIDDEN],
    NablaPOCriticNet[E.OBS_DIM, HIDDEN],
    E.N_ENVS * E.HORIZON // MINIBATCHES,
]:
    """The published networks, for any `DiffBatchedEnv`."""
    return NablaPOAgent[
        E,
        NablaPOActorNet[E.OBS_DIM, E.ACT_DIM, HIDDEN],
        NablaPOCriticNet[E.OBS_DIM, HIDDEN],
        E.N_ENVS * E.HORIZON // MINIBATCHES,
    ](ctx, cfg^)
