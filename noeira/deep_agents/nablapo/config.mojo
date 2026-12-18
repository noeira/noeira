"""∇PO's networks and the preset.

    comptime Env = DiffPhysicsEnv[HalfCheetahDiff, 512, 8]
    var agent = NablaPO[Env](ctx, NablaPOConfig(total_steps=100_000_000))
"""

from max.gpu.host import DeviceContext

from noeira.nn.combinators.init_with import InitWith
from noeira.nn.combinators.parallel import Parallel
from noeira.nn.combinators.sequential import Sequential
from noeira.nn.core.initializer import Initializer, Orthogonal, ScaledKaiming
from noeira.nn.primitives.activations import ELU, Tanh
from noeira.nn.primitives.linear import Linear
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
