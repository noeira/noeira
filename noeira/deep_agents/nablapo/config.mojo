"""∇PO's networks and the preset.

    comptime Env = DiffPhysicsEnv[HalfCheetahDiff, 512, 8]
    var agent = NablaPO[Env](ctx, NablaPOConfig(total_steps=100_000_000))
"""

from max.gpu.host import DeviceContext

from noeira.nn.combinators.init_with import InitWith
from noeira.nn.combinators.sequential import Sequential
from noeira.nn.core.initializer import ScaledKaiming
from noeira.nn.primitives.linear import Linear
from noeira.nn.primitives.silu import SiLU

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


def NablaPO[
    E: DiffBatchedEnv, HIDDEN: Int = 256, MINIBATCHES: Int = 4
](ctx: DeviceContext, var cfg: NablaPOConfig) raises -> NablaPOAgent[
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
