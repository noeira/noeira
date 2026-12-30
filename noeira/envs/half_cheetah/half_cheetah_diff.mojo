"""HalfCheetah for `DiffPhysicsEnv`: `HalfCheetahConfig`'s observation and
reward, with their derivatives. No angle penalty (its weight is 0 there) and no
termination, as `Phyics3dEnv` runs it by default."""

from noeira.deep_agents.training.diff_env import P
from noeira.envs.diff_physics_env import DiffTask, F

from .half_cheetah_config import HalfCheetahConfig
from .half_cheetah_xml import HalfCheetahModel

comptime _STEP = F(
    Float64(HalfCheetahModel.TIMESTEP) * Float64(HalfCheetahConfig.FRAME_SKIP)
)
comptime _FORWARD = F(HalfCheetahConfig.FORWARD_REWARD_WEIGHT) / _STEP
comptime _COST = F(HalfCheetahConfig.CTRL_COST_WEIGHT)
comptime _NQ = HalfCheetahModel.NQ
comptime _NV = HalfCheetahModel.NV


struct HalfCheetahDiff(DiffTask):
    comptime MODEL = HalfCheetahModel
    comptime CONFIG = HalfCheetahConfig

    @always_inline
    @staticmethod
    def observe(q: P, v: P, obs: P):
        """The state without rootx."""
        comptime assert HalfCheetahConfig.ANGLE_PENALTY_WEIGHT == 0.0, (
            "HalfCheetahDiff has no angle penalty"
        )
        for i in range(1, _NQ):
            obs[unsafe_offset=i - 1] = q[unsafe_offset=i]
        for i in range(_NV):
            obs[unsafe_offset=_NQ - 1 + i] = v[unsafe_offset=i]

    @always_inline
    @staticmethod
    def observe_vjp(q: P, v: P, g_obs: P, g_q: P, g_v: P):
        for i in range(1, _NQ):
            g_q[unsafe_offset=i] += g_obs[unsafe_offset=i - 1]
        for i in range(_NV):
            g_v[unsafe_offset=i] += g_obs[unsafe_offset=_NQ - 1 + i]

    @always_inline
    @staticmethod
    def reward(q0: P, v0: P, q1: P, v1: P, action: P) -> F:
        var cost = F(0)
        for j in range(HalfCheetahModel.ACTION_DIM):
            cost += action[unsafe_offset=j] * action[unsafe_offset=j]
        return (q1[unsafe_offset=0] - q0[unsafe_offset=0]) * _FORWARD - (
            _COST * cost
        )

    @always_inline
    @staticmethod
    def reward_vjp_after(
        q0: P, v0: P, q1: P, v1: P, action: P, g_q1: P, g_v1: P
    ):
        g_q1[unsafe_offset=0] += _FORWARD

    @always_inline
    @staticmethod
    def reward_vjp_before(
        q0: P, v0: P, q1: P, v1: P, action: P, g_q0: P, g_v0: P, g_action: P
    ):
        g_q0[unsafe_offset=0] -= _FORWARD
        for j in range(HalfCheetahModel.ACTION_DIM):
            g_action[unsafe_offset=j] -= 2 * _COST * action[unsafe_offset=j]
