"""From the cotangent of the joint forces to those of the control and of the
state the actuators read.

`actuation_vjp` is the backward of `dynamics/actuation.apply_actions_fields`
(motors, position and velocity servos, joint or fixed-tendon transmissions).
`pd_vjp` is the backward of a PD torque written in an environment, which is how
the mjlab G1 is driven: `tau = clamp(kp (target - q) - kd qd, -effort, effort)`.

A CLAMP PASSES ITS GRADIENT INSIDE ITS BOUNDS AND NOTHING OUTSIDE. A servo
whose force is clamped has no derivative at all: not the control's, and not the
gains' on the position and the velocity either.

`motors_vjp_gpu` is the batched one, on the device, for a model whose actuators
are all plain motors with no bound but the control's (`motors_refusal`).
`pd_torques_gpu` and `pd_vjp_gpu` are the batched PD law, one servo a hinge.
"""

from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceContext

from noeira.core.tiles import Tile
from noeira.nn.constants import TPB
from ..fields import DimsLike, SpecFields
from ..gpu.constants import (
    MODEL_ACTUATOR_SIZE, MODEL_ACT_TENDON_SIZE, JLIM_SIZE,
    ACT_IDX_KIND, ACT_IDX_GEAR, ACT_IDX_CTRL_MIN, ACT_IDX_CTRL_MAX,
    ACT_IDX_CTRL_LIMITED, ACT_IDX_FORCE_MIN, ACT_IDX_FORCE_MAX,
    ACT_IDX_FORCE_LIMITED, ACT_IDX_KP, ACT_IDX_KV, ACT_IDX_BIAS0,
    ACT_IDX_BIAS1, ACT_IDX_TRN_N, ACT_IDX_TRN_QADR_0, ACT_IDX_TRN_DADR_0,
    ACT_IDX_TRN_COEF_0, ACT_IDX_ACT_ADR, ACTTEN_IDX_STIFFNESS,
    ACTTEN_IDX_DAMPING, JLIM_IDX_DOF_ADR, JLIM_IDX_ACTFRC_LIMITED,
    JLIM_IDX_ACTFRC_MIN, JLIM_IDX_ACTFRC_MAX,
)
from ..parser.flat_model import (
    ACT_KIND_MOTOR, ACT_KIND_POSITION, ACT_KIND_VELOCITY,
)
from .spatial import Ptr


@always_inline
def pd_torque[
    DTYPE: DType
](
    kp: Scalar[DTYPE], kd: Scalar[DTYPE], effort: Scalar[DTYPE],
    target: Scalar[DTYPE], q: Scalar[DTYPE], qd: Scalar[DTYPE],
) -> Scalar[DTYPE]:
    return max(-effort, min(effort, kp * (target - q) - kd * qd))


@always_inline
def pd_vjp[
    DTYPE: DType
](
    kp: Scalar[DTYPE], kd: Scalar[DTYPE], effort: Scalar[DTYPE],
    target: Scalar[DTYPE], q: Scalar[DTYPE], qd: Scalar[DTYPE],
    g_tau: Scalar[DTYPE],
) -> Tuple[Scalar[DTYPE], Scalar[DTYPE], Scalar[DTYPE]]:
    """One joint's `(g_target, g_q, g_qd)`."""
    var tau = kp * (target - q) - kd * qd
    if tau < -effort or tau > effort:
        return (Scalar[DTYPE](0), Scalar[DTYPE](0), Scalar[DTYPE](0))
    return (kp * g_tau, -kp * g_tau, -kd * g_tau)


def actuation_refusal[
    DTYPE: DType, D: DimsLike
](sf: SpecFields[DTYPE, D]) -> String:
    """Why `actuation_vjp` cannot take this model, or nothing."""
    for i in range(sf.dims.get_nact()):
        var o = i * MODEL_ACTUATOR_SIZE
        var kind = Int(sf.actuators.data[o + ACT_IDX_KIND])
        if (
            kind != ACT_KIND_MOTOR and kind != ACT_KIND_POSITION
            and kind != ACT_KIND_VELOCITY
        ):
            return "an actuator that is not a motor, a position or a velocity servo"
        if Int(sf.actuators.data[o + ACT_IDX_ACT_ADR]) >= 0:
            return "an actuator with an activation state"
        if Int(sf.actuators.data[o + ACT_IDX_TRN_N]) == 0:
            return "an actuator on a site or a spatial tendon"
    for t in range(sf.dims.get_nten()):
        var o = t * MODEL_ACT_TENDON_SIZE
        if (
            sf.act_tendons.data[o + ACTTEN_IDX_STIFFNESS] != 0
            or sf.act_tendons.data[o + ACTTEN_IDX_DAMPING] != 0
        ):
            return "a tendon with a spring or a damper"
    return ""


def actuation_vjp[
    DTYPE: DType, D: DimsLike
](
    sf: SpecFields[DTYPE, D],
    qpos: Ptr[DTYPE], qvel: Ptr[DTYPE], ctrl: Ptr[DTYPE],  # nq, nv, nact
    g_tau: Ptr[DTYPE],  # nv
    g_q: Ptr[DTYPE], g_v: Ptr[DTYPE],  # nv each, ADDED TO
    g_ctrl: Ptr[DTYPE],  # nact, WRITTEN
) raises:
    """One world, on the host. `ctrl` in the actuators' own units (not the
    `NORMALIZED` ones)."""
    var why = actuation_refusal(sf)
    if why.byte_length() > 0:
        raise Error("actuation_vjp: not differentiated yet: " + why)
    var nv = sf.dims.get_nv()
    var nact = sf.dims.get_nact()
    ref act = sf.actuators.data
    var tau = List[Scalar[DTYPE]](length=nv, fill=0)  # before `actfrcrange`
    var live = List[Bool](length=nact, fill=True)
    for i in range(nact):
        var o = i * MODEL_ACTUATOR_SIZE
        var gear = act[o + ACT_IDX_GEAR]
        var u = ctrl[unsafe_offset=i]
        if act[o + ACT_IDX_CTRL_LIMITED] != 0:
            u = max(act[o + ACT_IDX_CTRL_MIN], min(act[o + ACT_IDX_CTRL_MAX], u))
        var force = act[o + ACT_IDX_KP] * u
        var n = Int(act[o + ACT_IDX_TRN_N])
        if Int(act[o + ACT_IDX_KIND]) != ACT_KIND_MOTOR:
            force += act[o + ACT_IDX_BIAS0]
            for k in range(n):
                var c = gear * act[o + ACT_IDX_TRN_COEF_0 + k]
                force += c * (
                    act[o + ACT_IDX_BIAS1]
                    * qpos[unsafe_offset=Int(act[o + ACT_IDX_TRN_QADR_0 + k])]
                    - act[o + ACT_IDX_KV]
                    * qvel[unsafe_offset=Int(act[o + ACT_IDX_TRN_DADR_0 + k])]
                )
        if act[o + ACT_IDX_FORCE_LIMITED] != 0:
            var lo = act[o + ACT_IDX_FORCE_MIN]
            var hi = act[o + ACT_IDX_FORCE_MAX]
            live[i] = force >= lo and force <= hi
            force = max(lo, min(hi, force))
        for k in range(n):
            tau[Int(act[o + ACT_IDX_TRN_DADR_0 + k])] += (
                gear * act[o + ACT_IDX_TRN_COEF_0 + k] * force
            )
    # `<joint actuatorfrcrange>` clamps what the actuators add up to on a dof
    var g = List[Scalar[DTYPE]](length=nv, fill=0)
    for i in range(nv):
        g[i] = g_tau[unsafe_offset=i]
    for j in range(sf.dims.get_njoint()):
        var o = j * JLIM_SIZE
        if sf.joint_limits.data[o + JLIM_IDX_ACTFRC_LIMITED] != 0:
            var d = Int(sf.joint_limits.data[o + JLIM_IDX_DOF_ADR])
            if (
                tau[d] < sf.joint_limits.data[o + JLIM_IDX_ACTFRC_MIN]
                or tau[d] > sf.joint_limits.data[o + JLIM_IDX_ACTFRC_MAX]
            ):
                g[d] = 0
    for i in range(nact):
        g_ctrl[unsafe_offset=i] = 0
        if not live[i]:
            continue
        var o = i * MODEL_ACTUATOR_SIZE
        var gear = act[o + ACT_IDX_GEAR]
        var n = Int(act[o + ACT_IDX_TRN_N])
        var gf = Scalar[DTYPE](0)
        for k in range(n):
            gf += (
                gear * act[o + ACT_IDX_TRN_COEF_0 + k]
                * g[Int(act[o + ACT_IDX_TRN_DADR_0 + k])]
            )
        var u = ctrl[unsafe_offset=i]
        if act[o + ACT_IDX_CTRL_LIMITED] == 0 or (
            u >= act[o + ACT_IDX_CTRL_MIN] and u <= act[o + ACT_IDX_CTRL_MAX]
        ):
            g_ctrl[unsafe_offset=i] = act[o + ACT_IDX_KP] * gf
        if Int(act[o + ACT_IDX_KIND]) != ACT_KIND_MOTOR:
            for k in range(n):
                var c = gear * act[o + ACT_IDX_TRN_COEF_0 + k] * gf
                var d = Int(act[o + ACT_IDX_TRN_DADR_0 + k])
                g_q[unsafe_offset=d] += act[o + ACT_IDX_BIAS1] * c
                g_v[unsafe_offset=d] -= act[o + ACT_IDX_KV] * c


def motors_refusal[
    DTYPE: DType, D: DimsLike
](sf: SpecFields[DTYPE, D]) -> String:
    """Why `motors_vjp_gpu` cannot take this model, or nothing."""
    var why = actuation_refusal(sf)
    if why.byte_length() > 0:
        return why
    for i in range(sf.dims.get_nact()):
        var o = i * MODEL_ACTUATOR_SIZE
        if Int(sf.actuators.data[o + ACT_IDX_KIND]) != ACT_KIND_MOTOR:
            return "an actuator that is not a motor, on the device"
        if sf.actuators.data[o + ACT_IDX_FORCE_LIMITED] != 0:
            return "a motor with a force range, on the device"
    for j in range(sf.dims.get_njoint()):
        if sf.joint_limits.data[j * JLIM_SIZE + JLIM_IDX_ACTFRC_LIMITED] != 0:
            return "a joint with an actuator force range, on the device"
    return ""


def _motors_vjp_kernel[
    DTYPE: DType, BATCH: Int, NV: Int, NACT: Int
](
    ctrl: Tile[DTYPE, BATCH, NACT],
    g_tau: Tile[DTYPE, BATCH, NV],
    g_ctrl: Tile[DTYPE, BATCH, NACT],
    acts: Tile[DTYPE, NACT * MODEL_ACTUATOR_SIZE],
):
    var w = Int(block_dim.x * block_idx.x + thread_idx.x)
    if w >= BATCH:
        return
    var act = acts.unsafe_ptr()
    var tau = g_tau.unsafe_ptr().unsafe_offset(w * NV)
    for i in range(NACT):
        var o = i * MODEL_ACTUATOR_SIZE
        var u = ctrl.unsafe_ptr()[unsafe_offset=w * NACT + i]
        if act[unsafe_offset=o + ACT_IDX_CTRL_LIMITED] != 0 and (
            u < act[unsafe_offset=o + ACT_IDX_CTRL_MIN]
            or u > act[unsafe_offset=o + ACT_IDX_CTRL_MAX]
        ):
            continue
        var gf = Scalar[DTYPE](0)
        for k in range(Int(act[unsafe_offset=o + ACT_IDX_TRN_N])):
            gf += act[unsafe_offset=o + ACT_IDX_TRN_COEF_0 + k] * tau[
                unsafe_offset=Int(act[unsafe_offset=o + ACT_IDX_TRN_DADR_0 + k])
            ]
        g_ctrl.unsafe_ptr()[unsafe_offset=w * NACT + i] += (
            act[unsafe_offset=o + ACT_IDX_KP]
            * act[unsafe_offset=o + ACT_IDX_GEAR] * gf
        )


def motors_vjp_gpu[
    DTYPE: DType, D: DimsLike, BATCH: Int, NACT: Int
](
    mut sf: SpecFields[DTYPE, D],
    ctrl: Tile[DTYPE, BATCH, NACT],
    g_tau: Tile[DTYPE, BATCH, D.NV],
    g_ctrl: Tile[DTYPE, BATCH, NACT],  # ADDED TO
    ctx: DeviceContext[],
) raises:
    """One step of every world. A motor's force reads no state, so the state's
    cotangents do not change."""
    var why = motors_refusal(sf)
    if why.byte_length() > 0:
        raise Error("motors_vjp_gpu: not differentiated yet: " + why)
    if sf.dims.get_nact() != NACT:
        raise Error("motors_vjp_gpu: NACT is not the model's")
    ctx.enqueue_function[_motors_vjp_kernel[DTYPE, BATCH, D.NV, NACT]](
        ctrl, g_tau, g_ctrl,
        sf.actuators.tt["gpu", NACT * MODEL_ACTUATOR_SIZE](),
        grid_dim=((BATCH + TPB - 1) // TPB,), block_dim=(TPB,),
    )


# ── one PD servo a hinge, batched ───────────────────────────────────────────
#
# `gains` is three tables of NU numbers: kp, kd, effort. Servo j drives dof
# `V0 + j` and reads `qpos[Q0 + j]`, in the order of the action. Not given, they
# are `nv - nu` and `nq - nu`: the hinges after a floating base, with nothing
# after them. A model with a free body after its robot gives them (7 and 6).
# `target` is a world's own.


def _pd_torques_k[
    DTYPE: DType, BATCH: Int, NQ: Int, NV: Int, NU: Int, Q0: Int, V0: Int
](
    gains: Ptr[DTYPE], target: Ptr[DTYPE], qpos: Ptr[DTYPE],
    qvel: Ptr[DTYPE], qfrc: Ptr[DTYPE],
):
    var w = Int(block_dim.x * block_idx.x + thread_idx.x)
    if w >= BATCH:
        return
    for i in range(V0):
        qfrc[unsafe_offset=w * NV + i] = 0
    for i in range(V0 + NU, NV):
        qfrc[unsafe_offset=w * NV + i] = 0
    for j in range(NU):
        qfrc[unsafe_offset=w * NV + V0 + j] = pd_torque(
            gains[unsafe_offset=j], gains[unsafe_offset=NU + j],
            gains[unsafe_offset=2 * NU + j], target[unsafe_offset=w * NU + j],
            qpos[unsafe_offset=w * NQ + Q0 + j],
            qvel[unsafe_offset=w * NV + V0 + j],
        )


def _pd_vjp_k[
    DTYPE: DType, BATCH: Int, NQ: Int, NV: Int, NU: Int, Q0: Int, V0: Int
](
    gains: Ptr[DTYPE], target: Ptr[DTYPE], qpos: Ptr[DTYPE],
    qvel: Ptr[DTYPE], g_tau: Ptr[DTYPE], g_target: Ptr[DTYPE],
    g_q: Ptr[DTYPE], g_v: Ptr[DTYPE],
):
    var w = Int(block_dim.x * block_idx.x + thread_idx.x)
    if w >= BATCH:
        return
    for j in range(NU):
        var i = w * NV + V0 + j
        var g = pd_vjp(
            gains[unsafe_offset=j], gains[unsafe_offset=NU + j],
            gains[unsafe_offset=2 * NU + j], target[unsafe_offset=w * NU + j],
            qpos[unsafe_offset=w * NQ + Q0 + j], qvel[unsafe_offset=i],
            g_tau[unsafe_offset=i],
        )
        g_target[unsafe_offset=w * NU + j] += g[0]
        g_q[unsafe_offset=i] += g[1]
        g_v[unsafe_offset=i] += g[2]


def pd_torques_gpu[
    DTYPE: DType, BATCH: Int, NQ: Int, NV: Int, NU: Int, Q0: Int = -1,
    V0: Int = -1,
](
    gains: Ptr[DTYPE], target: Ptr[DTYPE], qpos: Ptr[DTYPE],
    qvel: Ptr[DTYPE], qfrc: Ptr[DTYPE],  # written, all NV
    ctx: DeviceContext[],
) raises:
    comptime FQ = Q0 if Q0 >= 0 else NQ - NU
    comptime FV = V0 if V0 >= 0 else NV - NU
    comptime assert FQ + NU <= NQ and FV + NU <= NV, "the servos' joints"
    ctx.enqueue_function[_pd_torques_k[DTYPE, BATCH, NQ, NV, NU, FQ, FV]](
        gains, target, qpos, qvel, qfrc,
        grid_dim=((BATCH + TPB - 1) // TPB,), block_dim=(TPB,),
    )


def pd_vjp_gpu[
    DTYPE: DType, BATCH: Int, NQ: Int, NV: Int, NU: Int, Q0: Int = -1,
    V0: Int = -1,
](
    gains: Ptr[DTYPE], target: Ptr[DTYPE],
    qpos: Ptr[DTYPE], qvel: Ptr[DTYPE],  # what the torques were computed from
    g_tau: Ptr[DTYPE],
    g_target: Ptr[DTYPE], g_q: Ptr[DTYPE], g_v: Ptr[DTYPE],  # ADDED TO; by dof
    ctx: DeviceContext[],
) raises:
    comptime FQ = Q0 if Q0 >= 0 else NQ - NU
    comptime FV = V0 if V0 >= 0 else NV - NU
    comptime assert FQ + NU <= NQ and FV + NU <= NV, "the servos' joints"
    ctx.enqueue_function[_pd_vjp_k[DTYPE, BATCH, NQ, NV, NU, FQ, FV]](
        gains, target, qpos, qvel, g_tau, g_target, g_q, g_v,
        grid_dim=((BATCH + TPB - 1) // TPB,), block_dim=(TPB,),
    )
