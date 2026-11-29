"""The `discrete` integrator's effective metric (MuJoCo 4, `engine_metric.c`).

`<option integrator="discrete"/>` solves the constraints and the implicit
velocity update as one problem, in the metric

    Mtilde = M + h*D + h^2*K

where `D` and `K` are the derivatives of the passive and actuator forces with
respect to velocity and position, each clamped at zero so the metric stays
positive definite. Everything downstream of the mass matrix sees `Mtilde`:
the smooth acceleration, the solver's Hessian and cost, the constraint rows.
The smooth force gets the shift `-h*K*qvel` — the spring evaluated at the END
of the step, linearised — and the step is then `qvel += h*qacc`,
`qpos += h*qvel`, with no second implicit solve (`mj_discrete` is
`mj_advance`).

So this file holds the per-joint classes only, and `EulerIntegrator` hosts the
step: with `DISCRETE=True` it adds the diagonal below to `M` right after the
armature, adds the shift to the smooth force, and takes the explicit branch
of its finalize. Checked against MuJoCo 4.0.1 with numpy before any of this
was written: `(M + diag(h*D + h^2*K)) qacc = qfrc_passive - qfrc_bias -
h*K*qvel` reproduces its `qacc` to 1.1e-13 on a hinge-slide-ball-hinge chain.

WHAT IS HERE (`effDiagStiff`, `effDiagDamp`, the per-dof part of
`mj_effShift`):

    joint spring    efm_ck[i]   = h * max(0, stiffness)
    joint damper    efm_diag[i] = h * max(0, damping) + h * efm_ck[i]
    shift           efm_c[i]    = -efm_ck[i] * qvel[i]

A ball joint's spring is taken isotropic on its three dofs at the joint's
`stiffness` (MuJoCo's "small-angle isotropic treatment of the quaternion
spring"). A free joint's spring is refused by the parser (AUD-43) and
contributes nothing here either; its damping does.

    servo            + (h*max(0, kv) + h^2*max(0, kp)) * (gear*coef)^2
                     shift -h*max(0, kp)*(gear*coef)^2 * qvel[i]

The servo line is `mj_effActuation` for an actuator on ONE dof; the sums come
ready from `apply_actions_fields` (`Data.dof_efm_d/k`), which knows which
actuators are saturated this step.

WHAT IS NOT, and `discrete_refusal` says so at the first step instead of
stepping a different model: an actuator with gains on a transmission of
several dofs, the constraint rows' implicit spring-damper, tendons, fluid
drag. The polynomial springs and
dampers of MuJoCo 3.14 are not served by the loader at all.

The free body's gyroscopic derivative (`mj_discreteGyro`) is not a metric term:
`EulerIntegrator` re-solves a standalone free body's six rows after the global
solve, with the block routine implicitfast already had.
"""

from layout import TileTensor, TensorLayout

from ..joint_types import JNT_FREE, JNT_BALL
from ..fields import DimsLike, Model
from ..gpu.constants import (
    MODEL_JOINT_SIZE,
    MODEL_META_IDX_DENSITY,
    MODEL_META_IDX_VISCOSITY,
    JOINT_RANGE_UNLIMITED,
    JOINT_IDX_TYPE,
    JOINT_IDX_DOF_ADR,
    JOINT_IDX_RANGE_MAX,
    JOINT_IDX_DAMPING,
    JOINT_IDX_STIFFNESS,
    JOINT_IDX_FRICTIONLOSS,
)


def discrete_refusal[
    DTYPE: DType, D: DimsLike
](m: Model[DTYPE, D], dims: D) -> String:
    """"" when this build of `discrete` steps the model as MuJoCo does, else why not.

    ⚠ A REFUSAL, NOT A WARNING. Each item below is a term MuJoCo puts in the
    metric or takes implicitly under `discrete` and this engine does not yet:
    stepping such a model would integrate that force explicitly while the rest
    is implicit, which is a third integrator nobody asked for. Each landing
    step removes its line.
    """
    if (
        m.meta.data[MODEL_META_IDX_DENSITY] != Scalar[DTYPE](0)
        or m.meta.data[MODEL_META_IDX_VISCOSITY] != Scalar[DTYPE](0)
    ):
        return String(
            "discrete: the fluid drag's velocity derivative is not in the"
            " metric yet (`efm_fluid`)"
        )
    if dims.get_ntendon() > 0 or dims.get_nten() > 0:
        return String(
            "discrete: tendon springs and dampers are not in the metric yet"
        )
    if dims.get_nequality() > 0:
        return String(
            "discrete: equality rows are not taken implicitly yet"
        )
    for j in range(dims.get_njoint()):
        var o = j * MODEL_JOINT_SIZE
        if Float64(m.joints.data[o + JOINT_IDX_RANGE_MAX]) < JOINT_RANGE_UNLIMITED:
            return String(
                "discrete: joint limit rows are not taken implicitly yet"
            )
        if Float64(m.joints.data[o + JOINT_IDX_FRICTIONLOSS]) > 0.0:
            return String(
                "discrete: friction-loss rows are not taken implicitly yet"
            )
    return String("")


@always_inline
def metric_joint_kd[
    DTYPE: DType, L_JOINTS: TensorLayout
](
    joints: TileTensor[DTYPE, L_JOINTS, MutAnyOrigin], j: Int
) -> Tuple[Scalar[DTYPE], Scalar[DTYPE], Int, Int]:
    """`(K, D, dof_adr, ndof)` of joint `j`, each of K and D clamped at zero.

    ⚠ THE ONE PLACE THE RULE IS WRITTEN. The diagonal and the shift must use
    the same `K`: a metric with `h^2*K` and a shift without `h*K*qvel` is not
    an approximation of the implicit step, it is a different spring.

    `K` follows the spring `_fnet_passive_env` actually applies (`stiffness >
    0`, not on a free joint), because the metric is the derivative of THAT
    force. `D` is clamped where the passive force is not: a negative damping
    is applied as written and stays out of the metric (`effDiagDamp`'s
    `mju_max(0, ...)`).
    """
    var jnt_type = Int(rebind[Scalar[DTYPE]](joints[j, JOINT_IDX_TYPE]))
    var dof_adr = Int(rebind[Scalar[DTYPE]](joints[j, JOINT_IDX_DOF_ADR]))
    var stiff = rebind[Scalar[DTYPE]](joints[j, JOINT_IDX_STIFFNESS])
    var damp = rebind[Scalar[DTYPE]](joints[j, JOINT_IDX_DAMPING])
    var nd = 1
    if jnt_type == JNT_FREE:
        nd = 6
    elif jnt_type == JNT_BALL:
        nd = 3
    var k = Scalar[DTYPE](0)
    if stiff > Scalar[DTYPE](0) and jnt_type != JNT_FREE:
        k = stiff
    var b = Scalar[DTYPE](0)
    if damp > Scalar[DTYPE](0):
        b = damp
    return (k, b, dof_adr, nd)


@always_inline
def metric_diag_env[
    DTYPE: DType,
    D: DimsLike,
    L_JOINTS: TensorLayout,
    L_NV: TensorLayout,
    L_M: TensorLayout,
](
    env: Int,
    dt: Scalar[DTYPE],
    dims: D,
    joints: TileTensor[DTYPE, L_JOINTS, MutAnyOrigin],
    efm_d: TileTensor[DTYPE, L_NV, MutAnyOrigin],
    efm_k: TileTensor[DTYPE, L_NV, MutAnyOrigin],
    M: TileTensor[DTYPE, L_M, MutAnyOrigin],
):
    """`M[i, i] += h*D_i + h^2*K_i` — `efm_diag`, added where the armature is.

    Runs after the armature and before the factorisation, so the factor, the
    smooth acceleration and the solver all read the metric. `efm_d` / `efm_k`
    are this step's actuator sums (`Data.dof_efm_d/k`).
    """
    var nv = dims.get_nv()
    for i in range(nv):
        var a_add = (
            dt * rebind[Scalar[DTYPE]](efm_d[env, i])
            + dt * dt * rebind[Scalar[DTYPE]](efm_k[env, i])
        )
        if a_add != Scalar[DTYPE](0):
            var a_cur = rebind[Scalar[DTYPE]](M[env, i * nv + i])
            M[env, i * nv + i] = a_cur + a_add
    for j in range(dims.get_njoint()):
        var kd = metric_joint_kd[DTYPE](joints, j)
        var add = dt * kd[1] + dt * dt * kd[0]
        if add != Scalar[DTYPE](0):
            for d in range(kd[3]):
                var i = kd[2] + d
                var cur = rebind[Scalar[DTYPE]](M[env, i * nv + i])
                M[env, i * nv + i] = cur + add


@always_inline
def metric_shift_env[
    DTYPE: DType,
    D: DimsLike,
    L_NV: TensorLayout,
    L_JOINTS: TensorLayout,
](
    env: Int,
    dt: Scalar[DTYPE],
    dims: D,
    joints: TileTensor[DTYPE, L_JOINTS, MutAnyOrigin],
    efm_k: TileTensor[DTYPE, L_NV, MutAnyOrigin],
    qvel: TileTensor[DTYPE, L_NV, MutAnyOrigin],
    fnet: TileTensor[DTYPE, L_NV, MutAnyOrigin],
):
    """`fnet[i] -= h*K_i*qvel[i]` — `efm_c` and, for the servos, `efm_ca`.

    The actuator's shift is `-h*gp * actuator_velocity * moment`; on a
    one-dof transmission that is `-h * (gp*(gear*coef)^2) * qvel`, the same
    form as the joint spring's with `Data.dof_efm_k` as the stiffness.
    """
    for i in range(dims.get_nv()):
        var ak = rebind[Scalar[DTYPE]](efm_k[env, i])
        if ak != Scalar[DTYPE](0):
            var av = rebind[Scalar[DTYPE]](qvel[env, i])
            var acur = rebind[Scalar[DTYPE]](fnet[env, i])
            fnet[env, i] = acur - dt * ak * av
    for j in range(dims.get_njoint()):
        var kd = metric_joint_kd[DTYPE](joints, j)
        if kd[0] != Scalar[DTYPE](0):
            for d in range(kd[3]):
                var i = kd[2] + d
                var v = rebind[Scalar[DTYPE]](qvel[env, i])
                var cur = rebind[Scalar[DTYPE]](fnet[env, i])
                fnet[env, i] = cur - dt * kd[0] * v
