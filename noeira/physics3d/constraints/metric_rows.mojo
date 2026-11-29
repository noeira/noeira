"""`discrete`: a servo over several dofs, as a row of the effective metric.

MuJoCo 4 (`mj_effActuation`, engine_metric.c) gives an actuator with position
or velocity feedback a rank-one term of the metric and a shift of the smooth
force, per moment row:

    Mtilde += s * m'm        s = h^2*gp + h*gv
    c      -= h*gp * actuator_velocity * m'

unless the actuator is saturated this step (`mjd_actuatorDerivSkip`). Checked
with numpy on MuJoCo 4.0.1 before this was written: with a position servo and
a velocity servo on fixed tendons, the first clamped by its forcerange on 40
of 300 steps, `(M + diag + sum s m'm)^-1 (qfrc_smooth + shifts)` is its
`qacc_smooth` to 1.4e-15.

On ONE dof the term is a diagonal entry and the integrator adds it to `M`
(`Data.dof_efm_d/k`). Over several it couples dofs that are not ancestors of
each other, which this engine's factorisation of `M` cannot take; it enters
the Newton solve as one always-active quadratic row instead — the same
construction, for the same reason, as a tendon's spring
(`tendon_limit.build_tendon_metric_rows`, which carries the derivation):

    J = m,   D = s,   bias = h*gp * (m.qvel) / s

WHERE THE NUMBERS COME FROM. The moment row and the gains are model constants,
in `Model.act_efm` (`ACT_EFM_IDX_*`). Whether the servo is live this step is
`Data.actdamp_act`, which the actuation routines publish; the integrator
copies it behind the per-dof weights (`efm_wp[env, nv + a]`,
`discrete.metric_diag_env`) because the Newton kernel has no argument slot
left for a tensor of its own on Metal.

FIXED-TENDON TRANSMISSIONS are what produces such a record today (a joint
transmission is one dof; a site or a spatial tendon follows the pose, has no
record and is refused by `discrete_actuator_refusal`).
"""

from layout import TileTensor, TensorLayout
from ..fields.scratch import Scratch
from ..fields import DimsLike, may_exist
from ..gpu.constants import (
    MODEL_META_IDX_TIMESTEP,
    ACT_EFM_SIZE,
    ACT_EFM_IDX_N,
    ACT_EFM_IDX_GV,
    ACT_EFM_IDX_GP,
    ACT_EFM_IDX_DOF_0,
    ACT_EFM_IDX_MOM_0,
)
from .scalar_rows import SROW_EQ_BILATERAL


@always_inline
def _act_metric_term[
    DTYPE: DType,
    V_CAP: Int,
    D: DimsLike,
    L_QVEL: TensorLayout,
    L_ACTEFM: TensorLayout,
    L_EFMW: TensorLayout,
    L_MMETA: TensorLayout,
](
    env: Int,
    a: Int,
    dims: D,
    qvel: TileTensor[DTYPE, L_QVEL, MutAnyOrigin],
    act_efm: TileTensor[DTYPE, L_ACTEFM, MutAnyOrigin],
    efm_wp: TileTensor[DTYPE, L_EFMW, MutAnyOrigin],
    mmeta: TileTensor[DTYPE, L_MMETA, MutAnyOrigin],
    mut tJ: Scratch[Scalar[DTYPE], V_CAP],
) -> Tuple[Scalar[DTYPE], Scalar[DTYPE]]:
    """`(s, h*gp*actuator_velocity)` of actuator `a`, with `tJ` its moment row.

    `(0, 0)` — and `tJ` untouched — for an actuator with no record, or one
    that is not live this step. ⚠ THE ONE PLACE THE RULE IS WRITTEN: the row
    and the weights both come through here.
    """
    var none = (Scalar[DTYPE](0), Scalar[DTYPE](0))
    var nv = dims.get_nv()
    var o = a * ACT_EFM_SIZE
    var n = Int(rebind[Scalar[DTYPE]](act_efm[o + ACT_EFM_IDX_N]))
    if n < 1:
        return none
    if rebind[Scalar[DTYPE]](efm_wp[env, nv + a]) == Scalar[DTYPE](0):
        return none
    var gv = rebind[Scalar[DTYPE]](act_efm[o + ACT_EFM_IDX_GV])
    var gp = rebind[Scalar[DTYPE]](act_efm[o + ACT_EFM_IDX_GP])
    var h = rebind[Scalar[DTYPE]](mmeta[MODEL_META_IDX_TIMESTEP])
    var s = h * h * gp + h * gv
    if s <= Scalar[DTYPE](0):
        return none
    for i in range(nv):
        tJ[i] = Scalar[DTYPE](0)
    for k in range(n):
        var dof = Int(
            rebind[Scalar[DTYPE]](act_efm[o + ACT_EFM_IDX_DOF_0 + k])
        )
        if dof < 0 or dof >= nv:
            continue
        tJ[dof] = tJ[dof] + rebind[Scalar[DTYPE]](
            act_efm[o + ACT_EFM_IDX_MOM_0 + k]
        )
    var vel = Scalar[DTYPE](0)
    for i in range(nv):
        vel += tJ[i] * rebind[Scalar[DTYPE]](qvel[env, i])
    return (s, h * gp * vel)


def act_metric_weights[
    DTYPE: DType,
    V_CAP: Int,
    W_CAP: Int,
    D: DimsLike,
    L_QVEL: TensorLayout,
    L_ACTEFM: TensorLayout,
    L_EFMW: TensorLayout,
    L_MMETA: TensorLayout,
](
    env: Int,
    dims: D,
    qvel: TileTensor[DTYPE, L_QVEL, MutAnyOrigin],
    act_efm: TileTensor[DTYPE, L_ACTEFM, MutAnyOrigin],
    efm_wp: TileTensor[DTYPE, L_EFMW, MutAnyOrigin],
    mmeta: TileTensor[DTYPE, L_MMETA, MutAnyOrigin],
    mut wm: Scratch[Scalar[DTYPE], W_CAP],
):
    """`wm[i] = 1 / (1/wm[i] + sum_a s_a * m_ai^2)`: the servos' share of
    `efm_sdiag`, folded into the metric's per-dof weight."""
    var nv = dims.get_nv()
    var tJ = Scratch[Scalar[DTYPE], V_CAP](nv, fill=Scalar[DTYPE](0))
    for a in range(dims.get_nact()):
        var st = _act_metric_term[DTYPE, V_CAP](
            env, a, dims, qvel, act_efm, efm_wp, mmeta, tJ
        )
        if st[0] <= Scalar[DTYPE](0):
            continue
        for i in range(nv):
            if tJ[i] != Scalar[DTYPE](0):
                wm[i] = wm[i] / (
                    Scalar[DTYPE](1) + wm[i] * st[0] * tJ[i] * tJ[i]
                )


def build_act_metric_rows[
    DTYPE: DType,
    V_CAP: Int,
    E_CAP: Int,
    D: DimsLike,
    L_QVEL: TensorLayout,
    L_ACTEFM: TensorLayout,
    L_EFMW: TensorLayout,
    L_MMETA: TensorLayout,
](
    env: Int,
    dims: D,
    qvel: TileTensor[DTYPE, L_QVEL, MutAnyOrigin],
    act_efm: TileTensor[DTYPE, L_ACTEFM, MutAnyOrigin],
    efm_wp: TileTensor[DTYPE, L_EFMW, MutAnyOrigin],
    mmeta: TileTensor[DTYPE, L_MMETA, MutAnyOrigin],
    mut Je: Scratch[Scalar[DTYPE], E_CAP * V_CAP],
    mut De: Scratch[Scalar[DTYPE], E_CAP],
    mut bias_e: Scratch[Scalar[DTYPE], E_CAP],
    mut kind_e: Scratch[Int, E_CAP],
    max_rows: Int,
    mut num_edges: Int,
):
    """Append one always-active quadratic row per live servo with a record.

    ⚠ THE CALLER BUDGETS `min(nact, 2*ntendon)` ROWS FOR THESE (`XA` in
    `newton_solve._newton_solve_env`), and `discrete_refusal` refuses a model
    with more records than that, so the guard below does not drop a row in
    silence. Appended after every constraint row, outside the `diagA` pass.
    """
    var nv = dims.get_nv()
    var tJ = Scratch[Scalar[DTYPE], V_CAP](nv, fill=Scalar[DTYPE](0))
    for a in range(dims.get_nact()):
        var st = _act_metric_term[DTYPE, V_CAP](
            env, a, dims, qvel, act_efm, efm_wp, mmeta, tJ
        )
        if st[0] <= Scalar[DTYPE](0):
            continue
        if num_edges >= max_rows:
            break
        for i in range(nv):
            Je[num_edges * nv + i] = tJ[i]
        De[num_edges] = st[0]
        bias_e[num_edges] = st[1] / st[0]
        kind_e[num_edges] = SROW_EQ_BILATERAL
        num_edges += 1
