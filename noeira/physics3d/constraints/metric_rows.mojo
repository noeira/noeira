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

THREE KINDS OF RECORD (`ACT_EFM_IDX_N`). A servo on a FIXED tendon stores
its dofs and `gear * coef` per dof. A servo on a SPATIAL tendon or on a SITE
follows the pose: MuJoCo's term is the same one, on `actuator_moment` as
`mj_transmission` built it this step, so the record names the tendon or the
site and the moment is rebuilt here from the kinematics the solve already
holds (`spatial_tendon_length_jac`, `site_transmission_moment`). Checked with
numpy on MuJoCo 4.0.1 before this was written, with a position servo on a
spatial tendon (clamped on 89 of 400 steps), a velocity servo and a position
servo on sites: `(M + diag + sum s J'J + sum s m'm)^-1 (qfrc_smooth +
shifts)` is its `qacc_smooth` to 1.1e-15.

⚠ A POSITION SERVO ON A SITE HAS ITS `kp` IN THE METRIC, though a site
transmission's length is 0 by definition and the servo's force has no
position term at all: `gp = max(0, -biasprm[1])` whatever the transmission,
and the shift is `-h*gp * actuator_velocity * m'`. That is MuJoCo's rule
(`mjd_actuatorLenDeriv`), and the numpy check above has it on all 400 steps.

A joint transmission is one dof and never has a record.
"""

from layout import TileTensor, TensorLayout
from ..fields.scratch import Scratch
from ..fields import DimsLike, may_exist
from ..dynamics.tendon import spatial_tendon_length_jac
from ..dynamics.site_moment import site_transmission_moment
from ..gpu.constants import (
    MODEL_META_IDX_TIMESTEP,
    ACT_EFM_SIZE,
    ACT_EFM_IDX_N,
    ACT_EFM_N_TENDON,
    ACT_EFM_N_SITE,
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
    BATCH: Int,
    D: DimsLike,
    L_QVEL: TensorLayout,
    L_ACTEFM: TensorLayout,
    L_EFMW: TensorLayout,
    L_MMETA: TensorLayout,
    L_TENDONS: TensorLayout,
    L_SITES: TensorLayout,
    L_GEOMS: TensorLayout,
    L_BODIES: TensorLayout,
    L_JOINTS: TensorLayout,
    L_B3: TensorLayout,
    L_CDOF: TensorLayout,
    L_XQUAT: TensorLayout,
](
    env: Int,
    a: Int,
    dims: D,
    qvel: TileTensor[DTYPE, L_QVEL, MutAnyOrigin],
    act_efm: TileTensor[DTYPE, L_ACTEFM, MutAnyOrigin],
    efm_wp: TileTensor[DTYPE, L_EFMW, MutAnyOrigin],
    mmeta: TileTensor[DTYPE, L_MMETA, MutAnyOrigin],
    # The kinematics a pose record's moment is rebuilt from. A record on a
    # fixed tendon reads none of them.
    tendons: TileTensor[DTYPE, L_TENDONS, MutAnyOrigin],
    sites: TileTensor[DTYPE, L_SITES, MutAnyOrigin],
    geoms: TileTensor[DTYPE, L_GEOMS, MutAnyOrigin],
    bodies: TileTensor[DTYPE, L_BODIES, MutAnyOrigin],
    joints: TileTensor[DTYPE, L_JOINTS, MutAnyOrigin],
    subtree_com: TileTensor[DTYPE, L_B3, MutAnyOrigin],
    cdof: TileTensor[DTYPE, L_CDOF, MutAnyOrigin],
    xpos: TileTensor[DTYPE, L_B3, MutAnyOrigin],
    xquat: TileTensor[DTYPE, L_XQUAT, MutAnyOrigin],
    mut tJ: Scratch[Scalar[DTYPE], V_CAP],
    mut tW: Scratch[Scalar[DTYPE], V_CAP],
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
    if n == 0:
        return none
    if rebind[Scalar[DTYPE]](efm_wp[env, nv + a]) == Scalar[DTYPE](0):
        return none
    var gv = rebind[Scalar[DTYPE]](act_efm[o + ACT_EFM_IDX_GV])
    var gp = rebind[Scalar[DTYPE]](act_efm[o + ACT_EFM_IDX_GP])
    var h = rebind[Scalar[DTYPE]](mmeta[MODEL_META_IDX_TIMESTEP])
    var s = h * h * gp + h * gv
    if s <= Scalar[DTYPE](0):
        return none
    if n == ACT_EFM_N_TENDON:
        # `actuator_moment = gear * ten_J`, at this pose.
        var tid = Int(rebind[Scalar[DTYPE]](act_efm[o + ACT_EFM_IDX_DOF_0]))
        if tid < 0 or tid >= dims.get_ntendon():
            return none
        _ = spatial_tendon_length_jac[DTYPE, V_CAP, BATCH](
            env, tid, dims, tendons, sites, geoms, bodies, joints, mmeta,
            subtree_com, cdof, xpos, xquat, tJ,
        )
        var gear = rebind[Scalar[DTYPE]](act_efm[o + ACT_EFM_IDX_MOM_0])
        for i in range(nv):
            tJ[i] = tJ[i] * gear
    elif n == ACT_EFM_N_SITE:
        var sid = Int(rebind[Scalar[DTYPE]](act_efm[o + ACT_EFM_IDX_DOF_0]))
        if sid < 0 or sid >= dims.get_nsite():
            return none
        site_transmission_moment[DTYPE, V_CAP, BATCH](
            env, sid, dims,
            rebind[Scalar[DTYPE]](act_efm[o + ACT_EFM_IDX_MOM_0 + 0]),
            rebind[Scalar[DTYPE]](act_efm[o + ACT_EFM_IDX_MOM_0 + 1]),
            rebind[Scalar[DTYPE]](act_efm[o + ACT_EFM_IDX_MOM_0 + 2]),
            rebind[Scalar[DTYPE]](act_efm[o + ACT_EFM_IDX_MOM_0 + 3]),
            rebind[Scalar[DTYPE]](act_efm[o + ACT_EFM_IDX_MOM_0 + 4]),
            rebind[Scalar[DTYPE]](act_efm[o + ACT_EFM_IDX_MOM_0 + 5]),
            sites, bodies, joints, mmeta, subtree_com, cdof, xpos, xquat,
            tJ, tW, nv,
        )
    elif n < 0:
        return none
    else:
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
    BATCH: Int,
    D: DimsLike,
    L_QVEL: TensorLayout,
    L_ACTEFM: TensorLayout,
    L_EFMW: TensorLayout,
    L_MMETA: TensorLayout,
    L_TENDONS: TensorLayout,
    L_SITES: TensorLayout,
    L_GEOMS: TensorLayout,
    L_BODIES: TensorLayout,
    L_JOINTS: TensorLayout,
    L_B3: TensorLayout,
    L_CDOF: TensorLayout,
    L_XQUAT: TensorLayout,
](
    env: Int,
    dims: D,
    qvel: TileTensor[DTYPE, L_QVEL, MutAnyOrigin],
    act_efm: TileTensor[DTYPE, L_ACTEFM, MutAnyOrigin],
    efm_wp: TileTensor[DTYPE, L_EFMW, MutAnyOrigin],
    mmeta: TileTensor[DTYPE, L_MMETA, MutAnyOrigin],
    tendons: TileTensor[DTYPE, L_TENDONS, MutAnyOrigin],
    sites: TileTensor[DTYPE, L_SITES, MutAnyOrigin],
    geoms: TileTensor[DTYPE, L_GEOMS, MutAnyOrigin],
    bodies: TileTensor[DTYPE, L_BODIES, MutAnyOrigin],
    joints: TileTensor[DTYPE, L_JOINTS, MutAnyOrigin],
    subtree_com: TileTensor[DTYPE, L_B3, MutAnyOrigin],
    cdof: TileTensor[DTYPE, L_CDOF, MutAnyOrigin],
    xpos: TileTensor[DTYPE, L_B3, MutAnyOrigin],
    xquat: TileTensor[DTYPE, L_XQUAT, MutAnyOrigin],
    mut wm: Scratch[Scalar[DTYPE], W_CAP],
):
    """`wm[i] = 1 / (1/wm[i] + sum_a s_a * m_ai^2)`: the servos' share of
    `efm_sdiag`, folded into the metric's per-dof weight."""
    var nv = dims.get_nv()
    var tJ = Scratch[Scalar[DTYPE], V_CAP](nv, fill=Scalar[DTYPE](0))
    var tW = Scratch[Scalar[DTYPE], V_CAP](nv, fill=Scalar[DTYPE](0))
    for a in range(dims.get_nact()):
        var st = _act_metric_term[DTYPE, V_CAP, BATCH](
            env, a, dims, qvel, act_efm, efm_wp, mmeta,
            tendons, sites, geoms, bodies, joints, subtree_com, cdof, xpos,
            xquat, tJ, tW,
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
    BATCH: Int,
    D: DimsLike,
    L_QVEL: TensorLayout,
    L_ACTEFM: TensorLayout,
    L_EFMW: TensorLayout,
    L_MMETA: TensorLayout,
    L_TENDONS: TensorLayout,
    L_SITES: TensorLayout,
    L_GEOMS: TensorLayout,
    L_BODIES: TensorLayout,
    L_JOINTS: TensorLayout,
    L_B3: TensorLayout,
    L_CDOF: TensorLayout,
    L_XQUAT: TensorLayout,
](
    env: Int,
    dims: D,
    qvel: TileTensor[DTYPE, L_QVEL, MutAnyOrigin],
    act_efm: TileTensor[DTYPE, L_ACTEFM, MutAnyOrigin],
    efm_wp: TileTensor[DTYPE, L_EFMW, MutAnyOrigin],
    mmeta: TileTensor[DTYPE, L_MMETA, MutAnyOrigin],
    tendons: TileTensor[DTYPE, L_TENDONS, MutAnyOrigin],
    sites: TileTensor[DTYPE, L_SITES, MutAnyOrigin],
    geoms: TileTensor[DTYPE, L_GEOMS, MutAnyOrigin],
    bodies: TileTensor[DTYPE, L_BODIES, MutAnyOrigin],
    joints: TileTensor[DTYPE, L_JOINTS, MutAnyOrigin],
    subtree_com: TileTensor[DTYPE, L_B3, MutAnyOrigin],
    cdof: TileTensor[DTYPE, L_CDOF, MutAnyOrigin],
    xpos: TileTensor[DTYPE, L_B3, MutAnyOrigin],
    xquat: TileTensor[DTYPE, L_XQUAT, MutAnyOrigin],
    mut Je: Scratch[Scalar[DTYPE], E_CAP * V_CAP],
    mut De: Scratch[Scalar[DTYPE], E_CAP],
    mut bias_e: Scratch[Scalar[DTYPE], E_CAP],
    mut kind_e: Scratch[Int, E_CAP],
    max_rows: Int,
    mut num_edges: Int,
):
    """Append one always-active quadratic row per live servo with a record.

    ⚠ THE CALLER BUDGETS `min(nact, 2*ntendon + nsite)` ROWS FOR THESE (`XA`
    in `newton_solve._newton_solve_env`), and `discrete_refusal` refuses a
    model with more records than that, so the guard below does not drop a row
    in silence. Appended after every constraint row, outside the `diagA` pass.
    """
    var nv = dims.get_nv()
    var tJ = Scratch[Scalar[DTYPE], V_CAP](nv, fill=Scalar[DTYPE](0))
    var tW = Scratch[Scalar[DTYPE], V_CAP](nv, fill=Scalar[DTYPE](0))
    for a in range(dims.get_nact()):
        var st = _act_metric_term[DTYPE, V_CAP, BATCH](
            env, a, dims, qvel, act_efm, efm_wp, mmeta,
            tendons, sites, geoms, bodies, joints, subtree_com, cdof, xpos,
            xquat, tJ, tW,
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
