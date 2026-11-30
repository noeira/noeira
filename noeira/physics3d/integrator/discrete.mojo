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
ready in `Data.dof_efm_d/k` from `dynamics/efm_sum.mojo`, which reads the
per-actuator flag the actuation routines publish for a servo that is not
saturated this step.

THE CONSTRAINT ROWS are implicit too, and that half is not in this file: each
row's spring-damper is taken by backward Euler on the row
(`constraints/constraint_data.discrete_row` and `discrete_R`, called by the
row builders under `DISCRETE`), and its approximate diagonal follows the
metric through the two weight vectors `metric_diag_env` leaves
(`solver/newton_solve._newton_solve_env`). Newton, both cones; limits,
friction loss, contacts, connect / weld / joint equalities, and a tendon's
limit and equality rows so far. A tendon's spring and damper are rank-one
terms of the metric, taken as rows of the same solve
(`constraints/tendon_limit.build_tendon_metric_rows`, which says why they are
not added to `M`). Fixed and spatial tendons alike: MuJoCo's terms are on
`ten_J`, whatever built it.

A SERVO OVER SEVERAL DOFS (a transmission through a fixed tendon, a spatial
tendon or a site) is a rank-one term too and a row of the same solve
(`constraints/metric_rows.mojo`); for the last two the row's Jacobian is this
step's moment, rebuilt inside the solve.

WHAT IS NOT, and `discrete_refusal` says so at the first step instead of
stepping a different model: a spatial tendon, or a servo on a site, attached
to a STANDALONE FREE BODY (the free bodies' local solve below would have to
see their rows on its six dofs, and does not); noslip; fluid drag. The
polynomial springs and dampers of MuJoCo 3.14 are not served by the loader
at all.

ON THE DEVICE: the three kernels at the end of this file and the
per-environment Newton kernel (never the blocked one). The servo sums are
written by `dynamics/efm_sum.efm_sum_kernel`, which the batched environment
launches after its actuation kernel.

The free body's gyroscopic derivative (`mj_discreteGyro`) is not a metric term:
`free_body_gyro_env` re-solves a standalone free body's six rows after the
constraint stage, with the block routine implicitfast already had, for the
bodies no constraint row touches.
"""

from layout import TileTensor, TensorLayout
from max.gpu import thread_idx, block_idx, block_dim
from noeira.core.tiles import Tile

from ..joint_types import JNT_FREE, JNT_BALL
from ..fields import DimsLike, Dims, Model, SpecFields
from ..types import _max_one
from ..parser.flat_model import ACT_KIND_POSITION, ACT_KIND_VELOCITY
from .implicit import standalone_free_body, _free_body_block_env
from ..gpu.constants import (
    CONTACT_SIZE,
    METADATA_SIZE,
    META_IDX_NUM_CONTACTS,
    MODEL_BODY_SIZE,
    CONTACT_IDX_BODY_A,
    CONTACT_IDX_BODY_B,
    CONTACT_IDX_DIST,
    CONTACT_IDX_INCLUDEMARGIN,
    JOINT_IDX_BODY_ID,
    MODEL_ACTUATOR_SIZE,
    ACT_IDX_KIND,
    ACT_IDX_KV,
    ACT_IDX_BIAS1,
    ACT_IDX_TRN_N,
    ACT_IDX_SITE_ID,
    ACT_IDX_TENDON_ID,
    BODY_IDX_PARENT,
    GEOM_IDX_BODY,
    MODEL_GEOM_SIZE,
    MODEL_SITE_SIZE,
    SITE_IDX_BODY,
    TENDON_IDX_NUM_WRAPS,
    TENDON_IDX_WOBJ_0,
    TENDON_IDX_WTYPE_0,
    WRAP_SITE,
    ACT_EFM_N_SITE,
    ACT_EFM_IDX_DOF_0,
    MODEL_JOINT_SIZE,
    MODEL_META_IDX_DENSITY,
    MODEL_META_IDX_VISCOSITY,
    MODEL_META_IDX_NTENDON,
    MODEL_TENDON_SIZE,
    TENDON_IDX_KIND,
    TENDON_KIND_SPATIAL,
    MODEL_META_IDX_NEQUALITY,
    ACT_EFM_SIZE,
    ACT_EFM_IDX_N,
    MODEL_EQ_SIZE,
    MODEL_META_SIZE,
    EQ_IDX_TYPE,
    EQ_IDX_BODY_A,
    EQ_IDX_BODY_B,
    JOINT_RANGE_UNLIMITED,
    JOINT_IDX_TYPE,
    JOINT_IDX_DOF_ADR,
    JOINT_IDX_RANGE_MAX,
    JOINT_IDX_DAMPING,
    JOINT_IDX_STIFFNESS,
    JOINT_IDX_FRICTIONLOSS,
)


def _standalone_free_body_host[
    DTYPE: DType, D: DimsLike
](m: Model[DTYPE, D], dims: D, body: Int) -> Bool:
    """`mj_isFreeBody` for `body`, on the host lists: one joint, a free one,
    and no child body.

    The rule is `implicit.standalone_free_body`'s, which takes tile views; the
    refusals below hold an immutable `Model` and read its lists. Kept to the
    three lines of that rule so the two cannot drift far: a body this says
    yes to is one `free_body_gyro_env` overwrites the rows of.
    """
    if body <= 0:
        return False
    var njb = 0
    var free = False
    for j in range(dims.get_njoint()):
        var o = j * MODEL_JOINT_SIZE
        if Int(Float64(m.joints.data[o + JOINT_IDX_BODY_ID])) == body:
            njb += 1
            if Int(Float64(m.joints.data[o + JOINT_IDX_TYPE])) == JNT_FREE:
                free = True
    if njb != 1 or not free:
        return False
    for b in range(1, dims.get_nbody()):
        if (
            Int(Float64(m.bodies.data[b * MODEL_BODY_SIZE + BODY_IDX_PARENT]))
            == body
        ):
            return False
    return True


def discrete_refusal[
    DTYPE: DType, D: DimsLike
](
    m: Model[DTYPE, D], dims: D, with_solver: Bool, on_device: Bool = False
) -> String:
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
    # ⚠ THE LIVE COUNTS, NOT THE DIMENSIONS. `dims.get_ntendon()` /
    # `get_nequality()` are CAPACITIES: a comptime model pads them to at least
    # one row, so asking the dims refused the SO-ARM101 — which has neither a
    # tendon nor an equality — the first time an environment built it. The
    # row builders read these two meta slots for the same reason.
    var nten_live = Int(Float64(m.meta.data[MODEL_META_IDX_NTENDON]))
    if nten_live > 0 and not with_solver:
        return String(
            "discrete: tendon rows are taken implicitly by the Newton solver"
            " only; step with CONTACTS=True"
        )
    for t in range(nten_live):
        # ⚠ A SPATIAL TENDON ON A STANDALONE FREE BODY IS REFUSED. Its limit
        # and equality rows, and its spring as a row of the metric, would sit
        # on that body's six dofs, and MuJoCo then leaves the body out of
        # the free bodies' local gyroscopic solve (`mjd_freeGyroPossible`).
        # `free_body_gyro_env` does not look at tendons, so it would
        # overwrite those rows with an answer that ignores the tendon. A
        # free body WITH CHILDREN is not standalone and is fine.
        var to = t * MODEL_TENDON_SIZE
        if Int(Float64(m.tendons.data[to + TENDON_IDX_KIND])) != TENDON_KIND_SPATIAL:
            continue
        # ⚠⚠ ON THE DEVICE A SPATIAL TENDON IS REFUSED, BECAUSE ITS ROWS COME
        # OUT WRONG THERE. Measured on Metal, 30 Nov 2026, batched env against
        # the CPU env at the same float32 (which is 1e-7 from float64):
        #   a spatial tendon at its limit, straight or wrapped   0.03 to 0.2
        #   a servo on a tendon WRAPPED round a sphere           4e-4 to 3e-3
        #   the same servo on the tendon running straight        1e-9
        #   a FIXED tendon at its limit                          bit-equal
        #   a servo on a site, a spatial tendon's spring         1e-9
        # and under Euler the same spatial rows are right on the device. So
        # it is this kernel's `DISCRETE` instantiation and the spatial routing
        # inside it, not the arithmetic (one spelling, right on the CPU) — the
        # shape of Metal's miscompiled exits in a large inlined kernel. Not
        # root-caused. The way out is to take `spatial_tendon_length_jac` out
        # of the solve kernel (a table filled once per step by a small kernel
        # of its own, as the pose pass's kernel computes the same routing
        # correctly). No NVIDIA run: the refusal is for every device.
        if on_device:
            return String(
                "discrete: spatial tendon " + String(t) + " — a spatial"
                " tendon's rows are not served on the device under discrete"
                " (they come out wrong in the device's solve kernel; the CPU"
                " is right)"
            )
        var nwrap = Int(Float64(m.tendons.data[to + TENDON_IDX_NUM_WRAPS]))
        for k in range(nwrap):
            var obj = Int(Float64(m.tendons.data[to + TENDON_IDX_WOBJ_0 + k]))
            var wtype = Int(Float64(m.tendons.data[to + TENDON_IDX_WTYPE_0 + k]))
            var wbody = -1
            if wtype == WRAP_SITE:
                if obj >= 0 and obj < dims.get_nsite():
                    wbody = Int(
                        Float64(m.sites.data[obj * MODEL_SITE_SIZE + SITE_IDX_BODY])
                    )
            elif obj >= 0 and obj < dims.get_ngeom():
                wbody = Int(
                    Float64(m.geoms.data[obj * MODEL_GEOM_SIZE + GEOM_IDX_BODY])
                )
            if _standalone_free_body_host(m, dims, wbody):
                return String(
                    "discrete: spatial tendon " + String(t) + " is attached"
                    " to body " + String(wbody) + ", a standalone free body;"
                    " the free bodies' local solve does not see a tendon's"
                    " rows"
                )
    if (
        Int(Float64(m.meta.data[MODEL_META_IDX_NEQUALITY])) > 0
        and not with_solver
    ):
        return String(
            "discrete: equality rows are taken implicitly by the Newton"
            " solver only; step with CONTACTS=True"
        )
    # Servos over several dofs are rows of the Newton solve, budgeted at
    # `min(nact, 2*ntendon)` (`newton_solve`, `XA`): a model with more would
    # lose rows without a word, so it is refused here.
    var n_rec = 0
    for a in range(dims.get_nact()):
        var rec_n = Int(Float64(m.act_efm.data[a * ACT_EFM_SIZE + ACT_EFM_IDX_N]))
        if rec_n != 0:
            n_rec += 1
        if rec_n == ACT_EFM_N_SITE:
            # The same refusal as a spatial tendon's, for the same reason: a
            # servo's metric row on a standalone free body's six dofs.
            var sid = Int(
                Float64(m.act_efm.data[a * ACT_EFM_SIZE + ACT_EFM_IDX_DOF_0])
            )
            var sbody = -1
            if sid >= 0 and sid < dims.get_nsite():
                sbody = Int(
                    Float64(m.sites.data[sid * MODEL_SITE_SIZE + SITE_IDX_BODY])
                )
            if _standalone_free_body_host(m, dims, sbody):
                return String(
                    "discrete: actuator " + String(a) + " is a servo on a"
                    " site of body " + String(sbody) + ", a standalone free"
                    " body; the free bodies' local solve does not see a"
                    " servo's row"
                )
    if n_rec > 0 and not with_solver:
        return String(
            "discrete: a servo over several dofs is taken by the Newton"
            " solver only; step with CONTACTS=True"
        )
    var xa_budget = dims.get_nact()
    if xa_budget > 2 * dims.get_ntendon() + dims.get_nsite():
        xa_budget = 2 * dims.get_ntendon() + dims.get_nsite()
    if n_rec > xa_budget:
        return String(
            "discrete: " + String(n_rec) + " servos act on several dofs and"
            " the solver budgets " + String(xa_budget) + " rows for them"
            " (two per tendon and one per site)"
        )
    for j in range(dims.get_njoint()):
        var o = j * MODEL_JOINT_SIZE
        # ⚠ WITHOUT THE NEWTON SOLVER (`step[CONTACTS=False]`) the limit and
        # friction-loss rows would go to the legacy per-row passes, which
        # know nothing of the implicit row.
        if with_solver:
            continue
        if Float64(m.joints.data[o + JOINT_IDX_RANGE_MAX]) < JOINT_RANGE_UNLIMITED:
            return String(
                "discrete: joint limit rows are taken implicitly by the Newton"
                " solver only; step with CONTACTS=True"
            )
        if Float64(m.joints.data[o + JOINT_IDX_FRICTIONLOSS]) > 0.0:
            return String(
                "discrete: friction-loss rows are taken implicitly by the"
                " Newton solver only; step with CONTACTS=True"
            )
    return String("")


def discrete_actuator_refusal[
    DTYPE: DType, D: DimsLike
](sf: SpecFields[DTYPE, D]) -> String:
    """"" when every servo's term of the metric is built, else why not.

    A servo on one dof is on the diagonal; one over several dofs — a fixed
    tendon, a spatial tendon, a site — is a row of the Newton solve
    (`Model.act_efm`). What is left has gains and NO transmission this
    engine resolves (`body=`, a slider-crank), and neither.
    NOTHING AT THE STEP CATCHES THAT LAST CASE — the integrator sees `Model`
    and `Data`, not the actuators — so an owner asks here, once, at
    construction (`Phyics3dEnv`, `Phyics3dBatchedEnv`, the studio).
    """
    for i in range(sf.dims.get_nact()):
        var o = i * MODEL_ACTUATOR_SIZE
        var kind = Int(Float64(sf.actuators.data[o + ACT_IDX_KIND]))
        if kind != ACT_KIND_POSITION and kind != ACT_KIND_VELOCITY:
            continue
        if not (
            Float64(sf.actuators.data[o + ACT_IDX_KV]) > 0.0
            or Float64(sf.actuators.data[o + ACT_IDX_BIAS1]) < 0.0
        ):
            continue
        # One dof: on the metric's diagonal. Several (a fixed tendon): a row
        # of the Newton solve, from `Model.act_efm`. None resolved: the
        # transmission follows the pose, and nothing holds its moment.
        if Int(Float64(sf.actuators.data[o + ACT_IDX_TRN_N])) < 1:
            # A site, or a tendon that resolved no dof (a spatial one): the
            # model holds a pose record for it.
            if (
                Int(Float64(sf.actuators.data[o + ACT_IDX_SITE_ID])) >= 0
                or Int(Float64(sf.actuators.data[o + ACT_IDX_TENDON_ID])) >= 0
            ):
                continue
            return String(
                "discrete: actuator " + String(i) + " has gains and no"
                " transmission this engine resolves; its term of the metric"
                " is not built"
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
    L_WP: TensorLayout,
    L_LIVE: TensorLayout,
](
    env: Int,
    dt: Scalar[DTYPE],
    dims: D,
    joints: TileTensor[DTYPE, L_JOINTS, MutAnyOrigin],
    efm_d: TileTensor[DTYPE, L_NV, MutAnyOrigin],
    efm_k: TileTensor[DTYPE, L_NV, MutAnyOrigin],
    M: TileTensor[DTYPE, L_M, MutAnyOrigin],
    efm_wm: TileTensor[DTYPE, L_NV, MutAnyOrigin],
    efm_wp: TileTensor[DTYPE, L_WP, MutAnyOrigin],
    live: TileTensor[DTYPE, L_LIVE, MutAnyOrigin],
):
    """`M[i, i] += h*D_i + h^2*K_i` — `efm_diag`, added where the armature is.

    Runs after the armature and before the factorisation, so the factor, the
    smooth acceleration and the solver all read the metric. `efm_d` / `efm_k`
    are this step's actuator sums (`Data.dof_efm_d/k`).

    Also leaves, for the constraint rows' `diagA` (`mj_regularizeConstraint`):
    `efm_wp[i] = 1/M_ii` read BEFORE the additions and `efm_wm[i] = 1/(M_ii +
    efm_sdiag_i)` read after, each floored at mjMINVAL as MuJoCo's are.

    ⚠ AND A COPY OF `live` BEHIND `efm_wp`: `efm_wp[env, nv + a]` is
    `Data.actdamp_act[env, a]`, "this servo's force derivative is live this
    step". The Newton solve builds the rows of the servos over several dofs
    from it (`constraints/metric_rows.mojo`). It rides in this tensor because
    the Newton kernel binds 30 buffers and Metal's table holds 31: a tensor
    of its own would have taken the last slot.
    """
    var nv = dims.get_nv()
    for a in range(dims.get_nact()):
        efm_wp[env, nv + a] = rebind[Scalar[DTYPE]](live[env, a])
    comptime W_MIN = Scalar[DTYPE](1e-15)
    for i in range(nv):
        var m_plain = rebind[Scalar[DTYPE]](M[env, i * nv + i])
        efm_wp[env, i] = Scalar[DTYPE](1) / (
            m_plain if m_plain > W_MIN else W_MIN
        )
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
    for i in range(nv):
        var m_met = rebind[Scalar[DTYPE]](M[env, i * nv + i])
        efm_wm[env, i] = Scalar[DTYPE](1) / (
            m_met if m_met > W_MIN else W_MIN
        )


@always_inline
def free_body_gyro_env[
    DTYPE: DType,
    D: DimsLike,
    L_M: TensorLayout,
    L_NV: TensorLayout,
    L_JOINTS: TensorLayout,
    L_BODIES: TensorLayout,
    L_X3: TensorLayout,
    L_X4: TensorLayout,
    L_CONTACTS: TensorLayout,
    L_EQUALITY: TensorLayout,
](
    env: Int,
    dt: Scalar[DTYPE],
    dims: D,
    joints: TileTensor[DTYPE, L_JOINTS, MutAnyOrigin],
    bodies: TileTensor[DTYPE, L_BODIES, MutAnyOrigin],
    xpos: TileTensor[DTYPE, L_X3, MutAnyOrigin],
    xipos: TileTensor[DTYPE, L_X3, MutAnyOrigin],
    xquat: TileTensor[DTYPE, L_X4, MutAnyOrigin],
    qvel: TileTensor[DTYPE, L_NV, MutAnyOrigin],
    M: TileTensor[DTYPE, L_M, MutAnyOrigin],
    fnet: TileTensor[DTYPE, L_NV, MutAnyOrigin],
    qacc_ws: TileTensor[DTYPE, L_NV, MutAnyOrigin],
    qacc_constrained: TileTensor[DTYPE, L_NV, MutAnyOrigin],
    contacts: TileTensor[DTYPE, L_CONTACTS, MutAnyOrigin],
    ncon: Int,
    equality: TileTensor[DTYPE, L_EQUALITY, MutAnyOrigin],
    neq: Int,
):
    """`mj_discreteGyro`: the free bodies' six rows, after the constraint stage.

    The metric is symmetric; a free body's gyroscopic derivative is not.
    MuJoCo re-solves the six rows of every standalone free body against the
    local block `Mtilde + h*B` (`mjd_freeMhat` with `flg_discrete`) and
    overwrites them in `qacc` — AFTER the solve, and ONLY for a body no
    constraint row touches (`mjd_freeGyroPossible`), because the local solve
    knows nothing of a constraint force.

    The block is implicitfast's (`_free_body_block_env`) on `M`, which is the
    metric here, and on `fnet`, the smooth force with its shift. It writes its
    answer for every standalone free body into `qacc_ws` — still the smooth
    acceleration at this point, used as scratch — and the rows are copied into
    `qacc_constrained` for the bodies that qualify:

      * no contact row: no record in `contacts[0:ncon]` with `dist <
        includemargin` names the body;
      * no friction-loss row on the free joint;
      * no connect or weld names the body in `equality[0:neq]` (a record
        written on sites already holds the sites' bodies, see
        `EQ_IDX_OBJTYPE`).

    A free joint has no limit row and cannot be in a joint equality; tendon
    rows are refused upstream (`discrete_refusal`).
    """
    _free_body_block_env[DTYPE](
        env, dt, dims, joints, bodies, xpos, xipos, xquat, qvel, M, fnet,
        qacc_ws,
    )
    for j in range(dims.get_njoint()):
        if not standalone_free_body[DTYPE](dims, joints, bodies, j):
            continue
        if rebind[Scalar[DTYPE]](joints[j, JOINT_IDX_FRICTIONLOSS]) > Scalar[
            DTYPE
        ](0):
            continue
        var body = Int(rebind[Scalar[DTYPE]](joints[j, JOINT_IDX_BODY_ID]))
        var touched = False
        for c in range(ncon):
            var co = c * CONTACT_SIZE
            if (
                rebind[Scalar[DTYPE]](contacts[env, co + CONTACT_IDX_DIST])
                >= rebind[Scalar[DTYPE]](
                    contacts[env, co + CONTACT_IDX_INCLUDEMARGIN]
                )
            ):
                continue
            if (
                Int(rebind[Scalar[DTYPE]](contacts[env, co + CONTACT_IDX_BODY_A]))
                == body
                or Int(
                    rebind[Scalar[DTYPE]](contacts[env, co + CONTACT_IDX_BODY_B])
                )
                == body
            ):
                touched = True
                break
        for q in range(neq):
            # connect (0) and weld (1); a joint equality (2) names joints.
            if Int(rebind[Scalar[DTYPE]](equality[q, EQ_IDX_TYPE])) > 1:
                continue
            if (
                Int(rebind[Scalar[DTYPE]](equality[q, EQ_IDX_BODY_A])) == body
                or Int(rebind[Scalar[DTYPE]](equality[q, EQ_IDX_BODY_B]))
                == body
            ):
                touched = True
                break
        if touched:
            continue
        var adr = Int(rebind[Scalar[DTYPE]](joints[j, JOINT_IDX_DOF_ADR]))
        for r in range(6):
            qacc_constrained[env, adr + r] = rebind[Scalar[DTYPE]](
                qacc_ws[env, adr + r]
            )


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


# =============================================================================
# Device kernels — one thread per environment, the routines above unchanged
# =============================================================================


def metric_diag_kernel[
    DTYPE: DType, NV: Int, NJOINT: Int, NACT: Int, BATCH: Int
](
    dt: Scalar[DTYPE],
    joints: Tile[DTYPE, NJOINT, MODEL_JOINT_SIZE],
    efm_d: Tile[DTYPE, BATCH, NV],
    efm_k: Tile[DTYPE, BATCH, NV],
    M: Tile[DTYPE, BATCH, NV * NV],
    efm_wm: Tile[DTYPE, BATCH, NV],
    efm_wp: Tile[DTYPE, BATCH, NV + _max_one[NACT]()],
    live: Tile[DTYPE, BATCH, _max_one[NACT]()],
):
    var env = Int(block_dim.x * block_idx.x + thread_idx.x)
    if env >= BATCH:
        return
    metric_diag_env[DTYPE](
        env, dt, Dims[nv=NV, njoint=NJOINT, nact=NACT](), joints, efm_d,
        efm_k, M, efm_wm, efm_wp, live,
    )


def metric_shift_kernel[
    DTYPE: DType, NV: Int, NJOINT: Int, BATCH: Int
](
    dt: Scalar[DTYPE],
    joints: Tile[DTYPE, NJOINT, MODEL_JOINT_SIZE],
    efm_k: Tile[DTYPE, BATCH, NV],
    qvel: Tile[DTYPE, BATCH, NV],
    fnet: Tile[DTYPE, BATCH, NV],
):
    var env = Int(block_dim.x * block_idx.x + thread_idx.x)
    if env >= BATCH:
        return
    metric_shift_env[DTYPE](
        env, dt, Dims[nv=NV, njoint=NJOINT](), joints, efm_k, qvel, fnet
    )


def free_body_gyro_kernel[
    DTYPE: DType, NV: Int, NJOINT: Int, NBODY: Int, MAX_CONTACTS: Int,
    NEQUALITY: Int, BATCH: Int, CONTACTS: Bool,
](
    dt: Scalar[DTYPE],
    joints: Tile[DTYPE, NJOINT, MODEL_JOINT_SIZE],
    bodies: Tile[DTYPE, NBODY, MODEL_BODY_SIZE],
    xpos: Tile[DTYPE, BATCH, NBODY * 3],
    xipos: Tile[DTYPE, BATCH, NBODY * 3],
    xquat: Tile[DTYPE, BATCH, NBODY * 4],
    qvel: Tile[DTYPE, BATCH, NV],
    M: Tile[DTYPE, BATCH, NV * NV],
    fnet: Tile[DTYPE, BATCH, NV],
    qacc_ws: Tile[DTYPE, BATCH, NV],
    qacc_constrained: Tile[DTYPE, BATCH, NV],
    contacts: Tile[DTYPE, BATCH, MAX_CONTACTS * CONTACT_SIZE],
    smeta: Tile[DTYPE, BATCH, METADATA_SIZE],
    equality: Tile[DTYPE, NEQUALITY, MODEL_EQ_SIZE],
    mmeta: Tile[DTYPE, MODEL_META_SIZE],
):
    var env = Int(block_dim.x * block_idx.x + thread_idx.x)
    if env >= BATCH:
        return
    var ncon = 0
    comptime if CONTACTS:
        ncon = Int(rebind[Scalar[DTYPE]](smeta[env, META_IDX_NUM_CONTACTS]))
    # The LIVE count: the table's row count is a capacity (see
    # `discrete_refusal`).
    var neq = Int(rebind[Scalar[DTYPE]](mmeta[MODEL_META_IDX_NEQUALITY]))
    free_body_gyro_env[DTYPE](
        env, dt, Dims[nv=NV, njoint=NJOINT, nbody=NBODY](), joints, bodies,
        xpos, xipos, xquat, qvel, M, fnet, qacc_ws, qacc_constrained,
        contacts, ncon, equality, neq,
    )
