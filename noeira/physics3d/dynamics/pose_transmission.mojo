"""Actuator forces whose transmission depends on the POSE, not just `qpos`.

`apply_actions_fields` walks a transmission stored as `(qadr, dadr, coef)`
triples: an actuator's length is `gear * sum_k coef_k * qpos[qadr_k]` and its
moment is `gear * coef_k` on dof `dadr_k`. That covers a `joint=` transmission
(one triple, coef 1) and a `tendon=` transmission naming a **FIXED** tendon
(one triple per (joint, coef) pair). Both are functions of `qpos` alone, which
is why they can be evaluated before forward kinematics has run.

A **SPATIAL** tendon is not. Its length is the length of a polyline through
sites — possibly wrapping geoms — and its moment arm is
`d(length)/dq`, a dense `nv` vector that changes with the pose. MuJoCo gets
both from `mj_tendon`, which runs inside `mj_fwdPosition`, and reads them back
in `mj_fwdActuation` as `ten_length[id]` and `ten_moment[id]`.

WHAT THIS FILE IS FOR. `_fill_actuator_transmission` resolves a `tendon=`
actuator by copying the tendon's `(joint, coef)` list — the FIXED
representation. A spatial tendon has no such list, so the actuator came out
with `trn_n = 0`: it kept its slot in `nact`, consumed its control, and
applied **zero force**. `tetheria_aero_hand_open` drives six of its seven
actuators that way (`<position tendon="if_tendon0" kp="10000"/>` and five
more), so the hand had no tendons pulling it at all — it was the worst scene
in the Menagerie sweep at 2.590e-01.

The same is true of a spatial tendon SPRING (`<spatial stiffness=...>`), whose
deadband force needs the same length and the same moment arm.
`tetheria`'s eight springs are at their rest length at `qpos0` — which is why
the step-1 sweep saw only the actuators — and stretch as soon as it moves.

⚠⚠ THE CALLER'S OBLIGATION IS FRESH KINEMATICS, AND THAT IS WHY THIS IS A
SEPARATE FUNCTION. `apply_actions_fields` runs BEFORE the integrator's
`forward_kinematics`, so `d.xpos` / `d.xquat` / `d.subtree_com` describe the
pose one substep back and `sc.cdof` has not been rebuilt at all. For a joint
transmission that does not matter — it reads `qpos` directly. For this one it
is the difference between a moment arm and a stale moment arm, so this
function refreshes FK, the subtree CoM and `cdof` itself before reading them.
Running them again costs three passes on the models that need it and nothing
on the models that do not (the scan below exits before any of it).

⚠ IT ACCUMULATES, AND IT MUST RUN AFTER `apply_actions_fields`. That function
ZEROES `d.qfrc` and `d.dof_actdamp` before its own loop; this one adds to
both.

⚠ ONE ORDERING DIFFERENCE, DELIBERATELY LEFT. `apply_actions_fields` applies
MuJoCo's per-joint `jnt_actfrcrange` clamp at the end of its actuator loop,
i.e. BEFORE these forces are added. MuJoCo clamps the total once. The two
disagree only for a joint that is BOTH `actfrclimited` AND driven by a
pose transmission, where our answer is `clamp(a) + b` against MuJoCo's
`clamp(a + b)`. No model in this tree is: `jnt_actfrclimited` is 0 on all
three models with a pose transmission (tetheria, skydio_x2,
bitcraze_crazyflie_2). Re-clamping here would be wrong in the other
direction — it would clamp the tendon SPRING, which is `qfrc_passive` and
which MuJoCo never clamps.

⚠⚠ ONE PER CONTROL SUBSTEP, WHICH IS EXACT UNDER EULER AND NOT UNDER RK4.
The caller computes these forces once and then integrates; `mj_Euler`
evaluates the derivative once too, so the two agree exactly. `mj_RungeKutta`
evaluates it FOUR TIMES, at four different poses, and recomputes the
transmission at each — while ours stays frozen at the stage-0 moment. The
error is the rotation of the site (or the stretch of the tendon) across one
step, so it is small but real:

    bitcraze_crazyflie_2, one step from qpos0, worst |d(qpos)| vs MuJoCo
        with the integrator the file asks for      3.314e-13

⚠⚠ AND THAT NUMBER USED TO READ 9.200e-06, WHICH WAS A DIFFERENT DEFECT
ENTIRELY. This header claimed crazyflie's whole board residual for the frozen
transmission. It was not: `studio/stepping.mojo` selected between Euler and
implicitfast with a BOOLEAN, so `<option integrator="RK4">` fell out of the
`else` and the scene was driven with EULER — worth 9.200e-06 on its own, four
orders above anything this file does. The tell was in the numbers all along:
ours was EXACTLY 2x the reference in every dof, which is `a*dt^2` against
`a*dt^2/2`, an integrator ratio and not a moment-arm drift. Stepping RK4 (and
nothing else) takes the scene to the 3.314e-13 above.

What is left there IS this file: at 3.314e-13 the z and quaternion dofs are
bit-identical to MuJoCo and only x/y differ, ours coming out ~1.5e6 times too
SMALL — exactly what a thrust frozen along the stage-0 site axis does, since
a body that never tilts acquires no horizontal component. A pose-INDEPENDENT
transmission does not care: a `<motor joint=>` has the same force at all four
stages. Fixing it still means evaluating actuation inside the RK4 stage loop,
i.e. giving the integrator `sf` and the controls — the refactor this file was
written to avoid, now correctly priced at 3.3e-13 rather than 9.2e-06.

⚠ THE DEVICE LEG IS `apply_pose_transmission_gpu`, AT THE END OF THIS FILE
(29 Nov 2026). `apply_actions_kernel_gpu` keeps its `(qadr, dadr, coef)` walk
and skips these actuators (`trn_n == 0`); the batched env launches the device
pass after it, every substep, for a model that declares
`pose_transmissions=True` (`ModelDefFromXML`). A model that has such a
transmission and does not declare it is refused at build, by name. What the
device leg does NOT serve is `<adhesion body=>`, whose moment is built from
the contact set at this pose; that one is still refused.

`site=` and `body=` transmissions (`mjTRN_SITE`, `mjTRN_BODY`) are in the
loops below too — both Menagerie quadrotors drive every rotor through
`<motor site="thrust1" gear="0 0 1 0 0 -.0201"/>`.
"""

from layout import TileTensor, TensorLayout
from max.gpu import thread_idx, block_idx, block_dim
from max.gpu.host import DeviceContext
from noeira.core.tiles import Tile

from ..fields import (
    Data, Model, Dims, DimsLike, DynamicsScratch, SpecFields,
    Scratch, cap, DYN1, DYN2, rl1, rl2,
)
from ..kinematics.forward_kinematics import forward_kinematics
from ..dynamics.subtree_com import compute_subtree_com
from ..dynamics.cdof import compute_cdof
from ..dynamics.activation import next_activation
from ..dynamics.tendon import spatial_tendon_length_jac, _site_world
from ..dynamics.jac_point import jac_point
from ..dynamics.jac_contact_row import _contact_jacobian_row
from ..constraints.contact_solve import _angular_jacobian_row
from ..dynamics.actuation import actuator_scalar_force
from ..kinematics.quat_math import gpu_quat_rotate
from ..collision.broadphase_sap import detect_contacts_auto
from ..parser.flat_model import (
    ACT_KIND_POSITION, ACT_KIND_VELOCITY, ACT_KIND_ADHESION,
)
from ..gpu.constants import (
    ACTTEN_IDX_SPRING_HI,
    ACTTEN_IDX_DAMPING,
    ACTTEN_IDX_SPRING_LO,
    ACTTEN_IDX_STIFFNESS,
    ACT_IDX_ACT_ADR,
    ACT_IDX_CTRL_LIMITED,
    ACT_IDX_CTRL_MAX,
    ACT_IDX_CTRL_MIN,
    ACT_IDX_DYN_TAU,
    ACT_IDX_DYN_TYPE,
    ACT_IDX_ACT_LIMITED,
    ACT_IDX_ACT_MIN,
    ACT_IDX_ACT_MAX,
    ACT_IDX_FORCE_LIMITED,
    ACT_IDX_FORCE_MAX,
    ACT_IDX_FORCE_MIN,
    ACT_IDX_GEAR,
    ACT_IDX_KIND,
    ACT_IDX_KP,
    ACT_IDX_KV,
    ACT_IDX_BIAS0,
    ACT_IDX_BIAS1,
    ACT_IDX_TENDON_ID,
    ACT_IDX_SITE_ID,
    ACT_IDX_BODY_ID,
    CONTACT_SIZE,
    CONTACT_IDX_BODY_A,
    CONTACT_IDX_BODY_B,
    CONTACT_IDX_POS_X,
    CONTACT_IDX_POS_Y,
    CONTACT_IDX_POS_Z,
    CONTACT_IDX_NX,
    CONTACT_IDX_NY,
    CONTACT_IDX_NZ,
    METADATA_SIZE,
    META_IDX_NUM_CONTACTS,
    ACT_IDX_GEAR_1,
    ACT_IDX_GEAR_2,
    ACT_IDX_GEAR_3,
    ACT_IDX_GEAR_4,
    ACT_IDX_GEAR_5,
    SITE_IDX_BODY,
    SITE_IDX_POS_X,
    SITE_IDX_POS_Y,
    SITE_IDX_POS_Z,
    SITE_IDX_QUAT_X,
    SITE_IDX_QUAT_Y,
    SITE_IDX_QUAT_Z,
    SITE_IDX_QUAT_W,
    ACT_IDX_TRN_N,
    MODEL_ACTUATOR_SIZE,
    MODEL_ACT_TENDON_SIZE,
    MODEL_BODY_SIZE,
    MODEL_GEOM_SIZE,
    MODEL_JOINT_SIZE,
    MODEL_META_SIZE,
    MODEL_SITE_SIZE,
    MODEL_TENDON_SIZE,
    MODEL_META_IDX_NTENDON,
    TENDON_IDX_KIND,
    TENDON_KIND_SPATIAL,
)


@always_inline
def _is_spatial[
    DTYPE: DType, D2: DimsLike
](m: Model[DTYPE, D2], t: Int) -> Bool:
    return (
        Int(Float64(m.tendons.data[t * MODEL_TENDON_SIZE + TENDON_IDX_KIND]))
        == TENDON_KIND_SPATIAL
    )


@always_inline
def site_transmission_moment[
    DTYPE: DType,
    V_CAP: Int,
    BATCH: Int,
    D: DimsLike,
    L_SITES: TensorLayout,
    L_BODIES: TensorLayout,
    L_JOINTS: TensorLayout,
    L_MMETA: TensorLayout,
    L_B3: TensorLayout,
    L_CDOF: TensorLayout,
    L_XQUAT: TensorLayout,
](
    env: Int,
    sid: Int,
    dims: D,
    g0: Scalar[DTYPE],
    g1: Scalar[DTYPE],
    g2: Scalar[DTYPE],
    g3: Scalar[DTYPE],
    g4: Scalar[DTYPE],
    g5: Scalar[DTYPE],
    sites: TileTensor[DTYPE, L_SITES, MutAnyOrigin],
    bodies: TileTensor[DTYPE, L_BODIES, MutAnyOrigin],
    joints: TileTensor[DTYPE, L_JOINTS, MutAnyOrigin],
    mmeta: TileTensor[DTYPE, L_MMETA, MutAnyOrigin],
    subtree_com: TileTensor[DTYPE, L_B3, MutAnyOrigin],
    cdof: TileTensor[DTYPE, L_CDOF, MutAnyOrigin],
    xpos: TileTensor[DTYPE, L_B3, MutAnyOrigin],
    xquat: TileTensor[DTYPE, L_XQUAT, MutAnyOrigin],
    mut tJ: Scratch[Scalar[DTYPE], V_CAP],
    mut tW: Scratch[Scalar[DTYPE], V_CAP],
    nv: Int,
):
    """`mjTRN_SITE`'s moment, `jacp^T w + jacr^T w2`, into `tJ`.

    `w` is the gear's force half and `w2` its torque half, both turned into
    the world by the site's frame (`R_body · R_site`). ONE SPELLING FOR BOTH
    TARGETS: the CPU loop and the device kernel below call this.

    ⚠ TWO PROJECTED ROWS, NOT THE 3-BY-nv JACOBIANS. `jac_point` would give
    `jacp` and `jacr` whole, six `nv` vectors of per-thread storage on the
    device to contract them once. `_contact_jacobian_row` is the same
    `cdof_lin + cdof_ang x offset` already dotted with a direction, and
    `_angular_jacobian_row` the same for `cdof_ang`; with the second body
    the world (0) each is `J^T dir` for the site's body alone. Both already
    run inside the device solvers. `tW` is scratch for the second row.

    The site's world pose is composed from `xpos` / `xquat` and the site's
    local record, not read from `site_xpos` — see `tendon._site_world`.
    """
    var s_body = Int(rebind[Scalar[DTYPE]](sites[sid, SITE_IDX_BODY]))
    var sp = _site_world[DTYPE, BATCH](
        env, sid, s_body, dims, sites, xpos, xquat
    )
    var sqx = rebind[Scalar[DTYPE]](sites[sid, SITE_IDX_QUAT_X])
    var sqy = rebind[Scalar[DTYPE]](sites[sid, SITE_IDX_QUAT_Y])
    var sqz = rebind[Scalar[DTYPE]](sites[sid, SITE_IDX_QUAT_Z])
    var sqw = rebind[Scalar[DTYPE]](sites[sid, SITE_IDX_QUAT_W])
    # ⚠ `xquat` IS STORED (x, y, z, w) — w LAST — while a free joint's
    # `qpos` stores it w FIRST.
    var bqx = rebind[Scalar[DTYPE]](xquat[env, s_body * 4 + 0])
    var bqy = rebind[Scalar[DTYPE]](xquat[env, s_body * 4 + 1])
    var bqz = rebind[Scalar[DTYPE]](xquat[env, s_body * 4 + 2])
    var bqw = rebind[Scalar[DTYPE]](xquat[env, s_body * 4 + 3])

    # gear -> a world-frame wrench. `R_body · (R_site · gear)`.
    var wl = gpu_quat_rotate[DTYPE](sqx, sqy, sqz, sqw, g0, g1, g2)
    var w = gpu_quat_rotate[DTYPE](bqx, bqy, bqz, bqw, wl[0], wl[1], wl[2])
    var w2l = gpu_quat_rotate[DTYPE](sqx, sqy, sqz, sqw, g3, g4, g5)
    var w2 = gpu_quat_rotate[DTYPE](
        bqx, bqy, bqz, bqw, w2l[0], w2l[1], w2l[2]
    )

    _contact_jacobian_row[DTYPE, V_CAP](
        env, subtree_com, joints, bodies, mmeta, cdof,
        s_body, 0, sp[0], sp[1], sp[2], w[0], w[1], w[2], tJ, nv,
    )
    _angular_jacobian_row[DTYPE, V_CAP](
        env, joints, bodies, mmeta, cdof,
        s_body, 0, w2[0], w2[1], w2[2], tW, nv,
    )
    for a in range(nv):
        tJ[a] = tJ[a] + tW[a]


def model_has_adhesion[
    DTYPE: DType, D: DimsLike
](sf: SpecFields[DTYPE, D]) -> Bool:
    """True when some actuator is an `<adhesion>` — the ONLY reason to pay
    for a second contact-detection pass in this function.

    ⚠ ONE MODEL IN 131 HAS ONE. flybody has eight pads; nothing else in the
    tree declares `<adhesion>` at all, and nothing else declares `<geom gap>`
    either (they are the same eight geoms). Gating on this keeps the extra
    broadphase off every other model.
    """
    for i in range(sf.dims.get_nact()):
        var o = i * MODEL_ACTUATOR_SIZE
        if Int(sf.actuators.data[o + ACT_IDX_KIND]) == ACT_KIND_ADHESION:
            return True
    return False


def model_has_pose_transmission[
    DTYPE: DType, D: DimsLike, D2: DimsLike
](sf: SpecFields[DTYPE, D], m: Model[DTYPE, D2]) -> Bool:
    """True when some actuator or tendon spring needs the pose to be read.

    ⚠ A SCAN, NOT A STORED FLAG. It walks `nact + ntendon` records, which is
    tens of entries on the largest model here, and it is what lets the
    refresh below be skipped entirely on the 82 Menagerie scenes that have
    no spatial tendon. A flag in `Model.meta` would have to be written by
    two parsers and kept in step with them; this cannot go stale.
    """
    var n_act = sf.dims.get_nact()
    var n_ten = m.dims.get_ntendon()
    var nten_live = Int(Float64(m.meta.data[MODEL_META_IDX_NTENDON]))
    if nten_live < n_ten:
        n_ten = nten_live
    for i in range(n_act):
        var o = i * MODEL_ACTUATOR_SIZE
        if Int(sf.actuators.data[o + ACT_IDX_TRN_N]) != 0:
            continue
        if Int(sf.actuators.data[o + ACT_IDX_SITE_ID]) >= 0:
            return True
        # ⚠ `<adhesion>` NEEDS THE POSE TOO — more of it than a site does.
        # Its moment is built from the CONTACT SET, so `model_has_adhesion`
        # below drives an extra detection pass on top of the FK refresh.
        if Int(sf.actuators.data[o + ACT_IDX_KIND]) == ACT_KIND_ADHESION:
            return True
        var tid = Int(sf.actuators.data[o + ACT_IDX_TENDON_ID])
        if tid >= 0 and tid < n_ten and _is_spatial(m, tid):
            return True
    for t in range(n_ten):
        if not _is_spatial(m, t):
            continue
        var to = t * MODEL_ACT_TENDON_SIZE
        if sf.act_tendons.data[to + ACTTEN_IDX_STIFFNESS] != 0:
            return True
    return False


def apply_pose_transmission[
    DTYPE: DType, D: DimsLike, D2: DimsLike, BATCH: Int = 1,
    # The env's `NORMALIZED_ACTIONS`: an action in [-1, 1] is mapped onto a
    # `ctrllimited` actuator's `ctrlrange` before the clamp, as
    # `apply_actions_fields` maps it. ⚠ It was missing here until 29 Nov
    # 2026: a normalised env with a pose transmission would have fed these
    # actuators the raw [-1, 1] number as their control. No env in the tree
    # had both.
    NORMALIZED: Bool = False,
](
    sf: SpecFields[DTYPE, D],
    mut m: Model[DTYPE, D2],
    mut d: Data[DTYPE, D2, BATCH],
    mut sc: DynamicsScratch[DTYPE, D2, BATCH],
    actions: List[Float64],
    mut act: List[Scalar[DTYPE]],
    timestep: Float64,
) raises:
    """Spatial-tendon actuator and spring forces, added to `d.qfrc`.

    Call AFTER `apply_actions_fields` and BEFORE the integrator's `step`.
    Returns immediately on a model with nothing to do.
    """
    if not model_has_pose_transmission(sf, m):
        return

    # ── the pose, at THIS `qpos` ─────────────────────────────────────────
    # See the header: the products in `d`/`sc` at entry belong to the
    # previous substep. `forward_kinematics` is a pure function of `qpos`,
    # so re-running it is idempotent and the integrator's own call a moment
    # later recomputes the same numbers.
    forward_kinematics["cpu", DTYPE, D2, BATCH](d, m)
    compute_subtree_com["cpu", DTYPE, D2, BATCH](d, m)
    compute_cdof["cpu", DTYPE, D2, BATCH](d, m, sc)
    # ⚠⚠ AND THE CONTACT SET, WHICH IS AN `<adhesion>` ACTUATOR'S WHOLE
    # TRANSMISSION. `d.contacts` at entry is detection at the pose the LAST
    # substep started from — the off-by-one the fidelity harness was built
    # around — and MuJoCo builds `mjTRN_BODY`'s moment inside `mj_transmission`,
    # which runs after `mj_collision` and `mj_makeConstraint` at THIS pose.
    # Re-detecting here costs one broadphase on the one model in this tree
    # with an adhesion pad and nothing on the other 130; the integrator's own
    # detection a moment later recomputes the same set from the same `qpos`.
    if model_has_adhesion(sf):
        detect_contacts_auto["cpu", DTYPE, BATCH=BATCH](d, m, None)

    var nv = d.dims.get_nv()
    var n_act = sf.dims.get_nact()
    var dm = d.dims
    var mdm = m.dims

    comptime V_CAP = cap[D2.CAP_NV]()
    var tJ = Scratch[Scalar[DTYPE], V_CAP](nv, fill=Scalar[DTYPE](0))
    # The site branch's second projected row (`site_transmission_moment`).
    var tW = Scratch[Scalar[DTYPE], V_CAP](nv, fill=Scalar[DTYPE](0))
    # The adhesion branch's two Jacobian blocks, ROW-MAJOR 3 x nv as
    # `jac_point` writes them (`jacp[k*nv + i]`). Allocated once.
    var jacp = Scratch[Scalar[DTYPE], 3 * V_CAP](
        3 * nv, fill=Scalar[DTYPE](0)
    )
    var jacr = Scratch[Scalar[DTYPE], 3 * V_CAP](
        3 * nv, fill=Scalar[DTYPE](0)
    )
    var nb3 = dm.get_nbody() * 3
    var nb4 = dm.get_nbody() * 4

    # LayoutTensor views, the same idiom every `dynamics/` dispatcher uses.
    var rl_TEN = rl2(mdm.get_ntendon(), MODEL_TENDON_SIZE)
    var rl_SITE = rl2(mdm.get_nsite(), MODEL_SITE_SIZE)
    var rl_GEOM = rl2(mdm.get_ngeom(), MODEL_GEOM_SIZE)
    var rl_BODY = rl2(mdm.get_nbody(), MODEL_BODY_SIZE)
    var rl_JOINT = rl2(mdm.get_njoint(), MODEL_JOINT_SIZE)
    var rl_MMETA = rl1(MODEL_META_SIZE)
    var rl_B3 = rl2(BATCH, dm.get_nbody() * 3)
    var rl_B4 = rl2(BATCH, dm.get_nbody() * 4)
    var rl_CDOF = rl2(BATCH, dm.get_nv() * 6)
    var tendons_v = m.tendons.tt_dyn["cpu", DYN2](rl_TEN)
    var sites_v = m.sites.tt_dyn["cpu", DYN2](rl_SITE)
    var geoms_v = m.geoms.tt_dyn["cpu", DYN2](rl_GEOM)
    var bodies_v = m.bodies.tt_dyn["cpu", DYN2](rl_BODY)
    var joints_v = m.joints.tt_dyn["cpu", DYN2](rl_JOINT)
    var mmeta_v = m.meta.tt_dyn["cpu", DYN1](rl_MMETA)
    var stcom_v = d.subtree_com.tt_dyn["cpu", DYN2](rl_B3)
    var xpos_v = d.xpos.tt_dyn["cpu", DYN2](rl_B3)
    var xquat_v = d.xquat.tt_dyn["cpu", DYN2](rl_B4)
    var cdof_v = sc.cdof.tt_dyn["cpu", DYN2](rl_CDOF)

    var n_ten = mdm.get_ntendon()
    var nten_live = Int(Float64(m.meta.data[MODEL_META_IDX_NTENDON]))
    if nten_live < n_ten:
        n_ten = nten_live

    for e in range(BATCH):
        # ── actuators through a spatial tendon (`mjTRN_TENDON`) ──────────
        for i in range(n_act):
            if i >= len(actions):
                break
            var o = i * MODEL_ACTUATOR_SIZE
            # ⚠ `trn_n != 0` MEANS `apply_actions_fields` ALREADY PAID IT.
            # A joint or fixed-tendon actuator is complete by the time this
            # runs; touching it here would double its force.
            if Int(sf.actuators.data[o + ACT_IDX_TRN_N]) != 0:
                continue
            var tid = Int(sf.actuators.data[o + ACT_IDX_TENDON_ID])
            if tid < 0 or tid >= n_ten:
                continue
            if not _is_spatial(m, tid):
                continue

            var ten_len = Float64(
                spatial_tendon_length_jac[DTYPE, V_CAP, BATCH](
                    e, tid, dm, tendons_v, sites_v, geoms_v, bodies_v,
                    joints_v, mmeta_v, stcom_v, cdof_v, xpos_v, xquat_v, tJ,
                )
            )

            # The force law below is `apply_actions_fields`' term for term;
            # only `length`, `vel` and the moment come from the tendon
            # instead of from the `(qadr, dadr, coef)` triples.
            var ctrl = actions[i]
            if sf.actuators.data[o + ACT_IDX_CTRL_LIMITED] != 0:
                var c_max = Float64(sf.actuators.data[o + ACT_IDX_CTRL_MAX])
                var c_min = Float64(sf.actuators.data[o + ACT_IDX_CTRL_MIN])
                comptime if NORMALIZED:
                    ctrl = c_min + (ctrl + 1.0) * 0.5 * (c_max - c_min)
                if ctrl > c_max:
                    ctrl = c_max
                elif ctrl < c_min:
                    ctrl = c_min

            var gear = Float64(sf.actuators.data[o + ACT_IDX_GEAR])
            var adr = Int(sf.actuators.data[o + ACT_IDX_ACT_ADR])
            var u = ctrl
            if adr >= 0 and adr < len(act):
                u = Float64(act[adr])

            var kp = Float64(sf.actuators.data[o + ACT_IDX_KP])
            var force = kp * u
            var kind = Int(sf.actuators.data[o + ACT_IDX_KIND])
            comptime _POS = ACT_KIND_POSITION
            comptime _VEL = ACT_KIND_VELOCITY
            var vel = Float64(0)
            if kind == _POS or kind == _VEL:
                for a in range(nv):
                    vel += Float64(tJ[a]) * Float64(d.qvel.data[e * nv + a])
                var length = gear * ten_len
                vel *= gear
                force = actuator_scalar_force(
                    kp,
                    u,
                    True,
                    Float64(sf.actuators.data[o + ACT_IDX_BIAS0]),
                    Float64(sf.actuators.data[o + ACT_IDX_BIAS1]),
                    Float64(sf.actuators.data[o + ACT_IDX_KV]),
                    length,
                    vel,
                )

            var saturated = False
            if sf.actuators.data[o + ACT_IDX_FORCE_LIMITED] != 0:
                var f_hi = Float64(sf.actuators.data[o + ACT_IDX_FORCE_MAX])
                var f_lo = Float64(sf.actuators.data[o + ACT_IDX_FORCE_MIN])
                if force > f_hi:
                    force = f_hi
                elif force < f_lo:
                    force = f_lo
                saturated = force <= f_lo or force >= f_hi

            # `-d force / d qvel`, diagonal only — the same approximation
            # `apply_actions_fields` documents for a multi-dof transmission,
            # and a spatial tendon is always multi-dof.
            if (kind == _POS or kind == _VEL) and not saturated:
                var kv_d = Float64(sf.actuators.data[o + ACT_IDX_KV])
                if kv_d != 0.0:
                    for a in range(nv):
                        var gc = gear * Float64(tJ[a])
                        d.dof_actdamp.data[e * nv + a] += Scalar[DTYPE](
                            kv_d * gc * gc
                        )

            for a in range(nv):
                if tJ[a] == Scalar[DTYPE](0):
                    continue
                d.qfrc.data[e * nv + a] += Scalar[DTYPE](
                    gear * Float64(tJ[a]) * force
                )

            # mjDYN_FILTER, as `apply_actions_fields` integrates it. These
            # actuators never reach that loop, so this is the only place
            # their activation advances.
            if adr >= 0 and adr < len(act):
                # The one implementation — see
                # `dynamics/activation.next_activation`. These were two of
                # its four inline copies.
                act[adr] = next_activation[DTYPE](
                    Int(sf.actuators.data[o + ACT_IDX_DYN_TYPE]),
                    Scalar[DTYPE](u),
                    Scalar[DTYPE](ctrl),
                    Scalar[DTYPE](sf.actuators.data[o + ACT_IDX_DYN_TAU]),
                    Scalar[DTYPE](timestep),
                    sf.actuators.data[o + ACT_IDX_ACT_LIMITED] != 0,
                    Scalar[DTYPE](sf.actuators.data[o + ACT_IDX_ACT_MIN]),
                    Scalar[DTYPE](sf.actuators.data[o + ACT_IDX_ACT_MAX]),
                )

        # ── actuators through a SITE (`mjTRN_SITE`) ──────────────────────
        # `mj_jacSite` at the site's world point, then the gear rotated into
        # the world by the site's frame and contracted with the two Jacobian
        # blocks. `length` is 0 by definition, so a `<position site=>` servos
        # toward 0 — MuJoCo's rule, not an omission.
        for i in range(n_act):
            if i >= len(actions):
                break
            var o = i * MODEL_ACTUATOR_SIZE
            if Int(sf.actuators.data[o + ACT_IDX_TRN_N]) != 0:
                continue
            var sid = Int(sf.actuators.data[o + ACT_IDX_SITE_ID])
            if sid < 0 or sid >= mdm.get_nsite():
                continue

            # The moment, by the routine the device kernel calls too.
            site_transmission_moment[DTYPE, V_CAP, BATCH](
                e, sid, dm,
                Scalar[DTYPE](sf.actuators.data[o + ACT_IDX_GEAR]),
                Scalar[DTYPE](sf.actuators.data[o + ACT_IDX_GEAR_1]),
                Scalar[DTYPE](sf.actuators.data[o + ACT_IDX_GEAR_2]),
                Scalar[DTYPE](sf.actuators.data[o + ACT_IDX_GEAR_3]),
                Scalar[DTYPE](sf.actuators.data[o + ACT_IDX_GEAR_4]),
                Scalar[DTYPE](sf.actuators.data[o + ACT_IDX_GEAR_5]),
                sites_v, bodies_v, joints_v, mmeta_v, stcom_v, cdof_v,
                xpos_v, xquat_v, tJ, tW, nv,
            )

            var ctrl_s = actions[i]
            if sf.actuators.data[o + ACT_IDX_CTRL_LIMITED] != 0:
                var cx = Float64(sf.actuators.data[o + ACT_IDX_CTRL_MAX])
                var cn = Float64(sf.actuators.data[o + ACT_IDX_CTRL_MIN])
                comptime if NORMALIZED:
                    ctrl_s = cn + (ctrl_s + 1.0) * 0.5 * (cx - cn)
                if ctrl_s > cx:
                    ctrl_s = cx
                elif ctrl_s < cn:
                    ctrl_s = cn
            var adr_s = Int(sf.actuators.data[o + ACT_IDX_ACT_ADR])
            var u_s = ctrl_s
            if adr_s >= 0 and adr_s < len(act):
                u_s = Float64(act[adr_s])

            # ⚠ NO `gear` FACTOR HERE. The whole six-vector is already in the
            # moment; multiplying by `ACT_IDX_GEAR` as the joint and
            # fixed-tendon paths do would square its first component.
            var kp_s = Float64(sf.actuators.data[o + ACT_IDX_KP])
            var force_s = kp_s * u_s
            var kind_s = Int(sf.actuators.data[o + ACT_IDX_KIND])
            var vel_s = Float64(0)
            if kind_s == ACT_KIND_POSITION or kind_s == ACT_KIND_VELOCITY:
                for a in range(nv):
                    vel_s += Float64(tJ[a]) * Float64(
                        d.qvel.data[e * nv + a]
                    )
                # ⚠ `length` IS 0 FOR A SITE TRANSMISSION — MuJoCo's
                # `mjTRN_SITE` sets `length[i] = 0` outright
                # (`engine_core_smooth.c`), so `biasprm[1]` multiplies zero
                # and a `<position site=>` servos toward 0. That is the
                # definition, not an omission; the 0.0 is passed explicitly
                # so the law stays the shared one.
                force_s = actuator_scalar_force(
                    kp_s,
                    u_s,
                    True,
                    Float64(sf.actuators.data[o + ACT_IDX_BIAS0]),
                    Float64(sf.actuators.data[o + ACT_IDX_BIAS1]),
                    Float64(sf.actuators.data[o + ACT_IDX_KV]),
                    0.0,
                    vel_s,
                )

            var sat_s = False
            if sf.actuators.data[o + ACT_IDX_FORCE_LIMITED] != 0:
                var fh = Float64(sf.actuators.data[o + ACT_IDX_FORCE_MAX])
                var fl = Float64(sf.actuators.data[o + ACT_IDX_FORCE_MIN])
                if force_s > fh:
                    force_s = fh
                elif force_s < fl:
                    force_s = fl
                sat_s = force_s <= fl or force_s >= fh

            if (
                kind_s == ACT_KIND_POSITION or kind_s == ACT_KIND_VELOCITY
            ) and not sat_s:
                var kvd_s = Float64(sf.actuators.data[o + ACT_IDX_KV])
                if kvd_s != 0.0:
                    for a in range(nv):
                        var mj_a = Float64(tJ[a])
                        d.dof_actdamp.data[e * nv + a] += Scalar[DTYPE](
                            kvd_s * mj_a * mj_a
                        )

            for a in range(nv):
                if tJ[a] == Scalar[DTYPE](0):
                    continue
                d.qfrc.data[e * nv + a] += Scalar[DTYPE](
                    Float64(tJ[a]) * force_s
                )

            if adr_s >= 0 and adr_s < len(act):
                # The fourth and last inline copy of the activation ODE, now
                # the fourth caller of `next_activation`.
                act[adr_s] = next_activation[DTYPE](
                    Int(sf.actuators.data[o + ACT_IDX_DYN_TYPE]),
                    Scalar[DTYPE](u_s),
                    Scalar[DTYPE](ctrl_s),
                    Scalar[DTYPE](sf.actuators.data[o + ACT_IDX_DYN_TAU]),
                    Scalar[DTYPE](timestep),
                    sf.actuators.data[o + ACT_IDX_ACT_LIMITED] != 0,
                    Scalar[DTYPE](sf.actuators.data[o + ACT_IDX_ACT_MIN]),
                    Scalar[DTYPE](sf.actuators.data[o + ACT_IDX_ACT_MAX]),
                )

        # ── `<adhesion body=>` (`mjTRN_BODY`) ────────────────────────────
        #
        # `mj_transmission`'s body arm (engine_core_smooth.c:1623):
        #
        #     length[i] = 0
        #     moment    = -(1/counter) * SUM over contacts touching this body
        #                 of that contact's NORMAL Jacobian
        #
        # and the force law is a plain `gain * ctrl` (`mjs_setToAdhesion` sets
        # gaintype FIXED, biastype NONE, ctrllimited 1). Everything that makes
        # adhesion adhesion is the minus sign and the average.
        #
        # ⚠ THE REFERENCE READS THE ACTIVE CONTACTS' JACOBIANS OUT OF `efc_J`
        # AND THE IN-GAP ONES DIRECTLY, AND THE TWO ROUTES AGREE. For a
        # pyramidal cone it weights `2*(dim-1)` rows by `0.5/(dim-1)`, and each
        # opposing pair is `n +- mu*t` so the tangents cancel to exactly `n`;
        # for condim 1 and elliptic cones row 0 IS `n`. Building the normal
        # Jacobian from `jac_point` is the same vector without an `efc` round
        # trip — and it does not need the constraint rows to exist, which is
        # what lets this run before the solver.
        #
        # ⚠⚠ THE CONTACT SET IS NOT MuJoCo'S ON flybody, AND THE GAP IS NAMED.
        # Its eight adhesion geoms are the only ones in this tree with
        # `<geom gap>`, and 3.10.0 DETECTS out to `margin + gap` while
        # excluding from the solver at `dist >= margin`. This engine models no
        # gap (`_fill_contact_pairs` refuses it outright, and the three
        # reference trees disagree about its meaning), so a contact in that
        # band is not detected here at all. Measured at flybody's keyframe:
        # MuJoCo sees six contacts on adhesion bodies and one of them —
        # floor/claw_T1_left at dist 9.88e-04 against an includemargin of
        # 5e-04 — is in the gap. It is that pad's ONLY contact, so seven of
        # the eight pads agree and `adhere_claw_T1_left` reads zero here and
        # non-zero in MuJoCo. Closing it means splitting `contact_margin` into
        # a cutoff and an includemargin through every narrowphase signature;
        # that is `<geom gap>`'s own change, not this one.
        for i in range(n_act):
            if i >= len(actions):
                break
            var o = i * MODEL_ACTUATOR_SIZE
            if Int(sf.actuators.data[o + ACT_IDX_KIND]) != ACT_KIND_ADHESION:
                continue
            var abody = Int(sf.actuators.data[o + ACT_IDX_BODY_ID])
            if abody <= 0:
                continue

            for a in range(nv):
                tJ[a] = Scalar[DTYPE](0)
            var counter = 0
            var ncon = Int(
                Float64(
                    d.meta.data[e * METADATA_SIZE + META_IDX_NUM_CONTACTS]
                )
            )
            var cstride = dm.get_max_contacts() * CONTACT_SIZE
            for c in range(ncon):
                var co = e * cstride + c * CONTACT_SIZE
                var b_a = Int(Float64(d.contacts.data[co + CONTACT_IDX_BODY_A]))
                var b_b = Int(Float64(d.contacts.data[co + CONTACT_IDX_BODY_B]))
                if b_a != abody and b_b != abody:
                    continue
                counter += 1
                var cnx = Scalar[DTYPE](d.contacts.data[co + CONTACT_IDX_NX])
                var cny = Scalar[DTYPE](d.contacts.data[co + CONTACT_IDX_NY])
                var cnz = Scalar[DTYPE](d.contacts.data[co + CONTACT_IDX_NZ])
                var cpx = Scalar[DTYPE](
                    d.contacts.data[co + CONTACT_IDX_POS_X]
                )
                var cpy = Scalar[DTYPE](
                    d.contacts.data[co + CONTACT_IDX_POS_Y]
                )
                var cpz = Scalar[DTYPE](
                    d.contacts.data[co + CONTACT_IDX_POS_Z]
                )
                # `n . (J_a - J_b)`, THIS ENGINE'S OWN SIGN CONVENTION —
                # `_compute_angular_jacobian_row` builds every contact row as
                # `body_a - body_b`, and a second convention one file over is
                # how a normal ends up carrying a decision. The overall sign
                # against MuJoCo is settled by the gate, not by reading two
                # frame definitions against each other.
                # ⚠ BODY 0 IS THE WORLD and contributes nothing; `jac_point`
                # would walk no joints for it anyway, but skipping the call
                # also skips a full `3*nv` clear per ground contact.
                if b_a > 0:
                    jac_point[DTYPE, V_CAP](
                        e, stcom_v, joints_v, bodies_v, mmeta_v, cdof_v,
                        b_a, cpx, cpy, cpz, jacp, jacr, nv,
                    )
                    for a in range(nv):
                        tJ[a] += (
                            jacp[0 * nv + a] * cnx
                            + jacp[1 * nv + a] * cny
                            + jacp[2 * nv + a] * cnz
                        )
                if b_b > 0:
                    jac_point[DTYPE, V_CAP](
                        e, stcom_v, joints_v, bodies_v, mmeta_v, cdof_v,
                        b_b, cpx, cpy, cpz, jacp, jacr, nv,
                    )
                    for a in range(nv):
                        tJ[a] -= (
                            jacp[0 * nv + a] * cnx
                            + jacp[1 * nv + a] * cny
                            + jacp[2 * nv + a] * cnz
                        )

            # ⚠ NO CONTACTS, NO MOMENT — and no force either. MuJoCo leaves
            # `moment` all zero when `counter == 0`, so a pad in the air pulls
            # on nothing however hard it is commanded.
            if counter == 0:
                continue
            # ⚠⚠ THE MINUS SIGN IS WHAT MAKES IT ADHESION, and its place is
            # MEASURED, not reasoned from two frame definitions. MuJoCo builds
            # `n . (J_2 - J_1)` and negates; this engine's own contact rows are
            # `n . (J_a - J_b)` (`_compute_angular_jacobian_row`), so the two
            # conventions could have cancelled. Built without it first, on
            # flybody's free joint: ours +4.534230e-01 against MuJoCo's
            # -4.534230e-01 — an EXACT negation, which is what settled it.
            var scale = Float64(-1.0) / Float64(counter)
            for a in range(nv):
                tJ[a] = Scalar[DTYPE](Float64(tJ[a]) * scale)

            var ctrl_h = actions[i]
            if sf.actuators.data[o + ACT_IDX_CTRL_LIMITED] != 0:
                var chx = Float64(sf.actuators.data[o + ACT_IDX_CTRL_MAX])
                var chn = Float64(sf.actuators.data[o + ACT_IDX_CTRL_MIN])
                comptime if NORMALIZED:
                    ctrl_h = chn + (ctrl_h + 1.0) * 0.5 * (chx - chn)
                if ctrl_h > chx:
                    ctrl_h = chx
                elif ctrl_h < chn:
                    ctrl_h = chn
            # gaintype FIXED, biastype NONE: `force = gainprm[0] * ctrl`.
            var force_h = Float64(sf.actuators.data[o + ACT_IDX_KP]) * ctrl_h
            if sf.actuators.data[o + ACT_IDX_FORCE_LIMITED] != 0:
                var fhh = Float64(sf.actuators.data[o + ACT_IDX_FORCE_MAX])
                var fhl = Float64(sf.actuators.data[o + ACT_IDX_FORCE_MIN])
                if force_h > fhh:
                    force_h = fhh
                elif force_h < fhl:
                    force_h = fhl

            for a in range(nv):
                if tJ[a] == Scalar[DTYPE](0):
                    continue
                d.qfrc.data[e * nv + a] += Scalar[DTYPE](
                    Float64(tJ[a]) * force_h
                )

        # ── spatial-tendon SPRINGS (`qfrc_passive`) ──────────────────────
        # Deadband on `tendon_lengthspring`, zero inside the band — the same
        # law `apply_actions_fields` runs for a fixed tendon, over the
        # polyline length instead of `sum(coef * qpos)`.
        for t in range(n_ten):
            if not _is_spatial(m, t):
                continue
            var to = t * MODEL_ACT_TENDON_SIZE
            var k_spring = Float64(
                sf.act_tendons.data[to + ACTTEN_IDX_STIFFNESS]
            )
            var k_damp = Float64(sf.act_tendons.data[to + ACTTEN_IDX_DAMPING])
            if k_spring == 0.0 and k_damp == 0.0:
                continue
            var length = Float64(
                spatial_tendon_length_jac[DTYPE, V_CAP, BATCH](
                    e, t, dm, tendons_v, sites_v, geoms_v, bodies_v,
                    joints_v, mmeta_v, stcom_v, cdof_v, xpos_v, xquat_v, tJ,
                )
            )
            var lo = Float64(sf.act_tendons.data[to + ACTTEN_IDX_SPRING_LO])
            var hi = Float64(sf.act_tendons.data[to + ACTTEN_IDX_SPRING_HI])
            var frc = Float64(0)
            if k_spring != 0.0:
                if length > hi:
                    frc = k_spring * (hi - length)
                elif length < lo:
                    frc = k_spring * (lo - length)
            # `<tendon damping>` (AUD-08): `-damping * (J . qvel)`, explicit.
            if k_damp != 0.0:
                var ten_vel = Float64(0)
                for a in range(nv):
                    ten_vel += Float64(tJ[a]) * Float64(d.qvel.data[e * nv + a])
                frc -= k_damp * ten_vel
            if frc == 0.0:
                continue
            for a in range(nv):
                if tJ[a] == Scalar[DTYPE](0):
                    continue
                d.qfrc.data[e * nv + a] += Scalar[DTYPE](
                    Float64(tJ[a]) * frc
                )


# =============================================================================
# The device leg: one thread per environment.
#
# The CPU function above reads its actuator records from an immutable
# `SpecFields` (`.data` lists) and its controls from a host `List`; a kernel
# reads tiles. So the two targets are two READERS — as `apply_actions_fields`
# and `apply_actions_kernel_gpu` are — around the same routines: the tendon's
# length and moment (`spatial_tendon_length_jac`), the site's moment
# (`site_transmission_moment`), the activation ODE (`next_activation`), and
# `actuator_scalar_force`'s grouping, spelled here in `DTYPE`.
#
# ⚠ WHAT THE DEVICE LEG DOES NOT SERVE: `<adhesion body=>`. Its moment is
# built from the contact set at THIS pose, i.e. a detection pass before the
# kernel; `ModelDefFromXML` still refuses it by name.
# =============================================================================


@always_inline
def _pose_actuator_apply[
    DTYPE: DType,
    V_CAP: Int,
    NORMALIZED: Bool,
    L_ACTIONS: TensorLayout,
    L_ACT: TensorLayout,
    L_ACTS: TensorLayout,
    L_NV: TensorLayout,
](
    env: Int,
    act_i: Int,
    nv: Int,
    na: Int,
    # `gear` for a tendon, whose moment is the bare `d(length)/dq`; 1 for a
    # site, whose six-vector gear is already inside the moment.
    gearfac: Scalar[DTYPE],
    # The transmission's length BEFORE the gear; 0 for a site (`mjTRN_SITE`
    # sets `length[i] = 0` outright).
    length: Scalar[DTYPE],
    timestep: Scalar[DTYPE],
    actions: TileTensor[DTYPE, L_ACTIONS, MutAnyOrigin],
    act: TileTensor[DTYPE, L_ACT, MutAnyOrigin],
    acts: TileTensor[DTYPE, L_ACTS, MutAnyOrigin],
    qvel: TileTensor[DTYPE, L_NV, MutAnyOrigin],
    qfrc: TileTensor[DTYPE, L_NV, MutAnyOrigin],
    dof_actdamp: TileTensor[DTYPE, L_NV, MutAnyOrigin],
    tJ: Scratch[Scalar[DTYPE], V_CAP],
):
    """The force law of one pose-transmission actuator, given its moment.

    Term for term the tail of the CPU loops above and of
    `apply_actions_kernel_gpu`: ctrl clamp (and the normalised map), the
    activation as the gain's input, the affine bias, `forcerange`, the
    damping diagonal of an unsaturated servo, the force onto the dofs, the
    activation's Euler step.
    """
    comptime ZERO = Scalar[DTYPE](0)
    var o = act_i * MODEL_ACTUATOR_SIZE
    var ctrl = rebind[Scalar[DTYPE]](actions[env, act_i])
    if rebind[Scalar[DTYPE]](acts[o + ACT_IDX_CTRL_LIMITED]) != ZERO:
        var c_max = rebind[Scalar[DTYPE]](acts[o + ACT_IDX_CTRL_MAX])
        var c_min = rebind[Scalar[DTYPE]](acts[o + ACT_IDX_CTRL_MIN])
        # The kernel's map, byte for byte (`apply_actions_kernel_gpu`).
        comptime if NORMALIZED:
            ctrl = c_min + (ctrl + Scalar[DTYPE](1.0)) * Scalar[DTYPE](
                0.5
            ) * (c_max - c_min)
        if ctrl > c_max:
            ctrl = c_max
        elif ctrl < c_min:
            ctrl = c_min

    var adr = Int(rebind[Scalar[DTYPE]](acts[o + ACT_IDX_ACT_ADR]))
    var u = ctrl
    if adr >= 0 and adr < na:
        u = rebind[Scalar[DTYPE]](act[env, adr])

    var kp = rebind[Scalar[DTYPE]](acts[o + ACT_IDX_KP])
    var force = kp * u
    var kind = Int(rebind[Scalar[DTYPE]](acts[o + ACT_IDX_KIND]))
    var servo = kind == ACT_KIND_POSITION or kind == ACT_KIND_VELOCITY
    var kv = rebind[Scalar[DTYPE]](acts[o + ACT_IDX_KV])
    if servo:
        var vel = ZERO
        for a in range(nv):
            vel += tJ[a] * rebind[Scalar[DTYPE]](qvel[env, a])
        vel = vel * gearfac
        var len_g = gearfac * length
        # `actuator_scalar_force`, in `DTYPE`, with its grouping.
        force = kp * u + (
            rebind[Scalar[DTYPE]](acts[o + ACT_IDX_BIAS0])
            + rebind[Scalar[DTYPE]](acts[o + ACT_IDX_BIAS1]) * len_g
            + (-kv) * vel
        )

    var saturated = False
    if rebind[Scalar[DTYPE]](acts[o + ACT_IDX_FORCE_LIMITED]) != ZERO:
        var f_hi = rebind[Scalar[DTYPE]](acts[o + ACT_IDX_FORCE_MAX])
        var f_lo = rebind[Scalar[DTYPE]](acts[o + ACT_IDX_FORCE_MIN])
        if force > f_hi:
            force = f_hi
        elif force < f_lo:
            force = f_lo
        saturated = force <= f_lo or force >= f_hi

    # `-d force / d qvel`, diagonal only, skipped for a saturated servo.
    if servo and not saturated and kv != ZERO:
        for a in range(nv):
            var gc = gearfac * tJ[a]
            dof_actdamp[env, a] = (
                rebind[Scalar[DTYPE]](dof_actdamp[env, a]) + kv * gc * gc
            )

    for a in range(nv):
        if tJ[a] == ZERO:
            continue
        qfrc[env, a] = (
            rebind[Scalar[DTYPE]](qfrc[env, a]) + gearfac * tJ[a] * force
        )

    # These actuators never reach `apply_actions_kernel_gpu`'s loop (it
    # skips `trn_n == 0`), so this is the only place their activation
    # advances.
    if adr >= 0 and adr < na:
        act[env, adr] = next_activation[DTYPE](
            Int(rebind[Scalar[DTYPE]](acts[o + ACT_IDX_DYN_TYPE])),
            u,
            ctrl,
            rebind[Scalar[DTYPE]](acts[o + ACT_IDX_DYN_TAU]),
            timestep,
            rebind[Scalar[DTYPE]](acts[o + ACT_IDX_ACT_LIMITED]) != ZERO,
            rebind[Scalar[DTYPE]](acts[o + ACT_IDX_ACT_MIN]),
            rebind[Scalar[DTYPE]](acts[o + ACT_IDX_ACT_MAX]),
        )


@always_inline
def pose_transmission_env[
    DTYPE: DType,
    D: DimsLike,
    V_CAP: Int,
    BATCH: Int,
    NORMALIZED: Bool,
    L_ACTIONS: TensorLayout,
    L_ACT: TensorLayout,
    L_ACTS: TensorLayout,
    L_ACTTEN: TensorLayout,
    L_TENDONS: TensorLayout,
    L_SITES: TensorLayout,
    L_GEOMS: TensorLayout,
    L_BODIES: TensorLayout,
    L_JOINTS: TensorLayout,
    L_MMETA: TensorLayout,
    L_B3: TensorLayout,
    L_CDOF: TensorLayout,
    L_XQUAT: TensorLayout,
    L_NV: TensorLayout,
](
    env: Int,
    dims: D,
    # The actuators the action row covers, `min(nact, ACTION_DIM)`.
    n_act: Int,
    na: Int,
    timestep: Scalar[DTYPE],
    actions: TileTensor[DTYPE, L_ACTIONS, MutAnyOrigin],
    act: TileTensor[DTYPE, L_ACT, MutAnyOrigin],
    acts: TileTensor[DTYPE, L_ACTS, MutAnyOrigin],
    act_tendons: TileTensor[DTYPE, L_ACTTEN, MutAnyOrigin],
    tendons: TileTensor[DTYPE, L_TENDONS, MutAnyOrigin],
    sites: TileTensor[DTYPE, L_SITES, MutAnyOrigin],
    geoms: TileTensor[DTYPE, L_GEOMS, MutAnyOrigin],
    bodies: TileTensor[DTYPE, L_BODIES, MutAnyOrigin],
    joints: TileTensor[DTYPE, L_JOINTS, MutAnyOrigin],
    mmeta: TileTensor[DTYPE, L_MMETA, MutAnyOrigin],
    subtree_com: TileTensor[DTYPE, L_B3, MutAnyOrigin],
    cdof: TileTensor[DTYPE, L_CDOF, MutAnyOrigin],
    xpos: TileTensor[DTYPE, L_B3, MutAnyOrigin],
    xquat: TileTensor[DTYPE, L_XQUAT, MutAnyOrigin],
    qvel: TileTensor[DTYPE, L_NV, MutAnyOrigin],
    qfrc: TileTensor[DTYPE, L_NV, MutAnyOrigin],
    dof_actdamp: TileTensor[DTYPE, L_NV, MutAnyOrigin],
):
    """One environment's pose-transmission forces, ADDED to `qfrc`.

    The same three passes as the CPU function, in the same order: actuators
    through a spatial tendon, actuators through a site, spatial-tendon
    springs and dampers. The kinematics (`xpos`, `xquat`, `subtree_com`,
    `cdof`) must be this pose's — `apply_pose_transmission_gpu` refreshes
    them before the launch.
    """
    comptime ZERO = Scalar[DTYPE](0)
    var nv = dims.get_nv()
    var n_site = dims.get_nsite()
    var n_ten = dims.get_ntendon()
    var nten_live = Int(rebind[Scalar[DTYPE]](mmeta[MODEL_META_IDX_NTENDON]))
    if nten_live < n_ten:
        n_ten = nten_live

    var tJ = Scratch[Scalar[DTYPE], V_CAP](nv, fill=ZERO)
    var tW = Scratch[Scalar[DTYPE], V_CAP](nv, fill=ZERO)

    # ── actuators through a spatial tendon (`mjTRN_TENDON`) ──────────────
    for i in range(n_act):
        var o = i * MODEL_ACTUATOR_SIZE
        if Int(rebind[Scalar[DTYPE]](acts[o + ACT_IDX_TRN_N])) != 0:
            continue
        var tid = Int(rebind[Scalar[DTYPE]](acts[o + ACT_IDX_TENDON_ID]))
        if tid < 0 or tid >= n_ten:
            continue
        if (
            Int(rebind[Scalar[DTYPE]](tendons[tid, TENDON_IDX_KIND]))
            != TENDON_KIND_SPATIAL
        ):
            continue
        var ten_len = spatial_tendon_length_jac[DTYPE, V_CAP, BATCH](
            env, tid, dims, tendons, sites, geoms, bodies, joints, mmeta,
            subtree_com, cdof, xpos, xquat, tJ,
        )
        _pose_actuator_apply[DTYPE, V_CAP, NORMALIZED](
            env, i, nv, na,
            rebind[Scalar[DTYPE]](acts[o + ACT_IDX_GEAR]),
            ten_len, timestep,
            actions, act, acts, qvel, qfrc, dof_actdamp, tJ,
        )

    # ── actuators through a SITE (`mjTRN_SITE`) ──────────────────────────
    for i in range(n_act):
        var o = i * MODEL_ACTUATOR_SIZE
        if Int(rebind[Scalar[DTYPE]](acts[o + ACT_IDX_TRN_N])) != 0:
            continue
        var sid = Int(rebind[Scalar[DTYPE]](acts[o + ACT_IDX_SITE_ID]))
        if sid < 0 or sid >= n_site:
            continue
        site_transmission_moment[DTYPE, V_CAP, BATCH](
            env, sid, dims,
            rebind[Scalar[DTYPE]](acts[o + ACT_IDX_GEAR]),
            rebind[Scalar[DTYPE]](acts[o + ACT_IDX_GEAR_1]),
            rebind[Scalar[DTYPE]](acts[o + ACT_IDX_GEAR_2]),
            rebind[Scalar[DTYPE]](acts[o + ACT_IDX_GEAR_3]),
            rebind[Scalar[DTYPE]](acts[o + ACT_IDX_GEAR_4]),
            rebind[Scalar[DTYPE]](acts[o + ACT_IDX_GEAR_5]),
            sites, bodies, joints, mmeta, subtree_com, cdof, xpos, xquat,
            tJ, tW, nv,
        )
        # ⚠ NO `gear` FACTOR: the whole six-vector is already in the moment.
        _pose_actuator_apply[DTYPE, V_CAP, NORMALIZED](
            env, i, nv, na, Scalar[DTYPE](1), ZERO, timestep,
            actions, act, acts, qvel, qfrc, dof_actdamp, tJ,
        )

    # ── spatial-tendon SPRINGS and dampers (`qfrc_passive`) ──────────────
    for t in range(n_ten):
        if (
            Int(rebind[Scalar[DTYPE]](tendons[t, TENDON_IDX_KIND]))
            != TENDON_KIND_SPATIAL
        ):
            continue
        var to = t * MODEL_ACT_TENDON_SIZE
        var k_spring = rebind[Scalar[DTYPE]](
            act_tendons[to + ACTTEN_IDX_STIFFNESS]
        )
        var k_damp = rebind[Scalar[DTYPE]](
            act_tendons[to + ACTTEN_IDX_DAMPING]
        )
        if k_spring == ZERO and k_damp == ZERO:
            continue
        var length = spatial_tendon_length_jac[DTYPE, V_CAP, BATCH](
            env, t, dims, tendons, sites, geoms, bodies, joints, mmeta,
            subtree_com, cdof, xpos, xquat, tJ,
        )
        var lo = rebind[Scalar[DTYPE]](act_tendons[to + ACTTEN_IDX_SPRING_LO])
        var hi = rebind[Scalar[DTYPE]](act_tendons[to + ACTTEN_IDX_SPRING_HI])
        var frc = ZERO
        if k_spring != ZERO:
            if length > hi:
                frc = k_spring * (hi - length)
            elif length < lo:
                frc = k_spring * (lo - length)
        if k_damp != ZERO:
            var ten_vel = ZERO
            for a in range(nv):
                ten_vel += tJ[a] * rebind[Scalar[DTYPE]](qvel[env, a])
            frc -= k_damp * ten_vel
        if frc == ZERO:
            continue
        for a in range(nv):
            if tJ[a] == ZERO:
                continue
            qfrc[env, a] = rebind[Scalar[DTYPE]](qfrc[env, a]) + tJ[a] * frc


def pose_transmission_kernel[
    DTYPE: DType,
    NQ: Int,
    NV: Int,
    NBODY: Int,
    NJOINT: Int,
    NGEOM: Int,
    NSITE: Int,
    NTENDON: Int,
    # The live actuator count and the padded sizes of the three `SpecFields`
    # tables (`ModelDefFromXML.nact`, `NACT_F`, `NTEN_F`, `NA_F`).
    NACT: Int,
    NACT_F: Int,
    NTEN_F: Int,
    NA_F: Int,
    ACTION_DIM: Int,
    BATCH: Int,
    NORMALIZED: Bool,
](
    actions: Tile[DTYPE, BATCH, ACTION_DIM],
    act: Tile[DTYPE, BATCH, NA_F],
    acts: Tile[DTYPE, NACT_F * MODEL_ACTUATOR_SIZE],
    act_tendons: Tile[DTYPE, NTEN_F * MODEL_ACT_TENDON_SIZE],
    tendons: Tile[DTYPE, NTENDON, MODEL_TENDON_SIZE],
    sites: Tile[DTYPE, NSITE, MODEL_SITE_SIZE],
    geoms: Tile[DTYPE, NGEOM, MODEL_GEOM_SIZE],
    bodies: Tile[DTYPE, NBODY, MODEL_BODY_SIZE],
    joints: Tile[DTYPE, NJOINT, MODEL_JOINT_SIZE],
    mmeta: Tile[DTYPE, MODEL_META_SIZE],
    subtree_com: Tile[DTYPE, BATCH, NBODY * 3],
    cdof: Tile[DTYPE, BATCH, NV * 6],
    xpos: Tile[DTYPE, BATCH, NBODY * 3],
    xquat: Tile[DTYPE, BATCH, NBODY * 4],
    qvel: Tile[DTYPE, BATCH, NV],
    qfrc: Tile[DTYPE, BATCH, NV],
    dof_actdamp: Tile[DTYPE, BATCH, NV],
    timestep: Scalar[DTYPE],
):
    """One thread per environment, after `apply_actions_kernel_gpu`."""
    var env = Int(block_dim.x * block_idx.x + thread_idx.x)
    if env >= BATCH:
        return
    comptime N_ACT = NACT if NACT < ACTION_DIM else ACTION_DIM
    # ⚠ EVERY DIMENSION A CALLEE READS IS NAMED HERE. A field an inline
    # `Dims[...]` does not name is 0, silently — see
    # `sensors/touch.mojo` and the collision kernels for what that cost.
    pose_transmission_env[DTYPE, V_CAP=NV, BATCH=BATCH, NORMALIZED=NORMALIZED](
        env,
        Dims[
            nq=NQ, nv=NV, nbody=NBODY, njoint=NJOINT, ngeom=NGEOM,
            nsite=NSITE, ntendon=NTENDON,
        ](),
        N_ACT, NA_F, timestep,
        actions, act, acts, act_tendons, tendons, sites, geoms, bodies,
        joints, mmeta, subtree_com, cdof, xpos, xquat, qvel, qfrc,
        dof_actdamp,
    )


def apply_pose_transmission_gpu[
    DTYPE: DType,
    D: DimsLike,
    BATCH: Int,
    ACTION_DIM: Int,
    NACT: Int,
    NACT_F: Int,
    NTEN_F: Int,
    NA_F: Int,
    NORMALIZED: Bool = False,
    LANE_DR: Bool = False,
](
    ctx: DeviceContext,
    mut d: Data[DTYPE, D, BATCH],
    mut m: Model[DTYPE, D],
    mut scratch: DynamicsScratch[DTYPE, D, BATCH],
    actions: Tile[DTYPE, BATCH, ACTION_DIM],
    act: Tile[DTYPE, BATCH, NA_F],
    acts: Tile[DTYPE, NACT_F * MODEL_ACTUATOR_SIZE],
    act_tendons: Tile[DTYPE, NTEN_F * MODEL_ACT_TENDON_SIZE],
    timestep: Float64,
) raises:
    """The device twin of `apply_pose_transmission`: spatial-tendon and site
    actuators, spatial-tendon springs, ADDED to `d.qfrc` on the device.

    Call AFTER `apply_actions_kernel_gpu` (which zeroes `qfrc` and
    `dof_actdamp`) and BEFORE the integrator's `step`, once per substep.

    ⚠ IT REFRESHES THE KINEMATICS ITSELF, for the reason the CPU one does:
    at this point of the substep `xpos` / `xquat` / `subtree_com` / `cdof` on
    the device describe the pose one substep back. Three launches on a model
    that has a pose transmission; a model that has none must not call this at
    all (`ModelDefLike.POSE_TRN` gates it at compile time).
    """
    forward_kinematics["gpu", DTYPE, D, BATCH, LANE_DR=LANE_DR](d, m, ctx)
    compute_subtree_com["gpu", DTYPE, D, BATCH](d, m, ctx)
    compute_cdof["gpu", DTYPE, D, BATCH](d, m, scratch, ctx)

    comptime TPB = 64
    comptime BLOCKS = (BATCH + TPB - 1) // TPB
    ctx.enqueue_function[
        pose_transmission_kernel[
            DTYPE, D.NQ, D.NV, D.NBODY, D.NJOINT, D.NGEOM, D.NSITE,
            D.NTENDON, NACT, NACT_F, NTEN_F, NA_F, ACTION_DIM, BATCH,
            NORMALIZED,
        ]
    ](
        actions,
        act,
        acts,
        act_tendons,
        m.tendons.tt["gpu", D.NTENDON, MODEL_TENDON_SIZE](),
        m.sites.tt["gpu", D.NSITE, MODEL_SITE_SIZE](),
        m.geoms.tt["gpu", D.NGEOM, MODEL_GEOM_SIZE](),
        m.bodies.tt["gpu", D.NBODY, MODEL_BODY_SIZE](),
        m.joints.tt["gpu", D.NJOINT, MODEL_JOINT_SIZE](),
        m.meta.tt["gpu", MODEL_META_SIZE](),
        d.subtree_com.tt["gpu", BATCH, D.NBODY * 3](),
        scratch.cdof.tt["gpu", BATCH, D.NV * 6](),
        d.xpos.tt["gpu", BATCH, D.NBODY * 3](),
        d.xquat.tt["gpu", BATCH, D.NBODY * 4](),
        d.qvel.tt["gpu", BATCH, D.NV](),
        d.qfrc.tt["gpu", BATCH, D.NV](),
        d.dof_actdamp.tt["gpu", BATCH, D.NV](),
        Scalar[DTYPE](timestep),
        grid_dim=(BLOCKS,),
        block_dim=(TPB,),
    )
