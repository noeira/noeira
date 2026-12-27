"""One Euler step, backward, on the device: a world is one warp.

What `euler.EulerVJP` does on the host, with the same functions (`smooth`,
`rows`, `records`, `integrate`) and the one-warp kernels of the forward step:

    EulerTape       what a step leaves for its backward pass
    EulerVJPWarp    the cotangents, moved one step back by each `vjp`

A `vjp` is four launches. Three are the forward step's own, at the tape's
positions: the kinematics, the mass matrix (packed), the contacts (with the
pair each came from). The fourth is `_euler_vjp_warp_kernel`, the backward
pass.

THE FORWARD STEP IS NOT TOUCHED. The tape is four copies, before and after it:
`qpos`, `qvel`, `qfrc`, and the accelerations the solver found. The rest is made
again, `H = M + J' D J` and its factor included: the Newton kernel
leaves its factor in shared memory, and on one of its three exits that factor
is not the one at the accelerations it returns.

THE KERNEL, in the order of the host's:

  1. the position update; the damped solve's `y` and `t`, when a joint is
     damped (when none is, `M y` is the velocity's cotangent times `h`, and
     there is no `t`);
  2. down: a lane a body, from its ancestors' joints, as `warp_rne`;
  3. `H`: `M`, the limits on its diagonal, then the contacts one at a time,
     their pairs of dofs dealt to the lanes; its factor, and `lam`;
  4. down for `lam`, and each body's own terms;
  5. the contacts' pushes, a lane a contact, gathered by the bodies' lanes;
  6. up: a lane a body adds the bodies under it;
  7. a lane a joint: the two cotangents, its limits, its spring and damper.

A KERNEL CANNOT RAISE. Each world reports (`VJP_*`) the residual of the step's
equations at the tape's accelerations, what pushed, and what it met that has no
derivative here; `check` reads the reports and raises. As on the host, the
residual is the check that the derivative has every force of the step.

`LANE_DR=True` for an integrator built with it: each world's own frictions and
offsets of the centres of mass (`constraints/lane_dr.mojo`), read from
`work.lane_dr`, which must hold what the forward step was given. They enter by
the poses and by the contacts' records, which is all that the kernel reads.

`BOXES=True` for a model with a box that can touch something: the kernel then
has the box's features and the rules of a capsule on it (`records`), which a
model without one does not pay for. `vjp` raises when the model has one and
the kernel has not.

`ELLIPTIC=True` for a model with the elliptic cone, condim 1, 3 and 4: its
contacts are one cost of three or four rows (`rows`), and in `H` a condim 4 one
couples the bodies' spin about the normal. `vjp` raises when it is not what the
model has.

`LANE_MASS=True` for an integrator built with it: each world's own mass of a
free body (`dynamics/lane_mass.mojo`), read from `work.lane_mass` and
`work.lane_body_invweight0`. It scales that body's block of `M`, its inertia
here, and the weight of its contacts. Without it those masses are not read, and
the residual says so.

NOT HERE: what `euler_vjp_refusal` lists. 6 to 64 dofs, at most 64 bodies.
"""

from std.bit import pop_count
from max.gpu import thread_idx, block_idx, WARP_SIZE
from max.gpu.host import DeviceContext
from max.gpu.memory import AddressSpace
from max.gpu.primitives import warp

from noeira.core.tiles import Tile, SharedTile, shared_tile
from noeira.nn.core.tensor import TensorImpl

from ..collision.ccd_workspace import COLL_STAGE_SLOTS
from ..collision.warp_pairs import (
    WarpPairs, detect_contacts_pairs_warp, warp_pair_cap, WP_ROW,
    WP_STAGE_PAIR,
)
from ..constraints.lane_dr import apply_lane_friction
from ..dynamics.lane_mass import _lane_scale, apply_lane_mass_M
from ..dynamics.warp_chol import (
    wsum, wsync, sh, tri_row_of, tri_word, load_tri, warp_chol_factor,
    warp_chol_solve,
)
from ..dynamics.warp_crba import mass_matrix_warp
from ..fields import Data, Model, DynamicsScratch, DimsLike
from ..gpu.constants import (
    MODEL_BODY_SIZE, MODEL_JOINT_SIZE, MODEL_GEOM_SIZE, MODEL_META_SIZE,
    METADATA_SIZE, META_IDX_NUM_CONTACTS, CONTACT_SIZE,
    BODY_IDX_PARENT, BODY_IDX_ROOTID,
    JOINT_IDX_TYPE, JOINT_IDX_BODY_ID, JOINT_IDX_DOF_ADR, JOINT_IDX_QPOS_ADR,
    JOINT_IDX_DAMPING, JOINT_IDX_STIFFNESS, JOINT_IDX_SPRINGREF,
    JOINT_IDX_ARMATURE,
    MODEL_META_IDX_TIMESTEP, MODEL_META_IDX_GRAVITY_X,
    MODEL_META_IDX_GRAVITY_Y, MODEL_META_IDX_GRAVITY_Z,
    MODEL_META_IDX_EULERDAMP_DISABLED, MODEL_META_IDX_CONE,
)
from ..integrator.euler import any_joint_damped
from ..joint_types import joint_ndof
from ..kinematics.warp_fk import kinematics_warp
from ..solver.newton_solve import _bw_gpu_view, newton_warp_takes
from ..solver.newton_warp import _warp_matvec
from ..types import ConeType, _lane_rows
from .euler import euler_vjp_refusal
from .integrate import joint_integrate_vjp
from .records import (
    joint_limit, contact_kind, contact_body, contact_from_record,
    contact_geometry, geom_body, geom_pose, CONTACT_APART, CONTACT_ROWS,
)
from .rows import Contact, Pushes, limit_vjp
from .smooth import (
    Above, body_inertia, body_terms, joint_vjp, add_pushes, up_count,
    down_count, UP_P, DOWN_F,
)
from .spatial import AnyPtr, Ptr, Sp, V3, dot3

# What a world reports of a `vjp`.
comptime VJP_RESIDUAL = 0  # the largest force left, over the largest force
comptime VJP_CONTACTS = 1  # with a row that pushes
comptime VJP_LIMITS = 2
comptime VJP_PAIRS = 3  # of the contacts, those between two moving bodies
comptime VJP_UNKNOWN = 4  # contacts that have no derivative here: LEFT OUT
comptime VJP_CLAMPED = 5  # a pivot of a factor was not positive
comptime VJP_STATS = 6

# A residual that is not a number, as one.
comptime _VJP_NAN = 1e30

# Contacts staged a sweep for `H`, and their words; and for the pushes.
comptime _HCHUNK = WARP_SIZE
comptime _HWORDS = 16
comptime _HWORDS_ELL = 24  # and the spin's 4 of the curvature, the normal
comptime _PCHUNK = 16
comptime _PWORDS = 2 * 4 * 6


@always_inline
def _row[
    DTYPE: DType, BATCH: Int, N: Int, //
](t: Tile[DTYPE, BATCH, N], env: Int) -> Ptr[DTYPE]:
    """World `env`'s part of a `[BATCH, N]` field."""
    return rebind[Ptr[DTYPE]](t.unsafe_ptr()).unsafe_offset(env * N)


@always_inline
def _wmax[DTYPE: DType](x: Scalar[DTYPE]) -> Scalar[DTYPE]:
    """The largest `x` of the warp, the same bits on every lane."""
    return warp.shuffle_idx(warp.max(x), 0)


@always_inline
def _joint_word(jt: Int, adr: Int, body: Int, parent: Int) -> UInt32:
    return UInt32(jt | (adr << 8) | (body << 16) | (parent << 24))


@always_inline
def _com[
    DTYPE: DType
](body: Int, bodies: Ptr[DTYPE], subtree_com: Ptr[DTYPE]) -> V3[DTYPE]:
    """The point `cdof` is about, for this body."""
    var r = 3 * Int(
        bodies[unsafe_offset=body * MODEL_BODY_SIZE + BODY_IDX_ROOTID]
    )
    return V3[DTYPE](
        subtree_com[unsafe_offset=r], subtree_com[unsafe_offset=r + 1],
        subtree_com[unsafe_offset=r + 2],
    )


def _euler_vjp_warp_kernel[
    DTYPE: DType, NQ: Int, NV: Int, NBODY: Int, NJOINT: Int, NGEOM: Int,
    MC: Int, BATCH: Int, DAMPED: Bool, BOXES: Bool, ELLIPTIC: Bool,
    LANE_MASS: Bool,
](
    # the tape
    qpos: Tile[DTYPE, BATCH, NQ],
    qvel: Tile[DTYPE, BATCH, NV],
    qfrc: Tile[DTYPE, BATCH, NV],
    qacc: Tile[DTYPE, BATCH, NV],
    # the state's cotangents, after the step: OVERWRITTEN with those before it
    g_q: Tile[DTYPE, BATCH, NV],
    g_v: Tile[DTYPE, BATCH, NV],
    g_tau: Tile[DTYPE, BATCH, NV],  # written
    stats: Tile[DTYPE, BATCH, VJP_STATS],  # written
    # the step's matrices at `qpos`
    xpos: Tile[DTYPE, BATCH, NBODY * 3],
    xquat: Tile[DTYPE, BATCH, NBODY * 4],
    xipos: Tile[DTYPE, BATCH, NBODY * 3],
    subtree_com: Tile[DTYPE, BATCH, NBODY * 3],
    cdof: Tile[DTYPE, BATCH, NV * 6],
    M: Tile[DTYPE, BATCH, NV * NV],  # packed, with the armature
    contacts: Tile[DTYPE, BATCH, MC * CONTACT_SIZE],
    smeta: Tile[DTYPE, BATCH, METADATA_SIZE],
    stage: Tile[DTYPE, BATCH, COLL_STAGE_SLOTS * CONTACT_SIZE],
    # the model
    bodies: Tile[DTYPE, NBODY, MODEL_BODY_SIZE],
    joints: Tile[DTYPE, NJOINT, MODEL_JOINT_SIZE],
    geoms: Tile[DTYPE, NGEOM, MODEL_GEOM_SIZE],
    meta: Tile[DTYPE, MODEL_META_SIZE],
    # the model's, or each world's
    body_invweight0: Tile[DTYPE, _lane_rows[NBODY, BATCH, LANE_MASS](), 2],
    lane_mass: Tile[DTYPE, BATCH, NBODY],
    dof_invweight0: Tile[DTYPE, NV],
    table: Tile[DTYPE, warp_pair_cap(NGEOM) + 1, WP_ROW],
) where DTYPE.is_floating_point():
    comptime S = Scalar[DTYPE]
    comptime ZERO = S(0)
    comptime Up = Above[DTYPE, DAMPED]
    comptime NTRI = NV * (NV + 1) // 2
    comptime NDOWN = down_count(DAMPED)
    comptime BODY_ROUNDS = (NBODY + WARP_SIZE - 1) // WARP_SIZE
    comptime SLOTS = (NV + WARP_SIZE - 1) // WARP_SIZE
    comptime HW = _HWORDS_ELL if ELLIPTIC else _HWORDS
    # a dof's row in a contact: the point's motion and `D` times it, and with
    # them the spin's
    comptime ROW = 8 if ELLIPTIC else 6
    var env = Int(block_idx.x)
    var lane = Int(thread_idx.x)
    if env >= BATCH:
        return

    # ── shared memory: one world ────────────────────────────────────────────
    # a factor; then the contacts' pushes
    var L_sh = shared_tile[DTYPE, max(NTRI, _PCHUNK * _PWORDS)]()
    # the sums from above
    var up_sh = shared_tile[DTYPE, up_count(DAMPED) * 6 * NBODY]()
    # `H`'s contacts and one contact's rows; then the sums from below
    var acc_sh = shared_tile[
        DTYPE, max(NDOWN * 6 * NBODY, _HCHUNK * HW + ROW * NV)
    ]()
    var cdof_sh = shared_tile[DTYPE, NV * 6]()
    var v_sh = shared_tile[DTYPE, NV]()
    var a_sh = shared_tile[DTYPE, NV]()
    var lam_sh = shared_tile[DTYPE, NV]()
    var Ma_sh = shared_tile[DTYPE, NV]()
    # cotangents: of the state after the step, then those of `psi`
    var gq_sh = shared_tile[DTYPE, NV]()
    var gv_sh = shared_tile[DTYPE, NV]()
    # what the position update gives back, kept to the end
    var iq_sh = shared_tile[DTYPE, NV]()
    var iv_sh = shared_tile[DTYPE, NV]()
    var y_sh = shared_tile[DTYPE, NV]()
    var t_sh = shared_tile[DTYPE, NV]()  # and the velocity after the step
    # a joint's type, dof, body and that body's parent
    var joint_sh = shared_tile[DType.uint32, NJOINT]()
    var anc_sh = shared_tile[DType.uint64, NBODY]()  # over a body, and itself
    var dofs_sh = shared_tile[DType.uint64, NBODY]()  # the dofs over it
    var ints_sh = shared_tile[DType.int32, max(NV, 2 * _PCHUNK)]()

    var bp = rebind[Ptr[DTYPE]](bodies.unsafe_ptr())
    var jp = rebind[Ptr[DTYPE]](joints.unsafe_ptr())
    var gp = rebind[Ptr[DTYPE]](geoms.unsafe_ptr())
    var mp = rebind[Ptr[DTYPE]](meta.unsafe_ptr())
    var wp = rebind[Ptr[DTYPE]](body_invweight0.unsafe_ptr())
    comptime if LANE_MASS:
        wp = wp.unsafe_offset(env * NBODY * 2)
    var cp = _row(contacts, env)
    var com = _row(subtree_com, env)
    var h = mp[unsafe_offset=MODEL_META_IDX_TIMESTEP]
    var nc = min(
        Int(_row(smeta, env)[unsafe_offset=META_IDX_NUM_CONTACTS]), MC
    )
    var clamped = False

    # ── load ────────────────────────────────────────────────────────────────
    for d in range(lane, NV, WARP_SIZE):
        v_sh[d] = _row(qvel, env)[unsafe_offset=d]
        a_sh[d] = _row(qacc, env)[unsafe_offset=d]
        gq_sh[d] = _row(g_q, env)[unsafe_offset=d]
        gv_sh[d] = _row(g_v, env)[unsafe_offset=d]
        lam_sh[d] = ZERO
        t_sh[d] = ZERO
    for e in range(lane, NV * 6, WARP_SIZE):
        cdof_sh[e] = _row(cdof, env)[unsafe_offset=e]
    for j in range(lane, NJOINT, WARP_SIZE):
        var r = j * MODEL_JOINT_SIZE
        var b = Int(jp[unsafe_offset=r + JOINT_IDX_BODY_ID])
        joint_sh[j] = _joint_word(
            Int(jp[unsafe_offset=r + JOINT_IDX_TYPE]),
            Int(jp[unsafe_offset=r + JOINT_IDX_DOF_ADR]), b,
            Int(bp[unsafe_offset=b * MODEL_BODY_SIZE + BODY_IDX_PARENT]),
        )
    wsync()
    comptime for r in range(BODY_ROUNDS):
        var b = lane + r * WARP_SIZE
        if b < NBODY:
            var over = UInt64(1) << UInt64(b)
            var p = Int(bp[unsafe_offset=b * MODEL_BODY_SIZE + BODY_IDX_PARENT])
            while b > 0 and p > 0:
                over |= UInt64(1) << UInt64(p)
                p = Int(bp[unsafe_offset=p * MODEL_BODY_SIZE + BODY_IDX_PARENT])
            anc_sh[b] = over
            var dofs = UInt64(0)
            for j in range(NJOINT):
                var w = rebind[UInt32](joint_sh[j])
                if (over >> UInt64((w >> 16) & 255)) & 1 != 0:
                    var nd = UInt64(joint_ndof(Int(w & 255)))
                    dofs |= ((UInt64(1) << nd) - 1) << UInt64((w >> 8) & 255)
            dofs_sh[b] = dofs

    # ── 1: the rest of the step, backward ───────────────────────────────────
    wsync()
    _warp_matvec[DTYPE, NV, BATCH, True](env, lane, M, a_sh, Ma_sh)
    comptime if DAMPED:
        # `t = a_adv = (M + h B)^-1 M a`
        load_tri[DTYPE, NV, BATCH, True](env, lane, M, L_sh)
        wsync()
        for j in range(lane, NJOINT, WARP_SIZE):
            var w = rebind[UInt32](joint_sh[j])
            var adr = Int((w >> 8) & 255)
            for d in range(adr, adr + joint_ndof(Int(w & 255))):
                var e = tri_word(d, d)
                L_sh[e] = sh(L_sh, e) + h * jp[
                    unsafe_offset=j * MODEL_JOINT_SIZE + JOINT_IDX_DAMPING
                ]
        wsync()
        clamped = warp_chol_factor[NV](L_sh, lane)
        warp_chol_solve[NV, False](L_sh, Ma_sh, t_sh, lane, lane)
    # the velocity the position was moved with
    for d in range(lane, NV, WARP_SIZE):
        var adv = sh(a_sh, d)
        comptime if DAMPED:
            adv = sh(t_sh, d)
        y_sh[d] = sh(v_sh, d) + h * adv
        comptime if DAMPED:
            t_sh[d] = adv - sh(a_sh, d)
    wsync()
    for j in range(lane, NJOINT, WARP_SIZE):
        var w = rebind[UInt32](joint_sh[j])
        joint_integrate_vjp(
            Int(w & 255), Int((w >> 8) & 255), h, y_sh.unsafe_ptr(), gq_sh.unsafe_ptr(),
            iq_sh.unsafe_ptr(), iv_sh.unsafe_ptr(),
        )
    wsync()
    for d in range(lane, NV, WARP_SIZE):
        iv_sh[d] = sh(iv_sh, d) + sh(gv_sh, d)
        y_sh[d] = h * sh(iv_sh, d)
    wsync()
    comptime if DAMPED:
        warp_chol_solve[NV, False](L_sh, y_sh, y_sh, lane, lane)

    # ── 2: down, but for `P`: `lam` is 0 here ───────────────────────────────
    var world = Up.world(
        mp[unsafe_offset=MODEL_META_IDX_GRAVITY_X],
        mp[unsafe_offset=MODEL_META_IDX_GRAVITY_Y],
        mp[unsafe_offset=MODEL_META_IDX_GRAVITY_Z],
    )
    comptime for r in range(BODY_ROUNDS):
        var b = lane + r * WARP_SIZE
        if b < NBODY:
            var over = rebind[UInt64](anc_sh[b])
            var up = world
            for j in range(NJOINT):
                var w = rebind[UInt32](joint_sh[j])
                if (over >> UInt64((w >> 16) & 255)) & 1 != 0:
                    up = up.through_joint(
                        Int(w & 255), Int((w >> 8) & 255), cdof_sh.unsafe_ptr(),
                        lam_sh.unsafe_ptr(), v_sh.unsafe_ptr(), a_sh.unsafe_ptr(), y_sh.unsafe_ptr(), t_sh.unsafe_ptr(),
                    )
            up.store(up_sh.unsafe_ptr(), NBODY, b)

    # ── 3: `H`, and `lam = H^-1 M y` ────────────────────────────────────────
    load_tri[DTYPE, NV, BATCH, True](env, lane, M, L_sh)
    comptime if DAMPED:
        _warp_matvec[DTYPE, NV, BATCH, True](env, lane, M, y_sh, gq_sh)
    else:  # `y` was not divided by `M`
        for d in range(lane, NV, WARP_SIZE):
            gq_sh[d] = sh(y_sh, d)
    wsync()
    var force = ZERO  # the largest
    var n_limits = ZERO
    for j in range(lane, NJOINT, WARP_SIZE):
        var r = j * MODEL_JOINT_SIZE
        var d = Int(jp[unsafe_offset=r + JOINT_IDX_DOF_ADR])
        for side in range(2):
            var l = joint_limit(
                jp.unsafe_offset(r), side,
                _row(qpos, env)[
                    unsafe_offset=Int(jp[unsafe_offset=r + JOINT_IDX_QPOS_ADR])
                ],
                rebind[S](dof_invweight0[d]), mp,
            )
            if l.on:
                var res = l.residual(sh(v_sh, d), sh(a_sh, d))
                if res < 0:
                    var D = l.law.weight * l.inv_diag
                    var e = tri_word(d, d)
                    L_sh[e] = sh(L_sh, e) + D
                    force = max(force, -D * res)
                    n_limits += 1
    wsync()
    var rows = acc_sh.unsafe_ptr().unsafe_offset(_HCHUNK * HW)
    for c0 in range(0, nc, _HCHUNK):
        var c = c0 + lane
        if c < nc:
            # what a contact has once: its point from each body's centre, its
            # curvature there, its bodies (a negative first one: it does not
            # push)
            var o = lane * HW
            var rec = cp.unsafe_offset(c * CONTACT_SIZE)
            acc_sh[o + 6] = S(-1)
            if contact_kind(rec, ELLIPTIC) == CONTACT_ROWS:
                var a = contact_body(rec, 0)
                var b = contact_body(rec, 1)
                var con = contact_from_record(
                    rec, ELLIPTIC, _com(a, bp, com), _com(b, bp, com), wp, mp
                )
                var ua = Up.load(up_sh.unsafe_ptr(), NBODY, a)
                var ub = Up.load(up_sh.unsafe_ptr(), NBODY, b)
                var v = ua.v.at(con.xa) - ub.v.at(con.xb)
                var acc = ua.r.at(con.xa) - ub.r.at(con.xb)
                var vw = ua.v.w() - ub.v.w()
                var aw = ua.r.w() - ub.r.w()
                force = max(force, con.find_active[ELLIPTIC](v, acc, vw, aw))
                if con.active != 0:
                    var k = con.curvature[ELLIPTIC](v, acc, vw, aw)
                    comptime if ELLIPTIC:
                        acc_sh[o + 14] = k.e
                        comptime for i in range(3):
                            acc_sh[o + 15 + i] = k.c[i]
                            acc_sh[o + 18 + i] = con.n[i]
                    comptime for i in range(3):
                        acc_sh[o + i] = k.d[i]
                        acc_sh[o + 3 + i] = k.o[i]
                        acc_sh[o + 8 + i] = con.xa[i]
                        acc_sh[o + 11 + i] = con.xb[i]
                    acc_sh[o + 6] = S(a)
                    acc_sh[o + 7] = S(b)
        wsync()
        for i in range(min(_HCHUNK, nc - c0)):
            var o = i * HW
            if sh(acc_sh, o + 6) < 0:
                continue
            var on_a = rebind[UInt64](dofs_sh[Int(sh(acc_sh, o + 6))])
            var on_b = rebind[UInt64](dofs_sh[Int(sh(acc_sh, o + 7))])
            var support = on_a ^ on_b
            var nd = Int(pop_count(support))
            # the point's motion in each dof of the support, and `D` times it
            comptime for s in range(SLOTS):
                var d = lane + s * WARP_SIZE
                if d < NV and (support >> UInt64(d)) & 1 != 0:
                    var k = Int(
                        pop_count(support & ((UInt64(1) << UInt64(d)) - 1))
                    )
                    var first = (on_a >> UInt64(d)) & 1 != 0
                    var x = o + (8 if first else 11)
                    var s_d = Sp[DTYPE].load(cdof_sh.unsafe_ptr(), d)
                    var u = s_d.at(
                        V3[DTYPE](
                            sh(acc_sh, x), sh(acc_sh, x + 1),
                            sh(acc_sh, x + 2),
                        )
                    )
                    if not first:
                        u = -u
                    var xy = sh(acc_sh, o + 3)
                    var xz = sh(acc_sh, o + 4)
                    var yz = sh(acc_sh, o + 5)
                    var du = V3[DTYPE](
                        sh(acc_sh, o) * u[0] + xy * u[1] + xz * u[2],
                        xy * u[0] + sh(acc_sh, o + 1) * u[1] + yz * u[2],
                        xz * u[0] + yz * u[1] + sh(acc_sh, o + 2) * u[2],
                    )
                    comptime if ELLIPTIC:
                        var spin = dot3(
                            s_d.w(),
                            V3[DTYPE](
                                sh(acc_sh, o + 18), sh(acc_sh, o + 19),
                                sh(acc_sh, o + 20),
                            ),
                        )
                        if not first:
                            spin = -spin
                        var c = V3[DTYPE](
                            sh(acc_sh, o + 15), sh(acc_sh, o + 16),
                            sh(acc_sh, o + 17),
                        )
                        du += c * spin
                        rows[unsafe_offset=k * ROW + 6] = spin
                        rows[unsafe_offset=k * ROW + 7] = (
                            dot3(c, u) + sh(acc_sh, o + 14) * spin
                        )
                    comptime for i in range(3):
                        rows[unsafe_offset=k * ROW + i] = u[i]
                        rows[unsafe_offset=k * ROW + 3 + i] = du[i]
                    ints_sh[k] = Int32(d)
            wsync()
            for pr in range(lane, nd * (nd + 1) // 2, WARP_SIZE):
                var i1 = tri_row_of(pr)
                var i2 = pr - i1 * (i1 + 1) // 2
                var r1 = rows.unsafe_offset(i1 * ROW)
                var r2 = rows.unsafe_offset(i2 * ROW)
                var u1 = Sp[DTYPE].load(r1, 0)
                var u2 = Sp[DTYPE].load(r2, 0)
                var both = u1.a0 * u2.l0 + u1.a1 * u2.l1 + u1.a2 * u2.l2
                comptime if ELLIPTIC:
                    both += r1[unsafe_offset=6] * r2[unsafe_offset=7]
                var e = tri_word(
                    Int(rebind[Int32](ints_sh[i1])),
                    Int(rebind[Int32](ints_sh[i2])),
                )
                L_sh[e] = sh(L_sh, e) + both
            wsync()
    var bad = warp_chol_factor[NV](L_sh, lane)
    clamped = clamped or bad
    warp_chol_solve[NV, False](L_sh, gq_sh, lam_sh, lane, lane)

    # ── 4: down for `P`, and each body's own terms ──────────────────────────
    comptime for r in range(BODY_ROUNDS):
        var b = lane + r * WARP_SIZE
        if b < NBODY:
            var over = rebind[UInt64](dofs_sh[b])
            var up = Up.load(up_sh.unsafe_ptr(), NBODY, b)
            up.p = Sp[DTYPE].zero()
            for d in range(NV):
                if (over >> UInt64(d)) & 1 != 0:
                    up.p = up.p + Sp[DTYPE].load(cdof_sh.unsafe_ptr(), d) * sh(lam_sh, d)
            up.p.store(up_sh.unsafe_ptr(), UP_P * NBODY + b)
            var I = body_inertia(
                b, bp, _row(xquat, env), _row(xipos, env), com
            )
            comptime if LANE_MASS:
                I = I.times(_lane_scale(env, b, lane_mass))
            body_terms(up, I, acc_sh.unsafe_ptr(), NBODY, b)
    wsync()

    # ── 5: the contacts' pushes ─────────────────────────────────────────────
    var n_contacts = ZERO
    var n_pairs = ZERO
    var n_unknown = ZERO
    for c0 in range(0, nc, _PCHUNK):
        var c = c0 + lane
        if lane < _PCHUNK:
            ints_sh[2 * lane] = 0
            ints_sh[2 * lane + 1] = 0
        if lane < _PCHUNK and c < nc:
            var rec = cp.unsafe_offset(c * CONTACT_SIZE)
            var kind = contact_kind(rec, ELLIPTIC)
            if kind == CONTACT_ROWS:
                var a = contact_body(rec, 0)
                var b = contact_body(rec, 1)
                var con = contact_from_record(
                    rec, ELLIPTIC, _com(a, bp, com), _com(b, bp, com), wp, mp
                )
                var ua = Up.load(up_sh.unsafe_ptr(), NBODY, a)
                var ub = Up.load(up_sh.unsafe_ptr(), NBODY, b)
                _ = con.find_active[ELLIPTIC](
                    ua.v.at(con.xa) - ub.v.at(con.xb),
                    ua.r.at(con.xa) - ub.r.at(con.xb),
                    ua.v.w() - ub.v.w(), ua.r.w() - ub.r.w(),
                )
                if con.active != 0:
                    var p = 1 + Int(
                        _row(stage, env)[unsafe_offset=WP_STAGE_PAIR + c]
                    )
                    var g1 = Int(rebind[S](table[p, 0]))
                    var g2 = Int(rebind[S](table[p, 1]))
                    if geom_body(g1, gp) != a:
                        var g = g1
                        g1 = g2
                        g2 = g
                    if contact_geometry[DTYPE, BOXES, KNOWN_PAIR=True](
                        con, rec,
                        geom_pose[DTYPE, BOXES](
                            g1, gp, _row(xpos, env), _row(xquat, env)
                        ),
                        geom_pose[DTYPE, BOXES](
                            g2, gp, _row(xpos, env), _row(xquat, env)
                        ),
                    ):
                        var f = con.vjp[ELLIPTIC](
                            ua.p, ua.v, ua.r, ub.p, ub.v, ub.r
                        )
                        _store_pushes(f[0], L_sh.unsafe_ptr(), 2 * lane)
                        _store_pushes(f[1], L_sh.unsafe_ptr(), 2 * lane + 1)
                        ints_sh[2 * lane] = Int32(a)
                        ints_sh[2 * lane + 1] = Int32(b)
                        n_contacts += 1
                        if a > 0 and b > 0:
                            n_pairs += 1
                    else:
                        n_unknown += 1
            elif kind != CONTACT_APART:
                n_unknown += 1
        wsync()
        comptime for r in range(BODY_ROUNDS):
            var b = lane + r * WARP_SIZE
            if b >= 1 and b < NBODY:
                for i in range(2 * _PCHUNK):
                    if Int(rebind[Int32](ints_sh[i])) == b:
                        add_pushes(
                            acc_sh.unsafe_ptr(), NBODY, b, _load_pushes(L_sh.unsafe_ptr(), i)
                        )
        wsync()

    # ── 6: up. A round reads bodies numbered from its own on, which the rounds
    #    before it have not touched ────────────────────────────────────────────
    comptime for r in range(BODY_ROUNDS):
        var b = lane + r * WARP_SIZE
        var sums = Array[Sp[DTYPE], NDOWN](fill=Sp[DTYPE].zero())
        if b < NBODY:
            for i in range(b, NBODY):
                if (rebind[UInt64](anc_sh[i]) >> UInt64(b)) & 1 != 0:
                    comptime for k in range(NDOWN):
                        sums[k] = sums[k] + Sp[DTYPE].load(
                            acc_sh.unsafe_ptr(), k * NBODY + i
                        )
        wsync()
        if b < NBODY:
            comptime for k in range(NDOWN):
                sums[k].store(acc_sh.unsafe_ptr(), k * NBODY + b)
        wsync()

    # ── 7: each joint ───────────────────────────────────────────────────────
    var worst = ZERO
    var nan = ZERO
    for j in range(lane, NJOINT, WARP_SIZE):
        var w = rebind[UInt32](joint_sh[j])
        var jt = Int(w & 255)
        var adr = Int((w >> 8) & 255)
        var b = Int((w >> 16) & 255)
        var up = Up.load(up_sh.unsafe_ptr(), NBODY, Int(w >> 24))
        # the joints before it on the same body
        var j0 = j
        while j0 > 0 and Int(
            (rebind[UInt32](joint_sh[j0 - 1]) >> 16) & 255
        ) == b:
            j0 -= 1
        for i in range(j0, j):
            var wi = rebind[UInt32](joint_sh[i])
            up = up.through_joint(
                Int(wi & 255), Int((wi >> 8) & 255), cdof_sh.unsafe_ptr(), lam_sh.unsafe_ptr(),
                v_sh.unsafe_ptr(), a_sh.unsafe_ptr(), y_sh.unsafe_ptr(), t_sh.unsafe_ptr(),
            )
        _ = joint_vjp(
            jt, adr, b, up, cdof_sh.unsafe_ptr(), lam_sh.unsafe_ptr(), v_sh.unsafe_ptr(), a_sh.unsafe_ptr(),
            y_sh.unsafe_ptr(), t_sh.unsafe_ptr(), acc_sh.unsafe_ptr(), NBODY, gq_sh.unsafe_ptr(), gv_sh.unsafe_ptr(),
        )
        var r = j * MODEL_JOINT_SIZE
        var qa = Int(jp[unsafe_offset=r + JOINT_IDX_QPOS_ADR])
        var q = _row(qpos, env)[unsafe_offset=qa]
        var k = jp[unsafe_offset=r + JOINT_IDX_STIFFNESS]
        var damp = jp[unsafe_offset=r + JOINT_IDX_DAMPING]
        # the step's equation at this joint: the inverse dynamics and the
        # contacts are the sum `F` under it, on its axis
        var F = Sp[DTYPE].load(acc_sh.unsafe_ptr(), DOWN_F * NBODY + b)
        var push = ZERO
        for side in range(2):
            var l = joint_limit(
                jp.unsafe_offset(r), side, q, rebind[S](dof_invweight0[adr]),
                mp,
            )
            if l.on:
                var res = l.residual(sh(v_sh, adr), sh(a_sh, adr))
                if res < 0:
                    var g = limit_vjp(
                        l.sign, l.law, l.inv_diag, sh(lam_sh, adr),
                        sh(v_sh, adr), sh(a_sh, adr),
                    )
                    gq_sh[adr] = sh(gq_sh, adr) + g[0]
                    gv_sh[adr] = sh(gv_sh, adr) + g[1]
                    push += l.sign * l.law.weight * l.inv_diag * res
        for d in range(adr, adr + joint_ndof(jt)):
            var lam = sh(lam_sh, d)
            var dq = sh(gq_sh, d)
            var spring = ZERO
            if k > 0:
                dq += k * lam
                spring = k * (q - jp[unsafe_offset=r + JOINT_IDX_SPRINGREF])
            _row(g_q, env)[unsafe_offset=d] = sh(iq_sh, d) - dq
            _row(g_v, env)[unsafe_offset=d] = sh(iv_sh, d) - (
                sh(gv_sh, d) + damp * lam
            )
            _row(g_tau, env)[unsafe_offset=d] = lam
            var tau = _row(qfrc, env)[unsafe_offset=d]
            var left = (
                Sp[DTYPE].load(cdof_sh.unsafe_ptr(), d).dot(F)
                + jp[unsafe_offset=r + JOINT_IDX_ARMATURE] * sh(a_sh, d)
                + push + damp * sh(v_sh, d) + spring - tau
            )
            force = max(force, max(abs(tau), abs(sh(Ma_sh, d))))
            worst = max(worst, abs(left))
            if not (left == left and dq == dq and lam == lam):
                nan += 1
    var largest = max(_wmax(force), S(1e-6))
    var residual = _wmax(worst) / largest
    if wsum(nan) > 0:
        residual = S(_VJP_NAN)
    var st = _row(stats, env)
    var counts = (
        wsum(n_contacts), wsum(n_limits), wsum(n_pairs), wsum(n_unknown),
    )
    if lane == 0:
        st[unsafe_offset=VJP_RESIDUAL] = residual
        st[unsafe_offset=VJP_CONTACTS] = counts[0]
        st[unsafe_offset=VJP_LIMITS] = counts[1]
        st[unsafe_offset=VJP_PAIRS] = counts[2]
        st[unsafe_offset=VJP_UNKNOWN] = counts[3]
        st[unsafe_offset=VJP_CLAMPED] = S(1) if clamped else ZERO


@always_inline
def _store_pushes[
    DTYPE: DType, AS: AddressSpace, //
](f: Pushes[DTYPE], p: AnyPtr[DTYPE, AS], i: Int):
    f.p.store(p, 4 * i)
    f.v.store(p, 4 * i + 1)
    f.a.store(p, 4 * i + 2)
    f.k.store(p, 4 * i + 3)


@always_inline
def _load_pushes[
    DTYPE: DType, AS: AddressSpace, //
](p: AnyPtr[DTYPE, AS], i: Int) -> Pushes[DTYPE]:
    return Pushes[DTYPE](
        Sp[DTYPE].load(p, 4 * i), Sp[DTYPE].load(p, 4 * i + 1),
        Sp[DTYPE].load(p, 4 * i + 2), Sp[DTYPE].load(p, 4 * i + 3),
    )


def euler_vjp_warp_refusal[
    DTYPE: DType, D: DimsLike
](m: Model[DTYPE, D]) -> String:
    """Why the device cannot take this model backward, or nothing."""
    var why = euler_vjp_refusal(m)
    if why.byte_length() > 0:
        return why
    if not newton_warp_takes(m):
        return "a model whose step is not on the one-warp kernels, or a device that is not NVIDIA's"
    return ""


struct EulerTape[DTYPE: DType, D: DimsLike, BATCH: Int, STEPS: Int](Movable):
    """What the backward pass needs of `STEPS` steps, on the device: `nq + 3 nv`
    numbers a world and a step (141 on the G1). `before(k, ...)`, the
    integrator's step, `after(k, ...)`."""

    var qpos: TensorImpl[Self.DTYPE]  # [STEPS, BATCH, nq]
    var qvel: TensorImpl[Self.DTYPE]  # [STEPS, BATCH, nv], as the next two
    var qfrc: TensorImpl[Self.DTYPE]
    var qacc: TensorImpl[Self.DTYPE]  # the constraint solver's

    def __init__(out self, ctx: DeviceContext[]) raises:
        comptime T = TensorImpl[Self.DTYPE]
        comptime N = Self.STEPS * Self.BATCH
        self.qpos = T.alloc_gpu(ctx, N * Self.D.NQ)
        self.qvel = T.alloc_gpu(ctx, N * Self.D.NV)
        self.qfrc = T.alloc_gpu(ctx, N * Self.D.NV)
        self.qacc = T.alloc_gpu(ctx, N * Self.D.NV)

    @staticmethod
    def _put(
        mut to: TensorImpl[Self.DTYPE], k: Int, n: Int,
        mut field: TensorImpl[Self.DTYPE], ctx: DeviceContext[],
    ) raises:
        if k < 0 or k >= Self.STEPS:
            raise Error("EulerTape: step " + String(k) + " of " + String(Self.STEPS))
        ctx.enqueue_copy(
            to.dev.value().create_sub_buffer[Self.DTYPE](k * n, n),
            field.dev.value().create_sub_buffer[Self.DTYPE](0, n),
        )

    def before(
        mut self, k: Int, mut d: Data[Self.DTYPE, Self.D, Self.BATCH],
        ctx: DeviceContext[],
    ) raises:
        """The state and the forces, when `Data.qfrc` has them."""
        comptime NV = Self.BATCH * Self.D.NV
        Self._put(self.qpos, k, Self.BATCH * Self.D.NQ, d.qpos, ctx)
        Self._put(self.qvel, k, NV, d.qvel, ctx)
        Self._put(self.qfrc, k, NV, d.qfrc, ctx)

    def after(
        mut self, k: Int, mut d: Data[Self.DTYPE, Self.D, Self.BATCH],
        ctx: DeviceContext[],
    ) raises:
        """The accelerations: `qacc_warmstart`, NOT `qacc`, which has the
        implicit damping."""
        Self._put(
            self.qacc, k, Self.BATCH * Self.D.NV, d.qacc_warmstart, ctx
        )


struct EulerVJPWarp[
    DTYPE: DType, D: DimsLike, BATCH: Int, LANE_DR: Bool = False,
    BOXES: Bool = False, ELLIPTIC: Bool = False, LANE_MASS: Bool = False,
](Movable):
    """Owns the cotangents, on the device. `g_q` (in the dofs' directions) and
    `g_v` are the state's: a loss writes them, each `vjp` moves them back one
    step, and what the forces read of the state is added between two. `g_tau`
    is that of `Data.qfrc`, written."""

    var g_q: TensorImpl[Self.DTYPE]  # [BATCH, nv], as the next two
    var g_v: TensorImpl[Self.DTYPE]
    var g_tau: TensorImpl[Self.DTYPE]
    var stats: TensorImpl[Self.DTYPE]  # [BATCH, VJP_STATS], the last `vjp`'s

    var scratch: DynamicsScratch[Self.DTYPE, Self.D, Self.BATCH]
    var wpairs: WarpPairs[Self.DTYPE]

    def __init__(out self, ctx: DeviceContext[]) raises:
        comptime T = TensorImpl[Self.DTYPE]
        comptime N = Self.BATCH * Self.D.NV
        self.g_q = T.alloc_gpu(ctx, N)
        self.g_v = T.alloc_gpu(ctx, N)
        self.g_tau = T.alloc_gpu(ctx, N)
        self.stats = T.alloc_gpu(ctx, Self.BATCH * VJP_STATS)
        self.scratch = DynamicsScratch[Self.DTYPE, Self.D, Self.BATCH]()
        self.scratch.upload_all(ctx)
        self.wpairs = WarpPairs[Self.DTYPE]()

    def vjp[
        STEPS: Int, //
    ](
        mut self,
        mut tape: EulerTape[Self.DTYPE, Self.D, Self.BATCH, STEPS], k: Int,
        mut work: Data[Self.DTYPE, Self.D, Self.BATCH],
        mut m: Model[Self.DTYPE, Self.D],
        ctx: DeviceContext[],
    ) raises where Self.DTYPE.is_floating_point():
        """Step `k` of the tape, backward. `work`: its `qpos`, poses, contacts
        and staging slab are OVERWRITTEN; the `Data` that is being stepped will
        do if the window is over and its `qpos` is put back."""
        comptime DT = Self.DTYPE
        comptime B = Self.BATCH
        var why = euler_vjp_warp_refusal(m)
        if why.byte_length() > 0:
            raise Error("EulerVJPWarp: not differentiated yet: " + why)
        if k < 0 or k >= STEPS:
            raise Error("EulerVJPWarp: the tape has no step " + String(k))
        if not self.wpairs.ready[Self.D](work.dims, m, ctx):
            raise Error(
                "EulerVJPWarp: not differentiated yet: a pair of geoms that are"
                " not planes, spheres, capsules or boxes, or two boxes"
            )
        if self.wpairs.boxes and not Self.BOXES:
            raise Error(
                "EulerVJPWarp: this model has a box that can touch something:"
                " build EulerVJPWarp with BOXES=True"
            )
        if (
            Int(m.meta.data[MODEL_META_IDX_CONE]) == ConeType.ELLIPTIC
        ) != Self.ELLIPTIC:
            raise Error(
                "EulerVJPWarp: this model has the "
                + ("pyramidal" if Self.ELLIPTIC else "elliptic")
                + " cone: build EulerVJPWarp with ELLIPTIC="
                + ("False" if Self.ELLIPTIC else "True")
            )
        comptime NQ = B * Self.D.NQ
        comptime NV = B * Self.D.NV
        ctx.enqueue_copy(
            work.qpos.dev.value().create_sub_buffer[DT](0, NQ),
            tape.qpos.dev.value().create_sub_buffer[DT](k * NQ, NQ),
        )
        kinematics_warp[DT, Self.D, B, Self.LANE_DR](work, m, self.scratch, ctx)
        mass_matrix_warp[DT, Self.D, B, True](work, m, self.scratch, ctx)
        comptime if Self.LANE_MASS:
            apply_lane_mass_M["gpu", DT, Self.D, B, True](
                work, m, self.scratch, ctx
            )
        detect_contacts_pairs_warp[DT, Self.D, B, KEEP_PAIR=True](
            work, m, self.wpairs, ctx
        )
        comptime if Self.LANE_DR:
            apply_lane_friction["gpu", DT, Self.D, B](work, ctx)
        if (
            m.meta.data[MODEL_META_IDX_EULERDAMP_DISABLED] == 0
            and any_joint_damped(m)
        ):
            self._launch[True](tape, k, work, m, ctx)
        else:
            self._launch[False](tape, k, work, m, ctx)

    def _launch[
        DAMPED: Bool, STEPS: Int
    ](
        mut self,
        mut tape: EulerTape[Self.DTYPE, Self.D, Self.BATCH, STEPS], k: Int,
        mut work: Data[Self.DTYPE, Self.D, Self.BATCH],
        mut m: Model[Self.DTYPE, Self.D],
        ctx: DeviceContext[],
    ) raises where Self.DTYPE.is_floating_point():
        comptime B = Self.BATCH
        comptime NQ = Self.D.NQ
        comptime NV = Self.D.NV
        comptime NB = Self.D.NBODY
        comptime NG = Self.D.NGEOM
        comptime MC = Self.D.MAX_CONTACTS
        comptime assert NV <= 64 and NB <= 64 and Self.D.NJOINT <= 64, (
            "EulerVJPWarp: bodies and dofs are bits of 64"
        )
        ctx.enqueue_function[
            _euler_vjp_warp_kernel[
                Self.DTYPE, NQ, NV, NB, Self.D.NJOINT, NG, MC, B, DAMPED,
                Self.BOXES, Self.ELLIPTIC, Self.LANE_MASS,
            ]
        ](
            tape.qpos.tt_at["gpu", B, NQ](k * B * NQ),
            tape.qvel.tt_at["gpu", B, NV](k * B * NV),
            tape.qfrc.tt_at["gpu", B, NV](k * B * NV),
            tape.qacc.tt_at["gpu", B, NV](k * B * NV),
            self.g_q.tt["gpu", B, NV](),
            self.g_v.tt["gpu", B, NV](),
            self.g_tau.tt["gpu", B, NV](),
            self.stats.tt["gpu", B, VJP_STATS](),
            work.xpos.tt["gpu", B, NB * 3](),
            work.xquat.tt["gpu", B, NB * 4](),
            work.xipos.tt["gpu", B, NB * 3](),
            work.subtree_com.tt["gpu", B, NB * 3](),
            self.scratch.cdof.tt["gpu", B, NV * 6](),
            self.scratch.M.tt["gpu", B, NV * NV](),
            work.contacts.tt["gpu", B, MC * CONTACT_SIZE](),
            work.meta.tt["gpu", B, METADATA_SIZE](),
            work.coll_stage.tt["gpu", B, COLL_STAGE_SLOTS * CONTACT_SIZE](),
            m.bodies.tt["gpu", NB, MODEL_BODY_SIZE](),
            m.joints.tt["gpu", Self.D.NJOINT, MODEL_JOINT_SIZE](),
            m.geoms.tt["gpu", NG, MODEL_GEOM_SIZE](),
            m.meta.tt["gpu", MODEL_META_SIZE](),
            _bw_gpu_view[LANE_MASS=Self.LANE_MASS](work, m),
            work.lane_mass.tt["gpu", B, NB](),
            m.dof_invweight0.tt["gpu", NV](),
            self.wpairs.rows.tt["gpu", warp_pair_cap(NG) + 1, WP_ROW](),
            grid_dim=(B,),
            block_dim=(WARP_SIZE,),
        )

    def check(
        mut self, ctx: DeviceContext[], tolerance: Float64 = 1e-2,
        allowed: Float64 = 0,
    ) raises -> Int:
        """The worlds whose last `vjp` is not to be trusted: a residual over
        `tolerance` (`EulerVJP.vjp` says what that means), a contact left out,
        or a pivot clamped. RAISES when they are more than `allowed` of all.
        This waits for the device."""
        self.stats.download(ctx)
        var bad = 0
        var worst = Float64(0)
        var unknown = 0
        var clamped = 0
        for w in range(Self.BATCH):
            var o = w * VJP_STATS
            var r = Float64(self.stats.data[o + VJP_RESIDUAL])
            var u = Int(self.stats.data[o + VJP_UNKNOWN])
            var c = Int(self.stats.data[o + VJP_CLAMPED])
            if not (r <= tolerance) or u > 0 or c > 0:
                bad += 1
            worst = max(worst, r if r == r else _VJP_NAN)
            unknown += u
            clamped += c
        if Float64(bad) > allowed * Float64(Self.BATCH):
            raise Error(
                "EulerVJPWarp: " + String(bad) + " of " + String(Self.BATCH)
                + " worlds: the largest force left unbalanced is "
                + String(worst) + " of the largest force, " + String(unknown)
                + " contacts have no derivative here, " + String(clamped)
                + " factors had a pivot that was not positive"
            )
        return bad
