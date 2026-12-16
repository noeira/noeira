"""One Euler step, backward, on the host.

    M(q) a = tau - c(q, v) - B v - k (q - ref) - (rows)    the solver
    (M + h B) a_adv = M a                                   the implicit damping
    v' = v + h a_adv                                        q' = q (+) h v'

Given the cotangents of `q'` and `v'`, those of `q`, `v` and `tau`. Backward:
the position update; `(M + h B) y = h g_v'`; `H lam = M y`, with `H = M +` the
active rows' `J' D J`, the Newton solver's matrix at `a`; and the derivative of
`lam . F + y . M (a_adv - a)` (the package's header).

Dense matrices, factored here: this is the reference the device's version will
be checked against, not a fast one.
"""

from std.math import sqrt

from ..collision.broadphase_sap import detect_contacts_auto
from ..collision.collision_primitives import seg_weights
from ..collision.contact_frame import contact_tangent_frame
from ..constants import GEOM_PLANE, GEOM_SPHERE, GEOM_CAPSULE
from ..fields import (
    Data, Model, DynamicsScratch, DimsLike, DYN2, rl2,
)
from ..gpu.constants import (
    MJ_MINMU, META_IDX_NUM_CONTACTS,
    MODEL_BODY_SIZE, BODY_IDX_PARENT, BODY_IDX_ROOTID,
    MODEL_GEOM_SIZE, GEOM_IDX_TYPE, GEOM_IDX_BODY, GEOM_IDX_POS_X,
    GEOM_IDX_POS_Y, GEOM_IDX_POS_Z, GEOM_IDX_QUAT_X, GEOM_IDX_RADIUS,
    GEOM_IDX_HALF_LENGTH,
    CONTACT_SIZE, CONTACT_SPEC_MARGIN_TEST, CONTACT_IDX_BODY_A,
    CONTACT_IDX_BODY_B, CONTACT_IDX_POS_X, CONTACT_IDX_NX, CONTACT_IDX_DIST,
    CONTACT_IDX_INCLUDEMARGIN, CONTACT_IDX_FRICTION, CONTACT_IDX_CONDIM,
    CONTACT_IDX_FRAME_T1_X, CONTACT_IDX_SOLREF_0, CONTACT_IDX_SOLIMP_0,
    MODEL_JOINT_SIZE, MODEL_META_IDX_TIMESTEP, MODEL_META_IDX_GRAVITY_X,
    MODEL_META_IDX_GRAVITY_Y, MODEL_META_IDX_GRAVITY_Z,
    MODEL_META_IDX_EULERDAMP_DISABLED, MODEL_META_IDX_DENSITY,
    MODEL_META_IDX_VISCOSITY, MODEL_META_IDX_NGRAVCOMP,
    MODEL_META_IDX_IMPRATIO, MODEL_META_IDX_CONE,
    MODEL_META_IDX_SOLREF_LIMIT_0, MODEL_META_IDX_SOLREF_LIMIT_1,
    JOINT_IDX_TYPE, JOINT_IDX_BODY_ID, JOINT_IDX_DOF_ADR, JOINT_IDX_QPOS_ADR,
    JOINT_IDX_DAMPING, JOINT_IDX_STIFFNESS, JOINT_IDX_FRICTIONLOSS,
    JOINT_IDX_RANGE_MIN, JOINT_IDX_RANGE_MAX, JOINT_IDX_MARGIN,
    JOINT_IDX_SOLREF_LIMIT_0, JOINT_IDX_SOLREF_LIMIT_1,
    JOINT_IDX_SOLIMP_LIMIT_0,
)
from ..types import ConeType
from ..joint_types import JNT_FREE, JNT_BALL, JNT_HINGE, JNT_SLIDE, joint_ndof
from ..kinematics.forward_kinematics import forward_kinematics
from ..kinematics.quat_math import gpu_quat_rotate
from ..dynamics.subtree_com import compute_subtree_com
from ..dynamics.cdof import compute_cdof
from ..dynamics.mass_matrix import compute_mass_matrix
from ..dynamics.rne import compute_bias_forces_rne
from ..integrator.euler import (
    _armature_env, _fnet_passive_env, any_joint_damped,
)
from noeira.nn.core.ptr import mptr
from .integrate import integrate_vjp
from .rows import Contact, RowLaw, row_law, limit_vjp
from .smooth import smooth_vjp, SMOOTH_WS_PER_BODY
from .spatial import Sp, V3, dot3, cross3


def euler_vjp_refusal[
    DTYPE: DType, D: DimsLike
](m: Model[DTYPE, D]) -> String:
    """What this model has that `EulerVJP` does not differentiate yet, or
    nothing. Contacts depend on the state: `EulerVJP.vjp` checks those."""
    if m.dims.get_nequality() > 0:
        return "equality constraints"
    if m.dims.get_ntendon() > 0:
        return "tendons"
    if (
        m.meta.data[MODEL_META_IDX_DENSITY] > 0
        or m.meta.data[MODEL_META_IDX_VISCOSITY] > 0
    ):
        return "fluid forces"
    if m.meta.data[MODEL_META_IDX_NGRAVCOMP] > 0:
        return "gravity compensation"
    for j in range(m.dims.get_njoint()):
        var r = j * MODEL_JOINT_SIZE
        if m.joints.data[r + JOINT_IDX_FRICTIONLOSS] != 0:
            return "dry friction in a joint"
        var jt = Int(m.joints.data[r + JOINT_IDX_TYPE])
        if m.joints.data[r + JOINT_IDX_STIFFNESS] != 0 and (
            jt == JNT_FREE or jt == JNT_BALL
        ):
            return "a spring on a ball or a free joint"
    return ""


def _factor[
    DTYPE: DType
](n: Int, A: List[Scalar[DTYPE]], mut L: List[Scalar[DTYPE]]) raises where (
    DTYPE.is_floating_point()
):
    """`A = L L'`, dense, from `A`'s lower triangle."""
    for j in range(n):
        for i in range(j, n):
            var s = A[i * n + j]
            for k in range(j):
                s -= L[i * n + k] * L[j * n + k]
            if i == j:
                if not (s > 0):
                    raise Error("EulerVJP: a matrix is not positive definite")
                L[j * n + j] = sqrt(s)
            else:
                L[i * n + j] = s / L[j * n + j]


def _solve[
    DTYPE: DType
](n: Int, L: List[Scalar[DTYPE]], mut x: List[Scalar[DTYPE]]):
    """`L L' x = x`, in place."""
    for i in range(n):
        var s = x[i]
        for k in range(i):
            s -= L[i * n + k] * x[k]
        x[i] = s / L[i * n + i]
    for i in range(n - 1, -1, -1):
        var s = x[i]
        for k in range(i + 1, n):
            s -= L[k * n + i] * x[k]
        x[i] = s / L[i * n + i]


@fieldwise_init
struct _Limit[DTYPE: DType](ImplicitlyCopyable, Movable):
    var dof: Int
    var sign: Scalar[Self.DTYPE]
    var inv_diag: Scalar[Self.DTYPE]
    var law: RowLaw[Self.DTYPE]


struct EulerVJP[DTYPE: DType, D: DimsLike](Movable):
    """Owns the workspace and the three results, `nv` numbers each."""

    comptime V = List[Scalar[Self.DTYPE]]

    var g_q: Self.V  # in the dofs' directions
    var g_v: Self.V
    var g_tau: Self.V  # of `Data.qfrc`; also `lam`
    # what the last `vjp` met
    var n_contacts: Int  # with an active row
    var n_limits: Int
    var residual: Scalar[Self.DTYPE]

    var scratch: DynamicsScratch[Self.DTYPE, Self.D, 1]
    var contacts: List[Contact[Self.DTYPE]]
    var limits: List[_Limit[Self.DTYPE]]
    var M: Self.V
    var L: Self.V
    var a: Self.V
    var t: Self.V  # a_adv - a
    var v_new: Self.V
    var y: Self.V
    var i_q: Self.V
    var i_v: Self.V
    var ws: Self.V

    def __init__(out self, dims: Self.D) raises:
        var nv = dims.get_nv()
        self.scratch = DynamicsScratch[Self.DTYPE, Self.D, 1](dims)
        self.contacts = List[Contact[Self.DTYPE]]()
        self.limits = List[_Limit[Self.DTYPE]]()
        self.n_contacts = 0
        self.n_limits = 0
        self.residual = 0
        self.g_q = Self.V(length=nv, fill=0)
        self.g_v = Self.V(length=nv, fill=0)
        self.g_tau = Self.V(length=nv, fill=0)
        self.M = Self.V(length=nv * nv, fill=0)
        self.L = Self.V(length=nv * nv, fill=0)
        self.a = Self.V(length=nv, fill=0)
        self.t = Self.V(length=nv, fill=0)
        self.v_new = Self.V(length=nv, fill=0)
        self.y = Self.V(length=nv, fill=0)
        self.i_q = Self.V(length=nv, fill=0)
        self.i_v = Self.V(length=nv, fill=0)
        self.ws = Self.V(
            length=dims.get_nbody() * SMOOTH_WS_PER_BODY, fill=0
        )

    def vjp(
        mut self,
        mut d: Data[Self.DTYPE, Self.D, 1],
        mut m: Model[Self.DTYPE, Self.D],
        solver_qacc: List[Scalar[Self.DTYPE]],
        g_q_new: List[Scalar[Self.DTYPE]],
        g_v_new: List[Scalar[Self.DTYPE]],
        constraints: Bool = True,
        tolerance: Float64 = 1e-7 if Self.DTYPE == DType.float64 else 1e-2,
    ) raises where Self.DTYPE.is_floating_point():
        """`d`: `qpos`, `qvel` and `qfrc` as they were BEFORE the step; its
        poses and contacts are rewritten. `solver_qacc`: the constraint
        solver's accelerations, which the step leaves in
        `Data.qacc_warmstart` (NOT `Data.qacc`, which has the implicit
        damping). `g_q_new` (in the dofs' directions, `nv`) and `g_v_new`: the
        cotangents of the state after it. `constraints=False`: a step taken
        without any contact or limit.

        RAISES unless those accelerations solve the step's equations as they
        are written here. That is the check that nothing is missing from the
        derivative, and that the solver had converged: the gradient at
        another point than the solution is wrong without looking so.
        `tolerance`: the largest force left unbalanced, over the largest force.
        A model that gives its solver few iterations (the mjlab G1: 10) goes
        past the default in float64; a caller that accepts it says so."""
        comptime DT = Self.DTYPE
        var why = euler_vjp_refusal(m)
        if why.byte_length() > 0:
            raise Error("EulerVJP: not differentiated yet: " + why)
        ref dm = d.dims
        var nv = dm.get_nv()
        var njoint = dm.get_njoint()
        if len(solver_qacc) < nv or len(g_q_new) < nv or len(g_v_new) < nv:
            raise Error("EulerVJP: qacc and the cotangents have nv numbers each")
        var h = m.meta.data[MODEL_META_IDX_TIMESTEP]

        # ── the step's matrices and forces ──────────────────────────────────
        forward_kinematics["cpu", DT](d, m)
        compute_subtree_com["cpu", DT](d, m)
        compute_cdof["cpu", DT](d, m, self.scratch)
        compute_mass_matrix["cpu", DT, TREEWALK=True](d, m, self.scratch)
        compute_bias_forces_rne["cpu", DT](d, m, self.scratch)
        var rl_nv = rl2(1, nv)
        var joints = m.joints.tt_dyn["cpu", DYN2](rl2(njoint, MODEL_JOINT_SIZE))
        _armature_env[DT](
            0, dm, joints, self.scratch.M.tt_dyn["cpu", DYN2](rl2(1, nv * nv))
        )
        _fnet_passive_env[DT](
            0, dm,
            d.qpos.tt_dyn["cpu", DYN2](rl2(1, dm.get_nq())),
            d.qvel.tt_dyn["cpu", DYN2](rl_nv),
            d.qfrc.tt_dyn["cpu", DYN2](rl_nv),
            joints,
            self.scratch.bias.tt_dyn["cpu", DYN2](rl_nv),
            self.scratch.fnet.tt_dyn["cpu", DYN2](rl_nv),
        )
        for i in range(nv):
            self.a[i] = solver_qacc[i]
            for j in range(i + 1):
                self.M[i * nv + j] = self.scratch.M.data[i * nv + j]
                self.M[j * nv + i] = self.M[i * nv + j]
        var damped = (
            m.meta.data[MODEL_META_IDX_EULERDAMP_DISABLED] == 0
            and any_joint_damped(m)
        )
        var Q = self.M.copy()
        if damped:
            for j in range(njoint):
                var r = j * MODEL_JOINT_SIZE
                var adr = Int(m.joints.data[r + JOINT_IDX_DOF_ADR])
                var nd = joint_ndof(Int(m.joints.data[r + JOINT_IDX_TYPE]))
                for i in range(adr, adr + nd):
                    Q[i * nv + i] += h * m.joints.data[r + JOINT_IDX_DAMPING]

        # ── the rows, the equations' residual, and H ────────────────────────
        var H = self.M.copy()
        var F = Self.V(length=nv, fill=0)  # M a - forces
        var size = Scalar[DT](1e-6)
        for i in range(nv):
            F[i] = -self.scratch.fnet.data[i]
            size = max(size, abs(F[i]))
            for j in range(nv):
                F[i] += self.M[i * nv + j] * self.a[j]
        self.contacts.clear()
        self.limits.clear()
        if constraints:
            self._limits(m, d, h, F, H, size)
            self._contacts(m, d, h, F, H, size)
        self.n_contacts = len(self.contacts)
        self.n_limits = len(self.limits)
        self.residual = 0
        for i in range(nv):
            self.residual = max(self.residual, abs(F[i]) / size)
        if not (self.residual <= Scalar[DT](tolerance)):
            raise Error(
                "EulerVJP: the accelerations do not solve the step's equations"
                " (residual " + String(self.residual) + " of the largest"
                " force): the solver had not converged, a contact found no room"
                " in the buffer, or a force or a constraint of this step is"
                " not written here"
            )

        # ── the rest of the step ────────────────────────────────────────────
        _factor(nv, Q, self.L)
        for i in range(nv):
            var s = Scalar[DT](0)
            for j in range(nv):
                s += self.M[i * nv + j] * self.a[j]
            self.t[i] = s
        _solve(nv, self.L, self.t)
        for i in range(nv):
            self.v_new[i] = d.qvel.data[i] + h * self.t[i]
            self.t[i] -= self.a[i]

        # ── backward ────────────────────────────────────────────────────────
        var jp = mptr(m.joints.data.unsafe_ptr())
        var g_in = g_q_new.copy()
        integrate_vjp[DT](
            njoint, jp, h, mptr(self.v_new.unsafe_ptr()),
            mptr(g_in.unsafe_ptr()), mptr(self.i_q.unsafe_ptr()),
            mptr(self.i_v.unsafe_ptr()),
        )
        _ = g_in^
        for i in range(nv):
            self.i_v[i] += g_v_new[i]
            self.y[i] = h * self.i_v[i]
        _solve(nv, self.L, self.y)
        for i in range(nv):
            var s = Scalar[DT](0)
            for j in range(nv):
                s += self.M[i * nv + j] * self.y[j]
            self.g_tau[i] = s
        _factor(nv, H, self.L)
        _solve(nv, self.L, self.g_tau)
        smooth_vjp[DT](
            dm.get_nbody(), njoint, mptr(m.bodies.data.unsafe_ptr()), jp,
            m.meta.data[MODEL_META_IDX_GRAVITY_X],
            m.meta.data[MODEL_META_IDX_GRAVITY_Y],
            m.meta.data[MODEL_META_IDX_GRAVITY_Z],
            mptr(d.xquat.data.unsafe_ptr()),
            mptr(d.xipos.data.unsafe_ptr()),
            mptr(d.subtree_com.data.unsafe_ptr()),
            mptr(self.scratch.cdof.data.unsafe_ptr()),
            mptr(d.qvel.data.unsafe_ptr()), mptr(self.a.unsafe_ptr()),
            mptr(self.g_tau.unsafe_ptr()), mptr(self.y.unsafe_ptr()),
            mptr(self.t.unsafe_ptr()), len(self.contacts),
            rebind[Pointer[Contact[DT], MutAnyOrigin]](
                self.contacts.unsafe_ptr()
            ),
            mptr(self.ws.unsafe_ptr()),
            mptr(self.g_q.unsafe_ptr()), mptr(self.g_v.unsafe_ptr()),
        )
        for l in self.limits:
            var g = limit_vjp[DT](
                l.sign, l.law, l.inv_diag, self.g_tau[l.dof],
                d.qvel.data[l.dof], self.a[l.dof],
            )
            self.g_q[l.dof] += g[0]
            self.g_v[l.dof] += g[1]
        # the springs and dampers of the joints: F has + B v + k (q - ref)
        for j in range(njoint):
            var r = j * MODEL_JOINT_SIZE
            var k = m.joints.data[r + JOINT_IDX_STIFFNESS]
            var b = m.joints.data[r + JOINT_IDX_DAMPING]
            var adr = Int(m.joints.data[r + JOINT_IDX_DOF_ADR])
            var nd = joint_ndof(Int(m.joints.data[r + JOINT_IDX_TYPE]))
            for i in range(adr, adr + nd):
                if k > 0:
                    self.g_q[i] += k * self.g_tau[i]
                self.g_v[i] += b * self.g_tau[i]
        for i in range(nv):
            self.g_q[i] = self.i_q[i] - self.g_q[i]
            self.g_v[i] = self.i_v[i] - self.g_v[i]

    def _limits(
        mut self, m: Model[Self.DTYPE, Self.D],
        d: Data[Self.DTYPE, Self.D, 1], h: Scalar[Self.DTYPE], mut F: Self.V,
        mut H: Self.V, mut size: Scalar[Self.DTYPE],
    ) where Self.DTYPE.is_floating_point():
        """The joint limits that push: kept, and added to `F` and `H`
        (`newton_warp`'s rows)."""
        comptime DT = Self.DTYPE
        var nv = d.dims.get_nv()
        ref J = m.joints.data
        for j in range(d.dims.get_njoint()):
            var r = j * MODEL_JOINT_SIZE
            var jt = Int(J[r + JOINT_IDX_TYPE])
            if jt != JNT_HINGE and jt != JNT_SLIDE:
                continue
            var lo = J[r + JOINT_IDX_RANGE_MIN]
            var hi = J[r + JOINT_IDX_RANGE_MAX]
            if lo < -1e9 or hi > 1e9:
                continue
            var dof = Int(J[r + JOINT_IDX_DOF_ADR])
            var q = d.qpos.data[Int(J[r + JOINT_IDX_QPOS_ADR])]
            var tc = J[r + JOINT_IDX_SOLREF_LIMIT_0]
            var dr = J[r + JOINT_IDX_SOLREF_LIMIT_1]
            if tc == 0:
                tc = m.meta.data[MODEL_META_IDX_SOLREF_LIMIT_0]
            if dr == 0:
                dr = m.meta.data[MODEL_META_IDX_SOLREF_LIMIT_1]
            for side in range(2):
                var s = Scalar[DT](1) if side == 0 else Scalar[DT](-1)
                var p = (q - lo if side == 0 else hi - q) - J[
                    r + JOINT_IDX_MARGIN
                ]
                if p >= 0:
                    continue
                var i = r + JOINT_IDX_SOLIMP_LIMIT_0
                var l = _Limit[DT](
                    dof, s, 1 / m.dof_invweight0.data[dof],
                    row_law[DT](
                        p, tc, dr, J[i], J[i + 1], J[i + 2], J[i + 3],
                        J[i + 4], h,
                    ),
                )
                var res = (
                    s * self.a[dof] + l.law.b * s * d.qvel.data[dof]
                    + l.law.spring
                )
                if res < 0:
                    var D = l.law.weight * l.inv_diag
                    F[dof] += s * D * res
                    H[dof * nv + dof] += D
                    size = max(size, abs(D * res))
                    self.limits.append(l)

    def _contacts(
        mut self, mut m: Model[Self.DTYPE, Self.D],
        mut d: Data[Self.DTYPE, Self.D, 1], h: Scalar[Self.DTYPE],
        mut F: Self.V, mut H: Self.V, mut size: Scalar[Self.DTYPE],
    ) raises where Self.DTYPE.is_floating_point():
        """The same for the contacts, found again at `d.qpos`."""
        comptime DT = Self.DTYPE
        detect_contacts_auto["cpu", DT](d, m)
        var nv = d.dims.get_nv()
        ref C = d.contacts.data
        var impratio = m.meta.data[MODEL_META_IDX_IMPRATIO]
        if impratio < 1e-6:
            impratio = 1
        for c in range(Int(d.meta.data[META_IDX_NUM_CONTACTS])):
            var o = c * CONTACT_SIZE
            var margin = C[o + CONTACT_IDX_INCLUDEMARGIN]
            var dist = C[o + CONTACT_IDX_DIST]
            if margin >= Scalar[DT](CONTACT_SPEC_MARGIN_TEST):
                raise Error("EulerVJP: not differentiated yet: a speculative contact")
            if dist >= margin:
                continue
            var ba = max(0, Int(C[o + CONTACT_IDX_BODY_A]))
            var bb = max(0, Int(C[o + CONTACT_IDX_BODY_B]))
            var condim = Int(C[o + CONTACT_IDX_CONDIM])
            if condim != 1 and condim != 3:
                raise Error(
                    "EulerVJP: not differentiated yet: a contact of condim "
                    + String(condim)
                )
            if condim > 1 and Int(
                m.meta.data[MODEL_META_IDX_CONE]
            ) == ConeType.ELLIPTIC:
                raise Error("EulerVJP: not differentiated yet: elliptic cones")
            var px = V3[DT](
                C[o + CONTACT_IDX_POS_X], C[o + CONTACT_IDX_POS_X + 1],
                C[o + CONTACT_IDX_POS_X + 2], 0,
            )
            var n = V3[DT](
                C[o + CONTACT_IDX_NX], C[o + CONTACT_IDX_NX + 1],
                C[o + CONTACT_IDX_NX + 2], 0,
            )
            var hint = V3[DT](
                C[o + CONTACT_IDX_FRAME_T1_X],
                C[o + CONTACT_IDX_FRAME_T1_X + 1],
                C[o + CONTACT_IDX_FRAME_T1_X + 2], 0,
            )
            var f = contact_tangent_frame[DT](
                n[0], n[1], n[2], hint[0], hint[1], hint[2]
            )
            var mu = max(Scalar[DT](MJ_MINMU), C[o + CONTACT_IDX_FRICTION])
            var diag = (
                m.body_invweight0.data[ba * 2] if ba > 0 else Scalar[DT](0)
            ) + (m.body_invweight0.data[bb * 2] if bb > 0 else Scalar[DT](0))
            if condim > 1:
                diag *= 2 * mu * mu / impratio * (1 + mu * mu)
            var i = o + CONTACT_IDX_SOLIMP_0
            comptime O = V3[DT](0)
            var con = Contact[DT](
                ba, bb, 1 if condim == 1 else 4, 0,
                px - self._com(m, d, ba), px - self._com(m, d, bb),
                n, V3[DT](f[0], f[1], f[2], 0), V3[DT](f[3], f[4], f[5], 0),
                mu, 1 / diag,
                row_law[DT](
                    dist - margin, C[o + CONTACT_IDX_SOLREF_0],
                    C[o + CONTACT_IDX_SOLREF_0 + 1], C[i], C[i + 1], C[i + 2],
                    C[i + 3], C[i + 4], h,
                ),
                hint, False, O, O, O, O, 0, 0,
            )
            self._geometry(m, d, px, dist, con)

            # the contact point's velocity in each dof, a's less b's
            var dofs = List[Int]()
            var jac = List[V3[DT]]()
            var v = V3[DT](0)
            var a = V3[DT](0)
            var cdof = mptr(self.scratch.cdof.data.unsafe_ptr())
            for side in range(2):
                var b = ba if side == 0 else bb
                while b > 0:
                    for j in range(d.dims.get_njoint()):
                        var r = j * MODEL_JOINT_SIZE
                        if Int(m.joints.data[r + JOINT_IDX_BODY_ID]) != b:
                            continue
                        var adr = Int(m.joints.data[r + JOINT_IDX_DOF_ADR])
                        var nd = joint_ndof(
                            Int(m.joints.data[r + JOINT_IDX_TYPE])
                        )
                        for k in range(adr, adr + nd):
                            var s = Sp[DT].load(cdof, k)
                            var u = s.at(con.xa) if side == 0 else -s.at(con.xb)
                            dofs.append(k)
                            jac.append(u)
                            v += u * d.qvel.data[k]
                            a += u * self.a[k]
                    b = Int(
                        m.bodies.data[b * MODEL_BODY_SIZE + BODY_IDX_PARENT]
                    )
            var D = con.law.weight * con.inv_diag
            for k in range(con.rows):
                var res = con.residual(k, v, a)
                if not (res < 0):
                    continue
                con.active |= 1 << k
                var e = con.edge(k)
                size = max(size, abs(D * res))
                for p in range(len(dofs)):
                    var jp = dot3(e, jac[p])
                    F[dofs[p]] += D * res * jp
                    for q in range(len(dofs)):
                        H[dofs[p] * nv + dofs[q]] += D * jp * dot3(e, jac[q])
            if con.active != 0:
                self.contacts.append(con)

    def _com(
        self, m: Model[Self.DTYPE, Self.D], d: Data[Self.DTYPE, Self.D, 1],
        body: Int,
    ) -> V3[Self.DTYPE]:
        """The point `cdof` is about, for this body."""
        var r = Int(m.bodies.data[body * MODEL_BODY_SIZE + BODY_IDX_ROOTID])
        return V3[Self.DTYPE](
            d.subtree_com.data[r * 3], d.subtree_com.data[r * 3 + 1],
            d.subtree_com.data[r * 3 + 2], 0,
        )

    def _geom(
        self, m: Model[Self.DTYPE, Self.D], d: Data[Self.DTYPE, Self.D, 1],
        g: Int,
    ) -> Tuple[V3[Self.DTYPE], V3[Self.DTYPE]] where (
        Self.DTYPE.is_floating_point()
    ):
        """A geom's centre and its z axis, in the world."""
        comptime DT = Self.DTYPE
        ref G = m.geoms.data
        var r = g * MODEL_GEOM_SIZE
        var z = gpu_quat_rotate(
            G[r + GEOM_IDX_QUAT_X], G[r + GEOM_IDX_QUAT_X + 1],
            G[r + GEOM_IDX_QUAT_X + 2], G[r + GEOM_IDX_QUAT_X + 3],
            Scalar[DT](0), Scalar[DT](0), Scalar[DT](1),
        )
        var x = V3[DT](
            G[r + GEOM_IDX_POS_X], G[r + GEOM_IDX_POS_Y],
            G[r + GEOM_IDX_POS_Z], 0,
        )
        var b = Int(G[r + GEOM_IDX_BODY])
        if b <= 0:
            return (x, V3[DT](z[0], z[1], z[2], 0))
        ref Q = d.xquat.data
        var w = gpu_quat_rotate(
            Q[b * 4], Q[b * 4 + 1], Q[b * 4 + 2], Q[b * 4 + 3],
            x[0], x[1], x[2],
        )
        var u = gpu_quat_rotate(
            Q[b * 4], Q[b * 4 + 1], Q[b * 4 + 2], Q[b * 4 + 3],
            z[0], z[1], z[2],
        )
        return (
            V3[DT](
                d.xpos.data[b * 3] + w[0], d.xpos.data[b * 3 + 1] + w[1],
                d.xpos.data[b * 3 + 2] + w[2], 0,
            ),
            V3[DT](u[0], u[1], u[2], 0),
        )

    def _geometry(
        self, m: Model[Self.DTYPE, Self.D], d: Data[Self.DTYPE, Self.D, 1],
        x: V3[Self.DTYPE], dist: Scalar[Self.DTYPE],
        mut con: Contact[Self.DTYPE],
    ) raises where Self.DTYPE.is_floating_point():
        """The two nearest points of `con`. A contact's record names its bodies
        and not its geoms, so they are looked for: the plane, or the two
        spheres or capsules, whose nearest points give this contact. Raises if
        there are none."""
        comptime DT = Self.DTYPE
        comptime NEAR = 1e-9 if DT == DType.float64 else 1e-4
        comptime O = V3[DT](0)
        ref G = m.geoms.data
        var ngeom = d.dims.get_ngeom()
        for ga in range(ngeom):
            var ra = ga * MODEL_GEOM_SIZE
            var type_a = Int(G[ra + GEOM_IDX_TYPE])
            if max(0, Int(G[ra + GEOM_IDX_BODY])) != con.a or (
                type_a != GEOM_SPHERE and type_a != GEOM_CAPSULE
            ):
                continue
            var rad_a = G[ra + GEOM_IDX_RADIUS]
            var pa = self._geom(m, d, ga)
            var ha = pa[1] * (
                G[ra + GEOM_IDX_HALF_LENGTH] if type_a
                == GEOM_CAPSULE else Scalar[DT](0)
            )
            for gb in range(ngeom):
                var rb = gb * MODEL_GEOM_SIZE
                var type_b = Int(G[rb + GEOM_IDX_TYPE])
                if max(0, Int(G[rb + GEOM_IDX_BODY])) != con.b:
                    continue
                var pb = self._geom(m, d, gb)
                if type_b == GEOM_PLANE and con.b == 0:
                    for side in range(2):
                        var end = pa[0] + (ha if side == 0 else -ha)
                        var off = end - x - con.n * (rad_a + dist / 2)
                        if (
                            dot3(off, off)
                            + dot3(pb[1] - con.n, pb[1] - con.n)
                        ) >= Scalar[DT](NEAR * NEAR):
                            continue
                        con.plane = True
                        con.ra = end - x
                        # a sphere's tangents do not move; nor, here, do those
                        # of a capsule that stands straight up, where they are
                        # not defined
                        var along = dot3(con.hint, con.t1)
                        if type_a == GEOM_CAPSULE and along > 1e-6:
                            con.hint = con.hint / along
                        else:
                            con.hint = O
                        return
                if type_b != GEOM_SPHERE and type_b != GEOM_CAPSULE:
                    continue
                var rad_b = G[rb + GEOM_IDX_RADIUS]
                var hb = pb[1] * (
                    G[rb + GEOM_IDX_HALF_LENGTH] if type_b
                    == GEOM_CAPSULE else Scalar[DT](0)
                )
                var a0 = pa[0] - ha
                var b0 = pb[0] - hb
                var w = Array[Scalar[DT], 4](fill=0)
                var a1 = pa[0] + ha
                var b1 = pb[0] + hb
                var np = seg_weights[DT](
                    w, a0[0], a0[1], a0[2], a1[0], a1[1], a1[2],
                    b0[0], b0[1], b0[2], b1[0], b1[1], b1[2],
                )
                for i in range(np):
                    var s = w[2 * i]
                    var t = w[2 * i + 1]
                    var xa = a0 + ha * (2 * s)
                    var xb = b0 + hb * (2 * t)
                    var gap = xa - xb
                    var length = sqrt(dot3(gap, gap))
                    var half = (rad_b - rad_a) / 2
                    var off = (xa + xb) / 2 + con.n * half - x
                    var turn = gap - con.n * length
                    if length < 1e-9 or (
                        dot3(off, off) + dot3(turn, turn)
                        + (length - rad_a - rad_b - dist)
                        * (length - rad_a - rad_b - dist)
                    ) >= Scalar[DT](NEAR * NEAR):
                        continue
                    con.ra = xa - x
                    con.rb = xb - x
                    con.ua = pa[1] if s > 0 and s < 1 else O
                    con.ub = pb[1] if t > 0 and t < 1 else O
                    con.length = length
                    con.half = half
                    # MuJoCo's default axis, as `contact_tangent_frame` has it
                    var u = V3[DT](0, 1, 0, 0) if abs(
                        con.n[1]
                    ) < 0.5 else V3[DT](0, 0, 1, 0)
                    con.hint = u / dot3(u, con.t1)
                    return
        raise Error(
            "EulerVJP: not differentiated yet: a contact that is not between"
            " two spheres or capsules, or one and a plane of the world"
        )
