"""One Euler step, backward, on the host.

    M(q) a = tau - c(q, v) - B v - k (q - ref) - (rows)    the solver
    (M + h B) a_adv = M a                                   the implicit damping
    v' = v + h a_adv                                        q' = q (+) h v'

Given the cotangents of `q'` and `v'`, those of `q`, `v` and `tau`. Backward:
the position update; `(M + h B) y = h g_v'`; `H lam = M y`, with `H = M +` the
active rows' `J' D J` (on the elliptic cone, `J'` times the cost's curvature
times `J`), the Newton solver's matrix at `a`; and the derivative of
`lam . F + y . M (a_adv - a)` (the package's header).

Dense matrices, factored here: this is the reference the device's version will
be checked against, not a fast one.
"""

from std.math import sqrt

from ..collision.broadphase_sap import detect_contacts_auto
from ..fields import (
    Data, Model, DynamicsScratch, DimsLike, DYN2, rl2,
)
from ..gpu.constants import (
    META_IDX_NUM_CONTACTS,
    MODEL_BODY_SIZE, BODY_IDX_PARENT, BODY_IDX_ROOTID,
    CONTACT_SIZE, CONTACT_IDX_CONDIM,
    MODEL_JOINT_SIZE, MODEL_META_IDX_TIMESTEP, MODEL_META_IDX_GRAVITY_X,
    MODEL_META_IDX_GRAVITY_Y, MODEL_META_IDX_GRAVITY_Z,
    MODEL_META_IDX_EULERDAMP_DISABLED, MODEL_META_IDX_DENSITY,
    MODEL_META_IDX_VISCOSITY, MODEL_META_IDX_NGRAVCOMP, MODEL_META_IDX_CONE,
    JOINT_IDX_TYPE, JOINT_IDX_BODY_ID, JOINT_IDX_DOF_ADR, JOINT_IDX_QPOS_ADR,
    JOINT_IDX_DAMPING, JOINT_IDX_STIFFNESS, JOINT_IDX_FRICTIONLOSS,
)
from ..types import ConeType
from ..joint_types import JNT_FREE, JNT_BALL, joint_ndof
from ..kinematics.forward_kinematics import forward_kinematics
from ..dynamics.subtree_com import compute_subtree_com
from ..dynamics.cdof import compute_cdof
from ..dynamics.mass_matrix import compute_mass_matrix
from ..dynamics.rne import compute_bias_forces_rne
from ..integrator.euler import (
    _armature_env, _fnet_passive_env, any_joint_damped,
)
from noeira.nn.core.ptr import mptr
from .integrate import integrate_vjp
from .records import (
    joint_limit, contact_kind, contact_body, contact_from_record,
    contact_geometry, geom_body, geom_pose, CONTACT_APART, CONTACT_ROWS,
    CONTACT_SPECULATIVE,
)
from .rows import Contact, RowLaw, limit_vjp, FEATURES, RULES
from .smooth import smooth_vjp, SMOOTH_WS_PER_BODY
from .spatial import Ptr, Sp, V3, dot3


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
    var n_slips: Int  # of those, on the elliptic cone's surface
    var n_limits: Int
    var residual: Scalar[Self.DTYPE]
    # those contacts by what they are on: `[feature * RULES + rule]`
    # (`rows.FEATURE_*`, `RULE_*`)
    var met: List[Int]
    # and those of a capsule whose axis was in the box: out by a face, and by
    # the cross product of an edge and the capsule (`rows.Exit`)
    var exits: List[Int]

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
        self.n_slips = 0
        self.n_limits = 0
        self.residual = 0
        self.met = List[Int](length=FEATURES * RULES, fill=0)
        self.exits = [0, 0]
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
        self.n_slips = 0
        for i in range(len(self.met)):
            self.met[i] = 0
        self.exits = [0, 0]
        if constraints:
            self._limits(m, d, F, H, size)
            self._contacts(m, d, F, H, size)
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
        mut self, mut m: Model[Self.DTYPE, Self.D],
        d: Data[Self.DTYPE, Self.D, 1], mut F: Self.V,
        mut H: Self.V, mut size: Scalar[Self.DTYPE],
    ) where Self.DTYPE.is_floating_point():
        """The joint limits that push: kept, and added to `F` and `H`
        (`newton_warp`'s rows)."""
        comptime DT = Self.DTYPE
        var nv = d.dims.get_nv()
        ref J = m.joints.data
        for j in range(d.dims.get_njoint()):
            var r = j * MODEL_JOINT_SIZE
            var dof = Int(J[r + JOINT_IDX_DOF_ADR])
            for side in range(2):
                var l = joint_limit[DT](
                    mptr(J.unsafe_ptr()).unsafe_offset(r), side,
                    d.qpos.data[Int(J[r + JOINT_IDX_QPOS_ADR])],
                    m.dof_invweight0.data[dof], mptr(m.meta.data.unsafe_ptr()),
                )
                if not l.on:
                    continue
                var res = l.residual(d.qvel.data[dof], self.a[dof])
                if res < 0:
                    var D = l.law.weight * l.inv_diag
                    F[dof] += l.sign * D * res
                    H[dof * nv + dof] += D
                    size = max(size, abs(D * res))
                    self.limits.append(_Limit[DT](dof, l.sign, l.inv_diag, l.law))

    def _contacts(
        mut self, mut m: Model[Self.DTYPE, Self.D],
        mut d: Data[Self.DTYPE, Self.D, 1],
        mut F: Self.V, mut H: Self.V, mut size: Scalar[Self.DTYPE],
    ) raises where Self.DTYPE.is_floating_point():
        """The same for the contacts, found again at `d.qpos`."""
        comptime DT = Self.DTYPE
        detect_contacts_auto["cpu", DT](d, m)
        var nv = d.dims.get_nv()
        var elliptic = Int(
            m.meta.data[MODEL_META_IDX_CONE]
        ) == ConeType.ELLIPTIC
        for c in range(Int(d.meta.data[META_IDX_NUM_CONTACTS])):
            var rec = mptr(d.contacts.data.unsafe_ptr()).unsafe_offset(
                c * CONTACT_SIZE
            )
            var kind = contact_kind(rec, elliptic)
            if kind == CONTACT_APART:
                continue
            if kind != CONTACT_ROWS:
                raise Error(
                    "EulerVJP: not differentiated yet: "
                    + (
                        "a speculative contact" if kind
                        == CONTACT_SPECULATIVE else "a contact of condim "
                        + String(Int(rec[unsafe_offset=CONTACT_IDX_CONDIM]))
                        + (" on the elliptic cone" if elliptic else "")
                    )
                )
            var ba = contact_body(rec, 0)
            var bb = contact_body(rec, 1)
            var con = contact_from_record[DT](
                rec, elliptic, self._com(m, d, ba), self._com(m, d, bb),
                mptr(m.body_invweight0.data.unsafe_ptr()),
                mptr(m.meta.data.unsafe_ptr()),
            )
            self._geometry(m, d, rec, con)

            # the contact point's velocity in each dof, a's less b's, and the
            # angular one
            var dofs = List[Int]()
            var jac = List[V3[DT]]()
            var jaw = List[V3[DT]]()
            var v = V3[DT](0)
            var a = V3[DT](0)
            var vw = V3[DT](0)
            var aw = V3[DT](0)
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
                            var t = s.w() if side == 0 else -s.w()
                            jaw.append(t)
                            vw += t * d.qvel.data[k]
                            aw += t * self.a[k]
                    b = Int(
                        m.bodies.data[b * MODEL_BODY_SIZE + BODY_IDX_PARENT]
                    )
            var D = con.law.weight * con.inv_diag
            if con.cone:
                size = max(size, con.find_active(v, a, vw, aw))
                if con.active != 0:
                    var cone = con.cone_at(v, a, vw, aw)
                    for p in range(len(dofs)):
                        var row = con.along(jac[p], jaw[p])
                        F[dofs[p]] += D * cone.slope.dot(row)
                        var bent = cone.curve(row) * D
                        for q in range(len(dofs)):
                            H[dofs[p] * nv + dofs[q]] += bent.dot(
                                con.along(jac[q], jaw[q])
                            )
            for k in range(0 if con.cone else con.rows):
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
                self.met[con.feature * RULES + con.rule] += 1
                if con.exit.shift > 0:
                    self.exits[Int(con.exit.turns)] += 1
                self.n_slips += Int(con.slips())
                self.contacts.append(con)

    def _com(
        self, m: Model[Self.DTYPE, Self.D], d: Data[Self.DTYPE, Self.D, 1],
        body: Int,
    ) -> V3[Self.DTYPE]:
        """The point `cdof` is about, for this body."""
        var r = Int(m.bodies.data[body * MODEL_BODY_SIZE + BODY_IDX_ROOTID])
        return V3[Self.DTYPE](
            d.subtree_com.data[r * 3], d.subtree_com.data[r * 3 + 1],
            d.subtree_com.data[r * 3 + 2],
        )

    def _geometry(
        self, mut m: Model[Self.DTYPE, Self.D],
        mut d: Data[Self.DTYPE, Self.D, 1], rec: Ptr[Self.DTYPE],
        mut con: Contact[Self.DTYPE],
    ) raises where Self.DTYPE.is_floating_point():
        """The two nearest points of `con`. A contact's record names its bodies
        and not its geoms, so they are looked for: the two geoms, one of each
        body, that give this contact (`contact_geometry`). Raises if there are
        none."""
        var geoms = mptr(m.geoms.data.unsafe_ptr())
        var xpos = mptr(d.xpos.data.unsafe_ptr())
        var xquat = mptr(d.xquat.data.unsafe_ptr())
        var ngeom = d.dims.get_ngeom()
        for ga in range(ngeom):
            if geom_body(ga, geoms) != con.a:
                continue
            var A = geom_pose[Self.DTYPE](ga, geoms, xpos, xquat)
            for gb in range(ngeom):
                if geom_body(gb, geoms) == con.b and contact_geometry(
                    con, rec, A, geom_pose[Self.DTYPE](gb, geoms, xpos, xquat)
                ):
                    return
        raise Error(
            "EulerVJP: not differentiated yet: a contact that is not between"
            " two of a sphere, a capsule and a box (two boxes left out), or one"
            " of them and a plane of the world; or a capsule on a box by a rule"
            " of MuJoCo's that was not found again"
        )
