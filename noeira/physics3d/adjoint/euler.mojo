"""One Euler step, backward, on the host.

    M(q) a = tau - c(q, v) - B v - k (q - ref)      the step's accelerations
    (M + h B) a_adv = M a                            the implicit damping
    v' = v + h a_adv                                 q' = q (+) h v'

Given the cotangents of `q'` and `v'`, those of `q`, `v` and `tau`. Backward:
the position update, one solve `(M + h B) y = h g_v'`, and the derivative of
`lam . F + y . M (a_adv - a)` (the package's header). `lam` solves `H lam = M
y`, `H` the Newton solver's Hessian; with no constraint row `H = M` and
`lam = y`.
"""

from ..fields import (
    Data, Model, DynamicsScratch, DimsLike, DYN2, rl2,
)
from ..gpu.constants import (
    MODEL_JOINT_SIZE, MODEL_META_IDX_TIMESTEP, MODEL_META_IDX_GRAVITY_X,
    MODEL_META_IDX_GRAVITY_Y, MODEL_META_IDX_GRAVITY_Z,
    MODEL_META_IDX_EULERDAMP_DISABLED, MODEL_META_IDX_DENSITY,
    MODEL_META_IDX_VISCOSITY, MODEL_META_IDX_NGRAVCOMP, JOINT_IDX_TYPE,
    JOINT_IDX_DOF_ADR, JOINT_IDX_DAMPING, JOINT_IDX_STIFFNESS,
    JOINT_IDX_FRICTIONLOSS,
)
from ..joint_types import JNT_FREE, JNT_BALL, joint_ndof
from ..kinematics.forward_kinematics import forward_kinematics
from ..dynamics.subtree_com import compute_subtree_com
from ..dynamics.cdof import compute_cdof
from ..dynamics.mass_matrix import compute_mass_matrix
from ..dynamics.rne import compute_bias_forces_rne
from ..dynamics.ldl import ldl_factor, ldl_solve
from ..integrator.euler import (
    _armature_env, _fnet_passive_env, _finalize_damping_env, any_joint_damped,
)
from noeira.nn.core.ptr import mptr
from .smooth import smooth_vjp, SMOOTH_WS_PER_BODY
from .integrate import integrate_vjp


def euler_vjp_refusal[
    DTYPE: DType, D: DimsLike
](m: Model[DTYPE, D]) -> String:
    """What this model has that `EulerVJP` does not differentiate yet, or
    nothing. Contacts and limits depend on the state: `EulerVJP.vjp` checks
    those."""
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


struct EulerVJP[DTYPE: DType, D: DimsLike](Movable):
    """Owns the workspace and the three results, `nv` numbers each."""

    var g_q: List[Scalar[Self.DTYPE]]  # in the dofs' directions
    var g_v: List[Scalar[Self.DTYPE]]
    var g_tau: List[Scalar[Self.DTYPE]]  # of `Data.qfrc`

    var scratch: DynamicsScratch[Self.DTYPE, Self.D, 1]
    var a: List[Scalar[Self.DTYPE]]
    var t: List[Scalar[Self.DTYPE]]  # a_adv - a
    var v_new: List[Scalar[Self.DTYPE]]
    var y: List[Scalar[Self.DTYPE]]
    var i_q: List[Scalar[Self.DTYPE]]
    var i_v: List[Scalar[Self.DTYPE]]
    var ws: List[Scalar[Self.DTYPE]]

    def __init__(out self, dims: Self.D) raises:
        var nv = dims.get_nv()
        self.scratch = DynamicsScratch[Self.DTYPE, Self.D, 1](dims)
        self.g_q = List[Scalar[Self.DTYPE]](length=nv, fill=0)
        self.g_v = List[Scalar[Self.DTYPE]](length=nv, fill=0)
        self.g_tau = List[Scalar[Self.DTYPE]](length=nv, fill=0)
        self.a = List[Scalar[Self.DTYPE]](length=nv, fill=0)
        self.t = List[Scalar[Self.DTYPE]](length=nv, fill=0)
        self.v_new = List[Scalar[Self.DTYPE]](length=nv, fill=0)
        self.y = List[Scalar[Self.DTYPE]](length=nv, fill=0)
        self.i_q = List[Scalar[Self.DTYPE]](length=nv, fill=0)
        self.i_v = List[Scalar[Self.DTYPE]](length=nv, fill=0)
        self.ws = List[Scalar[Self.DTYPE]](
            length=dims.get_nbody() * SMOOTH_WS_PER_BODY, fill=0
        )

    def vjp(
        mut self,
        mut d: Data[Self.DTYPE, Self.D, 1],
        mut m: Model[Self.DTYPE, Self.D],
        stepped_qacc: List[Scalar[Self.DTYPE]],
        g_q_new: List[Scalar[Self.DTYPE]],
        g_v_new: List[Scalar[Self.DTYPE]],
    ) raises where Self.DTYPE.is_floating_point():
        """`d`: `qpos`, `qvel` and `qfrc` as they were BEFORE the step; its
        poses are rewritten. `stepped_qacc`: the `Data.qacc` the step left.
        `g_q_new` (in the dofs' directions, `nv`) and `g_v_new`: the
        cotangents of the state after it.

        The accelerations are computed again here, without any constraint.
        Where they are not the step's, the step had a contact or a limit
        pushing, and this raises."""
        comptime DT = Self.DTYPE
        var why = euler_vjp_refusal(m)
        if why.byte_length() > 0:
            raise Error("EulerVJP: not differentiated yet: " + why)
        ref dm = d.dims
        var nv = dm.get_nv()
        var njoint = dm.get_njoint()
        if (
            len(stepped_qacc) < nv or len(g_q_new) < nv or len(g_v_new) < nv
        ):
            raise Error("EulerVJP: qacc and the cotangents have nv numbers each")
        var h = m.meta.data[MODEL_META_IDX_TIMESTEP]

        # ── the step's own forward, up to its accelerations ─────────────────
        forward_kinematics["cpu", DT](d, m)
        compute_subtree_com["cpu", DT](d, m)
        compute_cdof["cpu", DT](d, m, self.scratch)
        compute_mass_matrix["cpu", DT, TREEWALK=True](d, m, self.scratch)
        compute_bias_forces_rne["cpu", DT](d, m, self.scratch)
        var rl_nv = rl2(1, nv)
        var joints = m.joints.tt_dyn["cpu", DYN2](rl2(njoint, MODEL_JOINT_SIZE))
        var M = self.scratch.M.tt_dyn["cpu", DYN2](rl2(1, nv * nv))
        _armature_env[DT](0, dm, joints, M)
        _fnet_passive_env[DT](
            0, dm,
            d.qpos.tt_dyn["cpu", DYN2](rl2(1, dm.get_nq())),
            d.qvel.tt_dyn["cpu", DYN2](rl_nv),
            d.qfrc.tt_dyn["cpu", DYN2](rl_nv),
            joints,
            self.scratch.bias.tt_dyn["cpu", DYN2](rl_nv),
            self.scratch.fnet.tt_dyn["cpu", DYN2](rl_nv),
        )
        ldl_factor["cpu", DT](m, self.scratch)
        ldl_solve["cpu", DT](m, self.scratch)
        for i in range(nv):
            self.a[i] = self.scratch.qacc_ws.data[i]
        var damped = (
            m.meta.data[MODEL_META_IDX_EULERDAMP_DISABLED] == 0
            and any_joint_damped(m)
        )
        if damped:
            # rhs = M a: what the first solve started from, to rounding
            _finalize_damping_env[DT](0, h, dm, joints, M)
            ldl_factor["cpu", DT](m, self.scratch)
            ldl_solve["cpu", DT](m, self.scratch)
        var off = Scalar[DT](0)
        var size = Scalar[DT](1)
        for i in range(nv):
            var adv = self.scratch.qacc_ws.data[i]
            self.t[i] = adv - self.a[i]
            self.v_new[i] = d.qvel.data[i] + h * adv
            off = max(off, abs(adv - stepped_qacc[i]))
            size = max(size, abs(adv))
        comptime TOL = 1e-8 if DT == DType.float64 else 1e-3
        if not (off <= Scalar[DT](TOL) * size):
            raise Error(
                "EulerVJP: the step's accelerations are not those of the"
                " unconstrained dynamics (worst difference " + String(off)
                + ", largest acceleration " + String(size) + "): a contact or"
                " a limit was pushing, which is not differentiated yet"
            )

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
            self.scratch.fnet.data[i] = h * self.i_v[i]
        ldl_solve["cpu", DT](m, self.scratch)
        for i in range(nv):
            self.y[i] = self.scratch.qacc_ws.data[i]
            self.g_tau[i] = self.y[i]  # lam = y: no rows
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
            mptr(self.t.unsafe_ptr()), mptr(self.ws.unsafe_ptr()),
            mptr(self.g_q.unsafe_ptr()), mptr(self.g_v.unsafe_ptr()),
        )
        for i in range(nv):
            self.g_q[i] = self.i_q[i] - self.g_q[i]
            self.g_v[i] = self.i_v[i] - self.g_v[i]
        # the springs and dampers of the joints: F has + B v + k (q - ref)
        for j in range(njoint):
            var r = j * MODEL_JOINT_SIZE
            var k = m.joints.data[r + JOINT_IDX_STIFFNESS]
            var b = m.joints.data[r + JOINT_IDX_DAMPING]
            var adr = Int(m.joints.data[r + JOINT_IDX_DOF_ADR])
            for i in range(adr, adr + joint_ndof(Int(m.joints.data[r + JOINT_IDX_TYPE]))):
                if k > 0:
                    self.g_q[i] -= k * self.g_tau[i]
                self.g_v[i] -= b * self.g_tau[i]
