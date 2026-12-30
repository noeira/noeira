"""The towel scene's smooth dynamics and constraint rows on the device.

`armk`, THE ARM (bodies 0 to NB - 1, NA one-dof joints; the SO-101's 8
and 6 unless built for another robot, `config.TOWEL_NB`): the engine's own
per-environment routines, the ones the CPU path calls, on the first NB body
records and NA joint records with static `Dims[...]`: `_fk_env`, `_subtree_com_env`,
`_body_velocities_env`, `_cdof_env`, `_mm_treewalk_env`, `_armature_env`,
`metric_diag_env`, `_rne_env`, `_fnet_passive_env`, `metric_shift_env`. The
mass matrix is block diagonal (the vertices hang from the world), so the
arm's block and its bias do not see the towel. The servos (NU position
actuators on one joint each) are `apply_actions_fields` and `efm_sum_cpu`
for that case, in float64 (`kp * u` and `bias1 * length` cancel).
THE VERTICES (three slides each): M is the body's mass on its three dofs,
the bias is the mass against gravity on each slide's axis, and `fnet` is
the shell's passive force (`shell.g2k`) minus the bias.

`rowk`: the contacts' Newton rows (`_contact_row_sides`, condim 3,
elliptic) and the joint-limit scalar rows, one thread a contact.

`mtk`: Mtilde (M plus the metric's h K and h D) in its static pattern and
the smooth force, into the solve's slots.
"""

from max.gpu import thread_idx, block_idx
from .config import TOWEL_GDT, TOWEL_NB, TOWEL_NA, TOWEL_NU, TOWEL_VOLUME, TOWEL_SIDE, TOWEL_CSS, TOWEL_CWS, TOWEL_NSUP
from .params import NPW, PW_MASS, PW_IMASS, PW_DAMP, NSHM, SH_DAMP
from max.gpu.host import DeviceContext, DeviceBuffer

from noeira.core.tiles import tile
from noeira.physics3d.fields import Model, Data, DynDims, Dims
from noeira.physics3d.types import ConeType
from noeira.physics3d.parser.full_parser import parse_xml_full
from noeira.physics3d.parser.expander import expand_mjcf, flexcomps_of_mjcf
from noeira.physics3d.parser.runtime_load import dims_from_flat, build_model_runtime, spec_fields_runtime
from noeira.physics3d.parser.flat_model import servo_metric_gains
from noeira.physics3d.integrator.euler import EulerIntegrator, _armature_env, _fnet_passive_env
from noeira.physics3d.integrator.discrete import metric_diag_env, metric_shift_env
from noeira.physics3d.kinematics.forward_kinematics import _fk_env, _body_velocities_env
from noeira.physics3d.dynamics.subtree_com import _subtree_com_env
from noeira.physics3d.dynamics.cdof import _cdof_env
from noeira.physics3d.dynamics.mass_matrix import _mm_treewalk_env
from noeira.physics3d.dynamics.rne import _rne_env
from noeira.physics3d.dynamics.actuation import apply_actions_fields
from noeira.physics3d.kinematics.quat_math import sin_cos_device
from std.os import setenv
from std.math import sqrt, pow
from layout import TileTensor
from noeira.physics3d.fields.scratch import Scratch
from noeira.physics3d.constraints.contact_sides import side_index
from noeira.physics3d.constraints.constraint_data import (
    solref_spring_damper, discrete_row, discrete_R, discrete_friction_scale,
)
from noeira.physics3d.collision.contact_frame import contact_tangent_frame
from noeira.physics3d.constraints.scalar_rows import build_scalar_rows, max_scalar_rows_cap
from noeira.physics3d.gpu.constants import (
    CONTACT_SIZE, CONTACT_IDX_BODY_A, CONTACT_IDX_BODY_B, CONTACT_IDX_POS_X, CONTACT_IDX_NX, CONTACT_IDX_DIST,
    CONTACT_IDX_INCLUDEMARGIN, CONTACT_IDX_FRICTION, CONTACT_IDX_CONDIM, CONTACT_IDX_FRAME_T1_X,
    CONTACT_IDX_SOLREF_0, CONTACT_IDX_SOLREF_1, CONTACT_IDX_SOLIMP_0, CONTACT_SPEC_MARGIN_TEST,
    META_IDX_NUM_CONTACTS, BODY_IDX_PARENT, BODY_IDX_ROOTID, MODEL_META_IDX_TIMESTEP, MODEL_META_IDX_IMPRATIO,
    MJ_MINMU, JOINT_IDX_QPOS_ADR,
)
from std.math import sin, cos
from noeira.physics3d.flex import FlexWorld, add_flexes
from noeira.physics3d.flex.shell import shell_edges, shell_stiffness
from noeira.physics3d.gpu.constants import (
    MODEL_BODY_SIZE,
    MODEL_JOINT_SIZE,
    MODEL_META_SIZE,
    MODEL_ACTUATOR_SIZE,
    BODY_IDX_MASS,
    JOINT_IDX_TYPE,
    JOINT_IDX_DOF_ADR,
    JOINT_IDX_AXIS_X,
    MODEL_META_IDX_GRAVITY_X,
    ACT_IDX_KIND,
    ACT_IDX_GEAR,
    ACT_IDX_CTRL_MIN,
    ACT_IDX_CTRL_MAX,
    ACT_IDX_CTRL_LIMITED,
    ACT_IDX_FORCE_MIN,
    ACT_IDX_FORCE_MAX,
    ACT_IDX_FORCE_LIMITED,
    ACT_IDX_KP,
    ACT_IDX_KV,
    ACT_IDX_TRN_N,
    ACT_IDX_TRN_QADR_0,
    ACT_IDX_TRN_DADR_0,
    ACT_IDX_TRN_COEF_0,
    ACT_IDX_BIAS0,
    ACT_IDX_BIAS1,
    ACT_IDX_ACT_ADR,
)

comptime DT = DType.float64
comptime S = Scalar[DT]
comptime Integ = EulerIntegrator[
    DT, DynDims, ConeType.ELLIPTIC, 1, "newton", MAX_CONDIM=3, NOSLIP_ITER=0,
    CRBA_TREEWALK=True, FLEX=FlexWorld[DT], DISCRETE=True,
]

comptime GDT = TOWEL_GDT
comptime F = Scalar[GDT]
comptime P = Pointer[F, MutAnyOrigin]
comptime PI = Pointer[Int32, MutAnyOrigin]
comptime PX = Pointer[Float64, MutAnyOrigin]
comptime TPB = 64

# the arm
comptime NB = TOWEL_NB  # the arm's bodies, the world included (the vertices' come after)
comptime NJ = TOWEL_NA  # one-dof joints (`tables` checks)
comptime NA = TOWEL_NA
comptime NU = TOWEL_NU
comptime AD = Dims[nq=NA, nv=NA, nbody=NB, njoint=NJ, nact=NU]()
# a world's arm scratch: offsets
comptime A_XPOS = 0
comptime A_XQUAT = A_XPOS + NB * 3
comptime A_XIPOS = A_XQUAT + NB * 4
comptime A_STC = A_XIPOS + NB * 3
comptime A_XVEL = A_STC + NB * 3
comptime A_XANG = A_XVEL + NB * 3
comptime A_CDOF = A_XANG + NB * 3
comptime A_M = A_CDOF + NA * 6
comptime A_CRB = A_M + NA * NA
comptime A_CACC = A_CRB + NB * 10
comptime A_CFRC = A_CACC + NB * 6
comptime A_BIAS = A_CFRC + NB * 6
comptime A_FNET = A_BIAS + NA
comptime A_QFRC = A_FNET + NA
comptime A_EFMD = A_QFRC + NA
comptime A_EFMK = A_EFMD + NA
comptime A_LIVE = A_EFMK + NA
comptime A_WP = A_LIVE + NU
comptime A_WM = A_WP + NA + NU
comptime A_COMP = A_WM + NA
comptime A_TOPO = 0  # in the int scratch
comptime AW = A_COMP + NB * 10
comptime AWI = 2 * NA + 2 * NB
# the model block (float): bodies, joints, meta, then per servo
comptime M_BODY = 0
comptime M_JOINT = M_BODY + NB * MODEL_BODY_SIZE
comptime M_META = M_JOINT + NJ * MODEL_JOINT_SIZE
comptime M_ACT = M_META + MODEL_META_SIZE
comptime AS = 14  # kp, kv, bias0, bias1, gear, coef, ctrl lim/min/max, force lim/min/max, gv, gp
comptime M_DIW = M_ACT + NU * AS
comptime M_SIZE = M_DIW + NA


def armk(
    MB: P, AI: PI, ST: P, CT: PX, QF: P, VM: P, AWS: P, AWI_: PI, OUT: P,
    nsnap_: Int64, nq_: Int64, nv_: Int64, nvert_: Int64, h_: F, SX: PX, qfs_: Int64, PW: PX,
    FVS: PI, n_: Int64,
):
    """One block per world: thread 0 the arm (the engine's routines), every
    thread the vertices. OUT per world: M diag/arm block, bias, fnet, efm
    (see the host's layout). A vertex's mass is the scene's times world w's
    factor (`params.PW_MASS`). The dofs' vertices are the free ones: free
    vertex k is the shell's vertex `FVS[k]` (G6e: a pinned vertex has no
    dof), and QF, `g2k`'s forces, holds the shell's n vertices."""
    var w = block_idx.x
    var tid = thread_idx.x
    var nq = Int(nq_)
    var nv = Int(nv_)
    var nvert = Int(nvert_)
    var n = Int(n_)
    var snap = w % Int(nsnap_)
    var qp = snap * (nq + nv)
    var qv = qp + nq
    var aw = w * AW
    var ob = w * (AW + 4 * nv)
    if tid == 0:
        var bodies = tile[NB, MODEL_BODY_SIZE](MB.unsafe_offset(M_BODY))
        var joints = tile[NJ, MODEL_JOINT_SIZE](MB.unsafe_offset(M_JOINT))
        var meta = tile[MODEL_META_SIZE](MB.unsafe_offset(M_META))
        var qpos = tile[1, NA](ST.unsafe_offset(qp))
        var qvel = tile[1, NA](ST.unsafe_offset(qv))
        var xpos = tile[1, NB * 3](AWS.unsafe_offset(aw + A_XPOS))
        var xquat = tile[1, NB * 4](AWS.unsafe_offset(aw + A_XQUAT))
        var xipos = tile[1, NB * 3](AWS.unsafe_offset(aw + A_XIPOS))
        var stc = tile[1, NB * 3](AWS.unsafe_offset(aw + A_STC))
        var xvel = tile[1, NB * 3](AWS.unsafe_offset(aw + A_XVEL))
        var xang = tile[1, NB * 3](AWS.unsafe_offset(aw + A_XANG))
        var cdof = tile[1, NA * 6](AWS.unsafe_offset(aw + A_CDOF))
        var Mv = tile[1, NA * NA](AWS.unsafe_offset(aw + A_M))
        var crb = tile[1, NB * 10](AWS.unsafe_offset(aw + A_CRB))
        var cacc = tile[1, NB * 6](AWS.unsafe_offset(aw + A_CACC))
        var cfrc = tile[1, NB * 6](AWS.unsafe_offset(aw + A_CFRC))
        var bias = tile[1, NA](AWS.unsafe_offset(aw + A_BIAS))
        var fnet = tile[1, NA](AWS.unsafe_offset(aw + A_FNET))
        var qfrc = tile[1, NA](AWS.unsafe_offset(aw + A_QFRC))
        var efmd = tile[1, NA](AWS.unsafe_offset(aw + A_EFMD))
        var efmk = tile[1, NA](AWS.unsafe_offset(aw + A_EFMK))
        var live = tile[1, NU](AWS.unsafe_offset(aw + A_LIVE))
        var wp = tile[1, NA + NU](AWS.unsafe_offset(aw + A_WP))
        var wm = tile[1, NA](AWS.unsafe_offset(aw + A_WM))
        # the servos (`apply_actions_fields`, a position actuator on one dof)
        for i in range(NA):
            AWS[unsafe_offset=aw + A_QFRC + i] = F(0)
            AWS[unsafe_offset=aw + A_EFMD + i] = F(0)
            AWS[unsafe_offset=aw + A_EFMK + i] = F(0)
        for a in range(NU):
            var o = M_ACT + a * AS
            var qadr = Int(AI[unsafe_offset=2 * a])
            var dadr = Int(AI[unsafe_offset=2 * a + 1])
            var ctrl = Float64(CT[unsafe_offset=snap * NU + a])
            if MB[unsafe_offset=o + 6] != F(0):
                var c_max = Float64(MB[unsafe_offset=o + 8])
                var c_min = Float64(MB[unsafe_offset=o + 7])
                if ctrl > c_max:
                    ctrl = c_max
                elif ctrl < c_min:
                    ctrl = c_min
            var gear = Float64(MB[unsafe_offset=o + 4])
            var coef = Float64(MB[unsafe_offset=o + 5])
            var kp = Float64(MB[unsafe_offset=o])
            var kv = Float64(MB[unsafe_offset=o + 1])
            var length = Float64(0)
            var vel = Float64(0)
            length += coef * SX[unsafe_offset=qp + qadr]
            vel += coef * SX[unsafe_offset=qv + dadr]
            length *= gear
            vel *= gear
            var force = kp * ctrl
            force = force + (Float64(MB[unsafe_offset=o + 2]) + Float64(MB[unsafe_offset=o + 3]) * length + (-kv) * vel)
            var saturated = False
            if MB[unsafe_offset=o + 9] != F(0):
                var f_hi = Float64(MB[unsafe_offset=o + 11])
                var f_lo = Float64(MB[unsafe_offset=o + 10])
                if force > f_hi:
                    force = f_hi
                elif force < f_lo:
                    force = f_lo
                saturated = force <= f_lo or force >= f_hi
            var on = not saturated and (kv != 0.0 or Float64(MB[unsafe_offset=o + 3]) < 0.0)
            AWS[unsafe_offset=aw + A_LIVE + a] = F(1) if on else F(0)
            AWS[unsafe_offset=aw + A_QFRC + dadr] = AWS[unsafe_offset=aw + A_QFRC + dadr] + F(gear * coef * force)
            # `efm_sum_cpu`
            if on:
                var gv = MB[unsafe_offset=o + 12]
                var gp = MB[unsafe_offset=o + 13]
                if not (gv == F(0) and gp == F(0)):
                    var gc = F(gear) * F(coef)
                    AWS[unsafe_offset=aw + A_EFMD + dadr] = AWS[unsafe_offset=aw + A_EFMD + dadr] + gv * gc * gc
                    AWS[unsafe_offset=aw + A_EFMK + dadr] = AWS[unsafe_offset=aw + A_EFMK + dadr] + gp * gc * gc
        # the step's smooth part (`EulerIntegrator.step`, the CPU path)
        _fk_env[GDT](0, AD, qpos, bodies, joints, xpos, xquat, xipos, MB)
        _subtree_com_env[GDT](0, AD, bodies, xipos, stc)
        _body_velocities_env[GDT](0, AD, qpos, qvel, xpos, xquat, xipos, bodies, joints, xvel, xang, MB)
        _cdof_env[GDT](0, AD, qpos, xpos, xquat, stc, bodies, joints, cdof)
        _mm_treewalk_env[GDT, 1, False](0, 0, AD, xquat, xipos, stc, bodies, joints, cdof, Mv, AWS.unsafe_offset(aw + A_COMP), AWI_.unsafe_offset(w * AWI))
        _armature_env[GDT](0, AD, joints, Mv)
        metric_diag_env[GDT](0, h_, AD, joints, efmd, efmk, Mv, wm, wp, live)
        _rne_env[GDT, JMAP=True](0, AD, qvel, xquat, xipos, stc, bodies, joints, meta, cdof, crb, cacc, cfrc, bias)
        _fnet_passive_env[GDT](0, AD, qpos, qvel, qfrc, joints, bias, fnet)
        metric_shift_env[GDT](0, h_, AD, joints, efmk, qvel, fnet)
        for k in range(AW):
            OUT[unsafe_offset=ob + k] = AWS[unsafe_offset=aw + k]
    # the vertices: M, bias, fnet, the weights (one dof a thread)
    var gx = MB[unsafe_offset=M_META + MODEL_META_IDX_GRAVITY_X]
    var gy = MB[unsafe_offset=M_META + MODEL_META_IDX_GRAVITY_X + 1]
    var gz = MB[unsafe_offset=M_META + MODEL_META_IDX_GRAVITY_X + 2]
    var i = NA + tid
    while i < nv:
        var v = (i - NA) // 3
        var r = (i - NA) % 3
        var mass = VM[unsafe_offset=v] * F(PW[unsafe_offset=w * NPW + PW_MASS])
        var gr = gx if r == 0 else (gy if r == 1 else gz)
        var b = -(mass * gr)
        OUT[unsafe_offset=ob + AW + i] = mass
        OUT[unsafe_offset=ob + AW + nv + i] = b
        var qi = snap * Int(qfs_) + 3 * Int(FVS[unsafe_offset=v]) + r
        OUT[unsafe_offset=ob + AW + 2 * nv + i] = (QF[unsafe_offset=qi] + QF[unsafe_offset=qi + 3 * n]) - b
        OUT[unsafe_offset=ob + AW + 3 * nv + i] = F(1) / mass
        i += TPB


comptime NSUP = TOWEL_NSUP
comptime SIDE = TOWEL_SIDE
comptime CSS = TOWEL_CSS
comptime CWS = TOWEL_CWS
comptime ORC = 12 + 4 * NSUP  # dist mu Dn pb nt Dt0 Dt1 fr0 fr1 bt0 bt1 nsup | dofs Jn Jt0 Jt1
comptime SCAP = max_scalar_rows_cap[NA, NJ]()
comptime ORS = 1 + 7 * SCAP


@always_inline
def _row(
    w: Int, c: Int, cmax: Int, CF: P, CS: PI, CW: P, BTI: PI, AWS: P, sup: Array[Int, NSUP], nsup: Int,
    dx: F, dy: F, dz: F, mut J: Array[F, NSUP],
):
    """`_contact_row_sides` for D0: side B first (a flex side's weighted rows,
    or a body's), then side A, on the contact's support only. A vertex body's
    slide row is the direction's component (its cdof is a unit axis, no
    angular part); an arm body's is `_joint_row_add` on the arm's cdof."""
    var o = (w * cmax + c) * CONTACT_SIZE
    var px = CF[unsafe_offset=o + CONTACT_IDX_POS_X]
    var py = CF[unsafe_offset=o + CONTACT_IDX_POS_X + 1]
    var pz = CF[unsafe_offset=o + CONTACT_IDX_POS_X + 2]
    for k in range(nsup):
        J[k] = F(0)
    var aw = w * AW
    for sd in range(2):  # 0 = side B, 1 = side A
        var code = Int(CF[unsafe_offset=o + (CONTACT_IDX_BODY_B if sd == 0 else CONTACT_IDX_BODY_A)])
        var nsb = Int(CS[unsafe_offset=(w * cmax + c) * CSS + (1 if sd == 0 else 0)])
        var flex = side_index(code) >= 0
        var nb = nsb if flex else 1
        for q in range(nb):
            var b = Int(CS[unsafe_offset=(w * cmax + c) * CSS + 2 + SIDE * (1 if sd == 0 else 0) + q]) if flex else code
            var wt = CW[unsafe_offset=(w * cmax + c) * CWS + SIDE * (1 if sd == 0 else 0) + q] if flex else F(1)
            var cur = b
            while cur > 0:
                var d0 = Int(BTI[unsafe_offset=cur * 4 + 2])
                var nd = Int(BTI[unsafe_offset=cur * 4 + 3])
                for r in range(nd):
                    var dof = d0 + r
                    var val: F
                    if cur >= NB:
                        val = dx if r == 0 else (dy if r == 1 else dz)
                    else:
                        var root = Int(BTI[unsafe_offset=cur * 4 + 1])
                        var rx = px - AWS[unsafe_offset=aw + A_STC + root * 3]
                        var ry = py - AWS[unsafe_offset=aw + A_STC + root * 3 + 1]
                        var rz = pz - AWS[unsafe_offset=aw + A_STC + root * 3 + 2]
                        var cd = aw + A_CDOF + dof * 6
                        var ax = AWS[unsafe_offset=cd]
                        var ay = AWS[unsafe_offset=cd + 1]
                        var az = AWS[unsafe_offset=cd + 2]
                        var jx = AWS[unsafe_offset=cd + 3] + (ay * rz - az * ry)
                        var jy = AWS[unsafe_offset=cd + 4] + (az * rx - ax * rz)
                        var jz = AWS[unsafe_offset=cd + 5] + (ax * ry - ay * rx)
                        val = jx * dx + jy * dy + jz * dz
                    var k = 0
                    while k < nsup and sup[k] != dof:
                        k += 1
                    # part = 0 - val on side B, 0 + val on side A; a flex side weighs it
                    var part = (F(0) - val) if sd == 0 else (F(0) + val)
                    if flex:
                        J[k] = J[k] + wt * part
                    elif sd == 0:
                        J[k] = F(0) - val if J[k] == F(0) else J[k] - val
                    else:
                        J[k] = J[k] + part
                cur = Int(BTI[unsafe_offset=cur * 4 + 0])


@always_inline
def _iw(IW: P, b: Int, fimass: F) -> F:
    """Body b's `body_invweight0`: a vertex body's (past the arm's `NB`)
    times the world's inverse mass factor."""
    var x = IW[unsafe_offset=b]
    return x * fimass if b >= NB else x


def rowk(MB: P, CF: P, CS: PI, CW: P, NCW: PI, BTI: PI, IW: P, VM: P, ST: P, AWS: P, OR: P, OS: P,
         nq_: Int64, nv_: Int64, cmax_: Int64, nbody_: Int64, PW: PX):
    """The rows of world w's `NCW[w]` contacts (`cmax` slots a world) and its
    scalar rows; `nbody` is the scene's body count (BTI's and IW's rows).
    A vertex body's mass and inverse weight are the scene's times world w's
    factors (`params.PW_MASS`, `PW_IMASS`)."""
    var w = block_idx.x
    var fmass = F(PW[unsafe_offset=w * NPW + PW_MASS])
    var fimass = F(PW[unsafe_offset=w * NPW + PW_IMASS])
    var cmax = Int(cmax_)
    var nbody = Int(nbody_)
    var nq = Int(nq_)
    var nv = Int(nv_)
    var qp = w * (nq + nv)
    var qv = qp + nq
    var aw = w * AW
    var nc = Int(NCW[unsafe_offset=w])
    var h = MB[unsafe_offset=M_META + MODEL_META_IDX_TIMESTEP]
    var impratio = MB[unsafe_offset=M_META + MODEL_META_IDX_IMPRATIO]
    if impratio < F(1e-6):
        impratio = F(1.0)
    var c = thread_idx.x
    while c < nc:
        var o = (w * cmax + c) * CONTACT_SIZE
        var orr = (w * cmax + c) * ORC
        # the support: every dof on the chains of the two sides' bodies, ascending
        var sup = Array[Int, NSUP](fill=0)
        var nsup = 0
        for sd in range(2):
            var code = Int(CF[unsafe_offset=o + (CONTACT_IDX_BODY_A if sd == 0 else CONTACT_IDX_BODY_B)])
            var flex = side_index(code) >= 0
            var nb = Int(CS[unsafe_offset=(w * cmax + c) * CSS + sd]) if flex else 1
            for q in range(nb):
                var cur = Int(CS[unsafe_offset=(w * cmax + c) * CSS + 2 + SIDE * sd + q]) if flex else code
                while cur > 0:
                    for r in range(Int(BTI[unsafe_offset=cur * 4 + 3])):
                        var dof = Int(BTI[unsafe_offset=cur * 4 + 2]) + r
                        var p = nsup
                        var seen = False
                        while p > 0 and sup[p - 1] >= dof:
                            if sup[p - 1] == dof:
                                seen = True
                                break
                            p -= 1
                        if not seen:
                            var rr = nsup
                            while rr > p:
                                sup[rr] = sup[rr - 1]
                                rr -= 1
                            sup[p] = dof
                            nsup += 1
                    cur = Int(BTI[unsafe_offset=cur * 4 + 0])
        var Jn = Array[F, NSUP](fill=F(0))
        var Jt0 = Array[F, NSUP](fill=F(0))
        var Jt1 = Array[F, NSUP](fill=F(0))
        # `_precompute_contact_normal` (DISCRETE, MINV_J=False)
        var si_dmin = CF[unsafe_offset=o + CONTACT_IDX_SOLIMP_0]
        var si_dmax = CF[unsafe_offset=o + CONTACT_IDX_SOLIMP_0 + 1]
        var si_width = CF[unsafe_offset=o + CONTACT_IDX_SOLIMP_0 + 2]
        var si_mid = CF[unsafe_offset=o + CONTACT_IDX_SOLIMP_0 + 3]
        var si_pow = CF[unsafe_offset=o + CONTACT_IDX_SOLIMP_0 + 4]
        if si_width < F(1e-6):
            si_width = F(1e-6)
        if si_dmin < F(0.0001):
            si_dmin = F(0.0001)
        elif si_dmin > F(0.9999):
            si_dmin = F(0.9999)
        if si_dmax < F(0.0001):
            si_dmax = F(0.0001)
        elif si_dmax > F(0.9999):
            si_dmax = F(0.9999)
        if si_pow < F(1):
            si_pow = F(1)
        var sr0 = CF[unsafe_offset=o + CONTACT_IDX_SOLREF_0]
        var kb = solref_spring_damper[GDT, REFSAFE=False](sr0, CF[unsafe_offset=o + CONTACT_IDX_SOLREF_1], si_dmax, h)
        var Ksp = kb[0]
        var Bd = kb[1]
        var f_row = F(1)
        var dist = CF[unsafe_offset=o + CONTACT_IDX_DIST]
        var incl = CF[unsafe_offset=o + CONTACT_IDX_INCLUDEMARGIN]
        var spec = incl >= F(CONTACT_SPEC_MARGIN_TEST)
        if spec:
            incl = F(0)
        var act_dist = dist - incl
        if spec and act_dist >= F(0):
            act_dist = F(-1e-30)
        var pb = F(0)
        var imp = F(0)
        var diag_n = F(0)
        var active = dist < incl or spec
        if active:
            var nx = CF[unsafe_offset=o + CONTACT_IDX_NX]
            var ny = CF[unsafe_offset=o + CONTACT_IDX_NX + 1]
            var nz = CF[unsafe_offset=o + CONTACT_IDX_NX + 2]
            _row(w, c, cmax, CF, CS, CW, BTI, AWS, sup, nsup, nx, ny, nz, Jn)
            var v_n = F(0)
            for a in range(nsup):
                v_n += Jn[a] * ST[unsafe_offset=qv + sup[a]]
            var kk = F(1e-10)
            var pen = -(dist - incl)
            if si_dmin == si_dmax or si_width <= F(0):
                imp = F(0.5) * (si_dmin + si_dmax)
            else:
                var x = pen / si_width
                if spec and x < F(0):
                    x = -x
                var y: F
                if x <= F(0):
                    y = F(0)
                elif x >= F(1):
                    y = F(1)
                elif si_pow == F(1):
                    y = x
                elif x <= si_mid:
                    y = (F(1) / pow(si_mid, si_pow - F(1))) * pow(x, si_pow)
                else:
                    y = F(1) - (F(1) / pow(F(1) - si_mid, si_pow - F(1))) * pow(F(1) - x, si_pow)
                imp = si_dmin + y * (si_dmax - si_dmin)
            if imp < F(1e-6):
                imp = F(1e-6)
            var dr = discrete_row[GDT](Ksp, Bd, imp, h, sr0, True)
            Ksp = dr[0]
            Bd = dr[1]
            f_row = dr[2]
            pb = -Ksp * imp * pen + Bd * v_n
            # diag: the bodies, then side B's weights, then side A's
            var ba = Int(CF[unsafe_offset=o + CONTACT_IDX_BODY_A])
            var bb = Int(CF[unsafe_offset=o + CONTACT_IDX_BODY_B])
            if ba > 0 and ba < nbody:
                diag_n += _iw(IW, ba, fimass)
            if bb > 0 and bb < nbody:
                diag_n += _iw(IW, bb, fimass)
            # (a quadratic cell's weights can be negative: their squares, and
            # any side's where the sum is not positive)
            var squared = diag_n
            for sd in range(2):
                var code = bb if sd == 0 else ba
                if side_index(code) < 0:
                    continue
                var sl = 1 if sd == 0 else 0
                for q in range(Int(CS[unsafe_offset=(w * cmax + c) * CSS + sl])):
                    var sb = Int(CS[unsafe_offset=(w * cmax + c) * CSS + 2 + SIDE * sl + q])
                    if sb > 0 and sb < nbody:
                        var wt = CW[unsafe_offset=(w * cmax + c) * CWS + SIDE * sl + q]
                        var iw = _iw(IW, sb, fimass)
                        diag_n += iw * (wt * wt if TOWEL_VOLUME == 2 else wt)
                        squared += iw * (wt * wt)
            if diag_n <= F(0):
                diag_n = squared
            if diag_n < F(1e-10):
                diag_n = kk
            var R_n = (F(1.0) - imp) / imp * diag_n
            R_n = discrete_R[GDT](R_n, imp, f_row)
            diag_n = R_n * imp / (F(1.0) - imp)
        # `_precompute_contact_friction` (ELLIPTIC, DISCRETE)
        var mu_o = F(0)
        var Dn_o = F(0)
        var nt = 0
        var Dt = Array[F, 2](fill=F(0))
        var fr = Array[F, 2](fill=F(0))
        var bt = Array[F, 2](fill=F(0))
        if act_dist < F(0):
            var fr_hint = contact_tangent_frame[GDT](
                CF[unsafe_offset=o + CONTACT_IDX_NX], CF[unsafe_offset=o + CONTACT_IDX_NX + 1], CF[unsafe_offset=o + CONTACT_IDX_NX + 2],
                CF[unsafe_offset=o + CONTACT_IDX_FRAME_T1_X], CF[unsafe_offset=o + CONTACT_IDX_FRAME_T1_X + 1], CF[unsafe_offset=o + CONTACT_IDX_FRAME_T1_X + 2],
            )
            var mu_c = CF[unsafe_offset=o + CONTACT_IDX_FRICTION]
            if mu_c < F(MJ_MINMU):
                mu_c = F(MJ_MINMU)
            var R_nc = (F(1.0) - imp) / imp * diag_n
            if R_nc < F(1e-14):
                R_nc = F(1e-14)
            _row(w, c, cmax, CF, CS, CW, BTI, AWS, sup, nsup, fr_hint[0], fr_hint[1], fr_hint[2], Jt0)
            _row(w, c, cmax, CF, CS, CW, BTI, AWS, sup, nsup, fr_hint[3], fr_hint[4], fr_hint[5], Jt1)
            var condim = Int(CF[unsafe_offset=o + CONTACT_IDX_CONDIM])
            if condim < 1:
                condim = 3
            if condim > 3:
                condim = 3
            nt = condim - 1
            Dn_o = F(1.0) / R_nc
            var kbe = solref_spring_damper[GDT, REFSAFE=False](sr0, CF[unsafe_offset=o + CONTACT_IDX_SOLREF_1], CF[unsafe_offset=o + CONTACT_IDX_SOLIMP_0 + 1], h)
            var R_t0 = R_nc / impratio * discrete_friction_scale[GDT](kbe[0], kbe[1], imp, h, sr0)
            if R_t0 < F(1e-14):
                R_t0 = F(1e-14)
            mu_o = mu_c * sqrt(R_t0 / R_nc)
            var B_fric = discrete_row[GDT](F(0), kbe[1], imp, h, sr0, False)[1]
            for t in range(nt):
                fr[t] = mu_c
                var s_bt = F(0)
                for a in range(nsup):
                    s_bt += (Jt0[a] if t == 0 else Jt1[a]) * ST[unsafe_offset=qv + sup[a]]
                bt[t] = B_fric * s_bt
                if t == 0:
                    Dt[t] = F(1.0) / R_t0
                elif fr[t] <= F(0):
                    Dt[t] = F(0)
                else:
                    var R_t = R_t0 * (mu_c * mu_c) / (fr[t] * fr[t])
                    if R_t < F(1e-14):
                        R_t = F(1e-14)
                    Dt[t] = F(1.0) / R_t
        else:
            for a in range(nsup):
                Jt0[a] = F(0)
                Jt1[a] = F(0)
        # Newton's metric weight on D (`w_metric / w_plain` along Jn)
        var w_num = F(0)
        var w_den = F(0)
        for a in range(nsup):
            var jv = Jn[a]
            if jv != F(0):
                var i = sup[a]
                var wm: F
                var wp: F
                if i < NA:
                    wm = AWS[unsafe_offset=aw + A_WM + i]
                    wp = AWS[unsafe_offset=aw + A_WP + i]
                else:
                    wm = F(1) / (VM[unsafe_offset=(i - NA) // 3] * fmass)
                    wp = wm
                w_num += jv * jv * wm
                w_den += jv * jv * wp
        if w_den > F(1e-15) and w_num > F(0):
            var wr = w_num / w_den
            Dn_o = Dn_o / wr
            Dt[0] = Dt[0] / wr
            Dt[1] = Dt[1] / wr
        OR[unsafe_offset=orr] = act_dist
        OR[unsafe_offset=orr + 1] = mu_o
        OR[unsafe_offset=orr + 2] = Dn_o
        OR[unsafe_offset=orr + 3] = pb
        OR[unsafe_offset=orr + 4] = F(nt)
        OR[unsafe_offset=orr + 5] = Dt[0]
        OR[unsafe_offset=orr + 6] = Dt[1]
        OR[unsafe_offset=orr + 7] = fr[0]
        OR[unsafe_offset=orr + 8] = fr[1]
        OR[unsafe_offset=orr + 9] = bt[0]
        OR[unsafe_offset=orr + 10] = bt[1]
        OR[unsafe_offset=orr + 11] = F(nsup)
        for a in range(nsup):
            OR[unsafe_offset=orr + 12 + a] = F(sup[a])
            OR[unsafe_offset=orr + 12 + NSUP + a] = Jn[a]
            OR[unsafe_offset=orr + 12 + 2 * NSUP + a] = Jt0[a]
            OR[unsafe_offset=orr + 12 + 3 * NSUP + a] = Jt1[a]
        c += TPB
    # the scalar rows: the engine's builder on the arm's records (the
    # vertices' slides have no range and no frictionloss), then the metric
    if thread_idx.x == 0:
        var joints = tile[NJ, MODEL_JOINT_SIZE](MB.unsafe_offset(M_JOINT))
        var meta = tile[MODEL_META_SIZE](MB.unsafe_offset(M_META))
        var qpos = tile[1, NA](ST.unsafe_offset(qp))
        var qvel = tile[1, NA](ST.unsafe_offset(qv))
        var diw = tile[NA](MB.unsafe_offset(M_DIW))
        var minv = tile[1, NA * NA](AWS.unsafe_offset(aw + A_M))
        var sr_dof = Scratch[Int, SCAP](SCAP, fill=0)
        var sr_kind = Scratch[Int, SCAP](SCAP, fill=0)
        var sr_sign = Scratch[F, SCAP](SCAP, fill=F(0))
        var sr_D = Scratch[F, SCAP](SCAP, fill=F(0))
        var sr_R = Scratch[F, SCAP](SCAP, fill=F(0))
        var sr_bias = Scratch[F, SCAP](SCAP, fill=F(0))
        var sr_floss = Scratch[F, SCAP](SCAP, fill=F(0))
        var ns = build_scalar_rows[GDT, SCAP, DISCRETE=True](
            0, AD, qpos, qvel, joints, meta, diw, minv, sr_dof, sr_kind, sr_sign, sr_D, sr_R, sr_bias, sr_floss,
        )
        var os_ = w * ORS
        OS[unsafe_offset=os_] = F(ns)
        for r in range(ns):
            var wp = AWS[unsafe_offset=aw + A_WP + sr_dof[r]]
            var wm = AWS[unsafe_offset=aw + A_WM + sr_dof[r]]
            if wp > F(1e-15) and wm > F(0):
                var wr = wm / wp
                sr_D[r] = sr_D[r] / wr
                sr_R[r] = sr_R[r] * wr
            var b = os_ + 1 + 7 * r
            OS[unsafe_offset=b] = F(sr_dof[r])
            OS[unsafe_offset=b + 1] = F(sr_kind[r])
            OS[unsafe_offset=b + 2] = sr_sign[r]
            OS[unsafe_offset=b + 3] = sr_D[r]
            OS[unsafe_offset=b + 4] = sr_R[r]
            OS[unsafe_offset=b + 5] = sr_bias[r]
            OS[unsafe_offset=b + 6] = sr_floss[r]


@always_inline
def _dw(SHM: PX, sh: Int, fdamp: Float64, h_: F) -> F:
    """h^2 + h * damping, shell sh's damping times the world's factor (the
    float64 product, as the single shell's `PW_DAMP` held it)."""
    var damp_ = F(SHM[unsafe_offset=NSHM * sh + SH_DAMP] * fdamp)
    return h_ * h_ + h_ * damp_


def mtk(RP: PI, SRCK: PI, SRCI: PI, KD: P, KP: P, AWS: P, OUTA: P, ST: P, VPP: PI, VPL: PI, VDA: PI, PAB: PI,
        MTV: P, FS: P, nq_: Int64, nv_: Int64, nvert_: Int64, npair_: Int64, nnz_: Int64, h_: F, PW: PX,
        kst_: Int64, mst_: Int64, fst_: Int64, FVS: PI, SHM: PX, VSH: PI):
    """One thread a row. A slot's source: 0 the arm's M (index r*6+c),
    1 a vertex's diagonal: mass + dw*K (index (v*9 + 3r+r) | mass v),
    2 a vertex block's off-diagonal dw*K (index v*9 + 3*max+min),
    3 a pair block's entry dw*K (index p*9 + 3r+c). Then FSM for the row.
    dw = h^2 + h * damping, damping the vertex's shell's (`params.SH_DAMP`,
    a pair's two vertices are one shell's) times world w's factor
    (`params.PW_DAMP`).
    v is the shell's vertex (KD holds the shell's n); a dof's free vertex
    k is `FVS[k]`; VPP/VPL list free vertex k's pairs whose two vertices
    are free (a pinned vertex's velocity is 0: its pair adds no shift), and
    VDA is a shell vertex's first dof (-1 pinned)."""
    var w = block_idx.x
    var nq = Int(nq_)
    var nv = Int(nv_)
    var nvert = Int(nvert_)
    var npair = Int(npair_)
    var nnz = Int(nnz_)
    var aw = w * AW
    var ob = w * (AW + 4 * nv)
    var qv = w * (nq + nv) + nq
    var fdamp = PW[unsafe_offset=w * NPW + PW_DAMP]
    var kst = Int(kst_)
    var mst = Int(mst_)
    var fst = Int(fst_)
    var r = thread_idx.x
    while r < nv:
        for p in range(Int(RP[unsafe_offset=r]), Int(RP[unsafe_offset=r + 1])):
            var kind = Int(SRCK[unsafe_offset=p])
            var ix = Int(SRCI[unsafe_offset=p])
            var v: F
            if kind == 0:
                v = AWS[unsafe_offset=aw + A_M + ix]
            elif kind == 1:
                var dw = _dw(SHM, Int(VSH[unsafe_offset=ix // 9]), fdamp, h_)
                v = OUTA[unsafe_offset=ob + AW + r] + dw * KD[unsafe_offset=w * kst + ix]
            elif kind == 2:
                var dw = _dw(SHM, Int(VSH[unsafe_offset=ix // 9]), fdamp, h_)
                v = dw * KD[unsafe_offset=w * kst + ix]
            else:
                var dw = _dw(SHM, Int(VSH[unsafe_offset=Int(PAB[unsafe_offset=2 * (ix // 9)])]), fdamp, h_)
                v = dw * KP[unsafe_offset=w * kst + ix]
            MTV[unsafe_offset=w * mst + p] = v
        # FSM = fnet + mshift; the shift in `add_metric`'s order for this dof
        var fnv = AWS[unsafe_offset=aw + A_FNET + r] if r < NA else OUTA[unsafe_offset=ob + AW + 2 * nv + r]
        var sh = F(0)
        if r >= NA:
            var vt = (r - NA) // 3
            var rr = (r - NA) % 3
            var da = NA + 3 * vt
            var sv = Int(FVS[unsafe_offset=vt])
            for c in range(3):
                sh -= h_ * KD[unsafe_offset=w * kst + 9 * sv + 3 * rr + c] * ST[unsafe_offset=qv + da + c]
            for q in range(Int(VPP[unsafe_offset=vt]), Int(VPP[unsafe_offset=vt + 1])):
                var pr = Int(VPL[unsafe_offset=q])
                var p = pr // 2
                var role = pr % 2
                var oa = Int(VDA[unsafe_offset=Int(PAB[unsafe_offset=2 * p])])
                var obb = Int(VDA[unsafe_offset=Int(PAB[unsafe_offset=2 * p + 1])])
                if role == 0:
                    for c in range(3):
                        sh -= h_ * KP[unsafe_offset=w * kst + 9 * p + 3 * rr + c] * ST[unsafe_offset=qv + obb + c]
                else:
                    for k in range(3):
                        sh -= h_ * KP[unsafe_offset=w * kst + 9 * p + 3 * k + rr] * ST[unsafe_offset=qv + oa + k]
        FS[unsafe_offset=w * fst + r] = fnv + sh
        r += TPB
