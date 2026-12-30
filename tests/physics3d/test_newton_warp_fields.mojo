"""The one-warp Newton kernel against the blocked kernel, from the same state.

`solve_newton_warp` (`noeira/physics3d/solver/newton_warp.mojo`: one warp a
world, a contact as three frame rows on its dof support) solves the problem
`solve_newton_blocked` solves, with its sums taken in another order. This file
runs both on the device from one state and asks that they agree to the
solver's tolerance, on seven models:

  - Walker2D: a planar root, every hinge limited;
  - mjlab's Unitree G1: a free root, 35 dofs, 64 contacts;
  - the Ant (14 dofs) and Berkeley Humanoid Lite (28): free roots on fewer
    dofs than a warp has lanes;
  - the Gym Humanoid (23 dofs), whose two tendons put no row in the solve;
  - the SO-101 arm and three loose boxes, 24 dofs on four trees. Two boxes
    are stacked on the floor: a contact between two TREES, whose support is
    two whole chains with no common part.

And THE ELLIPTIC CONE, whose contacts the kernel builds and solves on rows
scaled by their friction (`solver/ell_round`):

  - the mjlab G1 and a box to carry, the model's own cone (`impratio` 3) and
    condim 4, the box on the floor against the legs, then against the torso
    and the arms: three kinds of contact in one solve, condim 1 (the body),
    3 (the feet) and 4 (the box);
  - the G1 lying and Walker2D, pyramidal models solved here as elliptic ones
    with `impratio` 3: condim 3, where a contact has three frame rows.

Four worlds a model: one near its reference pose, one with a hinge past its
upper limit, one with a hinge under its lower limit, one with large joint
angles. The G1 a second time flat on the floor, for a world with more
contacts than a warp has lanes. Three solves on that one state:

  [cold]     no warm start
  [warm]     the warm start is the cold solve's answer: each kernel must then
             take FEWER iterations than cold, which it cannot if it ignores
             `qacc_warmstart`
  [friction] dry friction (`frictionloss`) written on every third joint: the
             answer must MOVE from [warm]'s (the rows are live) and the two
             kernels must still agree

Compared: `qacc_constrained` and the solved contact forces
(`CONTACT_IDX_FORCE_*`, the torsion over its friction, so in newtons like the
others), each relative to its world's largest value; and the
Newton iterations, which a wrong Hessian, factor or triangular solve raises
while leaving the answer where it was (at most `ITER_SLACK` more over the
four worlds).

What makes the comparison bite, checked on every run: on the elliptic cone,
contacts that slide (on the cone's surface) and contacts that stick (inside
it), and at condim 4 a torsion; contacts in every world,
the limit rows of worlds 1 and 2 violated, the solve moving `qacc` away from
the smooth acceleration, and on the G1 and the boxes a contact between two
moving bodies (on the G1 its support is the two chains minus their common
part).

And which models `solve_newton` sends to the kernel, as far as it depends on
the tendons (`_tendon_rule`): the Humanoid as it is, not once one of its
tendons is limited or an equality, and not dm_control's quadruped.

THE KERNEL'S FORMS (`noeira/physics3d/gpu/warp_steps.mojo`). Every solve is
run with none of the newer forms and with all of them, the packed `M` of
`mass_matrix_warp` included, whatever the build's switches are; `-D FORM=<m>`
runs the bit mask `m` in place of "all": 1 the packed `M`, 2 the broadcast
factor, 4 the contact rows, 8 the Hessian's schedule, 16 the line search.

NVIDIA, where the reference is the blocked kernel; or Metal (a simdgroup has
the warp's 32 lanes and its shuffles), where that kernel does not fit and the
reference is the CPU's solver, its smooth dynamics and its detection
included: the arithmetic is checked on a laptop, not the route nor the speed.

Run: pixi run -e nvidia mojo run -I . tests/physics3d/test_newton_warp_fields.mojo
     (or -e apple; `-D CASE=<k>` for one case)
"""

from std.math import abs, sqrt
from std.sys import get_defined_int
from max.gpu.host import default_accelerator
from max.gpu.host import DeviceContext

from noeira.physics3d.fields import (
    Data,
    Model,
    DynamicsScratch,
    ContactScratch,
    DimsLike,
)
from noeira.physics3d.types import ConeType
from noeira.physics3d.joint_types import JNT_HINGE, JNT_SLIDE, JNT_FREE
from noeira.physics3d.model.model_def import ModelDefLike
from noeira.physics3d.model.model_dims import ModelDims
from noeira.physics3d.integrator.euler import (
    _armature_env,
    _armature_kernel,
    _fnet_passive_env,
    _qacc_writeback_env,
    _fnet_passive_kernel,
    _qacc_writeback_kernel,
)
from noeira.physics3d.kinematics.forward_kinematics import (
    forward_kinematics,
    compute_body_velocities,
)
from noeira.physics3d.dynamics.subtree_com import compute_subtree_com
from noeira.physics3d.dynamics.cdof import compute_cdof
from noeira.physics3d.dynamics.mass_matrix import compute_mass_matrix
from noeira.physics3d.dynamics.warp_crba import mass_matrix_warp
from noeira.physics3d.dynamics.ldl import ldl_factor, ldl_solve, compute_m_inv
from noeira.physics3d.dynamics.rne import compute_bias_forces_rne
from noeira.physics3d.collision.contact_detection import detect_contacts
from noeira.physics3d.solver.newton_solve import (
    newton_warp_takes,
    tendons_build_rows,
    solve_newton,
    solve_newton_blocked,
    solve_newton_warp,
)
from noeira.physics3d.solver.je_budget import je_ws_size, newton_warp_route
from noeira.physics3d.solver.newton_warp import (
    WARP_PROFILE,
    WARP_PROFILE_SLOTS,
    newton_warp_profile_base,
)
from noeira.physics3d.gpu.constants import (
    META_IDX_NUM_CONTACTS,
    META_IDX_NEWTON_ITER,
    METADATA_SIZE,
    CONTACT_SIZE,
    CONTACT_IDX_BODY_A,
    CONTACT_IDX_BODY_B,
    CONTACT_IDX_FORCE_N,
    CONTACT_IDX_FORCE_T1,
    CONTACT_IDX_FORCE_T2,
    CONTACT_IDX_FORCE_TORSION,
    CONTACT_IDX_FRICTION,
    CONTACT_IDX_FRICTION_SPIN,
    CONTACT_IDX_CONDIM,
    MODEL_META_IDX_IMPRATIO,
    MODEL_JOINT_SIZE,
    JOINT_IDX_TYPE,
    JOINT_IDX_QPOS_ADR,
    JOINT_IDX_RANGE_MIN,
    JOINT_IDX_RANGE_MAX,
    JOINT_IDX_FRICTIONLOSS,
    MODEL_TENDON_SIZE,
    TENDON_IDX_IS_EQUALITY,
    TENDON_IDX_LIMITED,
)
from noeira.envs.dm_control.quadruped.quadruped_xml import DMQuadrupedWalkModel
from noeira.envs.humanoid.humanoid_xml import HumanoidModel
from noeira.envs.walker2d.walker2d_xml import Walker2dModel
from noeira.envs.ant.ant_xml import AntModel
from noeira.envs.robots.berkeley_humanoid_lite_xml import (
    BerkeleyHumanoidLiteModel,
)
from noeira.envs.robots.so101_park_xml import (
    SoArm101ParkK3Model,
    PARK_NMESH_VERTS,
)
from noeira.envs.robots.unitree_g1_mjlab_box_xml import (
    G1M_BOX_QPOS,
    UnitreeG1MjlabBoxModel,
)
from noeira.envs.robots.unitree_g1_mjlab_xml import UnitreeG1MjlabModel
from noeira.envs.robots.unitree_g1_mjlab_config import UnitreeG1MjlabConfig

comptime DTYPE = DType.float32
comptime B = 4
# Both kernels stop on the same rules at a tolerance of 1e-6 on the scaled
# gradient; they stop at iterates that differ by what a float32 sum's order
# moves. Measured on an RTX 5090 (2026-12-14), the worst of the six solves:
# qacc 1.1e-5 (Walker2D, cold), forces 5.5e-6 (the G1, cold); the two kernels
# took the same number of iterations in every solve.
comptime TOL_QACC = 2e-4
comptime TOL_FORCE = 2e-4
comptime FLOSS = 4.0
# What dry friction must move the answer by, for its rows to count as live.
comptime LIVE_FRICTION = 5.0 * TOL_QACC
comptime ITER_SLACK: Int = 2
comptime ON_NVIDIA: Bool = default_accelerator().is_nvidia_gpu()
# Which solver, or which forms of the warp kernel.
comptime REFERENCE: Int = -1
comptime FORM: Int = get_defined_int["FORM", 31]()
comptime ONE_CASE: Int = get_defined_int["CASE", -1]()


def _prep_cpu[
    D: DimsLike
](
    mut d: Data[DTYPE, D, B],
    mut mf: Model[DTYPE, D],
    mut scratch: DynamicsScratch[DTYPE, D, B],
) raises:
    """`_prep` on the host, from the host's copy of the state."""
    forward_kinematics["cpu", DTYPE, BATCH=B](d, mf)
    compute_body_velocities["cpu", DTYPE, BATCH=B](d, mf)
    compute_subtree_com["cpu", DTYPE, BATCH=B](d, mf)
    compute_cdof["cpu", DTYPE, BATCH=B](d, mf, scratch)
    compute_mass_matrix["cpu", DTYPE, BATCH=B](d, mf, scratch)
    for e in range(B):
        _armature_env[DTYPE](
            e, d.dims,
            mf.joints.tt["cpu", D.NJOINT, MODEL_JOINT_SIZE](),
            scratch.M.tt["cpu", B, D.NV * D.NV](),
        )
    ldl_factor["cpu", DTYPE, BATCH=B](mf, scratch)
    compute_m_inv["cpu", DTYPE, BATCH=B](mf, scratch)
    compute_bias_forces_rne["cpu", DTYPE, BATCH=B](d, mf, scratch)
    for e in range(B):
        _fnet_passive_env[DTYPE](
            e, d.dims,
            d.qpos.tt["cpu", B, D.NQ](),
            d.qvel.tt["cpu", B, D.NV](),
            d.qfrc.tt["cpu", B, D.NV](),
            mf.joints.tt["cpu", D.NJOINT, MODEL_JOINT_SIZE](),
            scratch.bias.tt["cpu", B, D.NV](),
            scratch.fnet.tt["cpu", B, D.NV](),
        )
    ldl_solve["cpu", DTYPE, BATCH=B](mf, scratch)
    for e in range(B):
        _qacc_writeback_env[DTYPE](
            e, d.dims,
            scratch.qacc_ws.tt["cpu", B, D.NV](),
            d.qacc.tt["cpu", B, D.NV](),
            scratch.qacc_constrained.tt["cpu", B, D.NV](),
        )
    detect_contacts["cpu", DTYPE, BATCH=B](d, mf)


def _prep[
    D: DimsLike
](
    mut d: Data[DTYPE, D, B],
    mut mf: Model[DTYPE, D],
    mut scratch: DynamicsScratch[DTYPE, D, B],
    ctx: Optional[DeviceContext[]],
) raises:
    """The smooth dynamics and the detection, as `EulerIntegrator.step` runs
    them up to the constraint solve."""
    forward_kinematics["gpu", DTYPE, BATCH=B](d, mf, ctx)
    compute_body_velocities["gpu", DTYPE, BATCH=B](d, mf, ctx)
    compute_subtree_com["gpu", DTYPE, BATCH=B](d, mf, ctx)
    compute_cdof["gpu", DTYPE, BATCH=B](d, mf, scratch, ctx)
    compute_mass_matrix["gpu", DTYPE, BATCH=B](d, mf, scratch, ctx)
    ctx.value().enqueue_function[_armature_kernel[DTYPE, D.NV, D.NJOINT, B]](
        mf.joints.tt["gpu", D.NJOINT, MODEL_JOINT_SIZE](),
        scratch.M.tt["gpu", B, D.NV * D.NV](),
        grid_dim=(B,),
        block_dim=(1,),
    )
    ldl_factor["gpu", DTYPE, BATCH=B](mf, scratch, ctx)
    compute_m_inv["gpu", DTYPE, BATCH=B](mf, scratch, ctx)
    compute_bias_forces_rne["gpu", DTYPE, BATCH=B](d, mf, scratch, ctx)
    ctx.value().enqueue_function[
        _fnet_passive_kernel[DTYPE, D.NQ, D.NV, D.NJOINT, B]
    ](
        d.qpos.tt["gpu", B, D.NQ](),
        d.qvel.tt["gpu", B, D.NV](),
        d.qfrc.tt["gpu", B, D.NV](),
        mf.joints.tt["gpu", D.NJOINT, MODEL_JOINT_SIZE](),
        scratch.bias.tt["gpu", B, D.NV](),
        scratch.fnet.tt["gpu", B, D.NV](),
        grid_dim=(B,),
        block_dim=(1,),
    )
    ldl_solve["gpu", DTYPE, BATCH=B](mf, scratch, ctx)
    ctx.value().enqueue_function[_qacc_writeback_kernel[DTYPE, D.NV, B]](
        scratch.qacc_ws.tt["gpu", B, D.NV](),
        d.qacc.tt["gpu", B, D.NV](),
        scratch.qacc_constrained.tt["gpu", B, D.NV](),
        grid_dim=(B,),
        block_dim=(1,),
    )
    detect_contacts["gpu", DTYPE, BATCH=B](d, mf, ctx)


@fieldwise_init
struct _Solved(Copyable, Movable):
    """One solve's answer on the host."""

    var qacc: List[Float64]
    var force: List[Float64]  # [world][contact][n, t1, t2, torsion / its mu]
    var ncon: List[Int]
    var iters: Int  # Newton iterations, summed over the worlds
    var self_contacts: Int
    var sliding: Int  # contacts on the elliptic cone's surface
    var sticking: Int  # and inside it, with a force
    var torsion: Float64  # the largest, over its friction


def _worst(a: List[Float64], b: List[Float64], per_world: Int) -> Float64:
    """The largest `|a - b|` of a world over that world's largest `|b|`
    (floored at 1), over the worlds."""
    var worst = Float64(0)
    for w in range(B):
        var big = Float64(1)
        var diff = Float64(0)
        for i in range(per_world):
            var vb = abs(b[w * per_world + i])
            if vb > big:
                big = vb
            var dd = abs(a[w * per_world + i] - b[w * per_world + i])
            if dd > diff:
                diff = dd
        if diff / big > worst:
            worst = diff / big
    return worst


def _solve[
    D: DimsLike, JE_WS: Int, CONE: Int, CONDIM: Int, HOW: Int
](
    mut d: Data[DTYPE, D, B],
    mut mf: Model[DTYPE, D],
    mut scratch: DynamicsScratch[DTYPE, D, B],
    mut cscratch: ContactScratch[DTYPE, D, B, JE_WS],
    ctx: DeviceContext[],
    mut smooth: List[Float64],
) raises -> _Solved:
    """Prepare the state again, then one solve: by the reference, or by the
    warp kernel in the forms of the mask `HOW`. `smooth` takes the smooth
    acceleration the solve started from."""
    comptime NV = D.NV
    comptime MC = D.MAX_CONTACTS
    comptime warp = HOW != REFERENCE
    comptime HOST = not warp and not ON_NVIDIA
    comptime if HOST:
        _prep_cpu[D](d, mf, scratch)
    else:
        _prep[D](d, mf, scratch, Optional(ctx))
        scratch.qacc_constrained.download(ctx)
    smooth.clear()
    for i in range(B * NV):
        smooth.append(Float64(scratch.qacc_constrained.data[i]))
    comptime if warp:
        comptime if HOW & 1 != 0:
            mass_matrix_warp[DTYPE, D, B, True](d, mf, scratch, ctx)
        solve_newton_warp[
            DTYPE, BATCH=B, JE_WS=JE_WS, CONE_TYPE=CONE, MAX_CONDIM=CONDIM,
            M_PACKED = HOW & 1 != 0,
            CHOL_BCAST = HOW & 2 != 0,
            CON_ROWS = HOW & 4 != 0,
            HESS_SCHED = HOW & 8 != 0,
            LS_REGS = HOW & 16 != 0,
        ](d, mf, scratch, cscratch, Optional(ctx))
    elif HOST:
        solve_newton[
            "cpu", DTYPE, CONE_TYPE=CONE, BATCH=B, JE_WS=JE_WS,
            MAX_CONDIM=CONDIM,
        ](d, mf, scratch, cscratch)
    else:
        solve_newton_blocked[
            "gpu", DTYPE, CONE_TYPE=CONE, BATCH=B, JE_WS=JE_WS,
            MAX_CONDIM=CONDIM,
        ](d, mf, scratch, cscratch, Optional(ctx))
    comptime if not HOST:
        scratch.qacc_constrained.download(ctx)
        d.contacts.download(ctx)
        d.meta.download(ctx)
    comptime if WARP_PROFILE:
        # a measurement build of the kernel: a world's cycles by phase
        if warp:
            cscratch.solver.download(ctx)
            comptime WS = 81 * MC + 12 * MC * NV
            for w in range(B):
                var line = String("      world ") + String(w) + " iterations " + String(
                    Int(d.meta.data[w * METADATA_SIZE + META_IDX_NEWTON_ITER])
                ) + " cycles [warm | grad hess factor solve Mp ls step | contacts dofs M start]:"
                for k in range(WARP_PROFILE_SLOTS):
                    line += " " + String(
                        Int(cscratch.solver.data[w * WS + newton_warp_profile_base[NV, MC, CONDIM]() + k])
                    )
                print(line)
    var out = _Solved(List[Float64](), List[Float64](), List[Int](), 0, 0, 0, 0, 0.0)
    for i in range(B * NV):
        out.qacc.append(Float64(scratch.qacc_constrained.data[i]))
    for w in range(B):
        var nc = Int(d.meta.data[w * METADATA_SIZE + META_IDX_NUM_CONTACTS])
        out.ncon.append(nc)
        out.iters += Int(d.meta.data[w * METADATA_SIZE + META_IDX_NEWTON_ITER])
        for c in range(MC):
            var co = (w * MC + c) * CONTACT_SIZE
            var live = c < nc
            var fn_c = Float64(0)
            var f1_c = Float64(0)
            var f2_c = Float64(0)
            var f3_c = Float64(0)
            if live:
                fn_c = Float64(d.contacts.data[co + CONTACT_IDX_FORCE_N])
                f1_c = Float64(d.contacts.data[co + CONTACT_IDX_FORCE_T1])
                f2_c = Float64(d.contacts.data[co + CONTACT_IDX_FORCE_T2])
                if (
                    d.contacts.data[co + CONTACT_IDX_BODY_A] > 0
                    and d.contacts.data[co + CONTACT_IDX_BODY_B] > 0
                ):
                    out.self_contacts += 1
                var dim = Int(d.contacts.data[co + CONTACT_IDX_CONDIM])
                if CONE == ConeType.ELLIPTIC and dim > 1 and fn_c > 1.0:
                    var mu = Float64(d.contacts.data[co + CONTACT_IDX_FRICTION])
                    if dim > 3:
                        f3_c = Float64(
                            d.contacts.data[co + CONTACT_IDX_FORCE_TORSION]
                        ) / Float64(
                            d.contacts.data[co + CONTACT_IDX_FRICTION_SPIN]
                        )
                    var t = sqrt((f1_c * f1_c + f2_c * f2_c) / (mu * mu) + f3_c * f3_c)
                    if t > 0.999 * fn_c:
                        out.sliding += 1
                    else:
                        out.sticking += 1
                    out.torsion = max(out.torsion, abs(f3_c))
            out.force.append(fn_c)
            out.force.append(f1_c)
            out.force.append(f2_c)
            out.force.append(f3_c)
    return out^


def _compare(
    name: String,
    tag: String,
    blocked: _Solved,
    warp_s: _Solved,
    smooth: List[Float64],
    nv: Int,
    mc: Int,
) raises:
    """The two kernels' answers on one state, and that the state asks
    something of them."""
    for w in range(B):
        if blocked.ncon[w] != warp_s.ncon[w]:
            raise Error(name + " " + tag + ": the two solves saw different contacts")
        if blocked.ncon[w] == 0:
            raise Error(name + " " + tag + ": world " + String(w) + " has no contact")
    var moved = _worst(blocked.qacc, smooth, nv)
    var eq = _worst(warp_s.qacc, blocked.qacc, nv)
    var ef = _worst(warp_s.force, blocked.force, mc * 4)
    var fmax = Float64(0)
    for i in range(len(blocked.force)):
        if abs(blocked.force[i]) > fmax:
            fmax = abs(blocked.force[i])
    print(
        "  [", tag, "] contacts", blocked.ncon[0], blocked.ncon[1],
        blocked.ncon[2], blocked.ncon[3], " iterations blocked",
        blocked.iters, "warp", warp_s.iters, " qacc moved by the solve",
        moved, " largest force", fmax,
    )
    print("      warp vs blocked: qacc", eq, " forces", ef)
    if moved < 0.05:
        raise Error(name + " " + tag + ": the solve does not move qacc (" + String(moved) + "): nothing is compared")
    if fmax < 1.0:
        raise Error(name + " " + tag + ": no contact force above 1 N")
    if eq > TOL_QACC:
        raise Error(name + " " + tag + ": qacc differs by " + String(eq) + " (bar " + String(TOL_QACC) + ")")
    if ef > TOL_FORCE:
        raise Error(name + " " + tag + ": contact forces differ by " + String(ef) + " (bar " + String(TOL_FORCE) + ")")
    # A wrong Hessian, factor or solve still descends (the line search sees
    # to it) and can reach the same answer, late. The two kernels take the
    # same Newton step up to rounding, so their iteration counts are compared,
    # summed over the worlds: equal on the RTX 5090 for every solve of this
    # file, two of slack. (The factor's rows past 32 halved cost three.)
    if warp_s.iters > blocked.iters + ITER_SLACK:
        raise Error(
            name + " " + tag + ": the warp kernel takes " + String(warp_s.iters) + " iterations, the blocked kernel "
            + String(blocked.iters) + ": its step is not the Newton step"
        )


def _case[
    MODEL: ModelDefLike,
    NMV: Int,
    NHF: Int,
    NMT: Int,
    CONE: Int = ConeType.PYRAMIDAL,
    CONDIM: Int = 3,
](
    ctx: DeviceContext[],
    name: String,
    root_z: Float64,
    amp: Float64,
    lying: Bool = False,
    planar: Bool = False,
    two_bodies: Bool = False,
    box_z: Float64 = 0.0,
    impratio: Float64 = 0.0,
) raises:
    """`planar`: the first three joints are a planar root. `two_bodies`: some
    contact must be between two moving bodies. Free joints after the first
    joint are 4 cm boxes: the second is put on the first, the others lie on
    the floor; with `box_z`, one large box in front of the robot at that
    height. `CONE` and `CONDIM` are what both kernels solve with, the model's
    own or not; `impratio` replaces the model's when positive."""
    comptime MD = ModelDims[
        MODEL, nmesh_verts=NMV, nhfield_data=NHF, nmesh_tri=NMT
    ]
    comptime NQ = MD.NQ
    comptime NV = MD.NV
    comptime NJOINT = MD.NJOINT
    comptime MC = MD.MAX_CONTACTS
    comptime JE_WS = je_ws_size[
        DTYPE, NV, NJOINT, MD.NTENDON, MD.NEQUALITY, MC, CONDIM,
        CONE_TYPE=CONE,
    ]()
    comptime ROUTED = newton_warp_route[
        NV, MD.NBODY, MD.NEQUALITY, MC, CONDIM, CONE, 0, False,
    ]()
    print(
        "--- ", name, ": nv", NV, " contacts cap", MC, " routed to the warp"
        " kernel by `solve_newton`:", ROUTED,
    )
    if not ROUTED:
        raise Error(name + ": `newton_warp_route` refuses this cone and condim")

    var mf = Model[DTYPE, MD]()
    MODEL.init_fields[DTYPE](ctx, mf)
    if tendons_build_rows(mf) or (ON_NVIDIA and not newton_warp_takes(mf)):
        raise Error(name + ": `solve_newton` keeps this model on the blocked kernel")
    if impratio > 0:
        mf.meta.data[MODEL_META_IDX_IMPRATIO] = Scalar[DTYPE](impratio)
        mf.meta.upload(ctx)
    var d = Data[DTYPE, MD, B]()

    # ── the state: four worlds ──────────────────────────────────────────────
    var free_root = Int(mf.joints.data[JOINT_IDX_TYPE]) == JNT_FREE
    var n_up = 0
    var n_lo = 0
    for w in range(B):
        for i in range(NQ):
            d.qpos.data[w * NQ + i] = 0
        var a_w = amp * (Float64(w) + 1.0) / 2.0  # world 3: twice `amp`
        var lim_seen = 0
        var boxes = 0
        for j in range(NJOINT):
            var jo = j * MODEL_JOINT_SIZE
            var jtype = Int(mf.joints.data[jo + JOINT_IDX_TYPE])
            if jtype == JNT_FREE and j > 0:
                var bo = w * NQ + Int(mf.joints.data[jo + JOINT_IDX_QPOS_ADR])
                var yaw = 0.15 * Float64(w + boxes)
                var yn = sqrt(1.0 + yaw * yaw)
                if box_z > 0:
                    d.qpos.data[bo + 0] = 0.25
                    d.qpos.data[bo + 1] = 0
                    d.qpos.data[bo + 2] = Scalar[DTYPE](box_z)
                    d.qpos.data[bo + 3] = Scalar[DTYPE](1.0 / yn)
                    d.qpos.data[bo + 6] = Scalar[DTYPE](yaw / yn)
                    continue
                var up = boxes == 1
                d.qpos.data[bo + 0] = Scalar[DTYPE](
                    0.5 + (0.004 * Float64(w) if up else 0.0)
                )
                d.qpos.data[bo + 1] = Scalar[DTYPE](
                    0.1 * Float64(boxes) if not up else 0.003
                )
                d.qpos.data[bo + 2] = Scalar[DTYPE](0.0575 if up else 0.019)
                d.qpos.data[bo + 3] = Scalar[DTYPE](1.0 / yn)
                d.qpos.data[bo + 6] = Scalar[DTYPE](yaw / yn)
                boxes += 1
                continue
            if jtype != JNT_HINGE and jtype != JNT_SLIDE:
                continue
            var adr = Int(mf.joints.data[jo + JOINT_IDX_QPOS_ADR])
            if planar and j < 3:
                continue  # the planar root: set below
            var q = a_w * Float64((w * 7 + j * 5) % 11 - 5) / 5.0
            var rmin = Float64(mf.joints.data[jo + JOINT_IDX_RANGE_MIN])
            var rmax = Float64(mf.joints.data[jo + JOINT_IDX_RANGE_MAX])
            if rmin >= -1e9 and rmax <= 1e9:
                if q > rmax - 0.05:
                    q = rmax - 0.05
                if q < rmin + 0.05:
                    q = rmin + 0.05
                # the second limited hinge of world 1 over its range, the
                # third of world 2 under it
                if w == 1 and lim_seen == 1:
                    q = rmax + 0.05
                    n_up += 1
                if w == 2 and lim_seen == 2:
                    q = rmin - 0.03
                    n_lo += 1
                lim_seen += 1
            d.qpos.data[w * NQ + adr] = Scalar[DTYPE](q)
        if free_root:
            var qx = 0.04 * Float64(w)
            var qy = -0.03 * Float64(w)
            var qw = 1.0
            if lying:
                # a quarter turn about y: the robot flat on the floor
                qy += 1.0
            var qn = sqrt(qw * qw + qx * qx + qy * qy)
            d.qpos.data[w * NQ + 2] = Scalar[DTYPE](root_z)
            d.qpos.data[w * NQ + 3] = Scalar[DTYPE](qw / qn)
            d.qpos.data[w * NQ + 4] = Scalar[DTYPE](qx / qn)
            d.qpos.data[w * NQ + 5] = Scalar[DTYPE](qy / qn)
            d.qpos.data[w * NQ + 6] = 0
        elif planar:
            d.qpos.data[w * NQ + 1] = Scalar[DTYPE](root_z)
        for i in range(NV):
            d.qvel.data[w * NV + i] = Scalar[DTYPE](
                Float64((w * 7 + i * 5) % 7 - 3) / 20.0
            )
            d.qfrc.data[w * NV + i] = Scalar[DTYPE](
                Float64((w * 13 + i * 9) % 9 - 4) / 4.0
            )
            d.qacc_warmstart.data[w * NV + i] = 0
        # falling
        if free_root or planar:
            d.qvel.data[w * NV + (2 if free_root else 1)] = -0.5
    if n_up != 1 or n_lo != 1:
        raise Error(name + ": the limit worlds were not built (the model has fewer than three limited hinges)")
    d.upload_all(ctx)

    var scratch = DynamicsScratch[DTYPE, MD, B]()
    var cscratch = ContactScratch[DTYPE, MD, B, JE_WS]()
    scratch.upload_all(ctx)
    cscratch.upload_all(ctx)

    var smooth = List[Float64]()
    # [cold]
    var cold_b = _solve[MD, JE_WS, CONE, CONDIM, REFERENCE](d, mf, scratch, cscratch, ctx, smooth)
    var cold_w = _solve[MD, JE_WS, CONE, CONDIM, 0](d, mf, scratch, cscratch, ctx, smooth)
    _compare(name, "cold", cold_b, cold_w, smooth, NV, MC)
    var cold_n = _solve[MD, JE_WS, CONE, CONDIM, FORM](d, mf, scratch, cscratch, ctx, smooth)
    _compare(name, "cold, forms " + String(FORM), cold_b, cold_n, smooth, NV, MC)
    if lying:
        # A lane has one contact a round: past 32 the warp goes round again.
        var most = 0
        for w in range(B):
            if cold_b.ncon[w] > most:
                most = cold_b.ncon[w]
        if most <= 32:
            raise Error(
                name + ": at most " + String(most) + " contacts a world: no world has more contacts than a warp"
                " has lanes"
            )
    comptime if CONE == ConeType.ELLIPTIC:
        print(
            "      contacts sliding", cold_b.sliding, "sticking",
            cold_b.sticking, " largest torsion over its friction",
            cold_b.torsion,
        )
        if cold_b.sliding == 0 or cold_b.sticking == 0:
            raise Error(name + ": no contact slides, or none sticks: a zone of the cone is not compared")
        if CONDIM > 3 and cold_b.torsion < 1.0:
            raise Error(name + ": no contact carries a torsion")
    if two_bodies and cold_b.self_contacts == 0:
        raise Error(name + ": no contact between two moving bodies")
    print("      contacts between two moving bodies:", cold_b.self_contacts)

    # [warm]: the cold answer as the warm start
    for i in range(B * NV):
        d.qacc_warmstart.data[i] = Scalar[DTYPE](cold_b.qacc[i])
    d.qacc_warmstart.upload(ctx)
    var warm_b = _solve[MD, JE_WS, CONE, CONDIM, REFERENCE](d, mf, scratch, cscratch, ctx, smooth)
    var warm_w = _solve[MD, JE_WS, CONE, CONDIM, 0](d, mf, scratch, cscratch, ctx, smooth)
    _compare(name, "warm", warm_b, warm_w, smooth, NV, MC)
    var warm_n = _solve[MD, JE_WS, CONE, CONDIM, FORM](d, mf, scratch, cscratch, ctx, smooth)
    _compare(name, "warm, forms " + String(FORM), warm_b, warm_n, smooth, NV, MC)
    if warm_b.iters >= cold_b.iters:
        raise Error(name + ": the blocked kernel's warm start saves no iteration: [warm] gates nothing")
    if warm_w.iters >= cold_w.iters or warm_n.iters >= cold_n.iters:
        raise Error(
            name + ": the warp kernel takes " + String(warm_w.iters) + " iterations from the cold answer, "
            + String(cold_w.iters) + " cold: it does not read the warm start"
        )

    # [friction]: dry friction on every third joint
    var n_fl = 0
    for j in range(NJOINT):
        var jtype = Int(mf.joints.data[j * MODEL_JOINT_SIZE + JOINT_IDX_TYPE])
        if (jtype == JNT_HINGE or jtype == JNT_SLIDE) and j % 3 == 1:
            mf.joints.data[j * MODEL_JOINT_SIZE + JOINT_IDX_FRICTIONLOSS] = FLOSS
            n_fl += 1
    if n_fl == 0:
        raise Error(name + ": no joint took dry friction")
    mf.joints.upload(ctx)
    var fr_b = _solve[MD, JE_WS, CONE, CONDIM, REFERENCE](d, mf, scratch, cscratch, ctx, smooth)
    var fr_w = _solve[MD, JE_WS, CONE, CONDIM, 0](d, mf, scratch, cscratch, ctx, smooth)
    _compare(name, "friction", fr_b, fr_w, smooth, NV, MC)
    var fr_n = _solve[MD, JE_WS, CONE, CONDIM, FORM](d, mf, scratch, cscratch, ctx, smooth)
    _compare(name, "friction, forms " + String(FORM), fr_b, fr_n, smooth, NV, MC)
    var live = _worst(fr_w.qacc, warm_w.qacc, NV)
    print("      dry friction on", n_fl, "joints moves the warp kernel's qacc by", live)
    live = min(live, _worst(fr_n.qacc, warm_n.qacc, NV))
    if live < LIVE_FRICTION:
        raise Error(name + ": dry friction moves the answer by " + String(live) + ": its rows are not live")
    print("  PASS:", name)


def _tendon_rule(ctx: DeviceContext[]) raises:
    """A tendon keeps a model on the blocked kernel when it puts a row in the
    solve, and only then."""
    comptime HD = ModelDims[
        HumanoidModel, nmesh_verts=0, nhfield_data=0, nmesh_tri=0
    ]
    var h = Model[DTYPE, HD]()
    HumanoidModel.init_fields[DTYPE](ctx, h)
    if HD.NTENDON != 2 or not newton_warp_takes(h):
        raise Error("the Humanoid's two tendons constrain nothing and keep it off the warp kernel")
    # the second tendon: a rule that looks at the first alone must not pass
    var o = MODEL_TENDON_SIZE
    h.tendons.data[o + TENDON_IDX_LIMITED] = 1
    if newton_warp_takes(h):
        raise Error("a limited tendon goes to a kernel that builds no row for it")
    h.tendons.data[o + TENDON_IDX_LIMITED] = 0
    h.tendons.data[o + TENDON_IDX_IS_EQUALITY] = 1
    if newton_warp_takes(h):
        raise Error("a tendon equality goes to a kernel that builds no row for it")

    comptime QD = ModelDims[
        DMQuadrupedWalkModel, nmesh_verts=0, nhfield_data=0, nmesh_tri=0
    ]
    var q = Model[DTYPE, QD]()
    DMQuadrupedWalkModel.init_fields[DTYPE](ctx, q)
    if newton_warp_takes(q):
        raise Error("the quadruped's tendon equalities go to a kernel that builds no row for them")
    print("  PASS: the tendons that put a row in the solve, and only they, keep a model off the warp kernel")


def main() raises:
    if not (ON_NVIDIA or default_accelerator().is_apple_gpu()):
        print("SKIP test_newton_warp_fields: needs warps of 32 lanes (NVIDIA or Metal)")
        return
    var ctx = DeviceContext()
    comptime if ON_NVIDIA:
        _tendon_rule(ctx)
    comptime if ONE_CASE < 0 or ONE_CASE == 0:
        _case[Walker2dModel, 0, 0, 0](ctx, "Walker2D", 1.10, 0.25, planar=True)
    comptime if ONE_CASE < 0 or ONE_CASE == 1:
        _case[
            UnitreeG1MjlabModel,
            UnitreeG1MjlabConfig.NMESH_VERTS,
            UnitreeG1MjlabConfig.NHFIELD_DATA,
            UnitreeG1MjlabConfig.NMESH_TRI,
        ](ctx, "Unitree G1 (mjlab)", 0.76, 0.5, two_bodies=True)
    comptime if ONE_CASE < 0 or ONE_CASE == 2:
        _case[
            UnitreeG1MjlabModel,
            UnitreeG1MjlabConfig.NMESH_VERTS,
            UnitreeG1MjlabConfig.NHFIELD_DATA,
            UnitreeG1MjlabConfig.NMESH_TRI,
        ](ctx, "Unitree G1 (mjlab), lying", 0.07, 0.5, lying=True, two_bodies=True)
    comptime assert (
        UnitreeG1MjlabBoxModel.CONE_TYPE == ConeType.ELLIPTIC
        and UnitreeG1MjlabBoxModel.MAX_CONDIM == 4
        and G1M_BOX_QPOS == UnitreeG1MjlabBoxModel.NQ - 7
    ), "the G1 and its box are not the model this file says"
    comptime if ONE_CASE < 0 or ONE_CASE == 3:
        _case[
            UnitreeG1MjlabBoxModel,
            UnitreeG1MjlabConfig.NMESH_VERTS,
            UnitreeG1MjlabConfig.NHFIELD_DATA,
            UnitreeG1MjlabConfig.NMESH_TRI,
            ConeType.ELLIPTIC,
            4,
        ](ctx, "the G1, a box at its feet", 0.76, 0.5, two_bodies=True, box_z=0.1795)
    comptime if ONE_CASE < 0 or ONE_CASE == 4:
        _case[
            UnitreeG1MjlabBoxModel,
            UnitreeG1MjlabConfig.NMESH_VERTS,
            UnitreeG1MjlabConfig.NHFIELD_DATA,
            UnitreeG1MjlabConfig.NMESH_TRI,
            ConeType.ELLIPTIC,
            4,
        ](ctx, "the G1, a box against its torso", 0.76, 0.5, two_bodies=True, box_z=0.75)
    comptime if ONE_CASE < 0 or ONE_CASE == 5:
        _case[
            UnitreeG1MjlabModel,
            UnitreeG1MjlabConfig.NMESH_VERTS,
            UnitreeG1MjlabConfig.NHFIELD_DATA,
            UnitreeG1MjlabConfig.NMESH_TRI,
            ConeType.ELLIPTIC,
        ](
            ctx, "Unitree G1 (mjlab), lying, elliptic", 0.07, 0.5, lying=True,
            two_bodies=True, impratio=3.0,
        )
    comptime if ONE_CASE < 0 or ONE_CASE == 6:
        _case[Walker2dModel, 0, 0, 0, ConeType.ELLIPTIC](
            ctx, "Walker2D, elliptic", 1.10, 0.25, planar=True, impratio=3.0
        )
    comptime if ONE_CASE < 0 or ONE_CASE == 7:
        _case[AntModel, 0, 0, 0](ctx, "Ant", 0.30, 0.3)
    comptime if ONE_CASE < 0 or ONE_CASE == 8:
        _case[BerkeleyHumanoidLiteModel, 0, 0, 0](
            ctx, "Berkeley Humanoid Lite", 0.5, 0.4
        )
    comptime if ONE_CASE < 0 or ONE_CASE == 9:
        _case[HumanoidModel, 0, 0, 0](ctx, "Humanoid", 1.0, 0.3)
    comptime if ONE_CASE < 0 or ONE_CASE == 10:
        _case[SoArm101ParkK3Model, PARK_NMESH_VERTS, 0, 0](
            ctx, "SO-101 and three boxes", 0.0, 0.3, two_bodies=True
        )
    print("test_newton_warp_fields: ALL PASS")
