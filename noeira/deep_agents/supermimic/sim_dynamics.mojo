# +--------------------------------------------------------------------------+ #
# | SuperMimic: the simulator as the dynamics of the imagined rollout
# +--------------------------------------------------------------------------+ #
"""`imagination.sm_imagine_v` moves its state by a learned world model. Here the
simulator moves it, and its own backward pass (`physics3d/adjoint`) returns the
gradient: the rewards, the critic, the termination and the policy are the same.

    begin(state, xi)       N worlds at the replayed starts. `xi` holds what the
                           start's world was drawn with: the foot friction, the
                           encoder bias, the offset of the torso's centre of mass
    forward(t, a, s, s')   one control step, recorded on a tape
    back(t, a, s, s', gs, ga)
                           ∂/∂s' (gs) becomes ∂/∂s, and ∂/∂a_t is added to ga

A STATE IS [qpos, qvel]. The heads give a cotangent of the quaternion's four
numbers; the physics takes one by dof. Each `back` converts on the way in and on
the way out, so `gs` has the world model's meaning on both sides.

THE SERVO, backward: `tau = clip(kp (q0 + scale a − bias − q) − kd q̇, ± effort)`
every substep. A motor at its limit passes nothing.

A WORLD THAT CANNOT BE TRUSTED gives no gradient for the rest of its window
(`SM_SIM_TOLERANCE`, a contact with no derivative, a pivot clamped, a number that
is not finite), and is counted (`refused`). A world whose forward step is not
finite stays at its last good state and gives none at all.

`-D SM_EXACT=1` puts it in the trainer (`SMTrainerDynamics`): the world model is
then neither trained nor called.

NVIDIA only, the mjlab G1 only: alone (`SMG1SimDynamics`), or with whatever else
its model holds (`SMG1SimDynamicsOf`; the free box: `object_sim_dynamics.mojo`).
"""

from std.math import abs, ceildiv, sqrt
from std.sys import get_defined_int

from max.gpu import global_idx
from max.gpu.host import DeviceBuffer, DeviceContext

from noeira.deep_agents.supermimic.config import SMConfigT
from noeira.deep_agents.supermimic.kinematics import FP
from noeira.deep_agents.supermimic.robot import (
    G1MjlabRobot, SMDims, SM_LANE_MASS, _G1MjlabBatchedEnv, _k_g1m_action, drop_collision_host,
)
from noeira.deep_agents.supermimic.tables import SMTables
from noeira.envs.robots.unitree_g1_mjlab_config import UnitreeG1MjlabConfig
from noeira.envs.robots.unitree_g1_mjlab_pd import G1M_N_DOF, g1m_action_scale, g1m_effort, g1m_kd, g1m_kp
from noeira.envs.robots.unitree_g1_mjlab_xml import ROOT_QVEL_SIZE, UnitreeG1MjlabModel
from noeira.nn.constants import DT
from noeira.nn.core.fill import fill_dev
from noeira.nn.core.ptr import mptr
from noeira.nn.core.tensor import TensorImpl
from noeira.physics3d.adjoint.euler_warp import (
    EulerTape, EulerVJPWarp, VJP_CLAMPED, VJP_RESIDUAL, VJP_STATS, VJP_UNKNOWN, euler_vjp_warp_refusal,
)
from noeira.physics3d.adjoint.integrate import qpos_to_tangent, tangent_to_qpos
from noeira.physics3d.constraints.lane_dr import LANE_DR_FRICTION, LANE_DR_IPOS_X, LANE_DR_STRIDE
from noeira.physics3d.model.model_def import ModelDefLike
from noeira.physics3d.types import ConeType
from noeira.physics3d.gpu.constants import (
    GEOM_IDX_BODY, GEOM_IDX_PRIORITY, META_IDX_NEWTON_ITER, METADATA_SIZE, MODEL_GEOM_SIZE, MODEL_META_IDX_SOLVER_ITERATIONS,
    MODEL_META_IDX_SOLVER_TOLERANCE,
)


comptime SM_SIM_TOLERANCE = Scalar[DT](1e-2)
"""The force left over, as a part of the largest, above which a physics step has
no gradient: its solver stopped too far from the solution. The HalfCheetah
learner's value."""

comptime SM_EXACT: Bool = get_defined_int["SM_EXACT", 0]() != 0

comptime SM_SIM_TOL_EXP: Int = get_defined_int["SM_SIM_TOL_EXP", 8]()
"""The solver's tolerance in the imagined rollouts is 1e-this (0: what the
training environment has, 1e-6 at float32). At 1e-6 a stiff contact is left with
over 1 % of the largest force unbalanced, harmless to a rollout and too much for
a gradient: 8 % of the windows of a trained policy were refused, 0.01 % at 1e-8,
for 1.5 % of the speed. The training environment keeps its own."""
comptime SM_SIM_ITERS: Int = get_defined_int["SM_SIM_ITERS", 20]()
"""The most Newton iterations of a physics step there (0: the model's own, 10).
A world stops when its solve has converged, so only the worlds that need more
pay."""

# `bad`, per world
comptime SM_SIM_OK = Scalar[DT](0)
comptime SM_SIM_DIVERGED = Scalar[DT](1)        # the forward step was not finite
# found on the way back; the first reason met is kept
comptime SM_SIM_RESIDUAL = Scalar[DT](2)        # the forward solver stopped too far from the solution
comptime SM_SIM_UNKNOWN = Scalar[DT](3)         # a contact with no derivative
comptime SM_SIM_CLAMPED = Scalar[DT](4)         # a pivot of a factor was not positive
comptime SM_SIM_NOT_FINITE = Scalar[DT](5)      # the gradient itself

# the running counts, per world: windows by `bad`, then those lost at a step the robot had already fallen before
comptime SM_SIM_DEAD: Int = 6
comptime SM_SIM_CAPPED: Int = 7                 # and those lost at a physics step that used every iteration
# the same windows by why the solver had stopped there (6), then the residual over 3e-2, over 1e-1, and the iterations
comptime SM_SIM_WHY: Int = 8
comptime SM_SIM_TALLY: Int = 17

comptime SM_SIM_DIAG: Bool = get_defined_int["NEWTON_EXIT_DIAG", 0]() != 0
comptime SM_SIM_DEAD_SURVIVAL = Scalar[DT](1e-3)

comptime _TPB: Int = 64
comptime FPi = Pointer[Int32, MutAnyOrigin]


trait SMDynamics(Movable & Deinitable):
    """What moves the imagined state. Every pointer is a device pointer, a row a
    world: states [n·S], actions [n·NDOF], xi [n·X]."""
    comptime ACTIVE: Bool
    """False: the world model does, and nothing below is called."""

    @staticmethod
    def create(ctx: Optional[DeviceContext[]], robot: String, tb: SMTables[DT]) raises -> Self:
        """`robot`: the MJCF the trainer's robot declares."""
        ...

    def report(mut self, ctx: DeviceContext[], probe: Bool) raises -> String:
        """A line on the last window; `probe`: measure the next one too."""
        ...

    def begin(mut self, ctx: DeviceContext[], n: Int, h: Int, state0: FP[DT], xi: FP[DT]) raises:
        ...

    def forward(mut self, ctx: DeviceContext[], t: Int, action: FP[DT], xi: FP[DT], s0: FP[DT], s1: FP[DT]) raises:
        """Step t: writes s1 from the simulator's own state, which is s0."""
        ...

    def back(mut self, ctx: DeviceContext[], t: Int, s0: FP[DT], s1: FP[DT], gs: FP[DT], ga: FP[DT]) raises:
        """`gs`: ∂/∂s1 in, ∂/∂s0 out. `ga`: ∂/∂a_t through the step, ADDED; 0
        for a world that has no gradient."""
        ...

    def end(mut self, ctx: DeviceContext[], survival: FP[DT]) raises:
        """The window is done: count it. `survival` [(h+1)·n], by step."""
        ...


struct SMWorldModelDynamics(SMDynamics):
    """The learned world model: `sm_imagine_v` as it always was."""
    comptime ACTIVE = False

    def __init__(out self):
        pass

    @staticmethod
    def create(ctx: Optional[DeviceContext[]], robot: String, tb: SMTables[DT]) raises -> Self:
        return Self()

    def report(mut self, ctx: DeviceContext[], probe: Bool) raises -> String:
        return String("")

    def begin(mut self, ctx: DeviceContext[], n: Int, h: Int, state0: FP[DT], xi: FP[DT]) raises:
        raise Error("SMWorldModelDynamics: the world model has no simulator")

    def forward(mut self, ctx: DeviceContext[], t: Int, action: FP[DT], xi: FP[DT], s0: FP[DT], s1: FP[DT]) raises:
        raise Error("SMWorldModelDynamics: the world model has no simulator")

    def back(mut self, ctx: DeviceContext[], t: Int, s0: FP[DT], s1: FP[DT], gs: FP[DT], ga: FP[DT]) raises:
        raise Error("SMWorldModelDynamics: the world model has no simulator")

    def end(mut self, ctx: DeviceContext[], survival: FP[DT]) raises:
        raise Error("SMWorldModelDynamics: the world model has no simulator")


@always_inline
def _finite(x: Scalar[DT]) -> Bool:
    return x == x and abs(x) < Scalar[DT](1e30)


def _k_begin[NQ: Int, NV: Int, NB: Int, X: Int](
    nl: Int64, state0: FP[DT], xi: FP[DT], com: Int64, feet: FPi, n_feet: Int64,
    qpos: FP[DT], qvel: FP[DT], qacc: FP[DT], warm: FP[DT], lane_dr: FP[DT], bad: FP[DT],
    capped: FP[DT],
):
    var l = Int(global_idx.x)
    if l >= Int(nl):
        return
    var s = state0.unsafe_offset(l * (NQ + NV))
    for i in range(NQ):
        qpos[unsafe_offset=l * NQ + i] = s[unsafe_offset=i]
    for i in range(NV):
        qvel[unsafe_offset=l * NV + i] = s[unsafe_offset=NQ + i]
        qacc[unsafe_offset=l * NV + i] = 0
        warm[unsafe_offset=l * NV + i] = 0
    var x = xi.unsafe_offset(l * X)
    for k in range(Int(n_feet)):
        var b = Int(feet[unsafe_offset=k])
        lane_dr[unsafe_offset=(l * NB + b) * LANE_DR_STRIDE + LANE_DR_FRICTION] = x[unsafe_offset=0]
    for c in range(3):
        lane_dr[unsafe_offset=(l * NB + Int(com)) * LANE_DR_STRIDE + LANE_DR_IPOS_X + c] = x[unsafe_offset=X - 3 + c]
    bad[unsafe_offset=l] = SM_SIM_OK
    capped[unsafe_offset=l] = 0


def _k_next[NQ: Int, NV: Int](
    nl: Int64, t: Int64, qpos: FP[DT], qvel: FP[DT], warm: FP[DT], s0: FP[DT], s1: FP[DT], bad: FP[DT], when: FP[DT]
):
    """s1 = the simulator's state; s0 again, in both, if it is not finite."""
    var l = Int(global_idx.x)
    if l >= Int(nl):
        return
    var a = s0.unsafe_offset(l * (NQ + NV))
    var b = s1.unsafe_offset(l * (NQ + NV))
    var ok = True
    for i in range(NQ):
        b[unsafe_offset=i] = qpos[unsafe_offset=l * NQ + i]
        ok = ok and _finite(b[unsafe_offset=i])
    for i in range(NV):
        b[unsafe_offset=NQ + i] = qvel[unsafe_offset=l * NV + i]
        ok = ok and _finite(b[unsafe_offset=NQ + i])
    if ok:
        return
    if bad[unsafe_offset=l] == SM_SIM_OK:
        when[unsafe_offset=l] = Scalar[DT](Int(t))
    bad[unsafe_offset=l] = SM_SIM_DIVERGED
    for i in range(NQ + NV):
        b[unsafe_offset=i] = a[unsafe_offset=i]
    for i in range(NQ):
        qpos[unsafe_offset=l * NQ + i] = a[unsafe_offset=i]
    for i in range(NV):
        qvel[unsafe_offset=l * NV + i] = a[unsafe_offset=NQ + i]
        warm[unsafe_offset=l * NV + i] = 0


def _k_enter[NQ: Int, NV: Int, NJ: Int, NA: Int](
    nl: Int64, joints: FP[DT], s1: FP[DT], gs: FP[DT], g_q: FP[DT], g_v: FP[DT], g_a: FP[DT]
):
    """∂/∂s1 by dof; the step's ∂/∂a cleared."""
    var l = Int(global_idx.x)
    if l >= Int(nl):
        return
    var g = gs.unsafe_offset(l * (NQ + NV))
    qpos_to_tangent[DT](NJ, joints, s1.unsafe_offset(l * (NQ + NV)), g, g_q.unsafe_offset(l * NV))
    for i in range(NV):
        g_v[unsafe_offset=l * NV + i] = g[unsafe_offset=NQ + i]
    for j in range(NA):
        g_a[unsafe_offset=l * NA + j] = 0


def _k_servo_back[NV: Int, NA: Int](nl: Int64, tau: FP[DT], g_tau: FP[DT], g_q: FP[DT], g_v: FP[DT], g_a: FP[DT]):
    """One joint of one world, one substep. `tau` is the tape's, after the clip:
    inside the limits the law is linear, and its slopes are the gains."""
    var i = Int(global_idx.x)
    if i >= Int(nl) * NA:
        return
    var l = i // NA
    var j = i % NA
    var d = l * NV + ROOT_QVEL_SIZE + j
    if not (abs(tau[unsafe_offset=d]) < Scalar[DT](g1m_effort(j))):
        return
    var g = g_tau[unsafe_offset=d]
    var kp = Scalar[DT](g1m_kp(j))
    g_a[unsafe_offset=i] += kp * Scalar[DT](g1m_action_scale(j)) * g
    g_q[unsafe_offset=d] -= kp * g
    g_v[unsafe_offset=d] -= Scalar[DT](g1m_kd(j)) * g


def _k_iters(nl: Int64, meta: FP[DT], iters: FP[DT]):
    var l = Int(global_idx.x)
    if l < Int(nl):
        iters[unsafe_offset=l] = meta[unsafe_offset=l * METADATA_SIZE + META_IDX_NEWTON_ITER]


def _k_judge(nl: Int64, t: Int64, cap: Int64, stats: FP[DT], iters: FP[DT], bad: FP[DT], when: FP[DT], capped: FP[DT],
    code: FP[DT], resid: FP[DT],
):
    var l = Int(global_idx.x)
    if l >= Int(nl) or bad[unsafe_offset=l] != SM_SIM_OK:
        return
    var s = stats.unsafe_offset(l * VJP_STATS)
    if not (s[unsafe_offset=VJP_RESIDUAL] <= SM_SIM_TOLERANCE):
        bad[unsafe_offset=l] = SM_SIM_RESIDUAL
    elif s[unsafe_offset=VJP_UNKNOWN] > 0:
        bad[unsafe_offset=l] = SM_SIM_UNKNOWN
    elif s[unsafe_offset=VJP_CLAMPED] > 0:
        bad[unsafe_offset=l] = SM_SIM_CLAMPED
    if bad[unsafe_offset=l] != SM_SIM_OK:
        when[unsafe_offset=l] = Scalar[DT](Int(t))
        var it = Int(iters[unsafe_offset=l])
        code[unsafe_offset=l] = Scalar[DT](it)
        resid[unsafe_offset=l] = s[unsafe_offset=VJP_RESIDUAL]
        comptime if SM_SIM_DIAG:
            it = it % 100
        capped[unsafe_offset=l] = Scalar[DT](1) if it >= Int(cap) else Scalar[DT](0)


def _k_leave[NQ: Int, NV: Int, NJ: Int, NA: Int](
    nl: Int64, t: Int64, joints: FP[DT], s0: FP[DT], g_q: FP[DT], g_v: FP[DT], g_a: FP[DT], gs: FP[DT], ga: FP[DT],
    bad: FP[DT], when: FP[DT],
):
    """∂/∂s0 in the state's own numbers, ∂/∂a added; both 0 for a bad world."""
    var l = Int(global_idx.x)
    if l >= Int(nl):
        return
    var g = gs.unsafe_offset(l * (NQ + NV))
    var a = ga.unsafe_offset(l * NA)
    var ok = bad[unsafe_offset=l] == SM_SIM_OK
    for i in range(NV):
        ok = ok and _finite(g_q[unsafe_offset=l * NV + i]) and _finite(g_v[unsafe_offset=l * NV + i])
    for j in range(NA):
        ok = ok and _finite(g_a[unsafe_offset=l * NA + j])
    if not ok:
        if bad[unsafe_offset=l] == SM_SIM_OK:
            bad[unsafe_offset=l] = SM_SIM_NOT_FINITE
            when[unsafe_offset=l] = Scalar[DT](Int(t))
        for i in range(NQ + NV):
            g[unsafe_offset=i] = 0
        for j in range(NA):
            a[unsafe_offset=j] = 0
        return
    tangent_to_qpos[DT](NJ, joints, s0.unsafe_offset(l * (NQ + NV)), g_q.unsafe_offset(l * NV), g)
    for i in range(NV):
        g[unsafe_offset=NQ + i] = g_v[unsafe_offset=l * NV + i]
    for j in range(NA):
        a[unsafe_offset=j] += g_a[unsafe_offset=l * NA + j]


def _k_tally(
    nl: Int64, bad: FP[DT], when: FP[DT], capped: FP[DT], survival: FP[DT], tally: FP[DT], code: FP[DT], resid: FP[DT],
):
    var l = Int(global_idx.x)
    if l >= Int(nl):
        return
    var c = tally.unsafe_offset(l * SM_SIM_TALLY)
    c[unsafe_offset=Int(bad[unsafe_offset=l])] += 1
    if bad[unsafe_offset=l] != SM_SIM_OK:
        # alive when the step began?
        if survival[unsafe_offset=Int(when[unsafe_offset=l]) * Int(nl) + l] < SM_SIM_DEAD_SURVIVAL:
            c[unsafe_offset=SM_SIM_DEAD] += 1
        c[unsafe_offset=SM_SIM_CAPPED] += capped[unsafe_offset=l]
        comptime if SM_SIM_DIAG:
            if bad[unsafe_offset=l] == SM_SIM_RESIDUAL:
                var w = Int(code[unsafe_offset=l])
                c[unsafe_offset=SM_SIM_WHY + w // 100] += 1
                c[unsafe_offset=SM_SIM_WHY + 6] += Scalar[DT](1) if resid[unsafe_offset=l] > 3e-2 else Scalar[DT](0)
                c[unsafe_offset=SM_SIM_WHY + 7] += Scalar[DT](1) if resid[unsafe_offset=l] > 1e-1 else Scalar[DT](0)
                c[unsafe_offset=SM_SIM_WHY + 8] += Scalar[DT](w % 100)


struct SMG1SimDynamicsOf[M: ModelDefLike, N: Int, H: Int, BOXES: Bool = False](SMDynamics):
    """N worlds of the training simulator (`G1MjlabBatchedSimOf[M, N]`'s own
    environment, so one forward step exists, not two), with the tape of H control
    steps. A state is the whole [qpos, qvel] of `M`, the robot first in each.
    `BOXES`: a box of `M` can touch something (`EulerVJPWarp`). With
    `SM_LANE_MASS` the physics and its gradient read `env.lane_mass_ptr()`
    (`env.sync_lane_mass` after writing it); as made, the model's masses."""
    comptime ACTIVE = True
    comptime Env = _G1MjlabBatchedEnv[Self.M, Self.N]
    comptime MD = Self.Env.MD
    comptime NQ: Int = Self.M.NQ
    comptime NV: Int = Self.M.NV
    comptime NB: Int = Self.M.NBODY
    comptime NJ: Int = Self.M.NJOINT
    comptime NA: Int = G1M_N_DOF
    comptime X: Int = SMDims[G1MjlabRobot].X
    comptime SUB: Int = UnitreeG1MjlabConfig.FRAME_SKIP
    comptime GRID: Int = ceildiv(Self.N, _TPB)
    comptime GRID_A: Int = ceildiv(Self.N * Self.NA, _TPB)

    var env: Self.Env
    var tape: EulerTape[DT, Self.MD, Self.N, Self.H * Self.SUB]
    var vjp: EulerVJPWarp[
        DT, Self.MD, Self.N, True, Self.BOXES, Self.M.CONE_TYPE == ConeType.ELLIPTIC, SM_LANE_MASS
    ]
    var kgain: DeviceBuffer[DT]         # 1 / action scale, per joint
    var feet: DeviceBuffer[DType.int32]  # the bodies that hold a foot geom
    var n_feet: Int
    var com: Int
    var g_a: TensorImpl[DT]             # [N, NA], one control step's
    var bad: TensorImpl[DT]             # [N], the window's (`SM_SIM_*`)
    var when: TensorImpl[DT]            # [N], the step that set it
    var capped: TensorImpl[DT]          # [N], 1: that physics step used every iteration
    var iters: TensorImpl[DT]           # [H·SUB, N], the iterations of each physics step
    var cap: Int
    var code: TensorImpl[DT]            # [N], of the step that was refused: its iterations, its residual
    var resid: TensorImpl[DT]
    var tally: TensorImpl[DT]           # [N, SM_SIM_TALLY], windows since the last report
    var probe: Bool                     # measure each step's ∂/∂a on the way back (waits for the device)
    var median: List[Float64]           # [H], by step: over the worlds, the norm of ∂/∂a_t through the physics
    var high: List[Float64]             # its 99th percentile
    var largest: List[Float64]

    def __init__(out self, ctx: DeviceContext[], feet_geoms: List[Int], com_body: Int) raises:
        """`feet_geoms`, `com_body`: `SMTables.feet` and `.com_body`, what the
        training environment randomises."""
        self.env = Self.Env(ctx)
        drop_collision_host(self.env)
        self.tape = type_of(self.tape)(ctx)
        self.vjp = type_of(self.vjp)(ctx)
        self.g_a = TensorImpl[DT].alloc_gpu(ctx, Self.N * Self.NA)
        self.bad = TensorImpl[DT].alloc_gpu(ctx, Self.N)
        self.when = TensorImpl[DT].alloc_gpu(ctx, Self.N)
        self.capped = TensorImpl[DT].alloc_gpu(ctx, Self.N)
        self.iters = TensorImpl[DT].alloc_gpu(ctx, Self.H * Self.SUB * Self.N)
        self.code = TensorImpl[DT].alloc_gpu(ctx, Self.N)
        self.resid = TensorImpl[DT].alloc_gpu(ctx, Self.N)
        comptime if SM_SIM_TOL_EXP > 0:
            # negative: without the float32 floor (`newton_warp.mojo`)
            self.env.mf.meta.data[MODEL_META_IDX_SOLVER_TOLERANCE] = Scalar[DT](-(10.0 ** (-Float64(SM_SIM_TOL_EXP))))
        comptime if SM_SIM_ITERS > 0:
            self.env.mf.meta.data[MODEL_META_IDX_SOLVER_ITERATIONS] = Scalar[DT](SM_SIM_ITERS)
        self.env.mf.meta.upload_resident(ctx)
        self.cap = Int(self.env.mf.meta.data[MODEL_META_IDX_SOLVER_ITERATIONS])
        self.tally = TensorImpl[DT].alloc_gpu(ctx, Self.N * SM_SIM_TALLY)
        self.com = com_body
        self.probe = False
        self.median = List[Float64](length=Self.H, fill=0.0)
        self.high = List[Float64](length=Self.H, fill=0.0)
        self.largest = List[Float64](length=Self.H, fill=0.0)
        var bodies = List[Int]()
        for g in feet_geoms:
            # as the training environment: a foot's friction is used as it is
            self.env.mf.geoms.data[g * MODEL_GEOM_SIZE + GEOM_IDX_PRIORITY] = 1
            var b = Int(self.env.mf.geoms.data[g * MODEL_GEOM_SIZE + GEOM_IDX_BODY])
            if b not in bodies:
                bodies.append(b)
        if len(bodies) == 0:
            raise Error("SMG1SimDynamics: no foot geom")
        self.env.mf.geoms.upload_resident(ctx)
        self.n_feet = len(bodies)
        self.feet = ctx.enqueue_create_buffer[DType.int32](len(bodies))
        self.kgain = ctx.enqueue_create_buffer[DT](Self.NA)
        var hf = ctx.enqueue_create_host_buffer[DType.int32](len(bodies))
        var hk = ctx.enqueue_create_host_buffer[DT](Self.NA)
        ctx.synchronize()
        for k in range(len(bodies)):
            hf[k] = Int32(bodies[k])
        for j in range(Self.NA):
            hk[j] = Scalar[DT](1.0 / g1m_action_scale(j))
        ctx.enqueue_copy(self.feet, hf)
        ctx.enqueue_copy(self.kgain, hk)
        ctx.synchronize()
        var why = euler_vjp_warp_refusal(self.env.mf)
        if why.byte_length() > 0:
            raise Error("SMG1SimDynamics: no backward pass: " + why)

    def __init__(out self, *, deinit move: Self):
        self.env = move.env^
        self.tape = move.tape^
        self.vjp = move.vjp^
        self.kgain = move.kgain^
        self.feet = move.feet^
        self.n_feet = move.n_feet
        self.com = move.com
        self.g_a = move.g_a^
        self.bad = move.bad^
        self.when = move.when^
        self.capped = move.capped^
        self.iters = move.iters^
        self.cap = move.cap
        self.code = move.code^
        self.resid = move.resid^
        self.tally = move.tally^
        self.probe = move.probe
        self.median = move.median^
        self.high = move.high^
        self.largest = move.largest^

    @staticmethod
    def create(ctx: Optional[DeviceContext[]], robot: String, tb: SMTables[DT]) raises -> Self:
        comptime assert Self.NQ == SMDims[G1MjlabRobot].S - Self.NV, "SMG1SimDynamics: the state is not [qpos, qvel]"
        if not ctx:
            raise Error("SMG1SimDynamics: needs a device")
        if robot != G1MjlabRobot.mjcf_path():
            raise Error("SMG1SimDynamics: the mjlab G1 only, not " + robot)
        return Self(ctx.value(), tb.feet, tb.com_body)

    @staticmethod
    def _p(mut t: TensorImpl[DT], o: Int = 0) -> FP[DT]:
        return mptr(t.dev.value().unsafe_ptr()).unsafe_offset(o)

    def begin(mut self, ctx: DeviceContext[], n: Int, h: Int, state0: FP[DT], xi: FP[DT]) raises:
        if n != Self.N or h > Self.H:
            raise Error(
                "SMG1SimDynamics: " + String(n) + " worlds and " + String(h) + " steps, built for " + String(Self.N)
                + " and " + String(Self.H)
            )
        ctx.enqueue_function[_k_begin[Self.NQ, Self.NV, Self.NB, Self.X]](
            Int64(n), state0, xi, Int64(self.com), mptr(self.feet.unsafe_ptr()), Int64(self.n_feet),
            Self._p(self.env.d.qpos), Self._p(self.env.d.qvel), Self._p(self.env.d.qacc),
            Self._p(self.env.d.qacc_warmstart), self.env.lane_dr_ptr(), Self._p(self.bad),
            Self._p(self.capped),
            grid_dim=Self.GRID, block_dim=_TPB,
        )

    def forward(mut self, ctx: DeviceContext[], t: Int, action: FP[DT], xi: FP[DT], s0: FP[DT], s1: FP[DT]) raises:
        # `G1MjlabBatchedSimOf.control_step`'s action, then `step_batch`'s substeps
        ctx.enqueue_function[_k_g1m_action](
            Int64(Self.N), action, xi.unsafe_offset(1), Int64(Self.X), mptr(self.kgain.unsafe_ptr()),
            self.env.action_ptr(), grid_dim=Self.GRID_A, block_dim=_TPB,
        )
        for k in range(Self.SUB):
            self.env._apply_actions_custom(ctx)
            self.tape.before(t * Self.SUB + k, self.env.d, ctx)
            self.env.integ_euler.step["gpu"](self.env.d, self.env.mf, ctx)
            self.tape.after(t * Self.SUB + k, self.env.d, ctx)
            ctx.enqueue_function[_k_iters](
                Int64(Self.N), Self._p(self.env.d.meta), Self._p(self.iters, (t * Self.SUB + k) * Self.N),
                grid_dim=Self.GRID, block_dim=_TPB,
            )
        ctx.enqueue_function[_k_next[Self.NQ, Self.NV]](
            Int64(Self.N), Int64(t), Self._p(self.env.d.qpos), Self._p(self.env.d.qvel), Self._p(self.env.d.qacc_warmstart),
            s0, s1, Self._p(self.bad), Self._p(self.when), grid_dim=Self.GRID, block_dim=_TPB,
        )

    def back(mut self, ctx: DeviceContext[], t: Int, s0: FP[DT], s1: FP[DT], gs: FP[DT], ga: FP[DT]) raises:
        var joints = Self._p(self.env.mf.joints)
        ctx.enqueue_function[_k_enter[Self.NQ, Self.NV, Self.NJ, Self.NA]](
            Int64(Self.N), joints, s1, gs, Self._p(self.vjp.g_q), Self._p(self.vjp.g_v), Self._p(self.g_a),
            grid_dim=Self.GRID, block_dim=_TPB,
        )
        for k in range(Self.SUB - 1, -1, -1):
            var i = t * Self.SUB + k
            self.vjp.vjp(self.tape, i, self.env.d, self.env.mf, ctx)
            ctx.enqueue_function[_k_servo_back[Self.NV, Self.NA]](
                Int64(Self.N), Self._p(self.tape.qfrc, i * Self.N * Self.NV), Self._p(self.vjp.g_tau),
                Self._p(self.vjp.g_q), Self._p(self.vjp.g_v), Self._p(self.g_a), grid_dim=Self.GRID_A, block_dim=_TPB,
            )
            ctx.enqueue_function[_k_judge](
                Int64(Self.N), Int64(t), Int64(self.cap), Self._p(self.vjp.stats), Self._p(self.iters, i * Self.N),
                Self._p(self.bad), Self._p(self.when), Self._p(self.capped), Self._p(self.code), Self._p(self.resid),
                grid_dim=Self.GRID, block_dim=_TPB,
            )
        ctx.enqueue_function[_k_leave[Self.NQ, Self.NV, Self.NJ, Self.NA]](
            Int64(Self.N), Int64(t), joints, s0, Self._p(self.vjp.g_q), Self._p(self.vjp.g_v), Self._p(self.g_a), gs, ga,
            Self._p(self.bad), Self._p(self.when), grid_dim=Self.GRID, block_dim=_TPB,
        )
        if self.probe:
            self._measure(ctx, t)

    def end(mut self, ctx: DeviceContext[], survival: FP[DT]) raises:
        ctx.enqueue_function[_k_tally](
            Int64(Self.N), Self._p(self.bad), Self._p(self.when), Self._p(self.capped), survival, Self._p(self.tally),
            Self._p(self.code), Self._p(self.resid),
            grid_dim=Self.GRID, block_dim=_TPB,
        )

    def _measure(mut self, ctx: DeviceContext[], t: Int) raises:
        self.g_a.download(ctx)
        self.bad.download(ctx)
        var norms = List[Scalar[DT]]()
        for l in range(Self.N):
            if self.bad.data[l] != SM_SIM_OK:
                continue
            var s = Scalar[DT](0)
            for j in range(Self.NA):
                s += self.g_a.data[l * Self.NA + j] * self.g_a.data[l * Self.NA + j]
            norms.append(sqrt(s))
        sort(norms)
        self.median[t] = Float64(norms[len(norms) // 2]) if len(norms) > 0 else 0.0
        self.high[t] = Float64(norms[(len(norms) - 1) * 99 // 100]) if len(norms) > 0 else 0.0
        self.largest[t] = Float64(norms[len(norms) - 1]) if len(norms) > 0 else 0.0

    def report(mut self, ctx: DeviceContext[], probe: Bool) raises -> String:
        self.tally.download(ctx)
        var c = List[Float64](length=SM_SIM_TALLY, fill=0.0)
        for l in range(Self.N):
            for k in range(SM_SIM_TALLY):
                c[k] += Float64(self.tally.data[l * SM_SIM_TALLY + k])
        if not probe:                   # the call that asks for a probe is not printed: keep its counts
            fill_dev(self.tally.dev.value(), Self.N * SM_SIM_TALLY, Scalar[DT](0), ctx)
        var n = 0.0
        for k in range(SM_SIM_DEAD):
            n += c[k]
        n = max(n, 1.0)
        var s = String("simulator: windows ") + String(Int(n)) + ", no gradient: solver residual " + String(c[2] / n)
        s += ", unknown contact " + String(c[3] / n) + ", clamped pivot " + String(c[4] / n) + ", not finite " + String(c[5] / n)
        s += ", diverged " + String(c[1] / n) + "; of all, after a fall " + String(c[SM_SIM_DEAD] / n)
        s += ", at the cap of " + String(self.cap) + " iterations " + String(c[SM_SIM_CAPPED] / n)
        comptime if SM_SIM_DIAG:
            var m = max(c[2], 1.0)
            s += "; solver stopped by: cap " + String(c[SM_SIM_WHY] / m) + ", gradient " + String(c[SM_SIM_WHY + 1] / m)
            s += ", decrement " + String(c[SM_SIM_WHY + 2] / m) + ", no step " + String(c[SM_SIM_WHY + 3] / m)
            s += ", improvement " + String(c[SM_SIM_WHY + 4] / m) + ", stall " + String(c[SM_SIM_WHY + 5] / m)
            s += "; residual over 3e-2 " + String(c[SM_SIM_WHY + 6] / m) + ", over 1e-1 " + String(c[SM_SIM_WHY + 7] / m)
            s += "; iterations " + String(c[SM_SIM_WHY + 8] / m)
        if self.probe:
            s += " | median, 99th percentile, largest |dJ/da| by steps before the end:"
            var k = 1
            while k <= Self.H:
                s += " " + String(k) + ": " + String(self.median[Self.H - k]) + ", " + String(self.high[Self.H - k]) + ", " + String(self.largest[Self.H - k]) + ";"
                k *= 2
        self.probe = probe
        return s

    def refused(mut self, ctx: DeviceContext[]) raises -> Tuple[Int, Int]:
        """Of the last window: the worlds that lost their gradient on the way
        back, and those whose forward step diverged. Waits for the device."""
        self.bad.download(ctx)
        var lost = 0
        var diverged = 0
        for l in range(Self.N):
            diverged += Int(self.bad.data[l] == SM_SIM_DIVERGED)
            lost += Int(self.bad.data[l] != SM_SIM_OK and self.bad.data[l] != SM_SIM_DIVERGED)
        return (lost, diverged)


comptime SMG1SimDynamics[N: Int, H: Int] = SMG1SimDynamicsOf[UnitreeG1MjlabModel, N, H]
"""The robot alone: a state is the tracker's."""


def sm_g1_sim_dynamics[N: Int, H: Int](ctx: DeviceContext[], tb: SMTables[DT]) raises -> SMG1SimDynamics[N, H]:
    return SMG1SimDynamics[N, H](ctx, tb.feet, tb.com_body)


comptime SMTrainerDynamics[C: SMConfigT]: SMDynamics = SMG1SimDynamics[C.PI_BATCH, C.HORIZON] if (
    SM_EXACT and C.TARGET == "gpu"
) else SMWorldModelDynamics
"""What `SuperMimicTrainer` imagines with."""
