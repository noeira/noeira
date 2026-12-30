# +--------------------------------------------------------------------------+ #
# | SuperMimic's object interface: the simulator as its rollout's dynamics
# +--------------------------------------------------------------------------+ #
"""`sim_dynamics.mojo` for the G1 and its free box. The simulator moves both, and
its backward pass returns the gradient of both: how a box in the hands answers
to an action is the contact model's, and not what a network learned of it.

The physics is `SMG1SimDynamicsOf` on the box's model, whose state is [qpos,
qvel] of robot and box together. The rollout keeps two rows, the robot's [qpos
36, qvel 35] and the object's [pose 7, twist 6] (`object_env_gpu._k_obj_read`:
the simulator's own numbers). `_k_join` and `_k_split` go from one to the other,
for states and for cotangents alike.

A WORLD IS DRAWN AS ITS START WAS: `octx` holds the object's mass and friction.
The friction is the object body's `LANE_DR_FRICTION`; the mass is its
`lane_mass` scale, which needs `-D SM_LANE_MASS=1`. Without it, a world whose
object does not weigh what the model's does is refused (`SM_SIM_UNKNOWN`), not
differentiated as if it did.

`-D SM_OBJ_EXACT=1` puts it in the object interface's trainer: the object
network is then neither trained nor called, nor the tracker's world model.
(`SM_EXACT` is the tracker's own trainer.)

NVIDIA only, the mjlab G1 only.
"""

from std.sys import get_defined_int

from max.gpu import global_idx
from max.gpu.host import DeviceContext

from noeira.deep_agents.supermimic.kinematics import FP
from noeira.deep_agents.supermimic.object_policy import SMObjConfigT
from noeira.deep_agents.supermimic.object_spec import SM_OBJ, SM_OBJ_CTX
from noeira.deep_agents.supermimic.robot import G1MjlabBoxRobot, SM_LANE_MASS
from noeira.deep_agents.supermimic.sim_dynamics import SM_SIM_UNKNOWN, SMG1SimDynamicsOf
from noeira.deep_agents.supermimic.tables import SMTables
from noeira.envs.robots.unitree_g1_mjlab_box_xml import UnitreeG1MjlabBoxModel
from noeira.nn.constants import DT
from noeira.nn.core.tensor import TensorImpl
from noeira.physics3d.constraints.lane_dr import LANE_DR_FRICTION, LANE_DR_STRIDE
from noeira.physics3d.gpu.constants import BODY_IDX_MASS, MODEL_BODY_SIZE


comptime SM_OBJ_EXACT: Bool = get_defined_int["SM_OBJ_EXACT", 0]() != 0

comptime _TPB: Int = 64


trait SMObjDynamics(Movable & Deinitable):
    """`SMDynamics` with an object. Device pointers, a row a world: robot states
    [n·S], object states [n·13], actions [n·NDOF], xi [n·X], octx [n·2]."""
    comptime ACTIVE: Bool
    """False: the two networks do, and nothing below is called."""

    @staticmethod
    def create(ctx: Optional[DeviceContext[]], robot: String, tb: SMTables[DT]) raises -> Self:
        ...

    def report(mut self, ctx: DeviceContext[], probe: Bool) raises -> String:
        ...

    def begin(
        mut self, ctx: DeviceContext[], n: Int, h: Int, state0: FP[DT], xi: FP[DT], obj0: FP[DT], octx: FP[DT]
    ) raises:
        ...

    def forward(mut self, ctx: DeviceContext[], t: Int, action: FP[DT], xi: FP[DT], s1: FP[DT], o1: FP[DT]) raises:
        """Step t, from the simulator's own state: writes s1 and o1."""
        ...

    def back(mut self, ctx: DeviceContext[], t: Int, gs: FP[DT], go: FP[DT], ga: FP[DT]) raises:
        """`gs`, `go`: ∂/∂(s1, o1) in, ∂/∂(s0, o0) out, through the step. `ga`:
        ∂/∂a_t through the step, ADDED. All 0 for a world that has none."""
        ...

    def end(mut self, ctx: DeviceContext[], survival: FP[DT]) raises:
        ...


struct SMObjNetworkDynamics(SMObjDynamics):
    """The tracker's world model and the object network: `sm_imagine_obj` as it
    always was."""
    comptime ACTIVE = False

    def __init__(out self):
        pass

    @staticmethod
    def create(ctx: Optional[DeviceContext[]], robot: String, tb: SMTables[DT]) raises -> Self:
        return Self()

    def report(mut self, ctx: DeviceContext[], probe: Bool) raises -> String:
        return String("")

    def begin(
        mut self, ctx: DeviceContext[], n: Int, h: Int, state0: FP[DT], xi: FP[DT], obj0: FP[DT], octx: FP[DT]
    ) raises:
        raise Error("SMObjNetworkDynamics: the networks have no simulator")

    def forward(mut self, ctx: DeviceContext[], t: Int, action: FP[DT], xi: FP[DT], s1: FP[DT], o1: FP[DT]) raises:
        raise Error("SMObjNetworkDynamics: the networks have no simulator")

    def back(mut self, ctx: DeviceContext[], t: Int, gs: FP[DT], go: FP[DT], ga: FP[DT]) raises:
        raise Error("SMObjNetworkDynamics: the networks have no simulator")

    def end(mut self, ctx: DeviceContext[], survival: FP[DT]) raises:
        raise Error("SMObjNetworkDynamics: the networks have no simulator")


def _k_join[RQ: Int, RV: Int](nl: Int64, s: FP[DT], o: FP[DT], full: FP[DT]):
    """full[l] = [robot qpos, object pose, robot qvel, object twist]."""
    var l = Int(global_idx.x)
    if l >= Int(nl):
        return
    var a = s.unsafe_offset(l * (RQ + RV))
    var b = o.unsafe_offset(l * SM_OBJ)
    var f = full.unsafe_offset(l * (RQ + RV + SM_OBJ))
    for i in range(RQ):
        f[unsafe_offset=i] = a[unsafe_offset=i]
    for i in range(7):
        f[unsafe_offset=RQ + i] = b[unsafe_offset=i]
    for i in range(RV):
        f[unsafe_offset=RQ + 7 + i] = a[unsafe_offset=RQ + i]
    for i in range(6):
        f[unsafe_offset=RQ + 7 + RV + i] = b[unsafe_offset=7 + i]


def _k_split[RQ: Int, RV: Int](nl: Int64, full: FP[DT], s: FP[DT], o: FP[DT]):
    """`_k_join` undone."""
    var l = Int(global_idx.x)
    if l >= Int(nl):
        return
    var a = s.unsafe_offset(l * (RQ + RV))
    var b = o.unsafe_offset(l * SM_OBJ)
    var f = full.unsafe_offset(l * (RQ + RV + SM_OBJ))
    for i in range(RQ):
        a[unsafe_offset=i] = f[unsafe_offset=i]
    for i in range(7):
        b[unsafe_offset=i] = f[unsafe_offset=RQ + i]
    for i in range(RV):
        a[unsafe_offset=RQ + i] = f[unsafe_offset=RQ + 7 + i]
    for i in range(6):
        b[unsafe_offset=7 + i] = f[unsafe_offset=RQ + 7 + RV + i]


def _k_object[NB: Int, OB: Int, LANE_MASS: Bool](
    nl: Int64, octx: FP[DT], mass: Scalar[DT], lane_dr: FP[DT], lane_mass: FP[DT], bad: FP[DT], when: FP[DT]
):
    """The object of each world, as its start drew it."""
    var l = Int(global_idx.x)
    if l >= Int(nl):
        return
    lane_dr[unsafe_offset=(l * NB + OB) * LANE_DR_STRIDE + LANE_DR_FRICTION] = octx[unsafe_offset=l * SM_OBJ_CTX + 1]
    var scale = octx[unsafe_offset=l * SM_OBJ_CTX] / mass
    comptime if LANE_MASS:
        lane_mass[unsafe_offset=l * NB + OB] = scale
    else:
        if not (abs(scale - 1) < Scalar[DT](1e-5)):
            bad[unsafe_offset=l] = SM_SIM_UNKNOWN
            when[unsafe_offset=l] = 0


struct SMG1ObjSimDynamics[N: Int, H: Int](SMObjDynamics):
    """N worlds of `G1MjlabBoxBatchedSim`, with the tape of H control steps."""
    comptime ACTIVE = True
    comptime Sim = SMG1SimDynamicsOf[UnitreeG1MjlabBoxModel, Self.N, Self.H, True]
    comptime RQ: Int = G1MjlabBoxRobot.NQ
    comptime RV: Int = G1MjlabBoxRobot.NV
    comptime OB: Int = G1MjlabBoxRobot.NBODY + 1        # the object's body, the world counted
    comptime F: Int = Self.Sim.NQ + Self.Sim.NV
    comptime GRID: Int = Self.Sim.GRID

    var sim: Self.Sim
    var states: TensorImpl[DT]          # [(H+1), N, F], both together
    var g: TensorImpl[DT]               # [N, F], their cotangent
    var mass: Scalar[DT]                # the model's object

    def __init__(out self, ctx: DeviceContext[], feet_geoms: List[Int], com_body: Int) raises:
        comptime assert Self.Sim.NQ == Self.RQ + 7 and Self.Sim.NV == Self.RV + 6 and Self.Sim.NB == Self.OB + 1, (
            "SMG1ObjSimDynamics: the simulator must hold one free object after the robot"
        )
        self.sim = Self.Sim(ctx, feet_geoms, com_body)
        self.states = TensorImpl[DT].alloc_gpu(ctx, (Self.H + 1) * Self.N * Self.F)
        self.g = TensorImpl[DT].alloc_gpu(ctx, Self.N * Self.F)
        self.mass = self.sim.env.mf.bodies.data[Self.OB * MODEL_BODY_SIZE + BODY_IDX_MASS]

    def __init__(out self, *, deinit move: Self):
        self.sim = move.sim^
        self.states = move.states^
        self.g = move.g^
        self.mass = move.mass

    @staticmethod
    def create(ctx: Optional[DeviceContext[]], robot: String, tb: SMTables[DT]) raises -> Self:
        if not ctx:
            raise Error("SMG1ObjSimDynamics: needs a device")
        if robot != G1MjlabBoxRobot.mjcf_path():
            raise Error("SMG1ObjSimDynamics: the mjlab G1 with its box only, not " + robot)
        return Self(ctx.value(), tb.feet, tb.com_body)

    def _at(mut self, t: Int) -> FP[DT]:
        return Self.Sim._p(self.states, t * Self.N * Self.F)

    def begin(
        mut self, ctx: DeviceContext[], n: Int, h: Int, state0: FP[DT], xi: FP[DT], obj0: FP[DT], octx: FP[DT]
    ) raises:
        if n != Self.N:
            raise Error("SMG1ObjSimDynamics: " + String(n) + " worlds, built for " + String(Self.N))
        var f0 = self._at(0)
        ctx.enqueue_function[_k_join[Self.RQ, Self.RV]](
            Int64(Self.N), state0, obj0, f0, grid_dim=Self.GRID, block_dim=_TPB
        )
        self.sim.begin(ctx, n, h, f0, xi)
        ctx.enqueue_function[_k_object[Self.Sim.NB, Self.OB, SM_LANE_MASS]](
            Int64(Self.N), octx, self.mass, self.sim.env.lane_dr_ptr(), self.sim.env.lane_mass_ptr(),
            Self.Sim._p(self.sim.bad), Self.Sim._p(self.sim.when), grid_dim=Self.GRID, block_dim=_TPB,
        )
        comptime if SM_LANE_MASS:
            self.sim.env.sync_lane_mass(ctx)

    def forward(mut self, ctx: DeviceContext[], t: Int, action: FP[DT], xi: FP[DT], s1: FP[DT], o1: FP[DT]) raises:
        var f0 = self._at(t)
        var f1 = self._at(t + 1)
        self.sim.forward(ctx, t, action, xi, f0, f1)
        ctx.enqueue_function[_k_split[Self.RQ, Self.RV]](
            Int64(Self.N), f1, s1, o1, grid_dim=Self.GRID, block_dim=_TPB
        )

    def back(mut self, ctx: DeviceContext[], t: Int, gs: FP[DT], go: FP[DT], ga: FP[DT]) raises:
        var g = Self.Sim._p(self.g)
        var f0 = self._at(t)
        var f1 = self._at(t + 1)
        ctx.enqueue_function[_k_join[Self.RQ, Self.RV]](Int64(Self.N), gs, go, g, grid_dim=Self.GRID, block_dim=_TPB)
        self.sim.back(ctx, t, f0, f1, g, ga)
        ctx.enqueue_function[_k_split[Self.RQ, Self.RV]](Int64(Self.N), g, gs, go, grid_dim=Self.GRID, block_dim=_TPB)

    def end(mut self, ctx: DeviceContext[], survival: FP[DT]) raises:
        self.sim.end(ctx, survival)

    def report(mut self, ctx: DeviceContext[], probe: Bool) raises -> String:
        return self.sim.report(ctx, probe)

    def refused(mut self, ctx: DeviceContext[]) raises -> Tuple[Int, Int]:
        return self.sim.refused(ctx)


comptime SMObjTrainerDynamics[OC: SMObjConfigT]: SMObjDynamics = SMG1ObjSimDynamics[
    OC.BASE.PI_BATCH, OC.BASE.HORIZON
] if (SM_OBJ_EXACT and OC.BASE.TARGET == "gpu") else SMObjNetworkDynamics
"""What `SMObjTrainer` imagines with."""
