"""An interpolated flex's passive force, written into `Data.qfrc` before a step.

HOW IT ENTERS A STEP. `Data.qfrc` is the step's INPUT of generalized forces:
`apply_actions_fields` writes the actuators and the fixed tendons' springs
and dampers into it, `apply_pose_transmission` the spatial tendons', and the
integrator adds bias, joint springs, fluid and gravity compensation on top.
`apply_flex_passive` is one more writer of the same kind, to be called after
them and before `integ.step`. The force is the one of the state the step
starts from, which is what MuJoCo's `mj_passive` computes.

WHAT A FLEX IS TO THE REST OF THE ENGINE. Its nodes are ordinary bodies, each
on three slide joints along the world axes with a point mass: the loader, the
mass matrix (diagonal for such a body) and the integrator need to know
nothing more. What is flex-specific is this force and the constant arrays
behind it, which today live OUTSIDE `Model`, in `FlexNodes`: MuJoCo's compiled
`flex_node0`, `flex_stiffness`, `flex_damping`, `flex_cellnum`, `flex_interp`
and the nodes' dof addresses. The loader cannot produce them yet (it has no
`<flexcomp>` compiler), so whoever builds a `FlexNodes` takes them from a
compiled MuJoCo model.

LIMITS, each of them checked nowhere here and the caller's to guarantee:
  * a CENTRED flex (`flex_centered`): a node is its body's origin;
  * the node body sits at the node's rest position with `qpos0 = 0`, so the
    node's world position is `node0 + qpos` and its velocity is `qvel`;
  * the host, and environment 0 only;
  * the Euler step. Under RK4 the force would have to be recomputed at each
    stage, and under `discrete` the stiffness and the damping belong in the
    metric as well; neither is done.

Gate: `tests/physics3d/test_flex_step_vs_mujoco.mojo`; six mutations, all red.
"""

from .interp import FlexInterp, flex_interp_passive
from ..fields import Data, DimsLike


struct FlexNodes[DTYPE: DType](Copyable, Movable):
    """One interpolated flex and where its nodes are in the state: `qadr[i]`
    and `dofadr[i]` are the addresses of node `i`'s x slide in `qpos` and in
    `qvel` (y and z follow)."""

    var flex: FlexInterp[Self.DTYPE]
    var qadr: List[Int]
    var dofadr: List[Int]
    var xpos: List[Scalar[Self.DTYPE]]
    var vel: List[Scalar[Self.DTYPE]]
    var frc: List[Scalar[Self.DTYPE]]
    var dmp: List[Scalar[Self.DTYPE]]

    def __init__(
        out self,
        var flex: FlexInterp[Self.DTYPE],
        var qadr: List[Int],
        var dofadr: List[Int],
    ):
        var n = 3 * flex.node_count()
        self.flex = flex^
        self.qadr = qadr^
        self.dofadr = dofadr^
        self.xpos = List[Scalar[Self.DTYPE]](length=n, fill=Scalar[Self.DTYPE](0))
        self.vel = List[Scalar[Self.DTYPE]](length=n, fill=Scalar[Self.DTYPE](0))
        self.frc = List[Scalar[Self.DTYPE]](length=n, fill=Scalar[Self.DTYPE](0))
        self.dmp = List[Scalar[Self.DTYPE]](length=n, fill=Scalar[Self.DTYPE](0))


def apply_flex_passive[
    DTYPE: DType,
    D: DimsLike,
    BATCH: Int = 1,
](
    mut nodes: FlexNodes[DTYPE],
    mut d: Data[DTYPE, D, BATCH],
) -> Int:
    """ADD the flex's elastic and damping forces to `d.qfrc`, from `qpos` and
    `qvel`, for environment 0. Returns the largest number of rotation
    iterations a cell took.

    `nodes.frc` and `nodes.dmp` keep the two forces per node (world frame),
    MuJoCo's `qfrc_spring` and `qfrc_damper` for the node's dofs.
    """
    var nn = nodes.flex.node_count()
    for i in range(nn):
        var qa = nodes.qadr[i]
        var va = nodes.dofadr[i]
        for r in range(3):
            nodes.xpos[3 * i + r] = nodes.flex.node0[3 * i + r] + d.qpos.data[qa + r]
            nodes.vel[3 * i + r] = d.qvel.data[va + r]
    var iters = flex_interp_passive[DTYPE](
        nodes.flex, nodes.xpos, nodes.vel, nodes.frc, nodes.dmp
    )
    for i in range(nn):
        var va = nodes.dofadr[i]
        for r in range(3):
            d.qfrc.data[va + r] += nodes.frc[3 * i + r] + nodes.dmp[3 * i + r]
    return iters
