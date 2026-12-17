# +--------------------------------------------------------------------------+ #
# | SuperMimic: differentiable per-lane FK of a free-root hinge tree, with its VJP
# +--------------------------------------------------------------------------+ #
"""SuperMimic's kinematics: `physics3d/kinematics/tree_fk.mojo`, under the names
this package has always used, and the table of a tracked robot's tree.

The reproduction's `G1Kinematics.forward` (`kinematics/g1_fk.py`), formula for
formula, on any robot's tree (`SMFKTree`, read from its simulator's model
records by `sm_fk_tree[R]`).
"""

from noeira.deep_agents.supermimic.robot import TrackingRobot, TrackingSim
from noeira.physics3d.gpu.constants import MODEL_BODY_SIZE, MODEL_JOINT_SIZE
from noeira.physics3d.kinematics.tree_fk import (
    FK_DADR, FK_FIXED as SM_FK_FIXED, FK_JAXIS, FK_JPOS, FK_JTYPE, FK_PARENT, FK_POS, FK_QADR,
    FK_QPOS0, FK_QUAT, FK_REC, FP, Q4, cross3, dot3, fk_table, qapply, qapply_vjp, qconj, qmul,
    tree_fk as sm_fk_lane, tree_fk_vjp as sm_fk_vjp_lane,
)


struct SMFKTree[dt: DType](Movable):
    """The tree table, `NB × FK_REC` scalars of `dt` (body id − 1 per record)."""
    var data: List[Scalar[Self.dt]]

    def __init__(out self, var data: List[Scalar[Self.dt]]):
        self.data = data^

    def __init__(out self, *, deinit move: Self):
        self.data = move.data^

    def ptr(mut self) -> FP[Self.dt]:
        return self.data.unsafe_ptr().as_unsafe_any_origin()


def sm_fk_tree[dt: DType, R: TrackingRobot](sim: R.SIM) raises -> SMFKTree[dt]:
    """The FK table from the simulator's model records (`fk_table` says what it
    refuses)."""
    var bodies = List[Float64](capacity=(R.NBODY + 1) * MODEL_BODY_SIZE)
    for b in range(R.NBODY + 1):
        for i in range(MODEL_BODY_SIZE):
            bodies.append(Float64(sim.body_field(b, i)))
    var joints = List[Float64](capacity=R.NJOINT * MODEL_JOINT_SIZE)
    for j in range(R.NJOINT):
        for i in range(MODEL_JOINT_SIZE):
            joints.append(Float64(sim.joint_field(j, i)))
    return SMFKTree[dt](fk_table[dt](R.NBODY, R.NJOINT, bodies, joints))
