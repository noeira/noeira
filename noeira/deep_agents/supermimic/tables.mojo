# +--------------------------------------------------------------------------+ #
# | SuperMimic: a robot's runtime tables, built once from names and records
# +--------------------------------------------------------------------------+ #
"""A robot's runtime tables, built once from its names and model records.

What they hold, for the per-lane functions:

    tree   the FK table (`kinematics.sm_fk_tree`)
    head   the heads' table (`heads.SMHeadLayout[R]`): anchor slot, tracked
           FK rows, q0, soft joint limits (mjlab's: the range shrunk about
           its midpoint by the robot's factor), the hands' FK rows
    feet   the collision geoms on the foot bodies or their descendants
    mirror the joints' left-right mirror (`sm_mirror_table`), in a
           `-D SM_POLICY_SYM=1` build only (one zero otherwise)
    com    the body whose CoM offset is randomised; root, its FK row

Both tables are flat `dt` arrays: on the GPU they become two constant buffers
every lane reads.
"""

from max.gpu.host import DeviceBuffer, DeviceContext

from noeira.deep_agents.supermimic.heads import SMHeadLayout
from noeira.deep_agents.supermimic.kinematics import FP, SMFKTree, sm_fk_tree
from noeira.deep_agents.supermimic.robot import SM_POLICY_SYM, TrackingRobot, TrackingSim, sm_body_ids
from noeira.physics3d.gpu.constants import (
    BODY_IDX_PARENT, GEOM_IDX_BODY, GEOM_IDX_CONAFFINITY, GEOM_IDX_CONTYPE, JOINT_IDX_RANGE_MAX,
    JOINT_IDX_RANGE_MIN,
)


struct SMTables[dt: DType](Movable):
    var tree: SMFKTree[Self.dt]
    var head: List[Scalar[Self.dt]]
    var feet: List[Int]
    var com_body: Int
    var root_row: Int
    var tree_dev: Optional[DeviceBuffer[Self.dt]]
    var head_dev: Optional[DeviceBuffer[Self.dt]]
    var mirror: List[Scalar[Self.dt]]
    var mirror_dev: Optional[DeviceBuffer[Self.dt]]

    def __init__(out self, var tree: SMFKTree[Self.dt], var head: List[Scalar[Self.dt]], var feet: List[Int], com_body: Int, root_row: Int):
        self.tree = tree^
        self.head = head^
        self.feet = feet^
        self.com_body = com_body
        self.root_row = root_row
        self.tree_dev = None
        self.head_dev = None
        self.mirror = [Scalar[Self.dt](0)]
        self.mirror_dev = None

    def __init__(out self, *, deinit move: Self):
        self.tree = move.tree^
        self.head = move.head^
        self.feet = move.feet^
        self.com_body = move.com_body
        self.root_row = move.root_row
        self.tree_dev = move.tree_dev^
        self.head_dev = move.head_dev^
        self.mirror = move.mirror^
        self.mirror_dev = move.mirror_dev^

    def to_device(mut self, ctx: DeviceContext[]) raises:
        """Copy the tables to the device (once; they never change)."""
        var t = ctx.enqueue_create_buffer[Self.dt](len(self.tree.data))
        var h = ctx.enqueue_create_buffer[Self.dt](len(self.head))
        var m = ctx.enqueue_create_buffer[Self.dt](len(self.mirror))
        var hm = ctx.enqueue_create_host_buffer[Self.dt](len(self.mirror))
        var ht = ctx.enqueue_create_host_buffer[Self.dt](len(self.tree.data))
        var hh = ctx.enqueue_create_host_buffer[Self.dt](len(self.head))
        ctx.synchronize()
        for i in range(len(self.tree.data)):
            ht[i] = self.tree.data[i]
        for i in range(len(self.head)):
            hh[i] = self.head[i]
        for i in range(len(self.mirror)):
            hm[i] = self.mirror[i]
        ctx.enqueue_copy(m, hm)
        ctx.enqueue_copy(t, ht)
        ctx.enqueue_copy(h, hh)
        ctx.synchronize()
        self.tree_dev = t^
        self.head_dev = h^
        self.mirror_dev = m^

    def tree_p[target: StaticString](mut self) -> FP[Self.dt]:
        """The FK table on `target` ("gpu" needs `to_device` first)."""
        comptime if target == "gpu":
            return rebind[FP[Self.dt]](self.tree_dev.value().unsafe_ptr().as_unsafe_any_origin())
        else:
            return self.tree.ptr()

    def head_p[target: StaticString](mut self) -> FP[Self.dt]:
        comptime if target == "gpu":
            return rebind[FP[Self.dt]](self.head_dev.value().unsafe_ptr().as_unsafe_any_origin())
        else:
            return self.head_ptr()

    def mirror_p[target: StaticString](mut self) -> FP[Self.dt]:
        """[partner n, sign n], read by a symmetric policy only."""
        comptime if target == "gpu":
            return rebind[FP[Self.dt]](self.mirror_dev.value().unsafe_ptr().as_unsafe_any_origin())
        else:
            return self.mirror.unsafe_ptr().as_unsafe_any_origin()

    def tree_ptr(mut self) -> FP[Self.dt]:
        return self.tree.ptr()

    def head_ptr(mut self) -> FP[Self.dt]:
        return self.head.unsafe_ptr().as_unsafe_any_origin()


def sm_soft_limits[R: TrackingRobot](sim: R.SIM, j: Int) -> Tuple[Float64, Float64]:
    """Hinge `j` (0-based, after the free root): its range shrunk about the
    midpoint by `R.soft_limit_factor()` (mjlab's `soft_joint_pos_limits`)."""
    var lo = sim.joint_field(j + 1, JOINT_IDX_RANGE_MIN)
    var hi = sim.joint_field(j + 1, JOINT_IDX_RANGE_MAX)
    var mid = (lo + hi) / 2.0
    var half = 0.5 * (hi - lo) * R.soft_limit_factor()
    return (mid - half, mid + half)


def sm_mirror_table[dt: DType, R: TrackingRobot]() raises -> List[Scalar[dt]]:
    """The robot's left-right mirror of a joint vector, [partner n, sign n],
    from its joint names: `left_` pairs with `right_`, `_roll_` and `_yaw_`
    joints change sign. Refuses a robot whose names, default pose or action
    scales are not mirror-consistent."""
    comptime n = R.NDOF
    var tab = List[Scalar[dt]](length=2 * n, fill=Scalar[dt](0))
    var names = List[String]()
    for j in range(n):
        var nm = R.joint_name(j)
        if nm.byte_length() == 0:
            raise Error("sm_mirror_table: this robot declares no joint names (`TrackingRobot.joint_name`)")
        names.append(nm^)
    for j in range(n):
        var partner = names[j].copy()
        if names[j].startswith("left_"):
            partner = String("right_") + String(names[j].removeprefix("left_"))
        elif names[j].startswith("right_"):
            partner = String("left_") + String(names[j].removeprefix("right_"))
        var pj = -1
        for i in range(n):
            if names[i] == partner:
                pj = i
        if pj < 0:
            raise Error("sm_mirror_table: " + names[j] + " has no partner " + partner)
        var flip = "_roll_" in names[j] or "_yaw_" in names[j]
        tab[j] = Scalar[dt](pj)
        tab[n + j] = Scalar[dt](-1.0) if flip else Scalar[dt](1.0)
    for j in range(n):
        var pj = Int(tab[j])
        var sg = Float64(tab[n + j])
        if Int(tab[pj]) != j or Float64(tab[n + pj]) != sg:
            raise Error("sm_mirror_table: the joint pairs are not symmetric at " + names[j])
        # the action a commands q0 + scale·a: its mirror is only the mirrored action if both are symmetric
        if abs(sg * R.default_joint_pos(pj) - R.default_joint_pos(j)) > 1e-9:
            raise Error("sm_mirror_table: the default pose is not mirror-symmetric at " + names[j])
        if abs(R.action_scale(pj) - R.action_scale(j)) > 1e-12 or R.action_scale(j) <= 0.0:
            raise Error("sm_mirror_table: the action scale is not mirror-symmetric (or not declared) at " + names[j])
    return tab^


def sm_tables[dt: DType, R: TrackingRobot](sim: R.SIM, q0: List[Float64]) raises -> SMTables[dt]:
    """The tables for robot R with default joint positions `q0` (n)."""
    comptime L = SMHeadLayout[R]
    if len(q0) != R.NDOF:
        raise Error("sm_tables: q0 has " + String(len(q0)) + " entries, the robot " + String(R.NDOF))
    var tracked_names = R.tracked_bodies()
    if len(tracked_names) != R.N_TRACKED:
        raise Error("sm_tables: " + String(len(tracked_names)) + " tracked bodies, the robot declares " + String(R.N_TRACKED))
    var tracked = sm_body_ids[R](tracked_names)
    var anchor = sm_body_ids[R]([R.anchor_body()])[0]
    var aslot = -1
    for k in range(R.N_TRACKED):
        if tracked[k] == anchor:
            aslot = k
    if aslot < 0:
        raise Error("sm_tables: the anchor '" + R.anchor_body() + "' is not a tracked body")
    var head = List[Scalar[dt]](length=L.SIZE, fill=Scalar[dt](0))
    head[L.ANCHOR] = Scalar[dt](aslot)
    for k in range(R.N_TRACKED):
        head[L.TRACKED + k] = Scalar[dt](tracked[k] - 1)        # FK rows are body id − 1
    for j in range(R.NDOF):
        var lim = sm_soft_limits[R](sim, j)
        head[L.Q0 + j] = Scalar[dt](q0[j])
        head[L.LO + j] = Scalar[dt](lim[0])
        head[L.HI + j] = Scalar[dt](lim[1])
    var hands = sm_body_ids[R](R.hand_bodies())
    if len(hands) != 2:
        raise Error("sm_tables: the robot declares " + String(len(hands)) + " hand bodies, the prompt reward reads 2")
    head[L.HANDS] = Scalar[dt](hands[0] - 1)
    head[L.HANDS + 1] = Scalar[dt](hands[1] - 1)
    # the feet: colliding geoms on a foot body or any body below one
    var foot_ids = sm_body_ids[R](R.foot_bodies())
    var feet = List[Int]()
    for g in range(sim.num_geoms()):
        if Int(sim.geom_field(g, GEOM_IDX_CONTYPE)) == 0 and Int(sim.geom_field(g, GEOM_IDX_CONAFFINITY)) == 0:
            continue
        var b = Int(sim.geom_field(g, GEOM_IDX_BODY))
        var on_foot = False
        while b > 0 and not on_foot:
            for f in foot_ids:
                if b == f:
                    on_foot = True
            b = Int(sim.body_field(b, BODY_IDX_PARENT))
        if on_foot:
            feet.append(g)
    if len(feet) == 0:
        raise Error("sm_tables: no collision geom on the foot bodies")
    var com = sm_body_ids[R]([R.com_body()])[0]
    var root = sm_body_ids[R]([R.root_body()])[0]
    var out = SMTables[dt](sm_fk_tree[dt, R](sim), head^, feet^, com, root - 1)
    comptime if SM_POLICY_SYM:
        out.mirror = sm_mirror_table[dt, R]()
    return out^
