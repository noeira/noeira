"""A body's joints as a range of joint indices.

`_fk_body`, `_vel_body` and `_cdof_body` visit a body's joints in ascending
index order, keeping those whose `JOINT_IDX_BODY_ID` is the body. They used
to scan every joint for every body: `nbody x njoint` loads a pass, 227 x 681
on the folding towel (D0), three passes a step. MuJoCo's compiler orders
joints by body (`jnt_bodyid` never decreases), so a cursor walking the bodies
in ascending order finds each body's joints as one contiguous range. The
callers keep their test on the body id, so a range that is too wide only
costs time: a model whose joints are not ordered gets `(0, njoint)`, the old
scan. The joints visited and their order are the same either way.
"""

from layout import TileTensor, TensorLayout

from ..gpu.constants import JOINT_IDX_BODY_ID


@always_inline
def joint_body[
    DTYPE: DType, L_JOINTS: TensorLayout
](joints: TileTensor[DTYPE, L_JOINTS, MutAnyOrigin], j: Int) -> Int:
    """The body joint `j` belongs to."""
    return Int(rebind[Scalar[DTYPE]](joints[j, JOINT_IDX_BODY_ID]))


@always_inline
def joints_ordered_by_body[
    DTYPE: DType, L_JOINTS: TensorLayout
](joints: TileTensor[DTYPE, L_JOINTS, MutAnyOrigin], njoint: Int) -> Bool:
    """True when no joint belongs to a lower body than the joint before it."""
    var prev = -1
    for j in range(njoint):
        var b = joint_body(joints, j)
        if b < prev:
            return False
        prev = b
    return True


@always_inline
def next_joint_range[
    DTYPE: DType, L_JOINTS: TensorLayout
](
    joints: TileTensor[DTYPE, L_JOINTS, MutAnyOrigin],
    njoint: Int,
    ordered: Bool,
    body: Int,
    mut cursor: Int,
) -> Tuple[Int, Int]:
    """`[lo, hi)` holding every joint of `body`. With `ordered`, the bodies
    must come in ascending order and `cursor` start at 0; otherwise the
    whole range."""
    if not ordered:
        return (0, njoint)
    while cursor < njoint and joint_body(joints, cursor) < body:
        cursor += 1
    var lo = cursor
    while cursor < njoint and joint_body(joints, cursor) == body:
        cursor += 1
    return (lo, cursor)
