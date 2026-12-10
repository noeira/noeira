"""A body's joints by range (`kinematics/body_joints.mojo`).

`_fk_body`, `_vel_body` and `_cdof_body` take the range of joint indices
that holds a body's joints. On a model whose joints are ordered by body (as
MuJoCo's compiler orders them) a cursor gives each body its exact range; on
any other model the range is every joint, the old scan.

dm_control's humanoid: a free root, three joints on one body in places, 21
joints in all.
- `test_ranges_are_exact_on_an_ordered_model`: each body's range is the
  lowest to the highest index of its joints, and nothing else in it.
- `test_an_unordered_table_gives_the_same_kinematics`: the joint rows are
  rotated (the last joint first), which keeps each body's own joints in
  order. FK, body velocities and `cdof` must come out bit for bit the same
  as on the ordered table. A cursor applied to the rotated table would lose
  the joints of every body before the moved one.
- `test_the_cpu_tree_walk_crba_matches_the_dense_crba`: the tree-walk CRBA
  finds each body's first and last dof in one pass on the CPU (one thread);
  its `M` must match the dense CRBA's within round-off. The humanoid has
  children under bodies with several dofs, which is where the last dof
  matters (a dof's parent is its parent body's last dof).

Run with:
    pixi run mojo run -I . tests/physics3d/test_body_joint_ranges.mojo
"""

from std.math import sin, cos, abs
from std.testing import assert_true, TestSuite
from max.gpu.host import DeviceContext

from noeira.physics3d.fields import Data, Model, DynamicsScratch, DYN2, rl2
from noeira.physics3d.kinematics.forward_kinematics import (
    forward_kinematics,
    compute_body_velocities,
)
from noeira.physics3d.kinematics.body_joints import (
    joint_body,
    joints_ordered_by_body,
    next_joint_range,
)
from noeira.physics3d.dynamics.subtree_com import compute_subtree_com
from noeira.physics3d.dynamics.cdof import compute_cdof
from noeira.physics3d.dynamics.mass_matrix import compute_mass_matrix
from noeira.physics3d.gpu.constants import MODEL_JOINT_SIZE
from noeira.physics3d.model.model_dims import ModelDims
from noeira.envs.dm_control.humanoid.humanoid_xml import DMHumanoidModel

comptime M = DMHumanoidModel
comptime MD = ModelDims[M]
comptime DT = DType.float64


def _model() raises -> Model[DT, MD]:
    var ctx = DeviceContext()
    var mf = Model[DT, MD]()
    M.init_fields[DT](ctx, mf)
    return mf^


def _kinematics(mut mf: Model[DT, MD]) raises -> List[Float64]:
    """FK, subtree COM, body velocities and `cdof` at a fixed state, every
    output in one list."""
    var d = Data[DT, MD, 1]()
    var nq = d.dims.get_nq()
    var nv = d.dims.get_nv()
    var nb = d.dims.get_nbody()
    for i in range(nq):
        d.qpos.data[i] = 0.3 * sin(1.3 * Float64(i) + 0.4)
    # a unit quaternion for the free root
    d.qpos.data[3] = 0.9
    d.qpos.data[4] = 0.1
    d.qpos.data[5] = -0.3
    d.qpos.data[6] = 0.2
    for i in range(nv):
        d.qvel.data[i] = 0.7 * cos(1.9 * Float64(i) - 0.2)
    forward_kinematics["cpu", DT, BATCH=1](d, mf, None)
    compute_subtree_com["cpu", DT, BATCH=1](d, mf)
    compute_body_velocities["cpu", DT, BATCH=1](d, mf, None)
    var sc = DynamicsScratch[DT, MD, 1]()
    compute_cdof["cpu", DT, BATCH=1](d, mf, sc)
    var out = List[Float64]()
    for i in range(nb * 3):
        out.append(Float64(d.xpos.data[i]))
        out.append(Float64(d.xipos.data[i]))
        out.append(Float64(d.xvel.data[i]))
        out.append(Float64(d.xangvel.data[i]))
    for i in range(nb * 4):
        out.append(Float64(d.xquat.data[i]))
    for i in range(nv * 6):
        out.append(Float64(sc.cdof.data[i]))
    return out^


def test_ranges_are_exact_on_an_ordered_model() raises:
    var mf = _model()
    var nj = mf.dims.get_njoint()
    var nb = mf.dims.get_nbody()
    var jt = mf.joints.tt_dyn["cpu", DYN2](rl2(nj, MODEL_JOINT_SIZE))
    assert_true(joints_ordered_by_body(jt, nj), "humanoid's joints by body")
    var jc = 0
    var multi = 0
    for b in range(1, nb):
        var r = next_joint_range(jt, nj, True, b, jc)
        var lo = nj
        var hi = 0
        for j in range(nj):
            if joint_body(jt, j) == b:
                lo = min(lo, j)
                hi = max(hi, j + 1)
        if hi == 0:
            assert_true(r[0] == r[1], "a body with no joint: empty range")
        else:
            assert_true(r[0] == lo and r[1] == hi, "range of body " + String(b))
            if hi - lo > 1:
                multi += 1
        for j in range(r[0], r[1]):
            assert_true(joint_body(jt, j) == b, "a joint of another body")
    print("  bodies with several joints:", multi)
    assert_true(multi > 0, "the model must have a body with several joints")


def test_an_unordered_table_gives_the_same_kinematics() raises:
    var mf = _model()
    var ref_ = _kinematics(mf)
    var nj = mf.dims.get_njoint()
    var w = MODEL_JOINT_SIZE
    # rotate the joint rows: the last joint first
    var rows = List[Float64]()
    for k in range(nj * w):
        rows.append(Float64(mf.joints.data[k]))
    for j in range(nj):
        var src = (j - 1 + nj) % nj
        for t in range(w):
            mf.joints.data[j * w + t] = Scalar[DT](rows[src * w + t])
    var jt = mf.joints.tt_dyn["cpu", DYN2](rl2(nj, w))
    assert_true(
        not joints_ordered_by_body(jt, nj), "the rotated table is unordered"
    )
    var got = _kinematics(mf)
    assert_true(len(got) == len(ref_), "output sizes")
    var ndiff = 0
    for i in range(len(got)):
        if got[i] != ref_[i]:
            ndiff += 1
    print("  outputs:", len(got), "differing:", ndiff)
    assert_true(ndiff == 0, "the unordered table changed the kinematics")


def _crba[TREEWALK: Bool](mut mf: Model[DT, MD]) raises -> List[Float64]:
    var d = Data[DT, MD, 1]()
    var nq = d.dims.get_nq()
    var nv = d.dims.get_nv()
    for i in range(nq):
        d.qpos.data[i] = 0.3 * sin(1.3 * Float64(i) + 0.4)
    d.qpos.data[3] = 0.9
    d.qpos.data[4] = 0.1
    d.qpos.data[5] = -0.3
    d.qpos.data[6] = 0.2
    forward_kinematics["cpu", DT, BATCH=1](d, mf, None)
    compute_subtree_com["cpu", DT, BATCH=1](d, mf)
    var sc = DynamicsScratch[DT, MD, 1]()
    compute_cdof["cpu", DT, BATCH=1](d, mf, sc)
    compute_mass_matrix["cpu", DT, BATCH=1, TREEWALK=TREEWALK](d, mf, sc, None)
    var out = List[Float64]()
    for i in range(nv * nv):
        out.append(Float64(sc.M.data[i]))
    return out^


def test_the_cpu_tree_walk_crba_matches_the_dense_crba() raises:
    var mf = _model()
    var mt = _crba[True](mf)
    var md = _crba[False](mf)
    var worst = 0.0
    var scale = 0.0
    var nz = 0
    for i in range(len(mt)):
        worst = max(worst, abs(mt[i] - md[i]))
        scale = max(scale, abs(md[i]))
        if md[i] != 0.0:
            nz += 1
    print("  M entries:", len(mt), "non-zero:", nz, "max |tree - dense|:", worst,
          "max |M|:", scale)
    assert_true(nz > len(mt) // 10, "M must have off-diagonal entries")
    assert_true(worst <= 1e-12 * scale, "tree-walk CRBA differs from dense")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
