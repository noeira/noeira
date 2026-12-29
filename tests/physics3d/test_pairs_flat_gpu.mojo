"""The pair list feeds the flat narrow phase what the sweep did.

    pixi run -e nvidia mojo run -I . tests/physics3d/test_pairs_flat_gpu.mojo

`warp_pairs.detect_contacts_pairs_flat` makes the candidates of
`broadphase_sap`'s flat narrow phase from a fixed list of pairs, where
`detect_contacts_sap` makes them with a sweep. The list may hand over fewer (a
mesh is bounded by its box and not by its sphere) and in another order; the
narrow phase after it is the same code. So on the same poses every world must
end with the SAME RECORDS, word for word, whatever their order inside a body
pair; and the sequence of body pairs must be MuJoCo's.

A box that does not bound its geom loses a contact and says nothing, so the
poses are many and random, over two models:

- a heap: every convex type and a plane tilted off the axes, two meshes with
  their hulls far from the geom's origin, margins and gaps, 512 worlds;
- so101_tower: 68 geoms, the arm's own meshes against the stand, the mat and
  the props, its joints anywhere in their ranges, 512 worlds.

Off NVIDIA the path does not exist (`COLL_FLAT_NARROW`), and the test says so.
"""

from std.testing import assert_true, assert_equal, TestSuite
from std.math import sqrt
from max.gpu.host import DeviceContext

from noeira.physics3d.parser import parse_xml, ModelDefFromXML
from noeira.physics3d.types import ConeType
from noeira.physics3d.fields import Data, Model, DimsLike
from noeira.physics3d.kinematics.forward_kinematics import forward_kinematics
from noeira.physics3d.collision.broadphase_sap import detect_contacts_sap
from noeira.physics3d.collision.ccd_workspace import (
    COLL_FLAT_NARROW, CF_ROW, CF_NCAND,
)
from noeira.physics3d.collision.warp_pairs import (
    WarpPairs, detect_contacts_pairs_flat, pairs_flat_route,
)
from noeira.physics3d.model.model_dims import ModelDims
from noeira.physics3d.gpu.constants import (
    CONTACT_SIZE, METADATA_SIZE, META_IDX_NUM_CONTACTS,
    MODEL_JOINT_SIZE, JOINT_IDX_TYPE, JOINT_IDX_QPOS_ADR,
    JOINT_IDX_RANGE_MIN, JOINT_IDX_RANGE_MAX,
)
from noeira.physics3d.joint_types import JNT_FREE
from noeira.tasks.so101_tower_xml import So101TowerModel

comptime DT = DType.float32
comptime NL: Int = 512
comptime ROUNDS: Int = 4

comptime HEAP_XML = """
<mujoco model="heap">
  <option timestep="0.002"/>
  <asset>
    <mesh name="arm" file="noeira/envs/robots/assets/so_arm100/Upper_Arm.stl" scale=".001 .001 .001"/>
    <mesh name="jaw" file="noeira/envs/robots/assets/so_arm100/Moving_Jaw.stl" scale=".001 .001 .001"/>
    <mesh name="hex" file="tests/physics3d/assets/mc_hex.stl"/>
  </asset>
  <worldbody>
    <geom name="floor" type="plane" size="20 20 .1" euler="12 -8 0" margin=".004"/>
    <geom name="post" type="cylinder" size=".03 .1" pos=".1 .1 .1"/>
    <body><joint type="free"/><geom type="mesh" mesh="arm"/></body>
    <body><joint type="free"/><geom type="mesh" mesh="arm" pos=".02 0 .03" euler="20 40 0"/></body>
    <body><joint type="free"/><geom type="mesh" mesh="jaw" margin=".01" gap=".004"/></body>
    <body><joint type="free"/><geom type="mesh" mesh="jaw"/></body>
    <body><joint type="free"/><geom type="mesh" mesh="hex"/></body>
    <body><joint type="free"/><geom type="box" size=".05 .03 .02"/></body>
    <body><joint type="free"/><geom type="box" size=".02 .06 .03" margin=".006"/></body>
    <body><joint type="free"/><geom type="box" size=".04 .04 .04"/></body>
    <body><joint type="free"/><geom type="cylinder" size=".03 .05"/></body>
    <body><joint type="free"/><geom type="cylinder" size=".05 .01"/></body>
    <body><joint type="free"/><geom type="ellipsoid" size=".02 .04 .06"/></body>
    <body><joint type="free"/><geom type="capsule" size=".02 .06"/></body>
    <body><joint type="free"/><geom type="capsule" size=".015 .04" pos="0 0 .04"/>
      <geom type="sphere" size=".03" pos="0 0 -.02"/></body>
    <body><joint type="free"/><geom type="sphere" size=".04"/></body>
  </worldbody>
</mujoco>
"""

comptime hm = parse_xml(HEAP_XML)
comptime HEAP = ModelDefFromXML[
    xml=HEAP_XML,
    nbody=hm.NBODY, njoint=hm.NJOINT, nq=hm.NQ, nv=hm.NV,
    ngeom=hm.NGEOM, nact=hm.NACT, ntex=hm.NTEX, nmat=hm.NMAT,
    nlight=hm.NLIGHT, ncam=hm.NCAM, nsite=hm.NSITE,
    max_tendon=hm.NTENDON,
    cone_type=ConeType.PYRAMIDAL,
    max_contacts=128,
    obs_dim_override=1,
    obs_qpos_skip=0,
    timestep=hm.TIMESTEP,
]


struct Lcg(Copyable, Movable):
    var s: UInt64

    def __init__(out self, seed: UInt64):
        self.s = seed

    def next(mut self) -> Float64:
        self.s = self.s * 6364136223846793005 + 1442695040888963407
        return Float64((self.s >> 11) & 0x1FFFFFFFFFFFFF) / 9007199254740992.0

    def between(mut self, a: Float64, b: Float64) -> Float64:
        return a + (b - a) * self.next()


def _random_quat(mut rng: Lcg) -> List[Float64]:
    while True:
        var q = List[Float64]()
        var n = 0.0
        for _ in range(4):
            var x = rng.between(-1.0, 1.0)
            q.append(x)
            n += x * x
        if n > 0.05 and n <= 1.0:
            for k in range(4):
                q[k] = q[k] / sqrt(n)
            return q^


def _records(
    contacts: List[Scalar[DT]], base: Int, n: Int
) -> List[List[Float64]]:
    var out = List[List[Float64]]()
    for c in range(n):
        var r = List[Float64]()
        for k in range(CONTACT_SIZE):
            r.append(Float64(contacts[base + c * CONTACT_SIZE + k]))
        out.append(r^)
    return out^


def _body_pair(r: List[Float64]) -> Int:
    """The two bodies of a record as one number, whichever is first."""
    var a = Int(r[0]) if r[0] > 0 else 0
    var b = Int(r[1]) if r[1] > 0 else 0
    return (a * 4096 + b) if a < b else (b * 4096 + a)


def _same(a: List[Float64], b: List[Float64]) -> Bool:
    for k in range(len(a)):
        if a[k] != b[k]:
            return False
    return True


def _case[
    D: DimsLike
](
    name: String, ctx: DeviceContext[], mut mf: Model[DT, D],
    lo: List[Float64], hi: List[Float64], min_per_world: Float64,
) raises:
    """`ROUNDS` draws of `NL` worlds: a free joint anywhere in the box `lo ..
    hi` with any orientation, another joint anywhere in its range."""
    comptime assert pairs_flat_route[D](), "this model does not take the path"
    comptime NQ = D.NQ
    comptime MC = D.MAX_CONTACTS
    var d = Data[DT, D, NL]()
    d.upload_all(ctx)
    var wp = WarpPairs[DT]()
    _ = wp.ready[D](d.dims, mf, ctx)
    assert_true(wp.listed(), name + ": no pair list")
    var rng = Lcg(UInt64(0x9E3779B97F4A7C15))
    var total = 0
    var worlds = 0
    var full = 0
    var cand_s = 0
    var cand_l = 0
    for rnd in range(ROUNDS):
        for e in range(NL):
            for j in range(D.NJOINT):
                var o = j * MODEL_JOINT_SIZE
                var a = e * NQ + Int(mf.joints.data[o + JOINT_IDX_QPOS_ADR])
                var ty = Int(mf.joints.data[o + JOINT_IDX_TYPE])
                if ty == JNT_FREE:
                    for k in range(3):
                        d.qpos.data[a + k] = Scalar[DT](rng.between(lo[k], hi[k]))
                    var q = _random_quat(rng)
                    for k in range(4):
                        d.qpos.data[a + 3 + k] = Scalar[DT](q[k])
                else:
                    d.qpos.data[a] = Scalar[DT](
                        rng.between(
                            Float64(mf.joints.data[o + JOINT_IDX_RANGE_MIN]),
                            Float64(mf.joints.data[o + JOINT_IDX_RANGE_MAX]),
                        )
                    )
        d.qpos.upload(ctx)
        forward_kinematics["gpu", DT, BATCH=NL](d, mf, ctx)

        # both from a zeroed CCD workspace and zeroed costs
        d.ccd_ws.upload(ctx)
        d.coll_flat.upload(ctx)
        detect_contacts_sap["gpu", DT, BATCH=NL, FLAT=True](d, mf, ctx)
        d.contacts.download(ctx)
        d.meta.download(ctx)
        var zeros = d.coll_flat.data.copy()
        d.coll_flat.download(ctx)
        ctx.synchronize()
        var s_n = List[Int]()
        for e in range(NL):
            s_n.append(Int(d.meta.data[e * METADATA_SIZE + META_IDX_NUM_CONTACTS]))
            cand_s += Int(d.coll_flat.data[e * CF_ROW + CF_NCAND])
        var s_c = d.contacts.data.copy()

        d.coll_flat.data = zeros^
        d.ccd_ws.upload(ctx)
        d.coll_flat.upload(ctx)
        detect_contacts_pairs_flat[DT, D, NL](d, mf, wp, ctx)
        d.contacts.download(ctx)
        d.meta.download(ctx)
        zeros = d.coll_flat.data.copy()
        d.coll_flat.download(ctx)
        ctx.synchronize()
        for e in range(NL):
            cand_l += Int(d.coll_flat.data[e * CF_ROW + CF_NCAND])
        d.coll_flat.data = zeros^

        for e in range(NL):
            var n = Int(d.meta.data[e * METADATA_SIZE + META_IDX_NUM_CONTACTS])
            var where_ = name + ": round " + String(rnd) + " world " + String(e)
            if s_n[e] >= MC and n >= MC:
                # past the cap the two keep different contacts, by design
                full += 1
                continue
            assert_equal(n, s_n[e], where_ + ": contacts, list vs sweep")
            total += n
            worlds += 1 if n > 0 else 0
            var a = _records(s_c, e * MC * CONTACT_SIZE, n)
            var b = _records(d.contacts.data, e * MC * CONTACT_SIZE, n)
            var used = List[Bool](length=n, fill=False)
            for c in range(n):
                # the sequence of body pairs is the sweep path's
                assert_true(
                    _body_pair(a[c]) == _body_pair(b[c]),
                    where_ + " contact " + String(c) + ": body pair",
                )
                var hit = -1
                for c2 in range(n):
                    if not used[c2] and _same(b[c], a[c2]):
                        hit = c2
                        break
                if hit < 0:
                    raise Error(
                        where_ + " contact " + String(c)
                        + ": the sweep has no such record"
                    )
                used[hit] = True
    print(
        "  ", name, ": contacts", total, " worlds with some", worlds, "of",
        ROUNDS * NL, " full", full, " candidates: sweep", cand_s, " list",
        cand_l,
    )
    assert_true(
        Float64(total) >= min_per_world * Float64(ROUNDS * NL),
        name + ": too few contacts to mean anything",
    )
    # (the tower's arm, anywhere in its ranges, is often deep in the desk)
    assert_true(full * 3 < ROUNDS * NL, name + ": too many worlds past the cap")
    assert_true(cand_l <= cand_s, name + ": the list is looser than the sweep")


def test_heap() raises:
    comptime if COLL_FLAT_NARROW:
        var ctx = DeviceContext()
        comptime MD = ModelDims[HEAP, 1024]
        var mf = Model[DT, MD]()
        HEAP.init_fields[DT](ctx, mf)
        mf.upload_all(ctx)
        _case[MD](
            "heap", ctx, mf, [-0.15, -0.15, 0.0], [0.15, 0.15, 0.25], 4.0
        )
    else:
        print("   skipped: the flat narrow phase is NVIDIA's")


def test_so101_tower() raises:
    comptime if COLL_FLAT_NARROW:
        var ctx = DeviceContext()
        comptime MD = ModelDims[So101TowerModel, 18700]
        var mf = Model[DT, MD]()
        So101TowerModel.init_fields[DT](ctx, mf)
        mf.upload_all(ctx)
        _case[MD](
            "so101_tower", ctx, mf, [-0.4, -0.4, 0.03], [0.4, 0.4, 0.3], 2.0
        )
    else:
        print("   skipped: the flat narrow phase is NVIDIA's")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
