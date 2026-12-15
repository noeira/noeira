"""A contact record's tangent hint is its own pair's: zero, or a capsule's
axis on a plane. Every detection path, both targets.

    pixi run -e nvidia mojo run -I . tests/physics3d/test_contact_tangent_hint.mojo
    pixi run -e apple  mojo run -I . tests/physics3d/test_contact_tangent_hint.mojo

Words 20 to 22 of a contact record are a hint for the first tangent of its
frame, which every solver reads when it is not zero. A capsule on a plane has
one (its axis); no other pair does. A record whose emitter leaves those words
alone carries what its slot held before: another pair's axis. That happened
twice: on the host in a slot of `Data.contacts` (2026-11-12), and on the
device in a window of the sweep kernels' staging slab, across calls
(2026-12-14: 8 records of 667 on the mjlab G1, found by
`test_warp_pairs_gpu`). Since then ONE function writes the hint, the stamp
every pair puts on the records it emitted (`_fill_pair_solparams`).

What has to hold for that to be enough is that every record goes through the
stamp, so this file fills every hint slot with 777 first: the contacts on the
host, the contacts and the staging slab on the device. Then, for each of the
five paths (the all-pairs and the sweep detections on the host; the all-pairs
kernel, the sweep's block kernel and its flat narrow phase on the device):

  - a record of the capsule lying on the floor carries the capsule's axis in
    the world, which differs between the two worlds (x in one, y in the
    other);
  - every other record's hint is zero to the bit: not 777, and not the axis.

The model is fifteen groups a metre apart, six shapes on the floor (capsule,
sphere, box, cylinder, ellipsoid, mesh) and nine pairs in the air (sphere /
sphere, capsule / capsule, box / box, sphere / box, capsule / box, cylinder /
box, mesh / box, ellipsoid / sphere, sphere / capsule), each pair 5 to 10 mm
into each other, so that the plane branch and the pair branch each run their
emitters. Every group must write at
least one record on every path, or the check above passed on nothing.
"""

from std.math import abs, sqrt
from max.gpu.host import DeviceContext

from noeira.physics3d.parser import parse_xml, ModelDefFromXML
from noeira.physics3d.types import ConeType
from noeira.physics3d.fields import Data, Model
from noeira.physics3d.kinematics.forward_kinematics import forward_kinematics
from noeira.physics3d.collision.contact_detection import detect_contacts
from noeira.physics3d.collision.broadphase_sap import detect_contacts_sap
from noeira.physics3d.model.model_dims import ModelDims
from noeira.physics3d.gpu.constants import (
    CONTACT_SIZE,
    METADATA_SIZE,
    META_IDX_NUM_CONTACTS,
    CONTACT_IDX_BODY_A,
    CONTACT_IDX_BODY_B,
    CONTACT_IDX_FRAME_T1_X,
    MODEL_GEOM_SIZE,
    GEOM_IDX_BODY,
)

comptime DTYPE = DType.float32
comptime POISON: Float64 = 777.0

comptime XML = """
<mujoco model="tangent hint">
  <option timestep="0.002"/>
  <asset>
    <mesh name="cube" file="tests/physics3d/assets/mc_cube.stl"/>
  </asset>
  <worldbody>
    <geom name="floor" type="plane" size="40 40 .1"/>
    <body name="b0" pos="0 0 0.045">
      <joint name="j0" type="free"/>
      <geom name="g0" type="capsule" size="0.05 0.2"/>
    </body>
    <body name="b1" pos="2 0 0.095">
      <joint name="j1" type="slide" axis="1 0 0"/>
      <geom name="g1" type="sphere" size="0.1"/>
    </body>
    <body name="b2" pos="4 0 0.095">
      <joint name="j2" type="slide" axis="1 0 0"/>
      <geom name="g2" type="box" size="0.1 0.1 0.1"/>
    </body>
    <body name="b3" pos="6 0 0.095">
      <joint name="j3" type="slide" axis="1 0 0"/>
      <geom name="g3" type="cylinder" size="0.1 0.1"/>
    </body>
    <body name="b4" pos="8 0 0.055">
      <joint name="j4" type="slide" axis="1 0 0"/>
      <geom name="g4" type="ellipsoid" size="0.1 0.08 0.06"/>
    </body>
    <body name="b5" pos="10 0 0.045">
      <joint name="j5" type="slide" axis="1 0 0"/>
      <geom name="g5" type="mesh" mesh="cube"/>
    </body>
    <body name="b6" pos="12 0 2">
      <joint name="j6" type="slide" axis="1 0 0"/>
      <geom name="g6" type="sphere" size="0.1"/>
    </body>
    <body name="b7" pos="12.19 0 2">
      <joint name="j7" type="slide" axis="1 0 0"/>
      <geom name="g7" type="sphere" size="0.1"/>
    </body>
    <body name="b8" pos="14 0 2">
      <joint name="j8" type="slide" axis="1 0 0"/>
      <geom name="g8" type="capsule" size="0.05 0.2"/>
    </body>
    <body name="b9" pos="14 0.09 2" quat="0.7071067811865476 0 0.7071067811865476 0">
      <joint name="j9" type="slide" axis="1 0 0"/>
      <geom name="g9" type="capsule" size="0.05 0.2"/>
    </body>
    <body name="b10" pos="16 0 2">
      <joint name="j10" type="slide" axis="1 0 0"/>
      <geom name="g10" type="box" size="0.1 0.1 0.1"/>
    </body>
    <body name="b11" pos="16.19 0 2">
      <joint name="j11" type="slide" axis="1 0 0"/>
      <geom name="g11" type="box" size="0.1 0.1 0.1"/>
    </body>
    <body name="b12" pos="18 0 2">
      <joint name="j12" type="slide" axis="1 0 0"/>
      <geom name="g12" type="sphere" size="0.1"/>
    </body>
    <body name="b13" pos="18.19 0 2">
      <joint name="j13" type="slide" axis="1 0 0"/>
      <geom name="g13" type="box" size="0.1 0.1 0.1"/>
    </body>
    <body name="b14" pos="20 0 2">
      <joint name="j14" type="slide" axis="1 0 0"/>
      <geom name="g14" type="capsule" size="0.05 0.2"/>
    </body>
    <body name="b15" pos="20.14 0 2">
      <joint name="j15" type="slide" axis="1 0 0"/>
      <geom name="g15" type="box" size="0.1 0.1 0.1"/>
    </body>
    <body name="b16" pos="22 0 2">
      <joint name="j16" type="slide" axis="1 0 0"/>
      <geom name="g16" type="cylinder" size="0.1 0.1"/>
    </body>
    <body name="b17" pos="22.19 0 2">
      <joint name="j17" type="slide" axis="1 0 0"/>
      <geom name="g17" type="box" size="0.1 0.1 0.1"/>
    </body>
    <body name="b18" pos="24 0 2">
      <joint name="j18" type="slide" axis="1 0 0"/>
      <geom name="g18" type="mesh" mesh="cube"/>
    </body>
    <body name="b19" pos="24.14 0 2">
      <joint name="j19" type="slide" axis="1 0 0"/>
      <geom name="g19" type="box" size="0.1 0.1 0.1"/>
    </body>
    <body name="b20" pos="26 0 2">
      <joint name="j20" type="slide" axis="1 0 0"/>
      <geom name="g20" type="ellipsoid" size="0.1 0.08 0.06"/>
    </body>
    <body name="b21" pos="26.19 0 2">
      <joint name="j21" type="slide" axis="1 0 0"/>
      <geom name="g21" type="sphere" size="0.1"/>
    </body>
    <body name="b22" pos="28 0 2">
      <joint name="j22" type="slide" axis="1 0 0"/>
      <geom name="g22" type="sphere" size="0.1"/>
    </body>
    <body name="b23" pos="28.14 0 2">
      <joint name="j23" type="slide" axis="1 0 0"/>
      <geom name="g23" type="capsule" size="0.05 0.2"/>
    </body>
  </worldbody>
</mujoco>
"""

comptime fm = parse_xml(XML)
comptime FM = ModelDefFromXML[
    xml=XML,
    nbody=fm.NBODY, njoint=fm.NJOINT, nq=fm.NQ, nv=fm.NV,
    ngeom=fm.NGEOM, nact=fm.NACT, ntex=fm.NTEX, nmat=fm.NMAT,
    nlight=fm.NLIGHT, ncam=fm.NCAM, nsite=fm.NSITE,
    max_tendon=fm.NTENDON,
    cone_type=ConeType.PYRAMIDAL,
    max_contacts=64,
    obs_dim_override=1,
    obs_qpos_skip=0,
    timestep=fm.TIMESTEP,
]
comptime NQ: Int = FM.NQ
comptime MD = ModelDims[FM, 64]
comptime BATCH: Int = 2
comptime MCON: Int = FM.MAX_CONTACTS
comptime NBODIES: Int = 24
comptime NPLANE: Int = 6  # groups 0..5: body k on the floor
comptime NGROUPS: Int = 15  # then nine pairs: bodies (6,7), (8,9), ...
comptime Dat = Data[DTYPE, MD, BATCH]
comptime Mod = Model[DTYPE, MD]

comptime S: Float64 = 0.7071067811865476


def _poses() -> List[Float64]:
    """The capsule on the floor is the one free body (qpos 0..6: x, y, z, qw,
    qx, qy, qz): it lies along x in world 0 (its z axis turned onto x, a
    quarter turn about y) and along y in world 1 (a quarter turn about x, the
    other way). Every other body is where the model puts it, on a slide joint
    at zero."""
    var q = List[Float64](length=BATCH * NQ, fill=0.0)
    for w in range(BATCH):
        var o = w * NQ
        q[o + 2] = 0.045
        q[o + 3] = S
        if w == 0:
            q[o + 5] = S
        else:
            q[o + 4] = -S
    return q^


def _group_name(g: Int) -> String:
    var names: List[String] = [
        "capsule on the floor", "sphere on the floor", "box on the floor",
        "cylinder on the floor", "ellipsoid on the floor", "mesh on the floor",
        "sphere / sphere", "capsule / capsule", "box / box", "sphere / box",
        "capsule / box", "cylinder / box", "mesh / box", "ellipsoid / sphere",
        "sphere / capsule",
    ]
    return names[g]


def _poison_host(mut d: Dat):
    """777 in the hint of every contact slot and of every staged record, and
    in every contact count."""
    for e in range(BATCH):
        for c in range(MCON):
            for k in range(3):
                d.contacts.data[
                    (e * MCON + c) * CONTACT_SIZE + CONTACT_IDX_FRAME_T1_X + k
                ] = Scalar[DTYPE](POISON)
        d.meta.data[e * METADATA_SIZE + META_IDX_NUM_CONTACTS] = Scalar[DTYPE](POISON)
    var row = d.coll_stage.n // BATCH
    for i in range(d.coll_stage.n):
        var w = (i % row) % CONTACT_SIZE
        if w >= CONTACT_IDX_FRAME_T1_X and w < CONTACT_IDX_FRAME_T1_X + 3:
            d.coll_stage.data[i] = Scalar[DTYPE](POISON)


def _check(name: String, d: Dat, body_of: List[Int]) raises -> Int:
    """The host copy's records against the rule. Returns the failures."""
    var failed = 0
    var total = 0
    var with_hint = 0
    for e in range(BATCH):
        var n = Int(d.meta.data[e * METADATA_SIZE + META_IDX_NUM_CONTACTS])
        if n <= 0 or n > MCON:
            raise Error(name + ", world " + String(e) + ": " + String(n) + " contacts")
        var seen = List[Int](length=NGROUPS, fill=0)
        for c in range(n):
            var o = (e * MCON + c) * CONTACT_SIZE
            var a = Int(d.contacts.data[o + CONTACT_IDX_BODY_A])
            var b = Int(d.contacts.data[o + CONTACT_IDX_BODY_B])
            # which bodies of the model the record names
            var ka = -1
            var kb = -1
            for k in range(NBODIES):
                if body_of[k] == a:
                    ka = k
                if body_of[k] == b:
                    kb = k
            var g = -1
            if ka >= 0 and kb >= 0:
                var lo = ka if ka < kb else kb
                var hi = kb if ka < kb else ka
                if lo >= NPLANE and (lo - NPLANE) % 2 == 0 and hi == lo + 1:
                    g = NPLANE + (lo - NPLANE) // 2
            elif ka >= 0 or kb >= 0:
                var k1 = ka if ka >= 0 else kb
                if k1 < NPLANE:
                    g = k1
            if g < 0:
                raise Error(
                    name + ", world " + String(e) + ": a record between bodies "
                    + String(a) + " and " + String(b) + ", which no group has"
                )
            seen[g] += 1
            total += 1
            var tx = Float64(d.contacts.data[o + CONTACT_IDX_FRAME_T1_X])
            var ty = Float64(d.contacts.data[o + CONTACT_IDX_FRAME_T1_X + 1])
            var tz = Float64(d.contacts.data[o + CONTACT_IDX_FRAME_T1_X + 2])
            if g == 0:
                # the capsule's axis in this world: x in world 0, y in world 1
                var along = tx if e == 0 else ty
                var norm = sqrt(tx * tx + ty * ty + tz * tz)
                if abs(norm - 1.0) > 1e-5 or abs(abs(along) - 1.0) > 1e-5:
                    print("  FAIL", name, ", world", e, ", the capsule on the floor: hint", tx, ty, tz, ", not its axis")
                    failed += 1
                else:
                    with_hint += 1
            elif tx != 0.0 or ty != 0.0 or tz != 0.0:
                print("  FAIL", name, ", world", e, ",", _group_name(g), ": hint", tx, ty, tz, ", not zero")
                failed += 1
        for g in range(NGROUPS):
            if seen[g] == 0:
                raise Error(
                    name + ", world " + String(e) + ": no record for "
                    + _group_name(g) + ", so its emitter was not checked"
                )
    if with_hint != 2 * BATCH and failed == 0:
        raise Error(name + ": " + String(with_hint) + " records carry the capsule's axis, not " + String(2 * BATCH))
    if failed == 0:
        print("  ok:", name, ":", total, "records in", BATCH, "worlds, every group present;", with_hint, "carry the capsule's axis, the others no hint")
    return failed


def main() raises:
    var ctx = DeviceContext()
    var mf = Mod()
    FM.init_fields[DTYPE](ctx, mf)
    var d = Dat()
    # geom 0 is the floor, geom k + 1 is body k's
    var body_of = List[Int]()
    for k in range(NBODIES):
        body_of.append(Int(mf.geoms.data[(k + 1) * MODEL_GEOM_SIZE + GEOM_IDX_BODY]))
    var q = _poses()
    for i in range(BATCH * NQ):
        d.qpos.data[i] = Scalar[DTYPE](q[i])
    var failed = 0

    # ── the host ────────────────────────────────────────────────────────────
    forward_kinematics["cpu", DTYPE, BATCH=BATCH](d, mf, None)
    _poison_host(d)
    detect_contacts["cpu", DTYPE, BATCH=BATCH](d, mf)
    failed += _check("host, all pairs", d, body_of)
    _poison_host(d)
    detect_contacts_sap["cpu", DTYPE, BATCH=BATCH](d, mf)
    failed += _check("host, sweep", d, body_of)

    # ── the device ──────────────────────────────────────────────────────────
    d.upload_all(ctx)
    forward_kinematics["gpu", DTYPE, BATCH=BATCH](d, mf, ctx)
    for path in range(3):
        _poison_host(d)
        d.contacts.upload_resident(ctx)
        d.meta.upload_resident(ctx)
        d.coll_stage.upload_resident(ctx)
        var name: String
        if path == 0:
            name = "device, all pairs"
            detect_contacts["gpu", DTYPE, BATCH=BATCH](d, mf, ctx)
        elif path == 1:
            name = "device, sweep, block kernel"
            detect_contacts_sap["gpu", DTYPE, BATCH=BATCH, FLAT=False](d, mf, ctx)
        else:
            name = "device, sweep, flat narrow phase"
            detect_contacts_sap["gpu", DTYPE, BATCH=BATCH, FLAT=True](d, mf, ctx)
        d.contacts.download(ctx)
        d.meta.download(ctx)
        ctx.synchronize()
        failed += _check(name, d, body_of)

    if failed > 0:
        raise Error(String(failed) + " record(s) with a tangent hint that is not their pair's")
    print("PASS test_contact_tangent_hint")
