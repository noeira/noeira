"""The pair-list collision kernel against the sweep kernel. Batched G1
(mjlab's), 16 lanes.

`collision/warp_pairs.detect_contacts_pairs_warp` takes a model's contacts
from a fixed list of geom pairs, on one warp a world, where
`broadphase_sap.detect_contacts_sap` sweeps the geoms' boxes. Both write a
record through the same functions, so what this file can catch is the new
kernel's own part: which pairs it lists, which pair and which poses a lane
hands those functions, the bound that drops a pair, the windows of the
staging slab, the compaction into `d.contacts`, the count.

Five legs, each on 16 poses (standing in the floor, lying, curled, thrown
about), the sweep kernel first and the pair kernel on the same poses:

  1. the model as it is;
  2. a margin on the two spheres and on eight capsules (read by the kernel
     every step, not kept in the list): contacts at a positive distance;
  3. two geoms moved on their body (a geom's place is read every step
     too): the head's sphere onto the pelvis's, the one sphere/sphere pair
     of the model, which cannot meet otherwise; and a capsule laid beside
     another with its axis, for the two points of parallel capsules;
  4. two geoms taken out of collision by their masks (the list is a cache of
     the model: `WarpPairs.ready` must see the change and rebuild);
  5. one `EulerIntegrator.step` of the env, which must reach the pair kernel
     on its own and leave the sweep kernel's contacts.

COMPARED, a world at a time: the count, and the records as a set, all 30
words, each record of one kernel paired with one of the other on the same
two bodies (legs 1-4 bar: 1e-6; leg 5, 5e-6 and without the words the solver
and the lane friction write after detection: its poses come from another
kinematics kernel). The pair kernel's records must
also come in MuJoCo's order of body pairs.

Checked on every run, so that the comparison is of what it says:
  - the list holds 502 pairs, the count of the model's collidable pairs;
  - `d.contacts` and the count held 777 on the device before the pair
    kernel ran;
  - each kind of pair wrote records: plane/sphere, plane/capsule,
    capsule/capsule, and the one-point kinds (a sphere with a capsule or a
    sphere); some pair wrote two; in leg 3, the two spheres' own record is
    there, at the distance their radii give, and the two parallel capsules'
    two records;
  - some world had more than 32 candidates (a second round of the narrow
    phase) and no world filled `max_contacts` (the two kernels drop
    different records past it);
  - leg 5: the candidate count's word of the staging slab, which only the
    pair kernel writes, was written by the step.

⚠ THE STAGING SLAB IS ZEROED BEFORE EACH RUN OF THE SWEEP KERNEL, AND NOT
BEFORE THE PAIR KERNEL'S. A record's tangent words (20-22) are written by a
capsule on a plane only; the serial reference zeroes them for every slot
first (`_detect_contacts_sap_env`), the pair kernel for each of its windows,
and the sweep's device kernels do not: a record of theirs that writes no
tangent keeps the one an earlier call left in its window (8 records of 667
in leg 2, before this file cleared the slab). So the reference here is the
sweep kernel on a clean slab, and the pair kernel runs on the slab the sweep
kernel has just written.

NVIDIA ONLY: the batched G1 does not build for Metal; this prints SKIP.

Run: pixi run -e nvidia mojo run -I . tests/physics3d/test_warp_pairs_gpu.mojo
"""

from std.math import abs, sqrt, sin, cos
from std.sys import default_accelerator

from max.gpu.host import DeviceContext

from noeira.envs.phyics3d_batched_env import Phyics3dBatchedEnv
from noeira.envs.robots.unitree_g1_mjlab_config import UnitreeG1MjlabConfig
from noeira.envs.robots.unitree_g1_mjlab_xml import UnitreeG1MjlabModel
from noeira.nn.constants import DT
from noeira.physics3d.constants import GEOM_PLANE, GEOM_SPHERE, GEOM_CAPSULE
from noeira.physics3d.gpu.constants import (
    CONTACT_SIZE,
    METADATA_SIZE,
    META_IDX_NUM_CONTACTS,
    MODEL_GEOM_SIZE,
    GEOM_IDX_TYPE,
    GEOM_IDX_BODY,
    GEOM_IDX_MARGIN,
    GEOM_IDX_POS_X,
    GEOM_IDX_QUAT_X,
    GEOM_IDX_RADIUS,
    GEOM_IDX_CONTYPE,
    GEOM_IDX_CONAFFINITY,
)
from noeira.physics3d.kinematics.forward_kinematics import forward_kinematics
from noeira.physics3d.collision.broadphase_sap import detect_contacts_auto
from noeira.physics3d.collision.warp_pairs import (
    WarpPairs,
    WP_ROW,
    WP_STAGE_NCAND,
    detect_contacts_pairs_warp,
)

comptime NL = 16
comptime GEnv = Phyics3dBatchedEnv[
    UnitreeG1MjlabModel, UnitreeG1MjlabConfig, NL, TERMINATE_ON_UNHEALTHY=False, LANE_DR=True,
]
comptime NQ = GEnv.NQ
comptime NV = GEnv.NV
comptime NB = GEnv.NBODY
comptime BAR = 1e-6
# Leg 5: the step's poses are `kinematics_warp`'s, the sweep kernel's here
# `forward_kinematics`'; the two agree to 2e-7 (`test_warp_fk_gpu`).
comptime BAR_STEP = 5e-6
comptime POISON = 777.0
comptime EXPECTED_PAIRS = 502

# kinds of a listed pair
comptime K_PS = 0
comptime K_PC = 1
comptime K_CC = 2
comptime K_POINT = 3


struct Found(Movable):
    """What one kernel left: each world's count and its records."""

    var ncon: List[Int]
    var rec: List[Float64]
    var maxc: Int

    def __init__(out self, mut env: GEnv, ctx: DeviceContext) raises:
        env.d.contacts.download(ctx)
        env.d.meta.download(ctx)
        self.maxc = env.d.dims.get_max_contacts()
        self.ncon = List[Int]()
        self.rec = List[Float64]()
        for l in range(NL):
            self.ncon.append(
                Int(env.d.meta.data[l * METADATA_SIZE + META_IDX_NUM_CONTACTS])
            )
        for i in range(NL * self.maxc * CONTACT_SIZE):
            self.rec.append(Float64(env.d.contacts.data[i]))

    def at(self, l: Int, c: Int, f: Int) -> Float64:
        return self.rec[(l * self.maxc + c) * CONTACT_SIZE + f]


def _poses(base: List[Float64]) -> List[Float64]:
    """16 poses: standing in the floor, lying on the back, curled low, and
    thrown about on the side, four of each."""
    var q = List[Float64]()
    for l in range(NL):
        var kind = l % 4
        var rep = l // 4
        for k in range(NQ):
            var v = base[k]
            if k >= 7:
                var amp: Float64
                if kind == 0:
                    amp = 0.05 * Float64(rep)
                elif kind == 1:
                    amp = 0.25 + 0.15 * Float64(rep)
                elif kind == 2:
                    amp = 0.9 + 0.2 * Float64(rep)
                else:
                    amp = 0.5 + 0.25 * Float64(rep)
                v += amp * sin(1.7 * Float64(k) + 0.9 * Float64(l) + 0.3)
            q.append(v)
        var o = l * NQ
        q[o + 0] = 0.4 * Float64(l)
        q[o + 1] = -0.2 * Float64(rep)
        var half = 0.0
        var ax = 0.0
        var ay = 0.0
        if kind == 0:
            q[o + 2] = base[2] - 0.004 - 0.006 * Float64(rep)
        elif kind == 1:
            q[o + 2] = 0.10 + 0.02 * Float64(rep)
            half = -0.785398 + 0.03 * Float64(rep)
            ay = 1.0
        elif kind == 2:
            q[o + 2] = 0.22 + 0.03 * Float64(rep)
            half = 0.5 + 0.1 * Float64(rep)
            ay = 1.0
        else:
            q[o + 2] = 0.12 + 0.02 * Float64(rep)
            half = 0.785398 - 0.04 * Float64(rep)
            ax = 1.0
        q[o + 3] = cos(half)
        q[o + 4] = ax * sin(half)
        q[o + 5] = ay * sin(half)
        q[o + 6] = 0.0
    return q^


def _set_poses(mut env: GEnv, q: List[Float64], ctx: DeviceContext) raises:
    for i in range(NL * NQ):
        env.d.qpos.data[i] = Scalar[DT](q[i])
    env.d.qpos.upload_resident(ctx)
    forward_kinematics["gpu", DT, BATCH=NL, LANE_DR=True](env.d, env.mf, Optional(ctx))


def _poison_contacts(mut env: GEnv, ctx: DeviceContext) raises:
    for i in range(env.d.contacts.n):
        env.d.contacts.data[i] = POISON
    for l in range(NL):
        env.d.meta.data[l * METADATA_SIZE + META_IDX_NUM_CONTACTS] = POISON
    env.d.contacts.upload_resident(ctx)
    env.d.meta.upload_resident(ctx)
    env.d.contacts.download(ctx)
    env.d.meta.download(ctx)
    for i in range(env.d.contacts.n):
        if Float64(env.d.contacts.data[i]) != POISON:
            raise Error("the 777 did not reach `d.contacts` on the device")
    for l in range(NL):
        if Float64(env.d.meta.data[l * METADATA_SIZE + META_IDX_NUM_CONTACTS]) != POISON:
            raise Error("the 777 did not reach the contact count on the device")


def _quat(data: List[Scalar[DT]], o: Int) -> List[Float64]:
    """Four words (x, y, z, w) as a quaternion."""
    return [
        Float64(data[o]), Float64(data[o + 1]), Float64(data[o + 2]),
        Float64(data[o + 3]),
    ]


def _qmul(a: List[Float64], b: List[Float64]) -> List[Float64]:
    """The product a b (x, y, z, w)."""
    return [
        a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
        a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
        a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
    ]


def _qrot(q: List[Float64], v: List[Float64]) -> List[Float64]:
    """The vector v turned by the unit quaternion q."""
    var p = _qmul(_qmul(q, [v[0], v[1], v[2], 0.0]), [-q[0], -q[1], -q[2], q[3]])
    return [p[0], p[1], p[2]]


def _clear_stage(mut env: GEnv, ctx: DeviceContext) raises:
    """Zero the staging slab on the device (see the module docstring)."""
    for i in range(env.d.coll_stage.n):
        env.d.coll_stage.data[i] = 0
    env.d.coll_stage.upload_resident(ctx)


def _ncand(mut env: GEnv, ctx: DeviceContext) raises -> List[Int]:
    env.d.coll_stage.download(ctx)
    var per = env.d.coll_stage.n // NL
    var out = List[Int]()
    for l in range(NL):
        out.append(Int(env.d.coll_stage.data[l * per + WP_STAGE_NCAND]))
    return out^


def _body_key(a: Float64, b: Float64) -> Int:
    var ba = Int(a) if a > 0.0 else 0
    var bb = Int(b) if b > 0.0 else 0
    var lo = ba if ba < bb else bb
    var hi = bb if ba < bb else ba
    return lo * (NB + 1) + hi


def _kinds_of(geom_body: List[Int], wp: WarpPairs[DT], body_a: Int, body_b: Int) -> List[Int]:
    """The kinds of the listed pairs that write records on these two bodies,
    in the record's order of bodies (`body_b` is -1 against a plane)."""
    var kinds = List[Int]()
    for p in range(wp.n):
        var gi = Int(wp.rows.data[(p + 1) * WP_ROW + 0])
        var gj = Int(wp.rows.data[(p + 1) * WP_ROW + 1])
        var ti = Int(wp.rows.data[(p + 1) * WP_ROW + 2])
        var tj = Int(wp.rows.data[(p + 1) * WP_ROW + 3])
        var bi = geom_body[gi]
        var bj = geom_body[gj]
        var k = K_POINT
        if ti == GEOM_PLANE:
            if not (bj == body_a and body_b == -1):
                continue
            k = K_PS if tj == GEOM_SPHERE else K_PC
        else:
            if not (bi == body_a and bj == body_b):
                continue
            if ti == GEOM_CAPSULE and tj == GEOM_CAPSULE:
                k = K_CC
        kinds.append(k)
    return kinds^


def _compare(
    name: String,
    geom_body: List[Int],
    wp: WarpPairs[DT],
    old: Found,
    new: Found,
    ncand: List[Int],
    words: List[Int],
    bar: Float64,
    mut kind_count: List[Int],
) raises -> Int:
    """The two kernels' records, world by world. Returns the failures."""
    var failed = 0
    var worst = Float64(0)
    var exact = 0
    var total = 0
    var most = 0
    var most_cand = 0
    var two = 0
    var positive = 0
    for l in range(NL):
        var n = new.ncon[l]
        if ncand[l] > most_cand:
            most_cand = ncand[l]
        if old.ncon[l] >= old.maxc or n >= new.maxc:
            print("  FAIL", name, "world", l, "fills max_contacts:", old.ncon[l], n)
            failed += 1
            continue
        if n != old.ncon[l]:
            print("  FAIL", name, "world", l, ": contacts", n, "sweep kernel", old.ncon[l])
            failed += 1
            continue
        if n > most:
            most = n
        total += n
        var used = List[Bool]()
        for _ in range(n):
            used.append(False)
        var last_key = -1
        for c in range(n):
            var key = _body_key(new.at(l, c, 0), new.at(l, c, 1))
            if key < last_key:
                print("  FAIL", name, "world", l, "record", c, ": not in the order of body pairs")
                failed += 1
            last_key = key
            var best = -1
            var best_d = Float64(1e30)
            for c2 in range(n):
                if used[c2]:
                    continue
                if old.at(l, c2, 0) != new.at(l, c, 0) or old.at(l, c2, 1) != new.at(l, c, 1):
                    continue
                var dmax = Float64(0)
                for w in range(len(words)):
                    var f = words[w]
                    var dd = abs(old.at(l, c2, f) - new.at(l, c, f))
                    if dd != dd:
                        dd = 1e30
                    if dd > dmax:
                        dmax = dd
                if dmax < best_d:
                    best_d = dmax
                    best = c2
            if best < 0:
                print("  FAIL", name, "world", l, "record", c, ": the sweep kernel has no record left on bodies", new.at(l, c, 0), new.at(l, c, 1))
                failed += 1
                continue
            used[best] = True
            if best_d > worst:
                worst = best_d
            if best_d == 0.0:
                exact += 1
            if best_d > bar:
                print("  FAIL", name, "world", l, "record", c, ": differs from the sweep kernel's by", best_d)
                for w in range(len(words)):
                    var f = words[w]
                    if abs(old.at(l, best, f) - new.at(l, c, f)) > bar:
                        print("       word", f, ": sweep", old.at(l, best, f), " pairs", new.at(l, c, f))
                failed += 1
            if new.at(l, c, 8) > 0.0:
                positive += 1
            var kinds = _kinds_of(geom_body, wp, Int(new.at(l, c, 0)), Int(new.at(l, c, 1)))
            if len(kinds) == 0:
                print("  FAIL", name, "world", l, "record", c, ": no listed pair is on its two bodies")
                failed += 1
            else:
                var same = True
                for i in range(len(kinds)):
                    if kinds[i] != kinds[0]:
                        same = False
                # a body with a sphere and a capsule on the plane: only the
                # capsule's record carries a tangent (its axis)
                if not same and new.at(l, c, 1) == -1.0:
                    var hinted = (
                        new.at(l, c, 20) != 0.0 or new.at(l, c, 21) != 0.0
                        or new.at(l, c, 22) != 0.0
                    )
                    kind_count[K_PC if hinted else K_PS] += 1
                if same:
                    kind_count[kinds[0]] += 1
                    # two records of ONE listed pair: a manifold
                    if len(kinds) == 1 and c > 0 and (
                        new.at(l, c - 1, 0) == new.at(l, c, 0)
                        and new.at(l, c - 1, 1) == new.at(l, c, 1)
                    ):
                        two += 1
    print(
        " ", name, ": contacts", total, "(a world's most", most, "of", new.maxc,
        "); candidates, a world's most", most_cand, "; worst difference", worst,
        "; equal to the bit", exact, "; second records of a pair", two,
        "; at a positive distance", positive,
    )
    kind_count[5] += two
    kind_count[6] += positive
    if most_cand > kind_count[7]:
        kind_count[7] = most_cand
    return failed


def _both(
    name: String,
    mut env: GEnv,
    geom_body: List[Int],
    mut wp: WarpPairs[DT],
    q: List[Float64],
    words: List[Int],
    mut kind_count: List[Int],
    ctx: DeviceContext,
) raises -> Int:
    """The sweep kernel, then the pair kernel, on the poses `q`."""
    _set_poses(env, q, ctx)
    _clear_stage(env, ctx)
    detect_contacts_auto["gpu", DT, BATCH=NL](env.d, env.mf, Optional(ctx))
    var old = Found(env, ctx)
    _poison_contacts(env, ctx)
    if not wp.ready(env.d.dims, env.mf, ctx):
        raise Error(name + ": the model is outside the pair kernel's class")
    detect_contacts_pairs_warp(env.d, env.mf, wp, ctx)
    var new = Found(env, ctx)
    var ncand = _ncand(env, ctx)
    return _compare(name, geom_body, wp, old, new, ncand, words, BAR, kind_count)


def main() raises:
    comptime if not default_accelerator().is_nvidia_gpu():
        print("SKIP test_warp_pairs_gpu: needs an NVIDIA accelerator (the batched G1)")
        return
    else:
        var ctx = DeviceContext()
        var env = GEnv(ctx)
        env.reset_batch[NL](Optional(ctx), 0)
        env.d.qpos.download(ctx)
        var base = List[Float64]()
        for k in range(NQ):
            base.append(Float64(env.d.qpos.data[k]))
        var q = _poses(base)
        var ngeom = env.d.dims.get_ngeom()
        var geom_body = List[Int]()
        for g in range(ngeom):
            geom_body.append(Int(env.mf.geoms.data[g * MODEL_GEOM_SIZE + GEOM_IDX_BODY]))
        var all_words = List[Int]()
        for f in range(CONTACT_SIZE):
            all_words.append(f)
        # PS, PC, CC, POINT, SS, second records, positive distances, most candidates
        var counts: List[Int] = [0, 0, 0, 0, 0, 0, 0, 0]
        var failed = 0

        # ── 1: the model as it is ───────────────────────────────────────────
        var wp = WarpPairs[DT]()
        failed += _both("leg 1, the model as it is", env, geom_body, wp, q, all_words, counts, ctx)
        print("  the list:", wp.n, "pairs of", ngeom, "geoms")
        if wp.n != EXPECTED_PAIRS:
            raise Error(
                "the list holds " + String(wp.n) + " pairs, the model has "
                + String(EXPECTED_PAIRS) + " collidable ones"
            )
        if counts[K_PS] == 0 or counts[K_PC] == 0 or counts[K_CC] == 0 or counts[K_POINT] == 0:
            raise Error(
                "a kind of pair wrote no record (plane/sphere, plane/capsule,"
                " capsule/capsule, one point): " + String(counts[K_PS]) + " "
                + String(counts[K_PC]) + " " + String(counts[K_CC]) + " "
                + String(counts[K_POINT])
            )
        if counts[5] == 0:
            raise Error("no pair wrote two records")
        if counts[7] <= 32:
            raise Error(
                "no world has more than 32 candidates: the narrow phase's"
                " second round did not run"
            )
        print(
            "  ok: records by kind: plane/sphere", counts[K_PS], " plane/capsule",
            counts[K_PC], " capsule/capsule", counts[K_CC], " one point", counts[K_POINT],
        )

        # ── 2: margins ──────────────────────────────────────────────────────
        var margined = 0
        var caps = 0
        for g in range(ngeom):
            var t = Int(env.mf.geoms.data[g * MODEL_GEOM_SIZE + GEOM_IDX_TYPE])
            var ct = Int(env.mf.geoms.data[g * MODEL_GEOM_SIZE + GEOM_IDX_CONTYPE])
            if ct == 0:
                continue
            if t == GEOM_SPHERE:
                env.mf.geoms.data[g * MODEL_GEOM_SIZE + GEOM_IDX_MARGIN] = 0.06
                margined += 1
            elif t == GEOM_CAPSULE:
                if caps % 4 == 0:
                    env.mf.geoms.data[g * MODEL_GEOM_SIZE + GEOM_IDX_MARGIN] = Scalar[DT](
                        0.01 + 0.002 * Float64(caps // 4)
                    )
                    margined += 1
                caps += 1
        env.mf.geoms.upload_resident(ctx)
        var before_pos = counts[6]
        failed += _both("leg 2, margins on " + String(margined) + " geoms", env, geom_body, wp, q, all_words, counts, ctx)
        if counts[6] == before_pos:
            raise Error("leg 2: no contact at a positive distance: the margins did nothing")
        print("  ok: with margins, records at a positive distance:", counts[6] - before_pos)
        for g in range(ngeom):
            env.mf.geoms.data[g * MODEL_GEOM_SIZE + GEOM_IDX_MARGIN] = 0
        env.mf.geoms.upload_resident(ctx)

        # ── 3: two geoms moved: the head's sphere onto the pelvis's, and a
        #    capsule beside another ─────────────────────────────────────────
        # World 0 stands upright with its joints at the reset pose: there a
        # body's frame is the world's, turned by nothing (checked), so the
        # sphere's new place on its body is a difference of world points.
        var sph = List[Int]()
        for g in range(ngeom):
            var t = Int(env.mf.geoms.data[g * MODEL_GEOM_SIZE + GEOM_IDX_TYPE])
            var ct = Int(env.mf.geoms.data[g * MODEL_GEOM_SIZE + GEOM_IDX_CONTYPE])
            if t == GEOM_SPHERE and ct != 0:
                sph.append(g)
        if len(sph) != 2:
            raise Error("leg 3: the model has " + String(len(sph)) + " colliding spheres, not 2")
        var listed_ss = 0
        for p in range(wp.n):
            if (
                Int(wp.rows.data[(p + 1) * WP_ROW + 2]) == GEOM_SPHERE
                and Int(wp.rows.data[(p + 1) * WP_ROW + 3]) == GEOM_SPHERE
            ):
                listed_ss += 1
        if listed_ss != 1:
            raise Error("leg 3: the list holds " + String(listed_ss) + " sphere/sphere pairs, not 1")
        _set_poses(env, q, ctx)
        env.d.xpos.download(ctx)
        env.d.xquat.download(ctx)
        var b0 = geom_body[sph[0]]
        var b1 = geom_body[sph[1]]
        for b in [b0, b1]:
            for k in range(3):
                if abs(Float64(env.d.xquat.data[b * 4 + k])) > 1e-4:
                    raise Error("leg 3: body " + String(b) + " is turned in world 0")
        var kept_pos = List[Scalar[DT]]()
        for k in range(3):
            var o0 = sph[0] * MODEL_GEOM_SIZE + GEOM_IDX_POS_X + k
            var o1 = sph[1] * MODEL_GEOM_SIZE + GEOM_IDX_POS_X + k
            kept_pos.append(env.mf.geoms.data[o1])
            # sphere 0's world point, in body 1's frame, 3 cm aside
            var target = Float64(env.d.xpos.data[b0 * 3 + k]) + Float64(env.mf.geoms.data[o0])
            env.mf.geoms.data[o1] = Scalar[DT](
                target - Float64(env.d.xpos.data[b1 * 3 + k]) + (0.03 if k == 0 else 0.0)
            )
        # A capsule laid beside another with its axis (the first listed
        # capsule/capsule pair): parallel capsules touch along a segment and
        # write a point at each end of it. Parallel means within 1e-4 rad
        # (`seg_weights`), so the host's float64 placement is enough.
        var cap_a = -1
        var cap_b = -1
        for p in range(wp.n):
            if (
                cap_a < 0
                and Int(wp.rows.data[(p + 1) * WP_ROW + 2]) == GEOM_CAPSULE
                and Int(wp.rows.data[(p + 1) * WP_ROW + 3]) == GEOM_CAPSULE
            ):
                cap_a = Int(wp.rows.data[(p + 1) * WP_ROW + 0])
                cap_b = Int(wp.rows.data[(p + 1) * WP_ROW + 1])
        if cap_a < 0:
            raise Error("leg 3: no capsule/capsule pair is listed")
        var oa = cap_a * MODEL_GEOM_SIZE
        var ob = cap_b * MODEL_GEOM_SIZE
        var ba_ = geom_body[cap_a]
        var bb_ = geom_body[cap_b]
        var qa = _quat(env.d.xquat.data, ba_ * 4)
        var qb = _quat(env.d.xquat.data, bb_ * 4)
        # capsule a in the world: its centre and its quaternion
        var la: List[Float64] = [
            Float64(env.mf.geoms.data[oa + GEOM_IDX_POS_X]),
            Float64(env.mf.geoms.data[oa + GEOM_IDX_POS_X + 1]),
            Float64(env.mf.geoms.data[oa + GEOM_IDX_POS_X + 2]),
        ]
        var ca = _qrot(qa, la)
        var wq = _qmul(qa, _quat(env.mf.geoms.data, oa + GEOM_IDX_QUAT_X))
        var axis = _qrot(wq, [0.0, 0.0, 1.0])
        var across: List[Float64] = [1.0, 0.0, 0.0]
        if abs(axis[0]) > 0.9:
            across = [0.0, 1.0, 0.0]
        var along = across[0] * axis[0] + across[1] * axis[1] + across[2] * axis[2]
        var norm = Float64(0)
        for k in range(3):
            across[k] -= along * axis[k]
            norm += across[k] * across[k]
        var radii = Float64(env.mf.geoms.data[oa + GEOM_IDX_RADIUS]) + Float64(
            env.mf.geoms.data[ob + GEOM_IDX_RADIUS]
        )
        # capsule b's centre, 0.8 (r_a + r_b) across from a's, in b's body
        var to_b: List[Float64] = [0.0, 0.0, 0.0]
        for k in range(3):
            to_b[k] = (
                Float64(env.d.xpos.data[ba_ * 3 + k]) + ca[k]
                + 0.8 * radii * across[k] / sqrt(norm)
                - Float64(env.d.xpos.data[bb_ * 3 + k])
            )
        var qb_inv: List[Float64] = [-qb[0], -qb[1], -qb[2], qb[3]]
        var lb = _qrot(qb_inv, to_b)
        var lqb = _qmul(qb_inv, wq)
        var kept_cap = List[Scalar[DT]]()
        for k in range(7):
            kept_cap.append(env.mf.geoms.data[ob + GEOM_IDX_POS_X + k])
        for k in range(3):
            env.mf.geoms.data[ob + GEOM_IDX_POS_X + k] = Scalar[DT](lb[k])
        for k in range(4):
            env.mf.geoms.data[ob + GEOM_IDX_QUAT_X + k] = Scalar[DT](lqb[k])
        env.mf.geoms.upload_resident(ctx)
        failed += _both("leg 3, two geoms moved", env, geom_body, wp, q, all_words, counts, ctx)
        # The pair kernel's records are still the host's copy. In world 0 the
        # centres are 3 cm apart: the spheres' record is the one on their two
        # bodies at the distance 0.03 - r0 - r1 (other pairs share the bodies).
        var want = 0.03 - Float64(
            env.mf.geoms.data[sph[0] * MODEL_GEOM_SIZE + GEOM_IDX_RADIUS]
        ) - Float64(env.mf.geoms.data[sph[1] * MODEL_GEOM_SIZE + GEOM_IDX_RADIUS])
        var met = 0
        for c in range(Int(env.d.meta.data[META_IDX_NUM_CONTACTS])):
            var ba = Int(env.d.contacts.data[c * CONTACT_SIZE + 0])
            var bb = Int(env.d.contacts.data[c * CONTACT_SIZE + 1])
            if not ((ba == b0 and bb == b1) or (ba == b1 and bb == b0)):
                continue
            if abs(Float64(env.d.contacts.data[c * CONTACT_SIZE + 8]) - want) < 1e-5:
                met += 1
        if met != 1:
            raise Error(
                "leg 3: " + String(met) + " records of world 0 are the two"
                " spheres' (distance " + String(want) + "), not 1"
            )
        print("  ok: the two spheres' record, at the distance", want)
        # and the two capsules', 0.8 (r_a + r_b) apart: two records
        var want_cc = -0.2 * radii
        var ends = 0
        for c in range(Int(env.d.meta.data[META_IDX_NUM_CONTACTS])):
            var ba = Int(env.d.contacts.data[c * CONTACT_SIZE + 0])
            var bb = Int(env.d.contacts.data[c * CONTACT_SIZE + 1])
            if not ((ba == ba_ and bb == bb_) or (ba == bb_ and bb == ba_)):
                continue
            if abs(Float64(env.d.contacts.data[c * CONTACT_SIZE + 8]) - want_cc) < 1e-5:
                ends += 1
        if ends != 2:
            raise Error(
                "leg 3: " + String(ends) + " records of world 0 are the two"
                " parallel capsules' (distance " + String(want_cc) + "), not 2"
            )
        print("  ok: the two parallel capsules' two records, at the distance", want_cc)
        for k in range(3):
            env.mf.geoms.data[sph[1] * MODEL_GEOM_SIZE + GEOM_IDX_POS_X + k] = kept_pos[k]
        for k in range(7):
            env.mf.geoms.data[ob + GEOM_IDX_POS_X + k] = kept_cap[k]
        env.mf.geoms.upload_resident(ctx)

        # ── 4: the list follows the model ───────────────────────────────────
        var n_before = wp.n
        var off = List[Int]()
        var seen = 0
        for g in range(ngeom):
            var t = Int(env.mf.geoms.data[g * MODEL_GEOM_SIZE + GEOM_IDX_TYPE])
            var ct = Int(env.mf.geoms.data[g * MODEL_GEOM_SIZE + GEOM_IDX_CONTYPE])
            if t == GEOM_CAPSULE and ct != 0:
                if seen == 3 or seen == 17:
                    off.append(g)
                seen += 1
        var kept_ct = List[Scalar[DT]]()
        var kept_ca = List[Scalar[DT]]()
        for i in range(len(off)):
            var o = off[i] * MODEL_GEOM_SIZE
            kept_ct.append(env.mf.geoms.data[o + GEOM_IDX_CONTYPE])
            kept_ca.append(env.mf.geoms.data[o + GEOM_IDX_CONAFFINITY])
            env.mf.geoms.data[o + GEOM_IDX_CONTYPE] = 0
            env.mf.geoms.data[o + GEOM_IDX_CONAFFINITY] = 0
        env.mf.geoms.upload_resident(ctx)
        failed += _both("leg 4, two capsules out of collision", env, geom_body, wp, q, all_words, counts, ctx)
        print("  the list:", wp.n, "pairs (", n_before, "before )")
        if wp.n >= n_before:
            raise Error("leg 4: the list did not follow the model's masks")
        for i in range(len(off)):
            var o = off[i] * MODEL_GEOM_SIZE
            env.mf.geoms.data[o + GEOM_IDX_CONTYPE] = kept_ct[i]
            env.mf.geoms.data[o + GEOM_IDX_CONAFFINITY] = kept_ca[i]
        env.mf.geoms.upload_resident(ctx)
        if not wp.ready(env.d.dims, env.mf, ctx) or wp.n != n_before:
            raise Error("leg 4: the list did not come back with the masks")

        # ── 5: the env's own step ───────────────────────────────────────────
        _set_poses(env, q, ctx)
        _clear_stage(env, ctx)
        detect_contacts_auto["gpu", DT, BATCH=NL](env.d, env.mf, Optional(ctx))
        var old = Found(env, ctx)
        for i in range(NL * NV):
            env.d.qvel.data[i] = 0
            env.d.qacc.data[i] = 0
            env.d.qacc_warmstart.data[i] = 0
            env.d.qfrc.data[i] = 0
        env.d.qvel.upload_resident(ctx)
        env.d.qacc.upload_resident(ctx)
        env.d.qacc_warmstart.upload_resident(ctx)
        env.d.qfrc.upload_resident(ctx)
        _poison_contacts(env, ctx)
        var per = env.d.coll_stage.n // NL
        for l in range(NL):
            env.d.coll_stage.data[l * per + WP_STAGE_NCAND] = POISON
        env.d.coll_stage.upload_resident(ctx)
        env.integ_euler.step["gpu"](env.d, env.mf, ctx)
        var stepped = Found(env, ctx)
        var ncand = _ncand(env, ctx)
        for l in range(NL):
            if Float64(ncand[l]) == POISON:
                raise Error(
                    "leg 5: the step did not run the pair kernel (world "
                    + String(l) + " keeps the 777 in its candidate count)"
                )
        if env.integ_euler.wpairs.n != EXPECTED_PAIRS:
            raise Error("leg 5: the integrator's list holds " + String(env.integ_euler.wpairs.n) + " pairs")
        print("  ok: the step ran the pair kernel, from a list of", env.integ_euler.wpairs.n, "pairs")
        # the words detection writes and nothing after it does: bodies,
        # point, normal, distance, margin, condim, tangent, solref, solimp
        var det_words: List[Int] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29]
        failed += _compare(
            "leg 5, one step of the env", geom_body, env.integ_euler.wpairs,
            old, stepped, ncand, det_words, BAR_STEP, counts,
        )

        if failed > 0:
            raise Error(String(failed) + " check(s) failed")
        print("PASS test_warp_pairs_gpu")
