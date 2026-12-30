"""A capsule lying on a flat face gives MuJoCo's two contacts.

    pixi run mojo run -I . tests/physics3d/test_capsule_face_manifold_vs_mujoco.mojo

Since MuJoCo 3.15 (`6224e95f6`) a capsule against a geom with flat faces — a
cylinder's cap, a mesh's polygon — is a single-shot manifold: the capsule's
generator nearest the face is clipped against the face, and the two ends of
what is left are the contacts. Until 3.14 these pairs took the perturbation
loop (up to 5 points, all carrying the first one's depth).

⚠ WHAT IS HELD EXACT AND WHAT IS NOT is at the three assertions at the end:
the face (normal) everywhere, the points to 1e-9 for a capsule over a mesh
face with its axis outside the mesh, and `ccd_tolerance` elsewhere.

120 poses, live against the MuJoCo the environment imports: a capsule over a
cylinder's cap, over a face of a cube mesh and over the hexagonal cap of a
prism mesh, at several yaws, tilts from flat to 11 degrees (the face
tolerance is 5.1), sideways offsets that push one end over the rim, and
depths from 2 mm to 3 cm. At 3 cm the capsule's AXIS is under the face, which
is another code path: the shrunken shapes overlap, EPA runs, and the feature
comes from its face instead of from GJK's simplex.

⚠ WHAT MAKES IT A GATE: the count of poses where MuJoCo gives TWO contacts is
asserted to be large, and so is the count of deep poses. A fixture where every
pose gives one point would pass with the manifold code deleted.

⚠ It follows the runtime: under MuJoCo 3.14 or older it FAILS (5 points a
pose there), which is the point of it.

⚠ AND IT NEEDS MuJoCo 4. 3.15, 3.16 and 3.17 stop on this fixture with an
error of their own, "collisionTask: collision function returned 4 contacts,
expected at most 2 from pairMaxContact", deep poses or not: the capsule
manifold of those three releases cannot be gated against.
"""

from std.math import abs, sqrt, sin, cos
from std.python import Python
from std.testing import assert_true, TestSuite

from noeira.physics3d.fields import Data, Model, DynDims
from noeira.physics3d.parser.runtime_load import (
    dims_from_flat, build_model_runtime, spec_fields_runtime,
)
from noeira.physics3d.parser.full_parser import parse_xml_full
from noeira.physics3d.parser.expander import expand_mjcf
from noeira.physics3d.studio.stepping import StudioIntegPyr
from noeira.physics3d.gpu.constants import (
    META_IDX_NUM_CONTACTS, CONTACT_SIZE,
    CONTACT_IDX_POS_X, CONTACT_IDX_POS_Y, CONTACT_IDX_POS_Z,
    CONTACT_IDX_NX, CONTACT_IDX_NY, CONTACT_IDX_NZ, CONTACT_IDX_DIST,
)

comptime DT = DType.float64
comptime NPOSE = 40  # per kind of face
comptime NKIND = 3
comptime SPACING = 1.0
comptime CAP_R = 0.02  # the capsule's radius
comptime CAP_HL = 0.05  # and half length


def _top(kind: Int) -> Float64:
    """Height of the face the capsule lies on, above the body's origin."""
    if kind == 0:
        return 0.04  # cylinder, half length 0.04
    elif kind == 1:
        return 0.05  # mc_cube.stl, half size 0.05
    return 0.08  # mc_hex.stl, half height 0.08


def _xml() -> String:
    var yaws = [0.0, 0.4, 1.1, 2.0, 2.9]
    var tilts = [0.0, 0.0, 0.005, 0.03, 0.08, 0.2]
    var offs = [0.0, 0.0, 0.03, 0.055]
    var depths = [0.002, 0.012, 0.03]
    var s = String(
        "<mujoco model=\"capsule on a face\">\n"
        "  <compiler angle=\"radian\"/>\n"
        "  <option timestep=\"0.002\"/>\n"
        "  <asset>\n"
        "    <mesh name=\"cube\" file=\"tests/physics3d/assets/mc_cube.stl\"/>\n"
        "    <mesh name=\"hex\" file=\"tests/physics3d/assets/mc_hex.stl\"/>\n"
        "  </asset>\n"
        "  <worldbody>\n"
    )
    var seed = 12345
    for kind in range(NKIND):
        for p in range(NPOSE):
            var g = kind * NPOSE + p
            # a small generator, so that the four choices do not move together
            seed = (seed * 1103515245 + 12345) % 2147483648
            var yaw = yaws[(seed // 65536) % 5]
            seed = (seed * 1103515245 + 12345) % 2147483648
            var tilt = tilts[(seed // 65536) % 6]
            seed = (seed * 1103515245 + 12345) % 2147483648
            var off = offs[(seed // 65536) % 4]
            seed = (seed * 1103515245 + 12345) % 2147483648
            var depth = depths[(seed // 65536) % 3]
            var gx = SPACING * Float64(g)
            # the capsule's axis, and a horizontal direction across it
            var ax = cos(yaw) * cos(tilt)
            var ay = sin(yaw) * cos(tilt)
            var az = sin(tilt)
            var cx = gx - sin(yaw) * off
            var cy = cos(yaw) * off
            var cz = 0.5 + _top(kind) + CAP_R - depth
            s += "    <body pos=\"" + String(gx) + " 0 0.5\"><freejoint/>"
            if kind == 0:
                s += "<geom type=\"cylinder\" size=\"0.06 0.04\"/>"
            elif kind == 1:
                s += "<geom type=\"mesh\" mesh=\"cube\"/>"
            else:
                s += "<geom type=\"mesh\" mesh=\"hex\"/>"
            s += "</body>\n"
            s += (
                "    <body pos=\"" + String(cx) + " " + String(cy) + " "
                + String(cz) + "\"><freejoint/><geom type=\"capsule\" size=\""
                + String(CAP_R) + "\" fromto=\""
                + String(-CAP_HL * ax) + " " + String(-CAP_HL * ay) + " "
                + String(-CAP_HL * az) + " " + String(CAP_HL * ax) + " "
                + String(CAP_HL * ay) + " " + String(CAP_HL * az)
                + "\"/></body>\n"
            )
    s += "  </worldbody>\n</mujoco>\n"
    return s


struct Contacts(Movable):
    var pos: List[Float64]
    var nrm: List[Float64]
    var dist: List[Float64]

    def __init__(out self):
        self.pos = List[Float64]()
        self.nrm = List[Float64]()
        self.dist = List[Float64]()


def _ours(xml: String) raises -> Contacts:
    var fmd = parse_xml_full(expand_mjcf(xml, String(".")), String("."))
    var verts = 64
    var dims = dims_from_flat(fmd, max_contacts=1024, nmesh_verts=verts)
    var m = Model[DT, DynDims](dims)
    var tries = 0
    while True:
        try:
            build_model_runtime[DT](fmd, dims, m)
            break
        except e:
            if "mesh vertex capacity" not in String(e):
                raise e
            tries += 1
            if tries > 12:
                raise e
            verts *= 2
            dims = dims_from_flat(fmd, max_contacts=1024, nmesh_verts=verts)
            m = Model[DT, DynDims](dims)
    var sf = spec_fields_runtime[DT](fmd, dims, m)
    var d = Data[DT, DynDims, 1](dims)
    for i in range(dims.get_nq()):
        d.qpos.data[i] = sf.qpos0.data[i]
    for i in range(dims.get_nv()):
        d.qvel.data[i] = Scalar[DT](0)
        d.qfrc.data[i] = Scalar[DT](0)
    var integ = StudioIntegPyr(dims)
    # one step: the contacts it leaves are detection at the pose it started from
    integ.step["cpu"](d, m)
    var out = Contacts()
    var nc = Int(Float64(d.meta.data[META_IDX_NUM_CONTACTS]))
    for k in range(nc):
        var o = k * CONTACT_SIZE
        out.pos.append(Float64(d.contacts.data[o + CONTACT_IDX_POS_X]))
        out.pos.append(Float64(d.contacts.data[o + CONTACT_IDX_POS_Y]))
        out.pos.append(Float64(d.contacts.data[o + CONTACT_IDX_POS_Z]))
        out.nrm.append(Float64(d.contacts.data[o + CONTACT_IDX_NX]))
        out.nrm.append(Float64(d.contacts.data[o + CONTACT_IDX_NY]))
        out.nrm.append(Float64(d.contacts.data[o + CONTACT_IDX_NZ]))
        out.dist.append(Float64(d.contacts.data[o + CONTACT_IDX_DIST]))
    return out^


def _group(x: Float64) -> Int:
    return Int((x + 0.5 * SPACING) / SPACING)


def test_capsule_on_a_face_matches_mujoco() raises:
    var mujoco = Python.import_module("mujoco")
    var version = String(py=mujoco.__version__)
    if version.startswith("4.0.") or version.startswith("4.1."):
        # Our contacts are MuJoCo 4.2's. The pin moves after the port.
        print("  NOT COMPARED: MuJoCo", version, "has the capsule manifold of before 4.2")
        return
    var builtins = Python.import_module("builtins")
    var os = Python.import_module("os")
    var xml = _xml()
    # MuJoCo resolves the mesh files against the file it loads
    var path = String("build/_capsule_face_manifold.xml")
    _ = os.makedirs("build", exist_ok=True)
    var f = builtins.open(path, "w")
    _ = f.write(
        xml.replace("tests/physics3d/assets/", "../tests/physics3d/assets/")
    )
    _ = f.close()
    var mm = mujoco.MjModel.from_xml_path(path)
    var md = mujoco.MjData(mm)
    _ = mujoco.mj_forward(mm, md)
    var mj = Contacts()
    var mj_n = Int(py=md.ncon)
    for i in range(mj_n):
        var c = md.contact[i]
        for k in range(3):
            mj.pos.append(Float64(py=c.pos[k]))
            mj.nrm.append(Float64(py=c.frame[k]))
        mj.dist.append(Float64(py=c.dist))
    _ = os.remove(path)

    var ours = _ours(xml)
    var n = len(ours.dist)
    var NG = NKIND * NPOSE
    var cnt_mj = List[Int](length=NG, fill=0)
    var cnt_us = List[Int](length=NG, fill=0)
    for i in range(mj_n):
        cnt_mj[_group(mj.pos[3 * i])] += 1
    for i in range(n):
        cnt_us[_group(ours.pos[3 * i])] += 1

    print(
        "=== capsule on a face vs MuJoCo", String(mujoco.__version__),
        ": contacts MuJoCo", mj_n, " ours", n,
    )
    var names = ["cylinder cap", "cube mesh face", "hex mesh cap"]
    var bad_count = 0
    var worst_p = 0.0
    var worst_d = 0.0
    var worst_n = 0.0
    var total_two = 0
    var total_deep_two = 0
    # shallow poses on the two meshes: the exact regime
    var mesh_sp = 0.0
    var mesh_sd = 0.0
    for kind in range(NKIND):
        var two = 0
        var one = 0
        var none = 0
        var differ = 0
        var kp = 0.0
        var kd = 0.0
        var kn = 0.0
        # the same three over the SHALLOW poses alone (the capsule's axis
        # outside the other geom: no contact deeper than its radius)
        var sp = 0.0
        var sd = 0.0
        var sn = 0.0
        var worst_pose = -1
        var worst_shallow = -1
        for p in range(NPOSE):
            var g = kind * NPOSE + p
            if cnt_mj[g] == 2:
                two += 1
            elif cnt_mj[g] == 1:
                one += 1
            elif cnt_mj[g] == 0:
                none += 1
            if cnt_mj[g] != cnt_us[g]:
                differ += 1
                print(
                    "   pose", p, "of", names[kind], ": MuJoCo", cnt_mj[g],
                    " ours", cnt_us[g],
                )
                continue
            var deep_pose = False
            for i in range(mj_n):
                if _group(mj.pos[3 * i]) == g and mj.dist[i] < -CAP_R:
                    deep_pose = True
            # match by nearest position within the group
            var used = List[Bool](length=n, fill=False)
            for i in range(mj_n):
                if _group(mj.pos[3 * i]) != g:
                    continue
                var best = -1
                var bestr = 1e30
                for j in range(n):
                    if used[j] or _group(ours.pos[3 * j]) != g:
                        continue
                    var dx = ours.pos[3 * j] - mj.pos[3 * i]
                    var dy = ours.pos[3 * j + 1] - mj.pos[3 * i + 1]
                    var dz = ours.pos[3 * j + 2] - mj.pos[3 * i + 2]
                    var r = sqrt(dx * dx + dy * dy + dz * dz)
                    if r < bestr:
                        bestr = r
                        best = j
                used[best] = True
                if bestr > kp:
                    kp = bestr
                    worst_pose = p
                var dd = abs(ours.dist[best] - mj.dist[i])
                if dd > kd:
                    kd = dd
                # the two engines name the pair's direction differently; the
                # sign is `test_narrow_phase_pairs`' subject, the line is this one's
                var dot = abs(
                    ours.nrm[3 * best] * mj.nrm[3 * i]
                    + ours.nrm[3 * best + 1] * mj.nrm[3 * i + 1]
                    + ours.nrm[3 * best + 2] * mj.nrm[3 * i + 2]
                )
                if 1.0 - dot > kn:
                    kn = 1.0 - dot
                if not deep_pose:
                    if bestr > sp:
                        sp = bestr
                        worst_shallow = p
                    if dd > sd:
                        sd = dd
                    if 1.0 - dot > sn:
                        sn = 1.0 - dot
                # a contact deeper than the capsule's radius: the axis is inside
                if cnt_mj[g] == 2 and mj.dist[i] < -CAP_R:
                    total_deep_two += 1
        print(
            "  ", names[kind], ": MuJoCo gives 2 on", two, ", 1 on", one,
            ", 0 on", none, "of", NPOSE, " | counts differ on", differ,
            " | worst |d pos|", kp, " |d dist|", kd, " 1-|n.n|", kn,
            " | shallow poses alone:", sp, sd, sn,
        )
        if kind > 0:
            if sp > mesh_sp:
                mesh_sp = sp
            if sd > mesh_sd:
                mesh_sd = sd
        _ = sn
        # the pose behind the worst position, both sides, so that a failure
        # names its contact instead of a number
        if worst_shallow >= 0 and sp > 1e-9 and worst_shallow != worst_pose:
            var gs = kind * NPOSE + worst_shallow
            print("     worst SHALLOW pose", worst_shallow, ":")
            for i in range(mj_n):
                if _group(mj.pos[3 * i]) == gs:
                    print(
                        "       MuJoCo pos", mj.pos[3 * i] - SPACING * Float64(gs),
                        mj.pos[3 * i + 1], mj.pos[3 * i + 2],
                        " n", mj.nrm[3 * i], mj.nrm[3 * i + 1], mj.nrm[3 * i + 2],
                        " dist", mj.dist[i],
                    )
            for j in range(n):
                if _group(ours.pos[3 * j]) == gs:
                    print(
                        "       ours   pos", ours.pos[3 * j] - SPACING * Float64(gs),
                        ours.pos[3 * j + 1], ours.pos[3 * j + 2],
                        " n", ours.nrm[3 * j], ours.nrm[3 * j + 1], ours.nrm[3 * j + 2],
                        " dist", ours.dist[j],
                    )
        if worst_pose >= 0 and kp > 1e-9:
            var g = kind * NPOSE + worst_pose
            print("     worst pose", worst_pose, ":")
            for i in range(mj_n):
                if _group(mj.pos[3 * i]) == g:
                    print(
                        "       MuJoCo pos", mj.pos[3 * i] - SPACING * Float64(g),
                        mj.pos[3 * i + 1], mj.pos[3 * i + 2],
                        " n", mj.nrm[3 * i], mj.nrm[3 * i + 1], mj.nrm[3 * i + 2],
                        " dist", mj.dist[i],
                    )
            for j in range(n):
                if _group(ours.pos[3 * j]) == g:
                    print(
                        "       ours   pos", ours.pos[3 * j] - SPACING * Float64(g),
                        ours.pos[3 * j + 1], ours.pos[3 * j + 2],
                        " n", ours.nrm[3 * j], ours.nrm[3 * j + 1], ours.nrm[3 * j + 2],
                        " dist", ours.dist[j],
                    )
        bad_count += differ
        total_two += two
        if kp > worst_p:
            worst_p = kp
        if kd > worst_d:
            worst_d = kd
        if kn > worst_n:
            worst_n = kn

    # ⚠ NON-VACUITY FIRST
    assert_true(
        total_two >= 30,
        "MuJoCo gives two contacts on only " + String(total_two) + " of "
        + String(NG) + " poses: the fixture no longer exercises the manifold"
        " (or the runtime is older than 3.15, where these pairs give 5)",
    )
    assert_true(
        total_deep_two >= 6,
        "only " + String(total_deep_two) + " contacts of two-point poses are"
        " deeper than the capsule's radius: the EPA branch is not exercised",
    )
    assert_true(
        bad_count == 0,
        "the contact count differs from MuJoCo's on " + String(bad_count)
        + " of " + String(NG) + " poses",
    )
    # ⚠ THREE BOUNDS, BY WHAT THE REFERENCE ITSELF DETERMINES.
    #
    # The normal is the face's: exact everywhere.
    assert_true(
        worst_n < 1e-9,
        "a contact is on another face than MuJoCo's: 1-|n.n| "
        + String(worst_n),
    )
    # A capsule over a MESH face, its axis outside the mesh: two polytopes
    # (a segment and a mesh), exact on both sides. Measured 1e-13.
    assert_true(
        mesh_sp < 1e-9 and mesh_sd < 1e-9,
        "shallow capsule-on-mesh contacts differ from MuJoCo's: |d pos| "
        + String(mesh_sp) + ", |d dist| " + String(mesh_sd),
    )
    # Everything else is determined to `ccd_tolerance` (1e-6) only, and the
    # POSITION less than that: on a cylinder's round rim, and wherever EPA
    # runs (the deep poses, where the capsule is a rounded shape), the
    # witness point slides along a flat face for a change of depth below the
    # tolerance. MuJoCo's own answer on the exactly parallel poses of this
    # fixture moves with the last bit of a quaternion (with `multiccd` off
    # its single point and ours are mirror images at equal depth). Measured:
    # 2.7e-5 / 4.2e-5 / 4.1e-6 in position, 2.5e-8 / 1.7e-7 / 1.7e-9 in
    # distance (cylinder, cube, hexagon).
    assert_true(
        worst_p < 2e-4 and worst_d < 1e-6,
        "matched contacts differ from MuJoCo's beyond ccd_tolerance: |d pos| "
        + String(worst_p) + ", |d dist| " + String(worst_d),
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
