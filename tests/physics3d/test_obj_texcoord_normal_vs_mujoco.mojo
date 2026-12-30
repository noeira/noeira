"""An OBJ's `vt` and `vn`, corner by corner, against `mjModel`.

`load_obj` used to take the position index of `v/vt/vn` and drop the rest:
every OBJ was drawn with box-projected UVs and flat normals, so a textured
Menagerie part showed its texture smeared across its bounding box. MuJoCo
reads both (`plugin/obj_decoder/obj_decoder.cc`), flips `v`, and keeps a
separate index per corner for each.

For every face `f` and corner `c` this compares our soup vertex `3 f + c` with

    mesh_vert    [vertadr     + mesh_face        [f][c]]   position
    mesh_texcoord[texcoordadr + mesh_facetexcoord[f][c]]   u, v
    mesh_normal  [normaladr   + mesh_facenormal  [f][c]]   normal

MuJoCo stores a mesh in its inertial frame; `mesh_pos` / `mesh_quat` take it
back to the file's. ⚠ THE POSITION COLUMN IS WHAT MAKES THE OTHER TWO MEAN
ANYTHING: it proves face `f`, corner `c` is the same corner on both sides and
that the rotation is applied the right way round, before a normal is compared
through that same rotation.

Fixtures, each for a different way of getting it wrong:

  google_robot/link_shoulder_v.obj  648 triangles whose `v`, `vt`, `vn`
        indices all DIFFER: taking the position index for all three fails.
  tetheria_aero_hand_open/dex_cube.obj  six QUADS: the per-corner fields must
        survive the triangulation (which may pick either diagonal).
  hand-written  negative (relative) indices; `v/vt` with no normal; `v//vn`
        with no texture coordinate.

Run: pixi run mojo run -I . tests/physics3d/test_obj_texcoord_normal_vs_mujoco.mojo
"""

from std.math import abs as math_abs, sqrt
from std.python import Python, PythonObject
from std.testing import assert_true, TestSuite

from noeira.render.obj_loader import load_obj

comptime MENAGERIE = String("references/mujoco_menagerie-main/")
comptime POS_TOL: Float64 = 2e-6
comptime UV_TOL: Float64 = 1e-7
comptime NRM_TOL: Float64 = 2e-5

comptime NEGATIVE_OBJ = String(
    """# a skewed quad and a triangle; every index is relative to the end
v 0 0 0
v 1 0 0
v 1.2 1 0.3
v 0 1 0
vt 0.10 0.20
vt 0.90 0.25
vt 0.85 0.75
vt 0.15 0.80
vn 0 0 1
vn 0.6 0 0.8
f -4/-4/-2 -3/-3/-2 -2/-2/-1 -1/-1/-1
v 0 0 1
v 1 0 1
v 0 1 1.5
vt 0.5 0.5
vn 0 -0.6 0.8
f -3/-1/-1 -2/-5/-1 -1/-4/-1
"""
)

comptime UV_ONLY_OBJ = String(
    """v 0 0 0
v 1 0 0
v 0 1 0
v 0 0 1
vt 0.0 0.0
vt 1.0 0.0
vt 0.0 1.0
vt 0.3 0.7
f 1/1 3/3 2/2
f 1/1 2/2 4/4
f 2/2 3/3 4/4
f 3/3 1/1 4/4
"""
)

comptime NORMAL_ONLY_OBJ = String(
    """v 0 0 0
v 1 0 0
v 0 1 0
v 0 0 1
vn 0 0 -1
vn 0 -1 0
vn 0.57735 0.57735 0.57735
vn -1 0 0
f 1//1 3//1 2//1
f 1//2 2//2 4//2
f 2//3 3//3 4//3
f 3//4 1//4 4//4
"""
)


def _f(o: PythonObject) raises -> Float64:
    return Float64(py=o)


def _write(path: String, text: String) raises:
    var f = open(path, "w")
    f.write(text)
    f^.close()


def _compare(
    path: String, check_uv: Bool, check_normal: Bool,
) raises -> Tuple[Int, Int]:
    """Returns (triangles compared, corners whose three indices differ)."""
    var mujoco = Python.import_module("mujoco")
    var np = Python.import_module("numpy")
    var os = Python.import_module("os")
    var abs_path = String(py=os.path.abspath(path))
    var xml = (
        String("<mujoco><asset><mesh name='m' file='") + abs_path
        + "'/></asset><worldbody><geom type='mesh' mesh='m'/></worldbody></mujoco>"
    )
    var m = mujoco.MjModel.from_xml_string(xml)
    var nface = Int(py=m.mesh_facenum[0])
    var fadr = Int(py=m.mesh_faceadr[0])
    var vadr = Int(py=m.mesh_vertadr[0])

    # The file's frame: v_file = R(mesh_quat) v + mesh_pos.
    var mat = np.zeros(9)
    mujoco.mju_quat2Mat(mat, m.mesh_quat[0])
    var rot = mat.reshape(3, 3)
    var face = m.mesh_face[fadr : fadr + nface].reshape(-1)
    var pos = (
        np.matmul(m.mesh_vert[vadr + face].astype(np.float64), rot.T) + m.mesh_pos[0]
    ).reshape(-1).tolist()

    var md = load_obj(path)
    assert_true(
        len(md.vertices) == nface * 3,
        path + ": " + String(len(md.vertices) // 3) + " triangles, MuJoCo has "
        + String(nface),
    )

    var worst_pos = 0.0
    for i in range(nface * 3):
        var d = math_abs(Float64(md.vertices[i].px) - _f(pos[i * 3 + 0]))
        d = max(d, math_abs(Float64(md.vertices[i].py) - _f(pos[i * 3 + 1])))
        d = max(d, math_abs(Float64(md.vertices[i].pz) - _f(pos[i * 3 + 2])))
        worst_pos = max(worst_pos, d)
    assert_true(
        worst_pos < POS_TOL,
        path + ": a corner is off MuJoCo's by " + String(worst_pos)
        + " — the faces are not in the same order, so nothing below would mean anything",
    )

    var distinct = 0
    var worst_uv = 0.0
    if check_uv:
        var tadr = Int(py=m.mesh_texcoordadr[0])
        assert_true(tadr >= 0, path + ": MuJoCo holds no texcoord for it")
        var ftex = m.mesh_facetexcoord[fadr : fadr + nface].reshape(-1)
        var uv = m.mesh_texcoord[tadr + ftex].reshape(-1).tolist()
        var face_list = face.tolist()
        var ftex_list = ftex.tolist()
        for i in range(nface * 3):
            worst_uv = max(worst_uv, math_abs(Float64(md.vertices[i].u) - _f(uv[i * 2 + 0])))
            worst_uv = max(worst_uv, math_abs(Float64(md.vertices[i].v) - _f(uv[i * 2 + 1])))
            if Int(py=face_list[i]) != Int(py=ftex_list[i]):
                distinct += 1
        assert_true(
            worst_uv < UV_TOL,
            path + ": a texture coordinate is off MuJoCo's by " + String(worst_uv),
        )

    var worst_n = 0.0
    if check_normal:
        var nadr = Int(py=m.mesh_normaladr[0])
        var fnrm = m.mesh_facenormal[fadr : fadr + nface].reshape(-1)
        var nrm = np.matmul(
            m.mesh_normal[nadr + fnrm].astype(np.float64), rot.T
        ).reshape(-1).tolist()
        for i in range(nface * 3):
            var ax = Float64(md.vertices[i].nx)
            var ay = Float64(md.vertices[i].ny)
            var az = Float64(md.vertices[i].nz)
            var al = sqrt(ax * ax + ay * ay + az * az)
            var bx = _f(nrm[i * 3 + 0])
            var by = _f(nrm[i * 3 + 1])
            var bz = _f(nrm[i * 3 + 2])
            var bl = sqrt(bx * bx + by * by + bz * bz)
            assert_true(al > 0.0 and bl > 0.0, path + ": a zero normal")
            worst_n = max(worst_n, math_abs(ax / al - bx / bl))
            worst_n = max(worst_n, math_abs(ay / al - by / bl))
            worst_n = max(worst_n, math_abs(az / al - bz / bl))
        assert_true(
            worst_n < NRM_TOL,
            path + ": a normal is off MuJoCo's by " + String(worst_n),
        )

    print(
        "   ", path, "—", nface, "triangles; worst position", worst_pos,
        "uv", worst_uv, "normal", worst_n, "| corners with their own vt index:", distinct,
    )
    return (nface, distinct)


def test_separate_indices_per_corner() raises:
    var r = _compare(MENAGERIE + "google_robot/assets/link_shoulder_v.obj", True, True)
    # ⚠ NON-VACUITY: a file written `7/7/7` passes with the position index
    # used three times. This one must not be that file.
    assert_true(
        r[1] > 100,
        "the fixture no longer has corners whose vt index differs from its v index",
    )


def test_fields_survive_the_quad_split() raises:
    var r = _compare(MENAGERIE + "tetheria_aero_hand_open/assets/dex_cube.obj", True, True)
    assert_true(r[0] == 12, "dex_cube is six quads: twelve triangles")


def test_relative_indices() raises:
    var path = String("/tmp/noeira_obj_negative.obj")
    _write(path, NEGATIVE_OBJ)
    var r = _compare(path, True, True)
    assert_true(r[0] == 3, "a quad and a triangle: three triangles")
    assert_true(r[1] > 0, "the last face indexes vt out of step with v")


def test_texcoord_without_normal() raises:
    """`v/vt`: the UVs are the file's. The normals are NOT compared: MuJoCo
    builds smooth ones for a mesh without `vn`, we keep the face normal."""
    var path = String("/tmp/noeira_obj_uv_only.obj")
    _write(path, UV_ONLY_OBJ)
    _ = _compare(path, True, False)
    var md = load_obj(path)
    # First triangle 1 3 2 lies in z = 0 and is wound to face -z.
    assert_true(
        md.vertices[0].nz < -0.99,
        "a corner without vn must keep its triangle's face normal",
    )


def test_normal_without_texcoord() raises:
    """`v//vn`: the normals are the file's, and with no `vt` anywhere the UVs
    stay the box projection (in [0, 1], not all zero)."""
    var path = String("/tmp/noeira_obj_normal_only.obj")
    _write(path, NORMAL_ONLY_OBJ)
    _ = _compare(path, False, True)
    var md = load_obj(path)
    var some_uv = False
    for i in range(len(md.vertices)):
        if md.vertices[i].u > 0.5 or md.vertices[i].v > 0.5:
            some_uv = True
    assert_true(some_uv, "a file with no vt keeps the box-projected UVs")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
