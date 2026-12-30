# +--------------------------------------------------------------------------+ #
# | glTF -> MJCF: what MuJoCo reads back is what the glTF said
# +--------------------------------------------------------------------------+ #
"""Gates `noeira/io/gltf_mjcf.mojo`, with MuJoCo as the third column.

    pixi run python tools/io/make_gltf_fixture.py --out /tmp/gltf_fixture
    pixi run mojo run -I . tests/io/test_gltf_mjcf.mojo /tmp/gltf_fixture

The fixture's `expected.json` says where every vertex of every primitive is.
The importer writes OBJ + PNG + MJCF from the `.glb`; then two readers that
share no code with it read the result:

* `load_obj` (ours), corner by corner;
* **MuJoCo**, which loads the written MJCF: `mesh_vert`, `mesh_texcoord` and
  `mesh_normal` through their per-face index arrays, taken back from the
  mesh's inertial frame to the file's.

Both must land on the expected positions, UVs and normals. That is what pins
the `vt` flip: write `v` unflipped and both readers return `1 - v`.

Two things `expected.json` cannot vouch for are checked on their own:

* **Which way up MuJoCo holds the image.** `tex_data` must start with the
  image's TOP row. With UVs counted from the top (glTF's convention, which
  the texcoord check above establishes), that is what makes the picture land
  the right way up, and it is read from MuJoCo, not assumed.
* **The normals built for a primitive that has none.** They are compared with
  MuJoCo's own `MakeNormal`, on the same triangles written as an OBJ WITHOUT
  `vn`: a sphere patch (everything smooths), a box (every edge is a crease),
  and a seam (one position, two vertices: they must come out equal).
"""

from std.math import abs as math_abs, cos, sin, sqrt
from std.os.path import exists
from std.python import Python, PythonObject
from std.sys import argv

from noeira.io.gltf import load_gltf
from noeira.io.gltf_mjcf import GltfImportOptions, smooth_normals, write_gltf_as_mjcf
from noeira.io.json import JsonDoc, load_json
from noeira.render.obj_loader import load_obj


comptime DEFAULT_REF = "/tmp/gltf_fixture"
comptime GEN = "pixi run python tools/io/make_gltf_fixture.py --out /tmp/gltf_fixture"
comptime TOL: Float64 = 4e-6
comptime NRM_TOL: Float64 = 2e-5
comptime MADE_TOL: Float64 = 2e-4
"""Our built normals accumulate in float64, MuJoCo's in float32."""


struct Tally(Movable):
    var checks: Int
    var fails: Int

    def __init__(out self):
        self.checks = 0
        self.fails = 0

    def ok(mut self, good: Bool, label: String):
        self.checks += 1
        if not good:
            self.fails += 1
            print("  FAIL:", label)


def _f(o: PythonObject) raises -> Float64:
    return Float64(py=o)


def _near(a: Float64, b: Float64, tol: Float64) -> Bool:
    return math_abs(a - b) <= tol * (1.0 + math_abs(b))


def _num(doc: JsonDoc, arr: Int, i: Int) raises -> Float64:
    return doc.number(doc.at(arr, i))


struct MjMesh(Movable):
    """One mesh of an `mjModel`, per face corner, in the FILE's frame."""

    var nface: Int
    var pos: List[Float64]
    var nrm: List[Float64]
    var uv: List[Float64]
    """Empty when MuJoCo holds no texcoord for the mesh."""

    def __init__(out self):
        self.nface = 0
        self.pos = List[Float64]()
        self.nrm = List[Float64]()
        self.uv = List[Float64]()

    def __init__(out self, *, deinit move: Self):
        self.nface = move.nface
        self.pos = move.pos^
        self.nrm = move.nrm^
        self.uv = move.uv^


def _mj_mesh(m: PythonObject, mid: Int) raises -> MjMesh:
    var mujoco = Python.import_module("mujoco")
    var np = Python.import_module("numpy")
    var out = MjMesh()
    out.nface = Int(py=m.mesh_facenum[mid])
    var fadr = Int(py=m.mesh_faceadr[mid])
    var vadr = Int(py=m.mesh_vertadr[mid])
    var mat = np.zeros(9)
    mujoco.mju_quat2Mat(mat, m.mesh_quat[mid])
    var rot = mat.reshape(3, 3)
    var face = m.mesh_face[fadr : fadr + out.nface].reshape(-1)
    var pos = (
        np.matmul(m.mesh_vert[vadr + face].astype(np.float64), rot.T) + m.mesh_pos[mid]
    ).reshape(-1).tolist()
    var nadr = Int(py=m.mesh_normaladr[mid])
    var fnrm = m.mesh_facenormal[fadr : fadr + out.nface].reshape(-1)
    var nrm = np.matmul(
        m.mesh_normal[nadr + fnrm].astype(np.float64), rot.T
    ).reshape(-1).tolist()
    for i in range(out.nface * 9):
        out.pos.append(_f(pos[i]))
        out.nrm.append(_f(nrm[i]))
    var tadr = Int(py=m.mesh_texcoordadr[mid])
    if tadr >= 0:
        var ftex = m.mesh_facetexcoord[fadr : fadr + out.nface].reshape(-1)
        var uv = m.mesh_texcoord[tadr + ftex].reshape(-1).tolist()
        for i in range(out.nface * 6):
            out.uv.append(_f(uv[i]))
    return out^


def _check_fixture(mut t: Tally, ref_dir: String) raises:
    var doc = load_json(ref_dir + "/expected.json")
    var prims = doc.field(doc.root(), "primitives")
    var out_dir = ref_dir + "/mjcf_out"
    var scene = load_gltf(ref_dir + "/fixture.glb")
    var opts = GltfImportOptions()
    var report = write_gltf_as_mjcf(scene, out_dir, "fix", opts, "fixture")
    t.ok(report.meshes == doc.size(prims), "meshes written: " + String(report.meshes))
    t.ok(report.textures == 1, "textures written: " + String(report.textures))
    t.ok(report.normals_built == 3, "primitives whose normals were built: " + String(report.normals_built))

    var mujoco = Python.import_module("mujoco")
    var m = mujoco.MjModel.from_xml_path(report.xml_path)
    t.ok(Int(py=m.nmesh) == doc.size(prims), "MuJoCo: nmesh " + String(Int(py=m.nmesh)))

    for i in range(doc.size(prims)):
        var e = doc.at(prims, i)
        var want_pos = doc.field(e, "positions")
        var want_nrm = doc.field(e, "normals")
        var want_uv = doc.field(e, "uvs")
        var want_idx = doc.field(e, "indices")
        var ntri = doc.size(want_idx) // 3
        var label = "mesh " + String(i) + " (" + doc.string(doc.field(e, "name")) + ")"

        var md = load_obj(out_dir + "/fix_" + String(i) + ".obj")
        var mj = _mj_mesh(m, i)
        t.ok(len(md.vertices) == ntri * 3, label + ": load_obj reads " + String(len(md.vertices) // 3) + " triangles of " + String(ntri))
        t.ok(mj.nface == ntri, label + ": MuJoCo holds " + String(mj.nface) + " triangles of " + String(ntri))
        if len(md.vertices) != ntri * 3 or mj.nface != ntri:
            continue
        t.ok((len(mj.uv) > 0) == (doc.size(want_uv) > 0), label + ": MuJoCo has texcoords exactly when the glTF does")

        var bad_pos = 0
        var bad_uv = 0
        var bad_nrm = 0
        var bad_side = 0
        for c in range(ntri * 3):
            var vi = doc.integer(doc.at(want_idx, c))
            for k in range(3):
                var w = _num(doc, want_pos, vi * 3 + k)
                var ours = Float64(md.vertices[c].px if k == 0 else (md.vertices[c].py if k == 1 else md.vertices[c].pz))
                if not _near(ours, w, TOL) or not _near(mj.pos[c * 3 + k], w, TOL):
                    bad_pos += 1
            if doc.size(want_uv) > 0:
                var wu = _num(doc, want_uv, vi * 2 + 0)
                var wv = _num(doc, want_uv, vi * 2 + 1)
                if not _near(Float64(md.vertices[c].u), wu, TOL) or not _near(Float64(md.vertices[c].v), wv, TOL):
                    bad_uv += 1
                if len(mj.uv) > 0 and (not _near(mj.uv[c * 2 + 0], wu, TOL) or not _near(mj.uv[c * 2 + 1], wv, TOL)):
                    bad_uv += 1
            if doc.size(want_nrm) > 0:
                for k in range(3):
                    var w = _num(doc, want_nrm, vi * 3 + k)
                    var ours = Float64(md.vertices[c].nx if k == 0 else (md.vertices[c].ny if k == 1 else md.vertices[c].nz))
                    if math_abs(ours - w) > NRM_TOL or math_abs(mj.nrm[c * 3 + k] - w) > NRM_TOL:
                        bad_nrm += 1
        # A built normal must at least be on its triangle's side.
        if doc.size(want_nrm) == 0:
            for tri in range(ntri):
                var a = tri * 3
                var ux = Float64(md.vertices[a + 1].px - md.vertices[a].px)
                var uy = Float64(md.vertices[a + 1].py - md.vertices[a].py)
                var uz = Float64(md.vertices[a + 1].pz - md.vertices[a].pz)
                var vx = Float64(md.vertices[a + 2].px - md.vertices[a].px)
                var vy = Float64(md.vertices[a + 2].py - md.vertices[a].py)
                var vz = Float64(md.vertices[a + 2].pz - md.vertices[a].pz)
                var gx = uy * vz - uz * vy
                var gy = uz * vx - ux * vz
                var gz = ux * vy - uy * vx
                for c in range(3):
                    if gx * Float64(md.vertices[a + c].nx) + gy * Float64(md.vertices[a + c].ny) + gz * Float64(md.vertices[a + c].nz) <= 0.0:
                        bad_side += 1
        t.ok(bad_pos == 0, label + ": " + String(bad_pos) + " position components off the expected ones (ours or MuJoCo's)")
        t.ok(bad_uv == 0, label + ": " + String(bad_uv) + " texture coordinates off the expected ones (ours or MuJoCo's)")
        t.ok(bad_nrm == 0, label + ": " + String(bad_nrm) + " normal components off the expected ones (ours or MuJoCo's)")
        t.ok(bad_side == 0, label + ": " + String(bad_side) + " built normals behind their triangle")

    # The material MuJoCo ends up with, and which way up it holds the image.
    var mat0 = Int(py=mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_MATERIAL, "fix_mat0"))
    t.ok(mat0 >= 0, "MuJoCo: material fix_mat0 exists")
    if mat0 >= 0:
        var want = [0.9, 0.8, 0.7, 1.0]
        var rgba_ok = True
        for k in range(4):
            if math_abs(_f(m.mat_rgba[mat0][k]) - want[k]) > 1e-6:
                rgba_ok = False
        t.ok(rgba_ok, "MuJoCo: fix_mat0 rgba is the base colour factor")
        var g0 = Int(py=mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "fix_vis0"))
        t.ok(Int(py=m.geom_matid[g0]) == mat0, "MuJoCo: the first geom wears fix_mat0")
    var mat1 = Int(py=mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_MATERIAL, "fix_mat1"))
    if mat1 >= 0:
        t.ok(math_abs(_f(m.mat_rgba[mat1][3]) - 0.5) < 1e-6, "MuJoCo: a BLEND material keeps its alpha")
    t.ok(Int(py=m.ntex) == 1, "MuJoCo: one texture")
    if Int(py=m.ntex) == 1:
        var pix = doc.field(doc.root(), "image_pixels")
        var wrong = 0
        for k in range(doc.size(pix)):
            if Int(py=m.tex_data[k]) != doc.integer(doc.at(pix, k)):
                wrong += 1
        t.ok(wrong == 0, "MuJoCo: tex_data is the image from its TOP row down (" + String(wrong) + " samples differ)")


def _tex_channel_diff(
    m: PythonObject, tex: Int, ref doc: JsonDoc, key: String, channel: Int, fill: Int,
) raises -> Int:
    """How many samples of one channel of MuJoCo's texture `tex` differ from
    the fixture's pixels `key` (or from `fill` when it is not negative)."""
    var pix = doc.field(doc.root(), key)
    var nch = Int(py=m.tex_nchannel[tex])
    var adr = Int(py=m.tex_adr[tex])
    var n = doc.size(pix) // 3
    var wrong = 0
    for k in range(n):
        var want = fill if fill >= 0 else doc.integer(doc.at(pix, k * 3 + channel))
        if Int(py=m.tex_data[adr + k * nch + channel]) != want:
            wrong += 1
    return wrong


def _check_maps(mut t: Tally, ref_dir: String) raises:
    """The data maps as `<layer>`s, read back from MuJoCo's own model.

    Material 0 reads the image as metallic-roughness only: its ORM texture
    must have red FILLED with 255. Material 1 reads the same image as
    occlusion too: its ORM texture is the image untouched. One normal map."""
    var doc = load_json(ref_dir + "/expected.json")
    var scene = load_gltf(ref_dir + "/fixture_maps.gltf")
    var opts = GltfImportOptions()
    var report = write_gltf_as_mjcf(scene, ref_dir + "/mjcf_maps", "fix", opts, "fixture_maps")
    t.ok(report.textures == 4, "maps: textures written: " + String(report.textures))
    var mujoco = Python.import_module("mujoco")
    var m = mujoco.MjModel.from_xml_path(report.xml_path)
    t.ok(Int(py=m.ntex) == 4, "maps: MuJoCo has four textures")
    if Int(py=m.ntex) != 4:
        return
    var mat0 = Int(py=mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_MATERIAL, "fix_mat0"))
    var mat1 = Int(py=mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_MATERIAL, "fix_mat1"))
    # roles: rgb 1, normal 5, orm 9
    var rgb0 = Int(py=m.mat_texid[mat0][1])
    var orm0 = Int(py=m.mat_texid[mat0][9])
    var nor0 = Int(py=m.mat_texid[mat0][5])
    var rgb1 = Int(py=m.mat_texid[mat1][1])
    var orm1 = Int(py=m.mat_texid[mat1][9])
    var nor1 = Int(py=m.mat_texid[mat1][5])
    t.ok(rgb0 >= 0 and orm0 >= 0 and nor0 >= 0, "maps: material 0 binds rgb, orm and normal")
    t.ok(rgb1 == -1 and orm1 >= 0 and nor1 == -1, "maps: material 1 binds orm alone")
    t.ok(orm0 != orm1, "maps: the two materials do not share an ORM texture")
    if orm0 < 0 or orm1 < 0 or nor0 < 0 or orm0 == orm1:
        return
    t.ok(_tex_channel_diff(m, orm0, doc, "orm_pixels", 0, 255) == 0, "maps: no occlusion texture -> red is 255")
    t.ok(_tex_channel_diff(m, orm0, doc, "orm_pixels", 1, -1) == 0, "maps: filled ORM keeps roughness (green)")
    t.ok(_tex_channel_diff(m, orm0, doc, "orm_pixels", 2, -1) == 0, "maps: filled ORM keeps metallic (blue)")
    t.ok(_tex_channel_diff(m, orm1, doc, "orm_pixels", 0, -1) == 0, "maps: occlusion in the same image -> red kept")
    t.ok(_tex_channel_diff(m, orm1, doc, "orm_pixels", 1, -1) == 0, "maps: untouched ORM keeps green")
    var nwrong = 0
    for c in range(3):
        nwrong += _tex_channel_diff(m, nor0, doc, "nor_pixels", c, -1)
    t.ok(nwrong == 0, "maps: the normal map is the image (" + String(nwrong) + " samples differ)")
    # colour space 1 = linear (mjCOLORSPACE_LINEAR) for the data maps
    t.ok(Int(py=m.tex_colorspace[orm0]) == 1 and Int(py=m.tex_colorspace[nor0]) == 1, "maps: data maps are flagged linear")

    # and left out on request
    var off = GltfImportOptions()
    off.maps = False
    var r2 = write_gltf_as_mjcf(scene, ref_dir + "/mjcf_nomaps", "fix", off, "fixture_maps")
    t.ok(r2.textures == 1, "maps off: one texture")
    var m2 = mujoco.MjModel.from_xml_path(r2.xml_path)
    t.ok(Int(py=m2.mat_texid[0][9]) == -1 and Int(py=m2.mat_texid[0][1]) == 0, "maps off: the colour texture alone")


def _made_normals_case(
    mut t: Tally, name: String, ref positions: List[Float32], ref indices: List[Int],
) raises:
    """`smooth_normals` against MuJoCo's `MakeNormal` on the same triangles."""
    var ours = smooth_normals(positions, indices)
    var text = String("")
    for i in range(len(positions) // 3):
        text += "v " + String(positions[i * 3]) + " " + String(positions[i * 3 + 1]) + " " + String(positions[i * 3 + 2]) + "\n"
    for tri in range(len(indices) // 3):
        text += "f " + String(indices[tri * 3] + 1) + " " + String(indices[tri * 3 + 1] + 1) + " " + String(indices[tri * 3 + 2] + 1) + "\n"
    var path = "/tmp/noeira_made_normals_" + name + ".obj"
    var f = open(path, "w")
    f.write(text)
    f^.close()
    var mujoco = Python.import_module("mujoco")
    var xml = (
        String("<mujoco><asset><mesh name='m' file='") + path
        + "' inertia='shell'/></asset><worldbody><geom type='mesh' mesh='m'/></worldbody></mujoco>"
    )
    var m = mujoco.MjModel.from_xml_string(xml)
    var mj = _mj_mesh(m, 0)
    t.ok(mj.nface == len(indices) // 3, name + ": MuJoCo kept every triangle")
    if mj.nface != len(indices) // 3:
        return
    var worst = 0.0
    for c in range(len(indices)):
        for k in range(3):
            var d = math_abs(Float64(ours[indices[c] * 3 + k]) - mj.nrm[c * 3 + k])
            worst = d if d > worst else worst
    t.ok(worst < MADE_TOL, name + ": a built normal is off MuJoCo's MakeNormal by " + String(worst))
    print("    built normals,", name, "—", len(indices) // 3, "triangles, worst vs MuJoCo", worst)


def _check_made_normals(mut t: Tally) raises:
    # A sphere patch: every vertex shared, everything smooths.
    var sp = List[Float32]()
    var si = List[Int]()
    var rows = 7
    var cols = 9
    for r in range(rows):
        for c in range(cols):
            var th = 0.3 + 1.1 * Float64(r) / Float64(rows - 1)
            var ph = 0.2 + 1.7 * Float64(c) / Float64(cols - 1)
            sp.append(Float32(0.8 * sin(th) * cos(ph)))
            sp.append(Float32(0.5 * sin(th) * sin(ph)))
            sp.append(Float32(0.6 * cos(th)))
    for r in range(rows - 1):
        for c in range(cols - 1):
            var a = r * cols + c
            si.append(a)
            si.append(a + cols)
            si.append(a + 1)
            si.append(a + 1)
            si.append(a + cols)
            si.append(a + cols + 1)
    _made_normals_case(t, "sphere_patch", sp, si)

    # A box on 8 shared corners: every edge is a crease.
    var bp: List[Float32] = [
        -0.3, -0.2, -0.1, 0.3, -0.2, -0.1, 0.3, 0.2, -0.1, -0.3, 0.2, -0.1,
        -0.3, -0.2, 0.1, 0.3, -0.2, 0.1, 0.3, 0.2, 0.1, -0.3, 0.2, 0.1,
    ]
    var bi: List[Int] = [
        0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4,
        1, 2, 6, 1, 6, 5, 2, 3, 7, 2, 7, 6, 3, 0, 4, 3, 4, 7,
    ]
    _made_normals_case(t, "box", bp, bi)

    # A seam: the sphere patch with its middle column of vertices DUPLICATED,
    # as a UV seam does. The two copies of a position must get one normal, and
    # it must be the normal the unsplit patch has there.
    var whole = smooth_normals(sp, si)
    var seam_p = sp.copy()
    var seam_i = si.copy()
    var mid = cols // 2
    var twin = List[Int](length=rows, fill=0)
    for r in range(rows):
        twin[r] = len(seam_p) // 3
        for k in range(3):
            seam_p.append(sp[(r * cols + mid) * 3 + k])
    # Triangles to the right of the middle column use the copies.
    for tri in range(len(seam_i) // 3):
        var right = False
        for k in range(3):
            if seam_i[tri * 3 + k] % cols > mid:
                right = True
        if right:
            for k in range(3):
                var v = seam_i[tri * 3 + k]
                if v % cols == mid:
                    seam_i[tri * 3 + k] = twin[v // cols]
    var split = smooth_normals(seam_p, seam_i)
    var worst = 0.0
    for r in range(rows):
        for k in range(3):
            var a = Float64(split[(r * cols + mid) * 3 + k])
            var b = Float64(split[twin[r] * 3 + k])
            var w = Float64(whole[(r * cols + mid) * 3 + k])
            worst = max(worst, max(math_abs(a - b), math_abs(a - w)))
    t.ok(worst < 1e-6, "seam: the two copies of a position differ, or differ from the unsplit mesh, by " + String(worst))


def main() raises:
    var args = argv()
    var ref_dir = String(DEFAULT_REF) if len(args) < 2 else String(args[1])
    if not exists(ref_dir + "/expected.json"):
        raise Error("no fixture at " + ref_dir + " — generate it with:\n    " + GEN)
    var t = Tally()
    _check_fixture(t, ref_dir)
    _check_maps(t, ref_dir)
    _check_made_normals(t)
    print(t.checks, "checks,", t.fails, "failed")
    if t.fails > 0:
        raise Error("test_gltf_mjcf: " + String(t.fails) + " of " + String(t.checks) + " checks failed")
    print("PASS")
