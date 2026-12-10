# +--------------------------------------------------------------------------+ #
# | The glTF reader, against a scene whose answer numpy computed
# +--------------------------------------------------------------------------+ #
"""Gates `noeira/io/gltf.mojo` on `tools/io/make_gltf_fixture.py`.

    pixi run python tools/io/make_gltf_fixture.py --out /tmp/gltf_fixture
    pixi run mojo run -I . tests/io/test_gltf.mojo /tmp/gltf_fixture

The generator packs one scene three ways (`.glb`; `.gltf` with side files;
`.gltf` with data: URIs) and writes, from the same arrays, what each
primitive's vertices are in the scene frame. This test reads all three and
compares.

⚠ THE EXPECTATION AND THE READER WERE WRITTEN BY THE SAME HAND, so two checks
here do not go through `expected.json` at all:

* **winding against normals**: for the primitives that carry normals, every
  triangle's geometric normal must point the way its vertices' normals do.
  That holds or fails on the reader's own output, whatever was expected, and
  it is the check a mirrored node breaks.
* **the image** is decoded and compared pixel by pixel with the eight colours
  the generator painted.

The third column, MuJoCo reading what the importer writes from this same
fixture, is `tests/io/test_gltf_mjcf.mojo`.
"""

from std.os.path import exists
from std.sys import argv

from noeira.io.gltf import GltfScene, load_gltf
from noeira.io.json import JsonDoc, load_json
from noeira.io.png import decode_png, to_rgba


comptime DEFAULT_REF = "/tmp/gltf_fixture"
comptime GEN = "pixi run python tools/io/make_gltf_fixture.py --out /tmp/gltf_fixture"
comptime TOL: Float64 = 2e-6
"""Float32 round-off of a three-matrix product on coordinates of a few units."""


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


def _near(a: Float64, b: Float64) -> Bool:
    var d = a - b
    if d < 0.0:
        d = -d
    var scale = b if b > 0.0 else -b
    return d <= TOL * (1.0 + scale)


def _compare_floats(
    mut t: Tally, ref got: List[Float32], doc: JsonDoc, want: Int, label: String,
):
    """`got` against the JSON array `want`: same length, every value near."""
    t.ok(len(got) == doc.size(want), label + ": " + String(len(got)) + " values, expected " + String(doc.size(want)))
    if len(got) != doc.size(want):
        return
    var worst = 0.0
    var bad = 0
    for i in range(len(got)):
        var w: Float64
        try:
            w = doc.number(doc.at(want, i))
        except:
            bad += 1
            continue
        var g = Float64(got[i])
        if not _near(g, w):
            bad += 1
        var d = g - w
        if d < 0.0:
            d = -d
        if d > worst:
            worst = d
    t.ok(bad == 0, label + ": " + String(bad) + " of " + String(len(got)) + " values differ, worst by " + String(worst))


def _check_scene(mut t: Tally, ref scene: GltfScene, doc: JsonDoc, which: String) raises:
    var root = doc.root()
    var prims = doc.field(root, "primitives")
    t.ok(
        len(scene.primitives) == doc.size(prims),
        which + ": " + String(len(scene.primitives)) + " primitives, expected " + String(doc.size(prims)),
    )
    if len(scene.primitives) != doc.size(prims):
        return
    for i in range(len(scene.primitives)):
        ref p = scene.primitives[i]
        var e = doc.at(prims, i)
        var label = which + " primitive " + String(i) + " (" + p.name + ")"
        t.ok(p.name == doc.string(doc.field(e, "name")), label + ": name, expected " + doc.string(doc.field(e, "name")))
        t.ok(p.material == doc.integer(doc.field(e, "material")), label + ": material " + String(p.material))
        _compare_floats(t, p.positions, doc, doc.field(e, "positions"), label + " positions")
        _compare_floats(t, p.normals, doc, doc.field(e, "normals"), label + " normals")
        _compare_floats(t, p.uvs, doc, doc.field(e, "uvs"), label + " uvs")
        var want_idx = doc.field(e, "indices")
        var same = len(p.indices) == doc.size(want_idx)
        if same:
            for k in range(len(p.indices)):
                if p.indices[k] != doc.integer(doc.at(want_idx, k)):
                    same = False
        t.ok(same, label + ": the triangle list")

        # Winding against normals, on the reader's output alone.
        if len(p.normals) > 0:
            var against = 0
            for tri in range(p.ntri()):
                var a = p.indices[tri * 3 + 0]
                var b = p.indices[tri * 3 + 1]
                var c = p.indices[tri * 3 + 2]
                var ux = Float64(p.positions[b * 3 + 0] - p.positions[a * 3 + 0])
                var uy = Float64(p.positions[b * 3 + 1] - p.positions[a * 3 + 1])
                var uz = Float64(p.positions[b * 3 + 2] - p.positions[a * 3 + 2])
                var vx = Float64(p.positions[c * 3 + 0] - p.positions[a * 3 + 0])
                var vy = Float64(p.positions[c * 3 + 1] - p.positions[a * 3 + 1])
                var vz = Float64(p.positions[c * 3 + 2] - p.positions[a * 3 + 2])
                var gx = uy * vz - uz * vy
                var gy = uz * vx - ux * vz
                var gz = ux * vy - uy * vx
                for corner in [a, b, c]:
                    var d = (
                        gx * Float64(p.normals[corner * 3 + 0])
                        + gy * Float64(p.normals[corner * 3 + 1])
                        + gz * Float64(p.normals[corner * 3 + 2])
                    )
                    if d <= 0.0:
                        against += 1
            t.ok(against == 0, label + ": " + String(against) + " corners whose normal opposes their triangle")
            var not_unit = 0
            for v in range(p.nvert()):
                var l2 = 0.0
                for c in range(3):
                    l2 += Float64(p.normals[v * 3 + c]) * Float64(p.normals[v * 3 + c])
                if l2 < 0.9999 or l2 > 1.0001:
                    not_unit += 1
            t.ok(not_unit == 0, label + ": " + String(not_unit) + " normals that are not unit")

    var mats = doc.field(root, "materials")
    t.ok(len(scene.materials) == doc.size(mats), which + ": material count")
    if len(scene.materials) == doc.size(mats):
        for i in range(len(scene.materials)):
            ref m = scene.materials[i]
            var e = doc.at(mats, i)
            var label = which + " material " + String(i)
            var base = doc.field(e, "base")
            var em = doc.field(e, "emissive")
            t.ok(m.name == doc.string(doc.field(e, "name")), label + ": name")
            t.ok(
                _near(m.base_r, doc.number(doc.at(base, 0))) and _near(m.base_g, doc.number(doc.at(base, 1)))
                and _near(m.base_b, doc.number(doc.at(base, 2))) and _near(m.base_a, doc.number(doc.at(base, 3))),
                label + ": base colour",
            )
            t.ok(_near(m.metallic, doc.number(doc.field(e, "metallic"))), label + ": metallic " + String(m.metallic))
            t.ok(_near(m.roughness, doc.number(doc.field(e, "roughness"))), label + ": roughness " + String(m.roughness))
            t.ok(
                _near(m.emissive_r, doc.number(doc.at(em, 0))) and _near(m.emissive_g, doc.number(doc.at(em, 1)))
                and _near(m.emissive_b, doc.number(doc.at(em, 2))),
                label + ": emissive",
            )
            t.ok(m.base_color_image == doc.integer(doc.field(e, "base_color_image")), label + ": base colour image " + String(m.base_color_image))
            t.ok(m.double_sided == doc.boolean(doc.field(e, "double_sided")), label + ": double sided")
            t.ok(m.alpha_mode == doc.string(doc.field(e, "alpha_mode")), label + ": alpha mode " + m.alpha_mode)

    t.ok(len(scene.images) == 1, which + ": one image")
    if len(scene.images) == 1:
        ref im = scene.images[0]
        t.ok(im.mime == "image/png", which + ": image mime '" + im.mime + "'")
        t.ok(len(im.data) == doc.integer(doc.field(root, "image_bytes")), which + ": image byte count " + String(len(im.data)))
        var png = decode_png(im.data)
        var size = doc.field(root, "image_size")
        t.ok(png.width == doc.integer(doc.at(size, 0)) and png.height == doc.integer(doc.at(size, 1)), which + ": image size")
        var rgba = to_rgba(png)
        var pix = doc.field(root, "image_pixels")
        var wrong = 0
        for k in range(doc.size(pix) // 3):
            for c in range(3):
                if Int(rgba[k * 4 + c]) != doc.integer(doc.at(pix, k * 3 + c)):
                    wrong += 1
        t.ok(wrong == 0, which + ": " + String(wrong) + " image samples differ")

    var said_points = False
    for i in range(len(scene.notes)):
        if scene.notes[i].find("points or lines") >= 0:
            said_points = True
    t.ok(said_points, which + ": the POINTS primitive is named in the notes")


def _must_refuse(mut t: Tally, path: String, needle: String):
    var message: String
    try:
        var s = load_gltf(path)
        message = "read " + String(len(s.primitives)) + " primitives"
    except e:
        message = String(e)
        t.ok(message.find(needle) >= 0, path + ": refused, but not for '" + needle + "': " + message)
        return
    t.ok(False, path + ": must be refused ('" + needle + "'), and it " + message)


def main() raises:
    var args = argv()
    var ref_dir = String(DEFAULT_REF) if len(args) < 2 else String(args[1])
    if not exists(ref_dir + "/expected.json"):
        raise Error("no fixture at " + ref_dir + " — generate it with:\n    " + GEN)
    var doc = load_json(ref_dir + "/expected.json")
    var t = Tally()

    for name in ["fixture.glb", "fixture.gltf", "fixture_inline.gltf"]:
        var before = t.fails
        var scene = load_gltf(ref_dir + "/" + name)
        _check_scene(t, scene, doc, String(name))
        print(name, "—", len(scene.primitives), "primitives,", "OK" if t.fails == before else "FAILED")

    # +Y up kept: the same vertices, turned back.
    var yup = load_gltf(ref_dir + "/fixture.glb", z_up=False)
    var zup = load_gltf(ref_dir + "/fixture.glb")
    var turned = 0
    for i in range(len(yup.primitives)):
        ref a = yup.primitives[i]
        ref b = zup.primitives[i]
        for v in range(a.nvert()):
            if not (
                _near(Float64(a.positions[v * 3 + 0]), Float64(b.positions[v * 3 + 0]))
                and _near(Float64(a.positions[v * 3 + 1]), Float64(b.positions[v * 3 + 2]))
                and _near(Float64(a.positions[v * 3 + 2]), -Float64(b.positions[v * 3 + 1]))
            ):
                turned += 1
    t.ok(turned == 0, "z_up=False: " + String(turned) + " vertices are not the +Z-up ones turned back")

    _must_refuse(t, ref_dir + "/refuse_sparse.gltf", "sparse")
    _must_refuse(t, ref_dir + "/refuse_draco.gltf", "KHR_draco_mesh_compression")
    _must_refuse(t, ref_dir + "/refuse_overrun.gltf", "-byte buffer")

    print(t.checks, "checks,", t.fails, "failed")
    if t.fails > 0:
        raise Error("test_gltf: " + String(t.fails) + " of " + String(t.checks) + " checks failed")
    print("PASS")
