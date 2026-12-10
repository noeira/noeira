# +--------------------------------------------------------------------------+ #
# | glTF -> MJCF + OBJ + PNG
# +--------------------------------------------------------------------------+ #
"""Write a glTF scene as files MuJoCo reads: one MJCF, OBJ meshes, PNG textures.

    var scene = load_gltf("desk.glb")
    var opts = GltfImportOptions()
    var report = write_gltf_as_mjcf(scene, "assets/desk", "desk", opts)

    assets/desk/desk.xml          <asset> + one body of visual geoms
    assets/desk/desk_0.obj ...    one per glTF primitive: v, vt, vn, f
    assets/desk/desk_tex0.png ... the base colour images

Why files and not a runtime format: MuJoCo has no glTF reader, and a scene
that stays plain MJCF keeps MuJoCo (the classic renderer on 3.12, Filament on
4) as the reference picture for ours. What is written is the subset both
renderers draw.

## The decisions in here

* **One mesh per glTF primitive.** An MJCF geom has one material; a glTF mesh
  has one per primitive.
* **`vt` is written `(u, 1 - v)`.** glTF counts v from the top of the image,
  OBJ from the bottom, and both `obj_decoder.cc` and `load_obj` flip it back.
* **Normals are always written.** When the glTF has none, they are built the
  way `mjCMesh::MakeNormal` builds them (area-weighted over the faces around
  a POSITION, then the faces more than about 37 degrees off removed), on
  positions welded by value so a UV seam does not become a shading seam.
  Writing them, rather than leaving each reader to make its own, is what
  keeps the two renderers on the same normals.
* **Visual only.** The geoms are `contype="0" conaffinity="0" group="2"`,
  and the meshes `inertia="shell"`: a furniture mesh is rarely a closed
  volume, and MuJoCo refuses a mesh whose volume it cannot integrate.
  Collision geometry is the scene author's, in primitives, as elsewhere here.
* **`rgba` is the base colour factor; `specular` and `shininess` are DERIVED
  from roughness** (`0.5 (1 - r)` and `1 - r`), since the classic material has
  no roughness. `metallic` and `roughness` are written too: MuJoCo's classic
  renderer ignores them and its Filament one reads them.
* **A JPEG is re-encoded as PNG through `ffmpeg`**, and so is a PNG our own
  decoder cannot read. MuJoCo and `load_png` both read PNG only.

* **The metallic-roughness and normal maps are `<layer>`s**: `role="orm"`
  and `role="normal"`, flagged linear, with the colour texture as
  `role="rgb"` beside them (MuJoCo refuses `texture=` on a material that has
  layers). `orm` reads occlusion from the red channel, which glTF promises
  only when the occlusion texture is the same image; otherwise red is filled
  with 1.

Not written: the emissive map, a separate occlusion map, alpha masks, and
anything `GltfScene.notes` already lists.
"""

from std.math import sqrt
from std.os import makedirs
from std.os.path import exists

from .fileio import remove_file, write_file_atomic, write_text_atomic
from .gltf import GltfPrimitive, GltfScene
from .png import decode_png, load_png_file, save_png, to_rgba
from .proc import quote_arg, run_system


comptime COLORSPACE_AUTO: Int = 0
comptime COLORSPACE_LINEAR: Int = 1
comptime COLORSPACE_SRGB: Int = 2

comptime ORIGIN_AS_IS: Int = 0
comptime ORIGIN_BASE: Int = 1
"""The middle of the bounding box in x and y, its lowest point in z."""

comptime _CREASE_DOT: Float64 = 0.8
"""`mjCMesh::MakeNormal`'s threshold: a face is dropped from a vertex normal
when its own normal is further than acos(0.8) from it."""


struct GltfImportOptions(Copyable, Movable):
    var scale: Float64
    var origin: Int
    var colorspace: Int
    """What `<texture colorspace=>` says of the base colour images.

    glTF's are sRGB by definition, and `linear` is still the default: told
    `sRGB`, MuJoCo's classic renderer (and ours, which copies it) linearizes
    the texels and then writes to a framebuffer that is not sRGB, so the
    image comes out darker than authored. `linear` passes the bytes through
    and draws it as authored. A physically based renderer wants `sRGB`."""
    var group: Int
    var maps: Bool
    """Write the metallic-roughness and normal maps as `<layer>`s (default).
    The classic renderer ignores them; a physically based one reads them."""

    def __init__(out self):
        self.scale = 1.0
        self.origin = ORIGIN_AS_IS
        self.colorspace = COLORSPACE_LINEAR
        self.group = 2
        self.maps = True


struct GltfImportReport(Movable):
    var xml_path: String
    var files: List[String]
    var meshes: Int
    var triangles: Int
    var vertices: Int
    var textures: Int
    var normals_built: Int
    """Primitives whose normals were made here, the glTF having none."""
    var min_x: Float64
    var min_y: Float64
    var min_z: Float64
    var max_x: Float64
    var max_y: Float64
    var max_z: Float64

    def __init__(out self):
        self.xml_path = String("")
        self.files = List[String]()
        self.meshes = 0
        self.triangles = 0
        self.vertices = 0
        self.textures = 0
        self.normals_built = 0
        self.min_x = 0.0
        self.min_y = 0.0
        self.min_z = 0.0
        self.max_x = 0.0
        self.max_y = 0.0
        self.max_z = 0.0

    def __init__(out self, *, deinit move: Self):
        self.xml_path = move.xml_path^
        self.files = move.files^
        self.meshes = move.meshes
        self.triangles = move.triangles
        self.vertices = move.vertices
        self.textures = move.textures
        self.normals_built = move.normals_built
        self.min_x = move.min_x
        self.min_y = move.min_y
        self.min_z = move.min_z
        self.max_x = move.max_x
        self.max_y = move.max_y
        self.max_z = move.max_z


# ═══════════════════════════════════════════════════════════════════════════
# Normals, when the asset has none
# ═══════════════════════════════════════════════════════════════════════════


def _weld(ref positions: List[Float32]) -> List[Int]:
    """For each vertex, the id of the first vertex at exactly its position."""
    var nvert = len(positions) // 3
    var weld = List[Int](length=nvert, fill=0)
    var seen = Dict[Int, Int]()
    for i in range(nvert):
        var x = positions[i * 3 + 0]
        var y = positions[i * 3 + 1]
        var z = positions[i * 3 + 2]
        # -0.0 and 0.0 are one place.
        var key = (
            Int(Float64(x) * 1048576.0) * 73856093
            ^ Int(Float64(y) * 1048576.0) * 19349663
            ^ Int(Float64(z) * 1048576.0) * 83492791
        )
        var found = -1
        # A hash that lands on another position's slot moves on by a fixed
        # step until it finds its own position or an empty slot.
        while True:
            var hit = seen.get(key)
            if not hit:
                break
            var j = hit.value()
            if positions[j * 3 + 0] == x and positions[j * 3 + 1] == y and positions[j * 3 + 2] == z:
                found = j
                break
            key += 0x9E3779B1
        if found < 0:
            seen[key] = i
            found = i
        weld[i] = found
    return weld^


def smooth_normals(ref positions: List[Float32], ref indices: List[Int]) -> List[Float32]:
    """`mjCMesh::MakeNormal` over welded positions; three per vertex, unit."""
    var nvert = len(positions) // 3
    var ntri = len(indices) // 3
    var weld = _weld(positions)
    var acc = List[Float64](length=nvert * 3, fill=0.0)
    var face = List[Float64](length=ntri * 4, fill=0.0)
    for t in range(ntri):
        var a = indices[t * 3 + 0]
        var b = indices[t * 3 + 1]
        var c = indices[t * 3 + 2]
        var ux = Float64(positions[b * 3 + 0]) - Float64(positions[a * 3 + 0])
        var uy = Float64(positions[b * 3 + 1]) - Float64(positions[a * 3 + 1])
        var uz = Float64(positions[b * 3 + 2]) - Float64(positions[a * 3 + 2])
        var vx = Float64(positions[c * 3 + 0]) - Float64(positions[a * 3 + 0])
        var vy = Float64(positions[c * 3 + 1]) - Float64(positions[a * 3 + 1])
        var vz = Float64(positions[c * 3 + 2]) - Float64(positions[a * 3 + 2])
        var nx = uy * vz - uz * vy
        var ny = uz * vx - ux * vz
        var nz = ux * vy - uy * vx
        var area = sqrt(nx * nx + ny * ny + nz * nz)
        if area > 0.0:
            nx /= area
            ny /= area
            nz /= area
        face[t * 4 + 0] = nx
        face[t * 4 + 1] = ny
        face[t * 4 + 2] = nz
        face[t * 4 + 3] = area
        for corner in [a, b, c]:
            var w = weld[corner]
            acc[w * 3 + 0] += nx * area
            acc[w * 3 + 1] += ny * area
            acc[w * 3 + 2] += nz * area
    # Faces at a large angle to the average are taken back out: a box keeps
    # its edges.
    var remove = List[Float64](length=nvert * 3, fill=0.0)
    for t in range(ntri):
        var nx = face[t * 4 + 0]
        var ny = face[t * 4 + 1]
        var nz = face[t * 4 + 2]
        var area = face[t * 4 + 3]
        for k in range(3):
            var w = weld[indices[t * 3 + k]]
            var ax = acc[w * 3 + 0]
            var ay = acc[w * 3 + 1]
            var az = acc[w * 3 + 2]
            var al = sqrt(ax * ax + ay * ay + az * az)
            if al > 0.0 and (nx * ax + ny * ay + nz * az) / al < _CREASE_DOT:
                remove[w * 3 + 0] += nx * area
                remove[w * 3 + 1] += ny * area
                remove[w * 3 + 2] += nz * area
    var out = List[Float32](capacity=nvert * 3)
    for i in range(nvert):
        var w = weld[i]
        var x = acc[w * 3 + 0] - remove[w * 3 + 0]
        var y = acc[w * 3 + 1] - remove[w * 3 + 1]
        var z = acc[w * 3 + 2] - remove[w * 3 + 2]
        var l = sqrt(x * x + y * y + z * z)
        if l > 1e-15:
            out.append(Float32(x / l))
            out.append(Float32(y / l))
            out.append(Float32(z / l))
        else:
            out.append(Float32(0))
            out.append(Float32(0))
            out.append(Float32(1))
    return out^


# ═══════════════════════════════════════════════════════════════════════════
# Text
# ═══════════════════════════════════════════════════════════════════════════


def _put(mut buf: List[UInt8], text: String):
    var b = text.as_bytes()
    for i in range(text.byte_length()):
        buf.append(b[i])


def _num(v: Float64) -> String:
    """A float for an XML attribute: short, and never `-0.0`."""
    var f = Float32(v)
    if f == Float32(0):
        return String("0")
    return String(f)


def _safe_name(name: String) -> String:
    """Letters, digits and `_`: a name that is a file stem and an MJCF name."""
    var b = name.as_bytes()
    var out = List[UInt8]()
    for i in range(name.byte_length()):
        var c = Int(b[i])
        var keep = (c >= 0x30 and c <= 0x39) or (c >= 0x41 and c <= 0x5A) or (c >= 0x61 and c <= 0x7A) or c == 0x5F
        out.append(UInt8(c) if keep else UInt8(0x5F))
    if len(out) == 0:
        return String("asset")
    return String(unsafe_from_utf8=out)


def _obj_bytes(
    ref p: GltfPrimitive, ref normals: List[Float32], source: String,
    scale: Float64, ox: Float64, oy: Float64, oz: Float64,
) -> List[UInt8]:
    var nvert = p.nvert()
    var has_uv = len(p.uvs) == nvert * 2
    var buf = List[UInt8](capacity=nvert * 96 + p.ntri() * 48)
    _put(buf, "# " + source + "\n")
    for i in range(nvert):
        _put(buf, "v ")
        _put(buf, String(Float32((Float64(p.positions[i * 3 + 0]) - ox) * scale)))
        _put(buf, " ")
        _put(buf, String(Float32((Float64(p.positions[i * 3 + 1]) - oy) * scale)))
        _put(buf, " ")
        _put(buf, String(Float32((Float64(p.positions[i * 3 + 2]) - oz) * scale)))
        _put(buf, "\n")
    if has_uv:
        for i in range(nvert):
            _put(buf, "vt ")
            _put(buf, String(p.uvs[i * 2 + 0]))
            _put(buf, " ")
            _put(buf, String(Float32(1) - p.uvs[i * 2 + 1]))
            _put(buf, "\n")
    for i in range(nvert):
        _put(buf, "vn ")
        _put(buf, String(normals[i * 3 + 0]))
        _put(buf, " ")
        _put(buf, String(normals[i * 3 + 1]))
        _put(buf, " ")
        _put(buf, String(normals[i * 3 + 2]))
        _put(buf, "\n")
    for t in range(p.ntri()):
        _put(buf, "f")
        for k in range(3):
            var s = String(p.indices[t * 3 + k] + 1)
            _put(buf, " ")
            _put(buf, s)
            _put(buf, "/")
            if has_uv:
                _put(buf, s)
            _put(buf, "/")
            _put(buf, s)
        _put(buf, "\n")
    return buf^


def _write_png(
    ref data: List[UInt8], mime: String, path: String,
) raises:
    """`data` as a PNG at `path` that `decode_png` reads; via ffmpeg if it must."""
    if mime == "image/png":
        var readable = True
        try:
            _ = decode_png(data)
        except:
            readable = False
        if readable:
            write_file_atomic(path, data)
            return
    if mime != "image/png" and mime != "image/jpeg":
        raise Error("gltf import: an image is neither PNG nor JPEG; '" + path + "' was not written")
    var src = path + (".src.png" if mime == "image/png" else ".src.jpg")
    write_file_atomic(src, data)
    var code = run_system(
        "ffmpeg -y -loglevel error -i " + quote_arg(src) + " -pix_fmt rgba "
        + quote_arg(path)
    )
    remove_file(src)
    if code != 0 or not exists(path):
        raise Error(
            "gltf import: ffmpeg could not re-encode an image to '" + path
            + "' (exit " + String(code) + "); is ffmpeg on PATH?"
        )


def _emit_texture(
    scene: GltfScene, im: Int, out_dir: String, stem: String,
    mut report: GltfImportReport, mut asset: String, colorspace_attr: String,
    fill_occlusion: Bool,
) raises -> Int:
    """Write image `im` as the next `<stem>_texN.png`, append its `<texture>`
    to `asset`, and return N. With `fill_occlusion` the red channel is set to
    255: an ORM map with no occlusion of its own."""
    var n = report.textures
    var tex_name = stem + "_tex" + String(n)
    var file = tex_name + ".png"
    var path = out_dir + "/" + file
    _write_png(scene.images[im].data, scene.images[im].mime, path)
    if fill_occlusion:
        var img = load_png_file(path)
        var rgba = to_rgba(img)
        for k in range(img.width * img.height):
            rgba[k * 4] = UInt8(255)
        save_png(path, rgba, img.width, img.height, 4)
    report.files.append(file)
    report.textures += 1
    asset += "    <texture name=\"" + tex_name + "\" type=\"2d\" file=\"" + file + "\"" + colorspace_attr + "/>\n"
    return n


def write_gltf_as_mjcf(
    ref scene: GltfScene, out_dir: String, name: String,
    opts: GltfImportOptions, source: String = String(""),
) raises -> GltfImportReport:
    """Write `scene` under `out_dir` as `<name>.xml` and its meshes and textures."""
    var report = GltfImportReport()
    var stem = _safe_name(name)
    if len(scene.primitives) == 0:
        raise Error("gltf import: the scene has no triangle to write")
    makedirs(out_dir, exist_ok=True)

    # ── bounds, in the scene's frame ──────────────────────────────────────
    var lo_x = 1e300
    var lo_y = 1e300
    var lo_z = 1e300
    var hi_x = -1e300
    var hi_y = -1e300
    var hi_z = -1e300
    for i in range(len(scene.primitives)):
        ref p = scene.primitives[i]
        for v in range(p.nvert()):
            var x = Float64(p.positions[v * 3 + 0])
            var y = Float64(p.positions[v * 3 + 1])
            var z = Float64(p.positions[v * 3 + 2])
            lo_x = x if x < lo_x else lo_x
            lo_y = y if y < lo_y else lo_y
            lo_z = z if z < lo_z else lo_z
            hi_x = x if x > hi_x else hi_x
            hi_y = y if y > hi_y else hi_y
            hi_z = z if z > hi_z else hi_z
    var ox = 0.0
    var oy = 0.0
    var oz = 0.0
    if opts.origin == ORIGIN_BASE:
        ox = 0.5 * (lo_x + hi_x)
        oy = 0.5 * (lo_y + hi_y)
        oz = lo_z
    report.min_x = (lo_x - ox) * opts.scale
    report.min_y = (lo_y - oy) * opts.scale
    report.min_z = (lo_z - oz) * opts.scale
    report.max_x = (hi_x - ox) * opts.scale
    report.max_y = (hi_y - oy) * opts.scale
    report.max_z = (hi_z - oz) * opts.scale

    # ── textures: one per image and per way it is read ────────────────────
    var material_used = List[Bool](length=len(scene.materials), fill=False)
    var default_used = False
    for i in range(len(scene.primitives)):
        var mi = scene.primitives[i].material
        if mi >= 0 and mi < len(scene.materials):
            material_used[mi] = True
        else:
            default_used = True
    # the texture written for an image as a colour, as a data map, and as an
    # ORM map whose occlusion channel had to be filled in (-1: not written)
    var tex_color = List[Int](length=len(scene.images), fill=-1)
    var tex_data = List[Int](length=len(scene.images), fill=-1)
    var tex_orm_filled = List[Int](length=len(scene.images), fill=-1)
    var asset = String("")
    var color_attr = String("")
    if opts.colorspace == COLORSPACE_LINEAR:
        color_attr = " colorspace=\"linear\""
    elif opts.colorspace == COLORSPACE_SRGB:
        color_attr = " colorspace=\"sRGB\""
    for mi in range(len(scene.materials)):
        if not material_used[mi]:
            continue
        var im = scene.materials[mi].base_color_image
        var mr = scene.materials[mi].metallic_roughness_image
        var occ = scene.materials[mi].occlusion_image
        var nm = scene.materials[mi].normal_image
        if im >= 0 and im < len(scene.images) and tex_color[im] < 0:
            tex_color[im] = _emit_texture(scene, im, out_dir, stem, report, asset, color_attr, False)
        if not opts.maps:
            continue
        if mr >= 0 and mr < len(scene.images):
            # ⚠ `orm` READS OCCLUSION FROM R. glTF only promises roughness in G
            # and metallic in B; R is the occlusion only when the occlusion
            # texture is this same image. Otherwise R is filled with 1 (no
            # occlusion), or whatever the file has there darkens the ambient.
            if occ == mr:
                if tex_data[mr] < 0:
                    tex_data[mr] = _emit_texture(scene, mr, out_dir, stem, report, asset, " colorspace=\"linear\"", False)
            elif tex_orm_filled[mr] < 0:
                tex_orm_filled[mr] = _emit_texture(scene, mr, out_dir, stem, report, asset, " colorspace=\"linear\"", True)
        if nm >= 0 and nm < len(scene.images) and tex_data[nm] < 0:
            tex_data[nm] = _emit_texture(scene, nm, out_dir, stem, report, asset, " colorspace=\"linear\"", False)

    # ── materials ─────────────────────────────────────────────────────────
    for mi in range(len(scene.materials)):
        if not material_used[mi]:
            continue
        ref m = scene.materials[mi]
        var rough = m.roughness
        if rough < 0.0:
            rough = 0.0
        if rough > 1.0:
            rough = 1.0
        var alpha = m.base_a if m.alpha_mode == "BLEND" else 1.0
        var rgb_tex = -1
        var orm_tex = -1
        var nor_tex = -1
        var im = m.base_color_image
        if im >= 0 and im < len(scene.images):
            rgb_tex = tex_color[im]
        if opts.maps:
            var mr = m.metallic_roughness_image
            if mr >= 0 and mr < len(scene.images):
                orm_tex = tex_data[mr] if m.occlusion_image == mr else tex_orm_filled[mr]
            var nm = m.normal_image
            if nm >= 0 and nm < len(scene.images):
                nor_tex = tex_data[nm]
        var layered = orm_tex >= 0 or nor_tex >= 0
        asset += "    <material name=\"" + stem + "_mat" + String(mi) + "\""
        # MuJoCo refuses `texture=` beside `<layer>` children: with a data map
        # the colour texture is a layer too.
        if rgb_tex >= 0 and not layered:
            asset += " texture=\"" + stem + "_tex" + String(rgb_tex) + "\""
        asset += (
            " rgba=\"" + _num(m.base_r) + " " + _num(m.base_g) + " "
            + _num(m.base_b) + " " + _num(alpha) + "\""
            + " specular=\"" + _num(0.5 * (1.0 - rough)) + "\""
            + " shininess=\"" + _num(1.0 - rough) + "\""
            + " metallic=\"" + _num(m.metallic) + "\""
            + " roughness=\"" + _num(rough) + "\""
        )
        var glow = m.emissive_r
        if m.emissive_g > glow:
            glow = m.emissive_g
        if m.emissive_b > glow:
            glow = m.emissive_b
        if glow > 0.0 and m.emissive_image < 0:
            asset += " emission=\"" + _num(glow if glow < 1.0 else 1.0) + "\""
        if layered:
            asset += ">\n"
            if rgb_tex >= 0:
                asset += "      <layer texture=\"" + stem + "_tex" + String(rgb_tex) + "\" role=\"rgb\"/>\n"
            if orm_tex >= 0:
                asset += "      <layer texture=\"" + stem + "_tex" + String(orm_tex) + "\" role=\"orm\"/>\n"
            if nor_tex >= 0:
                asset += "      <layer texture=\"" + stem + "_tex" + String(nor_tex) + "\" role=\"normal\"/>\n"
            asset += "    </material>\n"
        else:
            asset += "/>\n"
    if default_used:
        # glTF's default material: white, fully rough.
        asset += (
            "    <material name=\"" + stem + "_mat_default\" rgba=\"1 1 1 1\""
            + " specular=\"0\" shininess=\"0\" metallic=\"1\" roughness=\"1\"/>\n"
        )

    # ── meshes and their geoms ────────────────────────────────────────────
    var geoms = String("")
    for i in range(len(scene.primitives)):
        ref p = scene.primitives[i]
        var mesh_name = stem + "_" + String(i)
        var file = mesh_name + ".obj"
        var built = len(p.normals) != len(p.positions)
        var normals = smooth_normals(p.positions, p.indices) if built else p.normals.copy()
        if built:
            report.normals_built += 1
        var bytes = _obj_bytes(
            p, normals, source + " : " + p.name, opts.scale, ox, oy, oz,
        )
        write_file_atomic(out_dir + "/" + file, bytes)
        report.files.append(file)
        report.meshes += 1
        report.triangles += p.ntri()
        report.vertices += p.nvert()
        asset += "    <mesh name=\"" + mesh_name + "\" file=\"" + file + "\" inertia=\"shell\"/>\n"
        var mat = stem + "_mat_default"
        if p.material >= 0 and p.material < len(scene.materials):
            mat = stem + "_mat" + String(p.material)
        geoms += (
            "      <geom name=\"" + stem + "_vis" + String(i) + "\" type=\"mesh\""
            + " mesh=\"" + mesh_name + "\" material=\"" + mat + "\""
            + " contype=\"0\" conaffinity=\"0\" group=\"" + String(opts.group) + "\"/>\n"
        )

    # An XML comment may not hold "--".
    var said = _safe_name(source)
    var xml = String("<mujoco model=\"") + stem + "\">\n"
    xml += "  <!-- " + String(report.meshes) + " meshes, " + String(report.triangles) + " triangles"
    if source != "":
        xml += ", imported from " + said
    xml += ". Visual only: add collision geoms where this is used. -->\n"
    xml += "  <asset>\n" + asset + "  </asset>\n"
    xml += "  <worldbody>\n    <body name=\"" + stem + "\">\n" + geoms + "    </body>\n  </worldbody>\n"
    xml += "</mujoco>\n"
    report.xml_path = out_dir + "/" + stem + ".xml"
    write_text_atomic(report.xml_path, xml)
    report.files.append(stem + ".xml")
    return report^
