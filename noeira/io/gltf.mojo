# +--------------------------------------------------------------------------+ #
# | glTF 2.0 reader
# +--------------------------------------------------------------------------+ #
"""Read a glTF 2.0 asset (`.gltf` or `.glb`) into flat triangle lists.

    var scene = load_gltf("chair.glb")
    for p in scene.primitives:      # one per (node, mesh primitive)
        p.positions, p.normals, p.uvs, p.indices, p.material

This is the INPUT side of an importer, not a runtime mesh format: MuJoCo reads
no glTF (3.12, 3.13 and the 4.0 tree all stop at STL, OBJ and MSH), so a scene
that named a `.glb` in `<mesh file=>` would load here and nowhere else.
`gltf_mjcf.mojo` writes what this returns as OBJ + PNG + MJCF, which both
engines read.

## What comes out

Every mesh primitive reached from the default scene, once per node that
instances it, with the node hierarchy ALREADY APPLIED: positions and normals
are in the scene's frame. Nothing downstream has to know glTF has nodes.

* **Frame.** glTF is +Y up; MuJoCo is +Z up. With `z_up=True` (the default)
  the scene is turned a quarter turn about X, `(x, y, z) -> (x, -z, y)`, a
  rotation, so handedness and winding are kept.
* **Normals** go through the inverse transpose of the node matrix, and a
  mirroring node (negative determinant) has its triangles' winding reversed,
  so the geometric normal and the stored one agree after the transform.
* **UVs are glTF's**: origin at the TOP left of the image, v down. OBJ's `vt`
  is the other way up; the flip belongs to whoever writes an OBJ.
* **Indices** are always triangles. Strips and fans are unrolled; points and
  lines are left out and named in `notes`.

## What is refused, and what is read past

Refused, by name, because reading on would give a wrong mesh rather than no
mesh: sparse accessors, and any `extensionsRequired` entry this cannot honour
(Draco, meshopt, Basis/WebP textures, a required texture transform).

Read past, and listed in `GltfScene.notes`: cameras, lights, skins,
animations, morph targets, a second UV set, vertex colours, and the
`KHR_materials_*` extensions. `KHR_mesh_quantization` needs nothing: it only
allows the integer component types this already decodes.
"""

from std.math import sqrt
from std.memory import bitcast

from .base64 import b64_decode
from .fileio import parent_dir, read_file_bytes
from .json import JsonDoc, parse_json


comptime _GLB_MAGIC: Int = 0x46546C67
comptime _GLB_JSON: Int = 0x4E4F534A
comptime _GLB_BIN: Int = 0x004E4942

comptime _CT_I8: Int = 5120
comptime _CT_U8: Int = 5121
comptime _CT_I16: Int = 5122
comptime _CT_U16: Int = 5123
comptime _CT_U32: Int = 5125
comptime _CT_F32: Int = 5126

comptime _MAX_NODE_DEPTH: Int = 64


@fieldwise_init
struct GltfImage(Copyable, Movable):
    """One image, still encoded. `mime` is read from the bytes, not the file."""

    var name: String
    var mime: String
    """`image/png`, `image/jpeg`, or empty when the bytes are neither."""
    var data: List[UInt8]


struct GltfMaterial(Copyable, Movable):
    """`material.pbrMetallicRoughness`, with glTF's defaults filled in."""

    var name: String
    var base_r: Float64
    var base_g: Float64
    var base_b: Float64
    var base_a: Float64
    var metallic: Float64
    var roughness: Float64
    var emissive_r: Float64
    var emissive_g: Float64
    var emissive_b: Float64
    var base_color_image: Int
    """Index into `GltfScene.images`, -1 for none. So are the four below."""
    var metallic_roughness_image: Int
    var normal_image: Int
    var occlusion_image: Int
    var emissive_image: Int
    var double_sided: Bool
    var alpha_mode: String

    def __init__(out self):
        self.name = String("")
        self.base_r = 1.0
        self.base_g = 1.0
        self.base_b = 1.0
        self.base_a = 1.0
        self.metallic = 1.0
        self.roughness = 1.0
        self.emissive_r = 0.0
        self.emissive_g = 0.0
        self.emissive_b = 0.0
        self.base_color_image = -1
        self.metallic_roughness_image = -1
        self.normal_image = -1
        self.occlusion_image = -1
        self.emissive_image = -1
        self.double_sided = False
        self.alpha_mode = String("OPAQUE")


struct GltfPrimitive(Copyable, Movable):
    """One drawable: triangles sharing one material, in the scene's frame."""

    var name: String
    var positions: List[Float32]
    """Three per vertex."""
    var normals: List[Float32]
    """Three per vertex, unit; EMPTY when the file has none."""
    var uvs: List[Float32]
    """Two per vertex, glTF's convention (v down); EMPTY when the file has none."""
    var indices: List[Int]
    """Three per triangle."""
    var material: Int
    """Index into `GltfScene.materials`, -1 for glTF's default material."""

    def __init__(out self):
        self.name = String("")
        self.positions = List[Float32]()
        self.normals = List[Float32]()
        self.uvs = List[Float32]()
        self.indices = List[Int]()
        self.material = -1

    def nvert(self) -> Int:
        return len(self.positions) // 3

    def ntri(self) -> Int:
        return len(self.indices) // 3


struct GltfScene(Movable):
    var primitives: List[GltfPrimitive]
    var materials: List[GltfMaterial]
    var images: List[GltfImage]
    var notes: List[String]
    """What the file has that was not carried over, one line each."""

    def __init__(out self):
        self.primitives = List[GltfPrimitive]()
        self.materials = List[GltfMaterial]()
        self.images = List[GltfImage]()
        self.notes = List[String]()

    def __init__(out self, *, deinit move: Self):
        self.primitives = move.primitives^
        self.materials = move.materials^
        self.images = move.images^
        self.notes = move.notes^

    def note(mut self, line: String):
        """Add `line` once."""
        for i in range(len(self.notes)):
            if self.notes[i] == line:
                return
        self.notes.append(line)


# ═══════════════════════════════════════════════════════════════════════════
# Bytes
# ═══════════════════════════════════════════════════════════════════════════


def _u32(ref b: List[UInt8], off: Int) -> Int:
    return (
        Int(b[off]) | (Int(b[off + 1]) << 8) | (Int(b[off + 2]) << 16)
        | (Int(b[off + 3]) << 24)
    )


def _component_size(ct: Int) raises -> Int:
    if ct == _CT_I8 or ct == _CT_U8:
        return 1
    if ct == _CT_I16 or ct == _CT_U16:
        return 2
    if ct == _CT_U32 or ct == _CT_F32:
        return 4
    raise Error("gltf: unknown accessor componentType " + String(ct))


def _type_ncomp(t: String) raises -> Int:
    if t == "SCALAR":
        return 1
    if t == "VEC2":
        return 2
    if t == "VEC3":
        return 3
    if t == "VEC4":
        return 4
    if t == "MAT2":
        return 4
    if t == "MAT3":
        return 9
    if t == "MAT4":
        return 16
    raise Error("gltf: unknown accessor type '" + t + "'")


def _component(ref b: List[UInt8], off: Int, ct: Int) -> Float64:
    """One component as stored, not normalized."""
    if ct == _CT_F32:
        return Float64(bitcast[DType.float32](UInt32(_u32(b, off))))
    if ct == _CT_U32:
        return Float64(_u32(b, off))
    if ct == _CT_U16:
        return Float64(Int(b[off]) | (Int(b[off + 1]) << 8))
    if ct == _CT_I16:
        var v = Int(b[off]) | (Int(b[off + 1]) << 8)
        return Float64(v - 65536 if v >= 32768 else v)
    if ct == _CT_U8:
        return Float64(Int(b[off]))
    var s = Int(b[off])
    return Float64(s - 256 if s >= 128 else s)


def _normalized(v: Float64, ct: Int) -> Float64:
    """The glTF 2.0 rule for a `normalized` integer accessor."""
    if ct == _CT_U8:
        return v / 255.0
    if ct == _CT_U16:
        return v / 65535.0
    if ct == _CT_I8:
        var a = v / 127.0
        return a if a > -1.0 else -1.0
    if ct == _CT_I16:
        var c = v / 32767.0
        return c if c > -1.0 else -1.0
    return v


def _int_or(doc: JsonDoc, node: Int, name: String, default: Int) raises -> Int:
    var f = doc.field(node, name)
    if f < 0:
        return default
    return doc.integer(f)


def _num_or(doc: JsonDoc, node: Int, name: String, default: Float64) raises -> Float64:
    var f = doc.field(node, name)
    if f < 0:
        return default
    return doc.number(f)


def _str_or(doc: JsonDoc, node: Int, name: String, default: String) raises -> String:
    var f = doc.field(node, name)
    if f < 0:
        return default
    return doc.string(f)


struct _Accessor(Copyable, Movable):
    """An accessor resolved down to bytes: where, how many, how wide."""

    var buffer: Int
    """-1: no bufferView, every element is zero."""
    var offset: Int
    var stride: Int
    var count: Int
    var ncomp: Int
    var ctype: Int
    var normalized: Bool

    def __init__(out self):
        self.buffer = -1
        self.offset = 0
        self.stride = 0
        self.count = 0
        self.ncomp = 0
        self.ctype = _CT_F32
        self.normalized = False


def _resolve_accessor(
    doc: JsonDoc, ref buffers: List[List[UInt8]], index: Int,
) raises -> _Accessor:
    var root = doc.root()
    var accs = doc.field(root, "accessors")
    if index < 0 or index >= doc.size(accs):
        raise Error("gltf: accessor " + String(index) + " does not exist")
    var a = doc.at(accs, index)
    if doc.field(a, "sparse") >= 0:
        raise Error(
            "gltf: accessor " + String(index) + " is sparse, which this reader"
            " does not decode"
        )
    var out = _Accessor()
    out.count = _int_or(doc, a, "count", 0)
    out.ctype = _int_or(doc, a, "componentType", _CT_F32)
    out.ncomp = _type_ncomp(_str_or(doc, a, "type", "SCALAR"))
    var nf = doc.field(a, "normalized")
    out.normalized = doc.boolean(nf) if nf >= 0 else False
    var elem = _component_size(out.ctype) * out.ncomp
    out.stride = elem
    var bv_index = _int_or(doc, a, "bufferView", -1)
    if bv_index < 0:
        return out^
    var views = doc.field(root, "bufferViews")
    if bv_index >= doc.size(views):
        raise Error("gltf: bufferView " + String(bv_index) + " does not exist")
    var bv = doc.at(views, bv_index)
    out.buffer = _int_or(doc, bv, "buffer", 0)
    if out.buffer < 0 or out.buffer >= len(buffers):
        raise Error("gltf: buffer " + String(out.buffer) + " does not exist")
    out.offset = _int_or(doc, bv, "byteOffset", 0) + _int_or(doc, a, "byteOffset", 0)
    var stride = _int_or(doc, bv, "byteStride", 0)
    if stride > 0:
        out.stride = stride
    if out.count > 0:
        var last = out.offset + out.stride * (out.count - 1) + elem
        if out.offset < 0 or last > len(buffers[out.buffer]):
            raise Error(
                "gltf: accessor " + String(index) + " reads to byte "
                + String(last) + " of a " + String(len(buffers[out.buffer]))
                + "-byte buffer"
            )
    return out^


def _accessor_floats(
    doc: JsonDoc, ref buffers: List[List[UInt8]], index: Int, ncomp: Int,
) raises -> List[Float32]:
    """Accessor `index` as `count * ncomp` floats, integers normalized if it says so."""
    var a = _resolve_accessor(doc, buffers, index)
    if a.ncomp != ncomp:
        raise Error(
            "gltf: accessor " + String(index) + " has " + String(a.ncomp)
            + " components where " + String(ncomp) + " were expected"
        )
    var out = List[Float32](capacity=a.count * ncomp)
    if a.buffer < 0:
        for _ in range(a.count * ncomp):
            out.append(Float32(0))
        return out^
    var csize = _component_size(a.ctype)
    for i in range(a.count):
        var base = a.offset + i * a.stride
        for c in range(ncomp):
            var v = _component(buffers[a.buffer], base + c * csize, a.ctype)
            if a.normalized:
                v = _normalized(v, a.ctype)
            out.append(Float32(v))
    return out^


def _accessor_ints(
    doc: JsonDoc, ref buffers: List[List[UInt8]], index: Int,
) raises -> List[Int]:
    var a = _resolve_accessor(doc, buffers, index)
    if a.ncomp != 1 or a.ctype == _CT_F32:
        raise Error("gltf: accessor " + String(index) + " is not a list of indices")
    var out = List[Int](capacity=a.count)
    if a.buffer < 0:
        for _ in range(a.count):
            out.append(0)
        return out^
    for i in range(a.count):
        out.append(Int(_component(buffers[a.buffer], a.offset + i * a.stride, a.ctype)))
    return out^


# ═══════════════════════════════════════════════════════════════════════════
# Transforms: 4x4, row-major, Float64
# ═══════════════════════════════════════════════════════════════════════════


def _identity() -> List[Float64]:
    var m = List[Float64](length=16, fill=0.0)
    m[0] = 1.0
    m[5] = 1.0
    m[10] = 1.0
    m[15] = 1.0
    return m^


def _mat_mul(ref a: List[Float64], ref b: List[Float64]) -> List[Float64]:
    var m = List[Float64](length=16, fill=0.0)
    for r in range(4):
        for c in range(4):
            var s = 0.0
            for k in range(4):
                s += a[r * 4 + k] * b[k * 4 + c]
            m[r * 4 + c] = s
    return m^


def _node_matrix(doc: JsonDoc, node: Int) raises -> List[Float64]:
    """A node's local transform: `matrix` if given, else T * R * S."""
    var mf = doc.field(node, "matrix")
    if mf >= 0:
        if doc.size(mf) != 16:
            raise Error("gltf: a node's matrix must have 16 numbers")
        var m = List[Float64](length=16, fill=0.0)
        # glTF stores it column-major.
        for c in range(4):
            for r in range(4):
                m[r * 4 + c] = doc.number(doc.at(mf, c * 4 + r))
        return m^
    var tx = 0.0
    var ty = 0.0
    var tz = 0.0
    var tf = doc.field(node, "translation")
    if tf >= 0:
        tx = doc.number(doc.at(tf, 0))
        ty = doc.number(doc.at(tf, 1))
        tz = doc.number(doc.at(tf, 2))
    var qx = 0.0
    var qy = 0.0
    var qz = 0.0
    var qw = 1.0
    var rf = doc.field(node, "rotation")
    if rf >= 0:
        qx = doc.number(doc.at(rf, 0))
        qy = doc.number(doc.at(rf, 1))
        qz = doc.number(doc.at(rf, 2))
        qw = doc.number(doc.at(rf, 3))
        var qn = sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
        if qn > 0.0:
            qx /= qn
            qy /= qn
            qz /= qn
            qw /= qn
    var sx = 1.0
    var sy = 1.0
    var sz = 1.0
    var sf = doc.field(node, "scale")
    if sf >= 0:
        sx = doc.number(doc.at(sf, 0))
        sy = doc.number(doc.at(sf, 1))
        sz = doc.number(doc.at(sf, 2))
    var m = _identity()
    m[0] = (1.0 - 2.0 * (qy * qy + qz * qz)) * sx
    m[1] = (2.0 * (qx * qy - qz * qw)) * sy
    m[2] = (2.0 * (qx * qz + qy * qw)) * sz
    m[3] = tx
    m[4] = (2.0 * (qx * qy + qz * qw)) * sx
    m[5] = (1.0 - 2.0 * (qx * qx + qz * qz)) * sy
    m[6] = (2.0 * (qy * qz - qx * qw)) * sz
    m[7] = ty
    m[8] = (2.0 * (qx * qz - qy * qw)) * sx
    m[9] = (2.0 * (qy * qz + qx * qw)) * sy
    m[10] = (1.0 - 2.0 * (qx * qx + qy * qy)) * sz
    m[11] = tz
    return m^


# ═══════════════════════════════════════════════════════════════════════════
# Meshes
# ═══════════════════════════════════════════════════════════════════════════


def _emit_primitive(
    doc: JsonDoc, ref buffers: List[List[UInt8]], prim: Int,
    ref world: List[Float64], name: String, mut scene: GltfScene,
) raises:
    var attrs = doc.field(prim, "attributes")
    var pos_acc = _int_or(doc, attrs, "POSITION", -1)
    if pos_acc < 0:
        scene.note("a primitive of '" + name + "' has no POSITION and was left out")
        return
    var mode = _int_or(doc, prim, "mode", 4)
    if mode != 4 and mode != 5 and mode != 6:
        scene.note(
            "a primitive of '" + name + "' is points or lines (mode "
            + String(mode) + ") and was left out"
        )
        return
    if doc.field(prim, "targets") >= 0:
        scene.note("morph targets of '" + name + "' are not applied")
    if doc.field(attrs, "TEXCOORD_1") >= 0:
        scene.note("a second UV set on '" + name + "' is not carried over")
    if doc.field(attrs, "COLOR_0") >= 0:
        scene.note("vertex colours on '" + name + "' are not carried over")

    var out = GltfPrimitive()
    out.name = name
    out.material = _int_or(doc, prim, "material", -1)

    var local_pos = _accessor_floats(doc, buffers, pos_acc, 3)
    var nvert = len(local_pos) // 3
    var nrm_acc = _int_or(doc, attrs, "NORMAL", -1)
    var local_nrm = List[Float32]()
    if nrm_acc >= 0:
        local_nrm = _accessor_floats(doc, buffers, nrm_acc, 3)
        if len(local_nrm) != len(local_pos):
            raise Error("gltf: NORMAL and POSITION of '" + name + "' differ in count")
    var uv_acc = _int_or(doc, attrs, "TEXCOORD_0", -1)
    if uv_acc >= 0:
        out.uvs = _accessor_floats(doc, buffers, uv_acc, 2)
        if len(out.uvs) != nvert * 2:
            raise Error("gltf: TEXCOORD_0 and POSITION of '" + name + "' differ in count")

    # ── indices, always as a triangle list ────────────────────────────────
    var raw: List[Int]
    var idx_acc = _int_or(doc, prim, "indices", -1)
    if idx_acc >= 0:
        raw = _accessor_ints(doc, buffers, idx_acc)
    else:
        raw = List[Int](capacity=nvert)
        for i in range(nvert):
            raw.append(i)
    for i in range(len(raw)):
        if raw[i] < 0 or raw[i] >= nvert:
            raise Error(
                "gltf: '" + name + "' indexes vertex " + String(raw[i])
                + " of " + String(nvert)
            )
    var tris = List[Int]()
    if mode == 4:
        var whole = (len(raw) // 3) * 3
        tris = List[Int](capacity=whole)
        for i in range(whole):
            tris.append(raw[i])
    elif mode == 5:
        # A strip alternates its winding: every odd triangle is reversed.
        for i in range(len(raw) - 2):
            if i % 2 == 0:
                tris.append(raw[i])
                tris.append(raw[i + 1])
            else:
                tris.append(raw[i + 1])
                tris.append(raw[i])
            tris.append(raw[i + 2])
    else:
        for i in range(1, len(raw) - 1):
            tris.append(raw[0])
            tris.append(raw[i])
            tris.append(raw[i + 1])

    # ── into the scene's frame ────────────────────────────────────────────
    var m00 = world[0]
    var m01 = world[1]
    var m02 = world[2]
    var m10 = world[4]
    var m11 = world[5]
    var m12 = world[6]
    var m20 = world[8]
    var m21 = world[9]
    var m22 = world[10]
    out.positions = List[Float32](capacity=nvert * 3)
    for i in range(nvert):
        var x = Float64(local_pos[i * 3 + 0])
        var y = Float64(local_pos[i * 3 + 1])
        var z = Float64(local_pos[i * 3 + 2])
        out.positions.append(Float32(m00 * x + m01 * y + m02 * z + world[3]))
        out.positions.append(Float32(m10 * x + m11 * y + m12 * z + world[7]))
        out.positions.append(Float32(m20 * x + m21 * y + m22 * z + world[11]))

    # The cofactor matrix is det * inverse-transpose: the normal's transform
    # up to a sign that a mirroring node flips.
    var c00 = m11 * m22 - m12 * m21
    var c01 = m12 * m20 - m10 * m22
    var c02 = m10 * m21 - m11 * m20
    var c10 = m02 * m21 - m01 * m22
    var c11 = m00 * m22 - m02 * m20
    var c12 = m01 * m20 - m00 * m21
    var c20 = m01 * m12 - m02 * m11
    var c21 = m02 * m10 - m00 * m12
    var c22 = m00 * m11 - m01 * m10
    var det = m00 * c00 + m01 * c01 + m02 * c02
    var sign = -1.0 if det < 0.0 else 1.0
    if len(local_nrm) > 0:
        out.normals = List[Float32](capacity=nvert * 3)
        for i in range(nvert):
            var x = Float64(local_nrm[i * 3 + 0])
            var y = Float64(local_nrm[i * 3 + 1])
            var z = Float64(local_nrm[i * 3 + 2])
            var nx = sign * (c00 * x + c01 * y + c02 * z)
            var ny = sign * (c10 * x + c11 * y + c12 * z)
            var nz = sign * (c20 * x + c21 * y + c22 * z)
            var ln = sqrt(nx * nx + ny * ny + nz * nz)
            if ln > 1e-30:
                nx /= ln
                ny /= ln
                nz /= ln
            else:
                nx = 0.0
                ny = 0.0
                nz = 1.0
            out.normals.append(Float32(nx))
            out.normals.append(Float32(ny))
            out.normals.append(Float32(nz))
    if det < 0.0:
        for t in range(len(tris) // 3):
            var keep = tris[t * 3 + 1]
            tris[t * 3 + 1] = tris[t * 3 + 2]
            tris[t * 3 + 2] = keep
    out.indices = tris^
    if out.ntri() == 0:
        scene.note("a primitive of '" + name + "' has no triangle and was left out")
        return
    scene.primitives.append(out^)


def _visit_node(
    doc: JsonDoc, ref buffers: List[List[UInt8]], index: Int,
    ref parent: List[Float64], depth: Int, mut scene: GltfScene,
) raises:
    if depth > _MAX_NODE_DEPTH:
        raise Error("gltf: the node hierarchy is deeper than 64, or it loops")
    var root = doc.root()
    var nodes = doc.field(root, "nodes")
    if index < 0 or index >= doc.size(nodes):
        raise Error("gltf: node " + String(index) + " does not exist")
    var node = doc.at(nodes, index)
    var local = _node_matrix(doc, node)
    var world = _mat_mul(parent, local)
    if doc.field(node, "skin") >= 0:
        scene.note("a skin is not applied: its mesh is taken in the bind pose")
    if doc.field(node, "camera") >= 0:
        scene.note("cameras are not carried over")
    var mesh_index = _int_or(doc, node, "mesh", -1)
    if mesh_index >= 0:
        var meshes = doc.field(root, "meshes")
        if mesh_index >= doc.size(meshes):
            raise Error("gltf: mesh " + String(mesh_index) + " does not exist")
        var mesh = doc.at(meshes, mesh_index)
        var name = _str_or(doc, node, "name", "")
        if name == "":
            name = _str_or(doc, mesh, "name", "")
        if name == "":
            name = "mesh" + String(mesh_index)
        var prims = doc.field(mesh, "primitives")
        for k in range(doc.size(prims)):
            _emit_primitive(doc, buffers, doc.at(prims, k), world, name, scene)
    var children = doc.field(node, "children")
    for k in range(doc.size(children)):
        _visit_node(
            doc, buffers, doc.integer(doc.at(children, k)), world, depth + 1, scene,
        )


# ═══════════════════════════════════════════════════════════════════════════
# Buffers, images, materials
# ═══════════════════════════════════════════════════════════════════════════


def _percent_decode(s: String) -> String:
    """`%20` and friends in a relative URI; anything malformed is kept as is."""
    var b = s.as_bytes()
    var n = s.byte_length()
    var out = List[UInt8](capacity=n)
    var i = 0
    while i < n:
        var c = Int(b[i])
        if c == 0x25 and i + 2 < n:
            var hi = _hex_digit(Int(b[i + 1]))
            var lo = _hex_digit(Int(b[i + 2]))
            if hi >= 0 and lo >= 0:
                out.append(UInt8(hi * 16 + lo))
                i += 3
                continue
        out.append(UInt8(c))
        i += 1
    return String(unsafe_from_utf8=out)


def _hex_digit(c: Int) -> Int:
    if c >= 0x30 and c <= 0x39:
        return c - 0x30
    if c >= 0x41 and c <= 0x46:
        return c - 0x41 + 10
    if c >= 0x61 and c <= 0x66:
        return c - 0x61 + 10
    return -1


def _read_uri(uri: String, base_dir: String) raises -> List[UInt8]:
    """The bytes a `uri` names: a base64 `data:` URI or a file beside the asset."""
    if uri.startswith("data:"):
        var marker = uri.find(";base64,").or_else(-1)
        if marker < 0:
            raise Error("gltf: a data: URI that is not base64")
        return b64_decode(String(uri[byte=marker + 8 : uri.byte_length()]))
    if "://" in uri:
        raise Error("gltf: '" + uri + "' is a remote URI; only files and data: URIs are read")
    return read_file_bytes(base_dir + "/" + _percent_decode(uri))


def _sniff_mime(ref data: List[UInt8]) -> String:
    if len(data) >= 8 and Int(data[0]) == 0x89 and Int(data[1]) == 0x50 and Int(data[2]) == 0x4E and Int(data[3]) == 0x47:
        return String("image/png")
    if len(data) >= 3 and Int(data[0]) == 0xFF and Int(data[1]) == 0xD8 and Int(data[2]) == 0xFF:
        return String("image/jpeg")
    return String("")


def _texture_image(doc: JsonDoc, parent: Int, slot: String, mut scene: GltfScene) raises -> Int:
    """`parent[slot].index` (a texture) resolved to its image index, or -1."""
    var info = doc.field(parent, slot)
    if info < 0:
        return -1
    if _int_or(doc, info, "texCoord", 0) != 0:
        scene.note("a texture reads a second UV set; it is sampled with the first")
    var ext = doc.field(info, "extensions")
    if doc.field(ext, "KHR_texture_transform") >= 0:
        scene.note("a texture transform is not applied")
    var tex_index = _int_or(doc, info, "index", -1)
    var textures = doc.field(doc.root(), "textures")
    if tex_index < 0 or tex_index >= doc.size(textures):
        return -1
    return _int_or(doc, doc.at(textures, tex_index), "source", -1)


def _read_materials(doc: JsonDoc, mut scene: GltfScene) raises:
    var mats = doc.field(doc.root(), "materials")
    for i in range(doc.size(mats)):
        var m = doc.at(mats, i)
        var out = GltfMaterial()
        out.name = _str_or(doc, m, "name", "")
        var pbr = doc.field(m, "pbrMetallicRoughness")
        var bc = doc.field(pbr, "baseColorFactor")
        if bc >= 0 and doc.size(bc) == 4:
            out.base_r = doc.number(doc.at(bc, 0))
            out.base_g = doc.number(doc.at(bc, 1))
            out.base_b = doc.number(doc.at(bc, 2))
            out.base_a = doc.number(doc.at(bc, 3))
        out.metallic = _num_or(doc, pbr, "metallicFactor", 1.0)
        out.roughness = _num_or(doc, pbr, "roughnessFactor", 1.0)
        out.base_color_image = _texture_image(doc, pbr, "baseColorTexture", scene)
        out.metallic_roughness_image = _texture_image(
            doc, pbr, "metallicRoughnessTexture", scene,
        )
        out.normal_image = _texture_image(doc, m, "normalTexture", scene)
        out.occlusion_image = _texture_image(doc, m, "occlusionTexture", scene)
        out.emissive_image = _texture_image(doc, m, "emissiveTexture", scene)
        var em = doc.field(m, "emissiveFactor")
        if em >= 0 and doc.size(em) == 3:
            out.emissive_r = doc.number(doc.at(em, 0))
            out.emissive_g = doc.number(doc.at(em, 1))
            out.emissive_b = doc.number(doc.at(em, 2))
        var ds = doc.field(m, "doubleSided")
        out.double_sided = doc.boolean(ds) if ds >= 0 else False
        out.alpha_mode = _str_or(doc, m, "alphaMode", "OPAQUE")
        var ext = doc.field(m, "extensions")
        for k in range(doc.size(ext)):
            scene.note("material extension " + doc.key_at(ext, k) + " is not carried over")
        scene.materials.append(out^)


def _read_images(
    doc: JsonDoc, ref buffers: List[List[UInt8]], base_dir: String,
    mut scene: GltfScene,
) raises:
    var root = doc.root()
    var images = doc.field(root, "images")
    var views = doc.field(root, "bufferViews")
    for i in range(doc.size(images)):
        var im = doc.at(images, i)
        var data: List[UInt8]
        var uri = _str_or(doc, im, "uri", "")
        if uri != "":
            data = _read_uri(uri, base_dir)
        else:
            var bv_index = _int_or(doc, im, "bufferView", -1)
            if bv_index < 0 or bv_index >= doc.size(views):
                raise Error("gltf: image " + String(i) + " has neither a uri nor a bufferView")
            var bv = doc.at(views, bv_index)
            var buf = _int_or(doc, bv, "buffer", 0)
            var off = _int_or(doc, bv, "byteOffset", 0)
            var count = _int_or(doc, bv, "byteLength", 0)
            if buf < 0 or buf >= len(buffers) or off < 0 or off + count > len(buffers[buf]):
                raise Error("gltf: image " + String(i) + " lies outside its buffer")
            data = List[UInt8](capacity=count)
            for k in range(count):
                data.append(buffers[buf][off + k])
        var mime = _sniff_mime(data)
        scene.images.append(
            GltfImage(name=_str_or(doc, im, "name", ""), mime=mime, data=data^)
        )


def _check_extensions(doc: JsonDoc) raises:
    var req = doc.field(doc.root(), "extensionsRequired")
    for i in range(doc.size(req)):
        var e = doc.string(doc.at(req, i))
        if e == "KHR_mesh_quantization":
            continue
        if e.startswith("KHR_materials_") or e == "KHR_lights_punctual":
            continue
        raise Error(
            "gltf: the asset REQUIRES the extension " + e + ", which this"
            " reader does not implement; re-export it without (for Draco or"
            " meshopt: uncompressed)"
        )


# ═══════════════════════════════════════════════════════════════════════════
# Entry points
# ═══════════════════════════════════════════════════════════════════════════


def _is_glb(ref data: List[UInt8]) -> Bool:
    return len(data) >= 12 and _u32(data, 0) == _GLB_MAGIC


def _split_glb(
    ref data: List[UInt8], mut json: List[UInt8], mut bin: List[UInt8],
) raises:
    """A `.glb` container into its JSON chunk and its (optional) binary chunk."""
    if _u32(data, 4) != 2:
        raise Error("gltf: a .glb of version " + String(_u32(data, 4)) + "; only 2 is read")
    var total = _u32(data, 8)
    if total > len(data):
        raise Error(
            "gltf: the .glb header says " + String(total) + " bytes and the file"
            " has " + String(len(data))
        )
    var pos = 12
    var have_json = False
    while pos + 8 <= total:
        var count = _u32(data, pos)
        var kind = _u32(data, pos + 4)
        var start = pos + 8
        if start + count > total:
            raise Error("gltf: a .glb chunk runs past the end of the file")
        if kind == _GLB_JSON and not have_json:
            json = List[UInt8](capacity=count)
            for k in range(count):
                json.append(data[start + k])
            have_json = True
        elif kind == _GLB_BIN and len(bin) == 0:
            bin = List[UInt8](capacity=count)
            for k in range(count):
                bin.append(data[start + k])
        pos = start + count
    if not have_json:
        raise Error("gltf: the .glb has no JSON chunk")


def parse_gltf(
    var data: List[UInt8], base_dir: String, z_up: Bool = True,
) raises -> GltfScene:
    """`data` is the whole `.gltf` or `.glb`; `base_dir` resolves relative URIs."""
    var json = List[UInt8]()
    var bin = List[UInt8]()
    if _is_glb(data):
        _split_glb(data, json, bin)
    else:
        json = data^
    var doc = parse_json(json^)
    var root = doc.root()
    var version = _str_or(doc, doc.field(root, "asset"), "version", "")
    if not version.startswith("2."):
        raise Error("gltf: asset.version is '" + version + "'; only glTF 2 is read")
    _check_extensions(doc)

    var buffers = List[List[UInt8]]()
    var bufs = doc.field(root, "buffers")
    for i in range(doc.size(bufs)):
        var uri = _str_or(doc, doc.at(bufs, i), "uri", "")
        if uri == "":
            if i != 0 or len(bin) == 0:
                raise Error("gltf: buffer " + String(i) + " has no uri and there is no binary chunk for it")
            buffers.append(bin.copy())
        else:
            buffers.append(_read_uri(uri, base_dir))
        var declared = _int_or(doc, doc.at(bufs, i), "byteLength", 0)
        if declared > len(buffers[i]):
            raise Error(
                "gltf: buffer " + String(i) + " declares " + String(declared)
                + " bytes and holds " + String(len(buffers[i]))
            )

    var scene = GltfScene()
    _read_images(doc, buffers, base_dir, scene)
    _read_materials(doc, scene)
    if doc.size(doc.field(root, "animations")) > 0:
        scene.note("animations are not carried over")

    var start = _identity()
    if z_up:
        # (x, y, z) -> (x, -z, y): +Y up becomes +Z up, by a rotation.
        start[5] = 0.0
        start[6] = -1.0
        start[9] = 1.0
        start[10] = 0.0

    var nodes = doc.field(root, "nodes")
    var scenes = doc.field(root, "scenes")
    if doc.size(scenes) > 0:
        var which = _int_or(doc, root, "scene", 0)
        if which < 0 or which >= doc.size(scenes):
            raise Error("gltf: scene " + String(which) + " does not exist")
        var roots = doc.field(doc.at(scenes, which), "nodes")
        for k in range(doc.size(roots)):
            _visit_node(doc, buffers, doc.integer(doc.at(roots, k)), start, 0, scene)
    else:
        # No scene: every node that is nobody's child is a root.
        var is_child = List[Bool](length=doc.size(nodes), fill=False)
        for i in range(doc.size(nodes)):
            var ch = doc.field(doc.at(nodes, i), "children")
            for k in range(doc.size(ch)):
                var c = doc.integer(doc.at(ch, k))
                if c >= 0 and c < len(is_child):
                    is_child[c] = True
        for i in range(doc.size(nodes)):
            if not is_child[i]:
                _visit_node(doc, buffers, i, start, 0, scene)
    return scene^


def load_gltf(path: String, z_up: Bool = True) raises -> GltfScene:
    """Read `path` (`.gltf` with its side files, or `.glb`)."""
    return parse_gltf(read_file_bytes(path), parent_dir(path), z_up)
