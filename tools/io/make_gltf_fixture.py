#!/usr/bin/env python3
# +--------------------------------------------------------------------------+ #
# | A synthetic glTF asset and what a reader must return for it
# +--------------------------------------------------------------------------+ #
"""Writes one small glTF scene in three containers, and `expected.json`.

    pixi run python tools/io/make_gltf_fixture.py --out /tmp/gltf_fixture
    pixi run mojo run -I . tests/io/test_gltf.mojo /tmp/gltf_fixture

The scene is built for the branches of a reader, not to look like anything:

  box       24 vertices, POSITION + NORMAL (float) and TEXCOORD_0 as
            NORMALIZED UINT16, all three INTERLEAVED in one bufferView with a
            byteStride, UINT16 indices, material 0 (textured).
            Instanced by TWO nodes: one under a parent with a rotation and a
            NON-UNIFORM scale, given as a `matrix` that MIRRORS (det < 0); one
            at the root with translation only.
  strip     TRIANGLE_STRIP of 6 vertices, UINT8 indices, float UVs, no
            normals, material 1, under a TRS node.
  soup      plain triangles with NO indices, no UVs, no material.
  fan       TRIANGLE_FAN of 5 vertices, UINT32 indices.
  pts       POINTS: must be left out, not read as triangles.

`expected.json` holds every primitive in traversal order with its vertices
already in the scene frame, +Z up ((x, y, z) -> (x, -z, y)), computed here
with numpy from the same arrays the buffers were packed from. The three
containers (`.glb`; `.gltf` + `.bin` + `.png`; `.gltf` with data: URIs) hold
the same scene and must read identically.

The image is 4x2 with eight distinct colours, so a flipped or transposed
texture is a different picture rather than a subtly different one.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import struct
from pathlib import Path

import numpy as np
from PIL import Image

F32, U8, U16, U32 = 5126, 5121, 5123, 5125


def quat_matrix(q):
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def trs(t=(0, 0, 0), q=(0, 0, 0, 1), s=(1, 1, 1)):
    m = np.eye(4)
    m[:3, :3] = quat_matrix(q) @ np.diag(s)
    m[:3, 3] = t
    return m


def box_mesh(hx, hy, hz):
    """Six faces, four vertices each, outward normals, CCW seen from outside."""
    pos, nrm, uv, idx = [], [], [], []
    faces = [
        ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
        ((-1, 0, 0), (0, 0, 1), (0, 1, 0)),
        ((0, 1, 0), (0, 0, 1), (1, 0, 0)),
        ((0, -1, 0), (1, 0, 0), (0, 0, 1)),
        ((0, 0, 1), (1, 0, 0), (0, 1, 0)),
        ((0, 0, -1), (0, 1, 0), (1, 0, 0)),
    ]
    h = np.array([hx, hy, hz])
    for f, (n, a, b) in enumerate(faces):
        n, a, b = np.array(n, float), np.array(a, float), np.array(b, float)
        base = len(pos)
        for k, (sa, sb) in enumerate([(-1, -1), (1, -1), (1, 1), (-1, 1)]):
            pos.append((n + sa * a + sb * b) * h)
            nrm.append(n)
            # Distinct per face and per corner, on the 1/65535 grid.
            uv.append(((f * 4 + k) * 2731 % 65536, (f * 4 + k) * 9973 % 65536))
        idx += [base, base + 1, base + 2, base, base + 2, base + 3]
    return np.array(pos), np.array(nrm), np.array(uv, dtype=np.uint16), idx


def unroll(mode, idx):
    """Triangle list from a list (4), a strip (5) or a fan (6)."""
    idx = list(idx)
    if mode == 4:
        return idx[: len(idx) // 3 * 3]
    out = []
    if mode == 5:
        for i in range(len(idx) - 2):
            a, b = (idx[i], idx[i + 1]) if i % 2 == 0 else (idx[i + 1], idx[i])
            out += [a, b, idx[i + 2]]
    else:
        for i in range(1, len(idx) - 1):
            out += [idx[0], idx[i], idx[i + 1]]
    return out


class Builder:
    def __init__(self):
        self.bin = bytearray()
        self.views, self.accessors = [], []

    def view(self, data: bytes, stride=None):
        while len(self.bin) % 4:
            self.bin.append(0)
        v = {"buffer": 0, "byteOffset": len(self.bin), "byteLength": len(data)}
        if stride:
            v["byteStride"] = stride
        self.bin += data
        self.views.append(v)
        return len(self.views) - 1

    def accessor(self, view, ctype, kind, count, offset=0, normalized=False, minmax=None):
        a = {"bufferView": view, "componentType": ctype, "type": kind, "count": count}
        if offset:
            a["byteOffset"] = offset
        if normalized:
            a["normalized"] = True
        if minmax is not None:
            a["min"], a["max"] = minmax
        self.accessors.append(a)
        return len(self.accessors) - 1

    def floats(self, arr, kind):
        arr = np.asarray(arr, dtype=np.float32)
        mm = None
        if kind == "VEC3":
            mm = (arr.min(0).tolist(), arr.max(0).tolist())
        return self.accessor(self.view(arr.tobytes()), F32, kind, len(arr), minmax=mm)

    def indices(self, idx, ctype):
        fmt = {U8: np.uint8, U16: np.uint16, U32: np.uint32}[ctype]
        return self.accessor(
            self.view(np.asarray(idx, dtype=fmt).tobytes()), ctype, "SCALAR", len(idx)
        )


def build():
    b = Builder()
    meshes, expected_meshes = [], []

    # ── box: interleaved, normalized u16 UVs, u16 indices ─────────────────
    pos, nrm, uv16, idx = box_mesh(0.30, 0.20, 0.10)
    stride = 12 + 12 + 4
    packed = bytearray()
    for p, n, t in zip(pos.astype(np.float32), nrm.astype(np.float32), uv16):
        packed += struct.pack("<3f3f2H", *p, *n, *t)
    v = b.view(bytes(packed), stride=stride)
    mm = (pos.astype(np.float32).min(0).tolist(), pos.astype(np.float32).max(0).tolist())
    a_pos = b.accessor(v, F32, "VEC3", len(pos), 0, minmax=mm)
    a_nrm = b.accessor(v, F32, "VEC3", len(pos), 12)
    a_uv = b.accessor(v, U16, "VEC2", len(pos), 24, normalized=True)
    a_idx = b.indices(idx, U16)
    meshes.append({"name": "box", "primitives": [{
        "attributes": {"POSITION": a_pos, "NORMAL": a_nrm, "TEXCOORD_0": a_uv},
        "indices": a_idx, "material": 0,
    }]})
    expected_meshes.append([dict(
        pos=pos, nrm=nrm, uv=uv16.astype(np.float64) / 65535.0,
        tri=unroll(4, idx), material=0,
    )])

    # ── strip: u8 indices, float UVs, no normals ──────────────────────────
    spos = np.array([
        [0.0, 0.0, 0.0], [0.0, 0.5, 0.1], [0.4, 0.0, 0.0],
        [0.4, 0.5, 0.2], [0.9, 0.0, 0.0], [0.9, 0.6, 0.3],
    ])
    suv = np.array([[0.0, 1.0], [0.0, 0.0], [0.4, 1.0], [0.4, 0.0], [1.0, 0.875], [1.0, 0.125]])
    # A proper zigzag (top, bottom, top, ...): every triangle of the strip
    # faces the same side, so a reader that forgets to reverse the odd ones
    # produces triangles facing backwards, which the tests see geometrically.
    sidx = [1, 0, 3, 2, 5, 4]
    meshes.append({"name": "strip", "primitives": [{
        "attributes": {"POSITION": b.floats(spos, "VEC3"), "TEXCOORD_0": b.floats(suv, "VEC2")},
        "indices": b.indices(sidx, U8), "mode": 5, "material": 1,
    }]})
    expected_meshes.append([dict(pos=spos, nrm=None, uv=suv, tri=unroll(5, sidx), material=1)])

    # ── soup (no indices) and fan (u32 indices), two primitives of one mesh;
    #    then a POINTS primitive that must be skipped ─────────────────────
    upos = np.array([
        [0.0, 0.0, 0.0], [0.3, 0.0, 0.0], [0.0, 0.3, 0.0],
        [0.0, 0.0, 0.2], [0.3, 0.0, 0.2], [0.0, 0.3, 0.2],
    ])
    fpos = np.array([
        [0.0, 0.0, 0.5], [0.2, 0.0, 0.5], [0.15, 0.15, 0.55],
        [0.0, 0.2, 0.5], [-0.15, 0.15, 0.45],
    ])
    fidx = [0, 1, 2, 3, 4]
    ppos = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    meshes.append({"name": "mixed", "primitives": [
        {"attributes": {"POSITION": b.floats(upos, "VEC3")}},
        {"attributes": {"POSITION": b.floats(fpos, "VEC3")},
         "indices": b.indices(fidx, U32), "mode": 6},
        {"attributes": {"POSITION": b.floats(ppos, "VEC3")}, "mode": 0},
    ]})
    expected_meshes.append([
        dict(pos=upos, nrm=None, uv=None, tri=unroll(4, range(6)), material=-1),
        dict(pos=fpos, nrm=None, uv=None, tri=unroll(6, fidx), material=-1),
    ])

    # ── the image ─────────────────────────────────────────────────────────
    pix = np.array([
        [[255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 0]],
        [[0, 255, 255], [255, 0, 255], [40, 40, 40], [230, 230, 230]],
    ], dtype=np.uint8)
    png = io.BytesIO()
    Image.fromarray(pix, "RGB").save(png, format="PNG")
    png = png.getvalue()
    image_view = b.view(png)

    # ── nodes ─────────────────────────────────────────────────────────────
    c, s = np.cos(0.7), np.sin(0.7)
    mirror = np.array([
        [c, -s, 0.0, 0.25],
        [s, c, 0.0, -0.40],
        [0.0, 0.0, -1.0, 0.10],
        [0.0, 0.0, 0.0, 1.0],
    ]) @ np.diag([1.0, 1.5, 0.5, 1.0])
    half = np.sqrt(0.5)
    q_parent = (half * np.sin(0.3), 0.0, half * np.sin(0.3), np.cos(0.3))
    q_parent = tuple(np.array(q_parent) / np.linalg.norm(q_parent))
    parent = trs(t=(1.0, 2.0, 3.0), q=q_parent, s=(2.0, 1.0, 0.5))
    strip_local = trs(t=(-0.5, 0.25, 0.0), q=(0.0, np.sin(0.4), 0.0, np.cos(0.4)), s=(1.0, 2.0, 1.0))
    nodes = [
        {"name": "parent", "translation": [1.0, 2.0, 3.0], "rotation": list(q_parent),
         "scale": [2.0, 1.0, 0.5], "children": [1, 2]},
        {"name": "box_mirrored", "mesh": 0, "matrix": mirror.T.reshape(-1).tolist()},
        {"name": "strip_node", "mesh": 1, "translation": [-0.5, 0.25, 0.0],
         "rotation": [0.0, float(np.sin(0.4)), 0.0, float(np.cos(0.4))], "scale": [1.0, 2.0, 1.0]},
        {"name": "box_plain", "mesh": 0, "translation": [-2.0, 0.5, 0.25]},
        {"mesh": 2},
        {"name": "not_in_the_scene", "mesh": 0, "translation": [9.0, 9.0, 9.0]},
    ]
    visits = [
        ("box_mirrored", 0, parent @ mirror),
        ("strip_node", 1, parent @ strip_local),
        ("box_plain", 0, trs(t=(-2.0, 0.5, 0.25))),
        ("mixed", 2, np.eye(4)),
    ]

    materials = [
        {"name": "painted", "pbrMetallicRoughness": {
            "baseColorFactor": [0.9, 0.8, 0.7, 1.0], "metallicFactor": 0.25,
            "roughnessFactor": 0.6, "baseColorTexture": {"index": 0}}},
        {"name": "plain", "pbrMetallicRoughness": {"baseColorFactor": [0.2, 0.4, 0.6, 0.5]},
         "doubleSided": True, "alphaMode": "BLEND", "emissiveFactor": [0.1, 0.2, 0.3]},
    ]

    gltf = {
        "asset": {"version": "2.0", "generator": "noeira make_gltf_fixture"},
        "scene": 0,
        "scenes": [{"nodes": [0, 3, 4]}],
        "nodes": nodes,
        "meshes": meshes,
        "materials": materials,
        "textures": [{"source": 0}],
        "images": [{"name": "eight_colours", "bufferView": image_view, "mimeType": "image/png"}],
        "accessors": b.accessors,
        "bufferViews": b.views,
        "buffers": [{"byteLength": len(b.bin)}],
    }

    # ── expected, in the scene frame, +Z up ───────────────────────────────
    zup = np.array([[1.0, 0, 0, 0], [0, 0, -1.0, 0], [0, 1.0, 0, 0], [0, 0, 0, 1.0]])
    prims = []
    for name, mesh_index, world in visits:
        m = zup @ world
        lin = m[:3, :3]
        for e in expected_meshes[mesh_index]:
            p = e["pos"] @ lin.T + m[:3, 3]
            tri = list(e["tri"])
            if np.linalg.det(lin) < 0:
                for t in range(0, len(tri), 3):
                    tri[t + 1], tri[t + 2] = tri[t + 2], tri[t + 1]
            n = []
            if e["nrm"] is not None:
                nn = e["nrm"] @ np.linalg.inv(lin)
                nn = nn / np.linalg.norm(nn, axis=1, keepdims=True)
                n = nn.astype(np.float32).reshape(-1).tolist()
            prims.append({
                "name": name,
                "positions": p.astype(np.float32).reshape(-1).tolist(),
                "normals": n,
                "uvs": [] if e["uv"] is None else np.asarray(e["uv"], np.float32).reshape(-1).tolist(),
                "indices": [int(i) for i in tri],
                "material": e["material"],
            })
    expected = {
        "primitives": prims,
        "materials": [
            {"name": "painted", "base": [0.9, 0.8, 0.7, 1.0], "metallic": 0.25, "roughness": 0.6,
             "emissive": [0.0, 0.0, 0.0], "base_color_image": 0, "double_sided": False,
             "alpha_mode": "OPAQUE"},
            {"name": "plain", "base": [0.2, 0.4, 0.6, 0.5], "metallic": 1.0, "roughness": 1.0,
             "emissive": [0.1, 0.2, 0.3], "base_color_image": -1, "double_sided": True,
             "alpha_mode": "BLEND"},
        ],
        "image_bytes": len(png),
        "image_pixels": pix.reshape(-1).tolist(),
        "image_size": [4, 2],
    }
    return gltf, bytes(b.bin), png, expected


def write_glb(path: Path, gltf: dict, bin_data: bytes):
    js = json.dumps(gltf, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    bin_data = bin_data + b"\0" * (-len(bin_data) % 4)
    total = 12 + 8 + len(js) + 8 + len(bin_data)
    with open(path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, total))
        f.write(struct.pack("<II", len(js), 0x4E4F534A) + js)
        f.write(struct.pack("<II", len(bin_data), 0x004E4942) + bin_data)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    gltf, bin_data, png, expected = build()

    write_glb(out / "fixture.glb", gltf, bin_data)

    # The same scene with side files: the image leaves the buffer for a .png
    # whose name needs percent-decoding.
    side = json.loads(json.dumps(gltf))
    side["buffers"] = [{"byteLength": len(bin_data), "uri": "fixture.bin"}]
    side["images"] = [{"name": "eight_colours", "uri": "eight%20colours.png"}]
    (out / "fixture.bin").write_bytes(bin_data)
    (out / "eight colours.png").write_bytes(png)
    (out / "fixture.gltf").write_text(json.dumps(side, indent=1))

    # And with everything inline.
    inline = json.loads(json.dumps(gltf))
    inline["buffers"] = [{
        "byteLength": len(bin_data),
        "uri": "data:application/octet-stream;base64," + base64.b64encode(bin_data).decode(),
    }]
    inline["images"] = [{
        "name": "eight_colours",
        "uri": "data:image/png;base64," + base64.b64encode(png).decode(),
    }]
    (out / "fixture_inline.gltf").write_text(json.dumps(inline))

    # The side-file scene with data maps: an image read as metallic-roughness
    # by both materials, as occlusion too by the second only, and a normal map.
    # Its red channel is NOT 255, so an importer that hands it to a reader of
    # occlusion-in-red for the first material darkens what glTF left unoccluded.
    rng = np.random.default_rng(7)
    orm_pix = rng.integers(10, 240, size=(2, 4, 3), dtype=np.uint8)
    nor_pix = rng.integers(100, 255, size=(2, 4, 3), dtype=np.uint8)
    Image.fromarray(orm_pix, "RGB").save(out / "orm.png")
    Image.fromarray(nor_pix, "RGB").save(out / "nor.png")
    maps = json.loads(json.dumps(side))
    maps["images"] += [{"uri": "orm.png"}, {"uri": "nor.png"}]
    maps["textures"] += [{"source": 1}, {"source": 2}]
    maps["materials"][0]["pbrMetallicRoughness"]["metallicRoughnessTexture"] = {"index": 1}
    maps["materials"][0]["normalTexture"] = {"index": 2}
    maps["materials"][1]["pbrMetallicRoughness"]["metallicRoughnessTexture"] = {"index": 1}
    maps["materials"][1]["occlusionTexture"] = {"index": 1}
    (out / "fixture_maps.gltf").write_text(json.dumps(maps, indent=1))
    expected["orm_pixels"] = orm_pix.reshape(-1).tolist()
    expected["nor_pixels"] = nor_pix.reshape(-1).tolist()

    # Three assets a reader must REFUSE, each for one named reason.
    sparse = json.loads(json.dumps(side))
    sparse["accessors"][0]["sparse"] = {
        "count": 1, "indices": {"bufferView": 0, "componentType": U16},
        "values": {"bufferView": 0},
    }
    (out / "refuse_sparse.gltf").write_text(json.dumps(sparse))
    draco = json.loads(json.dumps(side))
    draco["extensionsRequired"] = ["KHR_draco_mesh_compression"]
    draco["extensionsUsed"] = ["KHR_draco_mesh_compression"]
    (out / "refuse_draco.gltf").write_text(json.dumps(draco))
    short = json.loads(json.dumps(side))
    short["accessors"][0]["count"] = 4000
    (out / "refuse_overrun.gltf").write_text(json.dumps(short))

    (out / "expected.json").write_text(json.dumps(expected))
    print(f"wrote {out}: {len(expected['primitives'])} primitives, "
          f"{len(bin_data)} buffer bytes, {len(png)} image bytes")


if __name__ == "__main__":
    main()
