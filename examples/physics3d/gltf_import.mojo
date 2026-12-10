"""Import a glTF asset (`.gltf` / `.glb`) as MJCF + OBJ + PNG.

    pixi run mojo build -I . -o build/gltf_import examples/physics3d/gltf_import.mojo
    pixi run ./build/gltf_import desk.glb assets/desk --name desk --origin base

    assets/desk/desk.xml         visual geoms in one body, ready for <include>,
                                 <attach>, or `render_shot` on its own
    assets/desk/desk_0.obj ...   one mesh per glTF primitive
    assets/desk/desk_tex0.png    base colour textures

Options:

    --name N          the model, body, mesh and file prefix (default: the input's stem)
    --scale S         multiply every position (default 1; glTF is in metres)
    --origin base     put the origin at the middle of the footprint, on the
                      lowest point (default `asis`: the asset's own origin)
    --colorspace C    `linear` (default), `srgb` or `auto`: what the
                      `<texture>` says of the base colour images
    --y-up            keep glTF's +Y up instead of turning the asset +Z up
    --no-maps         leave out the metallic-roughness and normal maps
    --group G         the visual geoms' group (default 2)

Run it through `pixi run`: a JPEG texture is re-encoded with `ffmpeg`.

The output is VISUAL ONLY (`contype="0" conaffinity="0"`). What the robot
collides with stays primitives written by hand, as everywhere else here.
See `noeira/io/gltf.mojo` for what is read and what is refused, and
`noeira/io/gltf_mjcf.mojo` for how it is written.
"""

from std.sys import argv

from noeira.io.gltf import load_gltf
from noeira.io.gltf_mjcf import (
    COLORSPACE_AUTO,
    COLORSPACE_LINEAR,
    COLORSPACE_SRGB,
    GltfImportOptions,
    ORIGIN_AS_IS,
    ORIGIN_BASE,
    write_gltf_as_mjcf,
)


comptime USAGE = (
    "usage: gltf_import IN.gltf|IN.glb OUT_DIR [--name N] [--scale S]"
    " [--origin asis|base] [--colorspace linear|srgb|auto] [--y-up] [--no-maps] [--group G]"
)


def _stem(path: String) -> String:
    var b = path.as_bytes()
    var n = path.byte_length()
    var start = 0
    var dot = n
    for i in range(n):
        if Int(b[i]) == 0x2F:
            start = i + 1
            dot = n
        elif Int(b[i]) == 0x2E:
            dot = i
    if dot <= start:
        dot = n
    return String(path[byte=start:dot])


def main() raises:
    var args = argv()
    if len(args) < 3:
        print(USAGE)
        raise Error("gltf_import: an input file and an output directory are required")
    var src = String(args[1])
    var out_dir = String(args[2])
    var name = _stem(src)
    var opts = GltfImportOptions()
    var z_up = True
    var i = 3
    while i < len(args):
        var a = String(args[i])
        if a == "--y-up":
            z_up = False
            i += 1
            continue
        if a == "--no-maps":
            opts.maps = False
            i += 1
            continue
        if i + 1 >= len(args):
            print(USAGE)
            raise Error("gltf_import: " + a + " needs a value")
        var v = String(args[i + 1])
        if a == "--name":
            name = v
        elif a == "--scale":
            opts.scale = Float64(v)
            if opts.scale <= 0.0:
                raise Error("gltf_import: --scale must be positive")
        elif a == "--origin":
            if v == "base":
                opts.origin = ORIGIN_BASE
            elif v == "asis":
                opts.origin = ORIGIN_AS_IS
            else:
                raise Error("gltf_import: --origin is asis or base, not '" + v + "'")
        elif a == "--colorspace":
            if v == "linear":
                opts.colorspace = COLORSPACE_LINEAR
            elif v == "srgb":
                opts.colorspace = COLORSPACE_SRGB
            elif v == "auto":
                opts.colorspace = COLORSPACE_AUTO
            else:
                raise Error("gltf_import: --colorspace is linear, srgb or auto, not '" + v + "'")
        elif a == "--group":
            opts.group = Int(v)
        else:
            print(USAGE)
            raise Error("gltf_import: unknown option " + a)
        i += 2

    var scene = load_gltf(src, z_up)
    var report = write_gltf_as_mjcf(scene, out_dir, name, opts, _stem(src))

    print(report.xml_path)
    print(
        " ", report.meshes, "meshes,", report.triangles, "triangles,",
        report.vertices, "vertices,", report.textures, "textures",
    )
    if report.normals_built > 0:
        print(" ", report.normals_built, "meshes had no normals: built here, as MuJoCo builds them")
    print(
        "  box: x", Float32(report.min_x), "to", Float32(report.max_x), "| y",
        Float32(report.min_y), "to", Float32(report.max_y), "| z",
        Float32(report.min_z), "to", Float32(report.max_z),
    )
    for k in range(len(scene.notes)):
        print("  note:", scene.notes[k])
