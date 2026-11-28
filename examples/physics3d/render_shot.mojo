"""One frame of any MJCF through the viewer's renderer, saved: the picture a rendering change is judged on.

    pixi run mojo build -I . -o build/render_shot examples/physics3d/render_shot.mojo
    build/render_shot MODEL.xml [--cam-free ex ey ez tx ty tz | --cam INDEX]
                                [--qpos FILE ROW SKIP] [--frames 8] [--size 1280 720] [--hud] [--pbr]

`--qpos FILE ROW SKIP` poses the model from row ROW of a tab-separated file, after SKIP leading columns
(`room_carry_check --dump` writes step, phase, then the scene's qpos: SKIP 2). Without it the model is at `qpos0`.
`--cam-free` puts the free camera at an exact eye and target, the pose a `mujoco.Renderer` free camera converts to;
`--cam INDEX` takes one of the model's cameras. Neither: the free camera's own 3/4 view.

Runtime dims, no physics: parse, forward kinematics, draw (`ModelRenderer` on adopted `RenderFields`, as the studio).
One binary for every file, about the studio's build time.

⚠ THE FILE IS `screenshot_0.jpg` IN THE WORKING DIRECTORY (`Renderer3D` names it). This tool refuses to start when
that file exists; move the picture away after each run.
⚠ It opens an SDL3 window for the frames it draws: the laptop, not a headless box.
"""

from std.pathlib import Path
from std.sys import argv

from noeira.math3d import Vec3 as Vec3G, Quat as QuatG
from noeira.physics3d.fields import Data, Model, DynDims
from noeira.physics3d.kinematics.forward_kinematics import forward_kinematics
from noeira.physics3d.kinematics.mocap import reset_mocap_from_model
from noeira.physics3d.model.model_renderer import ModelRenderer
from noeira.physics3d.model.stat_extent import model_stat_extent
from noeira.physics3d.parser.expander import expand_mjcf
from noeira.physics3d.parser.full_parser import parse_xml_full
from noeira.physics3d.parser.model_def_from_xml import RfOnlyModelDef
from noeira.physics3d.parser.render_fields import RenderFields, build_render_fields
from noeira.physics3d.parser.runtime_load import (
    dims_from_flat, build_model_runtime, spec_fields_runtime, read_model_source,
)

comptime DT = DType.float64
comptime Vec3 = Vec3G[DT]
comptime Quat = QuatG[DT]

comptime SHOT: StaticString = "screenshot_0.jpg"


def _row(path: String, row: Int, skip: Int, n: Int) raises -> List[Float64]:
    """`n` numbers of line `row` of a tab-separated file, after `skip` columns."""
    var text = open(path, "r").read()
    var lines = text.split("\n")
    if row < 0 or row >= len(lines):
        raise Error("render_shot: " + path + " has no row " + String(row))
    var cols = lines[row].split("\t")
    if len(cols) < skip + n:
        raise Error("render_shot: row " + String(row) + " of " + path + " has " + String(len(cols))
                    + " columns, the model needs " + String(skip + n))
    var out = List[Float64]()
    for i in range(n):
        out.append(Float64(String(cols[skip + i])))
    return out^


def main() raises:
    var args = argv()
    if len(args) < 2:
        raise Error("render_shot MODEL.xml [--cam-free ex ey ez tx ty tz | --cam INDEX] [--qpos FILE ROW SKIP]"
                    + " [--frames N] [--size W H] [--hud] [--pbr]")
    var path = String(args[1])
    var cam_free = List[Float64]()
    var cam_index = -1
    var qpos_file = String("")
    var qpos_row = 0
    var qpos_skip = 0
    var frames = 8
    var width = 1280
    var height = 720
    var hud = False
    var pbr = False
    var i = 2
    while i < len(args):
        var s = String(args[i])
        if s == "--cam-free" and i + 6 < len(args):
            for k in range(6):
                cam_free.append(Float64(String(args[i + 1 + k])))
            i += 7
        elif s == "--cam" and i + 1 < len(args):
            cam_index = Int(String(args[i + 1]))
            i += 2
        elif s == "--qpos" and i + 3 < len(args):
            qpos_file = String(args[i + 1])
            qpos_row = Int(String(args[i + 2]))
            qpos_skip = Int(String(args[i + 3]))
            i += 4
        elif s == "--frames" and i + 1 < len(args):
            frames = Int(String(args[i + 1]))
            i += 2
        elif s == "--size" and i + 2 < len(args):
            width = Int(String(args[i + 1]))
            height = Int(String(args[i + 2]))
            i += 3
        elif s == "--hud":
            hud = True
            i += 1
        elif s == "--pbr":
            pbr = True
            i += 1
        else:
            raise Error("render_shot: unknown or incomplete argument " + s)
    if Path(String(SHOT)).exists():
        raise Error("render_shot: " + String(SHOT) + " exists in the working directory; move it away first")

    var src = read_model_source(path)
    var flat = expand_mjcf(src[0], src[1])
    var fmd = parse_xml_full(flat, src[1])
    # the mesh vertex budget is known only inside the builder, which raises with the number it needs
    var verts = 0
    var dims = dims_from_flat(fmd, max_contacts=16, nmesh_verts=verts)
    var m = Model[DT, DynDims](dims)
    var tries = 0
    while True:
        try:
            build_model_runtime[DT](fmd, dims, m)
            break
        except e:
            if String(e).find("mesh vertex capacity") == -1:
                raise e
            tries += 1
            if tries > 24:
                raise e
            verts = 4096 if verts == 0 else verts * 2
            dims = dims_from_flat(fmd, max_contacts=16, nmesh_verts=verts)
            m = Model[DT, DynDims](dims)
    var sf = spec_fields_runtime[DT](fmd, dims, m)
    var d = Data[DT, DynDims, 1](dims)
    _ = reset_mocap_from_model[DT, DynDims, 1](m, d)
    var nq = dims.get_nq()
    for q in range(nq):
        d.qpos.data[q] = sf.qpos0.data[q]
    if qpos_file.byte_length() > 0:
        var row = _row(qpos_file, qpos_row, qpos_skip, nq)
        for q in range(nq):
            d.qpos.data[q] = Scalar[DT](row[q])
    forward_kinematics["cpu", DT, DynDims, 1](d, m)

    var nbody = dims.get_nbody()
    var positions = List[Vec3]()
    var quats = List[Quat]()
    for b in range(nbody):
        positions.append(Vec3(
            Float64(d.xpos.data[b * 3 + 0]), Float64(d.xpos.data[b * 3 + 1]), Float64(d.xpos.data[b * 3 + 2]),
        ))
        quats.append(Quat(
            Float64(d.xquat.data[b * 4 + 3]), Float64(d.xquat.data[b * 4 + 0]),
            Float64(d.xquat.data[b * 4 + 1]), Float64(d.xquat.data[b * 4 + 2]),
        ))

    var rf = build_render_fields(fmd, flat, src[1])
    var renderer = ModelRenderer[RfOnlyModelDef](
        width=width, height=height, visual_radius_scale=1.0, show_velocity=False,
        title=String("render_shot"), adopt_rf=Optional[RenderFields](rf.copy()),
    )
    renderer.init(None)
    renderer.set_show_hud(hud)
    renderer.set_pbr(pbr, 0.0, model_stat_extent[DT, DynDims](m, fmd) if pbr else 0.0)
    if len(cam_free) == 6:
        renderer.set_free_camera(
            Vec3(cam_free[0], cam_free[1], cam_free[2]), Vec3(cam_free[3], cam_free[4], cam_free[5]),
        )
    elif cam_index >= 0:
        if cam_index >= renderer.n_cameras():
            raise Error("render_shot: the model has " + String(renderer.n_cameras()) + " cameras")
    else:
        renderer.request_free_camera()

    print("render_shot:", path, "| nq", nq, "| bodies", nbody, "| cameras", renderer.n_cameras())
    var frame = 0
    while renderer.is_open() and frame <= frames:
        # the quit poll resets a camera request, so the camera is asked for after it
        if renderer.check_quit():
            break
        if cam_index >= 0:
            renderer.request_camera(cam_index)
        if frame == frames:
            renderer.request_screenshot()
        renderer.render(positions, quats)
        frame += 1
    renderer.close()
    if not Path(String(SHOT)).exists():
        raise Error("render_shot: no picture was written")
    print("render_shot: wrote", String(SHOT))
