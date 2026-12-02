"""A soft block, or a towel, dropped on a box and a floor, simulated and drawn by this engine alone.

    pixi run mojo build -I . -o build/flex_drop examples/physics3d/flex_drop.mojo
    build/flex_drop [MODEL.xml | --towel | --d0] [--steps 1500] [--substeps 5] [--record] [--shot-at STEP] [--size 1280 720]

The model is MJCF with a `<flexcomp type="grid" dim="3" dof="trilinear">` (or `"quadratic"`), or a
`<flexcomp type="grid" dim="2">` (a shell, one body per vertex): the loader compiles it (`parser/flexcomp.mojo`,
`parser/flexcomp_shell.mojo`), the step is `discrete` with the flex's stiffness in its metric and its contacts
with the plane and the box (`flex/`), and the surface drawn is the flex's shell on this frame's vertices
(`Renderer3D.draw_soft_mesh`); a 2D flex's triangles are drawn on both sides. Without MODEL.xml a built-in
scene is used: a soft block (Young 3e3, 4x3x3 cells) dropped across a step and a post, which it squashes
against, slides off and comes to rest beside; with `--towel`, a towel (20 x 20 vertices, membrane and
bending) dropped over a box, which it drapes; with `--d0`, D0's task: the SO-101 pinches the near corner of a
14 cm towel (15 x 15, self-collision on) and folds it over, the arm's servos following D0's script, whose joint
targets `tests/physics3d/d0_fold_ref.py` computes once (IK by MuJoCo, in Python; run from the repo root). The
physics and the drawing are this engine's. One solve for the whole scene: MuJoCo's own run solves the arm and
the towel as separate islands, and only that run releases the towel at the end (D4 notes, step 7e).

`--record` writes `recording_0.mp4` in the working directory (the renderer's recorder, through `ffmpeg`);
`--shot-at STEP` writes `screenshot_0.jpg` at that step. It opens an SDL3 window: the laptop, not a headless box.
"""

from std.sys import argv
from std.python import Python, PythonObject

from noeira.math3d import Vec3 as Vec3G, Quat as QuatG
from noeira.physics3d.fields import Data, Model, DynDims
from noeira.physics3d.types import ConeType
from noeira.physics3d.kinematics.forward_kinematics import forward_kinematics
from noeira.physics3d.model.model_renderer import ModelRenderer
from noeira.physics3d.parser.expander import expand_mjcf, flexcomps_of_mjcf
from noeira.physics3d.parser.flexcomp import compile_flexcomp, FlexGrid
from noeira.physics3d.parser.full_parser import parse_xml_full
from noeira.physics3d.parser.model_def_from_xml import RfOnlyModelDef
from noeira.physics3d.parser.render_fields import RenderFields, build_render_fields
from noeira.physics3d.parser.runtime_load import (
    dims_from_flat, build_model_runtime, spec_fields_runtime, read_model_source,
)
from noeira.physics3d.integrator.euler import EulerIntegrator
from noeira.physics3d.dynamics.actuation import apply_actions_fields
from noeira.physics3d.flex import FlexWorld, add_flexes, flex_interp_vertices
from noeira.render import Color
from noeira.physics3d.gpu.constants import MODEL_META_IDX_TIMESTEP

comptime DT = DType.float64
comptime S = Scalar[DT]
comptime Vec3 = Vec3G[DT]
comptime Quat = QuatG[DT]

comptime SCENE = String("""<mujoco model="flex drop">
  <option timestep="2e-3" integrator="discrete" solver="Newton" cone="elliptic"/>
  <worldbody>
    <light pos="0.6 -0.8 2.2" dir="-0.3 0.4 -1"/>
    <geom name="floor" type="plane" size="3 3 .1" rgba=".85 .85 .82 1" friction="0.8 0.01 0.001"/>
    <geom name="step" type="box" size=".12 .18 .08" pos="0.1 -0.03 0.08" euler="0 0 25" rgba=".8 .45 .3 1" friction="0.8 0.01 0.001"/>
    <geom name="post" type="cylinder" size=".04 .12" pos="-0.12 0.05 0.12" rgba=".35 .6 .4 1" friction="0.8 0.01 0.001"/>
    <flexcomp type="grid" count="9 7 7" spacing=".04 .04 .04" pos="0 0 0.7" dim="3" radius=".004" mass="2" name="block" dof="trilinear" cellcount="4 3 3">
      <elasticity young="3e3" poisson="0.3" damping="0.02"/>
      <contact selfcollide="none" friction="0.9 0.005 0.0001"/>
    </flexcomp>
  </worldbody>
</mujoco>
""")

comptime TOWEL = String("""<mujoco model="towel drop">
  <option timestep="2e-3" integrator="discrete" solver="Newton" cone="elliptic"/>
  <worldbody>
    <light pos="0.6 -0.8 2.2" dir="-0.3 0.4 -1"/>
    <geom name="floor" type="plane" size="3 3 .1" rgba=".85 .85 .82 1" friction="0.8 0.01 0.001"/>
    <geom name="box" type="box" size=".08 .08 .08" pos="0 0 0.08" euler="0 0 20" rgba=".8 .45 .3 1" friction="0.8 0.01 0.001"/>
    <flexcomp type="grid" count="20 20 1" spacing=".02 .02 .02" pos="0.03 -0.02 0.3" dim="2" radius=".003" mass="0.1" name="towel">
      <elasticity young="1e5" poisson="0.3" thickness="1e-3" damping="1e-3" elastic2d="both"/>
      <contact selfcollide="none" friction="0.9 0.005 0.0001"/>
    </flexcomp>
  </worldbody>
</mujoco>
""")


def main() raises:
    var args = argv()
    var path = String("")
    var steps = 1500
    var substeps = 5
    var record = False
    var towel = False
    var d0 = False
    var steps_given = False
    var shot_at = -1
    var width = 1280
    var height = 720
    var i = 1
    while i < len(args):
        var s = String(args[i])
        if s == "--steps" and i + 1 < len(args):
            steps = Int(String(args[i + 1]))
            steps_given = True
            i += 2
        elif s == "--substeps" and i + 1 < len(args):
            substeps = Int(String(args[i + 1]))
            i += 2
        elif s == "--towel":
            towel = True
            i += 1
        elif s == "--d0":
            d0 = True
            i += 1
        elif s == "--record":
            record = True
            i += 1
        elif s == "--shot-at" and i + 1 < len(args):
            shot_at = Int(String(args[i + 1]))
            i += 2
        elif s == "--size" and i + 2 < len(args):
            width = Int(String(args[i + 1]))
            height = Int(String(args[i + 2]))
            i += 3
        elif path.byte_length() == 0 and s.byte_length() > 0 and String(s[byte = 0 : 1]) != "-":
            path = s
            i += 1
        else:
            raise Error("flex_drop: unknown or incomplete argument " + s)

    var text = TOWEL if towel else SCENE
    var base = String(".")
    # D0: the scene and the script's joint targets, from the reference
    var mujoco = Python.none()
    var d0r = Python.none()
    var ts = Python.none()
    var qs = Python.none()
    var q_start = Python.none()
    if d0:
        var sys = Python.import_module("sys")
        sys.path.insert(0, "tests/physics3d")
        d0r = Python.import_module("d0_fold_ref")
        mujoco = Python.import_module("mujoco")
        text = String(py=d0r.scene_xml(1e-6, 100))
        # D0's lights and desk colour, for the drawing only (no physics in them)
        var desk = String('<geom name="desk"')
        if text.count(desk) != 1:
            raise Error("flex_drop: D0's desk is not where it is expected")
        text = text.replace(desk, String('<light pos="0 0 2" dir="0.15 0.2 -1" directional="true"/>')
            + '<light pos="0.6 -0.6 1.0" dir="-0.5 0.5 -1"/>' + desk + ' rgba=".72 .66 .56 1"')
        var mm = mujoco.MjModel.from_xml_string(text)
        var md = mujoco.MjData(mm)
        var tq = d0r.targets(mm)
        ts = tq[0]
        qs = tq[1]
        for j in range(6):
            md.qpos[j] = qs[0][j]
        mujoco.mj_forward(mm, md)
        q_start = md.qpos.tolist()
        if not steps_given:
            steps = Int(Float64(py=d0r.T_END) / Float64(py=mm.opt.timestep))
    if path.byte_length() > 0:
        # ⚠ THE RAW TEXT: `read_model_source` returns it already expanded,
        # its `<flexcomp>` turned into node bodies, and the flex itself is
        # then built from nothing (`flexcomps_of_mjcf` needs the element)
        var src = read_model_source(path)
        text = open(path, "r").read()
        base = src[1]
    var flat = expand_mjcf(text, base)
    var fmd = parse_xml_full(flat, base)
    var dims = dims_from_flat(fmd, max_contacts=2048, nmesh_verts=20000 if d0 else 8)
    var m = Model[DT, DynDims](dims)
    build_model_runtime[DT](fmd, dims, m)
    var sf = spec_fields_runtime[DT](fmd, dims, m)
    var d = Data[DT, DynDims, 1](dims)
    var nq = dims.get_nq()
    var nv = dims.get_nv()
    for q in range(nq):
        d.qpos.data[q] = sf.qpos0.data[q]
    if d0:
        for q in range(nq):
            d.qpos.data[q] = S(Float64(py=q_start[q]))
    var act = List[S](length=dims.get_nact() if dims.get_nact() > 0 else 1, fill=S(0))
    var h = Float64(m.meta.data[MODEL_META_IDX_TIMESTEP])

    var integ = EulerIntegrator[
        DT, DynDims, ConeType.ELLIPTIC, 1, "newton", MAX_CONDIM=3, NOSLIP_ITER=0,
        CRBA_TREEWALK=True, FLEX=FlexWorld[DT], DISCRETE=True,
    ](dims)
    var specs = flexcomps_of_mjcf(text, base)
    if len(specs) == 0:
        raise Error("flex_drop: the model has no <flexcomp>")
    add_flexes[DT, DynDims](integ.flex, specs, fmd, m, dims)
    # the volumes' grids, in `integ.flex.flexes` order; the shells are
    # `integ.flex.shells`, in theirs (`add_flexes` keeps the specs' order)
    var grids = List[FlexGrid[DT]]()
    for k in range(len(specs)):
        if specs[k].dim == 3:
            grids.append(compile_flexcomp[DT](specs[k]))

    var rf = build_render_fields(fmd, flat, base)
    var renderer = ModelRenderer[RfOnlyModelDef](
        width=width, height=height, visual_radius_scale=1.0, show_velocity=False,
        title=String("flex_drop"), adopt_rf=Optional[RenderFields](rf.copy()),
    )
    renderer.init(None)
    renderer.set_show_hud(False)
    if d0:
        # D0's video's view (lookat (0.22, 0, 0.04), azimuth 62, elevation -24), closer
        renderer.set_free_camera(Vec3(0.057, -0.307, 0.195), Vec3(0.22, 0.0, 0.04))
    elif towel:
        renderer.set_free_camera(Vec3(0.42, -0.5, 0.36), Vec3(0.0, 0.0, 0.07))
    else:
        renderer.set_free_camera(Vec3(1.15, -1.25, 0.75), Vec3(0.05, 0.0, 0.2))
    if record:
        renderer.toggle_recording()

    var nbody = dims.get_nbody()
    var step = 0
    print("flex_drop: nv", nv, "| flexes", len(specs), "| steps", steps, "x", substeps)
    while renderer.is_open() and step < steps:
        if renderer.check_quit():
            break
        for _ in range(substeps):
            for q in range(nv):
                d.qfrc.data[q] = S(0)
            if d0:
                var c = d0r.ctrl(Float64(step) * h, ts, qs)
                var ctrl = List[Float64]()
                for j in range(6):
                    ctrl.append(Float64(py=c[j]))
                apply_actions_fields[DT](sf, d, ctrl, act, fmd.timestep)
            integ.flex.apply_passive[DynDims, 1](d)
            integ.step["cpu"](d, m)
            step += 1
        forward_kinematics["cpu", DT, DynDims, 1](d, m)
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
        # this frame's vertices of each flex, from its nodes
        for k in range(len(integ.flex.shells)):
            ref sh = integ.flex.shells[k]
            var nvert = sh.shell.nvert
            var pos = List[Float32](capacity=3 * nvert)
            for v in range(nvert):
                for r in range(3):
                    var q = Float64(d.qpos.data[sh.qadr[v] + r]) if sh.qadr[v] >= 0 else 0.0  # pinned: at rest
                    pos.append(Float32(Float64(sh.vert0[3 * v + r]) + q))
            # both sides: each triangle once per winding (the solid pass
            # culls back faces)
            var tris = List[Int](capacity=2 * len(sh.shell.elem))
            for t in range(len(sh.shell.elem) // 3):
                tris.append(sh.shell.elem[3 * t])
                tris.append(sh.shell.elem[3 * t + 1])
                tris.append(sh.shell.elem[3 * t + 2])
                tris.append(sh.shell.elem[3 * t])
                tris.append(sh.shell.elem[3 * t + 2])
                tris.append(sh.shell.elem[3 * t + 1])
            renderer.set_soft_mesh(String("shell_") + String(k), pos, tris, Color(90, 150, 215, 255))
        for k in range(len(grids)):
            var nn = len(grids[k].node_mass)
            var xn = List[S](length=3 * nn, fill=S(0))
            for n in range(nn):
                var qa = integ.flex.flexes[k].nodes.qadr[n]
                for r in range(3):
                    xn[3 * n + r] = grids[k].node[3 * n + r] + S(Float64(d.qpos.data[qa + r]))
            var nvert = len(grids[k].vertcell)
            var vx = List[S](length=3 * nvert, fill=S(0))
            flex_interp_vertices[DT](
                grids[k].order, grids[k].cx, grids[k].cy, grids[k].cz, grids[k].vert0, grids[k].vertcell, xn, vx,
            )
            var pos = List[Float32](capacity=3 * nvert)
            for v in range(3 * nvert):
                pos.append(Float32(Float64(vx[v])))
            renderer.set_soft_mesh(String("flex_") + String(k), pos, grids[k].shell, Color(90, 150, 215, 255))
        if shot_at >= 0 and step >= shot_at:
            renderer.request_screenshot()
            shot_at = -1
        renderer.render(positions, quats)
    if record:
        renderer.toggle_recording()
    renderer.close()
    print("flex_drop: done at step", step)
