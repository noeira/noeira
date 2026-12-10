"""The camera tracer lights with the lights MuJoCo's classic renderer lights with.

    pixi run mojo run -I . tests/physics3d/test_tracer_ignores_point_and_image_lights.mojo

`render_gl3.c` (3.12.0): "ignore unsupported light types: mjLIGHT_POINT,
mjLIGHT_IMAGE". Measured on that runtime: a bright point light and an image
light each change `mujoco.Renderer`'s picture by exactly 0, and the same light
as a spot changes it by 191 levels of 255.

A scene carries such lights for the physically based window
(`ModelRenderer.set_pbr`: an image light is the sky's light there). Its
cameras must then see what they saw before. `build_visual_model` used to hand
both to the tracer as spot lights.

⚠ THE SPOT IS THE GUARD. "The picture did not change" is also what a light
that misses the scene gives; the same light as a spot must change it.
"""

from std.math import abs
from std.sys import exit

from noeira.math3d import Vec3 as Vec3Generic
from noeira.physics3d.fields import Data, Model, DynDims
from noeira.physics3d.kinematics.forward_kinematics import forward_kinematics
from noeira.physics3d.parser.full_parser import parse_xml_full
from noeira.physics3d.parser.runtime_load import dims_from_flat, build_model_runtime
from noeira.physics3d.raytrace.host_render import render_lane_cpu
from noeira.physics3d.raytrace.visual import build_visual_model
from noeira.physics3d.raytrace.visual_records import VIS_LIGHT_WORDS, LIGHT_IDX_ACTIVE

comptime DT = DType.float64
comptime W = 48
comptime H = 36

comptime HEAD = """
<mujoco model="light types">
  <asset>
    <texture name="env" type="cube" builtin="flat" rgb1="1 1 1" width="8" height="48"/>
  </asset>
  <worldbody>
    <light name="key" pos="0 0 3" dir="0 0 -1" diffuse="0.3 0.3 0.3"/>
"""

comptime TAIL = """
    <camera name="cam" pos="0 -2.2 1.1" xyaxes="1 0 0 0 0.45 0.9" fovy="60"/>
    <geom name="floor" type="plane" size="0 0 0.05" pos="0 0 -0.4" rgba="0.5 0.55 0.45 1"/>
    <geom name="ball" type="sphere" size="0.3" rgba="0.8 0.6 0.4 1"/>
    <body name="rider" pos="0.6 0.2 0.1">
      <freejoint/>
      <geom name="rider_geom" type="box" size="0.12 0.12 0.12" rgba="0.3 0.5 0.9 1"/>
    </body>
  </worldbody>
</mujoco>
"""


struct Shot(Movable):
    var rgb: List[Scalar[DT]]
    var active: List[Int]
    """`LIGHT_IDX_ACTIVE` of each row of the tracer's light table, the headlight first."""

    def __init__(out self, var rgb: List[Scalar[DT]], var active: List[Int]):
        self.rgb = rgb^
        self.active = active^


def _shot(extra: String) raises -> Shot:
    var xml = String(HEAD) + extra + String(TAIL)
    var fmd = parse_xml_full(xml, String("."))
    var dims = dims_from_flat(fmd, max_contacts=16)
    var m = Model[DT, DynDims](dims)
    build_model_runtime[DT](fmd, dims, m)
    var d = Data[DT, DynDims, 1](dims)
    d.qpos.data[0] = Scalar[DT](0.6)
    d.qpos.data[1] = Scalar[DT](0.2)
    d.qpos.data[2] = Scalar[DT](0.1)
    d.qpos.data[3] = Scalar[DT](1.0)
    forward_kinematics["cpu", DT, DynDims, 1](d, m)
    var vis = build_visual_model[DT, DynDims](fmd, m)
    var active = List[Int]()
    for li in range(vis.nlight):
        active.append(Int(vis.lights.data[li * VIS_LIGHT_WORDS + LIGHT_IDX_ACTIVE]))
    var rgb = List[Scalar[DT]]()
    var dep = List[Scalar[DT]]()
    var seg = List[Scalar[DT]]()
    var refl = List[Scalar[DT]]()
    render_lane_cpu[DT, DynDims, 1, False, True, 1](
        d, m, vis, 0, 0, W, H, Vec3Generic[DT](0.0, 0.0, 0.0), rgb, dep, seg, refl,
    )
    return Shot(rgb^, active^)


def _max_diff(a: List[Scalar[DT]], b: List[Scalar[DT]]) -> Float64:
    var worst = 0.0
    for i in range(len(a)):
        var dd = abs(Float64(a[i]) - Float64(b[i]))
        if dd > worst:
            worst = dd
    return worst


def _lit(a: List[Scalar[DT]]) -> Int:
    var n = 0
    for i in range(len(a) // 3):
        if Float64(a[i * 3]) + Float64(a[i * 3 + 1]) + Float64(a[i * 3 + 2]) > 0.05:
            n += 1
    return n


def check(mut fails: Int, name: String, ok: Bool, detail: String = ""):
    if ok:
        print("  PASS  " + name + "  " + detail)
    else:
        fails += 1
        print("  FAIL  " + name + "  " + detail)


def main() raises:
    var fails = 0
    print("camera tracer: point and image lights light nothing, as in MuJoCo's classic renderer")
    var base = _shot(String(""))
    var point = _shot(String("    <light name=\"p\" type=\"point\" pos=\"1 -1 1.5\" diffuse=\"0.9 0.9 0.9\"/>\n"))
    var image = _shot(String("    <light name=\"e\" type=\"image\" texture=\"env\" diffuse=\"0.9 0.9 0.9\"/>\n"))
    var spot = _shot(String("    <light name=\"s\" pos=\"1 -1 1.5\" dir=\"-1 1 -1.5\" diffuse=\"0.9 0.9 0.9\"/>\n"))
    var sun = _shot(String("    <light name=\"d\" type=\"directional\" dir=\"-1 1 -1.5\" diffuse=\"0.9 0.9 0.9\"/>\n"))

    var lit = _lit(base.rgb)
    check(fails, "0 the scene is in frame and lit", lit > W * H // 3, String(lit) + " of " + String(W * H) + " pixels")
    var ds = _max_diff(base.rgb, spot.rgb)
    var dd = _max_diff(base.rgb, sun.rgb)
    var dp = _max_diff(base.rgb, point.rgb)
    var di = _max_diff(base.rgb, image.rgb)
    check(fails, "1 a second SPOT light changes the picture (the guard)", ds > 0.1, "max change " + String(ds))
    check(fails, "2 a DIRECTIONAL light changes the picture", dd > 0.1, "max change " + String(dd))
    check(fails, "3 a POINT light changes nothing", dp == 0.0, "max change " + String(dp))
    check(fails, "4 an IMAGE light changes nothing", di == 0.0, "max change " + String(di))
    # the row stays, off: a light's index in the table is its index in the model (+1 for the headlight)
    check(fails, "5 the point light keeps its row, off",
          len(point.active) == 3 and point.active[1] == 1 and point.active[2] == 0)
    check(fails, "6 the image light keeps its row, off",
          len(image.active) == 3 and image.active[1] == 1 and image.active[2] == 0)
    check(fails, "7 the spot's row is on", len(spot.active) == 3 and spot.active[2] == 1)
    if fails > 0:
        print(String(fails) + " FAILED")
        exit(1)
    print("all passed")
