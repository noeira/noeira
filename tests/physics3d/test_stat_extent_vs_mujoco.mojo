"""`model_stat_extent` against `mjModel.stat.extent`.

    pixi run mojo run -I . tests/physics3d/test_stat_extent_vs_mujoco.mojo

The extent sets how far the physically based window draws an infinite plane
under a sky (`0.7 * zfar * extent`, MuJoCo's Filament path), so it is MuJoCo's
number or the horizon is somewhere else.

The fixtures cover what the rule distinguishes: bodies of primitives, bodies of
meshes (their bound is the mesh's own), an infinite plane (0.01, not its
broad-phase sentinel), sites, and one small free body, where the mean body size
and not the bounding box decides.

⚠ A model that writes `<statistic extent=>` reports THAT number, which this
function does not compute; none of the fixtures does (checked below).
"""

from std.math import abs
from std.python import Python
from std.sys import exit

from noeira.physics3d.fields import Model, DynDims
from noeira.physics3d.model.stat_extent import model_stat_extent
from noeira.physics3d.parser.expander import expand_mjcf
from noeira.physics3d.parser.full_parser import parse_xml_full
from noeira.physics3d.parser.runtime_load import read_model_source, dims_from_flat, build_model_runtime

comptime DT = DType.float64


def _ours(path: String) raises -> Float64:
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
    return model_stat_extent[DT, DynDims](m, fmd)


def main() raises:
    var mujoco = Python.import_module("mujoco")
    var builtins = Python.import_module("builtins")
    var os = Python.import_module("os")
    var tempfile = Python.import_module("tempfile")
    var fails = 0

    var paths = List[String]()
    paths.append(String("noeira/envs/dm_control/assets/cheetah.xml"))
    paths.append(String("noeira/envs/dm_control/assets/humanoid.xml"))
    paths.append(String("noeira/envs/half_cheetah/assets/half_cheetah.xml"))
    paths.append(String("noeira/envs/robots/assets/unitree_g1_mjlab.xml"))
    paths.append(String("noeira/envs/robots/assets/unitree_g1.xml"))
    paths.append(String("noeira/envs/robots/assets/so_arm101.xml"))
    paths.append(String("noeira/tasks/scenes/so101_tower.xml"))

    # one small free body over an infinite plane: the box is the plane's 0.01
    # and the body, and twice the mean body size is larger than it
    var d = String(tempfile.mkdtemp())
    var small = d + "/small.xml"
    var f = builtins.open(small, "w")
    _ = f.write(
        "<mujoco><worldbody><geom type='plane' size='0 0 .01'/>"
        "<site name='s' pos='0.02 0 0.3'/>"
        "<body pos='0 0 0.3'><freejoint/><geom type='capsule' size='.05 .2' euler='30 40 0'/></body>"
        "</worldbody></mujoco>"
    )
    _ = f.close()
    paths.append(small)
    # a finite plane, far from the bodies: a tenth of its larger half-size
    var wide = d + "/wide.xml"
    var g = builtins.open(wide, "w")
    _ = g.write(
        "<mujoco><worldbody><geom type='plane' size='6 3 .01' pos='2 0 0'/>"
        "<body pos='0 0 0.5'><joint type='hinge' axis='0 1 0' pos='0 0 0.2'/><geom type='box' size='.1 .2 .3'/>"
        "<body pos='0.4 0 0' euler='0 0 45'><joint type='slide' axis='1 0 0'/><geom type='ellipsoid' size='.1 .3 .05' pos='0.2 0 0'/></body>"
        "</body></worldbody></mujoco>"
    )
    _ = g.close()
    paths.append(wide)

    print("model_stat_extent vs mjModel.stat.extent (MuJoCo ", String(mujoco.__version__), ")")
    for i in range(len(paths)):
        var mm = mujoco.MjModel.from_xml_path(paths[i])
        var want = Float64(py=mm.stat.extent)
        var got = _ours(paths[i])
        var rel = abs(got - want) / want
        var ok = rel < 1e-6
        if not ok:
            fails += 1
        var tag = String("PASS") if ok else String("FAIL")
        print("  ", tag, " ", paths[i], "  ours ", got, "  MuJoCo ", want, "  rel ", rel)
    _ = os.remove(small)
    _ = os.remove(wide)
    if fails > 0:
        print(String(fails) + " FAILED")
        exit(1)
    print("all passed")
