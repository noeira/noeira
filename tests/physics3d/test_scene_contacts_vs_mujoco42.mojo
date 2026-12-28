"""Whole scenes' contacts against MuJoCo 4.2's: the G1 with its mesh collision,
Meta-World's sawyer, dm_control's Jaco with two bricks.

The pose sweeps (`test_convex_manifold_vs_mujoco42.mojo`) have one pair each.
Here the pairs are the robots' own, with their hulls and their filters, at the
poses of a MuJoCo rollout. What counts as equal is in `scene_contacts_ref.py`.

Needs qhull's hulls (`pixi run build-qhull`): with the fallback hull four of
the G1's contacts move by up to 2 mm.

SKIPPED under MuJoCo 4.0 and 4.1, which have other manifolds.

    pixi run mojo run -I . tests/physics3d/test_scene_contacts_vs_mujoco42.mojo
"""

from std.python import Python, PythonObject
from std.testing import assert_equal, assert_true, TestSuite

from noeira.physics3d.collision.contact_detection import detect_contacts
from noeira.physics3d.collision.qhull_native import qhull_shim_available
from noeira.physics3d.fields import Data, Model, DynDims
from noeira.physics3d.gpu.constants import (
    META_IDX_NUM_CONTACTS, CONTACT_SIZE, CONTACT_IDX_BODY_A,
    CONTACT_IDX_BODY_B, CONTACT_IDX_POS_X, CONTACT_IDX_DIST, CONTACT_IDX_NX,
    CONTACT_IDX_INCLUDEMARGIN,
)
from noeira.physics3d.kinematics.forward_kinematics import forward_kinematics
from noeira.physics3d.parser.expander import expand_mjcf
from noeira.physics3d.parser.full_parser import parse_xml_full
from noeira.physics3d.parser.runtime_load import (
    build_model_runtime, dims_from_flat, read_model_source,
)

comptime DT = DType.float64
comptime NSTATE = 16


def _scene(path: String, nmesh_verts: Int, least: Int) raises:
    var mujoco = Python.import_module("mujoco")
    var version = String(py=mujoco.__version__)
    if version.startswith("4.0.") or version.startswith("4.1."):
        print("  NOT COMPARED: MuJoCo", version, "has the manifolds of before 4.2")
        return
    assert_true(
        qhull_shim_available(), "no qhull shim: run `pixi run build-qhull`"
    )
    _ = Python.import_module("sys").path.insert(0, "tests/physics3d")
    var s = Python.import_module("scene_contacts_ref").Scene(path, NSTATE)

    var src = read_model_source(path)
    var fmd = parse_xml_full(expand_mjcf(src[0], src[1]), src[1])
    var dims = dims_from_flat(fmd, max_contacts=256, nmesh_verts=nmesh_verts)
    var m = Model[DT, DynDims](dims)
    build_model_runtime[DT](fmd, dims, m)
    var d = Data[DT, DynDims, 1](dims)
    assert_equal(dims.get_nq(), Int(py=s.m.nq))
    # The mocap bodies stay where the file has them.
    for b in range(dims.get_nbody()):
        var i = Int(py=s.m.body_mocapid[b])
        if i >= 0:
            for c in range(3):
                d.xpos.data[b * 3 + c] = Float64(py=s.d.mocap_pos[i][c])
                d.xquat.data[b * 4 + c] = Float64(py=s.d.mocap_quat[i][c + 1])
            d.xquat.data[b * 4 + 3] = Float64(py=s.d.mocap_quat[i][0])

    for k in range(NSTATE):
        var q = s.qpos(k)
        for i in range(dims.get_nq()):
            d.qpos.data[i] = Float64(py=q[i])
        forward_kinematics["cpu"](d, m)
        detect_contacts["cpu"](d, m)
        var flat = Python.list()
        for i in range(Int(d.meta.data[META_IDX_NUM_CONTACTS])):
            var o = i * CONTACT_SIZE
            if (
                d.contacts.data[o + CONTACT_IDX_DIST]
                >= d.contacts.data[o + CONTACT_IDX_INCLUDEMARGIN]
            ):
                continue
            flat.append(Float64(d.contacts.data[o + CONTACT_IDX_BODY_A]))
            flat.append(Float64(d.contacts.data[o + CONTACT_IDX_BODY_B]))
            for c in range(3):
                flat.append(Float64(d.contacts.data[o + CONTACT_IDX_POS_X + c]))
            flat.append(Float64(d.contacts.data[o + CONTACT_IDX_DIST]))
            for c in range(3):
                flat.append(Float64(d.contacts.data[o + CONTACT_IDX_NX + c]))
        _ = s.compare(k, flat)
    print(
        "  ", path, ": contacts", s.contacts, " loose", s.loose, " off",
        s.off, " states with another set", s.other_set,
    )
    assert_true(
        Int(py=s.contacts) >= least, "the rollout has too few contacts"
    )
    assert_equal(Int(py=s.other_set), 0, "another contact set than MuJoCo's")
    assert_equal(
        Int(py=s.off), 0,
        "contacts that are not MuJoCo's, by up to " + String(s.worst),
    )


def test_g1_mesh_collision() raises:
    _scene("noeira/envs/robots/assets/unitree_g1.xml", 262144, 60)


def test_sawyer_reach() raises:
    _scene("noeira/envs/metaworld/assets/sawyer_reach.xml", 65536, 40)


def test_jaco_two_bricks() raises:
    _scene(
        "noeira/envs/dm_control/assets/manipulation/stack_2_bricks.xml",
        65536, 400,
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
