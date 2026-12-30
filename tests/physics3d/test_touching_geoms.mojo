"""Geoms that just touch, no margin: the sweep must offer every pair that the
narrow phase makes a contact of (MuJoCo 4.1, `2983c28ee`).

    pixi run mojo run -I . tests/physics3d/test_touching_geoms.mojo

Two boxes, a box and a sphere, a box and a capsule's end: each pair flush along
x, y or z, 3,000 random places, so that the end of one interval and the start of
the other are one number up to its last bit. The reference is `detect_contacts`,
which tries all pairs and has no intervals: the same contacts, in float64 and
float32.
"""

from std.math import abs
from std.random import random_float64, seed
from std.testing import assert_true, assert_equal, TestSuite

from noeira.physics3d.fields import Data, Model, DynDims
from noeira.physics3d.parser.full_parser import parse_xml_full
from noeira.physics3d.parser.runtime_load import (
    dims_from_flat, build_model_runtime,
)
from noeira.physics3d.kinematics.forward_kinematics import forward_kinematics
from noeira.physics3d.collision.broadphase_sap import detect_contacts_sap
from noeira.physics3d.collision.contact_detection import detect_contacts
from noeira.physics3d.gpu.constants import META_IDX_NUM_CONTACTS

comptime POSES = 3000
comptime XML = String("""<mujoco><option gravity="0 0 0"/><worldbody>
  <body><freejoint/><geom type="box" size=".13 .07 .11"/></body>
  <body><freejoint/><geom type="box" size=".09 .17 .05"/></body>
  <body><freejoint/><geom type="box" size=".13 .07 .11"/></body>
  <body><freejoint/><geom type="sphere" size=".083"/></body>
  <body><freejoint/><geom type="box" size=".13 .07 .11"/></body>
  <body><freejoint/><geom type="capsule" size=".037 .061"/></body>
</worldbody></mujoco>""")


def _touch[T: DType]() raises -> Tuple[Int, Int]:
    """The contacts all pairs give, and those the sweep loses."""
    comptime F = Scalar[T]
    var fmd = parse_xml_full(XML, String("."))
    var dims = dims_from_flat(fmd, max_contacts=64, nmesh_verts=64)
    var m = Model[T, DynDims](dims)
    build_model_runtime[T](fmd, dims, m)
    var d = Data[T, DynDims, 1](dims)
    var a: List[Float64] = [0.13, 0.07, 0.11]
    # the second geoms' reach along x, y and z
    var b: List[Float64] = [
        0.09, 0.17, 0.05, 0.083, 0.083, 0.083, 0.037, 0.037, 0.098,
    ]
    seed(7)
    var found = 0
    var lost = 0
    for pose in range(POSES):
        var ax = pose % 3
        for p in range(3):
            for g in range(2):
                var q = 7 * (2 * p + g)
                for k in range(3):
                    if g == 0:
                        d.qpos.data[q + k] = F(random_float64(-1.5, 1.5))
                    else:
                        d.qpos.data[q + k] = d.qpos.data[q + k - 7]
                if g == 0:
                    # the pairs far apart
                    d.qpos.data[q + 1] += F(6 * p)
                else:
                    d.qpos.data[q + ax] += F(a[ax] + b[3 * p + ax])
                d.qpos.data[q + 3] = 1
                for k in range(4, 7):
                    d.qpos.data[q + k] = 0
        forward_kinematics["cpu"](d, m)
        detect_contacts["cpu"](d, m)
        var all = Int(Float64(d.meta.data[META_IDX_NUM_CONTACTS]))
        detect_contacts_sap["cpu"](d, m)
        var sap = Int(Float64(d.meta.data[META_IDX_NUM_CONTACTS]))
        found += all
        lost += all - sap
        assert_true(sap <= all, "the sweep has a contact all pairs do not")
    return (found, lost)


def test_no_contact_is_lost_float64() raises:
    var r = _touch[DType.float64]()
    print("  float64:", r[0], "contacts over", POSES, "poses, the sweep loses", r[1])
    assert_true(r[0] > POSES, "the pairs hardly touch")
    assert_equal(r[1], 0)


def test_no_contact_is_lost_float32() raises:
    var r = _touch[DType.float32]()
    print("  float32:", r[0], "contacts over", POSES, "poses, the sweep loses", r[1])
    assert_true(r[0] > POSES, "the pairs hardly touch")
    assert_equal(r[1], 0)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
