"""Geoms on a height field over random poses: MuJoCo 4.2's contacts.

    pixi run mojo run -I . tests/physics3d/test_hfield_manifold_vs_mujoco42.mojo

What MuJoCo gives here changed in three commits, and this is the gate of all
three: `730d09dbb` (one pair a prism, coincident contacts merged across seams,
50 chosen by distance when there are more), `6c95a0eae` (a prism's top or bottom
clipped into up to four contacts) and `4801ad526` (a contact on a wall between
two prisms moved to the surface, or rejected).

The field has slopes, ridges, a flat patch (its seams are coplanar) and a step,
and is turned and moved. The poses: resting on the surface from 1e-7 to 1e-2
deep, against the four perimeter walls, and sunk well under the surface, where
the contacts are the ones EPA would push sideways. The contacts are compared as
sets: the count, then each point's position, normal and distance.

Where the geom is flat, or a sphere or a capsule, 98 % of the poses must agree to
1e-7. A cylinder and an ellipsoid have no exact answer (EPA stops within
`ccd_tolerance`): 85 % to 1e-7, and all but 2 % to 5e-3 on the point and the
normal and 2e-4 on the distance. That band is MuJoCo's own: on the cylinder's
poses where the engines differ, moving MuJoCo's pose by 1e-13 m makes its answer
jump by the same 2e-5 to 1.5e-4.

⚠ SKIPPED BEFORE 4.2, whose contacts are what the gate is about.
"""

from std.python import Python, PythonObject
from std.testing import assert_true, TestSuite

from noeira.physics3d.fields import Data, Model, DynDims, init_hfield_data
from noeira.physics3d.parser.full_parser import parse_xml_full
from noeira.physics3d.parser.runtime_load import (
    dims_from_flat, build_model_runtime,
)
from noeira.physics3d.kinematics.forward_kinematics import forward_kinematics
from noeira.physics3d.collision.contact_detection import detect_contacts
from noeira.physics3d.gpu.constants import (
    CONTACT_SIZE, CONTACT_IDX_BODY_A, CONTACT_IDX_DIST, CONTACT_IDX_NX,
    CONTACT_IDX_POS_X, META_IDX_NUM_CONTACTS,
)

comptime DTYPE = DType.float64
comptime POSES = 240

comptime HELPER = String('''
import mujoco, numpy as np, tempfile

def fmt(a): return " ".join(repr(float(x)) for x in np.ravel(a))

_h = np.random.default_rng(5)
_dir = tempfile.mkdtemp()
NR, NC = 11, 13
_z = _h.uniform(0, 1, (NR, NC)) * .5 + .25 * np.sin(np.arange(NC) * .9)[None, :] + .25
_z[2:7, 6:11] = .4                       # flat: every seam inside is coplanar
_z[7:, 8:] = .8                          # a step up to a second flat
_z[0, 0] = 0.; _z[-1, 0] = 1.
with open(_dir + "/f.bin", "wb") as f:
    f.write(np.array([NR, NC], np.int32).tobytes()); f.write(_z.astype(np.float32).tobytes())

_hex = np.array([[np.cos(a) * .08, np.sin(a) * .07, z]
                 for z in (-.05, .05) for a in np.arange(6) * np.pi / 3 + _h.uniform(-.2, .2, 6)])
_wedge = np.array([[-.1, -.06, -.04], [.1, -.06, -.04], [.1, .06, -.04],
                   [-.1, .06, -.04], [-.1, 0, .05], [.1, 0, .05]])
MESH = {"hex": _hex, "wedge": _wedge}
def _write(name, v):
    m = mujoco.MjModel.from_xml_string('<mujoco><asset><mesh name="m" vertex="' + fmt(v)
        + '"/></asset><worldbody><geom type="mesh" mesh="m"/></worldbody></mujoco>')
    # in the order the faces use them, which is our loader's (see the convex gate)
    first = list(dict.fromkeys(int(i) for i in m.mesh_face.ravel()))
    with open(_dir + "/" + name + ".obj", "w") as f:
        for i in first: f.write("v " + fmt(v[i]) + "\\n")
        for t in m.mesh_face: f.write("f %d %d %d\\n" % tuple(first.index(i) + 1 for i in t))
for k, v in MESH.items(): _write(k, v)
GEOM = {
    "sph": 'type="sphere" size=".06"', "cap": 'type="capsule" size=".035 .08"',
    "ell": 'type="ellipsoid" size=".09 .06 .04"', "cyl": 'type="cylinder" size=".06 .05"',
    "box": 'type="box" size=".09 .06 .04"', "foot": 'type="box" size=".02 .015 .01"',
    "slab": 'type="box" size=".45 .4 .03"',
}

def scene(b, margin):
    g = GEOM.get(b, 'type="mesh" mesh="%s"' % b) + ' margin="%r"' % margin
    mesh = "".join('<mesh name="%s" file="%s/%s.obj"/>' % (k, _dir, k) for k in MESH if k == b)
    return ('<mujoco><option gravity="0 0 0"/><size memory="50M"/><asset><hfield name="f" file="' + _dir + '/f.bin" size=".6 .5 .12 .1"/>'
            + mesh + '</asset><worldbody><geom name="a" type="hfield" hfield="f" pos=".3 -.2 .1" euler="10 -15 40" margin="%r"/>' % margin
            + '<body><freejoint/><geom name="b" ' + g + '/></body></worldbody></mujoco>')

RIGHT = []
for ax in ([1, 0, 0], [0, 1, 0], [0, 0, 1]):
    for t in (0, 1, 2, 3):
        q = np.zeros(4); mujoco.mju_axisAngle2Quat(q, np.array(ax, float), t * np.pi / 2)
        RIGHT.append(q)

class Case:
    def __init__(s, xml, margin, seed):
        s.m = mujoco.MjModel.from_xml_string(xml); s.d = mujoco.MjData(s.m)
        s.r = np.random.default_rng(seed); s.margin = margin
        s.same = s.near = s.diff = s.multi = s.hits = s.full = 0; s.worst = 0.0; s.log = []
        s.by = {"top": [0, 0], "wall": [0, 0], "sunk": [0, 0]}
        mujoco.mj_kinematics(s.m, s.d)
        s.p = s.d.geom_xpos[0].copy(); s.R = s.d.geom_xmat[0].reshape(3, 3).copy()
        s.q = np.zeros(4); mujoco.mju_mat2Quat(s.q, s.R.ravel())
    def elevations(s): return [float(x) for x in s.m.hfield_data]
    def put(s, x):
        s.d.qpos[:3] = s.p + s.R @ x; mujoco.mj_forward(s.m, s.d); return s.d.ncon
    def touch(s, x, u):
        """slide from x along u until the first contact"""
        a, b = 0.0, 1.5
        for t in np.arange(0, 1.5, .02):
            if s.put(x + t * u): b = t; break
            a = t
        for _ in range(40):
            c = (a + b) / 2
            if s.put(x + c * u): b = c
            else: a = c
        return x + b * u
    def pose(s, k):
        r = s.r
        if k % 3 == 0: q = r.normal(size=4)
        else:
            q = RIGHT[r.integers(12)]; v = r.normal(size=3)
            v *= 10.0 ** r.uniform(-7, -1) / np.linalg.norm(v)
            o = np.zeros(4); mujoco.mju_mulQuat(o, np.array([1, *v]), q); q = o
        q = q / np.linalg.norm(q)
        o = np.zeros(4); mujoco.mju_mulQuat(o, s.q, q); s.d.qpos[3:7] = o
        s.kind = ("top", "top", "wall", "sunk")[k % 4]
        x = np.array([r.uniform(-.62, .62), r.uniform(-.52, .52), .9])
        if s.kind == "wall":
            side = r.integers(4); u = np.zeros(3); u[side // 2] = (-1, 1)[side % 2]
            x[2] = r.uniform(-.12, .1); x[side // 2] = -1.4 * u[side // 2]
        else: u = np.array([0, 0, -1.])
        x = s.touch(x, u)
        x = x + u * (r.uniform(.02, .12) if s.kind == "sunk" else 10.0 ** r.uniform(-7, -2))
        s.put(x)
        return s.d.qpos
    def compare(s, k, flat):
        d = s.d
        ours = np.array(flat, float).reshape(-1, 8)
        mj = np.array([[*d.contact[i].pos, *d.contact[i].frame[:3], d.contact[i].dist]
                       for i in range(d.ncon)]).reshape(-1, 7)
        s.hits += len(mj) > 0; s.multi += len(mj) > 1; s.full += len(mj) == 50
        err = derr = np.inf
        if len(mj) == len(ours):
            err = derr = 0.0; left = list(range(len(ours)))
            for row in mj:
                e = [np.abs(np.r_[ours[j][1:4], ours[j][4:7] * (-1 if ours[j][0] == 0 else 1),
                                  ours[j][7]] - row).max() for j in left]
                b = int(np.argmin(e)); err = max(err, e[b])
                derr = max(derr, abs(ours[left.pop(b)][7] - row[6]))
        s.by[s.kind][1] += 1; s.by[s.kind][0] += err < 1e-7
        if err < 1e-7: s.same += 1; s.worst = max(s.worst, err)
        elif err < 5e-3 and derr < 2e-4: s.near += 1
        else:
            s.diff += 1
            if len(s.log) < 4: s.log.append((k, s.kind, len(ours), len(mj), float(err)))
''')


def _sweep(margin: Float64) raises:
    var mujoco = Python.import_module("mujoco")
    var v = String(py=mujoco.__version__)
    if v.startswith("4.0.") or v.startswith("4.1."):
        print("  SKIPPED: MuJoCo", v, "has the contacts of before 4.2")
        return
    var py = Python.evaluate(HELPER, file=True)
    var geoms: List[String] = [
        "sph", "cap", "ell", "cyl", "box", "foot", "hex", "wedge", "slab",
    ]
    var red = String()
    for g in range(len(geoms)):
        var xml = String(py=py.scene(geoms[g], margin))
        var fmd = parse_xml_full(xml, String("."))
        var dims = dims_from_flat(fmd, max_contacts=512, nmesh_verts=64)
        var m = Model[DTYPE, DynDims](dims)
        build_model_runtime[DTYPE](fmd, dims, m)
        var d = Data[DTYPE, DynDims, 1](dims)
        init_hfield_data(d, m)
        var cmp = py.Case(xml, margin, 40 + g)
        # MuJoCo's own float32 elevations: a grid 1e-8 off moves the normals 1e-7
        var el = cmp.elevations()
        for i in range(Int(py=cmp.m.nhfielddata)):
            d.hfield_data.data[i] = Scalar[DTYPE](Float64(py=el[i]))
        for k in range(POSES):
            var q = cmp.pose(k)
            for i in range(7):
                d.qpos.data[i] = Scalar[DTYPE](Float64(py=q[i]))
            forward_kinematics["cpu"](d, m)
            detect_contacts["cpu"](d, m)
            var ours = Python.list()
            for c in range(Int(Float64(d.meta.data[META_IDX_NUM_CONTACTS]))):
                var o = c * CONTACT_SIZE
                _ = ours.append(Float64(d.contacts.data[o + CONTACT_IDX_BODY_A]))
                for i in range(3):
                    _ = ours.append(Float64(d.contacts.data[o + CONTACT_IDX_POS_X + i]))
                for i in range(3):
                    _ = ours.append(Float64(d.contacts.data[o + CONTACT_IDX_NX + i]))
                _ = ours.append(Float64(d.contacts.data[o + CONTACT_IDX_DIST]))
            _ = cmp.compare(k, ours)
        print(
            "  ", geoms[g], " contacts in", cmp.hits, " several in", cmp.multi,
            " 50 in", cmp.full, " same", cmp.same, " near", cmp.near,
            " other", cmp.diff, " worst", cmp.worst, cmp.by, cmp.log,
        )
        assert_true(Int(py=cmp.hits) > POSES * 9 // 10, "the poses hardly touch")
        var curved = geoms[g] == "ell" or geoms[g] == "cyl"
        var least = POSES * 85 // 100 if curved else POSES - POSES // 50
        if Int(py=cmp.diff) > POSES // 50 or Int(py=cmp.same) < least:
            red += " " + geoms[g]
        if geoms[g] == "slab":
            assert_true(Int(py=cmp.full) > 10, "no pair over 50 contacts")
    assert_true(red == "", "not MuJoCo's contacts:" + red)


def test_geoms_on_a_height_field() raises:
    _sweep(0.0)


def test_geoms_on_a_height_field_with_a_margin() raises:
    _sweep(0.005)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
