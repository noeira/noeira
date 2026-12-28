"""Convex pairs over random poses: MuJoCo 4.2's contacts, point by point.

    pixi run mojo run -I . tests/physics3d/test_convex_manifold_vs_mujoco42.mojo

MuJoCo 4.2 changed what a convex pair gives in four commits, and this is the
gate of all four: `1392a6ad4` (GJK and EPA precision, the normal from EPA's
face), `b289e9261` (a quadrilateral that keeps four distinct points),
`4cafa81bf` (an edge clipped to one point is one contact) and `1d0eae729`
(the capsule's edge from its axis, the best-aligned face for an edge).

Every pair that goes through GJK: each pose puts a free geom against a fixed one
in a random direction, by a depth from 1e-8 to 1e-2, turned at random or by a
right angle plus a tilt from 1e-9 (1e-7 on a plane) to 0.03 (faces that nearly meet, where the
manifolds are). With no margin, then with one, from inside it. The contacts are
compared as sets: the count, then each point's position, normal and distance.

Between flat faces and vertices the two engines agree to 1e-7 on the point, the
normal and the distance; 2 % of the poses may not (two features within rounding
of each other: either is right). A cylinder, an ellipsoid or a capsule on a
cylinder has no exact answer: EPA stops within `ccd_tolerance` (1e-6 m), which
on a curved surface leaves the normal and the point free by about its square
root. There 80 % must still agree to 1e-7, and 98 % to 2e-6 on the distance and
5e-3 on the rest: with its own answer for a pose moved by 1e-13, MuJoCo agrees
to 1e-7 in 82 % of the poses of a cylinder on `hex`.

The polygon tables behind the manifolds are compared too, value for value.

⚠ SKIPPED BEFORE 4.2, whose contacts are what the gate is about.
"""

from std.python import Python, PythonObject
from std.testing import assert_true, TestSuite

from noeira.physics3d.fields import Data, Model, DynDims
from noeira.physics3d.parser.full_parser import parse_xml_full
from noeira.physics3d.parser.runtime_load import (
    dims_from_flat, build_model_runtime,
)
from noeira.physics3d.kinematics.forward_kinematics import forward_kinematics
from noeira.physics3d.collision.contact_detection import detect_contacts
from noeira.physics3d.gpu.constants import (
    CONTACT_SIZE, CONTACT_IDX_BODY_A, CONTACT_IDX_DIST, CONTACT_IDX_NX,
    CONTACT_IDX_POS_X, META_IDX_NUM_CONTACTS, MESH_META_IDX_POLYNUM,
)

comptime DTYPE = DType.float64
comptime POSES = 300

comptime HELPER = String('''
import mujoco, numpy as np, tempfile

def fmt(a): return " ".join(repr(float(x)) for x in np.ravel(a))

_h = np.random.default_rng(12)
_ball = _h.normal(size=(24, 3)); _ball /= np.linalg.norm(_ball, axis=1)[:, None]
# no symmetry: equal areas or distances are ties, which rounding decides
_hex = np.array([[np.cos(a) * .08, np.sin(a) * .07, z]
                 for z in (-.05, .05) for a in np.arange(6) * np.pi / 3 + _h.uniform(-.2, .2, 6)])
_wedge = np.array([[-.1, -.06, -.04], [.1, -.06, -.04], [.1, .06, -.04],
                   [-.1, .06, -.04], [-.1, 0, .05], [.1, 0, .05]])
# a slab whose two big faces have a vertex 1e-5 out in the middle (upstream's own
# case; "dome9" has one, and is small enough for the linear scan), and a box
# whose six faces bulge by 2e-4: their grid of vertices is on the hull, and
# inside one polygon a face
_slab = [[x, y, z] for z in (0, .04) for x in (-.1, .1) for y in (-.1, .1)] + [[0, 0, -1e-5]]
_g = np.array([-1, -.53, .04, .47, 1]); _half = np.array([.091, .073, .052])
_bump = np.array([np.roll([s * (1 + 2e-4 / .07 * (1 - (a*a + b*b) / 2)), a, b], ax) * _half
                  for ax in range(3) for s in (-1, 1) for a in _g for b in _g])
_bump = np.unique(np.round(_bump, 12), axis=0)
_bump = _bump + _h.uniform(-1e-6, 1e-6, _bump.shape)
MESH = {"dome9": np.array(_slab), "dome": np.array(_slab + [[0, 0, .04001]]), "bump": _bump,
        "ball": _ball * [.09, .07, .06], "hex": _hex, "wedge": _wedge}
# the meshes as files, which is what our loader reads: MuJoCo's own hull of each
_dir = tempfile.mkdtemp()
def _write(name, v):
    m = mujoco.MjModel.from_xml_string('<mujoco><asset><mesh name="m" vertex="' + fmt(v)
        + '"/></asset><worldbody><geom type="mesh" mesh="m"/></worldbody></mujoco>')
    # vertices in the order the faces use them, which is the order our loader
    # gives qhull: MuJoCo gives it the file's, and the polygons are numbered by it
    first = list(dict.fromkeys(int(i) for i in m.mesh_face.ravel()))
    assert len(first) == len(v)
    with open(_dir + "/" + name + ".obj", "w") as f:
        for i in first: f.write("v " + fmt(v[i]) + "\\n")
        for t in m.mesh_face: f.write("f %d %d %d\\n" % tuple(first.index(i) + 1 for i in t))
for k, v in MESH.items(): _write(k, v)
GEOM = {
    "box": 'type="box" size=".09 .06 .04"',
    "cyl": 'type="cylinder" size=".06 .05"',
    "cap": 'type="capsule" size=".035 .08"',
    "ell": 'type="ellipsoid" size=".09 .06 .04"',
    "sph": 'type="sphere" size=".05"',
    "plane": 'type="plane" size="1 1 1"',
}

def scene(a, b, margin):
    g = lambda k: GEOM.get(k, 'type="mesh" mesh="%s"' % k) + ' margin="%r"' % margin
    mesh = "".join('<mesh name="%s" file="%s/%s.obj"/>' % (k, _dir, k)
                   for k in MESH if k in (a, b))
    return ('<mujoco><option gravity="0 0 0"/><asset>' + mesh + '</asset><worldbody>'
            '<geom name="a" ' + g(a) + '/><body><freejoint/><geom name="b" ' + g(b)
            + '/></body></worldbody></mujoco>')

RIGHT = []
for ax in ([1, 0, 0], [0, 1, 0], [0, 0, 1]):
    for t in (0, 1, 2, 3):
        q = np.zeros(4); mujoco.mju_axisAngle2Quat(q, np.array(ax, float), t * np.pi / 2)
        RIGHT.append(q)

def tables(name, verts, polys, polyvert, polymap, vmap):
    """Worst difference between our polygon tables and MuJoCo's: the normals in
    order, the outlines, and the polygons of every vertex."""
    m = mujoco.MjModel.from_xml_string(scene("sph", name, 0.0))
    v = np.array(verts).reshape(-1, 3); near = lambda x: int(np.argmin(np.abs(v - x).sum(1)))
    n = m.nmeshpoly; po = np.array(polys).reshape(-1, 5)
    if len(po) != n: return [n, len(po), "polygons"]
    ids = [near(x) for x in m.mesh_vert]; inner = 0; bad = []
    for p in range(n):
        a, k = m.mesh_polyvertadr[p], m.mesh_polyvertnum[p]
        want = [ids[i] for i in m.mesh_polyvert[a:a + k]]
        b = int(po[p][0]); got = [int(x) for x in polyvert[b:b + int(po[p][1])]]
        e = np.abs(po[p][2:] - m.mesh_polynormal[p]).max()
        if want != got or e > 1e-6: bad.append((p, len(want), len(got), float(e)))
    for i in range(m.nmeshvert):
        a, k = m.mesh_polymapadr[i], m.mesh_polymapnum[i]
        b, c = int(vmap[2 * ids[i]]), int(vmap[2 * ids[i] + 1])
        if list(m.mesh_polymap[a:a + k]) != [int(x) for x in polymap[b:b + c]]: bad.append(("vertex", i, k, c))
        if k == 1 and i not in m.mesh_polyvert[m.mesh_polyvertadr[m.mesh_polymap[a]]:][:m.mesh_polyvertnum[m.mesh_polymap[a]]]: inner += 1
    return [n, inner, bad]

class Case:
    def __init__(s, xml, margin, seed):
        s.m = mujoco.MjModel.from_xml_string(xml); s.d = mujoco.MjData(s.m)
        s.r = np.random.default_rng(seed); s.margin = margin
        s.same = s.near = s.diff = s.multi = s.hits = 0; s.worst = 0.0; s.log = []
    def pose(s, k):
        r, m, d = s.r, s.m, s.d
        u = r.normal(size=3); u /= np.linalg.norm(u)
        if k % 3 == 0:
            q = r.normal(size=4); q /= np.linalg.norm(q)
        else:
            q = RIGHT[r.integers(12)]
            v = r.normal(size=3); v *= 10.0 ** r.uniform(-7 if m.geom_type[0] == 0 else -9, -1.5) / np.linalg.norm(v)
            e = np.array([1, *v]); o = np.zeros(4); mujoco.mju_mulQuat(o, e / np.linalg.norm(e), q); q = o
            u = np.eye(3)[r.integers(3)] * r.choice([-1, 1]) + r.normal(size=3) * .15
            u /= np.linalg.norm(u)
        d.qpos[:3] = u; d.qpos[3:7] = q
        if m.geom_type[0] == 0:
            d.qpos[:3] = 0; mujoco.mj_kinematics(m, d)
            v = m.mesh_vert @ d.geom_xmat[1].reshape(3, 3).T + d.geom_xpos[1]
            depth = 10.0 ** r.uniform(-8, -2)
            if s.margin: depth = r.uniform(-1.9 * s.margin, .01)
            d.qpos[2] = -v[:, 2].min() - depth
            mujoco.mj_forward(m, d)
            return d.qpos
        mujoco.mj_kinematics(m, d)
        ft = np.zeros(6); dist = mujoco.mj_geomDistance(m, d, 0, 1, 10.0, ft)
        n = (ft[3:] - ft[:3]) / np.linalg.norm(ft[3:] - ft[:3])
        depth = 10.0 ** r.uniform(-8, -2)
        if s.margin: depth = r.uniform(-1.9 * s.margin, .01)
        d.qpos[:3] = u - n * (dist + depth)
        mujoco.mj_forward(m, d)
        return d.qpos
    def compare(s, k, flat):
        d = s.d
        ours = np.array(flat, float).reshape(-1, 8)
        mj = []
        for i in range(d.ncon):
            c = d.contact[i]; n = np.array(c.frame[:3])
            if c.geom1 == 1: n = -n      # from the fixed geom to the free one
            mj.append([*c.pos, *n, c.dist])
        mj = np.array(mj).reshape(-1, 7)
        s.hits += len(mj) > 0; s.multi += len(mj) > 1
        err = derr = np.inf
        if len(mj) == len(ours):
            err = derr = 0.0; left = list(range(len(ours)))
            for row in mj:
                e = [np.abs(np.r_[ours[j][1:4], ours[j][4:7] * (-1 if ours[j][0] == 0 else 1),
                                  ours[j][7]] - row).max() for j in left]
                b = int(np.argmin(e)); err = max(err, e[b])
                derr = max(derr, abs(ours[left.pop(b)][7] - row[6]))
        if err < 1e-7: s.same += 1; s.worst = max(s.worst, err)
        elif err < 5e-3 and derr < 2e-6: s.near += 1
        else:
            s.diff += 1
            if len(s.log) < 3: s.log.append((k, len(ours), len(mj), float(err)))
''')


def _pair(
    py: PythonObject, a: String, b: String, margin: Float64, seed: Int
) raises -> PythonObject:
    var xml = String(py=py.scene(a, b, margin))
    var fmd = parse_xml_full(xml, String("."))
    var dims = dims_from_flat(fmd, max_contacts=16, nmesh_verts=256)
    var m = Model[DTYPE, DynDims](dims)
    build_model_runtime[DTYPE](fmd, dims, m)
    var d = Data[DTYPE, DynDims, 1](dims)
    var cmp = py.Case(xml, margin, seed)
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
    return cmp


def _sweep(margin: Float64) raises:
    var mujoco = Python.import_module("mujoco")
    var v = String(py=mujoco.__version__)
    if v.startswith("4.0.") or v.startswith("4.1."):
        print("  SKIPPED: MuJoCo", v, "has the contacts of before 4.2")
        return
    var py = Python.evaluate(HELPER, file=True)
    var pairs: List[Tuple[String, String]] = [
        ("cyl", "box"), ("cyl", "cyl"), ("cyl", "hex"), ("cap", "cyl"),
        ("cap", "hex"), ("cap", "wedge"), ("cap", "ball"), ("box", "hex"),
        ("box", "wedge"), ("box", "ball"), ("hex", "wedge"), ("ball", "hex"),
        ("plane", "hex"), ("plane", "dome"), ("plane", "dome9"),
        ("plane", "bump"), ("box", "dome"), ("box", "dome9"), ("box", "bump"),
        ("cyl", "bump"), ("cap", "bump"), ("dome", "bump"), ("hex", "bump"),
        ("ell", "box"), ("ell", "hex"), ("sph", "hex"), ("sph", "cyl"),
    ]
    var red = String()
    for i in range(len(pairs)):
        var a = pairs[i][0]
        var b = pairs[i][1]
        var c = _pair(py, a, b, margin, 100 + i)
        print(
            "  ", a, b, " contacts in", c.hits, " several in", c.multi,
            " same", c.same, " near", c.near, " other", c.diff, " worst", c.worst, c.log,
        )
        assert_true(Int(py=c.hits) > POSES // 2, "the poses hardly touch")
        var curved = a == "ell" or (a == "cyl" or b == "cyl") and a != "sph"
        var least = POSES * 80 // 100 if curved else POSES - POSES // 50
        if Int(py=c.diff) > POSES // 50 or Int(py=c.same) < least:
            red += " " + a + "/" + b
    assert_true(red == "", "not MuJoCo's contacts:" + red)


def _list(data: List[Scalar[DTYPE]], n: Int) raises -> PythonObject:
    var out = Python.list()
    for i in range(n):
        _ = out.append(Float64(data[i]))
    return out


def test_polygon_tables() raises:
    """The polygons themselves: order, outline, normal, and every vertex's
    list, the vertices inside a merged polygon too."""
    var mujoco = Python.import_module("mujoco")
    var v = String(py=mujoco.__version__)
    if v.startswith("4.0.") or v.startswith("4.1."):
        print("  SKIPPED: MuJoCo", v, "has the tables of before 4.2")
        return
    var py = Python.evaluate(HELPER, file=True)
    var names: List[String] = ["hex", "wedge", "ball", "dome9", "dome", "bump"]
    var inner = 0
    var red = String()
    for i in range(len(names)):
        var xml = String(py=py.scene("sph", names[i], 0.0))
        var fmd = parse_xml_full(xml, String("."))
        var dims = dims_from_flat(fmd, max_contacts=16, nmesh_verts=256)
        var m = Model[DTYPE, DynDims](dims)
        build_model_runtime[DTYPE](fmd, dims, m)
        var nv = Int(Float64(m.mesh_meta.data[1]))
        var np_ = Int(Float64(m.mesh_meta.data[MESH_META_IDX_POLYNUM]))
        var got = py.tables(
            names[i], _list(m.mesh_verts.data, 3 * nv),
            _list(m.mesh_polys.data, 5 * np_), _list(m.mesh_polyvert.data, 6 * nv),
            _list(m.mesh_polymap.data, 6 * nv), _list(m.mesh_vert_polymap.data, 2 * nv),
        )
        print("  ", names[i], "polygons, inner vertices, differences:", got)
        inner += Int(py=got[1])
        if Int(py=Python.import_module("builtins").len(got[2])) > 0:
            red += " " + names[i]
    assert_true(inner >= 30, "hardly a vertex inside a polygon")
    assert_true(red == "", "not MuJoCo's polygons:" + red)


def test_convex_pairs() raises:
    _sweep(0.0)


def test_convex_pairs_with_a_margin() raises:
    _sweep(0.005)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
