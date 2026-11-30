"""The speculative pair routine against MuJoCo 4.0.1's contacts.

    pixi run mojo run -I . tests/physics3d/test_speculative_pair_vs_mujoco.mojo

`collision/continuous.mojo::advance_geom_pair` is `mjc_advanceGeomPair` up to
its one witness pair. MuJoCo does not expose that routine to Python, so the
reference is what it leaves in `d.contact` after `mj_forward` with
`<flag speculative="enable"/>`: for a pair that is apart now and meets inside
the step, one contact whose normal is the separating direction at the impact
pose, whose position is the two witnesses pulled back to this step's poses and
mixed by the geoms' sweeps, and whose `dist` is `contactDist`.

EVERY SCENE HAS `multiccd="disable"` and no plane under a geom with faces, so
MuJoCo's own answer is the single witness pair this routine returns. The
manifold is another file's.

Each geom is on its own body (or the world), so every pair with a moving geom
is a pair MuJoCo considers; the test runs the routine on ALL of them, in
MuJoCo's order of the two geoms, and asks for a contact exactly where MuJoCo
has one.
"""

from std.math import abs, sqrt
from std.python import Python, PythonObject
from std.testing import assert_true, assert_equal, TestSuite

from noeira.physics3d.fields import Model, Data, DynDims, DYN1, DYN2, rl1, rl2
from noeira.physics3d.parser.full_parser import parse_xml_full
from noeira.physics3d.parser.runtime_load import (
    dims_from_flat,
    build_model_runtime,
    spec_fields_runtime,
)
from noeira.physics3d.kinematics.forward_kinematics import (
    forward_kinematics,
    compute_body_velocities,
)
from noeira.physics3d.constants import mj_geom_type_rank, GEOM_PLANE, GEOM_MESH
from noeira.physics3d.kinematics.quat_math import quat_rotate
from noeira.physics3d.collision.contact_detection import (
    _geom_world_pos,
    mix_contact_params,
)
from noeira.physics3d.collision.ccd_workspace import CCD_WS_SIZE, COLL_CCD_LANES
from noeira.physics3d.collision.continuous import (
    CcdGeom,
    SpecHit,
    advance_geom_pair,
    geom_step_motion,
    geom_min_size,
    pullback_point,
    speculative_dist,
    speculative_manifold,
)
from noeira.physics3d.gpu.constants import (
    MODEL_GEOM_SIZE,
    MODEL_BODY_SIZE,
    MODEL_META_IDX_TIMESTEP,
    MODEL_MESH_META_SIZE,
    MAX_GPU_MESHES,
    MJ_CCD_TOLERANCE,
    MJ_CCD_ITERATIONS,
    mesh_max_edge,
    mesh_max_poly,
    mesh_max_polyvert,
    MODEL_MESH_POLY_SIZE,
    GEOM_IDX_TYPE,
    GEOM_IDX_BODY,
    GEOM_IDX_RADIUS,
    GEOM_IDX_HALF_LENGTH,
    GEOM_IDX_HALF_X,
    GEOM_IDX_HALF_Y,
    GEOM_IDX_HALF_Z,
    GEOM_IDX_RBOUND,
    GEOM_IDX_MARGIN,
    GEOM_IDX_MESH_ID,
    GEOM_IDX_PRIORITY,
    GEOM_IDX_CONDIM,
    GEOM_IDX_FRICTION,
    GEOM_IDX_FRICTION_SPIN,
    GEOM_IDX_FRICTION_ROLL,
    GEOM_IDX_SOLREF_0,
    GEOM_IDX_SOLREF_1,
    GEOM_IDX_SOLIMP_0,
    GEOM_IDX_SOLIMP_1,
    GEOM_IDX_SOLIMP_2,
    GEOM_IDX_SOLIMP_3,
    GEOM_IDX_SOLIMP_4,
)

comptime DT = DType.float64
comptime S = Scalar[DT]
comptime TOL = 1e-9
"""Two polytopes, points or segments: GJK ends on the exact closest features
and the worst measured is 2e-11 (a hull against a sphere)."""
comptime TOL_SMOOTH = 1e-5
"""A pair with a CYLINDER or an ELLIPSOID is answered to `ccd_tolerance`
(1e-6) and no closer, in MuJoCo as here. GJK on a curved support stops when
its duality gap is under `tol^2 / 2 = 5e-13`, a threshold the gap crosses at
values that differ between two round-off-different runs; one iteration more
or less moves the witnesses by about `tol` and the distance by about `tol^2`.
Measured on a spinning capsule against a cylinder (30 Nov 2026): our normal
was 2.2e-6 from MuJoCo's with `dist` 5e-12 away; scaling the spin by
`1 + k * 1e-12`, k = 1..60, moved OUR OWN normal by 1.7e-6 or 2.2e-6 in 12 of
the 60 and put it within 1e-11 of MuJoCo's in 2. So the position and the
normal of such a pair are held to 1e-5 and its `dist` to `TOL`."""


struct Con(Copyable, Movable):
    var g1: Int
    var g2: Int
    var dist: Float64
    var pos: List[Float64]
    var nrm: List[Float64]

    def __init__(out self, g1: Int, g2: Int, dist: Float64):
        self.g1 = g1
        self.g2 = g2
        self.dist = dist
        self.pos = List[Float64]()
        self.nrm = List[Float64]()


def _mj_contacts(xml: String, qvel: List[Float64]) raises -> List[Con]:
    var mujoco = Python.import_module("mujoco")
    var m = mujoco.MjModel.from_xml_string(xml)
    var d = mujoco.MjData(m)
    mujoco.mj_resetData(m, d)
    for i in range(len(qvel)):
        d.qvel[i] = qvel[i]
    mujoco.mj_forward(m, d)
    var out = List[Con]()
    for i in range(Int(py=d.ncon)):
        var c = d.contact[i]
        if Int(py=c.exclude) != 0:
            continue
        var con = Con(Int(py=c.geom[0]), Int(py=c.geom[1]), Float64(py=c.dist))
        for k in range(3):
            con.pos.append(Float64(py=c.pos[k]))
            con.nrm.append(Float64(py=c.frame[k]))
        out.append(con.copy())
    return out^


def _g(m: Model[DT, DynDims], g: Int, idx: Int) -> S:
    return m.geoms.data[g * MODEL_GEOM_SIZE + idx]


def _our_contacts(xml: String, qvel: List[Float64], multi: Bool = False) raises -> List[Con]:
    """`advance_geom_pair` on every geom pair with a fast geom, assembled
    into contacts the way `mjc_advanceGeomPair` does for one witness pair
    (no occluding third geom in these scenes)."""
    var fmd = parse_xml_full(xml, String("."))
    var dims = dims_from_flat(fmd, max_contacts=64, nmesh_verts=512)
    var m = Model[DT, DynDims](dims)
    build_model_runtime[DT](fmd, dims, m)
    var sf = spec_fields_runtime[DT](fmd, dims, m)
    var d = Data[DT, DynDims, 1](dims)
    for i in range(dims.get_nq()):
        d.qpos.data[i] = sf.qpos0.data[i]
    assert_equal(len(qvel), dims.get_nv())
    for i in range(dims.get_nv()):
        d.qvel.data[i] = S(qvel[i])
    forward_kinematics["cpu"](d, m)
    compute_body_velocities["cpu"](d, m)

    var nb = dims.get_nbody()
    var ng = dims.get_ngeom()
    var nmv = dims.get_nmesh_verts()
    var xpos_v = d.xpos.tt_dyn["cpu", DYN2](rl2(1, nb * 3))
    var xquat_v = d.xquat.tt_dyn["cpu", DYN2](rl2(1, nb * 4))
    var xvel_v = d.xvel.tt_dyn["cpu", DYN2](rl2(1, nb * 3))
    var xang_v = d.xangvel.tt_dyn["cpu", DYN2](rl2(1, nb * 3))
    var xipos_v = d.xipos.tt_dyn["cpu", DYN2](rl2(1, nb * 3))
    var geoms_v = m.geoms.tt_dyn["cpu", DYN2](rl2(ng, MODEL_GEOM_SIZE))
    var bodies_v = m.bodies.tt_dyn["cpu", DYN2](rl2(nb, MODEL_BODY_SIZE))
    var mesh_verts_v = m.mesh_verts.tt_dyn["cpu", DYN2](rl2(nmv, 3))
    var mesh_veadr_v = m.mesh_vert_edgeadr.tt_dyn["cpu", DYN1](rl1(nmv))
    var mesh_edges_v = m.mesh_edges.tt_dyn["cpu", DYN1](rl1(mesh_max_edge(nmv)))
    var mesh_polys_v = m.mesh_polys.tt_dyn["cpu", DYN2](rl2(mesh_max_poly(nmv), MODEL_MESH_POLY_SIZE))
    var mesh_polyvert_v = m.mesh_polyvert.tt_dyn["cpu", DYN1](rl1(mesh_max_polyvert(nmv)))
    var mesh_polymap_v = m.mesh_polymap.tt_dyn["cpu", DYN1](rl1(mesh_max_polyvert(nmv)))
    var mesh_vpmap_v = m.mesh_vert_polymap.tt_dyn["cpu", DYN2](rl2(nmv, 2))
    var ws_v = d.ccd_ws.tt_dyn["cpu", DYN2](rl2(COLL_CCD_LANES, CCD_WS_SIZE))
    var h = m.meta.data[MODEL_META_IDX_TIMESTEP]

    var geo = List[CcdGeom[DT]]()
    var dxs = List[Array[S, 3]]()
    var dws = List[Array[S, 3]]()
    var sw = List[S]()
    for g in range(ng):
        var px = S(0); var py = S(0); var pz = S(0)
        var qx = S(0); var qy = S(0); var qz = S(0); var qw = S(1)
        _geom_world_pos[DT](0, g, geoms_v, xpos_v, xquat_v, px, py, pz, qx, qy, qz, qw)
        var gt = Int(_g(m, g, GEOM_IDX_TYPE))
        var va = 0
        var mnv = 0
        var pa = 0
        var pn = 0
        var mid = Int(_g(m, g, GEOM_IDX_MESH_ID))
        if gt == GEOM_MESH and mid >= 0:
            va = Int(m.mesh_meta.data[mid * MODEL_MESH_META_SIZE + 0])
            mnv = Int(m.mesh_meta.data[mid * MODEL_MESH_META_SIZE + 1])
            pa = Int(m.mesh_meta.data[mid * MODEL_MESH_META_SIZE + 2])
            pn = Int(m.mesh_meta.data[mid * MODEL_MESH_META_SIZE + 3])
        geo.append(CcdGeom[DT](
            gt, px, py, pz, qx, qy, qz, qw,
            _g(m, g, GEOM_IDX_RADIUS), _g(m, g, GEOM_IDX_HALF_LENGTH),
            _g(m, g, GEOM_IDX_HALF_X), _g(m, g, GEOM_IDX_HALF_Y),
            _g(m, g, GEOM_IDX_HALF_Z), va, mnv, pa, pn, -1,
        ))
        var dx = Array[S, 3](fill=S(0))
        var dw = Array[S, 3](fill=S(0))
        var s = S(0)
        if gt != GEOM_PLANE:
            s = geom_step_motion[DT](
                0, Int(_g(m, g, GEOM_IDX_BODY)), gt, _g(m, g, GEOM_IDX_RBOUND),
                px, py, pz, h, bodies_v, xvel_v, xang_v, xipos_v, dx, dw,
            )
        dxs.append(dx.copy())
        dws.append(dw.copy())
        sw.append(s)

    var out = List[Con]()
    for a in range(ng):
        for b in range(a + 1, ng):
            # MuJoCo's order of the two geoms: by type, then by index
            var g1 = a
            var g2 = b
            if mj_geom_type_rank(geo[a].gtype) > mj_geom_type_rank(geo[b].gtype):
                g1 = b
                g2 = a
            # `pairMinSize`, then "one of the two is fast"
            var ms1 = geom_min_size[DT](geo[g1].gtype, geo[g1].r, geo[g1].hl, geo[g1].hx, geo[g1].hy, geo[g1].hz)
            var ms2 = geom_min_size[DT](geo[g2].gtype, geo[g2].r, geo[g2].hl, geo[g2].hx, geo[g2].hy, geo[g2].hz)
            var ms = ms1 if ms1 < ms2 else ms2
            if geo[g1].gtype == GEOM_PLANE:
                ms = ms2
            if geo[g2].gtype == GEOM_PLANE:
                ms = ms1
            var s1 = sw[g1] if sw[g1] >= ms else S(0)
            var s2 = sw[g2] if sw[g2] >= ms else S(0)
            if not (s1 > S(0) or s2 > S(0)):
                continue
            # two geoms of one body are not a pair (`filterBodyPair`: the same
            # weld body); the scenes here have no welded bodies
            if Int(_g(m, g1, GEOM_IDX_BODY)) == Int(_g(m, g2, GEOM_IDX_BODY)):
                continue
            var margin = _g(m, g1, GEOM_IDX_MARGIN) + _g(m, g2, GEOM_IDX_MARGIN)
            var hit = advance_geom_pair[DT](
                geo[g1], geo[g2], dxs[g1], dws[g1], sw[g1],
                dxs[g2], dws[g2], sw[g2], margin,
                S(MJ_CCD_TOLERANCE), MJ_CCD_ITERATIONS,
                mesh_verts_v, mesh_veadr_v, mesh_edges_v, ws_v, 0,
            )
            if hit.n == 0:
                continue
            # ⚠ THE PLANE'S OWN WITNESS IS IN NO CONTACT: a plane is static, so
            # its weight in the contact's position is 0, and the manifold
            # below replaces the points. It still aims the third occlusion
            # ray. Held here as what it is: the point of the plane under the
            # other geom's witness.
            if geo[g1].gtype == GEOM_PLANE:
                var pn = quat_rotate[DT](geo[g1].qx, geo[g1].qy, geo[g1].qz, geo[g1].qw, S(0), S(0), S(1))
                var off = (
                    pn[0] * (hit.x1[0] - geo[g1].px) + pn[1] * (hit.x1[1] - geo[g1].py)
                    + pn[2] * (hit.x1[2] - geo[g1].pz)
                )
                assert_true(abs(Float64(off)) <= 1e-12, "the plane's witness is not on the plane: " + String(Float64(off)))
                var along = (
                    pn[0] * (hit.x2[0] - hit.x1[0]) + pn[1] * (hit.x2[1] - hit.x1[1])
                    + pn[2] * (hit.x2[2] - hit.x1[2])
                )
                var across = max(
                    abs(Float64(hit.x2[0] - hit.x1[0] - along * pn[0])),
                    max(
                        abs(Float64(hit.x2[1] - hit.x1[1] - along * pn[1])),
                        abs(Float64(hit.x2[2] - hit.x1[2] - along * pn[2])),
                    ),
                )
                assert_true(across <= 1e-12, "the plane's witness is not under the geom's: " + String(across))
            # "plane geoms always use multicontact"
            if multi or geo[g1].gtype == GEOM_PLANE or geo[g2].gtype == GEOM_PLANE:
                speculative_manifold[DT](
                    hit, S(MJ_CCD_TOLERANCE), dims,
                    mesh_verts_v, mesh_polys_v, mesh_polyvert_v,
                    mesh_polymap_v, mesh_vpmap_v, ws_v, 0,
                )
            var mx = mix_contact_params[DT](
                Int(_g(m, g1, GEOM_IDX_PRIORITY)), Int(_g(m, g1, GEOM_IDX_CONDIM)),
                _g(m, g1, GEOM_IDX_FRICTION), _g(m, g1, GEOM_IDX_FRICTION_SPIN),
                _g(m, g1, GEOM_IDX_FRICTION_ROLL),
                _g(m, g1, GEOM_IDX_SOLREF_0), _g(m, g1, GEOM_IDX_SOLREF_1),
                _g(m, g1, GEOM_IDX_SOLIMP_0), _g(m, g1, GEOM_IDX_SOLIMP_1),
                _g(m, g1, GEOM_IDX_SOLIMP_2), _g(m, g1, GEOM_IDX_SOLIMP_3),
                _g(m, g1, GEOM_IDX_SOLIMP_4),
                Int(_g(m, g2, GEOM_IDX_PRIORITY)), Int(_g(m, g2, GEOM_IDX_CONDIM)),
                _g(m, g2, GEOM_IDX_FRICTION), _g(m, g2, GEOM_IDX_FRICTION_SPIN),
                _g(m, g2, GEOM_IDX_FRICTION_ROLL),
                _g(m, g2, GEOM_IDX_SOLREF_0), _g(m, g2, GEOM_IDX_SOLREF_1),
                _g(m, g2, GEOM_IDX_SOLIMP_0), _g(m, g2, GEOM_IDX_SOLIMP_1),
                _g(m, g2, GEOM_IDX_SOLIMP_2), _g(m, g2, GEOM_IDX_SOLIMP_3),
                _g(m, g2, GEOM_IDX_SOLIMP_4),
            )
            var cdist = speculative_dist[DT](
                margin, hit.t, hit.closing, mx[4], mx[5], mx[7], mx[8], h,
                False, True,
            )
            var w1 = sw[g1] / (sw[g1] + sw[g2])
            var w2 = sw[g2] / (sw[g1] + sw[g2])
            for i in range(hit.n):
                var x10 = pullback_point[DT](hit.x1, i, hit.g1, geo[g1])
                var x20 = pullback_point[DT](hit.x2, i, hit.g2, geo[g2])
                var con = Con(g1, g2, Float64(cdist))
                for k in range(3):
                    con.pos.append(Float64(w1 * x10[k] + w2 * x20[k]))
                    con.nrm.append(Float64(hit.nrm[k]))
                out.append(con.copy())
    return out^


def _compare(
    label: String, xml: String, qvel: List[Float64], want: Int,
    tol: Float64 = TOL, tol_where: Float64 = TOL,
) raises:
    """`tol` holds `dist`; `tol_where` the position and the normal."""
    var refc = _mj_contacts(xml, qvel)
    var our = _our_contacts(xml, qvel)
    print("===", label, ": MuJoCo", len(refc), "contacts, ours", len(our))
    var worst_d = 0.0
    var worst_p = 0.0
    var worst_n = 0.0
    var matched = 0
    for i in range(len(refc)):
        var found = -1
        for j in range(len(our)):
            if our[j].g1 == refc[i].g1 and our[j].g2 == refc[i].g2:
                found = j
        if found < 0:
            print("  MISSING: MuJoCo has a contact on geoms", refc[i].g1, refc[i].g2,
                  "dist", refc[i].dist)
            continue
        matched += 1
        var ed = abs(our[found].dist - refc[i].dist)
        var ep = 0.0
        var en = 0.0
        for k in range(3):
            ep = max(ep, abs(our[found].pos[k] - refc[i].pos[k]))
            en = max(en, abs(our[found].nrm[k] - refc[i].nrm[k]))
        print("  geoms", refc[i].g1, refc[i].g2, " dist", refc[i].dist, " |d dist|", ed,
              " |d pos|", ep, " |d normal|", en)
        worst_d = max(worst_d, ed)
        worst_p = max(worst_p, ep)
        worst_n = max(worst_n, en)
    assert_equal(len(refc), want, label + ": MuJoCo's contact count moved; the scene no longer tests what it says")
    assert_equal(matched, len(refc), label + ": a pair MuJoCo makes a speculative contact on has none here")
    assert_equal(len(our), len(refc), label + ": a contact here on a pair MuJoCo has none on")
    assert_true(worst_d <= tol and worst_p <= tol_where and worst_n <= tol_where,
                label + ": worst |d dist| " + String(worst_d) + " |d pos| " + String(worst_p)
                + " |d normal| " + String(worst_n))


comptime HEAD = String("""<mujoco>
  <option timestep="0.01" gravity="0 0 0">
    <flag speculative="enable" multiccd="disable"/>
  </option>
  <worldbody>
""")
comptime TAIL = String("""  </worldbody>
</mujoco>""")


def _zeros(n: Int) -> List[Float64]:
    var q = List[Float64]()
    for _ in range(n):
        q.append(0.0)
    return q^


def test_straight_onto_a_wall() raises:
    """MuJoCo's own scene, one witness pair each: a sphere, a tilted box and
    a capsule at -50 m/s on a 4 cm wall."""
    var xml = HEAD + String("""    <geom name="wall" type="box" size="1.0 1.0 0.02"/>
    <body pos="-0.4 0 0.25"><freejoint/><geom type="sphere" size="0.04"/></body>
    <body pos="0 0 0.25" euler="17 -9 31"><freejoint/><geom type="box" size="0.04 0.03 0.05"/></body>
    <body pos="0.4 0 0.25" euler="25 40 0"><freejoint/><geom type="capsule" size="0.03 0.02"/></body>
""") + TAIL
    var qv = _zeros(18)
    qv[2] = -50.0
    # the sphere spins: a sphere's rotation moves none of its surface and
    # must not enter its sweep
    qv[3] = 40.0
    qv[4] = -25.0
    qv[8] = -50.0
    qv[14] = -50.0
    _compare(String("straight onto a wall"), xml, qv, 3)


def test_spinning_and_oblique() raises:
    """Rotation enters the bound (`|dw| * rbound`), the pose advance and the
    witnesses' own displacement: a box and a capsule, each tumbling and
    coming in at an angle."""
    var xml = HEAD + String("""    <geom name="wall" type="box" size="2.0 1.0 0.02"/>
    <body pos="-0.9 0 0.20" euler="10 20 30"><freejoint/><geom type="box" size="0.04 0.03 0.05"/></body>
    <body pos="-0.3 0 0.22" euler="50 10 0"><freejoint/><geom type="capsule" size="0.03 0.05"/></body>
""") + TAIL
    var qv = _zeros(12)
    for b in range(2):
        qv[6 * b + 0] = 6.0 - 3.0 * Float64(b)
        qv[6 * b + 1] = 2.0
        qv[6 * b + 2] = -30.0 - 4.0 * Float64(b)
        qv[6 * b + 3] = 25.0
        qv[6 * b + 4] = -40.0 + 15.0 * Float64(b)
        qv[6 * b + 5] = 30.0
    _compare(String("spinning and oblique"), xml, qv, 2)


def test_curved_geoms() raises:
    """A cylinder and an ellipsoid tumbling onto a box, and a spinning
    capsule onto a cylinder: `TOL_SMOOTH` on where, `TOL` on `dist`. The
    capsule passes half a metre over the wall, close enough for its sweep to
    start an advancement that must find nothing."""
    var xml = HEAD + String("""    <geom name="wall" type="box" size="2.0 1.0 0.02"/>
    <geom type="cylinder" size="0.04 0.03" pos="0.3 0.52 0.51" euler="40 10 0"/>
    <body pos="0.3 0 0.20" euler="35 -20 0"><freejoint/><geom type="cylinder" size="0.04 0.03"/></body>
    <body pos="0.9 0 0.20" euler="15 25 5"><freejoint/><geom type="ellipsoid" size="0.05 0.03 0.02"/></body>
    <body pos="-0.3 0.5 0.5" euler="0 70 20"><freejoint/><geom type="capsule" size="0.03 0.06"/></body>
""") + TAIL
    var qv = _zeros(18)
    for b in range(2):
        qv[6 * b + 0] = 3.0 * Float64(b)
        qv[6 * b + 1] = 2.0
        qv[6 * b + 2] = -38.0 - 4.0 * Float64(b)
        qv[6 * b + 3] = 25.0
        qv[6 * b + 4] = -10.0 + 15.0 * Float64(b)
        qv[6 * b + 5] = 30.0
    qv[12] = 50.0
    qv[16] = -30.0
    _compare(String("curved geoms"), xml, qv, 3, TOL, TOL_SMOOTH)


def test_the_sixteen_steps_run_out() raises:
    """MuJoCo's own case for the cap: a box 2 cm above the wall, 20 cm
    sideways and 5 cm down per step, spinning at 500 rad/s about the
    vertical. The rotation term swamps the bound, sixteen steps do not reach
    the target, and the linear extrapolation finishes."""
    var xml = HEAD + String("""    <geom name="wall" type="box" size="2.0 1.0 0.02"/>
    <body pos="-0.10 0 0.09"><freejoint/><geom type="box" size="0.04 0.04 0.05"/></body>
""") + TAIL
    var qv = _zeros(6)
    qv[0] = 20.0
    qv[2] = -5.0
    qv[5] = 500.0
    _compare(String("the sixteen steps run out"), xml, qv, 1)


def test_two_moving_bodies() raises:
    """Both geoms sweep: the weights `s_i / (s1 + s2)` of the position and
    the relative displacement are both geoms'."""
    var xml = HEAD + String("""    <body pos="-0.3 0 0" euler="20 30 0"><freejoint/><geom type="box" size="0.04 0.03 0.05"/></body>
    <body pos="0.3 0.01 0.02"><freejoint/><geom type="sphere" size="0.04"/></body>
    <body pos="-0.3 1 0" euler="0 70 20"><freejoint/><geom type="capsule" size="0.03 0.06"/></body>
    <body pos="0.3 1.02 0.01" euler="40 10 0"><freejoint/><geom type="box" size="0.04 0.05 0.03"/></body>
""") + TAIL
    var qv = _zeros(24)
    qv[0] = 30.0
    qv[3] = 10.0
    qv[4] = 20.0
    qv[6] = -25.0
    qv[12] = 26.0
    qv[16] = -30.0
    qv[18] = -28.0
    qv[21] = 15.0
    _compare(String("two moving bodies"), xml, qv, 2)


def test_onto_a_plane() raises:
    """A plane is not GJK's: one support call along its normal. A sphere and
    an ellipsoid have no face, so the manifold MuJoCo always asks for with a
    plane is their one point."""
    var xml = HEAD + String("""    <geom name="floor" type="plane" size="3 3 0.1" euler="6 -4 0"/>
    <body pos="-0.4 0 0.30"><freejoint/><geom type="sphere" size="0.04"/></body>
    <body pos="0.4 0 0.30" euler="15 25 5"><freejoint/><geom type="ellipsoid" size="0.05 0.03 0.02"/></body>
""") + TAIL
    var qv = _zeros(12)
    qv[0] = 4.0
    qv[2] = -45.0
    qv[8] = -40.0
    qv[9] = 20.0
    qv[10] = 30.0
    _compare(String("onto a plane"), xml, qv, 2, TOL, TOL_SMOOTH)


def test_a_slow_geom_makes_none() raises:
    """The threshold: a geom whose travel over the step is under the pair's
    smallest half-extent is left to the ordinary collider. The sphere moves
    3.9 cm a step and its radius is 4 cm; the wall is 5 cm thick (half)."""
    var xml = HEAD + String("""    <geom name="wall" type="box" size="1.0 1.0 0.05"/>
    <body pos="0 0 0.12"><freejoint/><geom type="sphere" size="0.04"/></body>
""") + TAIL
    var qv = _zeros(6)
    qv[2] = -3.9
    _compare(String("a slow geom"), xml, qv, 0)
    qv[2] = -4.1
    _compare(String("the same, just fast"), xml, qv, 1)


def test_a_mesh() raises:
    """A hull against a box wall and against a moving sphere: the hill
    climb's seed lives across the advancement's queries."""
    var xml = String("""<mujoco>
  <option timestep="0.01" gravity="0 0 0">
    <flag speculative="enable" multiccd="disable"/>
  </option>
  <asset><mesh name="notch" file="tests/physics3d/assets/notch.stl"/></asset>
  <worldbody>
    <geom name="wall" type="box" size="1.0 1.0 0.02"/>
    <body pos="-0.3 0 0.30" euler="20 35 10"><freejoint/><geom type="mesh" mesh="notch"/></body>
    <body pos="0.5 0 0.60" euler="-30 5 40"><freejoint/><geom type="mesh" mesh="notch"/></body>
    <body pos="0.5 0.02 0.25"><freejoint/><geom type="sphere" size="0.04"/></body>
  </worldbody>
</mujoco>""")
    var qv = _zeros(18)
    qv[2] = -30.0
    qv[3] = 12.0
    qv[4] = -20.0
    qv[8] = -14.0
    qv[9] = 8.0
    qv[14] = 16.0
    _compare(String("a mesh"), xml, qv, 2)


def test_a_geom_off_its_body_centre() raises:
    """The geom's velocity is the BODY's at the geom's centre: a box and a
    capsule mounted 6 cm from their body's centre of mass, the body
    spinning, so that `w x r` is most of the geom's motion.

    The capsule is a near miss, kept on purpose: at this spin it ends the
    step 1.9 mm above the wall (measured with `mj_geomDistance` on the
    advanced pose) and the advancement leaves by `t >= 1`, in MuJoCo as
    here; at 97.25 % of the spin both make the contact, with the same
    `dist` to 1e-16, and at 97.5 % neither does."""
    var bodies = String("""    <body pos="-0.5 0 0.20" euler="10 20 30"><freejoint/>
      <geom type="sphere" size="0.03" mass="2"/>
      <geom type="box" size="0.03 0.02 0.03" pos="0.06 0.01 -0.02" mass="0.1"/></body>
    <body pos="0.5 0 0.22" euler="50 10 0"><freejoint/>
      <geom type="sphere" size="0.03" mass="2"/>
      <geom type="capsule" size="0.02 0.03" pos="-0.05 0.03 0.02" mass="0.1"/></body>
""") + TAIL
    var xml = HEAD + String("""    <geom name="wall" type="box" size="2.0 1.0 0.02"/>
""") + bodies
    var qv = _zeros(12)
    qv[2] = -20.0
    qv[3] = 60.0
    qv[4] = -90.0
    qv[8] = -22.0
    qv[9] = -70.0
    qv[10] = 80.0
    _ = _compare_any(String("a geom off its body's centre"), xml, qv)
    # ⚠ ON A LEVEL WALL THE LEVER ARM'S HORIZONTAL PART IS INVISIBLE: the
    # contact is the same corner whatever the geom drifts sideways (a
    # mutation that dropped `w x r` from the x displacement passed the
    # level scene). Tilted, every component is in `n . dx`. One tilt makes
    # the off-centre box's contact, the other the off-centre capsule's.
    var tilt_a = HEAD + String("""    <geom name="wall" type="box" size="2.0 1.0 0.02" euler="-6 5 0"/>
""") + bodies
    var na = _compare_any(String("off-centre, wall tilted (-6, 5)"), tilt_a, qv)
    var tilt_b = HEAD + String("""    <geom name="wall" type="box" size="2.0 1.0 0.02" euler="5 -7 0"/>
""") + bodies
    var nb = _compare_any(String("off-centre, wall tilted (5, -7)"), tilt_b, qv)
    assert_true(na[2] == 1 and nb[4] == 1,
                "the off-centre box (geom 2) and capsule (geom 4) should each get a contact on a tilted wall")


def test_a_margin() raises:
    """With a margin the contact is made at the margin, not at the surface:
    it enters the target clearance, the first test (`dist0 <= margin`), the
    reach and the distance the contact is given."""
    var xml = HEAD + String("""    <geom name="wall" type="box" size="1.0 1.0 0.02" margin="0.004"/>
    <body pos="-0.4 0 0.25"><freejoint/><geom type="sphere" size="0.04" margin="0.006"/></body>
    <body pos="0 0 0.25" euler="17 -9 31"><freejoint/><geom type="box" size="0.04 0.03 0.05" margin="0.002"/></body>
    <body pos="0.4 0 0.25" euler="25 40 0"><freejoint/><geom type="capsule" size="0.03 0.02"/></body>
""") + TAIL
    var qv = _zeros(18)
    qv[2] = -50.0
    qv[8] = -44.0
    qv[9] = 20.0
    qv[14] = -47.0
    _compare(String("a margin"), xml, qv, 3)


def _compare_any(label: String, xml: String, qvel: List[Float64]) raises -> List[Int]:
    """`_compare` for a scene with several geoms on a body, where the
    contacts MuJoCo makes are whatever they are: at least two, and every one
    matched. Returns MuJoCo's contact count for each geom of the scene."""
    var refc = _mj_contacts(xml, qvel)
    var our = _our_contacts(xml, qvel)
    print("===", label, ": MuJoCo", len(refc), "contacts, ours", len(our))
    for j in range(len(our)):
        print("  ours: geoms", our[j].g1, our[j].g2, " dist", our[j].dist)
    assert_true(len(refc) >= 2, label + ": MuJoCo makes fewer than two contacts; the scene tests little")
    assert_equal(len(our), len(refc), label + ": contact counts differ")
    var worst = 0.0
    for i in range(len(refc)):
        var found = -1
        for j in range(len(our)):
            if our[j].g1 == refc[i].g1 and our[j].g2 == refc[i].g2:
                found = j
        assert_true(found >= 0, label + ": a pair MuJoCo has a contact on has none here")
        var e = abs(our[found].dist - refc[i].dist)
        for k in range(3):
            e = max(e, abs(our[found].pos[k] - refc[i].pos[k]))
            e = max(e, abs(our[found].nrm[k] - refc[i].nrm[k]))
        print("  geoms", refc[i].g1, refc[i].g2, " dist", refc[i].dist, " worst difference", e)
        worst = max(worst, e)
    assert_true(worst <= TOL, label + ": worst difference " + String(worst))
    var per_geom: List[Int] = [0, 0, 0, 0, 0, 0, 0, 0]
    for i in range(len(refc)):
        per_geom[refc[i].g1] += 1
        per_geom[refc[i].g2] += 1
    return per_geom^


# ─── the manifold ────────────────────────────────────────────────────────────

comptime HEAD_M = String("""<mujoco>
  <option timestep="0.01" gravity="0 0 0">
    <flag speculative="enable"/>
  </option>
  <worldbody>
""")


def _compare_multi(
    label: String, xml: String, qvel: List[Float64], want: List[Int],
    tol: Float64 = TOL, tol_where: Float64 = TOL,
) raises:
    """Several contacts a pair: each of MuJoCo's is matched to the nearest of
    ours on the same two geoms. `want` is MuJoCo's count for each pair, in
    its order; a scene that stops making them is a scene that stopped
    testing."""
    var refc = _mj_contacts(xml, qvel)
    var our = _our_contacts(xml, qvel, True)
    print("===", label, ": MuJoCo", len(refc), "contacts, ours", len(our))
    var counts = List[Int]()
    var last1 = -1
    var last2 = -1
    for i in range(len(refc)):
        if refc[i].g1 != last1 or refc[i].g2 != last2:
            counts.append(0)
            last1 = refc[i].g1
            last2 = refc[i].g2
        counts[len(counts) - 1] += 1
    var cs = String("")
    for i in range(len(counts)):
        cs += String(counts[i]) + " "
    print("  MuJoCo's contacts by pair:", cs)
    assert_equal(len(counts), len(want), label + ": MuJoCo's pairs moved")
    for i in range(len(want)):
        assert_equal(counts[i], want[i], label + ": MuJoCo's count on pair " + String(i) + " moved")
    assert_equal(len(our), len(refc), label + ": contact counts differ")
    var used = List[Bool]()
    for _ in range(len(our)):
        used.append(False)
    var worst_d = 0.0
    var worst_p = 0.0
    var worst_n = 0.0
    for i in range(len(refc)):
        var best = -1
        var bestd = 1e30
        for j in range(len(our)):
            if used[j] or our[j].g1 != refc[i].g1 or our[j].g2 != refc[i].g2:
                continue
            var dd = 0.0
            for k in range(3):
                dd = max(dd, abs(our[j].pos[k] - refc[i].pos[k]))
            if dd < bestd:
                bestd = dd
                best = j
        assert_true(best >= 0, label + ": a contact of MuJoCo's has no pair here")
        used[best] = True
        var en = 0.0
        for k in range(3):
            en = max(en, abs(our[best].nrm[k] - refc[i].nrm[k]))
        worst_p = max(worst_p, bestd)
        worst_n = max(worst_n, en)
        worst_d = max(worst_d, abs(our[best].dist - refc[i].dist))
    print("  worst |d dist|", worst_d, " |d pos|", worst_p, " |d normal|", worst_n)
    assert_true(worst_d <= tol and worst_p <= tol_where and worst_n <= tol_where,
                label + ": worst |d dist| " + String(worst_d) + " |d pos| " + String(worst_p)
                + " |d normal| " + String(worst_n))


def test_manifold_on_a_box() raises:
    """MuJoCo's own scene as it ships it: the box lands FLAT on the wall and
    gets four contacts, from the GJK manifold on a box against a box (the
    ordinary collider for that pair is `mjc_BoxBox`). Then a capsule lying
    flat (two), a cylinder on its cap (four) and a box on an edge (two)."""
    var xml = HEAD_M + String("""    <geom name="wall" type="box" size="2.0 1.0 0.02"/>
    <body pos="-1.2 0 0.25"><freejoint/><geom type="sphere" size="0.04"/></body>
    <body pos="-0.8 0 0.25"><freejoint/><geom type="box" size="0.04 0.04 0.04"/></body>
    <body pos="-0.4 0 0.25"><freejoint/><geom type="capsule" size="0.03 0.02"/></body>
    <body pos="0.0 0 0.25" euler="0 90 0"><freejoint/><geom type="capsule" size="0.03 0.05"/></body>
    <body pos="0.4 0 0.25"><freejoint/><geom type="cylinder" size="0.04 0.03"/></body>
    <body pos="0.8 0 0.25" euler="45 0 0"><freejoint/><geom type="box" size="0.04 0.04 0.04"/></body>
""") + TAIL
    var qv = _zeros(36)
    for b in range(6):
        qv[6 * b + 2] = -50.0
    var want: List[Int] = [1, 4, 1, 2, 4, 2]
    _compare_multi(String("manifold on a box"), xml, qv, want, TOL, TOL_SMOOTH)


def test_manifold_on_a_plane() raises:
    """A plane always asks for the manifold: a box flat (four), a box
    coming down on a corner (four all the same: against a plane there is no
    face tolerance, the box's most downward face is taken whole and every
    vertex of it inside the padded margin is a contact), a capsule lying
    (two), a cylinder on its cap (four), a hull (four)."""
    var xml = String("""<mujoco>
  <option timestep="0.01" gravity="0 0 0">
    <flag speculative="enable"/>
  </option>
  <asset><mesh name="notch" file="tests/physics3d/assets/notch.stl"/></asset>
  <worldbody>
    <geom name="floor" type="plane" size="4 4 0.1"/>
    <body pos="-1.2 0 0.30"><freejoint/><geom type="box" size="0.04 0.05 0.03"/></body>
    <body pos="-0.6 0 0.30" euler="35 40 10"><freejoint/><geom type="box" size="0.04 0.05 0.03"/></body>
    <body pos="0.0 0 0.30" euler="0 90 0"><freejoint/><geom type="capsule" size="0.03 0.05"/></body>
    <body pos="0.6 0 0.30"><freejoint/><geom type="cylinder" size="0.04 0.03"/></body>
    <body pos="1.2 0 0.40"><freejoint/><geom type="mesh" mesh="notch"/></body>
  </worldbody>
</mujoco>""")
    var qv = _zeros(30)
    for b in range(5):
        qv[6 * b + 2] = -45.0
    var want: List[Int] = [4, 4, 2, 4, 4]
    _compare_multi(String("manifold on a plane"), xml, qv, want, TOL, TOL_SMOOTH)


def test_a_thin_card_slightly_tilted() raises:
    """MuJoCo's `SlightlyTiltedThinCardGetsFourFaceContacts`: a card 0.7 mm
    thick, 0.2 degrees off a pad, at 2 m/s — four contacts on the face."""
    var xml = String("""<mujoco>
  <option timestep="0.008" gravity="0 0 0">
    <flag speculative="enable"/>
  </option>
  <worldbody>
    <geom name="pad" type="box" size="0.026 0.014 0.0032"/>
    <body name="card" pos="0 0 0.00385" euler="0.2 0 0">
      <freejoint/>
      <geom type="box" size="0.032 0.047 0.00035" mass="0.002"/>
    </body>
  </worldbody>
</mujoco>""")
    var qv = _zeros(6)
    qv[2] = -2.0
    var want: List[Int] = [4]
    _compare_multi(String("a thin card"), xml, qv, want)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
