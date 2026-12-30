"""A 2D flex (a towel) stepped under `discrete`, against MuJoCo 4.2.

WHAT IS HELD

A towel (`flexcomp type="grid" dim="2"`, membrane and bending), deformed and
moving, under `integrator="discrete"` with Newton: every step's vertex
positions and velocities, and its number of contacts, against MuJoCo's.

  * in the air (both cones; the cone only selects the Newton leg);
  * landing on a tilted plane (contacts on the vertices, `mjc_PlaneFlex`),
    both cones, and with D0's contact parameters;
  * landing on a box, a sphere, a capsule above the plane (contacts on the
    triangles, `flex/tri.mojo`, each weighing its three vertices).

The bending alone and the landings on a box, a sphere and a capsule are
compared STEP BY STEP, each step from MuJoCo's own state (`resync`): since 4.2
MuJoCo leaves itself on them. Four copies started 2e-17 apart end 1.1e-9
(bending), 4.6e-3 (box, another contact count on 261 steps of 400), 7.2e-6
(sphere) and 2.5e-5 (capsule) from one another, against 3.5e-15 in the air, so
a free run says nothing past the first tens of steps.

What it holds together: the shell's force (`flex/shell.mojo`, its own gate
is `test_flex_shell_vs_mujoco`) and its stiffness IN THE METRIC: `FlexWorld`
hands `(h^2 + h damping) K` to the sparse metric as entries and `-h K qvel`
as the start's shift (`metric_shift`), MuJoCo's `efm_K` and `efm_c`.

The model is MuJoCo's compiled one, written out as plain bodies on slides for
our loader; the shell's arrays are MuJoCo's compiled ones.

NON-VACUITY. MuJoCo's own Euler on the same scene must end elsewhere (it
blows up on a cloth: the metric is what holds it), and the towel must
deform: its edges' lengths must move off the rest lengths by a measured
amount.

Run with:
    pixi run mojo run -I . tests/physics3d/test_flex_shell_step_vs_mujoco.mojo
"""

from std.math import abs
from std.python import Python, PythonObject
from std.testing import assert_true, TestSuite

from noeira.physics3d.fields import Data, Model, DynDims
from noeira.physics3d.types import ConeType
from noeira.physics3d.parser.full_parser import parse_xml_full
from noeira.physics3d.parser.runtime_load import (
    dims_from_flat, build_model_runtime, spec_fields_runtime,
)
from noeira.physics3d.integrator.euler import EulerIntegrator
from noeira.physics3d.flex import FlexWorld, FlexShell, ShellBody
from noeira.physics3d.gpu.constants import (
    META_IDX_NUM_CONTACTS, CONTACT_SIZE, CONTACT_IDX_DIST,
)

comptime DT = DType.float64
comptime S = Scalar[DT]

comptime PY = String("""
import numpy as np
def verts_of(m):
    nv = int(m.flex_vertnum[0])
    return [int(b) for b in m.flex_vertbodyid[:nv]]
def plain_xml(m, cone):
    vb = set(verts_of(m))
    o = m.opt
    s = ('<mujoco>\\\\n  <option timestep="%r" integrator="Euler" cone="%s" impratio="%r" gravity="%r %r %r"'
         ' tolerance="%r" iterations="%d"/>\\\\n  <worldbody>\\\\n') % (
        float(o.timestep), cone, float(o.impratio), float(o.gravity[0]), float(o.gravity[1]), float(o.gravity[2]),
        float(o.tolerance), int(o.iterations))
    for g in range(m.ngeom):
        assert m.geom_bodyid[g] == 0 and m.geom_type[g] in (0, 2, 3, 4, 5, 6), "planes, spheres, capsules, ellipsoids, cylinders and boxes of the world are written"
        p = m.geom_pos[g]; q = m.geom_quat[g]; f = m.geom_friction[g]; sr = m.geom_solref[g]; si = m.geom_solimp[g]
        z = m.geom_size[g]
        shape = {0: 'type="plane" size="3 3 .1"', 2: 'type="sphere" size="%r"' % float(z[0]),
                 3: 'type="capsule" size="%r %r"' % (float(z[0]), float(z[1])),
                 4: 'type="ellipsoid" size="%r %r %r"' % (float(z[0]), float(z[1]), float(z[2])),
                 5: 'type="cylinder" size="%r %r"' % (float(z[0]), float(z[1])),
                 6: 'type="box" size="%r %r %r"' % (float(z[0]), float(z[1]), float(z[2]))}[int(m.geom_type[g])]
        s += ('    <geom ' + shape + ' pos="%r %r %r" quat="%r %r %r %r" friction="%r %r %r" margin="%r" gap="%r"'
              ' condim="%d" priority="%d" contype="%d" conaffinity="%d" solref="%r %r" solimp="%r %r %r %r %r"/>\\\\n') % (
            float(p[0]), float(p[1]), float(p[2]), float(q[0]), float(q[1]), float(q[2]), float(q[3]),
            float(f[0]), float(f[1]), float(f[2]), float(m.geom_margin[g]), float(m.geom_gap[g]),
            int(m.geom_condim[g]), int(m.geom_priority[g]), int(m.geom_contype[g]), int(m.geom_conaffinity[g]),
            float(sr[0]), float(sr[1]), float(si[0]), float(si[1]), float(si[2]), float(si[3]), float(si[4]))
    for b in range(1, m.nbody):
        p = m.body_pos[b]; i = m.body_inertia[b]
        assert b in vb
        s += '    <body pos="%r %r %r">\\\\n      <inertial pos="0 0 0" mass="%r" diaginertia="%r %r %r"/>\\\\n' % (
            float(p[0]), float(p[1]), float(p[2]), float(m.body_mass[b]), float(i[0]), float(i[1]), float(i[2]))
        s += ('      <joint type="slide" axis="1 0 0"/>\\\\n      <joint type="slide" axis="0 1 0"/>\\\\n'
              '      <joint type="slide" axis="0 0 1"/>\\\\n    </body>\\\\n')
    return s + '  </worldbody>\\\\n</mujoco>\\\\n'
def assumptions(m):
    vb = np.array(verts_of(m)); n = len(vb)
    return bool(m.nflex == 1 and m.flex_dim[0] == 2 and m.flex_interp[0] == 0 and np.all(m.geom_bodyid == 0)
                and m.nv == 3 * n and m.nq == m.nv and m.nbody == n + 1
                and np.all(vb == np.arange(1, n + 1)) and np.all(m.body_parentid[1:] == 0)
                and np.all(m.jnt_type == 2) and np.allclose(m.jnt_axis.reshape(-1, 3, 3), np.eye(3))
                and np.all(m.body_quat[1:] == np.array([1.0, 0, 0, 0])) and np.all(m.body_ipos[1:] == 0)
                and np.all(m.qpos0 == 0) and np.all(m.dof_damping == 0) and np.all(m.jnt_stiffness == 0)
                and np.all(m.dof_armature == 0))
""")

# Measured with the routines in place, both sides at tolerance 1e-14, over
# 300 steps: positions 1.1e-14 to 1.8e-14, velocities 1.1e-13 to 2.4e-13.
comptime TOL: Float64 = 2e-12


def _floats(o: PythonObject) raises -> List[S]:
    var n = Int(py=o.size)
    var l = o.flatten().tolist()
    var out = List[S](capacity=n)
    for i in range(n):
        out.append(S(Float64(py=l[i])))
    return out^


def _ints(o: PythonObject) raises -> List[Int]:
    var n = Int(py=o.size)
    var l = o.flatten().tolist()
    var out = List[Int](capacity=n)
    for i in range(n):
        out.append(Int(py=l[i]))
    return out^


def _towel(n: Int, elastic2d: String, damping: String, z: String = "0.5", contact: String = "") -> String:
    var sp = 0.14 / Float64(n - 1)
    return (
        String('<flexcomp type="grid" count="') + String(n) + " " + String(n) + ' 1" spacing="'
        + String(sp) + " " + String(sp) + " " + String(sp)
        + '" pos="0 0 ' + z + '" dim="2" radius=".002" mass="0.0075" name="towel">'
        + '<elasticity young="1e6" poisson="0.3" thickness="3e-4" damping="' + damping
        + '" elastic2d="' + elastic2d + '"/><contact selfcollide="none" ' + contact + '/></flexcomp>'
    )


comptime PLANE = String('<geom type="plane" size="3 3 .1" pos="0 0 0" euler="6 -9 0" friction="0.7 0.01 0.001"/>')


def _capsules_like_ours(mujoco: PythonObject) raises -> Bool:
    """Whether this MuJoCo collides a capsule with a cloth as we do: 4.2's way
    (`flex/tri.mojo`)."""
    return String(py=mujoco.__version__).startswith("4.2.")


def _case[CONE: Int](
    label: String, n: Int, elastic2d: String, steps: Int,
    damping: String = "1e-2", h: String = "2e-3", tolerance: String = "1e-14",
    tol: Float64 = TOL, geoms: String = "", z: String = "0.5",
    contact: String = "", min_tri: Int = 0, resync: Bool = False,
) raises:
    var mujoco = Python.import_module("mujoco")
    var np = Python.import_module("numpy")
    var ns = Python.dict()
    _ = Python.evaluate("exec")(PY, ns)
    var cone = String("pyramidal")
    comptime if CONE == ConeType.ELLIPTIC:
        cone = String("elliptic")
    var scene = (
        String('<mujoco>\n  <option solver="Newton" timestep="') + h + '" integrator="INTEGRATOR" cone="' + cone
        + '" tolerance="' + tolerance + '" iterations="500"/>\n  <size memory="50M"/>\n  <worldbody>\n    '
        + geoms + '\n    ' + _towel(n, elastic2d, damping, z, contact) + '\n  </worldbody>\n</mujoco>\n'
    )
    var mm = mujoco.MjModel.from_xml_string(scene.replace("INTEGRATOR", "discrete"))
    var md = mujoco.MjData(mm)
    var me_ = mujoco.MjModel.from_xml_string(scene.replace("INTEGRATOR", "Euler"))
    var de_ = mujoco.MjData(me_)
    assert_true(Bool(py=ns["assumptions"](mm)), "MuJoCo's compiled towel is not what this fixture assumes")
    var nvert = Int(py=mm.flex_vertnum[0])
    var nv = Int(py=mm.nv)

    var xml = String(py=ns["plain_xml"](mm, cone))
    var fmd = parse_xml_full(xml, String("."))
    var dims = dims_from_flat(fmd, max_contacts=1024, nmesh_verts=8)
    assert_true(dims.get_nv() == nv, "the plain model does not have MuJoCo's nv")
    var m = Model[DT, DynDims](dims)
    build_model_runtime[DT](fmd, dims, m)
    var sf = spec_fields_runtime[DT](fmd, dims, m)
    var d = Data[DT, DynDims, 1](dims)

    var ne = Int(py=mm.flex_edgenum[0])
    var nel = Int(py=mm.flex_elemnum[0])
    var stiff = List[S]()
    if Int(py=mm.flex_stiffnessadr[0]) >= 0:
        var k = _floats(mm.flex_stiffness)
        if k[0] != S(0):
            for t in range(nel):
                for q in range(6):
                    stiff.append(k[21 * t + q])
    var bend = List[S]()
    if Int(py=mm.flex_bendingadr[0]) >= 0:
        bend = _floats(mm.flex_bending)
    var shell = FlexShell[DT](
        nvert, _ints(mm.flex_elem), _ints(mm.flex_elemedge), _ints(mm.flex_edge),
        _ints(mm.flex_edgeflap), stiff^, bend^, _floats(mm.flexedge_length0),
        S(Float64(py=mm.flex_damping[0])),
    )
    var qadr = List[Int]()
    var dofadr = List[Int]()
    for i in range(nvert):
        qadr.append(3 * i)
        dofadr.append(3 * i)
    var vert0 = List[S]()
    var bp = _floats(mm.body_pos)
    for i in range(nvert):
        for r in range(3):
            vert0.append(bp[3 * (i + 1) + r])
    var integ = EulerIntegrator[
        DT, DynDims, CONE, 1, "newton", MAX_CONDIM=3, NOSLIP_ITER=0,
        CRBA_TREEWALK=True, FLEX=FlexWorld[DT], DISCRETE=True,
    ](dims)
    var sb = ShellBody[DT](shell^, vert0^, qadr^, dofadr^, S(Float64(py=mm.opt.timestep)))
    var vbody = List[Int]()
    for i in range(nvert):
        vbody.append(i + 1)
    sb.set_contact(
        vbody^, S(Float64(py=mm.flex_radius[0])), S(Float64(py=mm.flex_margin[0])),
        S(Float64(py=mm.flex_gap[0])), Int(py=mm.flex_condim[0]), Int(py=mm.flex_priority[0]),
        Int(py=mm.flex_contype[0]), Int(py=mm.flex_conaffinity[0]), _floats(mm.flex_friction),
        _floats(mm.flex_solref), _floats(mm.flex_solimp),
    )
    integ.flex.add_shell(sb^)

    # deformed and moving: a few mm of noise, a spin and a kick
    var rng = np.random.default_rng(7)
    var q0 = rng.standard_normal(nv) * 0.002
    var v0 = rng.standard_normal(nv) * 0.05
    var q0l = q0.tolist()
    var v0l = v0.tolist()
    md.qpos[:] = q0
    md.qvel[:] = v0
    de_.qpos[:] = q0
    de_.qvel[:] = v0
    for i in range(nv):
        d.qpos.data[i] = sf.qpos0.data[i] + S(Float64(py=q0l[i]))
        d.qvel.data[i] = S(Float64(py=v0l[i]))

    var l0 = _floats(mm.flexedge_length0)
    var sys = Python.import_module("sys")
    sys.path.insert(0, "tests/physics3d")
    var own = Python.import_module("flex_spread").Spread(mm)
    var own_steps = 0  # steps on which MuJoCo leaves itself
    var worst_own = 0.0
    var ratio = 0.0
    var worst_q = 0.0
    var worst_v = 0.0
    var first_bad = -1
    var euler_apart = 0.0
    var most_strain = 0.0
    var count_mismatch = 0
    var first_count_mismatch = -1
    var touching = 0
    var most_con = 0
    var on_tri = 0
    var most_tangential = 0.0
    var cf = np.zeros(6)
    var worst_dist = 0.0
    for s in range(steps):
        if resync:
            var rq = md.qpos.tolist()
            var rv = md.qvel.tolist()
            var rw = md.qacc_warmstart.tolist()
            for i in range(nv):
                d.qpos.data[i] = sf.qpos0.data[i] + S(Float64(py=rq[i]))
                d.qvel.data[i] = S(Float64(py=rv[i]))
                d.qacc_warmstart.data[i] = S(Float64(py=rw[i]))
        var own_v = 0.0
        var own_n = True
        if resync:
            _ = own.step(md)
        for i in range(nv):
            d.qfrc.data[i] = S(0)
        integ.flex.apply_passive[DynDims, 1](d)
        integ.step["cpu"](d, m)
        mujoco.mj_step(mm, md)
        mujoco.mj_step(me_, de_)
        if resync:
            var ours_v = Python.list()
            for i in range(nv):
                ours_v.append(Float64(d.qvel.data[i]))
            var o = own.recheck(md, ours_v, tol)
            own_v = max(Float64(py=o[0]), Float64(py=o[1]))
            own_n = Bool(py=o[2])
            worst_own = max(worst_own, own_v)
        var loose = own_v > tol
        if loose:
            own_steps += 1
        var nc_mj = Int(py=md.ncon)
        var nc = Int(Float64(d.meta.data[META_IDX_NUM_CONTACTS]))
        if nc != nc_mj and own_n:
            count_mismatch += 1
            if first_count_mismatch < 0:
                first_count_mismatch = s
        if nc_mj > 0:
            touching += 1
        # the contacts' distances, as two sorted lists (the order differs:
        # MuJoCo's follows its BVH)
        if nc == nc_mj and nc > 0:
            var ours = np.zeros(nc)
            var theirs = np.zeros(nc)
            for c in range(nc):
                ours[c] = Float64(d.contacts.data[c * CONTACT_SIZE + CONTACT_IDX_DIST])
                theirs[c] = md.contact[c].dist
            var gap = Float64(py=np.abs(np.sort(ours) - np.sort(theirs)).max())
            if gap > worst_dist:
                worst_dist = gap
        if nc_mj > most_con:
            most_con = nc_mj
        for c in range(nc_mj):
            if Int(py=md.contact[c].elem[1]) >= 0:
                on_tri += 1
            if c == 0:
                mujoco.mj_contactForce(mm, md, 0, cf)
                var ft = abs(Float64(py=cf[1])) + abs(Float64(py=cf[2]))
                if ft > most_tangential:
                    most_tangential = ft
        var mq = md.qpos.flatten().tolist()
        var mv = md.qvel.flatten().tolist()
        var eq_ = de_.qpos.flatten().tolist()
        for i in range(nv):
            var de = abs(Float64(py=mq[i]) - Float64(py=eq_[i]))
            if not (de <= euler_apart):
                euler_apart = de
            var eq = abs(Float64(d.qpos.data[i]) - Float64(py=mq[i]))
            var ev = abs(Float64(d.qvel.data[i]) - Float64(py=mv[i]))
            if loose:
                ratio = max(ratio, max(eq, ev) / own_v)
                continue
            if eq > worst_q:
                worst_q = eq
            if ev > worst_v:
                worst_v = ev
            if first_bad < 0 and (eq > tol or ev > tol):
                first_bad = s
        var ll = md.flexedge_length.flatten().tolist()
        for e in range(ne):
            var st = abs(Float64(py=ll[e]) / Float64(l0[e]) - 1.0)
            if st > most_strain:
                most_strain = st
    print(" ", label, cone, "| steps", steps, "| worst |d qpos|", worst_q, " worst |d qvel|", worst_v,
          "| first step past the bound", first_bad)
    print("    largest edge strain", most_strain, "| MuJoCo's Euler ends this far from its discrete:", euler_apart,
          "| metric entries", len(integ.flex.ment_i))
    print("    steps touching", touching, "| contacts up to", most_con, "| on triangles", on_tri,
          "| steps with another contact count", count_mismatch, "(first", first_count_mismatch,
          ") | largest tangential force", most_tangential, "| contact distances", worst_dist)
    if resync:
        print("    steps where MuJoCo leaves itself", own_steps, "(by up to", worst_own,
              ") | this engine there, over MuJoCo's own spread", ratio)
        assert_true(ratio <= 10.0, "further from MuJoCo than ten times its own spread")
    assert_true(count_mismatch == 0, "not MuJoCo's number of contacts on some step")
    # measured 1.9e-15 (vertices on a plane) to 7.2e-15 (a capsule)
    assert_true(worst_dist <= 1e-13, "the contacts' distances are not MuJoCo's")
    if geoms.byte_length() > 0:
        assert_true(touching > steps // 4, "the towel hardly touched anything")
        assert_true(most_tangential > 1e-4, "no friction force: the tangent rows are not exercised")
    if min_tri > 0:
        assert_true(on_tri >= min_tri, "the towel hardly touched the geom over the plane (its triangles)")
    assert_true(not (euler_apart <= 1e3 * TOL), "Euler and discrete are the same motion: the metric is not exercised")
    assert_true(most_strain > 1e-3, "the towel hardly deformed")
    assert_true(worst_q <= tol, "the vertices' positions are not MuJoCo's")
    assert_true(worst_v <= tol, "the vertices' velocities are not MuJoCo's")


def test_falling_towel_elliptic() raises:
    print("--- shell under discrete: a towel in the air ---")
    _case[ConeType.ELLIPTIC]("7x7 both", 7, "both", 300)


def test_falling_towel_pyramidal() raises:
    _case[ConeType.PYRAMIDAL]("7x7 both", 7, "both", 300)


def test_membrane_alone() raises:
    _case[ConeType.ELLIPTIC]("7x7 stretch", 7, "stretch", 300)


def test_bending_alone() raises:
    _case[ConeType.ELLIPTIC]("7x7 bend", 7, "bend", 300, resync=True)


comptime BOX = String('<geom type="box" size=".04 .03 .02" pos="0.01 0.005 0.03" euler="5 10 20" friction="0.9 0.01 0.001"/>')
comptime BALL = String('<geom type="sphere" size=".035" pos="0.005 -0.01 0.03" friction="0.5 0.01 0.001"/>')
comptime CAPS = String('<geom type="capsule" size=".015 .05" pos="0 0.01 0.03" euler="90 20 0" friction="0.6 0.01 0.001"/>')


def test_landing_on_a_plane_elliptic() raises:
    print("--- shell under discrete: landing ---")
    _case[ConeType.ELLIPTIC]("9x9 onto a tilted plane", 9, "both", 400, geoms=PLANE, z="0.03")


def test_landing_on_a_plane_pyramidal() raises:
    _case[ConeType.PYRAMIDAL]("9x9 onto a tilted plane", 9, "both", 400, geoms=PLANE, z="0.03")


def test_landing_with_d0s_contact() raises:
    """D0's towel contact: condim 3, solref 0.01 1, solimp .95 .99 .0001,
    friction 0.3 (the plane's 0.7 wins)."""
    _case[ConeType.ELLIPTIC](
        "9x9, D0's contact", 9, "both", 400, geoms=PLANE, z="0.03",
        contact='condim="3" solref="0.01 1" solimp=".95 .99 .0001" friction="0.3"',
    )


def test_onto_a_box() raises:
    _case[ConeType.ELLIPTIC]("9x9 onto a box", 9, "both", 400, geoms=PLANE + BOX, z="0.08", min_tri=200, resync=True)


def test_onto_a_sphere() raises:
    _case[ConeType.ELLIPTIC]("9x9 onto a sphere", 9, "both", 400, geoms=PLANE + BALL, z="0.09", min_tri=200, resync=True)


def test_onto_a_capsule() raises:
    var mujoco = Python.import_module("mujoco")
    if not _capsules_like_ours(mujoco):
        print("  9x9 onto a capsule: SKIPPED, MuJoCo", String(py=mujoco.__version__), "has another one")
        return
    _case[ConeType.ELLIPTIC]("9x9 onto a capsule", 9, "both", 400, geoms=PLANE + CAPS, z="0.07", min_tri=200, resync=True)


def test_at_mujocos_default_tolerance() raises:
    """Both sides at `tolerance="1e-8"`. MuJoCo stops its conjugate
    gradient for `qacc_smooth` (`mj_effSolve`) at a relative residual of
    1e-8, and so does this engine (`SparseMetric.solve_smooth`, the same
    preconditioner): held at round-off. The stopping rule is what is
    tested: MuJoCo at 1e-8 ends 3.892082523e-08 from MuJoCo at 1e-14
    (`tol_third.py` in the D4 notes), and an exact solve here ended
    3.892082478e-08 from MuJoCo at 1e-8. The Newton must also take MuJoCo's
    smooth force (`qfrc_eff`), not `Mtilde qacc_smooth`, which carries the
    residual."""
    _case[ConeType.ELLIPTIC](
        "9x9 both, tolerance 1e-8", 9, "both", 200, tolerance="1e-8", tol=1e-12,
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
