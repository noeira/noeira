"""A flex landing on a plane, step for step against MuJoCo 4.2.

WHAT IS HELD

The whole chain of a flex contact inside this engine's step: the flex's
vertices from its nodes, the plane-against-vertex contacts and their
reduction, the contact's mixed parameters, margin and gap, its record with a
side that is a weighted set of node bodies, the rows and the solver weight
built from that set, the Newton solve under the pyramidal and the elliptic
cone, and the Euler update. Compared: every node's position and velocity
after every step, and the number of contacts of every step.

The two sides are built as in `test_flex_step_vs_mujoco`: MuJoCo compiles
`<flexcomp>`; the test writes from its compiled model the plain MJCF of the
nodes AND of the plane, loads it with this engine's loader, and hands the
integrator's `FlexWorld` the flex's arrays as MuJoCo compiled them.

⚠ THE SCENES ARE NOT SYMMETRIC, ON PURPOSE. The flex is kicked and the plane
is tilted about two axes: a flex at rest on a level plane with more than 50
vertices down keeps a selection of contacts decided by the last bit of its
vertices, differently here and in MuJoCo (`flex/collide.mojo`).

NON-VACUITY, per case: contacts on a good part of the steps, a tangential
force in MuJoCo's own contacts, and a bounce (the flex comes back up) except
for the stiff grid of the reduction case, which must instead have more than
50 candidates on some step.

Run with:
    pixi run mojo run -I . tests/physics3d/test_flex_contact_step_vs_mujoco.mojo
"""

from std.math import abs
from std.python import Python, PythonObject
from std.testing import assert_true, TestSuite

from noeira.physics3d.fields import Model, Data, DynDims
from noeira.physics3d.types import ConeType
from noeira.physics3d.parser.full_parser import parse_xml_full
from noeira.physics3d.parser.runtime_load import (
    dims_from_flat,
    build_model_runtime,
    spec_fields_runtime,
)
from noeira.physics3d.integrator.euler import EulerIntegrator
from noeira.physics3d.gpu.constants import META_IDX_NUM_CONTACTS
from noeira.physics3d.flex import (
    FlexInterp,
    FlexNodes,
    FlexBody,
    FlexWorld,
)

comptime DT = DType.float64
comptime S = Scalar[DT]

comptime PY = String("""
import numpy as np
def nodes_of(m):
    nn = int(m.flex_nodenum[0])
    return [int(b) for b in m.flex_nodebodyid[:nn]]
def plain_xml(m, cone):
    nb = set(nodes_of(m))
    o = m.opt
    s = ('<mujoco>\\\\n  <option timestep="%r" integrator="Euler" cone="%s" impratio="%r" gravity="%r %r %r"'
         ' tolerance="%r" iterations="%d" ccd_tolerance="%r" ccd_iterations="%d"/>\\\\n  <worldbody>\\\\n') % (
        float(o.timestep), cone, float(o.impratio), float(o.gravity[0]), float(o.gravity[1]), float(o.gravity[2]),
        float(o.tolerance), int(o.iterations), float(o.ccd_tolerance), int(o.ccd_iterations))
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
        s += '    <body pos="%r %r %r">\\\\n      <inertial pos="0 0 0" mass="%r" diaginertia="%r %r %r"/>\\\\n' % (
            float(p[0]), float(p[1]), float(p[2]), float(m.body_mass[b]), float(i[0]), float(i[1]), float(i[2]))
        assert b in nb
        s += ('      <joint type="slide" axis="1 0 0"/>\\\\n      <joint type="slide" axis="0 1 0"/>\\\\n'
              '      <joint type="slide" axis="0 0 1"/>\\\\n    </body>\\\\n')
    return s + '  </worldbody>\\\\n</mujoco>\\\\n'
def squash(m, d, a, b, lift, s):
    # the flex squashed onto a tilted plane through its centre: every tetrahedron flat
    nb = m.flex_nodebodyid[:m.flex_nodenum[0]]
    p0 = m.body_pos[nb]
    c = p0.mean(axis=0)
    for i, bid in enumerate(nb):
        adr = m.jnt_qposadr[m.body_jntadr[bid]]
        d.qpos[adr + 2] = lift - (1 - s) * (p0[i, 2] - c[2]) + a * (p0[i, 0] - c[0]) + b * (p0[i, 1] - c[1])
def assumptions(m):
    nb = np.array(nodes_of(m)); nn = len(nb)
    return bool(m.nflex == 1 and m.flex_centered[0] and m.nv == 3 * nn and m.nq == m.nv and m.nbody == nn + 1
                and np.all(nb == np.arange(1, nn + 1)) and np.all(m.body_parentid[1:] == 0)
                and np.all(m.jnt_type == 2) and np.allclose(m.jnt_axis.reshape(-1, 3, 3), np.eye(3))
                and np.all(m.body_quat[1:] == np.array([1.0, 0, 0, 0])) and np.all(m.body_ipos[1:] == 0)
                and np.all(m.body_pos[1:] == m.flex_node0[:nn]) and np.all(m.qpos0 == 0)
                and np.all(m.dof_damping == 0) and np.all(m.jnt_stiffness == 0) and np.all(m.dof_armature == 0)
                and np.all(getattr(m, "geom_solmix", 1) == 1) and np.all(getattr(m, "flex_solmix", 1) == 1))  # gone in 4.2
""")

# Measured with the routines in place: positions 3e-16 to 2.6e-15,
# velocities 3e-15 to 2.9e-13 (the largest are the quadratic cell and the
# 1,200 steps over the round geoms).
comptime TOL: Float64 = 1e-11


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


def _case[CONE: Int](
    label: String, plane_attr: String, flexcomp: String, steps: Int, want_positive: Bool = False,
    want_reduction: Bool = False, geom: String = "", min_vertices: Int = 500,
    flattened: Bool = False, every_geom: Bool = False, option: String = "",
) raises:
    var mujoco = Python.import_module("mujoco")
    var np = Python.import_module("numpy")
    var ns = Python.dict()
    _ = Python.evaluate("exec")(PY, ns)
    var cone = String("pyramidal")
    comptime if CONE == ConeType.ELLIPTIC:
        cone = String("elliptic")
    var scene = (
        String('<mujoco>\n  <option solver="Newton" timestep="1e-3" integrator="Euler" cone="') + cone
        + '" ' + option + '/>\n  <size memory="20M"/>\n  <worldbody>\n'
        + '    <geom name="floor" type="plane" size="3 3 .1" pos="0.3 -0.2 0.15" euler="6 -9 0" ' + plane_attr + '/>\n'
        + geom + flexcomp + '  </worldbody>\n</mujoco>\n'
    )
    var mm = mujoco.MjModel.from_xml_string(scene)
    var md = mujoco.MjData(mm)
    assert_true(Bool(py=ns["assumptions"](mm)), "MuJoCo's compiled flex is not what this fixture assumes")
    var nn = Int(py=mm.flex_nodenum[0])
    var nv = Int(py=mm.nv)

    var xml = String(py=ns["plain_xml"](mm, cone))
    var fmd = parse_xml_full(xml, String("."))
    # (two round geoms across a flattened flex keep 50 contacts each)
    var dims = dims_from_flat(fmd, max_contacts=128, nmesh_verts=8)
    assert_true(dims.get_nv() == nv, "the plain model does not have MuJoCo's nv")
    var m = Model[DT, DynDims](dims)
    build_model_runtime[DT](fmd, dims, m)
    var sf = spec_fields_runtime[DT](fmd, dims, m)
    var d = Data[DT, DynDims, 1](dims)

    var qadr = List[Int](capacity=nn)
    var dofadr = List[Int](capacity=nn)
    var node_body = List[Int](capacity=nn)
    for i in range(nn):
        qadr.append(3 * i)
        dofadr.append(3 * i)
        node_body.append(Int(py=mm.flex_nodebodyid[i]))
    var body = FlexBody[DT](
        FlexNodes[DT](
            FlexInterp[DT](
                Int(py=mm.flex_interp[0]),
                Int(py=mm.flex_cellnum[0][0]),
                Int(py=mm.flex_cellnum[0][1]),
                Int(py=mm.flex_cellnum[0][2]),
                S(Float64(py=mm.flex_damping[0])),
                _floats(mm.flex_node0),
                _floats(mm.flex_stiffness),
            ),
            qadr^,
            dofadr^,
        ),
        node_body^,
        _floats(mm.flex_vert0),
        _ints(mm.flex_vertcell),
        _ints(mm.flex_elem),
        _ints(mm.flex_elemlayer),
        Int(py=mm.flex_activelayers[0]),
        S(Float64(py=mm.flex_radius[0])),
        S(Float64(py=mm.flex_margin[0])),
        S(Float64(py=mm.flex_gap[0])),
        Int(py=mm.flex_condim[0]),
        Int(py=mm.flex_priority[0]),
        Int(py=mm.flex_contype[0]),
        Int(py=mm.flex_conaffinity[0]),
        _floats(mm.flex_friction),
        _floats(mm.flex_solref),
        _floats(mm.flex_solimp),
    )

    var integ = EulerIntegrator[
        DT, DynDims, CONE, 1, "newton", MAX_CONDIM=3, NOSLIP_ITER=0,
        CRBA_TREEWALK=True, FLEX=FlexWorld[DT],
    ](dims)
    integ.flex.add(body^)

    for i in range(nv):
        var v = 0.3 * Float64(py=np.sin(1.7 * Float64(i)))
        md.qvel[i] = v
        d.qvel.data[i] = S(v)
        d.qpos.data[i] = sf.qpos0.data[i]

    var worst_q = 0.0
    var worst_v = 0.0
    var first_bad = -1
    var steps_touching = 0
    var most_con = 0
    var count_mismatch = 0
    var first_count_mismatch = -1
    var lowest = 1e9
    var z_end = 0.0
    var most_tangential = 0.0
    var most_candidates = 0
    var on_elements = 0
    var on_vertices = 0
    var positive = 0
    var flat = 0
    var per_geom = List[Int](length=Int(py=mm.ngeom), fill=0)
    var cf = np.zeros(6)
    for s in range(steps):
        if flattened and s % 2 == 0:
            # every other step starts from a new flat pose (the flex springs
            # back within one step): the same state on both sides
            var fk = Float64(s)
            _ = ns["squash"](
                mm, md, 0.2 * Float64(py=np.sin(0.7 * fk)), 0.1 * Float64(py=np.cos(1.1 * fk)),
                0.004 * Float64(py=np.sin(0.37 * fk)), 1e-8,
            )
            var q0 = md.qpos.flatten().tolist()
            for i in range(nv):
                var v = 0.3 * Float64(py=np.sin(1.7 * Float64(i) + fk))
                md.qvel[i] = v
                d.qvel.data[i] = S(v)
                d.qpos.data[i] = S(Float64(py=q0[i]))
        for i in range(nv):
            d.qfrc.data[i] = S(0)
        integ.flex.apply_passive[DynDims, 1](d)
        integ.step["cpu"](d, m)
        if integ.flex.ncand > most_candidates:
            most_candidates = integ.flex.ncand
        flat += integ.flex.nflat
        mujoco.mj_step(mm, md)
        var nc_mj = Int(py=md.ncon)
        var nc = Int(Float64(d.meta.data[META_IDX_NUM_CONTACTS]))
        if nc != nc_mj:
            count_mismatch += 1
            if first_count_mismatch < 0:
                first_count_mismatch = s
        if nc_mj > 0:
            steps_touching += 1
        if nc_mj > most_con:
            most_con = nc_mj
        for c in range(nc_mj):
            if Float64(py=md.contact[c].dist) > 0.0:
                positive += 1
            per_geom[Int(py=md.contact[c].geom[0])] += 1
            if Int(py=md.contact[c].elem[1]) >= 0:
                on_elements += 1
            else:
                on_vertices += 1
            if c == 0:
                mujoco.mj_contactForce(mm, md, 0, cf)
                var ft = abs(Float64(py=cf[1])) + abs(Float64(py=cf[2]))
                if ft > most_tangential:
                    most_tangential = ft
        var mq = md.qpos.flatten().tolist()
        var mv = md.qvel.flatten().tolist()
        var zmean = 0.0
        for i in range(nv):
            var eq = abs(Float64(d.qpos.data[i]) - Float64(py=mq[i]))
            var ev = abs(Float64(d.qvel.data[i]) - Float64(py=mv[i]))
            if eq > worst_q:
                worst_q = eq
            if ev > worst_v:
                worst_v = ev
            if first_bad < 0 and (eq > TOL or ev > TOL):
                first_bad = s
            if i % 3 == 2:
                zmean += Float64(py=mq[i])
        zmean = zmean / Float64(nn)
        if zmean < lowest:
            lowest = zmean
        z_end = zmean

    print(" ", label, cone, "| steps", steps, "touching", steps_touching, "contacts up to", most_con,
          "| worst |d qpos|", worst_q, " worst |d qvel|", worst_v)
    print("    first step past the bound", first_bad, "| steps with another contact count", count_mismatch,
          "(first", first_count_mismatch, ") | mean height: lowest", lowest, "end", z_end)
    print("    largest tangential force on a contact", most_tangential, "| contacts at a positive distance", positive)
    assert_true(steps_touching > steps // 4, "the flex hardly touched the plane")
    if flattened:
        print("    flat tetrahedra sent to the convex routine:", flat, "| contacts on elements", on_elements)
        assert_true(flat > 100, "no flat tetrahedron: the fallback of a sphere and a capsule was not met")
        assert_true(on_elements > 100, "the flattened flex hardly touched the round geoms")
        assert_true(most_con <= 50, "this case was meant to stay under the reduction")
    elif geom.byte_length() > 0:
        print("    contacts on elements", on_elements, "| on vertices", on_vertices)
        assert_true(on_elements > 500, "the flex hardly touched the geoms over the plane (its elements)")
        if steps >= 1100:
            # the ellipsoid reaches the plane too; the grid's 800 steps end before it does
            assert_true(on_vertices > min_vertices, "the flex did not reach the plane (its vertices) as well")
    elif not want_reduction:
        # (the stiff grid of the reduction case lands and stays down)
        assert_true(z_end > lowest + 0.003, "the flex did not come back up: no bounce was compared")
    assert_true(most_tangential > 0.01, "no friction force in MuJoCo's contacts: the tangent rows are not exercised")
    if want_positive:
        assert_true(positive > 100, "no contact at a positive distance: the margin and the gap are not exercised")
    if every_geom:
        # (the plane is geom 0)
        for g in range(1, len(per_geom)):
            print("    contacts on geom", g, ":", per_geom[g])
            assert_true(per_geom[g] > 300, "a geom over the plane was hardly touched")
    if want_reduction:
        print("    candidates before the reduction: up to", most_candidates)
        assert_true(most_candidates > 50 and most_con == 50, "never more candidates than MuJoCo keeps")
    assert_true(count_mismatch == 0, "not MuJoCo's number of contacts on some step")
    assert_true(worst_q <= TOL, "the nodes' positions are not MuJoCo's")
    assert_true(worst_v <= TOL, "the nodes' velocities are not MuJoCo's")


comptime ELL = String('    <flexcomp type="ellipsoid" count="8 8 8" spacing=".07 .07 .07" pos="0 0 0.6" dim="3" radius=".001" mass="5" name="a" dof="trilinear"><elasticity young="1e3" poisson="0.49" damping="0.1"/><contact selfcollide="none"/></flexcomp>\n')
comptime GRID = String('    <flexcomp type="grid" count="7 5 9" spacing=".06 .06 .06" pos="0 0 0.6" dim="3" radius=".001" mass="5" name="a" dof="trilinear" cellcount="2 1 3"><elasticity young="2e3" poisson="0.3" damping="0.05"/><contact selfcollide="none"/></flexcomp>\n')


comptime ELL_HIGH = String('    <flexcomp type="ellipsoid" count="8 8 8" spacing=".07 .07 .07" pos="0 0 0.9" dim="3" radius=".01" mass="5" name="a" dof="trilinear"><elasticity young="1e3" poisson="0.49" damping="0.1"/><contact selfcollide="none"/></flexcomp>\n')
comptime GRID_HIGH = String('    <flexcomp type="grid" count="7 5 9" spacing=".06 .06 .06" pos="0 0 0.9" dim="3" radius=".01" mass="5" name="a" dof="trilinear" cellcount="2 1 3"><elasticity young="2e3" poisson="0.3" damping="0.05"/><contact selfcollide="none"/></flexcomp>\n')


def test_one_cell_pyramidal() raises:
    print("--- flex contact step: one trilinear cell, pyramidal ---")
    _case[ConeType.PYRAMIDAL]("ellipsoid", 'friction="0.7 0.01 0.001"', ELL, 800)


def test_one_cell_elliptic() raises:
    print("--- flex contact step: one trilinear cell, elliptic ---")
    _case[ConeType.ELLIPTIC]("ellipsoid", 'friction="0.7 0.01 0.001"', ELL, 800)


def test_several_cells_pyramidal() raises:
    print("--- flex contact step: several cells, pyramidal ---")
    _case[ConeType.PYRAMIDAL]("grid 2 1 3", 'friction="0.7 0.01 0.001"', GRID, 800)


def test_margins_and_gaps() raises:
    """The plane and the flex each have a margin and a gap: MuJoCo 4 adds the
    margins and adds the gaps, a contact exists within margin + gap and its
    row acts from the margin."""
    print("--- flex contact step: margins and gaps ---")
    _case[ConeType.ELLIPTIC](
        "ellipsoid, margins 2 cm + 1 cm, gaps 4 mm + 3 mm",
        'friction="0.7 0.01 0.001" margin="0.02" gap="0.004"',
        String('    <flexcomp type="ellipsoid" count="8 8 8" spacing=".07 .07 .07" pos="0 0 0.6" dim="3" radius=".02" mass="5" name="a" dof="trilinear"><elasticity young="1e3" poisson="0.49" damping="0.1"/><contact selfcollide="none" margin="0.01" gap="0.003"/></flexcomp>\n'),
        800,
        True,
    )


def test_more_candidates_than_mujoco_keeps() raises:
    """A quadratic cell (27 nodes, 512 vertices) coming down nearly flat: more
    than 50 vertices within reach of the plane on some steps, so the
    contacts solved are the 50 the reduction keeps."""
    print("--- flex contact step: the reduction inside a step ---")
    _case[ConeType.PYRAMIDAL](
        "quadratic grid",
        'friction="0.7 0.01 0.001"',
        String('    <flexcomp type="grid" count="8 8 8" spacing=".07 .07 .07" pos="0 0 0.6" dim="3" radius=".001" mass="5" name="a" dof="quadratic"><elasticity young="1e4" poisson="0.1" damping="0.0001"/><contact selfcollide="none"/></flexcomp>\n'),
        800,
        False,
        True,
    )


def test_onto_a_sphere_and_a_capsule() raises:
    """A sphere and a capsule stand over the plane and the flex comes down on
    them and then on the plane: contacts of the flex's tetrahedra with the
    two round geoms and of its vertices with the plane, in one step.

    ⚠ THE GRID IS COMPARED FOR 800 STEPS, NOT 1,200, AND THE REASON IS
    MUJOCO'S. Over 1,200 steps this engine ended 3.4e-10 from MuJoCo on the
    grid, past the bound from step 850 on. MuJoCo against ITSELF, from an
    initial velocity moved by one unit in the last place, ends 3.9e-10 away,
    past 1e-11 from step 850 on too, with the same iteration counts on every
    step: around step 850 this scene multiplies a rounding difference by
    1e5, whoever computes it (it is where the grid reaches the plane).
    Before it, MuJoCo against itself is at 4e-15 (step 800). The ellipsoid
    has no such step in 1,200, and it is the case that has contacts on the
    round geoms AND on the plane."""
    print("--- flex contact step: a sphere and a capsule over the plane ---")
    var round = String(
        '    <geom type="sphere" size=".15" pos="0.05 -0.03 0.3" friction="0.7 0.01 0.001"/>\n'
    ) + '    <geom type="capsule" size=".08 .2" pos="-0.1 0.25 0.25" euler="80 20 0" friction="0.5 0.01 0.001" margin="0.01" gap="0.003"/>\n'
    _case[ConeType.PYRAMIDAL]("ellipsoid", 'friction="0.7 0.01 0.001"', ELL_HIGH, 1200, False, False, round)
    _case[ConeType.ELLIPTIC]("grid 2 1 3", 'friction="0.7 0.01 0.001"', GRID_HIGH, 800, False, False, round)


def test_onto_a_box_and_the_plane() raises:
    """A box stands over the plane: the flex's tetrahedra meet it through
    the convex routine (`flex/convex.mojo`), one EPA run per tetrahedron in
    reach, and then its vertices meet the plane.

    ⚠ THE ELLIPSOID IS COMPARED FOR 1,100 STEPS, NOT 1,200, AND THE REASON
    IS MUJOCO'S AGAIN. Over 1,200 steps this engine ended 2.3e-09 from
    MuJoCo in velocity, past the bound from step 1,132 on. MuJoCo against
    ITSELF, from an initial velocity moved by one unit in the last place,
    ends 1.7e-09 away (1.0e-09 from another dof), past 1e-11 from step
    1,132 on as well, and sits at 5e-13 at step 1,100. The contact counts
    were MuJoCo's on all 1,200 steps."""
    print("--- flex contact step: a box over the plane ---")
    var box = String('    <geom type="box" size=".12 .2 .08" pos="0.05 -0.03 0.3" euler="20 35 10" friction="0.7 0.01 0.001"/>\n')
    _case[ConeType.PYRAMIDAL]("ellipsoid", 'friction="0.7 0.01 0.001"', ELL_HIGH, 1100, False, False, box, 200)
    _case[ConeType.ELLIPTIC]("grid 2 1 3", 'friction="0.7 0.01 0.001"', GRID_HIGH, 800, False, False, box)


def test_onto_a_box_a_cylinder_and_an_ellipsoid() raises:
    """A box, a cylinder (with a margin and a gap) and an ellipsoid set
    close together under the flex, which comes to rest across the three and
    does not reach the plane: each geom must have its share of contacts.
    (MuJoCo against itself with one ulp: 3e-14 at step 1,100 for the
    ellipsoid, 7e-15 at step 800 for the grid.)"""
    print("--- flex contact step: a box, a cylinder and an ellipsoid ---")
    var convex = (
        String('    <geom type="box" size=".08 .1 .08" pos="0.1 -0.08 0.3" euler="20 35 10" friction="0.7 0.01 0.001"/>\n')
        + '    <geom type="cylinder" size=".08 .15" pos="-0.12 0.1 0.3" euler="75 15 0" friction="0.5 0.01 0.001" margin="0.01" gap="0.003"/>\n'
        + '    <geom type="ellipsoid" size=".1 .07 .08" pos="0.08 0.12 0.33" euler="10 25 40" friction="0.6 0.01 0.001"/>\n'
    )
    _case[ConeType.PYRAMIDAL](
        "ellipsoid", 'friction="0.7 0.01 0.001"', ELL_HIGH, 1100, True, False, convex, -1, False, True,
    )
    _case[ConeType.ELLIPTIC](
        "grid 2 1 3", 'friction="0.7 0.01 0.001"', GRID_HIGH, 800, True, False, convex, -1, False, True,
    )


def test_a_box_with_a_margin_and_a_gap() raises:
    """The margin and the gap on the convex route, inside a step: the box
    and the flex each have both, and contacts beyond the surfaces are among
    those solved. The model also sets `ccd_tolerance` and `ccd_iterations`
    (1e-7 and 50, not MuJoCo's 1e-6 and 35), which the convex routine has
    to take from the model.

    ⚠ 1e-7, NOT TIGHTER. At `ccd_tolerance` 1e-9 EPA works near its
    rounding floor and the scene multiplies a last-bit difference: MuJoCo
    against ITSELF from an initial velocity moved by one ulp ends 2.8e-12
    away over these 800 steps (this engine: 5e-12 from MuJoCo), against
    6e-15 at 1e-7, at 1e-5 and at the default."""
    print("--- flex contact step: a box with a margin and a gap ---")
    _case[ConeType.ELLIPTIC](
        "ellipsoid, margins 1 cm + 5 mm, gaps 3 mm + 2 mm",
        'friction="0.7 0.01 0.001"',
        String('    <flexcomp type="ellipsoid" count="8 8 8" spacing=".07 .07 .07" pos="0 0 0.9" dim="3" radius=".01" mass="5" name="a" dof="trilinear"><elasticity young="1e3" poisson="0.49" damping="0.1"/><contact selfcollide="none" margin="0.005" gap="0.002"/></flexcomp>\n'),
        800,
        True,
        False,
        '    <geom type="box" size=".12 .2 .08" pos="0.05 -0.03 0.3" euler="20 35 10" friction="0.7 0.01 0.001" margin="0.01" gap="0.003"/>\n',
        500, False, False, 'ccd_tolerance="1e-7" ccd_iterations="50"',
    )


def test_flat_tetrahedra_in_a_step() raises:
    """A thin grid squashed onto a tilted plane, across a small sphere and a
    thin capsule: its tetrahedra are flat, the closed form of the two round
    geoms gives up on them, and the contacts of that step come from the
    convex routine, as MuJoCo's do. The flex springs back within one step,
    so every other step starts from a new flat pose, 30 of them.

    ⚠ A GRID AND SMALL GEOMS, SO THAT FEWER THAN 50 TETRAHEDRA ARE IN REACH.
    A flex of type ellipsoid is a fan of tetrahedra around its centre
    vertex: squashed, they all cover the centre, a geom there touches every
    one of them at coincident points, and the reduction keeps 50 of those by
    a last-bit comparison, differently here and in MuJoCo (measured: 4.6e-04
    apart after 60 steps on such a scene, from the first step)."""
    print("--- flex contact step: flat tetrahedra ---")
    var round = String(
        '    <geom type="sphere" size=".02" pos="0.09 0.05 0.62" friction="0.7 0.01 0.001"/>\n'
    ) + '    <geom type="capsule" size=".015 .04" pos="-0.1 -0.08 0.585" euler="80 20 0" friction="0.5 0.01 0.001"/>\n'
    _case[ConeType.ELLIPTIC](
        "thin grid", 'friction="0.7 0.01 0.001"',
        String('    <flexcomp type="grid" count="6 6 2" spacing=".08 .08 .08" pos="0 0 0.6" dim="3" radius=".01" mass="5" name="a" dof="trilinear"><elasticity young="1e3" poisson="0.49" damping="0.1"/><contact selfcollide="none"/></flexcomp>\n'),
        60, False, False, round, 500, True,
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
