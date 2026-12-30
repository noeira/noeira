"""The contacts of a plane against an interpolated flex, against MuJoCo 4.2.

WHAT IS HELD

`plane_flex_contacts` and `reduce_flex_contacts` (`flex/collide.mojo`)
against `mjData.contact`, on states MuJoCo reaches: a flex kicked onto a
TILTED plane, where it bounces, rolls and slides for 2.5 s; every 25th state
is compared. For each state: the number of contacts, and for each contact
its vertex, its distance, its position and its normal, in MuJoCo's order.

The vertices the routine reads are this engine's own
(`flex_interp_vertices` on MuJoCo's node positions), so the chain from nodes
to contacts is ours; the plane's pose is read from `mjData`.

  * a single trilinear cell, with no margin, and with a margin on the plane
    AND on the flex (MuJoCo adds them) and a radius of 2 cm (contacts at a
    positive distance);
  * several trilinear cells;
  * a quadratic cell lying flat on its 64 bottom vertices: more than the 50
    MuJoCo keeps, so the reduction acts;
  * a grid on integer coordinates at rest on a level plane, every candidate
    at exactly one distance, for the reduction's tie rules.

NON-VACUITY, asserted per case: contacts were seen at all; with a margin,
some at a positive distance; for the reduction, more candidates than 50 in
some state. The plane is tilted about two axes so that its normal has three
non-zero components and a row of its matrix is not a column.

Run with:
    pixi run mojo run -I . tests/physics3d/test_flex_plane_contacts_vs_mujoco.mojo
"""

from std.math import abs
from std.python import Python, PythonObject
from std.testing import assert_true, TestSuite

from noeira.physics3d.flex import (
    FlexContact,
    plane_flex_contacts,
    reduce_flex_contacts,
    flex_interp_vertices,
    flex_vertex_weights,
    flex_contact_row,
    FLEX_MAXCONPAIR,
)

comptime DT = DType.float64
comptime S = Scalar[DT]

# Distances, positions and normals are a dozen operations on MuJoCo's own
# numbers. Measured 2.2e-16.
comptime TOL: Float64 = 1e-14

comptime TAIL = String("""  </worldbody>
</mujoco>
""")
comptime ELAST_SOFT = String('<elasticity young="1e3" poisson="0.49" damping="0.1"/><contact selfcollide="none"/></flexcomp>')
comptime ELAST_MID = String('<elasticity young="2e3" poisson="0.3" damping="0.05"/><contact selfcollide="none"/></flexcomp>')
comptime ELAST_STIFF = String('<elasticity young="1e4" poisson="0.1" damping="0.0001"/><contact selfcollide="none"/></flexcomp>')


def _head(plane_attr: String, level: Bool) -> String:
    # tilted about two axes and OFF the origin: a plane through the origin
    # would be matched by a routine that forgot the plane's position
    var euler = String('pos="0.3 -0.2 0.15" euler="6 -9 0" ')
    if level:
        euler = String("")
    return (
        String('<mujoco>\n  <option solver="Newton" tolerance="1e-6" timestep="1e-3" integrator="Euler"/>\n')
        + '  <size memory="20M"/>\n  <worldbody>\n    <geom name="floor" type="plane" size="3 3 .1" '
        + euler + plane_attr + '/>\n'
    )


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


def _case(
    label: String,
    plane_attr: String,
    flexcomp: String,
    want_positive: Bool,
    want_reduction: Bool,
    ties: Bool = False,
) raises:
    """`ties`: the plane is level, the flex's lowest nodes are put at height
    exactly 0 and ONE state is compared, the initial one, with no step."""
    var mujoco = Python.import_module("mujoco")
    var np = Python.import_module("numpy")
    var m = mujoco.MjModel.from_xml_string(_head(plane_attr, ties) + flexcomp + TAIL)
    var d = mujoco.MjData(m)
    var nv = Int(py=m.nv)
    var nn = Int(py=m.flex_nodenum[0])
    var nvert = Int(py=m.flex_vertnum[0])
    assert_true(Int(py=m.nflex) == 1 and Int(py=m.ngeom) == 1, "one flex and one geom expected")
    assert_true(Bool(py=m.flex_centered[0]), "a centred flex expected")
    var order = Int(py=m.flex_interp[0])
    var cx = Int(py=m.flex_cellnum[0][0])
    var cy = Int(py=m.flex_cellnum[0][1])
    var cz = Int(py=m.flex_cellnum[0][2])
    var vert0 = _floats(m.flex_vert0)
    var vertcell = _ints(m.flex_vertcell)
    var radius = S(Float64(py=m.flex_radius[0]))
    # MuJoCo 4.2's margin for a geom and a flex is the SUM of the two
    # (`mj_assignMargin(m, geom_margin + flex_margin)`, engine_collision_driver.c).
    # `test_a_margin` gives each a margin, so the sum and the larger differ.
    var margin = S(Float64(py=m.geom_margin[0]) + Float64(py=m.flex_margin[0]))
    if want_positive:
        assert_true(
            Float64(py=m.geom_margin[0]) > 0.0 and Float64(py=m.flex_margin[0]) > 0.0,
            "the geom and the flex must both have a margin for the sum to be held",
        )

    var nsteps = 2500
    if ties:
        # x - x is 0 in any arithmetic: the lowest nodes are at height 0, so
        # every vertex they alone carry is at 0 times its weights, exactly 0
        var zb = Python.evaluate("lambda m: float(m.body_pos[1:, 2].min())")(m)
        for b in range(1, Int(py=m.nbody)):
            m.body_pos[b][2] = m.body_pos[b][2] - zb
        # THE FOOTPRINT IS MADE A TRAPEZOID, by whole metres: the two low
        # nodes of the far side (nodes (1, 0, 0) and (1, 1, 0), bodies 5 and
        # 7) are pulled 4 m apart. On the square, starting from the LAST of
        # the tied deepest contacts selects the mirrored set, which is the
        # same set (mutation K5 survived); with one corner pulled out, the
        # distance ties were gone instead (K6 survived). Of seven footprints
        # tried in NumPy (`tie_design.py`) the trapezoid is the one on which
        # both rules change the selection.
        m.body_pos[5][1] = m.body_pos[5][1] - 4.0
        m.body_pos[7][1] = m.body_pos[7][1] + 4.0
        nsteps = 1
    else:
        for i in range(nv):
            d.qvel[i] = 0.3 * Float64(py=np.sin(1.7 * Float64(i)))

    var vx = List[S](length=3 * nvert, fill=S(0))
    var cons = List[FlexContact[DT]]()
    var worst = 0.0
    var states = 0
    var most_candidates = 0
    var most_contacts = 0
    var positive = 0
    var total = 0
    var tied = 0
    for step in range(nsteps):
        if not ties:
            mujoco.mj_step(m, d)
        if ties or step % 25 == 24:
            mujoco.mj_forward(m, d)
            var xb = d.xpos.flatten().tolist()
            var xn = List[S](capacity=3 * nn)
            for i in range(nn):
                var b = Int(py=m.flex_nodebodyid[i])
                for r in range(3):
                    xn.append(S(Float64(py=xb[3 * b + r])))
            flex_interp_vertices[DT](order, cx, cy, cz, vert0, vertcell, xn, vx)
            var gp = d.geom_xpos.flatten().tolist()
            var gm = d.geom_xmat.flatten().tolist()
            var pos = Array[S, 3](fill=S(0))
            var nrm = Array[S, 3](fill=S(0))
            for r in range(3):
                pos[r] = S(Float64(py=gp[r]))
                nrm[r] = S(Float64(py=gm[3 * r + 2]))
            plane_flex_contacts[DT](pos, nrm, radius, margin, vx, cons)
            if len(cons) > most_candidates:
                most_candidates = len(cons)
            for c in range(len(cons)):
                if cons[c].dist == cons[0].dist:
                    tied += 1
            reduce_flex_contacts[DT](cons)
            var nc = Int(py=d.ncon)
            if nc > most_contacts:
                most_contacts = nc
            assert_true(len(cons) == nc, "not MuJoCo's number of contacts")
            for c in range(nc):
                var mc = d.contact[c]
                assert_true(
                    Int(py=mc.geom[0]) == 0 and Int(py=mc.flex[1]) == 0 and Int(py=mc.vert[0]) == -1,
                    "MuJoCo's contact is not a geom against a flex vertex",
                )
                assert_true(Int(py=mc.vert[1]) == cons[c].vert, "not MuJoCo's vertex, or not in its order")
                var e = abs(Float64(cons[c].dist) - Float64(py=mc.dist))
                var mp = mc.pos.tolist()
                var mf = mc.frame.tolist()
                var x = abs(Float64(cons[c].px) - Float64(py=mp[0]))
                if x > e:
                    e = x
                x = abs(Float64(cons[c].py) - Float64(py=mp[1]))
                if x > e:
                    e = x
                x = abs(Float64(cons[c].pz) - Float64(py=mp[2]))
                if x > e:
                    e = x
                x = abs(Float64(cons[c].nx) - Float64(py=mf[0]))
                if x > e:
                    e = x
                x = abs(Float64(cons[c].ny) - Float64(py=mf[1]))
                if x > e:
                    e = x
                x = abs(Float64(cons[c].nz) - Float64(py=mf[2]))
                if x > e:
                    e = x
                if e > worst:
                    worst = e
                if Float64(py=mc.dist) > 0.0:
                    positive += 1
                total += 1
            states += 1

    print(" ", label, "| states", states, "contacts compared", total, "| candidates up to", most_candidates,
          "kept up to", most_contacts, "| at a positive distance", positive, "| worst difference", worst)
    if ties:
        assert_true(
            tied == most_candidates and tied > FLEX_MAXCONPAIR,
            "the candidates are not all at one distance: the ties are not exact",
        )
    else:
        assert_true(total > 100, "too few contacts were compared")
    if want_positive:
        assert_true(positive > 20, "no contact at a positive distance: the margin was not exercised")
    if want_reduction:
        assert_true(
            most_candidates > FLEX_MAXCONPAIR and most_contacts == FLEX_MAXCONPAIR,
            "never more candidates than MuJoCo keeps: the reduction was not exercised",
        )
    assert_true(worst <= TOL, "a contact's distance, position or normal is not MuJoCo's")


def test_one_trilinear_cell() raises:
    print("--- flex plane contacts: one trilinear cell ---")
    _case(
        "ellipsoid",
        "",
        String('<flexcomp type="ellipsoid" count="8 8 8" spacing=".07 .07 .07" pos="0 0 1" dim="3" radius=".001" mass="5" name="a" dof="trilinear">')
        + ELAST_SOFT,
        False,
        False,
    )


def test_a_margin() raises:
    print("--- flex plane contacts: a margin of 2 cm ---")
    _case(
        "ellipsoid, margins 2 cm + 1 cm, radius 2 cm",
        'margin="0.02"',
        String('<flexcomp type="ellipsoid" count="8 8 8" spacing=".07 .07 .07" pos="0 0 1" dim="3" radius=".02" mass="5" name="a" dof="trilinear">')
        + '<elasticity young="1e3" poisson="0.49" damping="0.1"/><contact selfcollide="none" margin="0.01"/></flexcomp>',
        True,
        False,
    )


def test_several_trilinear_cells() raises:
    print("--- flex plane contacts: several trilinear cells ---")
    _case(
        "grid 2 1 3",
        "",
        String('<flexcomp type="grid" count="7 5 9" spacing=".06 .06 .06" pos="0 0 1" dim="3" radius=".001" mass="5" name="a" dof="trilinear" cellcount="2 1 3">')
        + ELAST_MID,
        False,
        False,
    )


def test_more_candidates_than_mujoco_keeps() raises:
    print("--- flex plane contacts: the reduction to 50 ---")
    _case(
        "quadratic grid",
        "",
        String('<flexcomp type="grid" count="8 8 8" spacing=".07 .07 .07" pos="0 0 1" dim="3" radius=".001" mass="5" name="a" dof="quadratic">')
        + ELAST_STIFF,
        False,
        True,
    )


def _jacobian_case(
    label: String, cone: String, flexcomp: String, move_cells: Bool = False, rigid: Bool = False
) raises:
    """The rows of every contact against MuJoCo's `efc_J`, on a rollout.

    `move_cells` assigns every 2nd vertex to the next cell on MuJoCo's model:
    its POSITION then comes from that cell, and so do its contact's weights
    (since MuJoCo 4.2; until then, from the cell its coordinates fall in).

    `rigid` declares a body on a free joint BEFORE the flex, so that a node's
    dof address is not three times its index (mutation J4 survived without)."""
    var mujoco = Python.import_module("mujoco")
    var np = Python.import_module("numpy")
    var head = (
        String('<mujoco>\n  <option solver="Newton" tolerance="1e-6" timestep="1e-3" integrator="Euler" cone="')
        + cone + '"/>\n  <size memory="20M"/>\n  <worldbody>\n'
        + '    <geom name="floor" type="plane" size="3 3 .1" pos="0.3 -0.2 0.15" euler="6 -9 0" friction="0.7 0.01 0.001"/>\n'
    )
    if rigid:
        head += '    <body pos="2 2 1"><freejoint/><inertial pos="0 0 0" mass="0.3" diaginertia="1e-3 2e-3 3e-3"/></body>\n'
    var m = mujoco.MjModel.from_xml_string(head + flexcomp + TAIL)
    var d = mujoco.MjData(m)
    var nv = Int(py=m.nv)
    var nn = Int(py=m.flex_nodenum[0])
    var order = Int(py=m.flex_interp[0])
    var cx = Int(py=m.flex_cellnum[0][0])
    var cy = Int(py=m.flex_cellnum[0][1])
    var cz = Int(py=m.flex_cellnum[0][2])
    if rigid:
        assert_true(Int(py=m.body_dofadr[m.flex_nodebodyid[0]]) == 6, "the rigid body did not shift the nodes' dofs")
    var moved = 0
    if move_cells:
        var nat = _ints(m.flex_vertcell)
        for v in range(0, Int(py=m.flex_vertnum[0]), 2):
            m.flex_vertcell[v] = (nat[v] + 1) % (cx * cy * cz)
            moved += 1
    var vertcell = _ints(m.flex_vertcell)
    var vert0 = _floats(m.flex_vert0)
    var dofadr = List[Int](capacity=nn)
    for i in range(nn):
        dofadr.append(Int(py=m.body_dofadr[m.flex_nodebodyid[i]]))
    for i in range(nv):
        d.qvel[i] = 0.3 * Float64(py=np.sin(1.7 * Float64(i)))
    var pyramidal = cone == "pyramidal"

    var node = List[Int]()
    var weight = List[S]()
    var row = List[S](length=nv, fill=S(0))
    var worst = 0.0
    var rows = 0
    var fewest = 1000
    var most = 0
    var moved_contacts = 0
    for step in range(2000):
        mujoco.mj_step(m, d)
        if step % 50 == 49 and Int(py=d.ncon) > 0:
            mujoco.mj_forward(m, d)
            # dense efc_J, whatever MuJoCo's storage
            var jd = np.zeros(Python.tuple(d.nefc, m.nv))
            if Bool(py=mujoco.mj_isSparse(m)):
                mujoco.mju_sparse2dense(jd, d.efc_J, d.efc_J_rownnz, d.efc_J_rowadr, d.efc_J_colind)
            else:
                jd = d.efc_J.reshape(Python.tuple(d.nefc, m.nv))
            for c in range(Int(py=d.ncon)):
                var mc = d.contact[c]
                var adr = Int(py=mc.efc_address)
                if adr >= 0:
                    var v = Int(py=mc.vert[1])
                    if move_cells and v % 2 == 0:
                        moved_contacts += 1
                    flex_vertex_weights[DT](order, cx, cy, cz, vert0, v, node, weight, vertcell[v])
                    if len(node) < fewest:
                        fewest = len(node)
                    if len(node) > most:
                        most = len(node)
                    var fr = mc.frame.tolist()
                    var mu = Float64(py=mc.friction[0])
                    var nrows = 3
                    if pyramidal:
                        nrows = 4
                    for k in range(nrows):
                        for i in range(nv):
                            row[i] = S(0)
                        if pyramidal:
                            # n + mu t1, n - mu t1, n + mu t2, n - mu t2
                            var t = 3 + 3 * (k // 2)
                            var sgn = 1.0 - 2.0 * Float64(k % 2)
                            flex_contact_row[DT](node, weight, dofadr, S(Float64(py=fr[0])), S(Float64(py=fr[1])), S(Float64(py=fr[2])), S(1), row)
                            flex_contact_row[DT](node, weight, dofadr, S(Float64(py=fr[t])), S(Float64(py=fr[t + 1])), S(Float64(py=fr[t + 2])), S(sgn * mu), row)
                        else:
                            flex_contact_row[DT](node, weight, dofadr, S(Float64(py=fr[3 * k])), S(Float64(py=fr[3 * k + 1])), S(Float64(py=fr[3 * k + 2])), S(1), row)
                        var mr = jd[adr + k].tolist()
                        for i in range(nv):
                            var e = abs(Float64(row[i]) - Float64(py=mr[i]))
                            if e > worst:
                                worst = e
                        rows += 1
    print(" ", label, cone, "| rows compared", rows, "| nodes per contact", fewest, "to", most,
          "| contacts of moved vertices", moved_contacts, "| worst difference", worst)
    assert_true(rows > 200, "too few rows were compared")
    assert_true(most > fewest, "every contact had the same number of nodes: the zero weights were not exercised")
    if move_cells:
        assert_true(moved_contacts > 20, "no contact on a vertex assigned to another cell")
    assert_true(worst <= TOL, "a contact row is not MuJoCo's efc_J")


def test_the_rows_of_a_contact() raises:
    """`flex_vertex_weights` and `flex_contact_row` against `efc_J`: the three
    rows of a contact under the elliptic cone, the four of the pyramid."""
    print("--- flex plane contacts: the Jacobian rows ---")
    var ell = String('<flexcomp type="ellipsoid" count="8 8 8" spacing=".07 .07 .07" pos="0 0 1" dim="3" radius=".001" mass="5" name="a" dof="trilinear">') + ELAST_SOFT
    var grid = String('<flexcomp type="grid" count="7 5 9" spacing=".06 .06 .06" pos="0 0 1" dim="3" radius=".001" mass="5" name="a" dof="trilinear" cellcount="2 1 3">') + ELAST_MID
    var quad = String('<flexcomp type="grid" count="8 8 8" spacing=".07 .07 .07" pos="0 0 1" dim="3" radius=".001" mass="5" name="a" dof="quadratic">') + ELAST_STIFF
    _jacobian_case("ellipsoid", "elliptic", ell)
    _jacobian_case("ellipsoid", "pyramidal", ell)
    _jacobian_case("grid 2 1 3", "elliptic", grid)
    _jacobian_case("grid 2 1 3", "pyramidal", grid)
    _jacobian_case("quadratic grid", "elliptic", quad)
    _jacobian_case("grid 2 1 3, every 2nd vertex in another cell", "elliptic", grid, True)
    _jacobian_case("grid 2 1 3 beside a rigid body", "pyramidal", grid, False, True)


def test_exact_ties() raises:
    """The reduction's two choices go to the EARLIER contact on a tie. On the
    rollouts no two depths and no two distances are ever equal, so a rule
    that took the later one would pass them.

    ⚠ THE TIES HAVE TO BE EXACT IN ANY ARITHMETIC. The first fixture was the
    quadratic grid of the rollout laid on a level plane: its 64 depths were
    equal, but the distances between its contacts were equal only up to the
    last bit of the interpolated vertices, and which of two contacts was
    "farther" was decided by that bit, differently here and in MuJoCo (the
    case failed on the order of the contacts). So this grid has its
    coordinates on INTEGERS: 9 x 9 x 2 vertices one metre apart, carried by
    one trilinear cell whose weights are multiples of 1/8. Every vertex
    position, every depth and every squared distance is then an exact small
    number, and the 81 lowest vertices tie in depth and, in many pairs, in
    distance. The footprint is then made a trapezoid (see `_case`)."""
    print("--- flex plane contacts: exact ties ---")
    _case(
        "integer grid, level, at rest",
        "",
        String('<flexcomp type="grid" count="9 9 2" spacing="1 1 1" pos="0 0 0.5" dim="3" radius=".125" mass="5" name="a" dof="trilinear">')
        + ELAST_STIFF,
        False,
        True,
        True,
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
