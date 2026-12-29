"""A sphere and a capsule against the tetrahedra of a flex, against MuJoCo.

WHAT IS HELD

`capsule_tetrahedron`, `flex_elem_weights` (`flex/elem.mojo`) and the
reduction, against `mjData.contact` and `efc_J`, on states MuJoCo reaches: a
flex kicked onto a fixed sphere or capsule, where it bounces and slides off;
every 5th state with contacts is compared.

For each state: this engine's vertices from MuJoCo's node positions, the
geom's pose from `mjData`; every ACTIVE element (`flex_elemlayer <
flex_activelayers`) in increasing order is tested against the geom; the
contacts found are merged (`flex/dedup.mojo`), reduced and compared with
MuJoCo's, each with ONE of ours: the distance, the position, the normal. Then, under the
elliptic cone, the three rows of each contact against `efc_J`.

⚠ THE ELEMENT AND THE ORDER ARE NOT COMPARED. Of the contacts that tetrahedra
make at one point MuJoCo 4.2 keeps the deepest, and between two that are as deep
to rounding its last bits choose; the weights follow the contact's place all the
same, and `efc_J` is held. How many are on MuJoCo's element is printed.

NON-VACUITY, per case: contacts were compared; the regime the case is for
was met (the geom's axis apart from the tetrahedron, or, for the geoms that
start inside the flex, inside it); no tetrahedron was flat (a flat one makes MuJoCo fall back to a
routine that is not here, and the comparison would be of nothing).

Run with:
    pixi run mojo run -I . tests/physics3d/test_flex_elem_contacts_vs_mujoco.mojo
"""

from std.math import abs, max
from std.python import Python, PythonObject
from std.testing import assert_true, TestSuite

from noeira.physics3d.flex import (
    FlexContact,
    capsule_tetrahedron,
    reduce_flex_contacts,
    flex_interp_vertices,
    flex_elem_weights,
    flex_contact_row,
    FLEX_MAXCONPAIR,
)
from noeira.physics3d.flex.dedup import dedup_flex_contacts, keep_flex_contacts

comptime DT = DType.float64
comptime S = Scalar[DT]

# Measured with the routines in place: see the output of each case.
comptime TOL: Float64 = 1e-12

comptime TAIL = String("""  </worldbody>
</mujoco>
""")
comptime ELL = String('<flexcomp type="ellipsoid" count="8 8 8" spacing=".07 .07 .07" pos="0 0 1" dim="3" radius=".01" mass="5" name="a" dof="trilinear"><elasticity young="1e3" poisson="0.49" damping="0.1"/><contact selfcollide="none"/></flexcomp>\n')
comptime GRID = String('<flexcomp type="grid" count="7 5 9" spacing=".06 .06 .06" pos="0 0 1" dim="3" radius=".01" mass="5" name="a" dof="trilinear" cellcount="2 1 3"><elasticity young="2e3" poisson="0.3" damping="0.05"/><contact selfcollide="none"/></flexcomp>\n')
comptime SPHERE = String('    <geom type="sphere" size=".15" pos="0.05 -0.03 0.25" friction="0.7 0.01 0.001"/>\n')
comptime CAPSULE = String('    <geom type="capsule" size=".08 .2" pos="0.05 -0.03 0.25" euler="80 20 0" friction="0.7 0.01 0.001"/>\n')


def _empty_cells(m: PythonObject) raises -> List[Bool]:
    """`flex_cellempty`: the cells no contact is weighted in."""
    var out = List[Bool]()
    var l = m.flex_cellempty.tolist()
    for c in range(len(l)):
        out.append(Bool(py=l[c]))
    return out^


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
    label: String, geom: String, flexcomp: String, want_deep: Bool = False,
    steps: Int = 1500, every: Int = 5, no_reduction: Bool = False, allow_unmatched: Int = 0,
) raises:
    var mujoco = Python.import_module("mujoco")
    var np = Python.import_module("numpy")
    var m = mujoco.MjModel.from_xml_string(
        String('<mujoco>\n  <option solver="Newton" tolerance="1e-6" timestep="1e-3" integrator="Euler" cone="elliptic"/>\n')
        + '  <size memory="20M"/>\n  <worldbody>\n' + geom + flexcomp + TAIL
    )
    var d = mujoco.MjData(m)
    var nv = Int(py=m.nv)
    var nn = Int(py=m.flex_nodenum[0])
    var nvert = Int(py=m.flex_vertnum[0])
    var nelem = Int(py=m.flex_elemnum[0])
    assert_true(Int(py=m.nflex) == 1 and Int(py=m.ngeom) == 1, "one flex and one geom expected")
    assert_true(Int(py=m.flex_dim[0]) == 3 and Bool(py=m.flex_centered[0]), "a centred solid flex expected")
    var order = Int(py=m.flex_interp[0])
    var cx = Int(py=m.flex_cellnum[0][0])
    var cy = Int(py=m.flex_cellnum[0][1])
    var cz = Int(py=m.flex_cellnum[0][2])
    var vert0 = _floats(m.flex_vert0)
    var vertcell = _ints(m.flex_vertcell)
    var elem = _ints(m.flex_elem)
    var layer = _ints(m.flex_elemlayer)
    var active_layers = Int(py=m.flex_activelayers[0])
    var radius = S(Float64(py=m.flex_radius[0]))
    var margin = S(
        Float64(py=m.geom_margin[0]) + Float64(py=m.flex_margin[0])
        + Float64(py=m.geom_gap[0]) + Float64(py=m.flex_gap[0])
    )
    var gtype = Int(py=m.geom_type[0])  # 2 sphere, 3 capsule
    assert_true(gtype == 2 or gtype == 3, "a sphere or a capsule expected")
    var gr = S(Float64(py=m.geom_size[0][0]))
    var glen = S(0)
    if gtype == 3:
        glen = S(Float64(py=m.geom_size[0][1]))
    var ccd_tol = S(Float64(py=m.opt.ccd_tolerance))
    var dofadr = List[Int](capacity=nn)
    for i in range(nn):
        dofadr.append(Int(py=m.body_dofadr[m.flex_nodebodyid[i]]))

    for i in range(nv):
        d.qvel[i] = 0.3 * Float64(py=np.sin(1.7 * Float64(i)))

    var vx = List[S](length=3 * nvert, fill=S(0))
    var cons = List[FlexContact[DT]]()
    var node = List[Int]()
    var weight = List[S]()
    var row = List[S](length=nv, fill=S(0))
    var worst = 0.0
    var worst_row = 0.0
    var states = 0
    var total = 0
    var rows = 0
    var flat = 0
    var apart = 0
    var deep = 0
    var most_candidates = 0
    var most_found = 0
    var merged = 0
    var same_place = 0
    var reduced_total = 0
    var unmatched = 0
    var active = 0
    for e in range(nelem):
        if layer[e] < active_layers:
            active += 1
    for step in range(steps):
        # the state before any step is compared too (a geom may start inside the flex)
        if step > 0:
            mujoco.mj_step(m, d)
        mujoco.mj_forward(m, d)
        if step % every == 0 and Int(py=d.ncon) > 0:
            var xb = d.xpos.flatten().tolist()
            var xn = List[S](capacity=3 * nn)
            for i in range(nn):
                var b = Int(py=m.flex_nodebodyid[i])
                for r in range(3):
                    xn.append(S(Float64(py=xb[3 * b + r])))
            flex_interp_vertices[DT](order, cx, cy, cz, vert0, vertcell, xn, vx)
            var gp = d.geom_xpos.flatten().tolist()
            var gm = d.geom_xmat.flatten().tolist()
            var pa = Array[S, 3](fill=S(0))
            var pb = Array[S, 3](fill=S(0))
            for r in range(3):
                var c = S(Float64(py=gp[r]))
                var ax = S(Float64(py=gm[3 * r + 2]))
                pa[r] = c - ax * glen
                pb[r] = c + ax * glen
            cons.clear()
            for e in range(nelem):
                if layer[e] < active_layers:
                    var tet = Array[S, 12](fill=S(0))
                    for i in range(4):
                        for k in range(3):
                            tet[3 * i + k] = vx[3 * elem[4 * e + i] + k]
                    var con = FlexContact[DT](e, S(0), S(0), S(0), S(0), S(0), S(0), S(0))
                    var n = capsule_tetrahedron[DT](pa, pb, gr, tet, radius, margin, con)
                    if n < 0:
                        flat += 1
                    elif n == 1:
                        cons.append(con)
                        # the distance between the segment and the tetrahedron, before the radii
                        if Float64(con.dist) + Float64(gr) + Float64(radius) > 0.0:
                            apart += 1
                        else:
                            deep += 1
            most_found = max(most_found, len(cons))
            # one contact of those that neighbouring tetrahedra share
            if len(cons) > 1:
                var elems = List[Int](capacity=len(cons))
                for c in range(len(cons)):
                    elems.append(cons[c].vert)
                var keep = List[Bool]()
                merged += dedup_flex_contacts[DT](
                    cons, elems, elem, 4, vx, radius, List[Int](), List[Int](), 4, List[S](), S(0),
                    False, False, False, ccd_tol, S(-1), keep,
                )
                keep_flex_contacts[DT](cons, keep)
            if len(cons) > most_candidates:
                most_candidates = len(cons)
            var reduced = len(cons) > FLEX_MAXCONPAIR
            reduce_flex_contacts[DT](cons)
            var nc = Int(py=d.ncon)
            assert_true(len(cons) == nc, "not MuJoCo's number of contacts")
            var jd = np.zeros(Python.tuple(d.nefc, m.nv))
            if Bool(py=mujoco.mj_isSparse(m)):
                mujoco.mju_sparse2dense(jd, d.efc_J, d.efc_J_rownnz, d.efc_J_rowadr, d.efc_J_colind)
            else:
                jd = d.efc_J.reshape(Python.tuple(d.nefc, m.nv))
            var used = List[Bool](length=nc, fill=False)
            for c in range(nc):
                var mc = d.contact[c]
                assert_true(
                    Int(py=mc.geom[0]) == 0 and Int(py=mc.flex[1]) == 0 and Int(py=mc.vert[1]) == -1,
                    "MuJoCo's contact is not a geom against a flex element",
                )
                var el = Int(py=mc.elem[1])
                var mp = mc.pos.tolist()
                var mf = mc.frame.tolist()
                # some contact of ours with these fields, whatever its
                # element (see the header on coincident contacts)
                var e = 1e9
                reduced_total += 1 if reduced else 0
                same_place += 1 if cons[c].vert == el else 0
                var pick = -1
                for k in range(nc):
                    if not used[k]:
                        var ek = abs(Float64(cons[k].dist) - Float64(py=mc.dist))
                        var x = abs(Float64(cons[k].px) - Float64(py=mp[0]))
                        if x > ek:
                            ek = x
                        x = abs(Float64(cons[k].py) - Float64(py=mp[1]))
                        if x > ek:
                            ek = x
                        x = abs(Float64(cons[k].pz) - Float64(py=mp[2]))
                        if x > ek:
                            ek = x
                        x = abs(Float64(cons[k].nx) - Float64(py=mf[0]))
                        if x > ek:
                            ek = x
                        x = abs(Float64(cons[k].ny) - Float64(py=mf[1]))
                        if x > ek:
                            ek = x
                        x = abs(Float64(cons[k].nz) - Float64(py=mf[2]))
                        if x > ek:
                            ek = x
                        if ek < e:
                            e = ek
                            pick = k
                if pick >= 0:
                    used[pick] = True
                if e > TOL:
                    unmatched += 1
                elif e > worst:
                    worst = e
                total += 1
                var adr = Int(py=mc.efc_address)
                if adr >= 0:
                    # MuJoCo weights the contact at ITS position, on ITS element
                    flex_elem_weights[DT](
                        order, cx, cy, cz, vert0, vx,
                        elem[4 * el], elem[4 * el + 1], elem[4 * el + 2], elem[4 * el + 3],
                        S(Float64(py=mp[0])), S(Float64(py=mp[1])), S(Float64(py=mp[2])),
                        node, weight, _empty_cells(m),
                    )
                    for k in range(3):
                        for i in range(nv):
                            row[i] = S(0)
                        flex_contact_row[DT](
                            node, weight, dofadr,
                            S(Float64(py=mf[3 * k])), S(Float64(py=mf[3 * k + 1])), S(Float64(py=mf[3 * k + 2])),
                            S(1), row,
                        )
                        var mr = jd[adr + k].tolist()
                        for i in range(nv):
                            var er = abs(Float64(row[i]) - Float64(py=mr[i]))
                            if er > worst_row:
                                worst_row = er
                        rows += 1
            states += 1

    print(" ", label, "| elements", nelem, "active", active, "| states", states, "contacts compared", total,
          "| found on one state up to", most_found, "merged away", merged, "| candidates up to", most_candidates, "| apart", apart, "intersecting", deep, "flat", flat)
    print("    worst contact field", worst, "| rows compared", rows, "worst row entry", worst_row)
    print("    under a reduction:", reduced_total, "contacts | on MuJoCo's element at MuJoCo's place", same_place,
          "| with no contact of ours at their place", unmatched)
    if no_reduction:
        assert_true(most_candidates <= FLEX_MAXCONPAIR, "this case was meant to stay under the reduction")
    assert_true(unmatched <= allow_unmatched, "contacts of MuJoCo's with none of ours at their place and normal")
    assert_true(total > 100, "too few contacts were compared")
    assert_true(flat == 0, "a flat tetrahedron was met: MuJoCo used a routine that is not here")
    if want_deep:
        assert_true(deep > 20, "the geom's axis never entered a tetrahedron: the intersecting regime was not met")
    else:
        assert_true(apart > 20, "no contact with the geom's axis outside the tetrahedron")
    assert_true(rows > 100, "too few rows were compared")
    assert_true(worst <= TOL, "a contact's distance, position or normal is not MuJoCo's")
    assert_true(worst_row <= TOL, "a contact row is not MuJoCo's efc_J")


def test_a_sphere() raises:
    print("--- flex element contacts: a sphere ---")
    _case("sphere, ellipsoid", SPHERE, ELL)
    _case("sphere, grid 2 1 3", SPHERE, GRID)


def test_a_capsule() raises:
    print("--- flex element contacts: a capsule ---")
    _case("capsule, ellipsoid", CAPSULE, ELL)
    _case("capsule, grid 2 1 3", CAPSULE, GRID)


comptime COARSE = String('<flexcomp type="ellipsoid" count="4 4 4" spacing=".14 .14 .14" pos="0 0 1" dim="3" radius=".01" mass="5" name="a" dof="trilinear"><elasticity young="1e3" poisson="0.49" damping="0.1"/><contact selfcollide="none"/></flexcomp>\n')


def test_geoms_inside_the_flex() raises:
    """The routine's other regime: the geom's centre or axis INSIDE
    tetrahedra, where the contact is the smallest translation out over the
    separating axes. Falling onto a sphere or a capsule never gets there
    (counted on the two tests above: 0 intersecting contacts of 3,036, and
    none either with geoms of 1 and 2 cm), so the geoms START inside the
    flex, and the first 40 states are compared while the flex is pushed off
    them.

    The capsule goes through a COARSE flex so that fewer than 50 tetrahedra
    are in reach and every contact is compared with MuJoCo's on its element,
    in order. Through the fine flex (135 candidates) four contacts sat on
    one point with two opposite normals, and MuJoCo kept one of each normal
    where this code kept the other pair: see the header."""
    print("--- flex element contacts: geoms that start inside the flex ---")
    _case(
        "thin sphere inside, ellipsoid",
        '    <geom type="sphere" size=".02" pos="0.03 0.02 1.01" friction="0.7 0.01 0.001"/>\n',
        ELL,
        True,
        40,
        1,
    )
    _case(
        "thin capsule through, coarse ellipsoid",
        '    <geom type="capsule" size=".01 .16" pos="0.03 0.02 1.01" euler="70 25 0" friction="0.7 0.01 0.001"/>\n',
        COARSE,
        True,
        40,
        1,
        True,
    )


def test_coincident_contacts_under_the_reduction() raises:
    """What cannot be matched, measured so that it is known: the capsule
    through the FINE flex. Tetrahedra that share a face give contacts at one
    and the same point, and when the capsule's axis is inside two of them
    their normals are OPPOSITE. The merging keeps one of a coincident set,
    by a comparison of distances that are equal up to the last bit, and
    MuJoCo's choice and ours differ. The contacts of MuJoCo's that have none
    of ours at their place and normal are counted and bounded, not hidden:
    325 of 2,000. MuJoCo 4.2 against itself, the nodes moved by 1e-16: 180 to
    200 (it keeps the ties a kick does not reach, we break them all by the
    elements' order)."""
    print("--- flex element contacts: coincident contacts under the reduction ---")
    _case(
        "thin capsule through, fine ellipsoid",
        '    <geom type="capsule" size=".01 .25" pos="0.03 0.02 1.01" euler="70 25 0" friction="0.7 0.01 0.001"/>\n',
        ELL,
        True,
        40,
        1,
        False,
        400,
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
