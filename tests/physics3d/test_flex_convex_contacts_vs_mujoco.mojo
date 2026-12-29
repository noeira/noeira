"""A box, a cylinder and an ellipsoid against the tetrahedra of a flex, against
MuJoCo.

WHAT IS HELD

`convex_tetrahedron` (`flex/convex.mojo`), which is MuJoCo's `mjc_ConvexElem`:
the element as a convex object of its own (four vertices swept by the flex's
radius) handed to the convex routine every other pair goes through
(`collision/gjk.mojo`), against `mjData.contact`, on states MuJoCo reaches: a
flex kicked onto a fixed geom, where it bounces and slides off; every 5th
state with contacts is compared.

For each state: this engine's vertices from MuJoCo's node positions, the
geom's pose from the model; every ACTIVE element (`flex_elemlayer <
flex_activelayers`) in increasing order is tested against the geom; the
contacts found are merged (`flex/dedup.mojo`), reduced and compared with
MuJoCo's, each with ONE of ours: the distance, the position, the normal. A box
goes through `box_tetrahedron` (`flex/boxtet.mojo`), and through the convex
routine only on a flat tetrahedron, as in MuJoCo 4.2. Then, under the
elliptic cone, the three rows of each contact against `efc_J`.

⚠ THE TOLERANCE IS NOT THE STOPPING RULE'S. A flex element has a radius, so
the pair is smooth and EPA stops at `ccd_tolerance` = 1e-6, in MuJoCo as
here: the depth either engine reports is within 1e-6 of the true one. The
two agree far below that because they take the same path (the same supports,
the same faces), and that is what `TOL` holds: 1e-13 on the distance and the
position (measured 5e-15).

⚠ THE NORMAL IS HELD TIMES THE DEPTH. It is `normalize(x1 - x2)` of the two
witness points, whose difference is as long as the inflated pair is deep, so
the rounding of the witnesses (1e-15) reaches the normal divided by that
depth. Measured over the cases below: the normal's error alone goes up to
7.2e-10, at a depth of 1e-8, and error x depth never exceeds 8e-15. The same
figures come out when this engine's vertices are replaced with MuJoCo's own
(`test_mujocos_own_vertices`): the residual is the convex routine's rounding,
not the vertices'.

⚠ THE ELEMENT AND THE ORDER ARE NOT COMPARED, for the reason given in
`test_flex_elem_contacts_vs_mujoco.mojo`.

NON-VACUITY, per case: contacts and rows were compared; with a margin,
contacts beyond the surfaces (a positive distance) were among them.

Run with:
    pixi run mojo run -I . tests/physics3d/test_flex_convex_contacts_vs_mujoco.mojo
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
from noeira.physics3d.flex.boxtet import box_tetrahedron
from noeira.physics3d.flex.dedup import dedup_flex_contacts, keep_flex_contacts
from noeira.physics3d.flex.convex import ConvexScratch, convex_tetrahedron
from noeira.physics3d.constants import (
    GEOM_BOX,
    GEOM_CYLINDER,
    GEOM_ELLIPSOID,
    GEOM_SPHERE,
    GEOM_CAPSULE,
)

comptime DT = DType.float64
comptime S = Scalar[DT]

# Measured with the routines in place: see the output of each case.
comptime TOL: Float64 = 1e-13
# The normal alone, whatever the depth: see the header. Measured 7.2e-10 at a
# depth of 1e-8.
comptime TOL_NORMAL: Float64 = 1e-8

comptime TAIL = String("""  </worldbody>
</mujoco>
""")

# Squash the flex onto a tilted plane through its centre: node i goes to
# z = c + lift + a x + b y + s (z0 - c), so every tetrahedron is flat when s
# is small (MuJoCo's test: volume below 1e-6 of the product of three edges).
comptime PY = String("""
def squash(m, d, a, b, lift, s):
    nb = m.flex_nodebodyid[:m.flex_nodenum[0]]
    p0 = m.body_pos[nb]
    c = p0.mean(axis=0)
    for i, bid in enumerate(nb):
        adr = m.jnt_qposadr[m.body_jntadr[bid]]
        d.qpos[adr + 2] = lift - (1 - s) * (p0[i, 2] - c[2]) + a * (p0[i, 0] - c[0]) + b * (p0[i, 1] - c[1])

def own_counts(mujoco, m, d, n=40):
    # MuJoCo's numbers of contacts with the geom and the flex's nodes moved by 1e-16
    import numpy as np
    rng = np.random.default_rng(0)
    p0 = m.geom_pos.copy()
    e = mujoco.MjData(m)
    out = {int(d.ncon)}
    for _ in range(n):
        m.geom_pos[:] = p0 + rng.choice([-1e-16, 0, 1e-16], p0.shape)
        e.qpos[:] = d.qpos + rng.choice([-1e-16, 0, 1e-16], d.qpos.shape)
        mujoco.mj_forward(m, e)
        out.add(int(e.ncon))
    m.geom_pos[:] = p0
    return out
""")

comptime ELL = String('<flexcomp type="ellipsoid" count="8 8 8" spacing=".07 .07 .07" pos="0 0 1" dim="3" radius=".01" mass="5" name="a" dof="trilinear"><elasticity young="1e3" poisson="0.49" damping="0.1"/><contact selfcollide="none"/></flexcomp>\n')
comptime GRID = String('<flexcomp type="grid" count="7 5 9" spacing=".06 .06 .06" pos="0 0 1" dim="3" radius=".01" mass="5" name="a" dof="trilinear" cellcount="2 1 3"><elasticity young="2e3" poisson="0.3" damping="0.05"/><contact selfcollide="none"/></flexcomp>\n')
comptime BOX = String('    <geom type="box" size=".12 .2 .08" pos="0.05 -0.03 0.25" euler="20 35 10" friction="0.7 0.01 0.001"/>\n')
comptime CYLINDER = String('    <geom type="cylinder" size=".1 .15" pos="0.05 -0.03 0.25" euler="75 15 0" friction="0.7 0.01 0.001"/>\n')
comptime ELLIPSOID = String('    <geom type="ellipsoid" size=".2 .12 .08" pos="0.05 -0.03 0.25" euler="10 25 40" friction="0.7 0.01 0.001"/>\n')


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
    label: String, geom: String, flexcomp: String, want_positive: Bool = False,
    steps: Int = 1500, every: Int = 5, no_reduction: Bool = False, allow_unmatched: Int = 0,
    mj_vertices: Bool = False, flatten: Bool = False, tol: Float64 = TOL,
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
    var mtype = Int(py=m.geom_type[0])  # mjtGeom: 2 sphere, 3 capsule, 4 ellipsoid, 5 cylinder, 6 box
    assert_true(mtype >= 2 and mtype <= 6, "a sphere, a capsule, an ellipsoid, a cylinder or a box expected")
    var is_round = mtype == 2 or mtype == 3
    assert_true(flatten or not is_round, "a sphere or a capsule comes here for flat tetrahedra only")
    var gtype = GEOM_BOX
    var gr = S(0)
    var glen = S(0)
    var hx = S(0)
    var hy = S(0)
    var hz = S(0)
    if mtype == 5 or mtype == 3:
        gtype = GEOM_CYLINDER if mtype == 5 else GEOM_CAPSULE
        gr = S(Float64(py=m.geom_size[0][0]))
        glen = S(Float64(py=m.geom_size[0][1]))
    elif mtype == 2:
        gtype = GEOM_SPHERE
        gr = S(Float64(py=m.geom_size[0][0]))
    else:
        if mtype == 4:
            gtype = GEOM_ELLIPSOID
        hx = S(Float64(py=m.geom_size[0][0]))
        hy = S(Float64(py=m.geom_size[0][1]))
        hz = S(Float64(py=m.geom_size[0][2]))
    # a geom of the world body: its pose is the model's (`geom_xmat` is
    # `quat2Mat` of this quaternion)
    var gpos = Array[S, 3](fill=S(0))
    var gquat = Array[S, 4](fill=S(0))
    for r in range(3):
        gpos[r] = S(Float64(py=m.geom_pos[0][r]))
        gquat[r] = S(Float64(py=m.geom_quat[0][r + 1]))
    gquat[3] = S(Float64(py=m.geom_quat[0][0]))
    assert_true(Int(py=m.geom_bodyid[0]) == 0, "a geom of the world body expected")
    var gmat = Array[S, 9](fill=S(0))
    var half = Array[S, 3](fill=S(0))
    half[0] = hx
    half[1] = hy
    half[2] = hz
    var fmat = d.geom_xmat
    var ccd_tol = S(Float64(py=m.opt.ccd_tolerance))
    var ccd_iter = Int(py=m.opt.ccd_iterations)
    var scratch = ConvexScratch[DT]()
    # the segment of a capsule's axis (a point for a sphere), as `mjc_GeomElem` builds it
    var pa = Array[S, 3](fill=S(0))
    var pb = Array[S, 3](fill=S(0))
    var ns = Python.dict()
    _ = Python.evaluate("exec")(PY, ns)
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
    var positive = 0
    var fallback = 0
    var closed_form = 0
    var worst_normal = 0.0
    var worst_dp = 0.0
    var min_depth = 1e9
    var most_candidates = 0
    var most_found = 0
    var merged = 0
    var same_place = 0
    var reduced_total = 0
    var unmatched = 0
    var own_moves = 0  # states left out: MuJoCo's own number of contacts moves there
    var active = 0
    for e in range(nelem):
        if layer[e] < active_layers:
            active += 1
    for step in range(steps):
        if flatten:
            # a flat, tilted sheet through the flex's centre: every tetrahedron flat
            var fk = Float64(step)
            _ = ns["squash"](
                m, d, 0.25 * Float64(py=np.sin(0.7 * fk)), 0.2 * Float64(py=np.cos(1.1 * fk)),
                0.02 * Float64(py=np.sin(0.37 * fk)), 1e-8 if step % 2 == 0 else 1e-7,
            )
        elif step > 0:
            # the state before any step is compared too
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
            if mj_vertices:
                # the third column: MuJoCo's own vertices, so that what is
                # left is the convex routine alone
                var fv = d.flexvert_xpos.flatten().tolist()
                for i in range(3 * nvert):
                    vx[i] = S(Float64(py=fv[i]))
            if is_round:
                var gp = d.geom_xpos.flatten().tolist()
                var gm = d.geom_xmat.flatten().tolist()
                for r in range(3):
                    var c = S(Float64(py=gp[r]))
                    var ax = S(Float64(py=gm[3 * r + 2]))
                    pa[r] = c - ax * glen
                    pb[r] = c + ax * glen
            var gm9 = fmat.flatten().tolist()
            for r in range(9):
                gmat[r] = S(Float64(py=gm9[r]))
            cons.clear()
            for e in range(nelem):
                if layer[e] < active_layers:
                    var tet = Array[S, 12](fill=S(0))
                    for i in range(4):
                        for k in range(3):
                            tet[3 * i + k] = vx[3 * elem[4 * e + i] + k]
                    var con = FlexContact[DT](e, S(0), S(0), S(0), S(0), S(0), S(0), S(0))
                    # `mjc_GeomElem`: a sphere or a capsule has its closed
                    # form, and comes to the convex routine when that gives
                    # up on a flat tetrahedron
                    var n = -1
                    if is_round:
                        n = capsule_tetrahedron[DT](pa, pb, gr, tet, radius, margin, con)
                        if n >= 0:
                            closed_form += 1
                    elif gtype == GEOM_BOX:
                        n = box_tetrahedron[DT](gpos, gmat, half, tet, radius, margin, con)
                        if n >= 0:
                            closed_form += 1
                    if n < 0:
                        fallback += 1
                        n = convex_tetrahedron[DT](
                            gtype, gpos, gquat, gr, glen, hx, hy, hz, tet, radius, margin,
                            ccd_tol, ccd_iter, scratch, con,
                        )
                    if n == 1:
                        cons.append(con)
                        if Float64(con.dist) > 0.0:
                            positive += 1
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
            if len(cons) != nc and flatten:
                # MuJoCo's own list with the geom moved by an ulp or two
                var counts = Python.evaluate("sorted")(ns["own_counts"](mujoco, m, d))
                print("    state", step, "contacts ours", len(cons), "MuJoCo", nc, "MuJoCo's own under kicks", counts)
                assert_true(Bool(py=counts.__contains__(len(cons))), "not one of MuJoCo's numbers of contacts")
                own_moves += 1
                continue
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
                # the depth of the inflated pair, which the normal is the
                # normalised witness difference of
                var depth = Float64(margin) - Float64(py=mc.dist)
                var pick = -1
                var pick_n = 0.0
                var pick_dp = 0.0
                for k in range(nc):
                    if not used[k]:
                        var ek = abs(Float64(cons[k].dist) - Float64(py=mc.dist))
                        ek = max(ek, abs(Float64(cons[k].px) - Float64(py=mp[0])))
                        ek = max(ek, abs(Float64(cons[k].py) - Float64(py=mp[1])))
                        ek = max(ek, abs(Float64(cons[k].pz) - Float64(py=mp[2])))
                        var en = abs(Float64(cons[k].nx) - Float64(py=mf[0]))
                        en = max(en, abs(Float64(cons[k].ny) - Float64(py=mf[1])))
                        en = max(en, abs(Float64(cons[k].nz) - Float64(py=mf[2])))
                        var edp = ek
                        ek = max(ek, en * depth)
                        if ek < e:
                            e = ek
                            pick = k
                            pick_n = en
                            pick_dp = edp
                if pick >= 0:
                    used[pick] = True
                if e > tol:
                    unmatched += 1
                else:
                    if e > worst:
                        worst = e
                    if pick_n > worst_normal:
                        worst_normal = pick_n
                    if pick_dp > worst_dp:
                        worst_dp = pick_dp
                    if depth < min_depth:
                        min_depth = depth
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
          "| found on one state up to", most_found, "merged away", merged, "| candidates up to", most_candidates, "| at a positive distance", positive)
    print("    worst of distance, position and normal x depth", worst, "(distance and position:", worst_dp,
          ") | worst normal alone", worst_normal,
          "at depths down to", min_depth, "| rows compared", rows, "worst row entry", worst_row)
    print("    under a reduction:", reduced_total, "contacts | on MuJoCo's element at MuJoCo's place", same_place,
          "| with no contact of ours at their place", unmatched)
    assert_true(own_moves <= 6, "too many states left out")
    if no_reduction:
        assert_true(most_candidates <= FLEX_MAXCONPAIR, "this case was meant to stay under the reduction")
    assert_true(unmatched <= allow_unmatched, "contacts of MuJoCo's with none of ours at their place and normal")
    assert_true(total > 100, "too few contacts were compared")
    if is_round or gtype == GEOM_BOX:
        print("    tetrahedra the closed form gave up on:", fallback, "| that it took:", closed_form)
    if is_round:
        # at a flatness of 1e-7 some tetrahedra are still above MuJoCo's
        # threshold and keep the closed form: both routes are in the list
        assert_true(fallback > 100, "no flat tetrahedron: the fallback was not met")
    if want_positive:
        assert_true(positive > 20, "no contact beyond the surfaces: the margin was not met")
    assert_true(rows > 100, "too few rows were compared")
    assert_true(worst <= tol, "a contact's distance, position or normal (times the depth) is not MuJoCo's")
    assert_true(worst_normal <= TOL_NORMAL, "a contact's normal is not MuJoCo's")
    assert_true(worst_row <= TOL, "a contact row is not MuJoCo's efc_J")


def test_mujocos_own_vertices() raises:
    """The third column: the vertices are MuJoCo's `flexvert_xpos` instead of
    this engine's interpolation of MuJoCo's nodes, so that the convex routine
    alone is compared. The figures are the same as with our vertices."""
    print("--- flex convex contacts: from MuJoCo's own vertices ---")
    _case("box, grid 2 1 3", BOX, GRID, False, 1500, 5, False, 0, True)
    _case("cylinder, ellipsoid", CYLINDER, ELL, False, 1500, 5, False, 0, True)
    _case("ellipsoid, grid 2 1 3", ELLIPSOID, GRID, False, 1500, 5, False, 0, True)


comptime COARSE = String('<flexcomp type="ellipsoid" count="5 5 5" spacing=".1 .1 .1" pos="0 0 1" dim="3" radius=".01" mass="5" name="a" dof="trilinear"><elasticity young="1e3" poisson="0.49" damping="0.1"/><contact selfcollide="none"/></flexcomp>\n')


def test_flat_tetrahedra() raises:
    """A flex squashed onto a plane, where every tetrahedron is flat. A
    sphere and a capsule, whose closed form gives up on a flat tetrahedron,
    come to the convex routine by MuJoCo's fallback, shrunk to a point and a
    segment against the element at its full size; a box meets the same
    elements directly. 60 poses of the sheet (tilt, height, flatness 1e-8
    and 1e-7), no stepping.

    ⚠ HELD AT 1e-11, NOT 1e-13, AND THE REASON IS MEASURED. On a flat
    element the closest point slides along the sheet: MuJoCo against ITSELF
    with the geom moved by one ulp moves these contacts by 1.9e-11 in
    distance and 3.3e-07 in position for the capsule (3.9e-12 and 5.4e-07
    for the sphere; 3e-15 for the box), and keeps another list in 11 states
    of 60. Ours sit 9.4e-14 from MuJoCo's for the capsule and 1e-14 for the
    sphere and the box. Tetrahedra stacked in one plane also give coincident
    contacts, as deep to the bit or nearly, of which the merging keeps one by
    a last-bit comparison (`flex/dedup.mojo`): MuJoCo's contacts with none of
    ours at their place are counted and bounded, 250 of 2,580 for the sphere
    and 235 of 2,644 for the capsule.
    MuJoCo 4.2 against itself with everything moved by 1e-16: 126 to 140 of
    2,621 for the sphere, 36 to 51 of 2,644 for the capsule, none for the
    box, whose bounds are 300, 300 and 10 (the box: 0 on ARM, 5 of 2,810 on
    x86, three elements where MuJoCo keeps one and we its twin, their
    depths a few 1e-9 apart). Where the NUMBER of contacts
    differs it must be one that MuJoCo gives with everything moved by 1e-16
    (`own_counts`); those states are left out, six at most."""
    print("--- flex convex contacts: flat tetrahedra ---")
    _case(
        "sphere, flattened flex",
        '    <geom type="sphere" size=".03" pos="0.03 0.02 1.02" friction="0.7 0.01 0.001"/>\n',
        COARSE, False, 60, 1, False, 300, False, True, 1e-11,
    )
    _case(
        "capsule, flattened flex",
        '    <geom type="capsule" size=".02 .06" pos="0.03 0.02 1.02" euler="80 20 0" friction="0.7 0.01 0.001" margin=".004"/>\n',
        COARSE, False, 60, 1, False, 300, False, True, 1e-11,
    )
    _case(
        "box, flattened flex",
        '    <geom type="box" size=".04 .05 .03" pos="0.03 0.02 1.03" euler="20 35 10" friction="0.7 0.01 0.001"/>\n',
        COARSE, False, 60, 1, False, 10, False, True, 1e-11,
    )


comptime BLOCK2 = String('<flexcomp type="grid" count="6 6 6" spacing=".06 .06 .06" pos="0.02 0.01 0.62" dim="3" radius=".01" mass="3" name="b" dof="trilinear"><elasticity young="3e3" poisson="0.3" damping="0.05"/><contact selfcollide="none" friction="0.8 0.005 0.0001" margin="0.004" gap="0.001" activelayers="2"/></flexcomp>\n')


def test_two_active_layers() raises:
    """Elements of the SECOND layer are active too (`activelayers="2"`): the
    tetrahedra just under the surface collide, and their contacts weigh on
    the nodes like any other."""
    print("--- flex convex contacts: two active layers ---")
    _case(
        "box, block with two active layers",
        '    <geom type="box" size=".12 .2 .08" pos="0.05 -0.03 0.3" euler="20 35 10" friction="0.7 0.01 0.001"/>\n',
        BLOCK2, True, 600, 2,
    )


def test_a_box() raises:
    print("--- flex convex contacts: a box ---")
    _case("box, ellipsoid", BOX, ELL)
    _case("box, grid 2 1 3", BOX, GRID)


def test_a_cylinder() raises:
    print("--- flex convex contacts: a cylinder ---")
    _case("cylinder, ellipsoid", CYLINDER, ELL)
    _case("cylinder, grid 2 1 3", CYLINDER, GRID)


def test_an_ellipsoid() raises:
    print("--- flex convex contacts: an ellipsoid ---")
    _case("ellipsoid, ellipsoid", ELLIPSOID, ELL)
    _case("ellipsoid, grid 2 1 3", ELLIPSOID, GRID)


comptime ELL_M = String('<flexcomp type="ellipsoid" count="8 8 8" spacing=".07 .07 .07" pos="0 0 1" dim="3" radius=".01" mass="5" name="a" dof="trilinear"><elasticity young="1e3" poisson="0.49" damping="0.1"/><contact selfcollide="none" margin=".01" gap=".004"/></flexcomp>\n')


def test_margins_and_gaps() raises:
    """The geom's margin and gap and the flex's: the pair is detected within
    the sum of the four, on shapes inflated by half of it, in one pass (a
    flex element is not a geom and takes no first phase on the bare
    shapes)."""
    print("--- flex convex contacts: margins and gaps ---")
    _case(
        "box with a margin, flex with a margin and a gap",
        '    <geom type="box" size=".12 .2 .08" pos="0.05 -0.03 0.25" euler="20 35 10" friction="0.7 0.01 0.001" margin=".006" gap=".002"/>\n',
        ELL_M,
        True,
    )
    _case(
        "cylinder with a margin",
        '    <geom type="cylinder" size=".1 .15" pos="0.05 -0.03 0.25" euler="75 15 0" friction="0.7 0.01 0.001" margin=".008"/>\n',
        ELL,
        True,
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
