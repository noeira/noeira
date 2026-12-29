"""`<flexcomp type="grid" dim="2">` compiled here, array by array against MuJoCo 4.2.

WHAT IS HELD

`compile_shell_grid` (`parser/flexcomp_shell.mojo`): from the attributes of
a 2D grid flexcomp whose vertices are bodies (`dof="full"`), every array the
shell (`flex/shell.mojo`) and its bodies need, against the model MuJoCo
compiles from the same element:

    the vertex bodies' positions      body_pos (flex_vert is zeroed by MuJoCo)
    their masses and inertias         body_mass, body_inertia
    their names                       name_<i>
    the triangles                     flex_elem
    the edges, lower vertex first     flex_edge
    each triangle's edges             flex_elemedge
    each edge's flap vertices         flex_edgeflap
    the rest lengths                  flexedge_length0
    the membrane metric               flex_stiffness (21 per triangle)
    the bending                       flex_bending (1 per edge, 6 per triangle)

Integers exactly; positions, masses and inertias bit for bit; the rest
lengths, the metric and the stencils at 1e-15 of the largest entry (the
same operations in the same order, measured 0: the bound lets a reordered
sum through and fails a wrong formula by orders). The pose is added to the
stored lattice, not in the product's expression: fused, it moved a vertex
by 2.2e-17 here, as `parser/flexcomp.mojo` had measured for the volumes.

NON-VACUITY, per case: the membrane and bending arrays are not zero where
the case asks for them, and empty or zero where it does not; a bending grid
has inner edges (two flap vertices), a membrane alone too (since MuJoCo 4.1).

Measured: the bodies bit for bit, the arrays within 7e-16 on a grid along the
axes and a few 1e-15 on a rotated one, the rest angles within 1e-14 rad.

Run with:
    pixi run mojo run -I . tests/physics3d/test_flex_shell_compile_vs_mujoco.mojo
"""

from std.math import abs
from std.python import Python, PythonObject
from std.testing import assert_true, TestSuite

from noeira.physics3d.parser.flexcomp_shell import (
    compile_shell_grid, ShellGrid, ELASTIC2D_BEND, ELASTIC2D_STRETCH, ELASTIC2D_BOTH,
)
from noeira.physics3d.parser.flexcomp import read_flexcomps, compile_flexcomp_shell

comptime DT = DType.float64
comptime S = Scalar[DT]
comptime BOUND: Float64 = 1e-15


def _floats(o: PythonObject) raises -> List[Float64]:
    var n = Int(py=o.size)
    var l = o.flatten().tolist()
    var out = List[Float64](capacity=n)
    for i in range(n):
        out.append(Float64(py=l[i]))
    return out^


def _ints(o: PythonObject) raises -> List[Int]:
    var n = Int(py=o.size)
    var l = o.flatten().tolist()
    var out = List[Int](capacity=n)
    for i in range(n):
        out.append(Int(py=l[i]))
    return out^


def _worst(a: List[S], b: List[Float64], what: String) raises -> Float64:
    """The largest difference, relative to the largest reference entry."""
    assert_true(len(a) == len(b), String("not MuJoCo's number of entries: ") + what)
    var big = 0.0
    var w = 0.0
    for i in range(len(b)):
        if abs(b[i]) > big:
            big = abs(b[i])
        var e = abs(Float64(a[i]) - b[i])
        if e > w:
            w = e
    assert_true(big > 0.0, String("MuJoCo's array is all zeros: ") + what)
    return w / big


def _same(a: List[Int], b: List[Int], what: String) raises:
    assert_true(len(a) == len(b), String("not MuJoCo's number of entries: ") + what)
    for i in range(len(b)):
        assert_true(a[i] == b[i], String("not MuJoCo's ") + what)


def _all_zero(b: List[Float64]) -> Bool:
    for i in range(len(b)):
        if b[i] != 0.0:
            return False
    return True


def _case(
    label: String, cx: Int, cy: Int, sx: Float64, sy: Float64, px: Float64, py: Float64, pz: Float64,
    elastic2d: String, mass: Float64, inertiabox: Float64, young: Float64, poisson: Float64, thickness: Float64,
    # an orientation attribute (`euler="..."`) and a `<compiler>` tag: the
    # grid then goes through the MJCF reader (`read_flexcomps`)
    orient: String = String(""), compiler: String = String(""),
) raises:
    var mujoco = Python.import_module("mujoco")
    var xml = (
        String('<mujoco>\n') + compiler + '  <size memory="50M"/>\n  <worldbody>\n    <flexcomp ' + orient + ' type="grid" count="' + String(cx)
        + " " + String(cy) + ' 1" spacing="' + String(sx) + " " + String(sy) + " " + String(sx)
        + '" pos="' + String(px) + " " + String(py) + " " + String(pz) + '" dim="2" radius=".001" mass="'
        + String(mass) + '" inertiabox="' + String(inertiabox) + '" name="towel"><elasticity young="'
        + String(young) + '" poisson="' + String(poisson) + '" thickness="' + String(thickness)
        + '" damping="0.01" elastic2d="' + elastic2d + '"/><contact selfcollide="none"/></flexcomp>\n'
        + '  </worldbody>\n</mujoco>\n'
    )
    var m = mujoco.MjModel.from_xml_string(xml)
    var mode = ELASTIC2D_BOTH
    if elastic2d == "bend":
        mode = ELASTIC2D_BEND
    elif elastic2d == "stretch":
        mode = ELASTIC2D_STRETCH
    var pos = Array[S, 3](fill=S(0))
    pos[0] = S(px)
    pos[1] = S(py)
    pos[2] = S(pz)
    var g: ShellGrid[DT]
    if orient.byte_length() > 0:
        var specs = read_flexcomps(xml)
        g = compile_flexcomp_shell[DT](specs[0])
    else:
        g = compile_shell_grid[DT](
            cx, cy, S(sx), S(sy), pos, S(mass), S(inertiabox), S(young), S(poisson), S(thickness), mode,
        )
    assert_true(Int(py=m.nflex) == 1 and Int(py=m.flex_dim[0]) == 2 and Int(py=m.flex_interp[0]) == 0, "one 2D flex")
    var nvert = Int(py=m.flex_vertnum[0])
    assert_true(g.nvert == nvert, "not MuJoCo's number of vertices")

    # the vertex bodies
    var vb = _ints(m.flex_vertbodyid)
    var bpos = List[Float64]()
    var bmass = List[Float64]()
    var binertia = List[Float64]()
    for i in range(nvert):
        var b = vb[i]
        assert_true(
            String(py=mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b)) == String("towel_") + String(i),
            "not MuJoCo's name of a vertex body",
        )
        bmass.append(Float64(py=m.body_mass[b]))
        for r in range(3):
            bpos.append(Float64(py=m.body_pos[b][r]))
            binertia.append(Float64(py=m.body_inertia[b][r]))
    var mine_mass = List[S]()
    var mine_inertia = List[S]()
    for i in range(nvert):
        mine_mass.append(g.body_mass)
        for _ in range(3):
            mine_inertia.append(g.body_inertia)
    var e_pos = _worst(g.vert, bpos, "vertex positions")
    var e_mass = _worst(mine_mass, bmass, "masses")
    var e_inertia = _worst(mine_inertia, binertia, "inertias")

    _same(g.elem, _ints(m.flex_elem), "triangles")
    _same(g.edge, _ints(m.flex_edge), "edges")
    _same(g.elemedge, _ints(m.flex_elemedge), "triangles' edges")
    _same(g.flap, _ints(m.flex_edgeflap), "flaps")
    var inner = 0
    for e in range(len(g.flap) // 2):
        if g.flap[2 * e + 1] >= 0:
            inner += 1
    var e_len = _worst(g.length0, _floats(m.flexedge_length0), "rest lengths")

    var mk = _floats(m.flex_stiffness) if Int(py=m.flex_stiffnessadr[0]) >= 0 else List[Float64]()
    var e_k = 0.0
    if mode == ELASTIC2D_BEND:
        assert_true(len(g.stiffness) == 0 and _all_zero(mk), "a membrane where elastic2d is bend")
    else:
        e_k = _worst(g.stiffness, mk, "membrane metric")
    var mb = _floats(m.flex_bending) if Int(py=m.flex_bendingadr[0]) >= 0 else List[Float64]()
    var e_b = 0.0
    var e_a = 0.0
    if mode == ELASTIC2D_STRETCH:
        assert_true(len(g.bending) == 0 and _all_zero(mb), "bending where elastic2d is stretch")
    else:
        # the matrices relative to their largest entry; the rest angles, in rad
        var ne = len(g.edge) // 2
        assert_true(len(g.bending) == len(mb), "not MuJoCo's number of bending entries")
        var mine_m = List[S]()
        var ref_m = List[Float64]()
        for k in range(len(mb)):
            if k < ne:
                e_a = max(e_a, abs(Float64(g.bending[k]) - mb[k]))
            else:
                mine_m.append(g.bending[k])
                ref_m.append(mb[k])
        e_b = _worst(mine_m, ref_m, "bending")
    print(" ", label, "| vertices", nvert, "edges", len(g.edge) // 2, "inner", inner,
          "| positions", e_pos, "masses", e_mass, "inertias", e_inertia, "| rest lengths", e_len,
          "| membrane", e_k, "| bending", e_b, "rest angles", e_a)
    assert_true(inner > 0, "no inner edge: the flaps are not exercised")
    assert_true(e_pos == 0.0 and e_mass == 0.0 and e_inertia == 0.0, "the bodies are not MuJoCo's, bit for bit")
    assert_true(e_len <= BOUND, "the rest lengths are not MuJoCo's")
    # a rotated grid's normals are sums that cancel: a rounding more
    var bound = BOUND if orient.byte_length() == 0 else 1e-14
    assert_true(e_a <= 1e-13, "the rest angles are not MuJoCo's")
    assert_true(e_k <= bound, "the membrane metric is not MuJoCo's")
    assert_true(e_b <= bound, "the bending is not MuJoCo's")


def test_d0_towel() raises:
    print("--- a 2D grid flexcomp compiled ---")
    _case("D0's towel, 15 x 15", 15, 15, 0.01, 0.01, 0.0, 0.0, 0.5, "both", 0.0075, 0.005, 1e6, 0.3, 3e-4)


def test_rectangular_offset() raises:
    _case("7 x 4, uneven spacing, moved", 7, 4, 0.023, 0.017, 0.11, -0.07, 0.31, "both", 0.4, 0.01, 3e5, 0.25, 1e-3)


def test_membrane_alone() raises:
    _case("6 x 5 stretch", 6, 5, 0.02, 0.02, 0.0, 0.0, 0.2, "stretch", 0.1, 0.005, 1e6, 0.0, 5e-4)


def test_bending_alone() raises:
    _case("5 x 6 bend", 5, 6, 0.03, 0.025, -0.02, 0.04, 0.1, "bend", 0.05, 0.005, 2e6, 0.45, 2e-4)


def test_rotated() raises:
    # `mjuu_rotVecQuat` on every point before the position, each product
    # rounded on its own; the orientation as `mjs_resolveOrientation` gives it
    _case("D0's towel, euler 90 0 0 (upright)", 15, 15, 0.01, 0.01, 0.0, 0.0, 0.09, "both", 0.0075, 0.005,
          1e6, 0.3, 3e-4, String('euler="90 0 0"'))
    _case("7 x 4, euler 30 -20 75", 7, 4, 0.023, 0.017, 0.11, -0.07, 0.31, "both", 0.4, 0.01, 3e5, 0.25, 1e-3,
          String('euler="30 -20 75"'))
    # angles whose `a / 180 * pi` and `a * (pi / 180)` differ in the last bit
    _case("7 x 4, euler 17 -34 -77", 7, 4, 0.023, 0.017, 0.11, -0.07, 0.31, "both", 0.4, 0.01, 3e5, 0.25, 1e-3,
          String('euler="17 -34 -77"'))
    _case("6 x 5, axisangle 1 2 3 40", 6, 5, 0.02, 0.02, 0.0, 0.0, 0.2, "both", 0.1, 0.005, 1e6, 0.3, 5e-4,
          String('axisangle="1 2 3 40"'))
    _case("5 x 6, quat .8 .2 -.4 .4", 5, 6, 0.03, 0.025, -0.02, 0.04, 0.1, "bend", 0.05, 0.005, 2e6, 0.45, 2e-4,
          String('quat=".8 .2 -.4 .4"'))
    _case("6 x 6, radians, eulerseq ZYX", 6, 6, 0.02, 0.02, 0.0, 0.1, 0.2, "both", 0.1, 0.005, 1e6, 0.3, 5e-4,
          String('euler="0.3 -1.1 0.7"'), String('  <compiler angle="radian" eulerseq="ZYX"/>\n'))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
