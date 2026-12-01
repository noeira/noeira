"""`<flexcomp type="grid">` compiled here, array by array against MuJoCo 4.0.1.

WHAT IS HELD

`compile_flex_grid` (`parser/flexcomp.mojo`): from the attributes of a
`<flexcomp type="grid" dim="3" dof="trilinear">` (or `"quadratic"`), every
array this engine's flex needs, against the model MuJoCo compiles from the
same element:

    the vertices                     flex_vert
    the tetrahedra, turned outward   flex_elem
    their layers                     flex_elemlayer
    the surface faces                flex_shell
    the nodes                        flex_node0, and the node bodies' body_pos
    their masses and inertias        body_mass, body_inertia
    the rest coordinates, the cells  flex_vert0, flex_vertcell
    the stiffness of every cell      flex_stiffness
    order and cells                  flex_interp, flex_cellnum

The integers are held exactly, and so are the positions, the rest
coordinates, the masses and the inertias: the same operations in the same
order, bit for bit (a pose added in the lattice's own expression, fused
into one rounding, was 6.5e-18 off on one grid and is caught). The
stiffness is held to 1e-13 of its largest entry (a sum of 8 or 27
quadrature points; measured 2.1e-16).

NON-VACUITY, per case: more than one layer of elements exists where the
grid is deep enough to have an inside (asked per case); the stiffness is
not zero; the masses add up to the flex's mass.

Run with:
    pixi run mojo run -I . tests/physics3d/test_flex_compile_vs_mujoco.mojo
"""

from std.math import abs
from std.python import Python, PythonObject
from std.testing import assert_true, TestSuite

from noeira.physics3d.parser.flexcomp import compile_flex_grid, FlexGrid

comptime DT = DType.float64
comptime S = Scalar[DT]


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


def _same(a: List[Int], b: List[Int], what: String) raises -> Int:
    assert_true(len(a) == len(b), String("not MuJoCo's number of entries: ") + what)
    var bad = 0
    for i in range(len(b)):
        if a[i] != b[i]:
            bad += 1
    return bad


def _case(
    label: String, cnt: String, cx: Int, cy: Int, cz: Int, sp: String, sx: Float64, sy: Float64, sz: Float64,
    px: Float64, py: Float64, pz: Float64, dof: String, cells: String, kx: Int, ky: Int, kz: Int,
    mass: Float64, young: Float64, poisson: Float64, inertiabox: Float64, want_layers: Int,
) raises:
    var mujoco = Python.import_module("mujoco")
    var np = Python.import_module("numpy")
    var cell_attr = String("")
    if cells.byte_length() > 0:
        cell_attr = String(' cellcount="') + cells + '"'
    var xml = (
        String('<mujoco>\n  <size memory="50M"/>\n  <worldbody>\n    <flexcomp type="grid" count="') + cnt
        + '" spacing="' + sp + '" pos="' + String(px) + ' ' + String(py) + ' ' + String(pz)
        + '" dim="3" radius=".001" mass="' + String(mass) + '" inertiabox="' + String(inertiabox)
        + '" name="a" dof="' + dof + '"' + cell_attr + '><elasticity young="' + String(young)
        + '" poisson="' + String(poisson) + '" damping="0.01"/><contact selfcollide="none"/></flexcomp>\n'
        + '  </worldbody>\n</mujoco>\n'
    )
    var m = mujoco.MjModel.from_xml_string(xml)
    var order = 1 if dof == "trilinear" else 2
    var spacing = Array[S, 3](fill=S(0))
    spacing[0] = S(sx)
    spacing[1] = S(sy)
    spacing[2] = S(sz)
    var pos = Array[S, 3](fill=S(0))
    pos[0] = S(px)
    pos[1] = S(py)
    pos[2] = S(pz)
    var g = compile_flex_grid[DT](
        cx, cy, cz, spacing, pos, order, kx, ky, kz, S(mass), S(inertiabox), S(young), S(poisson),
    )

    assert_true(Int(py=m.nflex) == 1, "one flex expected")
    assert_true(Int(py=m.flex_interp[0]) == g.order, "not MuJoCo's order")
    assert_true(
        Int(py=m.flex_cellnum[0][0]) == g.cx and Int(py=m.flex_cellnum[0][1]) == g.cy
        and Int(py=m.flex_cellnum[0][2]) == g.cz,
        "not MuJoCo's cells",
    )
    var nn = Int(py=m.flex_nodenum[0])
    var e_vert = _worst(g.vert, _floats(m.flex_vert), "vertices")
    var bad_elem = _same(g.elem, _ints(m.flex_elem), "elements")
    var bad_layer = _same(g.elemlayer, _ints(m.flex_elemlayer), "layers")
    var bad_shell = _same(g.shell, _ints(m.flex_shell), "shell")
    var e_node = _worst(g.node, _floats(m.flex_node0), "nodes")
    var bad_cell = _same(g.vertcell, _ints(m.flex_vertcell), "cells of the vertices")
    var e_vert0 = _worst(g.vert0, _floats(m.flex_vert0), "rest coordinates")
    var e_k = _worst(g.stiffness, _floats(m.flex_stiffness), "stiffness")
    # the node bodies, in the flex's node order
    var bpos = List[Float64](capacity=3 * nn)
    var bmass = List[Float64](capacity=nn)
    var binertia = List[Float64](capacity=3 * nn)
    var mine_inertia = List[S](capacity=3 * nn)
    var total = 0.0
    for i in range(nn):
        var b = Int(py=m.flex_nodebodyid[i])
        bmass.append(Float64(py=m.body_mass[b]))
        total += Float64(py=m.body_mass[b])
        for r in range(3):
            bpos.append(Float64(py=m.body_pos[b][r]))
            binertia.append(Float64(py=m.body_inertia[b][r]))
            mine_inertia.append(g.node_inertia[i])
    var e_bpos = _worst(g.node, bpos, "node bodies' positions")
    var e_mass = _worst(g.node_mass, bmass, "node masses")
    var e_inertia = _worst(mine_inertia, binertia, "node inertias")
    var layers = 0
    for e in range(len(g.elemlayer)):
        if g.elemlayer[e] + 1 > layers:
            layers = g.elemlayer[e] + 1
    print(" ", label, "| vertices", len(g.vert) // 3, "elements", len(g.elem) // 4, "layers", layers, "nodes", nn,
          "| wrong: elements", bad_elem, "layers", bad_layer, "cells", bad_cell, "shell entries", bad_shell,
          "of", len(g.shell))
    print("    relative: vertices", e_vert, "nodes", e_node, "node bodies", e_bpos, "rest coordinates", e_vert0,
          "| masses", e_mass, "inertias", e_inertia, "| stiffness", e_k)
    assert_true(layers >= want_layers, "the grid was meant to have elements inside")
    assert_true(abs(total - mass) < 1e-12 * mass, "MuJoCo's node masses do not add up to the flex's mass")
    assert_true(bad_elem == 0, "not MuJoCo's tetrahedra")
    assert_true(bad_layer == 0, "not MuJoCo's element layers")
    assert_true(bad_shell == 0 and len(g.shell) > 0, "not MuJoCo's surface faces")
    assert_true(bad_cell == 0, "not MuJoCo's cell for some vertex")
    # EXACT: the same operations in the same order (see the header)
    assert_true(e_vert == 0.0, "the vertices are not MuJoCo's to the bit")
    assert_true(e_node == 0.0 and e_bpos == 0.0, "the nodes are not MuJoCo's to the bit")
    assert_true(e_vert0 == 0.0, "the rest coordinates are not MuJoCo's to the bit")
    assert_true(e_mass == 0.0 and e_inertia == 0.0, "the node masses or inertias are not MuJoCo's to the bit")
    assert_true(e_k <= 1e-13, "the stiffness is not MuJoCo's")


def test_trilinear_one_cell() raises:
    print("--- flexcomp grid: trilinear, one cell ---")
    _case("4 4 4", "4 4 4", 4, 4, 4, ".1 .07 .05", 0.1, 0.07, 0.05, 0.3, -0.2, 1.0,
          "trilinear", "", 1, 1, 1, 2.0, 1e4, 0.45, 0.005, 1)
    _case("8 8 8", "8 8 8", 8, 8, 8, ".07 .07 .07", 0.07, 0.07, 0.07, 0.0, 0.0, 0.5,
          "trilinear", "", 1, 1, 1, 5.0, 3e5, 0.3, 0.005, 3)


def test_trilinear_several_cells() raises:
    print("--- flexcomp grid: trilinear, several cells ---")
    _case("7 5 9, cells 2 1 3", "7 5 9", 7, 5, 9, ".06 .06 .06", 0.06, 0.06, 0.06, 0.0, 0.0, 0.5,
          "trilinear", "2 1 3", 2, 1, 3, 5.0, 3e5, 0.3, 0.005, 2)
    _case("6 7 5, cells 3 2 2", "6 7 5", 6, 7, 5, ".05 .04 .08", 0.05, 0.04, 0.08, -0.4, 0.1, 0.9,
          "trilinear", "3 2 2", 3, 2, 2, 1.3, 2e4, 0.2, 0.01, 2)


def test_quadratic() raises:
    print("--- flexcomp grid: quadratic ---")
    _case("8 8 8, one cell", "8 8 8", 8, 8, 8, ".07 .07 .07", 0.07, 0.07, 0.07, 0.0, 0.0, 0.5,
          "quadratic", "", 1, 1, 1, 5.0, 3e5, 0.2, 0.005, 3)
    _case("6 5 4, cells 2 1 1", "6 5 4", 6, 5, 4, ".05 .06 .07", 0.05, 0.06, 0.07, 0.2, 0.3, 0.7,
          "quadratic", "2 1 1", 2, 1, 1, 3.0, 5e4, 0.35, 0.02, 1)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
