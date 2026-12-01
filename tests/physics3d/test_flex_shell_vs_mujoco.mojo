"""A 2D flex's force and stiffness (`flex/shell.mojo`) against MuJoCo 4.0.1.

WHAT IS HELD

On towels (`flexcomp type="grid" dim="2"`, 5x5 to 9x9 vertices), each in
states that are deformed (a few mm of noise on 1.75 to 3.5 cm edges, so some
edges are compressed and some stretched, and the towel is not flat) and
moving:

  * `shell_edges` against `flexedge_length` and `flexedge_velocity`;
  * `shell_passive` against `qfrc_spring` and `qfrc_damper`;
  * `shell_stiffness`, scaled by `h^2 + h damping`, against the step's
    `efm_K` (the `discrete` metric's flex block, CSR), all of it, as a
    dense matrix.

For each `elastic2d`: both, stretch (the membrane alone), bend (the bending
alone; MuJoCo then keeps no CSR, so its stiffness is not compared, only
its force).

The arrays the routines read are MuJoCo's COMPILED ones (`flex_elem`,
`flex_elemedge`, `flex_edge`, `flex_edgeflap`, `flex_stiffness`,
`flex_bending`, `flexedge_length0`, `flex_damping`): this file holds the
force and the stiffness, not the compiler.

NON-VACUITY. Each state must have a compressed edge whose tension is
negative (the metric clamps it, the force does not) and a stretched one;
the forces compared must not be small.

Run with:
    pixi run mojo run -I . tests/physics3d/test_flex_shell_vs_mujoco.mojo
"""

from std.math import abs
from std.python import Python, PythonObject
from std.testing import assert_true, TestSuite

from noeira.physics3d.flex.shell import (
    FlexShell,
    shell_edges,
    shell_passive,
    shell_stiffness,
)

comptime DT = DType.float64
comptime S = Scalar[DT]

# Relative to the largest value of each quantity. Measured worst over the
# five towels: edges 1.7e-16, spring 2.7e-16, damper 3.4e-16, K 3.8e-16.
comptime TOL_EDGE: Float64 = 2e-15
comptime TOL_FORCE: Float64 = 2e-15
comptime TOL_K: Float64 = 2e-15


def _towel(n: Int, elastic2d: String) -> String:
    var sp = 0.14 / Float64(n - 1)
    return (
        String('<mujoco><option timestep="2e-3" integrator="discrete" solver="CG"/><worldbody>')
        + '<flexcomp type="grid" count="' + String(n) + " " + String(n) + ' 1" spacing="'
        + String(sp) + " " + String(sp) + " " + String(sp)
        + '" pos="0 0 0.1" dim="2" radius=".002" mass="0.0075" name="towel">'
        + '<elasticity young="1e6" poisson="0.3" thickness="3e-4" damping="1e-2" elastic2d="'
        + elastic2d + '"/><contact selfcollide="none"/></flexcomp></worldbody></mujoco>'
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


def _max_rel(a: List[S], b: List[S]) -> Float64:
    var err = 0.0
    var top = 0.0
    for i in range(len(a)):
        err = max(err, abs(Float64(a[i] - b[i])))
        top = max(top, abs(Float64(b[i])))
    return err / top if top > 0.0 else err


def _ellipsoid() -> String:
    """A closed 2D surface: its reference is CURVED, so the bending's
    `b16` term is not zero (it is on a flat towel)."""
    return (
        String('<mujoco><option timestep="2e-3" integrator="discrete" solver="CG"/><worldbody>')
        + '<flexcomp type="ellipsoid" count="6 6 6" spacing=".03 .03 .03" pos="0 0 .5" dim="2" radius=".002" mass="0.01" name="t">'
        + '<elasticity young="1e6" poisson="0.3" thickness="3e-4" damping="1e-2" elastic2d="both"/>'
        + '<contact selfcollide="none"/></flexcomp></worldbody></mujoco>'
    )


def _case(n: Int, elastic2d: String, states: Int, xml: String = "", flip: Bool = False) raises:
    """`flip`: one inner edge's bending stencil negated, in MuJoCo's
    compiled model and in ours. No flexcomp makes a stencil whose trace is
    negative (measured on grids, ellipsoids, cylinders, boxes), and the
    metric leaves such a stencil out (`flexBendConvex`): this is what holds
    that rule."""
    var mujoco = Python.import_module("mujoco")
    var np = Python.import_module("numpy")
    var m = mujoco.MjModel.from_xml_string(xml if xml.byte_length() > 0 else _towel(n, elastic2d))
    var flipped = -1
    if flip:
        var flap = _ints(m.flex_edgeflap)
        for e in range(Int(py=m.flex_edgenum[0])):
            if flap[2 * e + 1] != -1:
                flipped = e
                break
        assert_true(flipped >= 0, "no inner edge to flip")
        m.flex_bending[17 * flipped : 17 * flipped + 16] *= -1.0
    var nvert = Int(py=m.flex_vertnum[0])
    var nv = Int(py=m.nv)
    # THE FIXTURE'S ASSUMPTIONS, on MuJoCo's model: one 2D flex, not
    # interpolated, every vertex a body of its own on three world slides,
    # the vertices' dofs in vertex order
    assert_true(Int(py=m.nflex) == 1 and Int(py=m.flex_dim[0]) == 2, "one 2D flex expected")
    assert_true(Int(py=m.flex_interp[0]) == 0, "a flex that is not interpolated expected")
    assert_true(nv == 3 * nvert, "three dofs per vertex expected")
    var vb = _ints(m.flex_vertbodyid)
    for i in range(nvert):
        assert_true(Int(py=m.body_dofadr[vb[i]]) == 3 * i, "the vertices' dofs are not in vertex order")
    assert_true(
        Bool(py=np.all(m.jnt_type == 2))
        and Bool(py=np.allclose(m.jnt_axis.reshape(-1, 3, 3), np.eye(3)))
        and Bool(py=np.allclose(m.body_quat[1:], np.array([1.0, 0.0, 0.0, 0.0]))),
        "slides along the world axes expected",
    )
    var ne = Int(py=m.flex_edgenum[0])
    var nel = Int(py=m.flex_elemnum[0])
    var stiff = List[S]()
    if Int(py=m.flex_stiffnessadr[0]) >= 0:
        var k = _floats(m.flex_stiffness)
        if k[0] != S(0):
            for t in range(nel):
                for q in range(6):
                    stiff.append(k[21 * t + q])
    var bend = List[S]()
    if Int(py=m.flex_bendingadr[0]) >= 0:
        bend = _floats(m.flex_bending)
        assert_true(len(bend) == 17 * ne, "flex_bending is not 17 numbers per edge")
        if flipped >= 0:
            var tr = bend[17 * flipped] + bend[17 * flipped + 5] + bend[17 * flipped + 10] + bend[17 * flipped + 15]
            assert_true(tr < S(0), "the flipped stencil's trace is not negative")
        var b16 = 0
        for e in range(ne):
            if bend[17 * e + 16] != S(0):
                b16 += 1
        if xml.byte_length() > 0:
            assert_true(b16 > 0, "a curved reference without a curved-reference term")
    var shell = FlexShell[DT](
        nvert,
        _ints(m.flex_elem),
        _ints(m.flex_elemedge),
        _ints(m.flex_edge),
        _ints(m.flex_edgeflap),
        stiff^,
        bend^,
        _floats(m.flexedge_length0),
        S(Float64(py=m.flex_damping[0])),
    )
    var h = S(Float64(py=m.opt.timestep))
    var scale = h * h + h * shell.damping
    var body_pos = _floats(m.body_pos)
    var rng = np.random.default_rng(n * 10 + elastic2d.byte_length())
    var worst_e = 0.0
    var worst_s = 0.0
    var worst_d = 0.0
    var worst_k = 0.0
    for st in range(states):
        var d = mujoco.MjData(m)
        var q0 = rng.standard_normal(nv) * 0.004
        var v0 = rng.standard_normal(nv) * 0.05
        d.qpos[:] = q0
        d.qvel[:] = v0
        mujoco.mj_forward(m, d)
        var qpos = _floats(d.qpos)
        var qvel = _floats(d.qvel)
        var xpos = List[S](length=3 * nvert, fill=S(0))
        var vel = List[S](length=3 * nvert, fill=S(0))
        for i in range(nvert):
            for r in range(3):
                xpos[3 * i + r] = body_pos[3 * vb[i] + r] + qpos[3 * i + r]
                vel[3 * i + r] = qvel[3 * i + r]
        var mjx = _floats(d.flexvert_xpos)
        assert_true(_max_rel(xpos, mjx) <= 1e-15, "the vertices are not where MuJoCo has them")
        var length = List[S]()
        var rate = List[S]()
        shell_edges[DT](shell, xpos, vel, length, rate)
        var el = max(_max_rel(length, _floats(d.flexedge_length)), _max_rel(rate, _floats(d.flexedge_velocity)))
        worst_e = max(worst_e, el)
        var spring = List[S]()
        var damper = List[S]()
        shell_passive[DT](shell, h, xpos, vel, length, rate, spring, damper)
        var mjs = _floats(d.qfrc_spring)
        var mjd = _floats(d.qfrc_damper)
        worst_s = max(worst_s, _max_rel(spring, mjs))
        worst_d = max(worst_d, _max_rel(damper, mjd))
        var top = 0.0
        for k in range(nv):
            top = max(top, abs(Float64(mjs[k])))
        assert_true(top > 1e-4, "the forces compared are too small to mean anything")
        # the clamp: at least one negative and one positive tension
        if len(shell.stiffness) > 0:
            var neg = 0
            var pos = 0
            # the tensions as `shell_stiffness` clamps them, recomputed here
            for t in range(shell.elem_count()):
                var p = 6 * t
                var km = [shell.stiffness[p], shell.stiffness[p + 1], shell.stiffness[p + 2],
                          shell.stiffness[p + 1], shell.stiffness[p + 3], shell.stiffness[p + 4],
                          shell.stiffness[p + 2], shell.stiffness[p + 4], shell.stiffness[p + 5]]
                var s = List[S]()
                for e in range(3):
                    var id = shell.elemedge[3 * t + e]
                    s.append(length[id] * length[id] - shell.length0[id] * shell.length0[id])
                for e in range(3):
                    var te = km[3 * e] * s[0] + km[3 * e + 1] * s[1] + km[3 * e + 2] * s[2]
                    if te < S(0):
                        neg += 1
                    elif te > S(0):
                        pos += 1
            assert_true(neg > 0 and pos > 0, "no compressed or no stretched edge: the clamp is not exercised")
        # the stiffness, against the step's `efm_K` (built for this state)
        if Int(py=m.flex_stiffnessadr[0]) >= 0 and len(shell.stiffness) > 0:
            var d2 = mujoco.MjData(m)
            d2.qpos[:] = q0
            d2.qvel[:] = v0
            mujoco.mj_step(m, d2)
            var rowadr = _ints(d2.efm_K_rowadr)
            var rownnz = _ints(d2.efm_K_rownnz)
            var colind = _ints(d2.efm_K_colind)
            var val = _floats(d2.efm_K_val)
            var kref = List[S](length=nv * nv, fill=S(0))
            for i in range(nv):
                for q in range(rownnz[i]):
                    kref[i * nv + colind[rowadr[i] + q]] += val[rowadr[i] + q]
            var diag = List[S]()
            var offd = List[S]()
            shell_stiffness[DT](shell, scale, xpos, length, diag, offd)
            var kme = List[S](length=nv * nv, fill=S(0))
            for i in range(nvert):
                for r in range(3):
                    for c in range(3):
                        kme[(3 * i + r) * nv + 3 * i + c] += diag[9 * i + 3 * r + c]
            for p in range(shell.pair_count()):
                var a = shell.pair_a[p]
                var b = shell.pair_b[p]
                for r in range(3):
                    for c in range(3):
                        kme[(3 * a + r) * nv + 3 * b + c] += offd[9 * p + 3 * r + c]
                        kme[(3 * b + c) * nv + 3 * a + r] += offd[9 * p + 3 * r + c]
            worst_k = max(worst_k, _max_rel(kme, kref))
    print(" ", n, "x", n, elastic2d, "(ellipsoid)" if xml.byte_length() > 0 else "", "(one stencil flipped)" if flip else "", "| edges", worst_e, "| spring", worst_s, "| damper", worst_d, "| K", worst_k)
    assert_true(worst_e <= TOL_EDGE, "the edges are not MuJoCo's")
    assert_true(worst_s <= TOL_FORCE, "the elastic force is not MuJoCo's")
    assert_true(worst_d <= TOL_FORCE, "the damping force is not MuJoCo's")
    assert_true(worst_k <= TOL_K, "the stiffness is not the metric's")


def test_membrane_and_bending() raises:
    print("--- 2D flex: membrane and bending ---")
    _case(5, "both", 4)
    _case(7, "both", 4)
    _case(9, "both", 3)


def test_a_curved_reference() raises:
    print("--- 2D flex: a curved reference (an ellipsoid's surface) ---")
    _case(0, "both", 3, _ellipsoid())


def test_a_stencil_that_is_not_convex() raises:
    print("--- 2D flex: a bending stencil with a negative trace ---")
    _case(7, "both", 2, flip=True)


def test_membrane_alone() raises:
    print("--- 2D flex: the membrane alone ---")
    _case(7, "stretch", 4)


def test_bending_alone() raises:
    print("--- 2D flex: the bending alone ---")
    _case(7, "bend", 4)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
