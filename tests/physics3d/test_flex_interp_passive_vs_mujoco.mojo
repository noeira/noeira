"""The passive force of an interpolated flex, against MuJoCo 4.2.

WHAT IS HELD

`noeira/physics3d/flex/interp.mojo` against `mjData.qfrc_spring` and
`mjData.qfrc_damper`, on states MuJoCo itself reaches: each model is kicked,
falls on a plane and a tilted box, deforms and turns for 1.2 s, and every
40th state is compared. The arrays the routine reads (`flex_node0`,
`flex_stiffness`, `flex_damping`, `flex_cellnum`, `flex_interp`) are taken from
MuJoCo's COMPILED model: this file holds the force, not the compiler.

  * a single trilinear cell (an ellipsoid in its box);
  * several trilinear cells, on a grid and on an ellipsoid;
  * a single quadratic cell (27 nodes, an 81 x 81 stiffness).

On the same states, `flex_interp_vertices` against `mjData.flexvert_xpos`.

And `mat2rot` against `mujoco.mju_mat2Rot` directly, including the matrices
its ordinary exit does not cover: half a turn away from the start, where the
gradient is zero and the eigenvalue branch has to act.

⚠ WHY THE ROTATION HAS A TEST OF ITS OWN. The force agrees with MuJoCo to
1e-12 only because the rotation is MuJoCo's ITERATE, stopped where MuJoCo
stops it (a step below 1e-9). On the rollouts the half-turn branch is never
taken (measured: 0 times in 120 states), so a wrong transcription of it
would pass every force test here.

NON-VACUITY. Each rollout asserts that the flex touched something, that the
forces compared are not small, and that at least one cell needed more than
four rotation iterations: a flex at rest in its rest shape has zero force and
an identity rotation, and would agree with anything.

Run with:
    pixi run mojo run -I . tests/physics3d/test_flex_interp_passive_vs_mujoco.mojo
"""

from std.math import abs
from std.python import Python, PythonObject
from std.testing import assert_true, TestSuite

from noeira.physics3d.flex import (
    FlexInterp,
    flex_interp_passive,
    flex_interp_vertices,
    mat2rot,
)

comptime DT = DType.float64
comptime S = Scalar[DT]

# Measured with the routine in place, worst over the four models: spring
# 2.5e-12 on forces up to 260, damper 5.3e-13 on forces up to 46. The bound is
# relative to the largest force of the rollout.
comptime TOL_REL: Float64 = 1e-11
# `mat2rot` against `mju_mat2Rot`: the same iteration in the same arithmetic.
# Measured 4.4e-16.
comptime TOL_QUAT: Float64 = 1e-13

# Vertex positions against `flexvert_xpos`: a sum of at most 27 products of
# numbers below 2. Measured 4.4e-16.
comptime TOL_VERT: Float64 = 1e-14

comptime HEAD = String("""<mujoco>
  <option solver="Newton" tolerance="1e-6" timestep="1e-3" integrator="Euler"/>
  <size memory="20M"/>
  <worldbody>
    <geom type="plane" size="3 3 .1"/>
    <geom type="box" pos="0.3 0 0.15" size=".3 .5 .15" euler="0 12 0"/>
""")
comptime TAIL = String("""  </worldbody>
</mujoco>
""")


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


def _rollout(label: String, flexcomp: String, move_every: Int = 0) raises:
    """`move_every` > 0 assigns every such vertex to the NEXT cell before the
    rollout, on MuJoCo's model and on ours: `mju_cellLookup` then evaluates
    it outside the cell its coordinates fall in, clipped at 0.02. Every 7th
    of the others is given NO cell (-1), so the lookup finds it by itself."""
    var mujoco = Python.import_module("mujoco")
    var np = Python.import_module("numpy")
    var m = mujoco.MjModel.from_xml_string(HEAD + flexcomp + TAIL)
    var d = mujoco.MjData(m)
    var nv = Int(py=m.nv)
    var order = Int(py=m.flex_interp[0])
    var nn = Int(py=m.flex_nodenum[0])

    # THE FIXTURE'S OWN ASSUMPTIONS, asserted on MuJoCo's model: one flex,
    # centred (a node is its body's origin), every node on three slides along
    # the world axes, so that the node's world velocity is its three `qvel`
    # and the node force is its three `qfrc`.
    assert_true(Int(py=m.nflex) == 1, "one flex expected")
    assert_true(order == 1 or order == 2, "a volume flex of order 1 or 2 expected")
    assert_true(Bool(py=m.flex_centered[0]), "a centred flex expected")
    assert_true(nv == 3 * nn, "three dofs per node expected")
    assert_true(
        Bool(py=np.all(m.jnt_type == 2))
        and Bool(py=np.allclose(m.jnt_axis.reshape(-1, 3, 3), np.eye(3)))
        and Bool(py=np.allclose(m.body_quat[1:], np.array([1.0, 0.0, 0.0, 0.0]))),
        "slides along the world axes expected",
    )

    var flex = FlexInterp[DT](
        order,
        Int(py=m.flex_cellnum[0][0]),
        Int(py=m.flex_cellnum[0][1]),
        Int(py=m.flex_cellnum[0][2]),
        S(Float64(py=m.flex_damping[0])),
        _floats(m.flex_node0),
        _floats(m.flex_stiffness),
    )
    assert_true(flex.node_count() == nn, "the lattice's node count is not MuJoCo's")
    var nd = 3 * flex.nodes_per_cell()
    assert_true(
        len(flex.stiffness) == flex.cell_count() * nd * nd,
        "flex_stiffness is not one (3 npe)^2 matrix per cell",
    )

    var nvert = Int(py=m.flex_vertnum[0])
    var moved = 0
    var unassigned = 0
    if move_every > 0:
        var nat = _ints(m.flex_vertcell)
        for v in range(nvert):
            if v % move_every == 0:
                m.flex_vertcell[v] = (nat[v] + 1) % flex.cell_count()
                moved += 1
            elif v % 7 == 0:
                # no cell given: the lookup has to find it from the coordinates
                m.flex_vertcell[v] = -1
                unassigned += 1
    var vert0 = _floats(m.flex_vert0)
    var vertcell = _ints(m.flex_vertcell)
    var vx = List[S](length=3 * nvert, fill=S(0))
    var worst_x = 0.0

    # the node bodies' dof addresses, in node order
    var dofadr = List[Int](capacity=nn)
    for i in range(nn):
        dofadr.append(Int(py=m.body_dofadr[m.flex_nodebodyid[i]]))

    # a first kick, so that the flex deforms and turns before it lands
    for i in range(nv):
        d.qvel[i] = 0.3 * Float64(py=np.sin(1.7 * Float64(i)))

    var frc = List[S](length=3 * nn, fill=S(0))
    var dmp = List[S](length=3 * nn, fill=S(0))
    var worst_s = 0.0
    var worst_d = 0.0
    var big_s = 0.0
    var big_d = 0.0
    var most_iters = 0
    var most_con = 0
    var states = 0
    for step in range(1200):
        mujoco.mj_step(m, d)
        if step % 40 == 39:
            mujoco.mj_forward(m, d)
            var xb = d.xpos.flatten().tolist()
            var qv = d.qvel.flatten().tolist()
            var xpos = List[S](capacity=3 * nn)
            var vel = List[S](capacity=3 * nn)
            for i in range(nn):
                var b = Int(py=m.flex_nodebodyid[i])
                for r in range(3):
                    xpos.append(S(Float64(py=xb[3 * b + r])))
                    vel.append(S(Float64(py=qv[dofadr[i] + r])))
            var iters = flex_interp_passive[DT](flex, xpos, vel, frc, dmp)
            if iters > most_iters:
                most_iters = iters
            var qs = d.qfrc_spring.flatten().tolist()
            var qd = d.qfrc_damper.flatten().tolist()
            for i in range(nn):
                for r in range(3):
                    var ms = Float64(py=qs[dofadr[i] + r])
                    var md = Float64(py=qd[dofadr[i] + r])
                    var es = abs(Float64(frc[3 * i + r]) - ms)
                    var ed = abs(Float64(dmp[3 * i + r]) - md)
                    if es > worst_s:
                        worst_s = es
                    if ed > worst_d:
                        worst_d = ed
                    if abs(ms) > big_s:
                        big_s = abs(ms)
                    if abs(md) > big_d:
                        big_d = abs(md)
            flex_interp_vertices[DT](
                flex.order, flex.cx, flex.cy, flex.cz, vert0, vertcell, xpos, vx
            )
            var mx = d.flexvert_xpos.flatten().tolist()
            for i in range(3 * nvert):
                var ex = abs(Float64(vx[i]) - Float64(py=mx[i]))
                if ex > worst_x:
                    worst_x = ex
            var nc = Int(py=d.ncon)
            if nc > most_con:
                most_con = nc
            states += 1

    print(" ", label, "| order", order, "cells", flex.cx, flex.cy, flex.cz, "nodes", nn,
          "| states", states, "contacts up to", most_con, "rotation iterations up to", most_iters)
    print("    spring: worst", worst_s, "of", big_s, "  damper: worst", worst_d, "of", big_d)
    print("    vertices:", nvert, "worst", worst_x, " assigned to another cell:", moved,
          " given no cell:", unassigned)
    assert_true(worst_x <= TOL_VERT, "the vertices are not MuJoCo's flexvert_xpos")
    if move_every > 0:
        assert_true(moved > 20, "too few vertices were moved to another cell to hold the redirect")
        assert_true(unassigned > 20, "too few vertices were left without a cell to hold the lookup")
    assert_true(most_con > 0, "the flex never touched anything: the states compared are a free fall")
    assert_true(big_s > 1.0 and big_d > 0.1, "the forces compared are too small to hold anything")
    assert_true(most_iters > 4, "no cell turned: the rotation was not exercised")
    assert_true(worst_s <= TOL_REL * big_s, "the elastic force is not MuJoCo's qfrc_spring")
    assert_true(worst_d <= TOL_REL * big_d, "the damping force is not MuJoCo's qfrc_damper")


comptime ELAST_SOFT = String('<elasticity young="1e3" poisson="0.49" damping="0.1"/><contact selfcollide="none"/></flexcomp>')
comptime ELAST_MID = String('<elasticity young="2e3" poisson="0.3" damping="0.05"/><contact selfcollide="none"/></flexcomp>')
comptime ELAST_STIFF = String('<elasticity young="1e4" poisson="0.1" damping="0.0001"/><contact selfcollide="none"/></flexcomp>')


def test_one_trilinear_cell() raises:
    print("--- flex passive: one trilinear cell ---")
    _rollout(
        "ellipsoid",
        String('<flexcomp type="ellipsoid" count="8 8 8" spacing=".07 .07 .07" pos="0 0 1" dim="3" radius=".001" mass="5" name="a" dof="trilinear">')
        + ELAST_SOFT,
    )


def test_several_trilinear_cells() raises:
    print("--- flex passive: several trilinear cells ---")
    _rollout(
        "grid 2 1 3",
        String('<flexcomp type="grid" count="7 5 9" spacing=".06 .06 .06" pos="0 0 1" dim="3" radius=".001" mass="5" name="a" dof="trilinear" cellcount="2 1 3">')
        + ELAST_MID,
    )
    _rollout(
        "ellipsoid 2 2 2",
        String('<flexcomp type="ellipsoid" count="9 9 9" spacing=".06 .06 .06" pos="0 0 1" dim="3" radius=".001" mass="5" name="a" dof="trilinear" cellcount="2 2 2">')
        + ELAST_MID,
    )


def test_vertices_assigned_to_another_cell() raises:
    """MuJoCo's compiler assigns a vertex to a neighbouring cell when its own
    is empty. None of the models above has such a vertex (counted: 0 of 2,400
    over seven models), so the fixture makes some: every 5th vertex is given
    the next cell, on MuJoCo's model before the rollout and on ours. And
    every vertex of a compiled model HAS a cell, so the lookup from the
    coordinates alone is never used either: every 7th is given none.

    The lattice is 2 x 3 x 4 on purpose: with two equal counts a cell index
    decoded with the wrong one is the same cell (mutation V4 survived on
    2 x 2 x 2)."""
    print("--- flex passive: vertices assigned to another cell ---")
    _rollout(
        "ellipsoid 2 3 4, every 5th vertex moved",
        String('<flexcomp type="ellipsoid" count="9 9 9" spacing=".06 .06 .06" pos="0 0 1" dim="3" radius=".001" mass="5" name="a" dof="trilinear" cellcount="2 3 4">')
        + ELAST_MID,
        5,
    )


def test_one_quadratic_cell() raises:
    print("--- flex passive: one quadratic cell ---")
    _rollout(
        "grid",
        String('<flexcomp type="grid" count="8 8 8" spacing=".07 .07 .07" pos="0 0 1" dim="3" radius=".001" mass="5" name="a" dof="quadratic">')
        + ELAST_STIFF,
    )


def _rot_case(
    label: String,
    expr: String,
    mut worst: Float64,
    start: String = "[1.0, 0.0, 0.0, 0.0]",
) raises -> Int:
    """`mat2rot` on the matrix `expr` evaluates to (numpy, 3x3), against
    `mju_mat2Rot`, both started from the quaternion `start` evaluates to.
    Returns MuJoCo's iteration count."""
    var mujoco = Python.import_module("mujoco")
    var np = Python.import_module("numpy")
    var mat = Python.evaluate(expr)
    var flat = np.ascontiguousarray(mat, dtype=np.float64).reshape(9)
    var q = np.array(Python.evaluate(start), dtype=np.float64)
    var a = Array[S, 9](fill=S(0))
    for i in range(9):
        a[i] = S(Float64(py=flat[i]))
    var mine = Array[S, 4](fill=S(0))
    for i in range(4):
        mine[i] = S(Float64(py=q[i]))
    var mj_iters = Int(py=mujoco.mju_mat2Rot(q, flat))
    var iters = mat2rot[DT](a, mine)
    var e = 0.0
    for i in range(4):
        var x = abs(Float64(mine[i]) - Float64(py=q[i]))
        if x > e:
            e = x
    if e > worst:
        worst = e
    print("   ", label, "| iterations", iters, "MuJoCo", mj_iters, "| quaternion",
          Float64(mine[0]), Float64(mine[1]), Float64(mine[2]), Float64(mine[3]), "| worst difference", e)
    assert_true(iters == mj_iters, "mat2rot did not take MuJoCo's number of iterations")
    return mj_iters


comptime NP = String("__import__('numpy')")
comptime ROT = String("__import__('scipy.spatial.transform', fromlist=['Rotation']).Rotation")


def test_the_rotation_is_mujocos_iterate() raises:
    print("--- flex passive: mat2rot against mju_mat2Rot ---")
    var worst = 0.0
    # ordinary: rotations times stretches and shears, small and large angles
    _ = _rot_case("identity", NP + ".eye(3)", worst)
    _ = _rot_case("a stretch", NP + ".diag([1.3, 0.8, 1.1])", worst)
    _ = _rot_case(
        "0.3 rad about z, sheared",
        NP + ".array([[0.955, -0.296, 0.1], [0.296, 0.955, 0.0], [0.05, 0.0, 1.2]])",
        worst,
    )
    _ = _rot_case(
        "2 rad about (1,1,0), stretched",
        ROT + ".from_rotvec([1.4142, 1.4142, 0.0]).as_matrix() @ " + NP + ".diag([1.2, 0.9, 1.05])",
        worst,
    )
    var far = _rot_case("3.1 rad about x", ROT + ".from_rotvec([3.1, 0.0, 0.0]).as_matrix()", worst)
    assert_true(far > 6, "a turn of 3.1 rad took few iterations: the case is not what it says")

    # ANY MATRIX: 1000 of them, turned and stretched or with normal entries (a
    # negative determinant for half of those: the steps that are not Newton's)
    var mjc = Python.import_module("mujoco")
    var npy = Python.import_module("numpy")
    var rng = npy.random.default_rng(3)
    var most = 0
    var apart = 0
    var unsteady = 0
    for k in range(1000):
        var mm = rng.normal(size=Python.tuple(3, 3))
        if k % 2 == 0:
            var f = npy.linalg.qr(mm)
            var turn = f[0] * npy.linalg.det(f[0])
            mm = npy.matmul(turn, npy.diag(rng.uniform(0.6, 1.5, 3)))
        var fl = npy.ascontiguousarray(mm).reshape(9).copy()
        var qq = npy.array(Python.evaluate("[1.0, 0.0, 0.0, 0.0]"))
        var a = Array[S, 9](fill=S(0))
        for i in range(9):
            a[i] = S(Float64(py=fl[i]))
        var mine = Array[S, 4](fill=S(0))
        mine[0] = S(1)
        var nmj = Int(py=mjc.mju_mat2Rot(qq, fl))
        var n = mat2rot[DT](a, mine)
        most = max(most, nmj)
        var off = 0.0
        for i in range(4):
            off = max(off, abs(Float64(mine[i]) - Float64(py=qq[i])))
        if n == nmj and off <= TOL_QUAT:
            worst = max(worst, off)
            continue
        # does MuJoCo's own path hold when its input moves by a rounding?
        var holds = True
        for _ in range(20):
            var q2 = npy.array(Python.evaluate("[1.0, 0.0, 0.0, 0.0]"))
            var moved = fl * (1.0 + 2e-16 * rng.integers(-1, 2, 9))
            var n2 = Int(py=mjc.mju_mat2Rot(q2, moved))
            if n2 != nmj or Float64(py=npy.abs(q2 - qq).max()) > TOL_QUAT:
                holds = False
        if holds:
            apart += 1
            print("    matrix", k, "| iterations", n, "MuJoCo", nmj, "| difference", off)
        else:
            unsteady += 1
    print("    1000 matrices | most iterations", most, "| not MuJoCo's", apart,
          "| where a rounding moves MuJoCo's own", unsteady, "| worst elsewhere", worst)
    assert_true(unsteady < 20, "too many matrices decided by a rounding")
    assert_true(most > 20 and apart == 0, "mat2rot is not MuJoCo's iteration on any matrix")

    # HALF A TURN FROM THE START: the gradient is zero at the identity, the
    # ordinary exit's test fails (the point is a saddle), and only the
    # eigenvalue branch gets the iteration out. NON-VACUITY: MuJoCo's answer
    # must not be the identity, which it would be had the iteration stopped.
    var mujoco = Python.import_module("mujoco")
    var np = Python.import_module("numpy")
    var half = List[String]()
    half.append(NP + ".diag([1.0, -1.0, -1.0])")
    half.append(NP + ".diag([-1.2, -0.9, 1.1])")
    half.append("2.0 * " + NP + ".outer([1/3, 2/3, 2/3], [1/3, 2/3, 2/3]) - " + NP + ".eye(3)")
    for i in range(len(half)):
        var n = _rot_case("half a turn, case " + String(i), half[i], worst)
        var q = np.array([1.0, 0.0, 0.0, 0.0])
        _ = mujoco.mju_mat2Rot(q, np.ascontiguousarray(Python.evaluate(half[i]), dtype=np.float64).reshape(9))
        assert_true(
            abs(Float64(py=q[0])) < 1e-6 and n >= 1,
            "MuJoCo did not leave the identity on a half turn: the branch under test was not taken",
        )

    # THE SAME SADDLE REACHED AWAY FROM THE IDENTITY: the half turn is about
    # `R` times the eigenvector, and from the identity `R` is not there to be
    # forgotten.
    var r0 = ROT + ".from_rotvec([0.3, 0.4, 0.5])"
    var n_away = _rot_case(
        "half a turn from a start that is not the identity",
        r0 + ".as_matrix() @ " + NP + ".diag([1.0, -1.0, -1.0])",
        worst,
        NP + ".roll(" + r0 + ".as_quat(), 1)",
    )
    assert_true(n_away >= 1, "the start was not a saddle: the case is not what it says")

    # A MATRIX OF RANK ONE: the step is zero, the positive-definiteness test
    # fails (two of its pivots are zero) and the point IS a maximum. The
    # eigenvalue branch has to recognise it and stop, not turn.
    var n_flat = _rot_case("rank one", NP + ".diag([1.0, 0.0, 0.0])", worst)
    assert_true(n_flat == 0, "MuJoCo turned on a rank-one matrix: the case is not what it says")
    print("  worst quaternion difference over all cases:", worst)
    assert_true(worst <= TOL_QUAT, "mat2rot is not MuJoCo's iterate")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
