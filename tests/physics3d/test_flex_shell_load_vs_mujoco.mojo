"""A towel (`<flexcomp type="grid" dim="2">`) loaded from MJCF by this engine
alone, step for step against MuJoCo 4.2 loading the same text.

WHAT IS HELD

The whole chain with no array of MuJoCo's in it: `expand_mjcf` turns the
`<flexcomp>` into its vertex bodies (`name_i`, three slides each), the loader
builds the model from them, `flexcomps_of_mjcf` and `add_flexes` compile the
shell (triangles, edges, flaps, membrane metric, bending stencils, rest
lengths, contact parameters: `parser/flexcomp_shell.mojo`) and hand it to
the integrator's `FlexWorld`. MuJoCo compiles the same text. Compared: the
model's size, the generated bodies' names and places, every vertex's
position and velocity after every step, and the number of contacts of every
step.

Cases, all under `discrete` (a cloth needs the metric): D0's towel (15 x 15,
D0's contact parameters) landing on a plane, Newton, both cones; a towel
with bending alone onto a box (its triangles); MuJoCo's CG landing on a
plane; D0's towel PINNED (`<pin>`, its three forms: `gridrange`, `range`,
`grid`), hanging from an edge onto a plane, pinned 1 mm over a box's edge
(the triangles with a pinned vertex sink into the box and get no contact,
as MuJoCo's `mjc_GeomElem` filters them: the contact count holds it), and
hanging from two corners under CG; and a free capsule on a cloth held by two
sides, compared under MuJoCo 4.2 alone (its capsule is ours; under another
release the capsule must stay on the cloth). Tolerance 1e-14 on both sides (at MuJoCo's default MuJoCo's
`qacc_smooth` is a PCG stopped at 1e-8 where this engine solves exactly:
`test_flex_shell_step_vs_mujoco`). Held at 1e-11. With `resync` a step starts
from MuJoCo's own state, and is held to round-off, or to ten times MuJoCo's own
one-step spread where a state 1e-15 off already leads it elsewhere
(`flex_spread.py`: which copy of a merged contact it keeps).

The refusals are held too: the 2D forms that are not compiled raise, by name.
So is the box of a mesh geom the midphase reads: MuJoCo's `geom_aabb`.

Run with:
    pixi run mojo run -I . tests/physics3d/test_flex_shell_load_vs_mujoco.mojo
"""

from std.math import abs
from std.python import Python, PythonObject
from std.testing import assert_true, TestSuite

from noeira.physics3d.fields import Model, Data, DynDims
from noeira.physics3d.types import ConeType
from noeira.physics3d.parser.full_parser import parse_xml_full
from noeira.physics3d.parser.expander import expand_mjcf, flexcomps_of_mjcf
from noeira.physics3d.parser.runtime_load import (
    dims_from_flat,
    build_model_runtime,
    spec_fields_runtime,
)
from noeira.physics3d.integrator.euler import EulerIntegrator
from noeira.physics3d.gpu.constants import META_IDX_NUM_CONTACTS
from noeira.physics3d.flex import FlexWorld, add_flexes

comptime DT = DType.float64
comptime S = Scalar[DT]

comptime TOL: Float64 = 1e-11

comptime FLOOR = String('    <geom name="floor" type="plane" size="3 3 .1" euler="6 -9 0" friction="0.7 0.01 0.001"/>\n')
comptime BOX = String('    <geom type="box" size=".04 .03 .02" pos="0.01 0.005 0.03" euler="5 10 20" friction="0.9 0.01 0.001"/>\n')
# D0's towel (`DEFORMABLES` notes): 15 x 15, 14 cm, D0's contact
comptime D0_TOWEL = String(
    '    <flexcomp type="grid" count="15 15 1" spacing=".01 .01 .01" pos="0 0 0.03" dim="2" radius=".002"'
    + ' mass="0.0075" name="towel"><elasticity young="1e6" poisson="0.3" thickness="3e-4" damping="1e-2"'
    + ' elastic2d="both"/><contact condim="3" solref="0.01 1" solimp=".95 .99 .0001" friction="0.3"'
    + ' selfcollide="none"/></flexcomp>\n'
)
comptime BEND_TOWEL = String(
    '    <flexcomp type="grid" count="9 9 1" spacing=".0175 .0175 .0175" pos="0.003 -0.002 0.08" dim="2"'
    + ' radius=".002" mass="0.01" name="cloth"><elasticity young="1e6" poisson="0.3" thickness="3e-4"'
    + ' damping="1e-2" elastic2d="bend"/><contact selfcollide="none"/></flexcomp>\n'
)
# D0's towel pinned (`<pin>`): its pinned vertices have no body and stay on
# the world; the rest hangs from them. The pin's three forms, one a scene
def _pinned_towel(pin: String) -> String:
    return (
        String('    <flexcomp type="grid" count="15 15 1" spacing=".01 .01 .01" pos="0 0 0.1" dim="2" radius=".002"')
        + ' mass="0.0075" name="towel"><elasticity young="1e6" poisson="0.3" thickness="3e-4" damping="1e-2"'
        + ' elastic2d="both"/><contact condim="3" solref="0.01 1" solimp=".95 .99 .0001" friction="0.3"'
        + ' selfcollide="none"/>' + pin + '</flexcomp>\n'
    )


# a box whose top is 1 mm under the pinned edge: the triangles with a pinned
# vertex sink into it, and MuJoCo gives them no contact (`mjc_GeomElem`: a
# vertex on the geom's body, the world). No column of vertices lies on its
# side, where MuJoCo itself makes 30, 32 or 59 contacts from 1e-15 off
comptime EDGE_BOX = String('    <geom type="box" size=".03 .09 .0495" pos="-0.0797 0 0.0495" friction="0.9 0.01 0.001"/>\n')
# a rigid pendulum before the flex: the vertices' dofs do not start at 0
comptime PENDULUM = String(
    '    <body name="pendulum" pos="1.5 1.5 1"><joint type="hinge" axis="0 1 0"/>'
    + '<geom type="sphere" size=".05" pos="0.2 0 0" contype="0" conaffinity="0"/></body>\n'
)


# as `cloth of a capsule` in the 4.2 notes: 9 x 9, held by two sides at z = .2
comptime CAPSULE = String(
    '    <body name="cap" pos="0.003 0.004 .24" euler="90 0 20"><freejoint/>'
    + '<geom type="capsule" size=".008 .03" mass=".02"/></body>\n'
)


def _held_cloth(elastic2d: String) -> String:
    return (
        String('    <flexcomp name="c" type="grid" dim="2" count="9 9 1" spacing=".02 .02 .02" pos="0 0 .2"')
        + ' radius=".002" mass=".01"><contact selfcollide="none" solref="0.01 1"/>'
        + '<elasticity young="1e6" poisson="0.3" thickness="3e-4" elastic2d="' + elastic2d + '" damping="0.01"/>'
        + '<pin gridrange="0 0 0 8"/><pin gridrange="8 0 8 8"/></flexcomp>\n'
    )


def _scene(solver: String, cone: String, geoms: String, flexcomp: String) -> String:
    return (
        String('<mujoco>\n  <option solver="') + solver + '" timestep="2e-3" integrator="discrete" cone="' + cone
        + '" tolerance="1e-14" iterations="500"><flag island="disable"/></option>\n  <worldbody>\n'
        + geoms + flexcomp + '  </worldbody>\n</mujoco>\n'
    )


def _capsules_like_ours(mujoco: PythonObject) raises -> Bool:
    """Whether this MuJoCo collides a capsule with a cloth as we do: 4.2's way
    (`flex/tri.mojo`)."""
    return String(py=mujoco.__version__).startswith("4.2.")


def _case[CONE: Int, SOLVER: StaticString](
    label: String, geoms: String, flexcomp: String, steps: Int, min_tri: Int = 0, tol: Float64 = TOL,
    # the first body is a free capsule: it must stay over this height, and
    # MuJoCo's steps are compared only if it has our capsule (4.2)
    stays_over: Float64 = -1,
    # each step from MuJoCo's state: on these scenes MuJoCo leaves itself
    # (`test_flex_shell_step_vs_mujoco`)
    resync: Bool = False,
) raises:
    var mujoco = Python.import_module("mujoco")
    var compare = stays_over < 0 or _capsules_like_ours(mujoco)
    var np = Python.import_module("numpy")
    var cone = String("elliptic") if CONE == ConeType.ELLIPTIC else String("pyramidal")
    var solver = String("CG") if SOLVER == "cg" else String("Newton")
    var scene = _scene(solver, cone, geoms, flexcomp)
    var mm = mujoco.MjModel.from_xml_string(scene.replace("<worldbody>", '<size memory="50M"/>\n  <worldbody>'))
    var md = mujoco.MjData(mm)
    var nv = Int(py=mm.nv)

    var flat = expand_mjcf(scene, String("."))
    var fmd = parse_xml_full(flat, String("."))
    var dims = dims_from_flat(fmd, max_contacts=1024, nmesh_verts=8)
    assert_true(dims.get_nv() == nv and dims.get_nq() == Int(py=mm.nq), "the loaded model does not have MuJoCo's nq, nv")
    var m = Model[DT, DynDims](dims)
    build_model_runtime[DT](fmd, dims, m)
    var sf = spec_fields_runtime[DT](fmd, dims, m)
    var d = Data[DT, DynDims, 1](dims)
    var integ = EulerIntegrator[
        DT, DynDims, CONE, 1, SOLVER, MAX_CONDIM=3, NOSLIP_ITER=0,
        CRBA_TREEWALK=True, FLEX=FlexWorld[DT], DISCRETE=True,
    ](dims)
    var specs = flexcomps_of_mjcf(scene, String("."))
    add_flexes[DT, DynDims](integ.flex, specs, fmd, m, dims)
    assert_true(len(specs) == Int(py=mm.nflex) and len(integ.flex.shells) == 1, "not MuJoCo's one shell")
    var wrong_names = 0
    for b in range(1, Int(py=mm.nbody)):
        var mj_name = String(py=mujoco.mj_id2name(mm, mujoco.mjtObj.mjOBJ_BODY, b))
        if b >= len(fmd.body_names) or fmd.body_names[b] != mj_name:
            wrong_names += 1
    assert_true(wrong_names == 0, "a generated body does not have MuJoCo's name at MuJoCo's place")

    # moving: a sway on every dof
    for i in range(nv):
        var v = 0.05 * Float64(py=np.sin(1.7 * Float64(i)))
        md.qvel[i] = v
        d.qvel.data[i] = S(v)
    for i in range(Int(py=mm.nq)):
        d.qpos.data[i] = sf.qpos0.data[i]

    var sys = Python.import_module("sys")
    sys.path.insert(0, "tests/physics3d")
    var own = Python.import_module("flex_spread").Spread(mm)
    var own_steps = 0  # steps on which MuJoCo leaves itself
    var worst_own = 0.0
    var ratio = 0.0
    var worst_q = 0.0
    var worst_v = 0.0
    var first_bad = -1
    var touching = 0
    var most_con = 0
    var count_mismatch = 0
    var on_tri = 0
    var lowest = 1e9
    var nq = Int(py=mm.nq)
    for s in range(steps):
        if resync:
            var rq = md.qpos.tolist()
            var rv = md.qvel.tolist()
            var rw = md.qacc_warmstart.tolist()
            for i in range(nq):
                d.qpos.data[i] = S(Float64(py=rq[i]))
            for i in range(nv):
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
        if stays_over >= 0:
            lowest = min(lowest, Float64(d.qpos.data[2]))
        mujoco.mj_step(mm, md)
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
        if nc_mj > 0:
            touching += 1
        if nc_mj > most_con:
            most_con = nc_mj
        for c in range(nc_mj):
            if Int(py=md.contact[c].elem[1]) >= 0:
                on_tri += 1
        var mq = md.qpos.flatten().tolist()
        var mv = md.qvel.flatten().tolist()
        for i in range(nq):
            var eq = abs(Float64(d.qpos.data[i]) - Float64(py=mq[i]))
            var ev = abs(Float64(d.qvel.data[i]) - Float64(py=mv[i])) if i < nv else 0.0
            if loose:
                ratio = max(ratio, max(eq, ev) / own_v)
                continue
            if eq > worst_q:
                worst_q = eq
            if ev > worst_v:
                worst_v = ev
            if first_bad < 0 and (eq > tol or ev > tol):
                first_bad = s
    print(" ", label, cone, SOLVER, "| nv", nv, "| steps", steps, "touching", touching, "contacts up to", most_con,
          "(on triangles", on_tri, ")")
    print("    worst |d qpos|", worst_q, " worst |d qvel|", worst_v, "| first step past the bound", first_bad,
          "| steps with another contact count", count_mismatch)
    if resync:
        print("    steps where MuJoCo leaves itself", own_steps, "(by up to", worst_own,
              ") | this engine there, over MuJoCo's own spread", ratio)
    if stays_over >= 0:
        print("    the capsule's lowest height", lowest, "| MuJoCo", String(py=mujoco.__version__),
              "compared" if compare else "NOT COMPARED: its capsule is another")
        assert_true(lowest > stays_over, "the capsule went through the cloth")
    if not compare:
        return
    assert_true(touching > steps // 4, "the towel hardly touched anything")
    if min_tri > 0:
        assert_true(on_tri >= min_tri, "the towel hardly touched the box (its triangles)")
    assert_true(ratio <= 10.0, "further from MuJoCo than ten times its own spread")
    assert_true(count_mismatch == 0, "not MuJoCo's number of contacts on some step")
    assert_true(worst_q <= tol, "the vertices' positions are not MuJoCo's")
    assert_true(worst_v <= tol, "the vertices' velocities are not MuJoCo's")


def test_d0_towel_on_a_plane() raises:
    print("--- a towel from MJCF ---")
    _case[ConeType.ELLIPTIC, "newton"]("D0's towel onto a plane", FLOOR, D0_TOWEL, 300)


def test_d0_towel_pyramidal_after_a_pendulum() raises:
    _case[ConeType.PYRAMIDAL, "newton"]("D0's towel after a pendulum", PENDULUM + FLOOR, D0_TOWEL, 300)


def test_bending_onto_a_box() raises:
    _case[ConeType.ELLIPTIC, "newton"]("bending alone onto a box", FLOOR + BOX, BEND_TOWEL, 300, min_tri=200, resync=True)


def test_cg_on_a_plane() raises:
    # once settled (from step 151) MuJoCo's CG leaves itself by 1e-9 under 1e-16 kicks
    _case[ConeType.ELLIPTIC, "cg"]("D0's towel onto a plane", FLOOR, D0_TOWEL, 300, resync=True)


def test_pinned_and_hanging() raises:
    print("--- a pinned towel from MJCF ---")
    # 250 steps: from step 200 the free edge grazes the plane and the scene
    # amplifies its own round-off (MuJoCo against itself, one 1e-15 kick:
    # 2e-14 at step 190, 1.7e-12 at 292); this engine tracks the same curve
    # 2 to 3 times above it to step 190 (worst 1.4e-12 over 250 steps,
    # 5.9e-11 at 292: the gap re-seeded every step where the kick is once).
    # Measured 2 Dec.
    _case[ConeType.ELLIPTIC, "newton"](
        "pinned by an edge, hanging onto a plane", FLOOR, _pinned_towel(String('<pin gridrange="0 0 0 14"/>')), 250,
        resync=True,
    )


def test_pinned_over_a_box_edge() raises:
    _case[ConeType.PYRAMIDAL, "newton"](
        "pinned over a box's edge", FLOOR + EDGE_BOX, _pinned_towel(String('<pin range="0 14"/>')), 300, min_tri=200,
        resync=True,
    )


def test_a_capsule_on_a_pinned_cloth() raises:
    """A free capsule dropped on a cloth held by two sides, 2 cm between its
    vertices: until MuJoCo 4.1 it went through (and through ours). Membrane
    and bending, then the membrane alone, whose `flex_edgeflap` 4.0.1 does not
    keep."""
    for elastic in ["both", "stretch"]:
        _case[ConeType.ELLIPTIC, "newton"](
            String("a capsule on a pinned cloth, ") + elastic, CAPSULE,
            _held_cloth(elastic), 500, min_tri=200, stays_over=0.17, resync=True,
        )


def test_pinned_cg() raises:
    _case[ConeType.ELLIPTIC, "cg"](
        "pinned by two corners", FLOOR, _pinned_towel(String('<pin grid="0 0 0 14"/>')), 300,
        resync=True,
    )


def _refused(label: String, flexcomp: String) raises:
    var raised = False
    var why = String("")
    try:
        _ = expand_mjcf(_scene("Newton", "elliptic", "", flexcomp), String("."))
    except e:
        raised = True
        why = String(e)
    print(" ", label, "->", why)
    assert_true(raised, String("a 2D flexcomp that is not compiled was accepted: ") + label)
    assert_true("flexcomp" in why, "the refusal does not name the flexcomp")


def test_a_mesh_reaching_the_towel_raises() raises:
    # a mesh geom passes the midphase's leaf tests (its box from its hull's
    # vertices) only where it can touch a triangle, and there it raises:
    # `mjc_ConvexElem` of a mesh and a triangle is not built. D0's arm keeps
    # its meshes away from the towel (`test_d0_fold_vs_mujoco`).
    var scene = (
        String('<mujoco>\n  <compiler meshdir="noeira/envs/robots/assets/so_arm101"/>\n')
        + '  <asset><mesh name="jaw" file="moving_jaw_so101_v1.stl"/></asset>\n'
        + '  <option integrator="discrete" timestep="2e-3"/>\n  <worldbody>\n'
        + '    <geom type="mesh" mesh="jaw" pos="0 0 0.03"/>\n' + D0_TOWEL + '  </worldbody>\n</mujoco>\n'
    )
    var flat = expand_mjcf(scene, String("."))
    var fmd = parse_xml_full(flat, String("."))
    var dims = dims_from_flat(fmd, max_contacts=1024, nmesh_verts=20000)
    var m = Model[DT, DynDims](dims)
    build_model_runtime[DT](fmd, dims, m)
    var d = Data[DT, DynDims, 1](dims)
    var integ = EulerIntegrator[
        DT, DynDims, ConeType.ELLIPTIC, 1, "newton", MAX_CONDIM=3, NOSLIP_ITER=0,
        CRBA_TREEWALK=True, FLEX=FlexWorld[DT], DISCRETE=True,
    ](dims)
    var specs = flexcomps_of_mjcf(scene, String("."))
    add_flexes[DT, DynDims](integ.flex, specs, fmd, m, dims)
    var raised = False
    var why = String("")
    try:
        integ.flex.apply_passive[DynDims, 1](d)
        integ.step["cpu"](d, m)
    except e:
        raised = True
        why = String(e)
    print("  a mesh in the towel ->", why)
    assert_true(raised and "mesh" in why, "a mesh reaching a triangle was not refused by name")


def test_a_mesh_box_is_mujocos_geom_aabb() raises:
    # The midphase reads a mesh geom's box (`_build_geom_cache`, built on
    # the first step: the centre and half sizes of its hull's vertices, in
    # its frame). MuJoCo's `geom_aabb` is that box. The jaw is placed away
    # from the towel, so the step runs; its box must be MuJoCo's to float32
    # (`mesh_vert` is float32 in MuJoCo).
    var scene = (
        String('<mujoco>\n  <compiler meshdir="noeira/envs/robots/assets/so_arm101"/>\n')
        + '  <asset><mesh name="jaw" file="moving_jaw_so101_v1.stl"/></asset>\n'
        + '  <option integrator="discrete" timestep="2e-3"/>\n  <worldbody>\n'
        + '    <geom type="mesh" mesh="jaw" pos="0.5 0.5 0.3"/>\n' + D0_TOWEL + '  </worldbody>\n</mujoco>\n'
    )
    var mujoco = Python.import_module("mujoco")
    var mm = mujoco.MjModel.from_xml_string(scene)
    var flat = expand_mjcf(scene, String("."))
    var fmd = parse_xml_full(flat, String("."))
    var dims = dims_from_flat(fmd, max_contacts=1024, nmesh_verts=20000)
    var m = Model[DT, DynDims](dims)
    build_model_runtime[DT](fmd, dims, m)
    var d = Data[DT, DynDims, 1](dims)
    var integ = EulerIntegrator[
        DT, DynDims, ConeType.ELLIPTIC, 1, "newton", MAX_CONDIM=3, NOSLIP_ITER=0,
        CRBA_TREEWALK=True, FLEX=FlexWorld[DT], DISCRETE=True,
    ](dims)
    var specs = flexcomps_of_mjcf(scene, String("."))
    add_flexes[DT, DynDims](integ.flex, specs, fmd, m, dims)
    integ.flex.apply_passive[DynDims, 1](d)
    integ.step["cpu"](d, m)
    assert_true(integ.flex.geom_cache_ready, "the step did not build the geom cache")
    var ng = Int(py=mm.ngeom)
    var meshes = 0
    var worst = 0.0
    for g in range(ng):
        if Int(py=mm.geom_type[g]) != Int(py=mujoco.mjtGeom.mjGEOM_MESH):
            continue
        meshes += 1
        assert_true(integ.flex.mesh_box_ok[g], "a mesh geom without its cached box")
        var ab = mm.geom_aabb[g].tolist()
        for k in range(6):
            var e = abs(Float64(integ.flex.mesh_box[6 * g + k]) - Float64(py=ab[k]))
            worst = e if e > worst else worst
    print("  mesh geoms", meshes, "| worst |box - geom_aabb|", worst)
    assert_true(meshes == 1, "the scene's mesh geom was not found")
    assert_true(worst <= 1e-8, "a mesh geom's box is not MuJoCo's geom_aabb")


def test_what_is_not_compiled_is_refused() raises:
    print("--- a towel from MJCF: the refusals ---")
    var el = String('<elasticity young="1e6" poisson="0.3" thickness="3e-4" elastic2d="both"/><contact selfcollide="none"/></flexcomp>\n')
    _refused("a third count", String('<flexcomp name="a" type="grid" count="6 6 2" spacing=".05 .05 .05" dim="2">') + el)
    _refused("no thickness", String('<flexcomp name="a" type="grid" count="6 6 1" spacing=".05 .05 .05" dim="2"><elasticity young="1e6" elastic2d="both"/><contact selfcollide="none"/></flexcomp>\n'))
    _refused("every vertex pinned", String('<flexcomp name="a" type="grid" count="6 6 1" spacing=".05 .05 .05" dim="2"><pin range="0 35"/>') + el)
    _refused("a pin out of the grid", String('<flexcomp name="a" type="grid" count="6 6 1" spacing=".05 .05 .05" dim="2"><pin grid="6 0"/>') + el)
    # a 2D grid is rotated by quat, euler, axisangle (`test_flex_shell_compile_vs_mujoco`)
    # an <edge> that says only equality="false" compiles to nothing (D0's scene has one)
    _refused("an edge equality", String('<flexcomp name="a" type="grid" count="6 6 1" spacing=".05 .05 .05" dim="2"><edge equality="true"/>') + el)
    _refused("an edge stiffness", String('<flexcomp name="a" type="grid" count="6 6 1" spacing=".05 .05 .05" dim="2"><edge stiffness="10"/>') + el)
    _refused("oriented by xyaxes", String('<flexcomp name="a" type="grid" count="6 6 1" spacing=".05 .05 .05" dim="2" xyaxes="0 1 0 -1 0 0">') + el)
    _refused("radial dofs", String('<flexcomp name="a" type="grid" count="6 6 1" spacing=".05 .05 .05" dim="2" dof="radial">') + el)
    _refused("a square", String('<flexcomp name="a" type="square" count="6 6 1" spacing=".05 .05 .05" dim="2">') + el)
    _refused("a rod (dim 1)", String('<flexcomp name="a" type="grid" count="6 1 1" spacing=".05 .05 .05" dim="1">') + el)
    # self-collision is built for "auto", "sap", "narrow" (`test_flex_shell_self_vs_mujoco`), not by a tree walk
    _refused("self-colliding by a tree walk", String('<flexcomp name="a" type="grid" count="6 6 1" spacing=".05 .05 .05" dim="2"><elasticity young="1e6" thickness="3e-4" elastic2d="both"/><contact selfcollide="bvh"/></flexcomp>\n'))
    _refused("an unknown self-collision", String('<flexcomp name="a" type="grid" count="6 6 1" spacing=".05 .05 .05" dim="2"><elasticity young="1e6" thickness="3e-4" elastic2d="both"/><contact selfcollide="all"/></flexcomp>\n'))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
