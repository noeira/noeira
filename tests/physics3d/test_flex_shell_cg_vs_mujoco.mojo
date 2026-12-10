"""MuJoCo's CG under `discrete` on a 2D flex (a towel), against MuJoCo 4.0.1.

WHAT IS HELD

`EulerIntegrator[SOLVER="cg", DISCRETE=True, FLEX=FlexWorld]` runs MuJoCo's
CG (`mj_solPrimal`, `flg_Newton = 0`) in the metric `Mtilde = M + (h^2 + h
damping) K`, preconditioned as MuJoCo does it (`solver/cg_metric.mojo`,
`effBlockApply` with `mj_effPrecFold`'s folded blocks): on each vertex's
three dofs a Jacobi diagonal, `M + K` plus `D J^2` of every constraint row,
when the shell has a membrane; the exact `(M + K_bend)^-1` when it bends
only. The zero-iteration certificate needs the gradient under tolerance as
well as the gap in the metric.

Each step starts from MuJoCo's own state (`qpos`, `qvel`,
`qacc_warmstart`), so the comparison is of ONE solve; at MuJoCo's default
tolerance (1e-8):

  * the number of CG iterations, equal on every step but those where MuJoCo
    itself changes its count when its velocities move by 1e-15, up or down
    (two more runs decide);
  * the velocities after the step; on the steps MuJoCo flips, within twice
    its own spread.

Scenes: a towel landing on a tilted plane (contacts on the vertices), both
cones; on a box (contacts on the triangles); a membrane alone; bending
alone; a towel at rest (the certificate); a towel beside a free box (dofs
the preconditioner does not cover). Islands are off (no island solver here).

Measured: the towels alone, every count equal and MuJoCo never flips; the
velocities at round-off where both sides' preconditioner and smooth start
are exact (membrane alone, bending alone: 4e-14), 1e-12 with both (MuJoCo's
`qacc_smooth` is its PCG at 1e-8, see `LOOSE`). The free box makes MuJoCo's
CG sensitive: 1e-15 on its velocities moves it by 7.8e-6 (its CG ends 3.4e-4
from its Newton), and that scene is held to MuJoCo's own spread.

NON-VACUITY. MuJoCo's CG must differ from its Newton on these steps, take
several iterations a step, and have contacts; MuJoCo's own count of covered
vertices (`nefmdof`) must be what this side assumes (every vertex with a
membrane, none with bending alone).

Run with:
    pixi run mojo run -I . tests/physics3d/test_flex_shell_cg_vs_mujoco.mojo
"""

from std.math import abs, max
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
from noeira.physics3d.gpu.constants import META_IDX_SOLVER_ACC_ITER

comptime DT = DType.float64
comptime S = Scalar[DT]

comptime PY = String("""
import numpy as np
def verts_of(m):
    nv = int(m.flex_vertnum[0])
    return [int(b) for b in m.flex_vertbodyid[:nv]]
def geom_xml(m, g, ind):
    p = m.geom_pos[g]; q = m.geom_quat[g]; f = m.geom_friction[g]; sr = m.geom_solref[g]; si = m.geom_solimp[g]
    z = m.geom_size[g]
    assert m.geom_type[g] in (0, 2, 3, 6)
    shape = {0: 'type="plane" size="3 3 .1"', 2: 'type="sphere" size="%r"' % float(z[0]),
             3: 'type="capsule" size="%r %r"' % (float(z[0]), float(z[1])),
             6: 'type="box" size="%r %r %r"' % (float(z[0]), float(z[1]), float(z[2]))}[int(m.geom_type[g])]
    return (ind + '<geom ' + shape + ' pos="%r %r %r" quat="%r %r %r %r" friction="%r %r %r" margin="%r" gap="%r"'
            ' condim="%d" priority="%d" contype="%d" conaffinity="%d" solref="%r %r" solimp="%r %r %r %r %r"/>\\\\n') % (
        float(p[0]), float(p[1]), float(p[2]), float(q[0]), float(q[1]), float(q[2]), float(q[3]),
        float(f[0]), float(f[1]), float(f[2]), float(m.geom_margin[g]), float(m.geom_gap[g]),
        int(m.geom_condim[g]), int(m.geom_priority[g]), int(m.geom_contype[g]), int(m.geom_conaffinity[g]),
        float(sr[0]), float(sr[1]), float(si[0]), float(si[1]), float(si[2]), float(si[3]), float(si[4]))
def plain_xml(m, cone):
    vb = set(verts_of(m))
    o = m.opt
    s = ('<mujoco>\\\\n  <option timestep="%r" integrator="Euler" cone="%s" impratio="%r" gravity="%r %r %r"'
         ' tolerance="%r" iterations="%d"/>\\\\n  <worldbody>\\\\n') % (
        float(o.timestep), cone, float(o.impratio), float(o.gravity[0]), float(o.gravity[1]), float(o.gravity[2]),
        float(o.tolerance), int(o.iterations))
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == 0:
            s += geom_xml(m, g, '    ')
    for b in range(1, m.nbody):
        p = m.body_pos[b]; i = m.body_inertia[b]
        if b in vb:
            s += '    <body pos="%r %r %r">\\\\n      <inertial pos="0 0 0" mass="%r" diaginertia="%r %r %r"/>\\\\n' % (
                float(p[0]), float(p[1]), float(p[2]), float(m.body_mass[b]), float(i[0]), float(i[1]), float(i[2]))
            s += ('      <joint type="slide" axis="1 0 0"/>\\\\n      <joint type="slide" axis="0 1 0"/>\\\\n'
                  '      <joint type="slide" axis="0 0 1"/>\\\\n    </body>\\\\n')
        else:
            q = m.body_quat[b]; ip = m.body_ipos[b]; iq = m.body_iquat[b]
            s += ('    <body pos="%r %r %r" quat="%r %r %r %r">\\\\n      <freejoint/>\\\\n'
                  '      <inertial pos="%r %r %r" quat="%r %r %r %r" mass="%r" diaginertia="%r %r %r"/>\\\\n') % (
                float(p[0]), float(p[1]), float(p[2]), float(q[0]), float(q[1]), float(q[2]), float(q[3]),
                float(ip[0]), float(ip[1]), float(ip[2]), float(iq[0]), float(iq[1]), float(iq[2]), float(iq[3]),
                float(m.body_mass[b]), float(i[0]), float(i[1]), float(i[2]))
            for g in range(m.ngeom):
                if m.geom_bodyid[g] == b:
                    s += geom_xml(m, g, '      ')
            s += '    </body>\\\\n'
    return s + '  </worldbody>\\\\n</mujoco>\\\\n'
def assumptions(m):
    vb = np.array(verts_of(m)); n = len(vb)
    other = [b for b in range(1, m.nbody) if b not in set(vb.tolist())]
    vj = np.concatenate([np.arange(m.body_jntadr[b], m.body_jntadr[b] + 3) for b in vb])
    vd = np.concatenate([np.arange(m.body_dofadr[b], m.body_dofadr[b] + 3) for b in vb])
    return bool(m.nflex == 1 and m.flex_dim[0] == 2 and m.flex_interp[0] == 0
                and np.all(m.body_parentid[1:] == 0) and np.all(np.diff(vb) == 1)
                and all(m.body_jntnum[b] == 3 for b in vb)
                and np.all(m.jnt_type[vj] == 2) and np.allclose(m.jnt_axis[vj].reshape(-1, 3, 3), np.eye(3))
                and np.all(m.body_quat[vb] == np.array([1.0, 0, 0, 0])) and np.all(m.body_ipos[vb] == 0)
                and np.all(m.qpos0[m.jnt_qposadr[vj]] == 0)
                and all(m.body_jntnum[b] == 1 and m.jnt_type[m.body_jntadr[b]] == 0 for b in other)
                and np.all(m.dof_damping == 0) and np.all(m.jnt_stiffness == 0) and np.all(m.dof_armature == 0)
                and np.all(np.diff(vd) > 0))
def vert_adr(m):
    vb = verts_of(m)
    return [int(m.jnt_qposadr[m.body_jntadr[b]]) for b in vb], [int(m.body_dofadr[b]) for b in vb]
""")

# One step's velocities. Where the preconditioner and the smooth start are
# exact on both sides (a membrane alone, bending alone), round-off: measured
# 2.8e-14 and 3.7e-15. With membrane AND bending MuJoCo's `qacc_smooth` is
# its PCG stopped at a relative residual of 1e-8 (`mj_effSolve`, the
# step's sparse factor `effChol` as its preconditioner): measured 2e-8 to
# 6e-8 relative off the exact solve this engine takes (`smooth_gap.py` in
# the D4 notes), and the one-step velocities 4.5e-10 (elliptic) and 1.0e-10
# (pyramidal) off, with every iteration count equal.
comptime TIGHT: Float64 = 1e-12
comptime LOOSE: Float64 = 1e-9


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


def _scene(
    solver: String, cone: String, n: Int, elastic2d: String, geoms: String, z: String, contact: String,
) -> String:
    var sp = 0.14 / Float64(n - 1)
    return (
        String('<mujoco>\n  <option solver="') + solver + '" timestep="2e-3" integrator="discrete" cone="' + cone
        + '" tolerance="1e-8" iterations="100"><flag island="disable"/></option>\n  <size memory="50M"/>\n'
        + '  <worldbody>\n    ' + geoms + '\n    <flexcomp type="grid" count="' + String(n) + " " + String(n)
        + ' 1" spacing="' + String(sp) + " " + String(sp) + " " + String(sp) + '" pos="0 0 ' + z
        + '" dim="2" radius=".002" mass="0.0075" name="towel"><elasticity young="1e6" poisson="0.3"'
        + ' thickness="3e-4" damping="1e-2" elastic2d="' + elastic2d
        + '"/><contact selfcollide="none" ' + contact + '/></flexcomp>\n  </worldbody>\n</mujoco>\n'
    )


comptime PLANE = String('<geom type="plane" size="3 3 .1" pos="0 0 0" euler="6 -9 0" friction="0.7 0.01 0.001"/>')
comptime FLAT = String('<geom type="plane" size="3 3 .1" pos="0 0 0" friction="0.7 0.01 0.001"/>')
comptime BOX = String('<geom type="box" size=".04 .03 .02" pos="0.01 0.005 0.03" euler="5 10 20" friction="0.9 0.01 0.001"/>')
# a free box resting on the plane beside the towel, which it does not touch
# (a moving geom against a shell is not built): six dofs the preconditioner
# does not cover, solved by the backbone. ⚠ RESTING, NOT DROPPED: a box
# landing on a corner beside the towel runs MuJoCo's CG to its 100-iteration
# cap on every step, unconverged, and there MuJoCo moves by 1.1e-5 when its
# velocities move by 1e-15 (`free_box_trace.txt` in the D4 notes: up to the
# landing both sides agree to 1e-14, iteration for iteration)
comptime BESIDE = String(
    '<geom type="plane" size="3 3 .1" pos="0 0 0" friction="0.7 0.01 0.001" contype="3" conaffinity="3"/>'
    + '<body pos="0.16 0.02 0.01"><freejoint/>'
    + '<geom type="box" size=".02 .015 .01" contype="2" conaffinity="2"/></body>'
)


def _case[CONE: Int](
    label: String, n: Int, elastic2d: String, steps: Int, geoms: String, z: String,
    bound: Float64, covered: Bool = True, moving: Bool = True, contact: String = "",
    at_rest: Bool = False,
) raises:
    var mujoco = Python.import_module("mujoco")
    var np = Python.import_module("numpy")
    var ns = Python.dict()
    _ = Python.evaluate("exec")(PY, ns)
    var cone = String("elliptic") if CONE == ConeType.ELLIPTIC else String("pyramidal")
    var mm = mujoco.MjModel.from_xml_string(_scene("CG", cone, n, elastic2d, geoms, z, contact))
    var md = mujoco.MjData(mm)
    var mn = mujoco.MjModel.from_xml_string(_scene("Newton", cone, n, elastic2d, geoms, z, contact))
    var dn = mujoco.MjData(mn)
    var dp = mujoco.MjData(mm)
    var dm = mujoco.MjData(mm)
    assert_true(Bool(py=ns["assumptions"](mm)), "MuJoCo's compiled towel is not what this fixture assumes")
    var nvert = Int(py=mm.flex_vertnum[0])
    var nq = Int(py=mm.nq)
    var nv = Int(py=mm.nv)

    var xml = String(py=ns["plain_xml"](mm, cone))
    var fmd = parse_xml_full(xml, String("."))
    var dims = dims_from_flat(fmd, max_contacts=1024, nmesh_verts=8)
    assert_true(dims.get_nv() == nv and dims.get_nq() == nq, "the plain model does not have MuJoCo's nq and nv")
    var m = Model[DT, DynDims](dims)
    build_model_runtime[DT](fmd, dims, m)
    _ = spec_fields_runtime[DT](fmd, dims, m)
    var d = Data[DT, DynDims, 1](dims)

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
    var adr = ns["vert_adr"](mm)
    var qadr = List[Int]()
    var dofadr = List[Int]()
    var vbody = List[Int]()
    var vb = ns["verts_of"](mm)
    for i in range(nvert):
        qadr.append(Int(py=adr[0][i]))
        dofadr.append(Int(py=adr[1][i]))
        vbody.append(Int(py=vb[i]))
    var vert0 = List[S]()
    var bp = _floats(mm.body_pos)
    for i in range(nvert):
        for r in range(3):
            vert0.append(bp[3 * vbody[i] + r])
    var integ = EulerIntegrator[
        DT, DynDims, CONE, 1, "cg", MAX_CONDIM=3, NOSLIP_ITER=0,
        CRBA_TREEWALK=True, FLEX=FlexWorld[DT], DISCRETE=True,
    ](dims)
    var sb = ShellBody[DT](shell^, vert0^, qadr.copy(), dofadr.copy(), S(Float64(py=mm.opt.timestep)))
    sb.set_contact(
        vbody^, S(Float64(py=mm.flex_radius[0])), S(Float64(py=mm.flex_margin[0])),
        S(Float64(py=mm.flex_gap[0])), Int(py=mm.flex_condim[0]), Int(py=mm.flex_priority[0]),
        Int(py=mm.flex_contype[0]), Int(py=mm.flex_conaffinity[0]), _floats(mm.flex_friction),
        _floats(mm.flex_solref), _floats(mm.flex_solimp),
    )
    integ.flex.add_shell(sb^)

    # deformed and moving, as the Newton gate's towels (the vertices only)
    if moving:
        var rng = np.random.default_rng(7)
        for i in range(nvert):
            for r in range(3):
                md.qpos[qadr[i] + r] = Float64(py=rng.standard_normal()) * 0.002
                md.qvel[dofadr[i] + r] = Float64(py=rng.standard_normal()) * 0.05

    var worst = 0.0
    var worst_step = -1
    var flip_excess = 0.0
    var self_spread = 0.0
    var it_mismatch = 0
    var it_noise = 0
    var mj_flips = 0
    var first_it = -1
    var it_total = 0
    var certified = 0
    var cg_vs_newton = 0.0
    var touching = 0
    var most_con = 0
    var covered_mj = -1
    for s in range(steps):
        var q = md.qpos.flatten().tolist()
        var v = md.qvel.flatten().tolist()
        var w = md.qacc_warmstart.flatten().tolist()
        for i in range(nq):
            d.qpos.data[i] = S(Float64(py=q[i]))
        for i in range(nv):
            d.qvel.data[i] = S(Float64(py=v[i]))
            d.qacc_warmstart.data[i] = S(Float64(py=w[i]))
            d.qfrc.data[i] = S(0)
        dn.qpos[:] = md.qpos
        dn.qvel[:] = md.qvel
        dn.qacc_warmstart[:] = md.qacc_warmstart
        dp.qpos[:] = md.qpos
        dp.qvel[:] = md.qvel * (1.0 + 1e-15)
        dp.qacc_warmstart[:] = md.qacc_warmstart
        dm.qpos[:] = md.qpos
        dm.qvel[:] = md.qvel * (1.0 - 1e-15)
        dm.qacc_warmstart[:] = md.qacc_warmstart
        mujoco.mj_step(mm, dp)
        mujoco.mj_step(mm, dm)
        var it_pert = Int(py=dp.solver_niter[0])
        var it_minus = Int(py=dm.solver_niter[0])
        integ.flex.apply_passive[DynDims, 1](d)
        var it0 = Int(Float64(d.meta.data[META_IDX_SOLVER_ACC_ITER]))
        integ.step["cpu"](d, m)
        var it_ours = Int(Float64(d.meta.data[META_IDX_SOLVER_ACC_ITER])) - it0
        mujoco.mj_step(mm, md)
        mujoco.mj_step(mn, dn)
        var it_mj = Int(py=md.solver_niter[0])
        var ncon = Int(py=md.ncon)
        if ncon > 0:
            touching += 1
            it_total += it_mj
            if it_mj == 0:
                certified += 1
        if ncon > most_con:
            most_con = ncon
        if covered_mj < 0:
            covered_mj = Int(py=md.nefmdof)
        # MuJoCo's count is round-off on this step if either perturbed run
        # (velocities 1e-15 up, or down) ends on another
        var flips = it_pert != it_mj or it_minus != it_mj
        if flips:
            mj_flips += 1
        if it_ours != it_mj:
            if flips:
                it_noise += 1
            else:
                it_mismatch += 1
                if first_it < 0:
                    first_it = s
                    print("    step", s, "iterations ours", it_ours, "MuJoCo", it_mj, "(MuJoCo perturbed", it_pert,
                          ") contacts", ncon)
        var gap_s = Float64(py=np.maximum(np.abs(md.qvel - dp.qvel), np.abs(md.qvel - dm.qvel)).max())
        if gap_s > self_spread:
            self_spread = gap_s
        var gap_n = Float64(py=np.abs(md.qvel - dn.qvel).max())
        if gap_n > cg_vs_newton:
            cg_vs_newton = gap_n
        var v2 = md.qvel.flatten().tolist()
        var e_s = 0.0
        for i in range(nv):
            var e = abs(Float64(d.qvel.data[i]) - Float64(py=v2[i]))
            if e > e_s:
                e_s = e
        if flips:
            # MuJoCo itself ends elsewhere from 1e-15 off: held to its spread
            if e_s - 2.0 * gap_s > flip_excess:
                flip_excess = e_s - 2.0 * gap_s
        elif e_s > worst:
            worst = e_s
            worst_step = s
    var it_avg = Float64(it_total) / Float64(max(touching, 1))
    print(" ", label, cone, "| steps", steps, "| one-step worst |d qvel|", worst, "at step", worst_step,
          "| steps with other iteration counts", it_mismatch, "(+", it_noise, "where MuJoCo flips by itself, of",
          mj_flips, ") | past twice MuJoCo's own spread on those", flip_excess)
    print("    CG iterations a touching step", it_avg, "| steps touching", touching, "| contacts up to", most_con,
          "| certified", certified, "| MuJoCo CG vs its Newton", cg_vs_newton, "| MuJoCo against itself",
          self_spread, "| MuJoCo's covered vertices", covered_mj)
    if covered:
        assert_true(covered_mj == nvert, "MuJoCo does not cover every vertex: not the preconditioner assumed")
    else:
        assert_true(covered_mj == 0, "MuJoCo covers vertices of a bending-only shell: not the preconditioner assumed")
    assert_true(it_mismatch == 0, "not MuJoCo's number of CG iterations on a step where MuJoCo's own is not round-off")
    assert_true(worst <= bound, "the velocities after a step are not MuJoCo's")
    assert_true(flip_excess <= bound, "past MuJoCo's own spread on a step where its iteration count is round-off")
    assert_true(touching > steps // 2, "the towel hardly touched anything")
    if at_rest:
        # the certificate in the metric: the gap AND the gradient
        assert_true(certified > steps // 10, "hardly any solve ended on the certificate")
    else:
        assert_true(cg_vs_newton > 1e-7, "MuJoCo's CG and Newton agree here: CG is not exercised")
        assert_true(it_avg > 2.0, "CG hardly iterates here")


def test_landing_on_a_plane_elliptic() raises:
    print("--- MuJoCo's CG under discrete: a towel landing ---")
    _case[ConeType.ELLIPTIC]("9x9 both onto a tilted plane", 9, "both", 300, PLANE, "0.01", LOOSE)


def test_landing_on_a_plane_pyramidal() raises:
    _case[ConeType.PYRAMIDAL]("9x9 both onto a tilted plane", 9, "both", 300, PLANE, "0.01", LOOSE)


def test_onto_a_box() raises:
    _case[ConeType.ELLIPTIC]("9x9 both onto a box", 9, "both", 300, PLANE + BOX, "0.06", LOOSE)


def test_membrane_alone() raises:
    _case[ConeType.ELLIPTIC]("7x7 stretch onto a plane", 7, "stretch", 300, PLANE, "0.01", TIGHT)
    _case[ConeType.PYRAMIDAL]("7x7 stretch onto a plane", 7, "stretch", 300, PLANE, "0.01", TIGHT)


def test_bending_alone() raises:
    """No CSR, nothing covered: MuJoCo solves `M + K_bend` exactly on the
    vertices (`efm0_L`), the sparse metric's own factor here."""
    _case[ConeType.ELLIPTIC]("7x7 bend onto a plane", 7, "bend", 300, PLANE, "0.01", TIGHT, covered=False)


def test_a_free_body_beside() raises:
    """Six dofs the preconditioner does not cover: MuJoCo's backbone (`qH`,
    `M` here) on them, the covered dofs of the right-hand side zeroed."""
    # MuJoCo against itself, velocities 1e-15 off: 1.1e-5 here; measured
    # 1.6e-6, every iteration count equal but on the steps MuJoCo flips
    _case[ConeType.ELLIPTIC](
        "7x7 stretch and a free box", 7, "stretch", 300, BESIDE, "0.01", 2e-5,
        contact='contype="1" conaffinity="1"',
    )


def test_at_rest() raises:
    """A flat towel lying still on a flat plane: solves that start inside
    the tolerance end on the certificate, which in the metric needs the
    gradient under tolerance as well as the gap."""
    # Elliptic only: under the pyramidal cone MuJoCo ends this scene on the
    # improvement test, not the certificate (measured: 1 solve of 300, ours
    # the same), so it cannot hold the certificate; the pyramidal landing
    # does (a certificate on the gap alone fails it).
    _case[ConeType.ELLIPTIC]("7x7 stretch at rest", 7, "stretch", 300, FLAT, "0.002", TIGHT, moving=False, at_rest=True)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
