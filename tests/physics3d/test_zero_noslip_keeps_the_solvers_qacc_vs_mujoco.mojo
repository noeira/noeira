"""With `noslip_iterations = 0` the step's acceleration is the SOLVER's.

    pixi run mojo run -I . tests/physics3d/test_zero_noslip_keeps_the_solvers_qacc_vs_mujoco.mojo

`mj_fwdConstraint` calls `mj_solNoSlip` only when the model asks for sweeps
(`if (m->opt.noslip_iterations > 0)`). The routine ends by REBUILDING the
acceleration from the constraint forces, `qacc = qacc_smooth + M^-1 J' f`
(`dualFinish`), which is the right thing after a sweep has moved the forces
and a different number from the solver's own `qacc` whenever the solver
stopped inside its tolerance rather than at the solution.

An integrator built with the pass ENABLED (`NOSLIP_ITER > 0`: the studio's,
which are built before the model is known) called the pyramidal routine with
the model's count, 0 included, and so replaced the solver's acceleration by
the rebuilt one on every step of every model. The two differ by `M^-1` of
the solver's remaining gradient, and on a body with a small rotational
inertia that difference feeds back: the Newton, warm-started from the last
step's acceleration, takes one step in the metric of `M` alone when the
contact rows are inactive at the warm start, leaves the sideways and rolling
components where the warm start had them, and the rebuilt acceleration
turns their residual into a force.

Measured before the fix (30 Nov 2026), against a MuJoCo 4.0.1 that is itself
converged (its answer moves by 2e-17 with `tolerance = 0` and 1000
iterations):

    a ball dropped straight on a plane, h = 0.01     1.6e-16
    the same, h = 0.004                              8.1e-08, drifting sideways:
        the rolling velocity error is multiplied by about -35 a step from
        round-off (1.6e-15, 6.2e-14, 2.1e-12, 7.4e-11, 2.6e-09)
    the same, h = 0.002                              7.7e-07
    a cube flat, h = 0.004                           4.3e-07
    a cube flat, h = 0.01, friction 0.1              3.0e-09

and to 1e-16 with the warm start disabled, or with `condim="1"`: neither
the rows nor the Newton were wrong.

Every scene is symmetric on purpose. A body dropped straight down has no
sideways force, so anything sideways is the defect and nothing else; a
tilted cube, which lands on one corner, never showed it.
"""

from std.math import abs
from std.python import Python, PythonObject
from std.testing import assert_true, TestSuite

from noeira.physics3d.fields import Model, Data, DynDims
from noeira.physics3d.parser.full_parser import parse_xml_full
from noeira.physics3d.parser.runtime_load import (
    dims_from_flat,
    build_model_runtime,
    spec_fields_runtime,
)
from noeira.physics3d.studio.stepping import (
    StudioIntegPyr,
    StudioIntegEll,
    StudioImpFastPyr,
)

comptime DT = DType.float64
comptime TOL = 1e-12
comptime KIND_EULER_PYR = 0
comptime KIND_EULER_ELL = 1
comptime KIND_IMPFAST_PYR = 2


def _xml(h: String, opt: String, shape: String, attr: String) -> String:
    return (
        String("<mujoco><option timestep=\"") + h + String("\" gravity=\"0 0 -9.81\" ") + opt
        + String("/><worldbody><geom type=\"plane\" size=\"2 2 0.1\" ") + attr
        + String("/><body pos=\"0 0 0.06\"><freejoint/><geom ") + shape
        + String(" mass=\"0.5\" ") + attr + String("/></body></worldbody></mujoco>")
    )


def _drop(label: String, xml: String, steps: Int, kind: Int) raises:
    """Worst `|qpos - MuJoCo's|` over `steps`, and the largest sideways
    position either engine reaches (MuJoCo's must be round-off, or the scene
    is not symmetric and tests something else)."""
    var fmd = parse_xml_full(xml, String("."))
    var dims = dims_from_flat(fmd, max_contacts=64, nmesh_verts=64)
    var m = Model[DT, DynDims](dims)
    build_model_runtime[DT](fmd, dims, m)
    var sf = spec_fields_runtime[DT](fmd, dims, m)
    var d = Data[DT, DynDims, 1](dims)
    for i in range(dims.get_nq()):
        d.qpos.data[i] = sf.qpos0.data[i]
    d.qvel.data[2] = Scalar[DT](-0.5)
    var mujoco = Python.import_module("mujoco")
    var mm = mujoco.MjModel.from_xml_string(xml)
    var md = mujoco.MjData(mm)
    md.qvel[2] = -0.5
    var ours = List[Float64]()
    if kind == KIND_EULER_ELL:
        var integ = StudioIntegEll(dims)
        for _ in range(steps):
            integ.step["cpu"](d, m)
            for i in range(7):
                ours.append(Float64(d.qpos.data[i]))
    elif kind == KIND_IMPFAST_PYR:
        var integ = StudioImpFastPyr(dims)
        for _ in range(steps):
            integ.step["cpu"](d, m)
            for i in range(7):
                ours.append(Float64(d.qpos.data[i]))
    else:
        var integ = StudioIntegPyr(dims)
        for _ in range(steps):
            integ.step["cpu"](d, m)
            for i in range(7):
                ours.append(Float64(d.qpos.data[i]))
    var worst = 0.0
    var side_o = 0.0
    var side_m = 0.0
    var touched = False
    for s in range(steps):
        mujoco.mj_step(mm, md)
        if Int(py=md.ncon) > 0:
            touched = True
        for i in range(7):
            worst = max(worst, abs(ours[s * 7 + i] - Float64(py=md.qpos[i])))
        side_o = max(side_o, max(abs(ours[s * 7]), abs(ours[s * 7 + 1])))
        side_m = max(side_m, max(abs(Float64(py=md.qpos[0])), abs(Float64(py=md.qpos[1]))))
    print("===", label, ": worst |d qpos|", worst, " sideways ours", side_o, " MuJoCo", side_m)
    assert_true(touched, label + ": the body never touched the plane; the scene tests nothing")
    assert_true(side_m <= 1e-13, label + ": MuJoCo's own body moves sideways; the scene is not symmetric")
    assert_true(worst <= TOL, label + ": worst |d qpos| " + String(worst))
    assert_true(side_o <= 1e-13, label + ": the body drifts sideways by " + String(side_o))


comptime BALL = String("type=\"sphere\" size=\"0.05\"")
comptime CUBE = String("type=\"box\" size=\"0.05 0.05 0.05\"")
comptime EULER = String("integrator=\"Euler\"")


def test_a_ball_dropped_straight_does_not_drift() raises:
    """The step that is exact by accident (h = 0.01, where `solref`'s time
    constant is `2 h`), then the ones that were not."""
    _drop(String("ball, h 0.01"), _xml(String("0.01"), EULER, BALL, String("")), 30, KIND_EULER_PYR)
    _drop(String("ball, h 0.004"), _xml(String("0.004"), EULER, BALL, String("")), 30, KIND_EULER_PYR)
    _drop(String("ball, h 0.002"), _xml(String("0.002"), EULER, BALL, String("")), 60, KIND_EULER_PYR)


def test_a_cube_dropped_flat_stays_flat() raises:
    _drop(String("cube, h 0.004"), _xml(String("0.004"), EULER, CUBE, String("")), 30, KIND_EULER_PYR)
    _drop(String("cube, h 0.002"), _xml(String("0.002"), EULER, CUBE, String("")), 60, KIND_EULER_PYR)
    _drop(String("cube, h 0.01, friction 0.1"), _xml(String("0.01"), EULER, CUBE, String("friction=\"0.1\"")), 30, KIND_EULER_PYR)
    _drop(String("cube, h 0.01, friction 0.001"), _xml(String("0.01"), EULER, CUBE, String("friction=\"0.001\"")), 30, KIND_EULER_PYR)


def test_friction_is_floored_at_mjminmu() raises:
    """`mj_assignFriction` raises every friction coefficient of a contact to
    `mjMINMU` = 1e-5. Here a coefficient of 0 was kept as 0 in the record and
    then replaced by 0.5 when the rows were built. On a flat cube the rows'
    regularisation is `2 mu^2 R`, so the wrong coefficient shows in the
    HEIGHT of a body that only goes up and down: 1.9e-5 after thirty steps,
    measured before the fix. Written out as `1e-5` the same cube was 8e-2
    off and tumbling, through the acceleration rebuilt from the forces (the
    header): the pyramid rows' `D` is 7.5e11 there."""
    _drop(String("cube, h 0.01, friction 0"), _xml(String("0.01"), EULER, CUBE, String("friction=\"0\"")), 30, KIND_EULER_PYR)
    _drop(String("cube, h 0.01, friction 1e-5"), _xml(String("0.01"), EULER, CUBE, String("friction=\"0.00001\"")), 30, KIND_EULER_PYR)
    _drop(String("cube, h 0.004, friction 0"), _xml(String("0.004"), EULER, CUBE, String("friction=\"0\"")), 30, KIND_EULER_PYR)
    _drop(String("cube, h 0.004, friction 0, elliptic"), _xml(String("0.004"), EULER + String(" cone=\"elliptic\""), CUBE, String("friction=\"0\"")), 30, KIND_EULER_ELL)


def test_under_implicitfast() raises:
    """The implicit integrators call the same solve.

    ONE ball at h = 0.004, and neither the flat cube nor a smaller step:
    MuJoCo's implicit integrators (and its
    Euler when a dof is damped) integrate from the constraint FORCES,
    `(M - h dD)^-1 (qfrc_smooth + qfrc_constraint)`, which is the rebuilt
    acceleration this file is about, in the reference itself. On the flat
    cube at h = 0.004 MuJoCo's own body drifts sideways by 1.1e-7 under
    implicitfast, and its ball by 7e-9 at h = 0.002, and ours do not (the
    symmetry test of `_drop` refuses both scenes). Measured on a ball and a brick with a
    damped pendulum beside them (Euler) and under implicitfast, 100 steps at
    h = 0.002: ours is 6.9e-10 from MuJoCo's default run and 1e-15 from
    MuJoCo run to convergence (`tolerance = 0`, 1000 iterations), whose
    distance to its own default run is that same 6.9e-10. So this engine
    integrates the solver's acceleration everywhere, and where MuJoCo does
    not, the difference is MuJoCo's solver tolerance."""
    _drop(String("ball, h 0.004, implicitfast"), _xml(String("0.004"), String("integrator=\"implicitfast\""), BALL, String("")), 30, KIND_IMPFAST_PYR)


def test_the_elliptic_cone() raises:
    """The elliptic routine stopped rebuilding the acceleration long ago (at
    float32 the rebuild was its largest error); this holds it there."""
    _drop(String("ball, h 0.004, elliptic"), _xml(String("0.004"), EULER + String(" cone=\"elliptic\""), BALL, String("")), 30, KIND_EULER_ELL)
    _drop(String("cube, h 0.004, elliptic"), _xml(String("0.004"), EULER + String(" cone=\"elliptic\""), CUBE, String("")), 30, KIND_EULER_ELL)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
