"""A fixed tendon's spring with no `springlength`, this engine against
MuJoCo 4.0.1 on the same MJCF.

When `springlength` is absent MuJoCo compiles it as (-1, -1), and
`mj_setConst` (`setSpringLength`, engine_setconst.c:1643) sets both bounds
to the tendon's length AT `qpos_spring`, not at `qpos0`. For a hinge or a
slide, `qpos_spring` is the joint's `springref` (0 when it is not given),
whatever its `ref` says. The parser used to sum `coef * ref`, i.e. the
length at qpos0.

The model has four joints with every combination:
  * h1: ref 30 deg, springref 10 deg;
  * h2: ref -15 deg, no springref;
  * s1: a slide, ref 0.1, springref 0.04;
  * h3: ref 5 deg, springref 20 deg from a class default.
Three tendons have stiffness 3:
  * a = h1 - 2 h2;
  * b = 0.5 s1 + h3;
  * c = h1, with springlength 0.2 0.3 given (the band, untouched).

WHAT IS HELD:
  * the two bounds of every tendon spring, as the passive force reads them
    (`act_tendons`), equal MuJoCo's `tendon_lengthspring` within 1e-15;
  * the passive force (`apply_actions_fields`) equals MuJoCo's
    `qfrc_passive` within 1e-12, at qpos0 and at 20 random poses.
At qpos0 the force is not zero on tendons a and b. The length at qpos0 is
not the spring length there: a is 1.047 against 0.1745.

Run with:
    pixi run mojo run -I . tests/physics3d/test_tendon_springlength_default_vs_mujoco.mojo
"""

from std.math import abs
from std.python import Python
from std.testing import assert_true, TestSuite

from noeira.physics3d.fields import Model, Data, DynDims
from noeira.physics3d.parser.full_parser import parse_xml_full
from noeira.physics3d.parser.runtime_load import (
    dims_from_flat,
    build_model_runtime,
    spec_fields_runtime,
)
from noeira.physics3d.dynamics.actuation import apply_actions_fields
from noeira.physics3d.gpu.constants import (
    MODEL_ACT_TENDON_SIZE,
    ACTTEN_IDX_SPRING_LO,
    ACTTEN_IDX_SPRING_HI,
)

comptime DT = DType.float64
comptime S = Scalar[DT]

comptime XML = String(
    '<mujoco><default><default class="sr"><joint springref="20"/></default></default><worldbody>\n'
    '<body><joint name="h1" type="hinge" ref="30" springref="10"/><geom size=".1"/>\n'
    '<body pos="0 0 -.3"><joint name="h2" type="hinge" ref="-15"/><geom size=".1"/>\n'
    '<body pos="0 0 -.3"><joint name="s1" type="slide" ref="0.1" springref="0.04"/><geom size=".1"/>\n'
    '<body pos="0 0 -.3"><joint name="h3" class="sr" type="hinge" ref="5"/><geom size=".1"/>'
    '</body></body></body></body>\n'
    '</worldbody><tendon>\n'
    '<fixed name="a" stiffness="3"><joint joint="h1" coef="1"/><joint joint="h2" coef="-2"/></fixed>\n'
    '<fixed name="b" stiffness="3"><joint joint="s1" coef="0.5"/><joint joint="h3" coef="1"/></fixed>\n'
    '<fixed name="c" stiffness="3" springlength="0.2 0.3"><joint joint="h1" coef="1"/></fixed>\n'
    '</tendon></mujoco>\n'
)


def test_spring_bounds_and_passive_force() raises:
    var mujoco = Python.import_module("mujoco")
    var np = Python.import_module("numpy")
    var mm = mujoco.MjModel.from_xml_string(XML)
    var md = mujoco.MjData(mm)
    var nq = Int(py=mm.nq)
    var nv = Int(py=mm.nv)

    var fmd = parse_xml_full(XML, String("."))
    var dims = dims_from_flat(fmd)
    var m = Model[DT, DynDims](dims)
    build_model_runtime[DT](fmd, dims, m)
    var sf = spec_fields_runtime[DT](fmd, dims, m)
    var d = Data[DT, DynDims, 1](dims)

    # the bounds, as the passive force reads them
    var worst_b = 0.0
    var ls = mm.tendon_lengthspring.tolist()
    for t in range(Int(py=mm.ntendon)):
        var to = t * MODEL_ACT_TENDON_SIZE
        var lo = Float64(sf.act_tendons.data[to + ACTTEN_IDX_SPRING_LO])
        var hi = Float64(sf.act_tendons.data[to + ACTTEN_IDX_SPRING_HI])
        var elo = abs(lo - Float64(py=ls[t][0]))
        var ehi = abs(hi - Float64(py=ls[t][1]))
        print("  tendon", t, "ours", lo, hi, "MuJoCo", Float64(py=ls[t][0]), Float64(py=ls[t][1]))
        worst_b = elo if elo > worst_b else worst_b
        worst_b = ehi if ehi > worst_b else worst_b

    # the passive force at qpos0 and at random poses
    var rng = np.random.default_rng(0)
    var worst_f = 0.0
    var at_q0 = 0.0
    var ctrl = List[Float64]()
    var act = List[S]()
    for trial in range(21):
        var q = mm.qpos0.copy()
        if trial > 0:
            q = q + rng.uniform(-0.6, 0.6, nq)
        md.qpos[:] = q
        mujoco.mj_forward(mm, md)
        var ql = q.tolist()
        for i in range(nq):
            d.qpos.data[i] = S(Float64(py=ql[i]))
        for i in range(nv):
            d.qvel.data[i] = S(0)
            d.qfrc.data[i] = S(0)
        apply_actions_fields[DT](sf, d, ctrl, act, fmd.timestep)
        var fp = md.qfrc_passive.tolist()
        for i in range(nv):
            var e = abs(Float64(d.qfrc.data[i]) - Float64(py=fp[i]))
            worst_f = e if e > worst_f else worst_f
            if trial == 0:
                var a = abs(Float64(py=fp[i]))
                at_q0 = a if a > at_q0 else at_q0
    print("  worst bound", worst_b, "| worst passive force", worst_f, "| MuJoCo's largest force at qpos0", at_q0)
    assert_true(at_q0 > 0.1, "MuJoCo's springs do not pull at qpos0: qpos_spring and qpos0 are not told apart")
    assert_true(worst_b <= 1e-15, "a tendon spring's bounds are not MuJoCo's")
    assert_true(worst_f <= 1e-12, "the passive force is not MuJoCo's")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
