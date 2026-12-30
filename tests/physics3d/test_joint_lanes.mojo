"""A world dealt over 32 lanes gives the bits of a world on one thread.

`gpu/joint_lanes.mojo`: on NVIDIA the integrators' small stages run a world on
one warp, lane `l` taking joints `l`, `l + 32`, ..., with no barrier. That is
right only if nothing a lane writes is read or written by another. Here the
stages' functions are called on the CPU, lane after lane, FROM THE LAST TO THE
FIRST, and every word they write is compared with the one-thread call's: a
joint that reads another's result, a dof written by two lanes or by none, and
a word left unwritten (the outputs start at 777) all show as a difference.

The model is a joint table made by hand: one joint of each type, then enough
hinges that a lane has two joints. Half the joints have damping, some of it
negative, and a third have a spring, the ball among them. No GPU.

  pixi run mojo run -I . tests/physics3d/test_joint_lanes.mojo
"""

from std.math import sin
from std.testing import assert_equal, assert_true

from noeira.nn.core.tensor import TensorImpl
from noeira.physics3d.fields import Dims, DYN2, rl2
from noeira.physics3d.gpu.constants import (
    MODEL_JOINT_SIZE,
    JOINT_IDX_TYPE,
    JOINT_IDX_QPOS_ADR,
    JOINT_IDX_DOF_ADR,
    JOINT_IDX_DAMPING,
    JOINT_IDX_STIFFNESS,
    JOINT_IDX_SPRINGREF,
    JOINT_IDX_ARMATURE,
)
from noeira.physics3d.gpu.joint_lanes import JOINT_LANES
from noeira.physics3d.joint_types import (
    JNT_FREE, JNT_BALL, JNT_SLIDE, JNT_HINGE, joint_ndof,
)
from noeira.physics3d.integrator.euler import (
    _armature_env,
    _fnet_passive_env,
    _qacc_writeback_env,
    _finalize_damping_env,
    _finalize_integrate_env,
)
from noeira.physics3d.solver.warmstart import _save_warmstart_env

comptime DTYPE = DType.float32
comptime NHINGE = 40
comptime NJ = 3 + NHINGE
comptime NV = 6 + 3 + 1 + NHINGE
comptime NQ = 7 + 4 + 1 + NHINGE
comptime B = 2
comptime T = TensorImpl[DTYPE]
comptime DIMS = Dims[nq=NQ, nv=NV, njoint=NJ]


def _wave(n: Int, seed: Float64) -> T:
    """`n` values without a pattern, in (-1.5, 1.5)."""
    var t = T.alloc(n)
    for i in range(n):
        t.data[i] = Scalar[DTYPE](1.5 * sin(seed + 12.9898 * Float64(i)))
    return t^


def _fill(n: Int) -> T:
    var t = T.alloc(n)
    for i in range(n):
        t.data[i] = 777
    return t^


def _joints() -> T:
    var t = T.alloc(NJ * MODEL_JOINT_SIZE)
    for i in range(NJ * MODEL_JOINT_SIZE):
        t.data[i] = 0
    var q = 0
    var v = 0
    for j in range(NJ):
        var jt = JNT_HINGE
        if j == 0:
            jt = JNT_FREE
        elif j == 1:
            jt = JNT_BALL
        elif j == 2:
            jt = JNT_SLIDE
        var o = j * MODEL_JOINT_SIZE
        t.data[o + JOINT_IDX_TYPE] = Scalar[DTYPE](jt)
        t.data[o + JOINT_IDX_QPOS_ADR] = Scalar[DTYPE](q)
        t.data[o + JOINT_IDX_DOF_ADR] = Scalar[DTYPE](v)
        t.data[o + JOINT_IDX_ARMATURE] = Scalar[DTYPE](0.01 * Float64(j + 1))
        if j % 2 == 0:
            t.data[o + JOINT_IDX_DAMPING] = Scalar[DTYPE](
                0.3 + 0.01 * Float64(j) if j % 4 == 0 else -0.2
            )
        if j % 3 == 1:
            t.data[o + JOINT_IDX_STIFFNESS] = Scalar[DTYPE](5.0 + Float64(j))
            t.data[o + JOINT_IDX_SPRINGREF] = Scalar[DTYPE](0.1)
        var nd = joint_ndof(jt)
        v += nd
        q += nd + (1 if nd > 1 else 0)
    return t^


def _same(name: String, a: T, b: T, start: T, n: Int, every: Bool) raises:
    """Bit for bit, and something was computed: `every` word, or at least one,
    has left its value at the `start`."""
    var changed = 0
    for i in range(n):
        assert_equal(
            a.data[i].to_bits(), b.data[i].to_bits(),
            name + ": lanes and one thread differ at word " + String(i),
        )
        if a.data[i] != start.data[i]:
            changed += 1
    assert_true(
        changed == n if every else changed > 0,
        name + ": " + String(changed) + " words of " + String(n) + " written",
    )
    print("  ", name, ": ", n, " words, same bits", sep="")


struct World:
    """The fields the stages read and write."""

    var qpos: T
    var qvel: T
    var qacc: T
    var fnet: T
    var mass: T
    var final: T
    var ws: T

    def __init__(out self):
        self.qpos = _wave(B * NQ, 0.3)
        self.qvel = _wave(B * NV, 1.1)
        self.qacc = _fill(B * NV)
        self.fnet = _fill(B * NV)
        self.mass = _wave(B * NV * NV, 2.7)
        self.final = _fill(B * NV)
        self.ws = _fill(B * NV)


def _run(mut w: World, lanes: Int) raises:
    """Every stage over every world, the lanes from the last to the first."""
    var joints = _joints()
    var qfrc = _wave(B * NV, 4.0)
    var bias = _wave(B * NV, 5.0)
    var acc = _wave(B * NV, 6.0)
    var dt = Scalar[DTYPE](0.005)
    var dm = DIMS()
    var rq = rl2(B, NQ)
    var rv = rl2(B, NV)
    var rm = rl2(B, NV * NV)
    var J = joints.tt_dyn["cpu", DYN2](rl2(NJ, MODEL_JOINT_SIZE))
    var qpos = w.qpos.tt_dyn["cpu", DYN2](rq)
    var qvel = w.qvel.tt_dyn["cpu", DYN2](rv)
    var qacc = w.qacc.tt_dyn["cpu", DYN2](rv)
    var fnet = w.fnet.tt_dyn["cpu", DYN2](rv)
    var mass = w.mass.tt_dyn["cpu", DYN2](rm)
    var final = w.final.tt_dyn["cpu", DYN2](rv)
    var ws = w.ws.tt_dyn["cpu", DYN2](rv)
    var qfrc_v = qfrc.tt_dyn["cpu", DYN2](rv)
    var bias_v = bias.tt_dyn["cpu", DYN2](rv)
    var acc_v = acc.tt_dyn["cpu", DYN2](rv)
    for e in range(B):
        for l in range(lanes - 1, -1, -1):
            _armature_env[DTYPE](e, dm, J, mass, l, lanes)
        for l in range(lanes - 1, -1, -1):
            _fnet_passive_env[DTYPE](
                e, dm, qpos, qvel, qfrc_v, J, bias_v, fnet, l, lanes
            )
        for l in range(lanes - 1, -1, -1):
            _qacc_writeback_env[DTYPE](e, dm, acc_v, qacc, final, l, lanes)
        for l in range(lanes - 1, -1, -1):
            _save_warmstart_env[DTYPE](e, dm, final, ws, l, lanes)
        for l in range(lanes - 1, -1, -1):
            _finalize_damping_env[DTYPE](e, dt, dm, J, mass, l, lanes)
        for l in range(lanes - 1, -1, -1):
            _finalize_integrate_env[DTYPE](
                e, dt, dm, qpos, qvel, qacc, J, fnet, l, lanes
            )
    _ = joints^
    _ = qfrc^
    _ = bias^
    _ = acc^


def main() raises:
    print("=== a world over", JOINT_LANES, "lanes == a world on one thread ===")
    assert_true(NJ > JOINT_LANES, "no lane has two joints")
    var start = World()
    var one = World()
    _run(one, 1)
    var many = World()
    _run(many, JOINT_LANES)
    _same("net force", many.fnet, one.fnet, start.fnet, B * NV, True)
    _same("acceleration", many.qacc, one.qacc, start.qacc, B * NV, True)
    _same("final", many.final, one.final, start.final, B * NV, True)
    _same("warm start", many.ws, one.ws, start.ws, B * NV, True)
    _same("velocity", many.qvel, one.qvel, start.qvel, B * NV, True)
    _same("position", many.qpos, one.qpos, start.qpos, B * NQ, True)
    _same("mass", many.mass, one.mass, start.mass, B * NV * NV, False)
    print("test_joint_lanes: ALL PASS")
