"""The position update `q' = q (+) h v'`, backward, and the two conversions
between `qpos` and the dofs' directions.

A slide, a hinge and a free joint's translation add `h v'`. A ball's or a free
joint's rotation is `q' = q * exp(h w / 2)`, `w` in the body's axes. With
`E` the rotation of `h w`, a small turn `d` of `q` is `E' d` of `q'`, and a
change of `w` is `h Jr(h w)` of `q'`, `Jr` the right Jacobian of the rotation
group. Both are written with `sin x / x` and its like, which stay smooth at
`w = 0`.
"""

from std.math import sin, cos, sqrt

from ..gpu.constants import (
    MODEL_JOINT_SIZE, JOINT_IDX_TYPE, JOINT_IDX_DOF_ADR, JOINT_IDX_QPOS_ADR,
)
from ..joint_types import JNT_FREE, JNT_BALL
from max.gpu.memory import AddressSpace

from .spatial import AnyPtr, Ptr


@always_inline
def _cross[
    DTYPE: DType
](
    a0: Scalar[DTYPE], a1: Scalar[DTYPE], a2: Scalar[DTYPE],
    b0: Scalar[DTYPE], b1: Scalar[DTYPE], b2: Scalar[DTYPE],
) -> Tuple[Scalar[DTYPE], Scalar[DTYPE], Scalar[DTYPE]]:
    return (a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0)


@always_inline
def _rotation_vjp[
    DTYPE: DType, AS: AddressSpace, //
](
    h: Scalar[DTYPE], v: AnyPtr[DTYPE, AS], g: AnyPtr[DTYPE, AS],
    g_q: AnyPtr[DTYPE, AS], g_v: AnyPtr[DTYPE, AS], k: Int,
) where DTYPE.is_floating_point():
    """The three rotations at dof `k`: `g_q = E g`, `g_v = h Jr' g`."""
    var w0 = h * v[unsafe_offset=k]
    var w1 = h * v[unsafe_offset=k + 1]
    var w2 = h * v[unsafe_offset=k + 2]
    var g0 = g[unsafe_offset=k]
    var g1 = g[unsafe_offset=k + 1]
    var g2 = g[unsafe_offset=k + 2]
    var x2 = w0 * w0 + w1 * w1 + w2 * w2
    # sin x / x, (1 - cos x) / x^2, (x - sin x) / x^3
    var s1: Scalar[DTYPE]
    var c1: Scalar[DTYPE]
    var c2: Scalar[DTYPE]
    if x2 < Scalar[DTYPE](1e-2):
        # the series, to x^8: the closed forms lose digits to cancellation
        s1 = 1 - x2 / 6 * (1 - x2 / 20 * (1 - x2 / 42 * (1 - x2 / 72)))
        c1 = (1 - x2 / 12 * (1 - x2 / 30 * (1 - x2 / 56 * (1 - x2 / 90)))) / 2
        c2 = (1 - x2 / 20 * (1 - x2 / 42 * (1 - x2 / 72 * (1 - x2 / 110)))) / 6
    else:
        var x = sqrt(x2)
        s1 = sin(x) / x
        c1 = (1 - cos(x)) / x2
        c2 = (x - sin(x)) / (x2 * x)
    var a = _cross(w0, w1, w2, g0, g1, g2)
    var b = _cross(w0, w1, w2, a[0], a[1], a[2])
    g_q[unsafe_offset=k] = g0 + s1 * a[0] + c1 * b[0]
    g_q[unsafe_offset=k + 1] = g1 + s1 * a[1] + c1 * b[1]
    g_q[unsafe_offset=k + 2] = g2 + s1 * a[2] + c1 * b[2]
    g_v[unsafe_offset=k] = h * (g0 + c1 * a[0] + c2 * b[0])
    g_v[unsafe_offset=k + 1] = h * (g1 + c1 * a[1] + c2 * b[1])
    g_v[unsafe_offset=k + 2] = h * (g2 + c1 * a[2] + c2 * b[2])


@always_inline
def joint_integrate_vjp[
    DTYPE: DType, AS: AddressSpace, //
](
    jt: Int, adr: Int, h: Scalar[DTYPE], v_new: AnyPtr[DTYPE, AS],
    g: AnyPtr[DTYPE, AS], g_q: AnyPtr[DTYPE, AS], g_v: AnyPtr[DTYPE, AS],
) where DTYPE.is_floating_point():
    """`integrate_vjp` for the one joint of type `jt` at dof `adr`."""
    var n = 3 if jt == JNT_FREE else (0 if jt == JNT_BALL else 1)
    for k in range(adr, adr + n):
        g_q[unsafe_offset=k] = g[unsafe_offset=k]
        g_v[unsafe_offset=k] = h * g[unsafe_offset=k]
    if jt == JNT_FREE or jt == JNT_BALL:
        _rotation_vjp(h, v_new, g, g_q, g_v, adr + n)


def integrate_vjp[
    DTYPE: DType
](
    njoint: Int, joints: Ptr[DTYPE], h: Scalar[DTYPE],
    v_new: Ptr[DTYPE],  # the velocity the position was moved with
    g: Ptr[DTYPE],  # cotangent of q', nv
    g_q: Ptr[DTYPE], g_v: Ptr[DTYPE],  # of q and of v_new, nv, WRITTEN
) where DTYPE.is_floating_point():
    for j in range(njoint):
        var r = j * MODEL_JOINT_SIZE
        joint_integrate_vjp(
            Int(joints[unsafe_offset=r + JOINT_IDX_TYPE]),
            Int(joints[unsafe_offset=r + JOINT_IDX_DOF_ADR]),
            h, v_new, g, g_q, g_v,
        )


def qpos_to_tangent[
    DTYPE: DType
](
    njoint: Int, joints: Ptr[DTYPE], qpos: Ptr[DTYPE], g: Ptr[DTYPE],
    g_t: Ptr[DTYPE],
):
    """A gradient with respect to `qpos` (`nq`, what a reward gives) in the
    dofs' directions (`nv`, written). For a quaternion `q`, unit: turning by
    `d` adds `q * (0, d) / 2`."""
    for j in range(njoint):
        var r = j * MODEL_JOINT_SIZE
        var jt = Int(joints[unsafe_offset=r + JOINT_IDX_TYPE])
        var adr = Int(joints[unsafe_offset=r + JOINT_IDX_DOF_ADR])
        var qa = Int(joints[unsafe_offset=r + JOINT_IDX_QPOS_ADR])
        var n = 3 if jt == JNT_FREE else (0 if jt == JNT_BALL else 1)
        for k in range(n):
            g_t[unsafe_offset=adr + k] = g[unsafe_offset=qa + k]
        if jt == JNT_FREE or jt == JNT_BALL:
            var w = qpos[unsafe_offset=qa + n]
            var x = qpos[unsafe_offset=qa + n + 1]
            var y = qpos[unsafe_offset=qa + n + 2]
            var z = qpos[unsafe_offset=qa + n + 3]
            var gw = g[unsafe_offset=qa + n]
            var gx = g[unsafe_offset=qa + n + 1]
            var gy = g[unsafe_offset=qa + n + 2]
            var gz = g[unsafe_offset=qa + n + 3]
            g_t[unsafe_offset=adr + n] = (-x * gw + w * gx + z * gy - y * gz) / 2
            g_t[unsafe_offset=adr + n + 1] = (-y * gw - z * gx + w * gy + x * gz) / 2
            g_t[unsafe_offset=adr + n + 2] = (-z * gw + y * gx - x * gy + w * gz) / 2


def tangent_to_qpos[
    DTYPE: DType
](
    njoint: Int, joints: Ptr[DTYPE], qpos: Ptr[DTYPE], g_t: Ptr[DTYPE],
    g: Ptr[DTYPE],
):
    """The other way (`g`, `nq`, written). A quaternion's has four numbers for
    three directions: this is the one with no part along `q` itself, which is
    what the gradient of a function that normalises `q` looks like."""
    for j in range(njoint):
        var r = j * MODEL_JOINT_SIZE
        var jt = Int(joints[unsafe_offset=r + JOINT_IDX_TYPE])
        var adr = Int(joints[unsafe_offset=r + JOINT_IDX_DOF_ADR])
        var qa = Int(joints[unsafe_offset=r + JOINT_IDX_QPOS_ADR])
        var n = 3 if jt == JNT_FREE else (0 if jt == JNT_BALL else 1)
        for k in range(n):
            g[unsafe_offset=qa + k] = g_t[unsafe_offset=adr + k]
        if jt == JNT_FREE or jt == JNT_BALL:
            var w = qpos[unsafe_offset=qa + n]
            var x = qpos[unsafe_offset=qa + n + 1]
            var y = qpos[unsafe_offset=qa + n + 2]
            var z = qpos[unsafe_offset=qa + n + 3]
            var a = 2 * g_t[unsafe_offset=adr + n]
            var b = 2 * g_t[unsafe_offset=adr + n + 1]
            var c = 2 * g_t[unsafe_offset=adr + n + 2]
            g[unsafe_offset=qa + n] = -x * a - y * b - z * c
            g[unsafe_offset=qa + n + 1] = w * a - z * b + y * c
            g[unsafe_offset=qa + n + 2] = z * a + w * b - x * c
            g[unsafe_offset=qa + n + 3] = -y * a + x * b + w * c
