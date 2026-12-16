"""The derivative of the dynamics at fixed accelerations.

    psi(q, v) = lam . ID(q, v, a) + y . M(q) t

`ID` is the inverse dynamics without armature (`M a + c`, gravity included),
`lam`, `a`, `y` and `t` are held fixed. (The armature is constant: it adds
nothing here.)

Written over the bodies, with `X_b = sum of s_k x_k` over the dofs `k` that
move body `b` (`s_k` a dof's axis, `scratch.cdof`):

    psi = sum over b of  P_b . (I_b A_b + V_b x* I_b V_b)  +  Y_b . I_b T_b

`P`, `V`, `Y`, `T` are those sums for `lam`, `v`, `y`, `t`; `A` is the
acceleration, gravity and velocity products included (`rne`'s `cacc`).

THE ONE IDEA. Moving dof `j` moves everything under it as one rigid piece,
and a body's term of `psi` does not change when all that enters it moves
together. So `dpsi/dq_j` is MINUS the change from moving only what comes from
above `j`: the sums `P-`, `V-`, `A-`, `Y-`, `T-` that `j`'s subtree starts
from. That needs a few sums over the subtree and no derivative of a pose:

    F = sum of I A + V x* I V      G = sum of I P
    N = sum of I (P x V) - P x* I V + V x* I P
    U = sum of I T                 W = sum of I Y

    dpsi/dq_j = -( F.(s x P-) + G.(s x A-) + (s x V-).(N - V- x* G)
                   + U.(s x Y-) + W.(s x T-) + C.(s x R-) )  +  s.K
    dpsi/dv_j = s.(N - V+ x* G) + G.(V- x s)

`s = s_j`, `V+` is the velocity just below the joint. A ball's or a free
joint's three rotations turn with the body they carry, all three together:
`-` is above the three and `+` below them. A free joint's translations are
along the world's axes and have no velocity product.

`R` is the sum of `a` alone, which is what a contact sees. A contact's forces
on the sums of `lam` and `v` join `F` and `N`; `C` is its force on `R`, and `K`
the part that goes with the moving dof's axis alone (`rows.mojo`).

Two passes down the tree and one up. Checked against central differences of
MuJoCo in `tests/physics3d/test_adjoint_euler_vs_mujoco.mojo`.
"""

from ..gpu.constants import (
    MODEL_BODY_SIZE, MODEL_JOINT_SIZE,
    BODY_IDX_MASS, BODY_IDX_IXX, BODY_IDX_IYY, BODY_IDX_IZZ,
    BODY_IDX_IQUAT_X, BODY_IDX_IQUAT_Y, BODY_IDX_IQUAT_Z, BODY_IDX_IQUAT_W,
    BODY_IDX_PARENT, BODY_IDX_ROOTID,
    JOINT_IDX_TYPE, JOINT_IDX_BODY_ID, JOINT_IDX_DOF_ADR,
)
from ..joint_types import JNT_FREE, JNT_BALL
from .rows import Contact, Pushes
from .spatial import Ptr, Sp, Inertia

# The workspace, in scalars a body: six sums from above, seven from below.
comptime SMOOTH_WS_PER_BODY: Int = 13 * 6


@always_inline
def _at[DTYPE: DType](p: Ptr[DTYPE], i: Int) -> Scalar[DTYPE]:
    return p[unsafe_offset=i]


@always_inline
def body_inertia[
    DTYPE: DType
](
    b: Int, bodies: Ptr[DTYPE], xquat: Ptr[DTYPE], xipos: Ptr[DTYPE],
    subtree_com: Ptr[DTYPE],
) -> Inertia[DTYPE]:
    """Body `b`'s inertia about its tree's centre of mass, world axes."""
    comptime ONE = Scalar[DTYPE](1)
    comptime TWO = Scalar[DTYPE](2)
    var r = b * MODEL_BODY_SIZE
    var bx = _at(xquat, b * 4)
    var by = _at(xquat, b * 4 + 1)
    var bz = _at(xquat, b * 4 + 2)
    var bw = _at(xquat, b * 4 + 3)
    var ix = _at(bodies, r + BODY_IDX_IQUAT_X)
    var iy = _at(bodies, r + BODY_IDX_IQUAT_Y)
    var iz = _at(bodies, r + BODY_IDX_IQUAT_Z)
    var iw = _at(bodies, r + BODY_IDX_IQUAT_W)
    var x = bw * ix + bx * iw + by * iz - bz * iy
    var y = bw * iy - bx * iz + by * iw + bz * ix
    var z = bw * iz + bx * iy - by * ix + bz * iw
    var w = bw * iw - bx * ix - by * iy - bz * iz
    var r00 = ONE - TWO * (y * y + z * z)
    var r10 = TWO * (x * y + w * z)
    var r20 = TWO * (x * z - w * y)
    var r01 = TWO * (x * y - w * z)
    var r11 = ONE - TWO * (x * x + z * z)
    var r21 = TWO * (y * z + w * x)
    var r02 = TWO * (x * z + w * y)
    var r12 = TWO * (y * z - w * x)
    var r22 = ONE - TWO * (x * x + y * y)
    var i0 = _at(bodies, r + BODY_IDX_IXX)
    var i1 = _at(bodies, r + BODY_IDX_IYY)
    var i2 = _at(bodies, r + BODY_IDX_IZZ)
    var m = _at(bodies, r + BODY_IDX_MASS)
    var root = Int(_at(bodies, r + BODY_IDX_ROOTID))
    var dx = _at(xipos, b * 3) - _at(subtree_com, root * 3)
    var dy = _at(xipos, b * 3 + 1) - _at(subtree_com, root * 3 + 1)
    var dz = _at(xipos, b * 3 + 2) - _at(subtree_com, root * 3 + 2)
    return Inertia[DTYPE](
        i0 * r00 * r00 + i1 * r01 * r01 + i2 * r02 * r02 + m * (dy * dy + dz * dz),
        i0 * r10 * r10 + i1 * r11 * r11 + i2 * r12 * r12 + m * (dx * dx + dz * dz),
        i0 * r20 * r20 + i1 * r21 * r21 + i2 * r22 * r22 + m * (dx * dx + dy * dy),
        i0 * r00 * r10 + i1 * r01 * r11 + i2 * r02 * r12 - m * dx * dy,
        i0 * r00 * r20 + i1 * r01 * r21 + i2 * r02 * r22 - m * dx * dz,
        i0 * r10 * r20 + i1 * r11 * r21 + i2 * r12 * r22 - m * dy * dz,
        m * dx, m * dy, m * dz, m,
    )


@fieldwise_init
struct _Above[DTYPE: DType](ImplicitlyCopyable, Movable):
    """The six sums from above: `P`, `V`, `A`, `Y`, `T`, `R`."""

    var p: Sp[Self.DTYPE]
    var v: Sp[Self.DTYPE]
    var a: Sp[Self.DTYPE]
    var y: Sp[Self.DTYPE]
    var t: Sp[Self.DTYPE]
    var r: Sp[Self.DTYPE]

    @staticmethod
    @always_inline
    def load(ws: Ptr[Self.DTYPE], nbody: Int, b: Int) -> Self:
        comptime S = Sp[Self.DTYPE]
        return Self(
            S.load(ws, b), S.load(ws, nbody + b), S.load(ws, 2 * nbody + b),
            S.load(ws, 3 * nbody + b), S.load(ws, 4 * nbody + b),
            S.load(ws, 5 * nbody + b),
        )

    @always_inline
    def through(
        self, adr: Int, n: Int, cross: Bool, cdof: Ptr[Self.DTYPE],
        lam: Ptr[Self.DTYPE], qvel: Ptr[Self.DTYPE], qacc: Ptr[Self.DTYPE],
        y: Ptr[Self.DTYPE], t: Ptr[Self.DTYPE],
    ) -> Self:
        """These sums below the `n` dofs from `adr` that move together;
        `cross`: do they have a velocity product (all but a free joint's
        translations)."""
        var o = self
        for k in range(adr, adr + n):
            var s = Sp[Self.DTYPE].load(cdof, k)
            var qv = _at(qvel, k)
            if cross:
                o.a = o.a + self.v.cross_motion(s) * qv
            o.p = o.p + s * _at(lam, k)
            o.v = o.v + s * qv
            o.a = o.a + s * _at(qacc, k)
            o.y = o.y + s * _at(y, k)
            o.t = o.t + s * _at(t, k)
            o.r = o.r + s * _at(qacc, k)
        return o


@always_inline
def _dof_vjp[
    DTYPE: DType
](
    adr: Int, n: Int, cross: Bool, b: Int, up: _Above[DTYPE], below_v: Sp[DTYPE],
    cdof: Ptr[DTYPE], acc: Ptr[DTYPE], nbody: Int,
    g_q: Ptr[DTYPE], g_v: Ptr[DTYPE],
):
    """The two cotangents of the `n` dofs from `adr`, on body `b`."""
    var F = Sp[DTYPE].load(acc, b)
    var G = Sp[DTYPE].load(acc, nbody + b)
    var N = Sp[DTYPE].load(acc, 2 * nbody + b)
    var U = Sp[DTYPE].load(acc, 3 * nbody + b)
    var W = Sp[DTYPE].load(acc, 4 * nbody + b)
    var C = Sp[DTYPE].load(acc, 5 * nbody + b)
    var K = Sp[DTYPE].load(acc, 6 * nbody + b)
    var n_up = N - up.v.cross_force(G)
    var n_below = N - below_v.cross_force(G)
    for j in range(adr, adr + n):
        var s = Sp[DTYPE].load(cdof, j)
        g_q[unsafe_offset=j] = s.dot(K) - (
            F.dot(s.cross_motion(up.p))
            + G.dot(s.cross_motion(up.a))
            + n_up.dot(s.cross_motion(up.v))
            + U.dot(s.cross_motion(up.y))
            + W.dot(s.cross_motion(up.t))
            + C.dot(s.cross_motion(up.r))
        )
        var gv = s.dot(n_below)
        if cross:
            gv += G.dot(up.v.cross_motion(s))
        g_v[unsafe_offset=j] = gv


@always_inline
def _add_pushes[
    DTYPE: DType
](acc: Ptr[DTYPE], nbody: Int, b: Int, f: Pushes[DTYPE]):
    """Into `F`, `N`, `C` and `K`. Body 0's are never read."""
    comptime S = Sp[DTYPE]
    (S.load(acc, b) + f.p).store(acc, b)
    (S.load(acc, 2 * nbody + b) + f.v).store(acc, 2 * nbody + b)
    (S.load(acc, 5 * nbody + b) + f.a).store(acc, 5 * nbody + b)
    (S.load(acc, 6 * nbody + b) + f.k).store(acc, 6 * nbody + b)


def smooth_vjp[
    DTYPE: DType
](
    nbody: Int, njoint: Int,
    bodies: Ptr[DTYPE], joints: Ptr[DTYPE],
    gx: Scalar[DTYPE], gy: Scalar[DTYPE], gz: Scalar[DTYPE],
    # this world's poses and dof axes at `q`
    xquat: Ptr[DTYPE], xipos: Ptr[DTYPE], subtree_com: Ptr[DTYPE],
    cdof: Ptr[DTYPE],
    qvel: Ptr[DTYPE], qacc: Ptr[DTYPE], lam: Ptr[DTYPE], y: Ptr[DTYPE],
    t: Ptr[DTYPE],
    ncon: Int, contacts: Pointer[Contact[DTYPE], MutAnyOrigin],
    ws: Ptr[DTYPE],  # nbody * SMOOTH_WS_PER_BODY
    g_q: Ptr[DTYPE], g_v: Ptr[DTYPE],  # nv each, WRITTEN
):
    """`dpsi/dq` (in the dofs' directions) and `dpsi/dv`, one world. Every
    joint's record sits after those of the joints above it and bodies are
    numbered parents first, as MuJoCo has them."""
    comptime S = Sp[DTYPE]
    var acc = ws.unsafe_offset(6 * 6 * nbody)
    for i in range(nbody * SMOOTH_WS_PER_BODY):
        ws[unsafe_offset=i] = 0
    S(0, 0, 0, -gx, -gy, -gz).store(ws, 2 * nbody)

    # ── down: each body's sums, and its own terms ───────────────────────────
    var j = 0
    for b in range(1, nbody):
        var p = Int(_at(bodies, b * MODEL_BODY_SIZE + BODY_IDX_PARENT))
        var up = _Above[DTYPE].load(ws, nbody, p)
        while j < njoint and Int(
            _at(joints, j * MODEL_JOINT_SIZE + JOINT_IDX_BODY_ID)
        ) == b:
            var jt = Int(_at(joints, j * MODEL_JOINT_SIZE + JOINT_IDX_TYPE))
            var adr = Int(_at(joints, j * MODEL_JOINT_SIZE + JOINT_IDX_DOF_ADR))
            if jt == JNT_FREE:
                up = up.through(adr, 3, False, cdof, lam, qvel, qacc, y, t)
                adr += 3
            var n = 3 if jt == JNT_FREE or jt == JNT_BALL else 1
            up = up.through(adr, n, True, cdof, lam, qvel, qacc, y, t)
            j += 1
        up.p.store(ws, b)
        up.v.store(ws, nbody + b)
        up.a.store(ws, 2 * nbody + b)
        up.y.store(ws, 3 * nbody + b)
        up.t.store(ws, 4 * nbody + b)
        up.r.store(ws, 5 * nbody + b)
        var I = body_inertia(b, bodies, xquat, xipos, subtree_com)
        var h = I.apply(up.v)
        var g = I.apply(up.p)
        (I.apply(up.a) + up.v.cross_force(h)).store(acc, b)
        g.store(acc, nbody + b)
        (
            I.apply(up.p.cross_motion(up.v)) - up.p.cross_force(h)
            + up.v.cross_force(g)
        ).store(acc, 2 * nbody + b)
        I.apply(up.t).store(acc, 3 * nbody + b)
        I.apply(up.y).store(acc, 4 * nbody + b)

    for i in range(ncon):
        var con = contacts[unsafe_offset=i]
        var ua = _Above[DTYPE].load(ws, nbody, con.a)
        var ub = _Above[DTYPE].load(ws, nbody, con.b)
        var f = con.vjp(ua.p, ua.v, ua.r, ub.p, ub.v, ub.r)
        _add_pushes(acc, nbody, con.a, f[0])
        _add_pushes(acc, nbody, con.b, f[1])

    # ── up: the sums over each subtree ──────────────────────────────────────
    for b in range(nbody - 1, 0, -1):
        var p = Int(_at(bodies, b * MODEL_BODY_SIZE + BODY_IDX_PARENT))
        if p > 0:
            for c in range(7):
                (
                    S.load(acc, c * nbody + p) + S.load(acc, c * nbody + b)
                ).store(acc, c * nbody + p)

    # ── down again: each dof, between what is above it and what is below ────
    j = 0
    for b in range(1, nbody):
        var p = Int(_at(bodies, b * MODEL_BODY_SIZE + BODY_IDX_PARENT))
        var up = _Above[DTYPE].load(ws, nbody, p)
        while j < njoint and Int(
            _at(joints, j * MODEL_JOINT_SIZE + JOINT_IDX_BODY_ID)
        ) == b:
            var jt = Int(_at(joints, j * MODEL_JOINT_SIZE + JOINT_IDX_TYPE))
            var adr = Int(_at(joints, j * MODEL_JOINT_SIZE + JOINT_IDX_DOF_ADR))
            if jt == JNT_FREE:
                var lin = up.through(adr, 3, False, cdof, lam, qvel, qacc, y, t)
                _dof_vjp(adr, 3, False, b, up, lin.v, cdof, acc, nbody, g_q, g_v)
                up = lin
                adr += 3
            var n = 3 if jt == JNT_FREE or jt == JNT_BALL else 1
            var below = up.through(adr, n, True, cdof, lam, qvel, qacc, y, t)
            _dof_vjp(adr, n, True, b, up, below.v, cdof, acc, nbody, g_q, g_v)
            up = below
            j += 1
