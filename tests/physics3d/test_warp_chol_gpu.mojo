"""`chol_solve_warp` (`noeira/physics3d/dynamics/warp_chol.mojo`): `x = M^-1 b`
on one warp a world, the factor and the two triangular solves unrolled at
compile time.

Seven sizes, chosen for the kernel's cases: fewer dofs than lanes (5, 9), as
many (32), a few rows past the warp (33, 35: the tail rows solved on every
lane), two rows a lane in the first columns (60, 64). Three worlds a size,
each its own symmetric positive definite `M` with diagonals from 0.01 to 100
(a mass matrix's spread) and its own `b`.

Checked against a float64 solve of the same `M` on the host:

  - the BACKWARD error `|b - M x| / (|M| |x| + |b|)`, which does not grow
    with `M`'s condition number: this kernel leaves 3e-8 at most over the
    seven sizes, the bar is 2e-7. The bar is that close on purpose: the
    smallest planted defect (the rows past the warp left unscaled by their
    pivot) leaves 2e-6 only, the others an error of order 1;
  - the answer itself, to 10 % only: the fixture's conditioning grows with
    its size, and float32 leaves 2 % at 60 dofs with a perfect factor.

What makes it bite: `x` starts poisoned (-999), `M`'s upper triangle is
poisoned (777: the kernel must read the lower one only, as it says), and the
off-diagonal terms must matter (the answer is at least 5 % from `b / diag`).

THE FORMS. `left`: each column from all those before it; `bcast`
(`WARP_CHOL_BCAST`): a lane's row in registers, up to 35 dofs. `packed`: `M`
as `warp_crba` packs it, everything past the triangle poisoned. `damp`:
`eulerdamp_warp`, `(M + dt diag(damping)) x = M a` from the packed `M`, with
joints of one, three and six dofs and one without damping; held to the same
backward error on the damped system.

The kernels are routed on NVIDIA alone, but a Metal simdgroup is 32 lanes with
the same shuffles, and this runs there too: the arithmetic is checked on a
laptop, the speed and the synchronisation on the card.

Run: pixi run -e nvidia mojo run -I . tests/physics3d/test_warp_chol_gpu.mojo
     (or -e apple)
"""

from std.math import abs, sqrt
from max.gpu.host import default_accelerator
from max.gpu.host import DeviceContext

from noeira.nn.core.tensor import TensorImpl
from noeira.physics3d.dynamics.warp_chol import (
    chol_solve_warp,
    chol_bcast_route,
    eulerdamp_warp,
)
from noeira.physics3d.joint_types import JNT_FREE, JNT_BALL, JNT_HINGE
from noeira.physics3d.gpu.constants import (
    MODEL_JOINT_SIZE,
    JOINT_IDX_TYPE,
    JOINT_IDX_DOF_ADR,
    JOINT_IDX_DAMPING,
)

comptime DT = DType.float32
comptime B = 3
comptime BACKWARD_BAR = 2e-7
comptime FORWARD_BAR = 0.1
# what is asked of the kernels
comptime DENSE = 0
comptime PACKED = 1
comptime DAMP = 2
comptime DT_STEP = 0.005


def _rand(mut state: UInt64) -> Float64:
    """A number in [-1, 1) from a 64-bit LCG."""
    state = state * 6364136223846793005 + 1442695040888963407
    return Float64(Int((state >> 33) & 0xFFFFFF)) / 8388608.0 - 1.0


def _case[NV: Int, BCAST: Bool, KIND: Int](ctx: DeviceContext[]) raises:
    var M = TensorImpl[DT].alloc(B * NV * NV)
    var b = TensorImpl[DT].alloc(B * NV)
    var x = TensorImpl[DT].alloc(B * NV)
    var Mh = List[Float64]()  # the float32 `M` the device sees, symmetric
    var bh = List[Float64]()
    var seed = UInt64(1234567 + 97 * NV)
    for w in range(B):
        # G: unit lower triangular with entries that decay away from the
        # diagonal; M = G S G', S diagonal from 0.01 to 100.
        var G = List[Float64]()
        for i in range(NV):
            for j in range(NV):
                var g = Float64(0)
                if i == j:
                    g = 1.0
                elif j < i:
                    g = 0.9 * _rand(seed) / (1.0 + 0.15 * Float64(i - j))
                G.append(g)
        var S = List[Float64]()
        for k in range(NV):
            var u = Float64((k * 7 + w * 3) % NV) / Float64(NV if NV > 1 else 2)
            S.append(0.01 * (10000.0**u))
        for i in range(NV):
            for j in range(NV):
                var a = Float64(0)
                for k in range(NV):
                    a += G[i * NV + k] * S[k] * G[j * NV + k]
                Mh.append(a)
        for _ in range(NV):
            bh.append(Float64(Scalar[DT](3.0 * _rand(seed))))
    for w in range(B):
        for i in range(NV):
            for j in range(NV):
                var lo = Mh[w * NV * NV + (i if i >= j else j) * NV + (j if i >= j else i)]
                var lo32 = Scalar[DT](lo)
                Mh[w * NV * NV + i * NV + j] = Float64(lo32)
                # the device's upper triangle is poison
                comptime if KIND == DENSE:
                    M.data[w * NV * NV + i * NV + j] = lo32 if j <= i else Scalar[DT](777.0)
                else:
                    if i == 0 and j == 0:
                        for e in range(NV * NV):
                            M.data[w * NV * NV + e] = Scalar[DT](777.0)
                    if j <= i:
                        M.data[w * NV * NV + i * (i + 1) // 2 + j] = lo32
            b.data[w * NV + i] = Scalar[DT](bh[w * NV + i])
            x.data[w * NV + i] = Scalar[DT](-999.0)
    M.upload(ctx)
    b.upload(ctx)
    x.upload(ctx)
    comptime if KIND == DAMP:
        # a free joint, a ball, hinges; the last hinge has no damping
        var jt = List[Int]()
        var n = 0
        while n < NV:
            var t = JNT_HINGE
            var nd = 1
            if n == 0 and NV >= 9:
                t = JNT_FREE
                nd = 6
            elif n == 6:
                t = JNT_BALL
                nd = 3
            jt.append(t)
            n += nd
        # room for `NV` joints: the ones past the model's are hinges without
        # damping on dof 0
        var joints = TensorImpl[DT].alloc(NV * MODEL_JOINT_SIZE)
        for e in range(NV * MODEL_JOINT_SIZE):
            joints.data[e] = Scalar[DT](0)
        for j in range(NV):
            joints.data[j * MODEL_JOINT_SIZE + JOINT_IDX_TYPE] = Scalar[DT](JNT_HINGE)
        var D = List[Float64]()
        for j in range(len(jt)):
            var nd = 6 if jt[j] == JNT_FREE else (3 if jt[j] == JNT_BALL else 1)
            var dmp = Scalar[DT](0) if j == len(jt) - 1 else Scalar[DT](40.0 + 17.0 * Float64(j % 5))
            joints.data[j * MODEL_JOINT_SIZE + JOINT_IDX_TYPE] = Scalar[DT](jt[j])
            joints.data[j * MODEL_JOINT_SIZE + JOINT_IDX_DOF_ADR] = Scalar[DT](len(D))
            joints.data[j * MODEL_JOINT_SIZE + JOINT_IDX_DAMPING] = dmp
            for _ in range(nd):
                D.append(Float64(dmp))
        joints.upload(ctx)
        eulerdamp_warp[DT, NV, NV, B, BCAST](
            Scalar[DT](DT_STEP), joints, M, b, x, ctx
        )
        ctx.synchronize()
        # the system it must have solved: `b` was the acceleration
        for w in range(B):
            var rhs = List[Float64]()
            for i in range(NV):
                var v = Float64(0)
                for j in range(NV):
                    v += Mh[w * NV * NV + i * NV + j] * bh[w * NV + j]
                rhs.append(v)
            for i in range(NV):
                bh[w * NV + i] = rhs[i]
                Mh[w * NV * NV + i * NV + i] += DT_STEP * D[i]
    else:
        chol_solve_warp[DT, NV, B, KIND == PACKED, BCAST](M, b, x, ctx)
        ctx.synchronize()
    x.download(ctx)

    var worst_back = Float64(0)
    var worst_fwd = Float64(0)
    var least_coupling = Float64(1e30)
    for w in range(B):
        var o = w * NV * NV
        # float64 Cholesky of the same matrix
        var L = List[Float64]()
        for _ in range(NV * NV):
            L.append(0.0)
        for j in range(NV):
            var dj = Mh[o + j * NV + j]
            for k in range(j):
                dj -= L[j * NV + k] * L[j * NV + k]
            if dj <= 0.0:
                raise Error("nv " + String(NV) + ": the fixture's M is not positive definite")
            L[j * NV + j] = sqrt(dj)
            for i in range(j + 1, NV):
                var v = Mh[o + i * NV + j]
                for k in range(j):
                    v -= L[i * NV + k] * L[j * NV + k]
                L[i * NV + j] = v / L[j * NV + j]
        var y = List[Float64]()
        for i in range(NV):
            var v = bh[w * NV + i]
            for k in range(i):
                v -= L[i * NV + k] * y[k]
            y.append(v / L[i * NV + i])
        var xr = List[Float64]()
        for _ in range(NV):
            xr.append(0.0)
        for ii in range(NV):
            var i = NV - 1 - ii
            var v = y[i]
            for k in range(i + 1, NV):
                v -= L[k * NV + i] * xr[k]
            xr[i] = v / L[i * NV + i]

        var xmax = Float64(0)
        var bmax = Float64(0)
        var mnorm = Float64(0)
        var naive = Float64(0)
        for i in range(NV):
            if abs(xr[i]) > xmax:
                xmax = abs(xr[i])
            if abs(bh[w * NV + i]) > bmax:
                bmax = abs(bh[w * NV + i])
            var rs = Float64(0)
            for j in range(NV):
                rs += abs(Mh[o + i * NV + j])
            if rs > mnorm:
                mnorm = rs
            var nd = abs(xr[i] - bh[w * NV + i] / Mh[o + i * NV + i])
            if nd > naive:
                naive = nd
        if naive / xmax < least_coupling:
            least_coupling = naive / xmax
        var xdmax = Float64(0)
        for i in range(NV):
            var xd = Float64(x.data[w * NV + i])
            if not (xd == xd) or abs(xd) > 1e30:
                raise Error("nv " + String(NV) + " world " + String(w) + ": x[" + String(i) + "] is not finite")
            if abs(xd) > xdmax:
                xdmax = abs(xd)
            var f = abs(xd - xr[i]) / xmax
            if f > worst_fwd:
                worst_fwd = f
        for i in range(NV):
            var r = bh[w * NV + i]
            for j in range(NV):
                r -= Mh[o + i * NV + j] * Float64(x.data[w * NV + j])
            var back = abs(r) / (mnorm * xdmax + bmax)
            if back > worst_back:
                worst_back = back
    print(
        "  nv", NV, "bcast" if BCAST else "left ",
        "dense " if KIND == DENSE else ("packed" if KIND == PACKED else "damp  "),
        " backward error", worst_back, " forward error", worst_fwd,
        " off-diagonal terms move the answer by at least", least_coupling,
    )
    if least_coupling < 0.05:
        raise Error("nv " + String(NV) + ": the off-diagonal terms do not matter: a diagonal solve would pass")
    if worst_back > BACKWARD_BAR:
        raise Error("nv " + String(NV) + ": backward error " + String(worst_back) + " (bar " + String(BACKWARD_BAR) + ")")
    if worst_fwd > FORWARD_BAR:
        raise Error("nv " + String(NV) + ": the answer is off by " + String(worst_fwd) + " (bar " + String(FORWARD_BAR) + ")")


def _forms[NV: Int](ctx: DeviceContext[]) raises:
    _case[NV, False, DENSE](ctx)
    _case[NV, False, PACKED](ctx)
    _case[NV, False, DAMP](ctx)
    comptime if chol_bcast_route[NV]():
        _case[NV, True, DENSE](ctx)
        _case[NV, True, PACKED](ctx)
        _case[NV, True, DAMP](ctx)


def main() raises:
    var acc = default_accelerator()
    if not (acc.is_nvidia_gpu() or acc.is_apple_gpu()):
        print("SKIP test_warp_chol_gpu: needs warps of 32 lanes (NVIDIA or Metal)")
        return
    var ctx = DeviceContext()
    _forms[5](ctx)
    _forms[9](ctx)
    _forms[32](ctx)
    _forms[33](ctx)
    _forms[35](ctx)
    _forms[60](ctx)
    _forms[64](ctx)
    print("test_warp_chol_gpu: ALL PASS")
