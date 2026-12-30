"""Our friction-cone QCQP against MuJoCo 4.2's own, called in its library.

    pixi run mojo run -I . tests/physics3d/test_qcqp_vs_mujoco42.mojo

`min 0.5 x'Ax + x'b  s.t.  sum (x_i / d_i)^2 <= r^2`, in 2, 3 and 5 dimensions:
`mju_QCQP2`, `mju_QCQP3`, `mju_QCQP` (`e96607583`). 20,000 problems a dimension,
with friction coefficients from 1e-5 to 2 and radii from 1e-6 to 1e3, so that many
are badly scaled. What is compared is the answer and the "constrained" flag. Near
a singular matrix the answer is as good as its rounding, so the bar is MuJoCo's own
spread: how far its answer goes when `A` and `b` move by 1e-15.

In float32 there is no reference to the bit. The property that failed until 4.1 is
checked instead: an answer that is not flagged is inside the ellipsoid.
"""

from std.math import abs, sqrt
from std.python import Python, PythonObject
from std.testing import assert_true, TestSuite

from noeira.physics3d.constraints.qcqp import mj_qcqp2, mj_qcqp3, mj_qcqp5

comptime N = 20000

comptime HELPER = """
import ctypes, glob, os
import numpy as np
import mujoco

VERSION = tuple(int(x) for x in mujoco.__version__.split('.')[:2])


def problems(n, count, seed):
    '''[A, b, d, r, res, flag, spread] a row.'''
    root = os.path.dirname(mujoco.__file__)
    lib = ctypes.CDLL(sorted(glob.glob(os.path.join(root, 'libmujoco*')))[0])
    P = ctypes.POINTER(ctypes.c_double)
    f = {2: lib.mju_QCQP2, 3: lib.mju_QCQP3, 5: lib.mju_QCQP}[n]
    f.argtypes = [P, P, P, P, ctypes.c_double] + ([ctypes.c_int] if n == 5 else [])
    f.restype = ctypes.c_int
    r = np.random.default_rng(seed)
    out = []
    for _ in range(count):
        J = r.normal(size=(n, n + 2)) * 10.0 ** r.uniform(-1.5, 1.5, size=(n, 1))
        A = J @ J.T
        d = 10.0 ** r.uniform(-5, 0.3, size=n)
        rad = 10.0 ** r.uniform(-6, 3)
        # The free minimum, from well inside to far outside the ellipsoid.
        x = r.normal(size=n) * d * rad * 10.0 ** r.uniform(-1, 3)
        b = -A @ x
        res = np.zeros(n)
        q = lambda a: a.ctypes.data_as(P)
        A = np.ascontiguousarray(A)
        extra = (n,) if n == 5 else ()
        flag = f(q(res), q(A), q(b), q(d), rad, *extra)
        spread = 0.0
        for _ in range(6):
            E = 1 + 1e-15 * r.uniform(-1, 1, size=(n, n))
            A2 = np.ascontiguousarray(A * (E + E.T) / 2)
            b2 = b * (1 + 1e-15 * r.uniform(-1, 1, size=n))
            res2 = np.zeros(n)
            f(q(res2), q(A2), q(b2), q(d), rad, *extra)
            spread = max(spread, np.abs((res2 - res) / (d * rad)).max())
        out.append(np.concatenate([A.ravel(), b, d, [rad], res, [flag, spread]]))
    return np.array(out).ravel().tolist()
"""


def _solve[
    DT: DType, n: Int
](row: List[Float64], mut res: List[Float64]) -> Bool:
    var A = Array[Scalar[DT], n * n](fill=0)
    var b = Array[Scalar[DT], n](fill=0)
    var d = Array[Scalar[DT], n](fill=0)
    for i in range(n * n):
        A[i] = Scalar[DT](row[i])
    for i in range(n):
        b[i] = Scalar[DT](row[n * n + i])
        d[i] = Scalar[DT](row[n * n + n + i])
    var r = Scalar[DT](row[n * n + 2 * n])
    var act = False
    comptime if n == 2:
        var x0 = Scalar[DT](0)
        var x1 = Scalar[DT](0)
        act = mj_qcqp2[DT](
            x0, x1, rebind[Array[Scalar[DT], 4]](A),
            rebind[Array[Scalar[DT], 2]](b), rebind[Array[Scalar[DT], 2]](d), r,
        )
        res = [Float64(x0), Float64(x1)]
    elif n == 3:
        var x0 = Scalar[DT](0)
        var x1 = Scalar[DT](0)
        var x2 = Scalar[DT](0)
        act = mj_qcqp3[DT](
            x0, x1, x2, rebind[Array[Scalar[DT], 9]](A),
            rebind[Array[Scalar[DT], 3]](b), rebind[Array[Scalar[DT], 3]](d), r,
        )
        res = [Float64(x0), Float64(x1), Float64(x2)]
    else:
        var x = Array[Scalar[DT], 5](fill=0)
        act = mj_qcqp5[DT](
            x, rebind[Array[Scalar[DT], 25]](A),
            rebind[Array[Scalar[DT], 5]](b), rebind[Array[Scalar[DT], 5]](d), r,
        )
        res = List[Float64]()
        for i in range(5):
            res.append(Float64(x[i]))
    return act


def _run[n: Int]() raises:
    var py = Python.evaluate(HELPER, file=True)
    if Bool(py=py.VERSION < Python.tuple(4, 2)):
        print("  NOT COMPARED: this MuJoCo has the QCQP of before 4.2")
        return
    var flat = py.problems(n, N, 7 + n)
    comptime W = n * n + 3 * n + 3
    var flags = 0
    var wrong_flag = 0
    var worst = 0.0
    var far = 0
    var out32 = 0
    var zero32 = 0
    for k in range(N):
        var row = List[Float64](capacity=W)
        for i in range(W):
            row.append(Float64(py=flat[k * W + i]))
        var r = row[n * n + 2 * n]
        var x = List[Float64]()
        var act = _solve[DType.float64, n](row, x)
        var want = row[W - 2] != 0
        flags += 1 if want else 0
        wrong_flag += 1 if act != want else 0
        var err = 0.0
        for i in range(n):
            # In the ellipsoid's own units.
            var e = abs(x[i] - row[n * n + 2 * n + 1 + i])
            err = max(err, e / (row[n * n + n + i] * r))
        worst = max(worst, err)
        far += 1 if err > 1e-12 + 10 * row[W - 1] else 0

        var y = List[Float64]()
        var act32 = _solve[DType.float32, n](row, y)
        var s = 0.0
        for i in range(n):
            var u = y[i] / (row[n * n + n + i] * r)
            s += u * u
        zero32 += 1 if s == 0 else 0
        out32 += 1 if (not act32 and s > 1 + 1e-4) else 0
    print("  n =", n, "|", N, "problems,", flags, "constrained | other flag",
          wrong_flag, "| worst error, in radii", worst, "| further than ten spreads", far,
          "| float32: outside and"
          " not flagged", out32, ", refused as singular", zero32)
    assert_true(flags > N // 4 and flags < N - 500, "one side is hardly there")
    assert_true(wrong_flag == 0, String(wrong_flag) + " flags are not MuJoCo's")
    assert_true(far == 0, String(far) + " answers are not MuJoCo's")
    assert_true(worst < 1e-7, "an answer is " + String(worst) + " radii away")
    assert_true(out32 == 0, "float32 returns points outside as unconstrained")


def test_qcqp2() raises:
    _run[2]()


def test_qcqp3() raises:
    _run[3]()


def test_qcqp5() raises:
    _run[5]()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
