"""MuJoCo's CG preconditioner under `discrete` (`engine_metric.c`,
`effBlockApply` with the folded blocks of `mj_effPrecFold`).

Under `integrator="discrete"` MuJoCo's CG (`mj_solPrimal`, `flg_Newton = 0`)
preconditions with `P^-1`, not `Mtilde^-1`:

  * on the COVERED dofs, the three slides of each vertex of a flex whose
    stiffness MuJoCo assembles as a CSR (`effSimpleTriple`, `nefmdof`): a
    Jacobi diagonal, `1 / max(mjMINVAL, M_ii + efm_sdiag_i + fold_i + K_ii)`
    (`effInvertTripleDiag`), where `fold_i` sums `D J_i^2` over every
    constraint row with `D > 0`, active or satisfied, and over the metric's
    rank-one terms (tendon and actuator classes, which MuJoCo puts in
    `efm_sdiag` and this solver carries as rows);
  * on the other dofs, the backbone factor: `qH = M + efm_diag + diag of the
    tendon and actuator terms` (`mj_effUseQH`), solved with the covered dofs
    of the right-hand side zeroed. A 2D flex with bending only keeps no CSR
    (`nefmK = 0`): none of its dofs is covered and MuJoCo solves `M + K_bend`
    exactly on them (`efm0_L`), which is the sparse metric's own factor here.

Measured (`probe_fold.py` in the D4 notes): a towel with `elastic2d` both or
stretch has every vertex covered (`nefmdof` = vertices); bend alone none.

Host only: the CG mode is (`solve_newton[..., CG=True]` asserts the target).
"""

from std.math import max, sqrt

from ..constraints.contact_sides import ContactSides

comptime _MJ_MINVAL: Float64 = 1e-15


struct CGMetricPrec(Movable):
    """The preconditioner of one solve: built once before the iterations
    (the rows' `D` do not change during a solve), applied once per
    iteration."""

    var nv: Int
    var cov: List[Bool]
    var lfold: List[Float64]
    var uidx: List[Int]
    # the backbone's dense Cholesky factor over `uidx`, row-major, lower
    var lb: List[Float64]
    # the backbone is the sparse metric's factor (a flex is present)
    var sparse_backbone: Bool

    def __init__(out self):
        self.nv = 0
        self.cov = List[Bool]()
        self.lfold = List[Float64]()
        self.uidx = List[Int]()
        self.lb = List[Float64]()
        self.sparse_backbone = False

    def setup(
        mut self,
        nv: Int,
        mdiag: List[Float64],
        var cov: List[Bool],
        kdiag: List[Float64],
        fold: List[Float64],
        backbone: List[Float64],
        bdiag: List[Float64],
        sparse_backbone: Bool,
    ):
        """`mdiag`: M's diagonal; `cov`, `kdiag`: the covered dofs and the
        flex's diagonal of `Mtilde - M` on them (`metric_cover`); `fold`:
        `sum D J^2` over every row, constraint or metric, with `D > 0`;
        `backbone`: `M`, dense `nv x nv` (unread when `sparse_backbone`);
        `bdiag`: the metric rows' `sum D J^2` alone."""
        self.nv = nv
        self.cov = cov^
        self.sparse_backbone = sparse_backbone
        self.lfold = List[Float64](length=nv, fill=0.0)
        self.uidx = List[Int]()
        for i in range(nv):
            if self.cov[i]:
                # `effInvertTripleDiag`: (M_ii + efm_sdiag_i + fold_i) + K_ii
                var dg = mdiag[i] + fold[i]
                dg += kdiag[i]
                self.lfold[i] = 1.0 / max(_MJ_MINVAL, dg)
            else:
                self.uidx.append(i)
        var nu = len(self.uidx)
        self.lb = List[Float64]()
        if sparse_backbone or nu == 0:
            return
        # qH over the uncovered dofs, then its Cholesky factor (the dense
        # remedy of the rigid CG on a rank-deficient matrix: +1e-6)
        var a = List[Float64](length=nu * nu, fill=0.0)
        for r in range(nu):
            for c in range(nu):
                a[r * nu + c] = backbone[self.uidx[r] * nv + self.uidx[c]]
            a[r * nu + r] += bdiag[self.uidx[r]]
        if not _chol(a, self.lb, nu):
            for r in range(nu):
                a[r * nu + r] += 1e-6
            _ = _chol(a, self.lb, nu)

    def apply[
        SIDES: ContactSides
    ](self, sides: SIDES, g: List[Float64], mut x: List[Float64]):
        """`x = P^-1 g`."""
        var nv = self.nv
        x = List[Float64](length=nv, fill=0.0)
        var nu = len(self.uidx)
        if nu > 0:
            if self.sparse_backbone:
                # the covered dofs zeroed; the metric couples them with no
                # other dof, so the rest is the backbone's solve
                var r = List[Float64](length=nv, fill=0.0)
                for k in range(nu):
                    r[self.uidx[k]] = g[self.uidx[k]]
                var y = List[Float64]()
                sides.metric_solve(r, y)
                for k in range(nu):
                    x[self.uidx[k]] = y[self.uidx[k]]
            else:
                var y = List[Float64](length=nu, fill=0.0)
                for r in range(nu):
                    var s = g[self.uidx[r]]
                    for c in range(r):
                        s -= self.lb[r * nu + c] * y[c]
                    y[r] = s / self.lb[r * nu + r]
                var r2 = nu - 1
                while r2 >= 0:
                    var s = y[r2]
                    for c in range(r2 + 1, nu):
                        s -= self.lb[c * nu + r2] * y[c]
                    y[r2] = s / self.lb[r2 * nu + r2]
                    r2 -= 1
                for k in range(nu):
                    x[self.uidx[k]] = y[k]
        for i in range(nv):
            if self.cov[i]:
                x[i] = g[i] * self.lfold[i]


def _chol(a: List[Float64], mut l: List[Float64], n: Int) -> Bool:
    """Dense lower Cholesky, row-major; False on a non-positive pivot."""
    l = List[Float64](length=n * n, fill=0.0)
    for j in range(n):
        var s = a[j * n + j]
        for k in range(j):
            s -= l[j * n + k] * l[j * n + k]
        if not (s > 0.0):
            return False
        var d = sqrt(s)
        l[j * n + j] = d
        for i in range(j + 1, n):
            var t = a[i * n + j]
            for k in range(j):
                t -= l[i * n + k] * l[j * n + k]
            l[i * n + j] = t / d
    return True
