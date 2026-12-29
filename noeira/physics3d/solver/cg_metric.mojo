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
    of the right-hand side zeroed.

  * since MuJoCo 4.2, beside covered dofs: a kinematic tree with none of its
    own, of `TREE_BLK_MAX` dofs or fewer, that some row touches, has the
    dense Cholesky factor of its own block of `Mtilde + J'DJ` instead of the
    backbone (`effPrecFoldTreeBlocks`): a box resting on a towel. A block
    that does not factor falls back to the backbone.

A towel has every vertex covered whatever its `elastic2d`. Until MuJoCo 4.2 a
flex with bending only had none: its stiffness was constant, factored once.

Host only: the CG mode is (`solve_newton[..., CG=True]` asserts the target).
"""

from std.math import max, sqrt

from ..constraints.contact_sides import ContactSides

comptime _MJ_MINVAL: Float64 = 1e-15
# `EFF_TREE_BLK_MAX`, `EFF_TREE_BLK_CAP`
comptime TREE_BLK_MAX = 36
comptime TREE_BLK_CAP = 16384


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
    # the uncovered trees' blocks: a dof's block (-1: none), each block's
    # first dof, size and start in `blk` (row-major, lower)
    var dof_blk: List[Int]
    var blk_dof: List[Int]
    var blk_n: List[Int]
    var blk_at: List[Int]
    var blk: List[Float64]

    def __init__(out self):
        self.nv = 0
        self.cov = List[Bool]()
        self.lfold = List[Float64]()
        self.uidx = List[Int]()
        self.lb = List[Float64]()
        self.sparse_backbone = False
        self.dof_blk = List[Int]()
        self.blk_dof = List[Int]()
        self.blk_n = List[Int]()
        self.blk_at = List[Int]()
        self.blk = List[Float64]()

    def blocks_begin(
        mut self, nv: Int, cov: List[Bool], parent: List[Int], m: List[Float64]
    ):
        """The blocks of the trees with no covered dof, holding `M`. `parent`:
        a dof's parent dof, or -1; `m`: `M`, dense, its lower triangle. None
        when no dof is covered (`mj_effFoldDiagSize`)."""
        self.dof_blk = List[Int](length=nv, fill=-1)
        var any_cov = False
        for i in range(nv):
            any_cov = any_cov or cov[i]
        if not any_cov:
            return
        var used = 0
        var g0 = 0
        while g0 < nv:
            # a tree's dofs are contiguous, its first the only one with no
            # parent
            var g1 = g0 + 1
            while g1 < nv and parent[g1] >= 0:
                g1 += 1
            var n = g1 - g0
            var covered = False
            for i in range(g0, g1):
                covered = covered or cov[i]
            if not covered and n <= TREE_BLK_MAX and used + 2 + n * n <= TREE_BLK_CAP:
                used += 2 + n * n
                for i in range(g0, g1):
                    self.dof_blk[i] = len(self.blk_dof)
                self.blk_dof.append(g0)
                self.blk_n.append(n)
                self.blk_at.append(len(self.blk))
                for r in range(n):
                    for c in range(n):
                        self.blk.append(m[(g0 + r) * nv + g0 + c] if c <= r else 0.0)
            g0 = g1

    def blocks_row(mut self, d: Float64, ix: List[Int], jv: List[Float64]):
        """A row's `D J'J` within each block (`effAccumRowToBlocks`). `ix`,
        ascending: the row's dofs that are in a block."""
        for a in range(len(ix)):
            var b = self.dof_blk[ix[a]]
            var n = self.blk_n[b]
            var ra = ix[a] - self.blk_dof[b]
            var s = d * jv[a]
            for k in range(a + 1):
                if self.dof_blk[ix[k]] == b:
                    self.blk[self.blk_at[b] + ra * n + ix[k] - self.blk_dof[b]] += s * jv[k]

    def _blocks_factor(mut self, fold: List[Float64]):
        """Factors each block in place; an untouched one, or one that has no
        factor, is dropped."""
        for b in range(len(self.blk_dof)):
            var g0 = self.blk_dof[b]
            var n = self.blk_n[b]
            var touched = False
            for i in range(g0, g0 + n):
                touched = touched or fold[i] > 0.0
            var ok = False
            if touched:
                var a = List[Float64](length=n * n, fill=0.0)
                for k in range(n * n):
                    a[k] = self.blk[self.blk_at[b] + k]
                var l = List[Float64]()
                ok = _chol(a, l, n, _MJ_MINVAL)
                if ok:
                    for k in range(n * n):
                        self.blk[self.blk_at[b] + k] = l[k]
            if not ok:
                for i in range(g0, g0 + n):
                    self.dof_blk[i] = -1
                self.blk_n[b] = 0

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
        """After `blocks_begin` and a `blocks_row` for each row. `mdiag`: M's
        diagonal; `cov`, `kdiag`: the covered dofs and the
        flex's diagonal of `Mtilde - M` on them (`metric_cover`); `fold`:
        `sum D J^2` over every row, constraint or metric, with `D > 0`;
        `backbone`: `M`, dense `nv x nv` (unread when `sparse_backbone`);
        `bdiag`: the metric rows' `sum D J^2` alone."""
        self.nv = nv
        self._blocks_factor(fold)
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
                if self.dof_blk[i] < 0:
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
        for b in range(len(self.blk_dof)):
            var n = self.blk_n[b]
            var g0 = self.blk_dof[b]
            var at = self.blk_at[b]
            for i in range(n):
                var s = g[g0 + i]
                for j in range(i):
                    s -= self.blk[at + i * n + j] * x[g0 + j]
                x[g0 + i] = s / self.blk[at + i * n + i]
            for i in range(n - 1, -1, -1):
                var s = x[g0 + i]
                for j in range(i + 1, n):
                    s -= self.blk[at + j * n + i] * x[g0 + j]
                x[g0 + i] = s / self.blk[at + i * n + i]
        for i in range(nv):
            if self.cov[i]:
                x[i] = g[i] * self.lfold[i]


def _chol(
    a: List[Float64], mut l: List[Float64], n: Int, floor: Float64 = 0.0
) -> Bool:
    """Dense lower Cholesky, row-major; False on a pivot that is not above
    `floor`."""
    l = List[Float64](length=n * n, fill=0.0)
    for j in range(n):
        var s = a[j * n + j]
        for k in range(j):
            s -= l[j * n + k] * l[j * n + k]
        if not (s > floor):
            return False
        var d = sqrt(s)
        l[j * n + j] = d
        for i in range(j + 1, n):
            var t = a[i * n + j]
            for k in range(j):
                t -= l[i * n + k] * l[j * n + k]
            l[i * n + j] = t / d
    return True
