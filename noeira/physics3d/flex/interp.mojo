"""The passive force of an INTERPOLATED flex, on the host, not yet wired.

MuJoCo's `<flexcomp dof="trilinear">` (or `"quadratic"`) is a soft solid whose
degrees of freedom are not its vertices but the nodes of a small lattice: 8
nodes for one trilinear cell, 27 for one quadratic cell, each node a body on
three slide joints. The hundreds of vertices and tetrahedra the model also
carries are interpolated from the nodes and exist for collision and drawing.
The elasticity acts on the nodes, cell by cell, through a constant stiffness
matrix applied in a frame that turns with the cell.

This file is `mj_flexPassiveInterp` (engine_passive.c) for volume cells, with
its helpers `mju_flexGatherCellState`, `flexInterpRotation`, `mju_defGradient`
(engine_util_misc.c) and `mju_mat2Rot` (engine_util_spatial.c), MuJoCo 4.2.

THE RULE, per cell:

  1. Gather the cell's nodes: world positions `x`, world velocities `v`, rest
     positions `x0`. Node order is x major, then y, then z.
  2. `F[r][c] = sum_n x_n[r] * dN_n/dxi_c` at the cell centre, each COLUMN
     divided by the cell's rest extent along that axis.
  3. `q = mat2rot(F)` started from the identity, then conjugated: `q` takes
     the world to the cell's corotated frame.
  4. `f = K (q x - x0)`, `g = K (q v)`, both rotated back and added to the
     nodes. `K` is `flex_stiffness`, which holds MINUS the stiffness: the
     products are forces as they stand. `g` is scaled by `flex_damping` once,
     after the cells.

⚠⚠ THE ROTATION IS MuJoCo 4.2's ITERATION (`mat2rot`): Newton steps on the
rotations, the last one applied before the exit, so the result is the closest
rotation to round-off. Before 4.2 it was Mueller, Bender, Chentanez and
Macklin's (2016) alone, stopped at a step of 1e-9 and left there: 0 to 27
iterations on rollouts of four models, and a force that agreed with a better
rotation to 1e-9 of itself and no further. Neither release's iterate is the
other's at round-off.

THE VERTICES are a fixed map of the nodes (`flex_interp_vertices`, MuJoCo's
`mj_flexInterpVert`): each vertex has coordinates in `[0, 1]^3` over the
lattice and the cell the compiler assigned it; its position is the cell's
shape functions at those coordinates applied to the cell's nodes.

NOT HERE: shell mode (`flex_interp < 0`, the boundary faces of the lattice),
plasticity (`flex_plasticadr`), and the two early returns of the caller
(`flex_edgeequality == 3`, no stiffness at all). The mapping of the node
forces to degrees of freedom is the caller's too: for a centred flex it is
the node body's three slide dofs.

Gate: `tests/physics3d/test_flex_interp_passive_vs_mujoco.mojo`. Its 29
mutations: 26 red, 3 equivalent (the stiffness read transposed, it is
symmetric; an empty cell computed, its matrix is zero; a vertex in its own
cell not clipped to it, its coordinates are inside).
"""

from std.math import sqrt, sin, cos, floor

from ..model.inertia_from_geom import eig3_symmetric

comptime FLEX_MINVAL: Float64 = 1e-15
"""`mjMINVAL`."""

comptime MAT2ROT_MAX_ITER: Int = 500


comptime MAT2ROT_EPS: Float64 = 1e-9
"""`kRotEps`: the step under which the iteration ends, and the relative
threshold of its positive-definiteness test."""

comptime MAT2ROT_MAX_NEWTON: Float64 = 1.5
"""`kMaxNewtonAngle`: a longer Newton step is replaced by Mueller's."""

comptime MAT2ROT_TAYLOR: Float64 = 0.2
"""`kTaylorAngle`: a shorter step takes its sine and cosine from a series."""


# ── a portable sine and cosine (`mat2rot[..., PORTABLE_TRIG=True]`) ─────
# The device has no float64 `sin`/`cos` on NVIDIA (the standard library
# refuses them) and its float32 ones are `sin.approx`. These are FreeBSD's
# (fdlibm's) `__kernel_sin` / `__kernel_cos` on [-pi/4, pi/4], after a
# reduction by pi/2 in two parts (`pio2_1`, `pio2_1t`): within one ulp of
# the true value for the arguments `mat2rot` takes (half an angle, a few
# radians at most), which is what a libm returns too, so the rotation is
# the host's to an ulp or two and its iterate the same.

comptime _S1: Float64 = -1.66666666666666324348e-01
comptime _S2: Float64 = 8.33333333332248946124e-03
comptime _S3: Float64 = -1.98412698298579493134e-04
comptime _S4: Float64 = 2.75573137070700676789e-06
comptime _S5: Float64 = -2.50507602534068634195e-08
comptime _S6: Float64 = 1.58969099521155010221e-10
comptime _C1: Float64 = 4.16666666666666019037e-02
comptime _C2: Float64 = -1.38888888888741095749e-03
comptime _C3: Float64 = 2.48015872894767294178e-05
comptime _C4: Float64 = -2.75573143513906633035e-07
comptime _C5: Float64 = 2.08757232129817482790e-09
comptime _C6: Float64 = -1.13596475577881948265e-11
comptime _INVPIO2: Float64 = 6.36619772367581382433e-01
comptime _PIO2_1: Float64 = 1.57079632673412561417e00
comptime _PIO2_1T: Float64 = 6.07710050650619224932e-11
comptime _PIO4: Float64 = 7.85398163397448278999e-01


@always_inline
def _ksin(x: Float64, y: Float64, iy: Bool) -> Float64:
    """`__kernel_sin(x, y, iy)` on [-pi/4, pi/4], `y` the tail of `x`."""
    var z = x * x
    var w = z * z
    var r = _S2 + z * (_S3 + z * _S4) + z * w * (_S5 + z * _S6)
    var v = z * x
    if not iy:
        return x + v * (_S1 + z * r)
    return x - ((z * (0.5 * y - v * r) - y) - v * _S1)


@always_inline
def _kcos(x: Float64, y: Float64) -> Float64:
    """`__kernel_cos(x, y)` on [-pi/4, pi/4]."""
    var z = x * x
    var w = z * z
    var r = z * (_C1 + z * (_C2 + z * _C3)) + w * w * (_C4 + z * (_C5 + z * _C6))
    var hz = 0.5 * z
    var ww = 1.0 - hz
    return ww + (((1.0 - ww) - hz) + (z * r - x * y))


def portable_sin_cos(x: Float64) -> Tuple[Float64, Float64]:
    """`(sin x, cos x)` by fdlibm's kernels, for |x| up to about 1e5."""
    var ax = x if x >= 0.0 else -x
    if ax <= _PIO4:
        return (_ksin(x, 0.0, False), _kcos(x, 0.0))
    var xq = x * _INVPIO2
    var n = Int(xq + 0.5) if xq >= 0.0 else -Int(-xq + 0.5)
    var dn = Float64(n)
    var r = x - dn * _PIO2_1
    var w = dn * _PIO2_1T
    var y0 = r - w
    var y1 = (r - y0) - w
    var sn = _ksin(y0, y1, True)
    var cs = _kcos(y0, y1)
    var q = n & 3
    if q == 0:
        return (sn, cs)
    if q == 1:
        return (cs, -sn)
    if q == 2:
        return (-sn, -cs)
    return (-cs, sn)


@always_inline
def _abs[DTYPE: DType](x: Scalar[DTYPE]) -> Scalar[DTYPE]:
    if x < Scalar[DTYPE](0):
        return -x
    return x


def flex_phi[DTYPE: DType](s: Scalar[DTYPE], i: Int, order: Int) -> Scalar[DTYPE]:
    """`mju_flexPhi`: the 1D shape function of node `i`, order 1 or 2."""
    if order == 1:
        if i == 0:
            return Scalar[DTYPE](1) - s
        return s
    if i == 0:
        return Scalar[DTYPE](2) * s * s - Scalar[DTYPE](3) * s + Scalar[DTYPE](1)
    if i == 1:
        return Scalar[DTYPE](4) * (s - s * s)
    return Scalar[DTYPE](2) * s * s - s


def flex_dphi[DTYPE: DType](s: Scalar[DTYPE], i: Int, order: Int) -> Scalar[DTYPE]:
    """`mju_flexDphi`: its derivative."""
    if order == 1:
        if i == 0:
            return Scalar[DTYPE](-1)
        return Scalar[DTYPE](1)
    if i == 0:
        return Scalar[DTYPE](4) * s - Scalar[DTYPE](3)
    if i == 1:
        return Scalar[DTYPE](4) * (Scalar[DTYPE](1) - Scalar[DTYPE](2) * s)
    return Scalar[DTYPE](4) * s - Scalar[DTYPE](1)


def quat_to_mat9[DTYPE: DType](
    q: Array[Scalar[DTYPE], 4]
) -> Array[Scalar[DTYPE], 9]:
    """`mju_quat2Mat`, quaternion `(w, x, y, z)`, row-major result."""
    var r = Array[Scalar[DTYPE], 9](fill=Scalar[DTYPE](0))
    var q00 = q[0] * q[0]
    var q01 = q[0] * q[1]
    var q02 = q[0] * q[2]
    var q03 = q[0] * q[3]
    var q11 = q[1] * q[1]
    var q12 = q[1] * q[2]
    var q13 = q[1] * q[3]
    var q22 = q[2] * q[2]
    var q23 = q[2] * q[3]
    var q33 = q[3] * q[3]
    comptime TWO = Scalar[DTYPE](2)
    r[0] = q00 + q11 - q22 - q33
    r[4] = q00 - q11 + q22 - q33
    r[8] = q00 - q11 - q22 + q33
    r[1] = TWO * (q12 - q03)
    r[2] = TWO * (q13 + q02)
    r[3] = TWO * (q12 + q03)
    r[5] = TWO * (q23 - q01)
    r[6] = TWO * (q13 - q02)
    r[7] = TWO * (q23 + q01)
    return r^


@always_inline
def _turn(
    mut q: Array[Float64, 4], r0: Float64, r1: Float64, r2: Float64, r3: Float64
):
    """`mat2Rot_mulQuatNorm`: `q` times (r0, r1, r2, r3), normalized."""
    var n0 = q[0] * r0 - q[1] * r1 - q[2] * r2 - q[3] * r3
    var n1 = q[0] * r1 + q[1] * r0 + q[2] * r3 - q[3] * r2
    var n2 = q[0] * r2 - q[1] * r3 + q[2] * r0 + q[3] * r1
    var n3 = q[0] * r3 + q[1] * r2 - q[2] * r1 + q[3] * r0
    var inv = 1.0 / sqrt(n0 * n0 + n1 * n1 + n2 * n2 + n3 * n3)
    q[0] = n0 * inv
    q[1] = n1 * inv
    q[2] = n2 * inv
    q[3] = n3 * inv


@always_inline
def _newton_step(
    mut w: Array[Float64, 3], s: Array[Float64, 6], g: Array[Float64, 3]
) -> Bool:
    """`mat2Rot_solveSPD3`: `(tr(S) I - S) w = g`, `s` the diagonal of `S`
    then its 01, 02, 12; False when the matrix is not positive definite."""
    var h00 = s[1] + s[2]
    var h11 = s[0] + s[2]
    var h22 = s[0] + s[1]
    var h01 = -s[3]
    var h02 = -s[4]
    var h12 = -s[5]
    var c00 = h11 * h22 - h12 * h12
    var c01 = h02 * h12 - h01 * h22
    var c02 = h01 * h12 - h02 * h11
    var det = h00 * c00 + h01 * c01 + h02 * c02
    var scale = (
        _abs[DType.float64](s[0]) + _abs[DType.float64](s[1])
        + _abs[DType.float64](s[2]) + FLEX_MINVAL
    )
    var tol = MAT2ROT_EPS * scale
    var tol2 = tol * scale
    var tol3 = tol2 * scale
    var ok = h00 > tol and (h00 * h11 - h01 * h01) > tol2 and det > tol3
    if ok:
        var c11 = h00 * h22 - h02 * h02
        var c12 = h01 * h02 - h00 * h12
        var c22 = h00 * h11 - h01 * h01
        var inv = 1.0 / det
        w[0] = (c00 * g[0] + c01 * g[1] + c02 * g[2]) * inv
        w[1] = (c01 * g[0] + c11 * g[1] + c12 * g[2]) * inv
        w[2] = (c02 * g[0] + c12 * g[1] + c22 * g[2]) * inv
    return ok


def mat2rot[DTYPE: DType, PORTABLE_TRIG: Bool = False](
    mat: Array[Scalar[DTYPE], 9],
    mut quat: Array[Scalar[DTYPE], 4],
) -> Int:
    """`mju_mat2Rot` (MuJoCo 4.2): the rotation closest to a 3x3 matrix, by
    iteration.

    `mat` is row-major, `quat` is `(w, x, y, z)` and is BOTH the starting
    point and the result (MuJoCo's callers pass the identity). Returns the
    number of iterations, as MuJoCo does. `PORTABLE_TRIG` takes the
    half-angle's sine and cosine from `portable_sin_cos` rather than the
    standard library's: the device's choice.

    A step is Newton's on the rotations, for the maximum of `tr(R'M)`: with
    `S = sym(R'M)`, `(tr(S) I - S) w = g`, where that matrix is positive
    definite and the step below 1.5 rad; elsewhere the step of Mueller et al.,
    `g / |tr(S)|`. Below 1e-9 the last Newton step is applied and the iteration
    ends. A stationary point that is not the maximum (the matrix is half a turn
    away, for one) is left by half a turn about the top eigenvector of `S`.

    ⚠ In float64 whatever `DTYPE` is, as MuJoCo's single-precision build: in
    float32 the 3x3 solve loses its digits and the iteration stalls.
    """
    comptime assert (
        DTYPE.is_floating_point()
    ), "DTYPE must be a floating point type"
    comptime F = DType.float64
    comptime TURN_EIG_EPS: Float64 = 1e-6 if DTYPE == DType.float32 else 1e-9
    var M = Array[Float64, 9](fill=0.0)
    for i in range(9):
        M[i] = Float64(mat[i])
    var q = Array[Float64, 4](fill=0.0)
    for i in range(4):
        q[i] = Float64(quat[i])
    var qn = sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
    if qn < FLEX_MINVAL:
        q[0] = 1.0
        q[1] = 0.0
        q[2] = 0.0
        q[3] = 0.0
    else:
        var inv = 1.0 / qn
        for i in range(4):
            q[i] = q[i] * inv

    var it = 0
    var done = False
    while it < MAT2ROT_MAX_ITER and not done:
        var R = quat_to_mat9[F](q)
        var A = Array[Float64, 9](fill=0.0)
        for i in range(3):
            for j in range(3):
                A[3 * i + j] = (
                    R[i] * M[j] + R[3 + i] * M[3 + j] + R[6 + i] * M[6 + j]
                )
        var g = Array[Float64, 3](fill=0.0)
        g[0] = A[7] - A[5]
        g[1] = A[2] - A[6]
        g[2] = A[3] - A[1]
        var s = Array[Float64, 6](fill=0.0)
        s[0] = A[0]
        s[1] = A[4]
        s[2] = A[8]
        s[3] = 0.5 * (A[1] + A[3])
        s[4] = 0.5 * (A[2] + A[6])
        s[5] = 0.5 * (A[5] + A[7])
        var trace = s[0] + s[1] + s[2]
        var inv_tr = 1.0 / (_abs[F](trace) + FLEX_MINVAL)

        var w = Array[Float64, 3](fill=0.0)
        var newton = _newton_step(w, s, g)
        var w2 = w[0] * w[0] + w[1] * w[1] + w[2] * w[2]
        var turned = False
        if newton and w2 < MAT2ROT_EPS * MAT2ROT_EPS:
            if w2 > 0.0:
                _turn(q, 1.0, 0.5 * w[0], 0.5 * w[1], 0.5 * w[2])
            done = True
        elif not newton or w2 > MAT2ROT_MAX_NEWTON * MAT2ROT_MAX_NEWTON:
            for i in range(3):
                w[i] = g[i] * inv_tr
            w2 = w[0] * w[0] + w[1] * w[1] + w[2] * w[2]
            if not newton and w2 < MAT2ROT_EPS * MAT2ROT_EPS:
                # `mju_eig3`: eigenvalues decreasing, the frame as a quaternion
                var e = eig3_symmetric[F](s)
                var top = e[0]
                if top <= trace + TURN_EIG_EPS * (
                    _abs[F](top) + _abs[F](trace) + FLEX_MINVAL
                ):
                    done = True
                else:
                    # the top eigenvector is the frame's first column
                    var eq = Array[Float64, 4](fill=0.0)
                    eq[0] = e[6]
                    eq[1] = e[3]
                    eq[2] = e[4]
                    eq[3] = e[5]
                    var ev = quat_to_mat9[F](eq)
                    _turn(q, 0.0, ev[0], ev[3], ev[6])
                    turned = True
        if not done:
            if not turned:
                var cw: Float64
                var sw: Float64
                if w2 < MAT2ROT_TAYLOR * MAT2ROT_TAYLOR:
                    cw = 1.0 - w2 * (0.125 - w2 * ((1.0 / 384.0) - w2 * (1.0 / 46080.0)))
                    sw = 0.5 - w2 * (
                        (1.0 / 48.0) - w2 * ((1.0 / 3840.0) - w2 * (1.0 / 645120.0))
                    )
                else:
                    var wn = sqrt(w2)
                    comptime if PORTABLE_TRIG:
                        var sc = portable_sin_cos(0.5 * wn)
                        cw = sc[1]
                        sw = sc[0] / wn
                    else:
                        cw = cos(0.5 * wn)
                        sw = sin(0.5 * wn) / wn
                _turn(q, cw, w[0] * sw, w[1] * sw, w[2] * sw)
            it += 1
    for i in range(4):
        quat[i] = Scalar[DTYPE](q[i])
    return it


struct FlexInterp[DTYPE: DType](Copyable, Movable):
    """One interpolated volume flex, as the passive force needs it.

    `order` is `flex_interp` (1 trilinear, 2 quadratic), `cx cy cz` are
    `flex_cellnum`. The lattice has `(cx*order+1) (cy*order+1) (cz*order+1)`
    nodes, node `(i, j, k)` at index `i*ny*nz + j*nz + k`. `node0` is
    `flex_node0` (3 per node), `stiffness` is `flex_stiffness`: one
    `(3*npe) x (3*npe)` matrix per cell, row-major, cell `(ci, cj, ck)` at
    index `ci*cy*cz + cj*cz + ck`, holding MINUS the stiffness.
    """

    var order: Int
    var cx: Int
    var cy: Int
    var cz: Int
    var damping: Scalar[Self.DTYPE]
    var node0: List[Scalar[Self.DTYPE]]
    var stiffness: List[Scalar[Self.DTYPE]]
    # each cell's emptiness (`flex_cellempty`): its matrix is zero
    var empty: List[Bool]

    def __init__(
        out self,
        order: Int,
        cx: Int,
        cy: Int,
        cz: Int,
        damping: Scalar[Self.DTYPE],
        var node0: List[Scalar[Self.DTYPE]],
        var stiffness: List[Scalar[Self.DTYPE]],
    ):
        self.order = order
        self.cx = cx
        self.cy = cy
        self.cz = cz
        self.damping = damping
        self.node0 = node0^
        self.stiffness = stiffness^
        var side = 3 * (order + 1) * (order + 1) * (order + 1)
        self.empty = List[Bool]()
        for c in range(cx * cy * cz):
            self.empty.append(self.stiffness[c * side * side] == Scalar[Self.DTYPE](0))

    def nodes_per_cell(self) -> Int:
        return (self.order + 1) * (self.order + 1) * (self.order + 1)

    def node_count(self) -> Int:
        return (
            (self.cx * self.order + 1)
            * (self.cy * self.order + 1)
            * (self.cz * self.order + 1)
        )

    def cell_count(self) -> Int:
        return self.cx * self.cy * self.cz


def flex_cell_rotation[DTYPE: DType](
    order: Int,
    xe: List[Scalar[DTYPE]],
    dref: Array[Scalar[DTYPE], 3],
    mut iters: Int,
) -> Array[Scalar[DTYPE], 4]:
    """`flexInterpRotation` at the cell centre: the quaternion `(w, x, y, z)`
    that takes the WORLD to the cell's corotated frame.

    `xe` holds the cell's node positions, 3 per node, in the cell's node
    order; `dref` is the cell's rest extent along each axis.
    """
    comptime ZERO = Scalar[DTYPE](0)
    comptime P = Scalar[DTYPE](0.5)
    var mat = Array[Scalar[DTYPE], 9](fill=ZERO)
    var n = 0
    for i in range(order + 1):
        for j in range(order + 1):
            for k in range(order + 1):
                var g0 = (
                    flex_dphi[DTYPE](P, i, order)
                    * flex_phi[DTYPE](P, j, order)
                    * flex_phi[DTYPE](P, k, order)
                )
                var g1 = (
                    flex_phi[DTYPE](P, i, order)
                    * flex_dphi[DTYPE](P, j, order)
                    * flex_phi[DTYPE](P, k, order)
                )
                var g2 = (
                    flex_phi[DTYPE](P, i, order)
                    * flex_phi[DTYPE](P, j, order)
                    * flex_dphi[DTYPE](P, k, order)
                )
                for r in range(3):
                    var x = xe[3 * n + r]
                    mat[3 * r + 0] += x * g0
                    mat[3 * r + 1] += x * g1
                    mat[3 * r + 2] += x * g2
                n += 1
    for c in range(3):
        if dref[c] > Scalar[DTYPE](FLEX_MINVAL):
            var inv = Scalar[DTYPE](1) / dref[c]
            mat[c] = mat[c] * inv
            mat[3 + c] = mat[3 + c] * inv
            mat[6 + c] = mat[6 + c] * inv
    var q = Array[Scalar[DTYPE], 4](fill=ZERO)
    q[0] = Scalar[DTYPE](1)
    iters = mat2rot[DTYPE](mat, q)
    # `mju_negQuat`
    q[1] = -q[1]
    q[2] = -q[2]
    q[3] = -q[3]
    return q^


def flex_interp_passive[DTYPE: DType](
    flex: FlexInterp[DTYPE],
    xpos: List[Scalar[DTYPE]],
    vel: List[Scalar[DTYPE]],
    mut frc: List[Scalar[DTYPE]],
    mut dmp: List[Scalar[DTYPE]],
) -> Int:
    """`mj_flexPassiveInterp`, volume cells: the elastic force `frc` and the
    damping force `dmp` on every node, in the world frame, 3 per node.

    `xpos` and `vel` are the nodes' world positions and velocities. `frc` and
    `dmp` are OVERWRITTEN and must hold `3 * node_count()` values. Returns
    the largest number of rotation iterations any cell took.
    """
    comptime ZERO = Scalar[DTYPE](0)
    var order = flex.order
    var npe = flex.nodes_per_cell()
    var nd = 3 * npe
    var nn = flex.node_count()
    var ny = flex.cy * order + 1
    var nz = flex.cz * order + 1
    for i in range(3 * nn):
        frc[i] = ZERO
        dmp[i] = ZERO

    var xe = List[Scalar[DTYPE]](length=nd, fill=ZERO)
    var ve = List[Scalar[DTYPE]](length=nd, fill=ZERO)
    var de = List[Scalar[DTYPE]](length=nd, fill=ZERO)
    var idx = List[Int](length=npe, fill=0)
    var worst_iters = 0

    for fe in range(flex.cell_count()):
        var k0 = fe * nd * nd
        # an empty cell (the body does not reach it) has no stiffness
        if flex.stiffness[k0] != ZERO:
            var ci = fe // (flex.cy * flex.cz)
            var cj = (fe // flex.cz) % flex.cy
            var ck = fe % flex.cz
            var local = 0
            for li in range(order + 1):
                for lj in range(order + 1):
                    for lk in range(order + 1):
                        var g = (
                            (ci * order + li) * ny * nz
                            + (cj * order + lj) * nz
                            + (ck * order + lk)
                        )
                        idx[local] = g
                        for r in range(3):
                            xe[3 * local + r] = xpos[3 * g + r]
                            ve[3 * local + r] = vel[3 * g + r]
                        local += 1
            var g_lo = (ci * order) * ny * nz + (cj * order) * nz + ck * order
            var g_hi = (
                ((ci + 1) * order) * ny * nz
                + ((cj + 1) * order) * nz
                + (ck + 1) * order
            )
            var dref = Array[Scalar[DTYPE], 3](fill=ZERO)
            for r in range(3):
                dref[r] = flex.node0[3 * g_hi + r] - flex.node0[3 * g_lo + r]

            var iters = 0
            var q = flex_cell_rotation[DTYPE](order, xe, dref, iters)
            if iters > worst_iters:
                worst_iters = iters
            var rm = quat_to_mat9[DTYPE](q)

            # into the corotated frame: positions become displacements
            for n in range(npe):
                var px = xe[3 * n]
                var py = xe[3 * n + 1]
                var pz = xe[3 * n + 2]
                var vx = ve[3 * n]
                var vy = ve[3 * n + 1]
                var vz = ve[3 * n + 2]
                var g = idx[n]
                for r in range(3):
                    de[3 * n + r] = (
                        rm[3 * r] * px + rm[3 * r + 1] * py + rm[3 * r + 2] * pz
                        - flex.node0[3 * g + r]
                    )
                    ve[3 * n + r] = (
                        rm[3 * r] * vx + rm[3 * r + 1] * vy + rm[3 * r + 2] * vz
                    )

            # K times displacement and K times velocity, rotated back (the transpose)
            for n in range(npe):
                var fs0 = ZERO
                var fs1 = ZERO
                var fs2 = ZERO
                var fd0 = ZERO
                var fd1 = ZERO
                var fd2 = ZERO
                for col in range(nd):
                    var d_c = de[col]
                    var v_c = ve[col]
                    var ka = flex.stiffness[k0 + (3 * n) * nd + col]
                    var kb = flex.stiffness[k0 + (3 * n + 1) * nd + col]
                    var kc = flex.stiffness[k0 + (3 * n + 2) * nd + col]
                    fs0 += ka * d_c
                    fs1 += kb * d_c
                    fs2 += kc * d_c
                    fd0 += ka * v_c
                    fd1 += kb * v_c
                    fd2 += kc * v_c
                var g = idx[n]
                for r in range(3):
                    frc[3 * g + r] += (
                        rm[r] * fs0 + rm[3 + r] * fs1 + rm[6 + r] * fs2
                    )
                    dmp[3 * g + r] += (
                        rm[r] * fd0 + rm[3 + r] * fd1 + rm[6 + r] * fd2
                    )

    for i in range(3 * nn):
        dmp[i] = dmp[i] * flex.damping
    return worst_iters


comptime FLEX_MAX_EXTRAP: Float64 = 0.02
"""`kMaxExtrap` of `mju_cellLookup`: how far outside its cell a vertex that
the compiler assigned to a neighbouring cell may be evaluated."""


def flex_active_cell[DTYPE: DType](
    coord: Array[Scalar[DTYPE], 3], cx: Int, cy: Int, cz: Int, empty: List[Bool],
) -> Int:
    """`mju_flexActiveCell` (MuJoCo 4.2): the cell that carries the point of
    rest coordinates `coord`, its own unless that one is empty, then the
    nearest that is not (the first of several). `empty` may have no entries:
    no cell is empty."""
    comptime S = Scalar[DTYPE]
    var u = Array[S, 3](fill=S(0))
    u[0] = coord[0] * S(cx)
    u[1] = coord[1] * S(cy)
    u[2] = coord[2] * S(cz)
    var ci = max(0, min(cx - 1, Int(floor(u[0]))))
    var cj = max(0, min(cy - 1, Int(floor(u[1]))))
    var ck = max(0, min(cz - 1, Int(floor(u[2]))))
    var cell = ci * cy * cz + cj * cz + ck
    if len(empty) == 0 or not empty[cell]:
        return cell
    var best = S(1e10)
    for i in range(cx):
        var dx = u[0] - max(S(i), min(S(i + 1), u[0]))
        for j in range(cy):
            var dy = u[1] - max(S(j), min(S(j + 1), u[1]))
            for k in range(cz):
                var c = i * cy * cz + j * cz + k
                if empty[c]:
                    continue
                var dz = u[2] - max(S(k), min(S(k + 1), u[2]))
                var dist2 = dx * dx + dy * dy + dz * dz
                if dist2 < best:
                    best = dist2
                    cell = c
    return cell


def flex_cell_lookup[DTYPE: DType](
    coord: Array[Scalar[DTYPE], 3],
    cx: Int,
    cy: Int,
    cz: Int,
    order: Int,
    cell: Int,
    mut local: Array[Scalar[DTYPE], 3],
    mut idx: List[Int],
):
    """`mju_cellLookup`: the cell of a point given by its coordinates in
    `[0, 1]^3` over the whole lattice, its coordinates inside that cell, and
    the cell's `(order+1)^3` node indices.

    `cell` is the cell the compiler assigned (`flex_vertcell`), or -1. When it
    is not the cell the coordinates fall in, the point is evaluated in the
    ASSIGNED cell, outside it by at most 0.02: the compiler does that to a
    vertex whose own cell is empty.
    """
    comptime ZERO = Scalar[DTYPE](0)
    comptime ONE = Scalar[DTYPE](1)
    var ci = Int(floor(coord[0] * Scalar[DTYPE](cx)))
    var cj = Int(floor(coord[1] * Scalar[DTYPE](cy)))
    var ck = Int(floor(coord[2] * Scalar[DTYPE](cz)))
    if ci > cx - 1:
        ci = cx - 1
    if ci < 0:
        ci = 0
    if cj > cy - 1:
        cj = cy - 1
    if cj < 0:
        cj = 0
    if ck > cz - 1:
        ck = cz - 1
    if ck < 0:
        ck = 0
    var lo = ZERO
    var hi = ONE
    if cell >= 0 and cell != ci * cy * cz + cj * cz + ck:
        ck = cell % cz
        cj = (cell // cz) % cy
        ci = cell // (cy * cz)
        lo = Scalar[DTYPE](-FLEX_MAX_EXTRAP)
        hi = Scalar[DTYPE](1.0 + FLEX_MAX_EXTRAP)
    local[0] = coord[0] * Scalar[DTYPE](cx) - Scalar[DTYPE](ci)
    local[1] = coord[1] * Scalar[DTYPE](cy) - Scalar[DTYPE](cj)
    local[2] = coord[2] * Scalar[DTYPE](cz) - Scalar[DTYPE](ck)
    for a in range(3):
        if local[a] < lo:
            local[a] = lo
        if local[a] > hi:
            local[a] = hi
    var ny = cy * order + 1
    var nz = cz * order + 1
    var n = 0
    for li in range(order + 1):
        for lj in range(order + 1):
            for lk in range(order + 1):
                idx[n] = (
                    (ci * order + li) * ny * nz
                    + (cj * order + lj) * nz
                    + (ck * order + lk)
                )
                n += 1


def flex_basis[DTYPE: DType](
    local: Array[Scalar[DTYPE], 3],
    order: Int,
    mut basis: List[Scalar[DTYPE]],
):
    """`mju_evalBasisArray`: the `(order+1)^3` shape functions at a point of
    the cell, in the cell's node order (x major)."""
    var n = 0
    for i0 in range(order + 1):
        var w0 = flex_phi[DTYPE](local[0], i0, order)
        for i1 in range(order + 1):
            var w01 = w0 * flex_phi[DTYPE](local[1], i1, order)
            for i2 in range(order + 1):
                basis[n] = w01 * flex_phi[DTYPE](local[2], i2, order)
                n += 1


def flex_interp_vertices[DTYPE: DType](
    order: Int,
    cx: Int,
    cy: Int,
    cz: Int,
    vert0: List[Scalar[DTYPE]],
    vertcell: List[Int],
    nodevec: List[Scalar[DTYPE]],
    mut vertvec: List[Scalar[DTYPE]],
):
    """`mj_flexInterpVert`: a vector on every vertex from the same vector on
    the lattice nodes, 3 per item. With node positions it gives
    `flexvert_xpos`; MuJoCo uses the same map for velocities.

    `vert0` is `flex_vert0` (coordinates in `[0, 1]^3`, 3 per vertex) and
    `vertcell` is `flex_vertcell`. `vertvec` is overwritten.
    """
    comptime ZERO = Scalar[DTYPE](0)
    var npe = (order + 1) * (order + 1) * (order + 1)
    var idx = List[Int](length=npe, fill=0)
    var basis = List[Scalar[DTYPE]](length=npe, fill=ZERO)
    var coord = Array[Scalar[DTYPE], 3](fill=ZERO)
    var local = Array[Scalar[DTYPE], 3](fill=ZERO)
    for v in range(len(vertcell)):
        for a in range(3):
            coord[a] = vert0[3 * v + a]
        flex_cell_lookup[DTYPE](coord, cx, cy, cz, order, vertcell[v], local, idx)
        flex_basis[DTYPE](local, order, basis)
        var r0 = ZERO
        var r1 = ZERO
        var r2 = ZERO
        for j in range(npe):
            var g = idx[j]
            r0 += nodevec[3 * g] * basis[j]
            r1 += nodevec[3 * g + 1] * basis[j]
            r2 += nodevec[3 * g + 2] * basis[j]
        vertvec[3 * v] = r0
        vertvec[3 * v + 1] = r1
        vertvec[3 * v + 2] = r2
