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
(engine_util_misc.c) and `mju_mat2Rot` (engine_util_spatial.c), MuJoCo 4.0.1.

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

⚠⚠ THE ROTATION IS AN ITERATION WITH AN EXIT AT 1e-9, AND ONLY THE SAME
ITERATION AGREES WITH MUJOCO AT ROUND-OFF. `mju_mat2Rot` is Mueller, Bender,
Chentanez and Macklin (2016): `q <- exp(omega) q` with `omega = sum_c R_c x
F_c / (|sum_c R_c . F_c| + 1e-15)`, stopped when `|omega| < 1e-9` and a
positive-definiteness test on `sym(R'F)` passes. A polar decomposition
converged to 1e-16 is a better rotation and a different one: it would agree
with MuJoCo to 1e-9 times the force and no further. Measured on rollouts of
four models: 0 to 27 iterations.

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


@always_inline
def _rot_eps[DTYPE: DType]() -> Scalar[DTYPE]:
    """`rotEPS` of `mju_mat2Rot`: 1e-9, 1e-6 in a single-precision build."""
    comptime if DTYPE == DType.float32:
        return Scalar[DTYPE](1e-6)
    else:
        return Scalar[DTYPE](1e-9)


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


def _mul_quat[DTYPE: DType](
    a: Array[Scalar[DTYPE], 4], b: Array[Scalar[DTYPE], 4]
) -> Array[Scalar[DTYPE], 4]:
    """`mju_mulQuat`, then `mju_normalize4`."""
    var r = Array[Scalar[DTYPE], 4](fill=Scalar[DTYPE](0))
    r[0] = a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3]
    r[1] = a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2]
    r[2] = a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1]
    r[3] = a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0]
    var n = sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2] + r[3] * r[3])
    if n < Scalar[DTYPE](FLEX_MINVAL):
        r[0] = Scalar[DTYPE](1)
        r[1] = Scalar[DTYPE](0)
        r[2] = Scalar[DTYPE](0)
        r[3] = Scalar[DTYPE](0)
    else:
        var inv = Scalar[DTYPE](1) / n
        r[0] = r[0] * inv
        r[1] = r[1] * inv
        r[2] = r[2] * inv
        r[3] = r[3] * inv
    return r^


def mat2rot[DTYPE: DType, PORTABLE_TRIG: Bool = False](
    mat: Array[Scalar[DTYPE], 9],
    mut quat: Array[Scalar[DTYPE], 4],
) -> Int:
    """`mju_mat2Rot`: the rotation closest to a 3x3 matrix, by iteration.

    `mat` is row-major, `quat` is `(w, x, y, z)` and is BOTH the starting
    point and the result (MuJoCo's callers pass the identity). Returns the
    number of iterations, as MuJoCo does. `PORTABLE_TRIG` takes the
    half-angle's sine and cosine from `portable_sin_cos` (in float64) rather
    than the standard library's: the device's choice.

    The exit is taken when the step is below `rotEPS` and `tr(S) I - S` is
    positive definite, `S = sym(R'M)`: the rotation is then the maximum of
    `tr(R'M)`. Below `rotEPS` without that, the point is stationary and not
    the maximum (the matrix is half a turn away, for one): the iteration
    turns half a turn about `R` times the top eigenvector of `S`, which
    raises the trace, and goes on.
    """
    comptime assert (
        DTYPE.is_floating_point()
    ), "DTYPE must be a floating point type"
    comptime ZERO = Scalar[DTYPE](0)
    comptime ONE = Scalar[DTYPE](1)
    comptime HALF = Scalar[DTYPE](0.5)
    comptime MINVAL = Scalar[DTYPE](FLEX_MINVAL)
    var eps = _rot_eps[DTYPE]()
    # `mju_normalize4(quat)`
    var unit = Array[Scalar[DTYPE], 4](fill=ZERO)
    unit[0] = ONE
    quat = _mul_quat[DTYPE](quat, unit)

    var it = 0
    var done = False
    while it < MAT2ROT_MAX_ITER and not done:
        var rot = quat_to_mat9[DTYPE](quat)
        # omega = sum over columns of rot_c x mat_c ; trace = sum of rot_c . mat_c
        var ox = ZERO
        var oy = ZERO
        var oz = ZERO
        var trace = ZERO
        for c in range(3):
            var rx = rot[c]
            var ry = rot[3 + c]
            var rz = rot[6 + c]
            var mx = mat[c]
            var my = mat[3 + c]
            var mz = mat[6 + c]
            ox += ry * mz - rz * my
            oy += rz * mx - rx * mz
            oz += rx * my - ry * mx
            trace += rx * mx + ry * my + rz * mz
        var scl = ONE / (_abs[DTYPE](trace) + MINVAL)
        ox = ox * scl
        oy = oy * scl
        oz = oz * scl
        # `mju_normalize3`: returns the norm; a vector below mjMINVAL becomes (1, 0, 0)
        var w = sqrt(ox * ox + oy * oy + oz * oz)
        if w < MINVAL:
            ox = ONE
            oy = ZERO
            oz = ZERO
        else:
            var inv = ONE / w
            ox = ox * inv
            oy = oy * inv
            oz = oz * inv

        if w < eps:
            # A = rot' * mat, sym = (A + A') / 2
            var a = Array[Scalar[DTYPE], 9](fill=ZERO)
            for i in range(3):
                for j in range(3):
                    a[3 * i + j] = (
                        rot[i] * mat[j]
                        + rot[3 + i] * mat[3 + j]
                        + rot[6 + i] * mat[6 + j]
                    )
            var s00 = a[0]
            var s11 = a[4]
            var s22 = a[8]
            var s01 = HALF * (a[1] + a[3])
            var s02 = HALF * (a[2] + a[6])
            var s12 = HALF * (a[5] + a[7])
            var t00 = s11 + s22
            var t11 = s00 + s22
            var t22 = s00 + s11
            var det_t = (
                t00 * (t11 * t22 - s12 * s12)
                - s01 * s01 * t22
                - s02 * s02 * t11
                - Scalar[DTYPE](2) * s01 * s02 * s12
            )
            var scale = (
                _abs[DTYPE](s00) + _abs[DTYPE](s11) + _abs[DTYPE](s22) + MINVAL
            )
            var tol = eps * scale
            var tol2 = tol * scale
            var tol3 = tol2 * scale
            if t00 > tol and (t00 * t11 - s01 * s01) > tol2 and det_t > tol3:
                done = True
            else:
                # `mju_eig3(sym)`: eigenvalues decreasing, the frame as a quaternion
                var full = Array[Scalar[DTYPE], 6](fill=ZERO)
                full[0] = s00
                full[1] = s11
                full[2] = s22
                full[3] = s01
                full[4] = s02
                full[5] = s12
                var e = eig3_symmetric[DTYPE](full)
                var top = e[0]
                if top <= trace + eps * (
                    _abs[DTYPE](top) + _abs[DTYPE](trace) + MINVAL
                ):
                    done = True
                else:
                    # the top eigenvector is the frame's first column
                    var eq = Array[Scalar[DTYPE], 4](fill=ZERO)
                    eq[0] = e[6]
                    eq[1] = e[3]
                    eq[2] = e[4]
                    eq[3] = e[5]
                    var ev = quat_to_mat9[DTYPE](eq)
                    var vx = ev[0]
                    var vy = ev[3]
                    var vz = ev[6]
                    var flip = Array[Scalar[DTYPE], 4](fill=ZERO)
                    flip[1] = rot[0] * vx + rot[1] * vy + rot[2] * vz
                    flip[2] = rot[3] * vx + rot[4] * vy + rot[5] * vz
                    flip[3] = rot[6] * vx + rot[7] * vy + rot[8] * vz
                    quat = _mul_quat[DTYPE](flip, quat)
                    it += 1
        else:
            # `mju_axisAngle2Quat(omega, w)` then `quat = qrot * quat`
            var half_w = HALF * w
            var s: Scalar[DTYPE]
            var co: Scalar[DTYPE]
            comptime if PORTABLE_TRIG:
                var sc = portable_sin_cos(Float64(half_w))
                s = Scalar[DTYPE](sc[0])
                co = Scalar[DTYPE](sc[1])
            else:
                s = sin(half_w)
                co = cos(half_w)
            var qrot = Array[Scalar[DTYPE], 4](fill=ZERO)
            qrot[0] = co
            qrot[1] = ox * s
            qrot[2] = oy * s
            qrot[3] = oz * s
            quat = _mul_quat[DTYPE](qrot, quat)
            it += 1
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
