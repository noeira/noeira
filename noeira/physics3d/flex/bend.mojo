"""The dihedral angle of a shell's inner edge and its gradient (MuJoCo 4.2's
`mj_dihedralAngleGrad`), the one piece the bending force, its stiffness and
the device's kernels share.

THE BENDING (MuJoCo 4.2, `253333bb1`), a Crouzeix-Raviart shell whose unknowns
are the angles of the inner edges. `flex_bending` holds, for `ne` edges and
`nt` triangles:

  * `[0, ne)`: each edge's rest angle (0 on the boundary);
  * `[ne + 6 t, ne + 6 t + 6)`: triangle t's symmetric 3 x 3 matrix `M_t`
    (00, 01, 02, 11, 12, 22) on its edges' angles, in the order of
    `flex_elemedge`.

The energy is `1/2 sum_t q_t' M_t q_t`, `q` the angles less their rest value;
the force `-sum_e (sum_t M_t q_t)_e grad theta_e`; the stiffness the metric
takes `sum_t G_t' M_t G_t` (the angles' own second derivative left out, so it
is never indefinite). It replaces the cotangent stencil of 4.0, one constant
4 x 4 matrix an edge: every block here follows the state.
"""

from std.math import atan2, sqrt, floor

comptime _MINVAL2: Float64 = 1e-30
"""`mjMINVAL` squared."""

comptime SHELL_BEND_SIZE: Int = 6
"""`mjSHELL_BEND_SIZE`: the numbers of a triangle's matrix."""

comptime _PI: Float64 = 3.14159265358979323846


@always_inline
def wrap_angle[DTYPE: DType](a: Scalar[DTYPE]) -> Scalar[DTYPE]:
    """`mj_wrapAngle`: into [-pi, pi]."""
    comptime S = Scalar[DTYPE]
    if a > S(_PI) or a < S(-_PI):
        return a - S(2.0 * _PI) * floor((a + S(_PI)) / S(2.0 * _PI))
    return a


@always_inline
def dihedral_grad[
    DTYPE: DType
](
    x: Array[Scalar[DTYPE], 12],
    mut grad: Array[Scalar[DTYPE], 12],
    mut sine: Scalar[DTYPE],
    mut cosine: Scalar[DTYPE],
) -> Bool:
    """The angle between the triangles (x0, x1, x2) and (x1, x0, x3) across
    their edge (x0, x1), as `atan2(sine, cosine)` (both unnormalized: the
    caller takes the arc tangent, the host's or the device's), and its
    gradient on the four points. False, and nothing written, when a triangle
    or the edge has no extent. A flap flatter than a thousandth of the edge
    is taken at that height, both flaps' gradients scaled alike, so a rigid
    turn still makes no torque."""
    comptime S = Scalar[DTYPE]
    var e = Array[S, 15](fill=S(0))
    for k in range(3):
        e[k] = x[3 + k] - x[k]
        e[3 + k] = x[6 + k] - x[k]
        e[6 + k] = x[9 + k] - x[k]
        e[9 + k] = x[6 + k] - x[3 + k]
        e[12 + k] = x[9 + k] - x[3 + k]
    # n1 = e0 x e1, n2 = e2 x e0
    var a0 = e[1] * e[5] - e[2] * e[4]
    var a1 = e[2] * e[3] - e[0] * e[5]
    var a2 = e[0] * e[4] - e[1] * e[3]
    var b0 = e[7] * e[2] - e[8] * e[1]
    var b1 = e[8] * e[0] - e[6] * e[2]
    var b2 = e[6] * e[1] - e[7] * e[0]
    var l2 = e[0] * e[0] + e[1] * e[1] + e[2] * e[2]
    var na = a0 * a0 + a1 * a1 + a2 * a2
    var nb = b0 * b0 + b1 * b1 + b2 * b2
    var ok = l2 > S(_MINVAL2) and na > S(_MINVAL2) and nb > S(_MINVAL2)
    if ok:
        var length = sqrt(l2)
        var c0 = a1 * b2 - a2 * b1
        var c1 = a2 * b0 - a0 * b2
        var c2 = a0 * b1 - a1 * b0
        sine = (c0 * e[0] + c1 * e[1] + c2 * e[2]) / length
        cosine = a0 * b0 + a1 * b1 + a2 * b2
        var low = S(1e-6) * l2 * l2
        var ia = S(1) / (length * na)
        var ib = S(1) / (length * nb)
        if na < low and na <= nb:
            ia = S(1) / (length * low)
            ib = (na / nb) / (length * low)
        elif nb < low:
            ia = (nb / na) / (length * low)
            ib = S(1) / (length * low)
        var u = Array[S, 6](fill=S(0))
        u[0] = a0 * ia
        u[1] = a1 * ia
        u[2] = a2 * ia
        u[3] = b0 * ib
        u[4] = b1 * ib
        u[5] = b2 * ib
        var c01 = -(e[0] * e[9] + e[1] * e[10] + e[2] * e[11])
        var c02 = -(e[0] * e[12] + e[1] * e[13] + e[2] * e[14])
        var c11 = e[0] * e[3] + e[1] * e[4] + e[2] * e[5]
        var c12 = e[0] * e[6] + e[1] * e[7] + e[2] * e[8]
        for j in range(3):
            grad[j] = c01 * u[j] + c02 * u[3 + j]
            grad[3 + j] = c11 * u[j] + c12 * u[3 + j]
            grad[6 + j] = -l2 * u[j]
            grad[9 + j] = -l2 * u[3 + j]
    return ok


def shell_edge_grads[
    DTYPE: DType
](
    ne: Int, edge: List[Int], flap: List[Int], xpos: List[Scalar[DTYPE]],
    mut grads: List[Scalar[DTYPE]], mut theta: List[Scalar[DTYPE]],
    mut valid: List[Bool],
):
    """Every inner edge's angle and gradient (12 numbers: its two vertices,
    then its two flaps); `valid` False on the boundary and where it has
    none."""
    comptime assert DTYPE.is_floating_point(), "DTYPE must be a floating point type"
    comptime S = Scalar[DTYPE]
    grads.clear()
    grads.resize(12 * ne, S(0))
    theta.clear()
    theta.resize(ne, S(0))
    valid.clear()
    valid.resize(ne, False)
    var gp = grads.unsafe_ptr()
    var xp = xpos.unsafe_ptr()
    var eg = edge.unsafe_ptr()
    var fl = flap.unsafe_ptr()
    var x = Array[S, 12](fill=S(0))
    var g = Array[S, 12](fill=S(0))
    for e in range(ne):
        if fl[unsafe_offset=2 * e + 1] == -1:
            continue
        for k in range(3):
            x[k] = xp[unsafe_offset=3 * eg[unsafe_offset=2 * e] + k]
            x[3 + k] = xp[unsafe_offset=3 * eg[unsafe_offset=2 * e + 1] + k]
            x[6 + k] = xp[unsafe_offset=3 * fl[unsafe_offset=2 * e] + k]
            x[9 + k] = xp[unsafe_offset=3 * fl[unsafe_offset=2 * e + 1] + k]
        var s = S(0)
        var c = S(0)
        if not dihedral_grad[DTYPE](x, g, s, c):
            continue
        valid[e] = True
        theta[e] = atan2(s, c)
        for k in range(12):
            gp[unsafe_offset=12 * e + k] = g[k]
