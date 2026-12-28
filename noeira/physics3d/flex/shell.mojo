"""A 2D flex (a shell: cloth, a towel): its passive force and its stiffness.

MuJoCo 4.0.1's `flexcomp dim="2"` with `elastic2d` (membrane, bending or
both), not interpolated: each VERTEX is a body on three world slides (as an
interpolated flex's nodes are), the triangles carry a membrane, the inner
edges a bending stencil.

THE MEMBRANE (`mj_flexPassiveStretch`, `engine_core_util.h`). Per triangle,
on its three edges in the local order (1,2), (2,0), (0,1): the elongation
`s_e = L_e^2 - L0_e^2`, the tension `K s` with `K` the triangle's packed
symmetric 3x3 metric (`flex_stiffness`, the first 6 of its 21 numbers), and
on the edge's first vertex the force `-tension_e (x_a - x_b)`, on its second
the opposite. Its damping (Rayleigh, Kharevych et al.) is the same with
`s_e = dL (2 L - dL) damping / h`, `dL = Ldot h`.

THE BENDING (`mj_flexPassiveBend`). Per inner edge, over its two vertices
and its two flap vertices: `-B x` per axis (`B` the 4x4 stencil,
`flex_bending[17 e : 17 e + 16]`), and `b16` times the cross products of the
flap edges (a curved reference; 0 for a flat one). Its damping is
`-damping B v`.

THE STIFFNESS IN THE `discrete` METRIC (`mjd_flexStiff_assemble`, with
`s1 = h^2`, `s2 = h`): `Mtilde = M + (h^2 + h damping) K`, `K` in 3x3 vertex
blocks:

  * the membrane's, per edge (`mj_flexHessian`, `mj_stretchStiffnessBlock`):
    `2 K_ab s_a s_b e_a e_b'` over the triangle's edges (`s` the signs of
    the two vertices on each edge) plus the GEOMETRIC `sum_a t_a s_a s_b I3`
    with the tension `t` CLAMPED AT 0: a compressed edge's block is negative
    semidefinite, and the metric must stay positive (the force keeps the
    full tension). The diagonal blocks by translation invariance,
    `H_ii = -sum_j H_ij`.
  * the bending stencil's `B_ij I3`, on the stencils whose trace is not
    negative (`flexBendConvex`).

The arrays are MuJoCo's compiled ones; nothing here compiles a flexcomp.
Gate: `tests/physics3d/test_flex_shell_vs_mujoco.mojo`.
"""

from std.math import sqrt


# the compiler's edge order inside a triangle (`mj_stretchEdges[0]`):
# (1, 2), (2, 0), (0, 1)
@always_inline
def _ea(e: Int) -> Int:
    return 1 if e == 0 else (2 if e == 1 else 0)


@always_inline
def _eb(e: Int) -> Int:
    return 2 if e == 0 else (0 if e == 1 else 1)


def _neighbours(elem: List[Int], nvert: Int) raises -> List[Int]:
    """`FlexShell.nbr`. An edge of more than two triangles keeps the first and
    the last, as MuJoCo's `flex_edgeflap` does."""
    var first = Dict[Int, Int]()
    var last = Dict[Int, Int]()
    var out = List[Int](length=len(elem), fill=-1)
    for at in range(2):
        for t in range(len(elem) // 3):
            for k in range(3):
                var a = elem[3 * t + _ea(k)]
                var b = elem[3 * t + _eb(k)]
                var opp = elem[3 * t + k]
                var key = min(a, b) * nvert + max(a, b)
                if at == 0:
                    if key in first:
                        last[key] = opp
                    else:
                        first[key] = opp
                elif key in last:
                    out[3 * t + k] = (
                        last[key] if first[key] == opp else first[key]
                    )
    return out^


struct FlexShell[DTYPE: DType](Copyable, Movable):
    """One 2D flex's compiled arrays, local to the flex (vertex `i` is the
    flex's i-th vertex).

    `stiffness` holds 6 numbers per triangle (the packed membrane metric) or
    is empty (no membrane); `bending` 17 per edge or is empty (no bending).
    `pair_*`: every vertex pair a block of `K` couples (the edges, and the
    two flap vertices of each inner edge), `pair_a < pair_b`."""

    var nvert: Int
    var elem: List[Int]
    var elemedge: List[Int]
    var edge: List[Int]
    var flap: List[Int]
    var stiffness: List[Scalar[Self.DTYPE]]
    var bending: List[Scalar[Self.DTYPE]]
    var length0: List[Scalar[Self.DTYPE]]
    var damping: Scalar[Self.DTYPE]
    var pair_a: List[Int]
    var pair_b: List[Int]
    # the pair of each edge; and of each inner edge's stencil, 6 per edge
    # in the order (0,1) (0,2) (0,3) (1,2) (1,3) (2,3) of its vertices
    # (edge, edge, flap, flap), -1 for a boundary edge
    var edge_pair: List[Int]
    var stencil_pair: List[Int]
    # per triangle and edge (in the local order above), the third vertex of
    # the triangle on the other side, -1 on the boundary. From the triangles
    # alone: `flap`, MuJoCo's array, is -1 throughout without bending until
    # 4.0.1. For the contacts (`flex/tri.mojo`)
    var nbr: List[Int]

    def __init__(
        out self,
        nvert: Int,
        var elem: List[Int],
        var elemedge: List[Int],
        var edge: List[Int],
        var flap: List[Int],
        var stiffness: List[Scalar[Self.DTYPE]],
        var bending: List[Scalar[Self.DTYPE]],
        var length0: List[Scalar[Self.DTYPE]],
        damping: Scalar[Self.DTYPE],
    ) raises:
        self.nvert = nvert
        self.elem = elem^
        self.elemedge = elemedge^
        self.edge = edge^
        self.flap = flap^
        self.stiffness = stiffness^
        self.bending = bending^
        self.length0 = length0^
        self.damping = damping
        self.pair_a = List[Int]()
        self.pair_b = List[Int]()
        self.edge_pair = List[Int]()
        self.stencil_pair = List[Int]()
        self.nbr = _neighbours(self.elem, nvert)
        var ne = len(self.length0)
        if len(self.edge) != 2 * ne or len(self.flap) != 2 * ne:
            raise Error("FlexShell: edge and flap need 2 numbers per edge")
        if len(self.elem) % 3 != 0 or len(self.elemedge) != len(self.elem):
            raise Error("FlexShell: elem and elemedge need 3 numbers per triangle")
        if len(self.stiffness) != 0 and len(self.stiffness) != 2 * len(self.elem):
            raise Error("FlexShell: stiffness needs 6 numbers per triangle, or none")
        if len(self.bending) != 0 and len(self.bending) != 17 * ne:
            raise Error("FlexShell: bending needs 17 numbers per edge, or none")
        for e in range(ne):
            if self.edge[2 * e] >= self.edge[2 * e + 1]:
                raise Error("FlexShell: an edge's first vertex must be the lower (MuJoCo's order)")
        var index = Dict[Int, Int]()
        for e in range(ne):
            self.edge_pair.append(self._pair(index, self.edge[2 * e], self.edge[2 * e + 1]))
        for e in range(ne):
            var v = [self.edge[2 * e], self.edge[2 * e + 1], self.flap[2 * e], self.flap[2 * e + 1]]
            for i in range(4):
                for j in range(i + 1, 4):
                    if v[3] == -1:
                        self.stencil_pair.append(-1)
                    else:
                        self.stencil_pair.append(self._pair(index, v[i], v[j]))

    def _pair(mut self, mut index: Dict[Int, Int], a0: Int, b0: Int) raises -> Int:
        var a = min(a0, b0)
        var b = max(a0, b0)
        var key = a * self.nvert + b
        if key in index:
            return index[key]
        var p = len(self.pair_a)
        self.pair_a.append(a)
        self.pair_b.append(b)
        index[key] = p
        return p

    def edge_count(self) -> Int:
        return len(self.length0)

    def elem_count(self) -> Int:
        return len(self.elem) // 3

    def pair_count(self) -> Int:
        return len(self.pair_a)


def shell_edges[
    DTYPE: DType
](
    shell: FlexShell[DTYPE],
    xpos: List[Scalar[DTYPE]],
    vel: List[Scalar[DTYPE]],
    mut length: List[Scalar[DTYPE]],
    mut rate: List[Scalar[DTYPE]],
):
    """Each edge's length and its rate of change, as MuJoCo's `mj_flex` and
    `flexedge_velocity`: the unit vector from the first vertex to the
    second, its length the norm; the rate the edge Jacobian (minus that
    vector on the first vertex's slides, plus on the second's) times the
    velocity, summed in the order of the dofs (the vertices' own order)."""
    comptime S = Scalar[DTYPE]
    var ne = shell.edge_count()
    length.clear()
    length.resize(ne, S(0))
    rate.clear()
    rate.resize(ne, S(0))
    for e in range(ne):
        var v1 = shell.edge[2 * e]
        var v2 = shell.edge[2 * e + 1]
        var u0 = xpos[3 * v2] - xpos[3 * v1]
        var u1 = xpos[3 * v2 + 1] - xpos[3 * v1 + 1]
        var u2 = xpos[3 * v2 + 2] - xpos[3 * v1 + 2]
        var norm = sqrt(u0 * u0 + u1 * u1 + u2 * u2)
        if norm < S(1e-15):
            u0 = S(1)
            u1 = S(0)
            u2 = S(0)
        else:
            var inv = S(1) / norm
            u0 *= inv
            u1 *= inv
            u2 *= inv
        length[e] = norm
        var lo = min(v1, v2)
        var hi = max(v1, v2)
        var slo = S(-1) if lo == v1 else S(1)
        var r = S(0)
        r += (-u0 if slo < S(0) else u0) * vel[3 * lo]
        r += (-u1 if slo < S(0) else u1) * vel[3 * lo + 1]
        r += (-u2 if slo < S(0) else u2) * vel[3 * lo + 2]
        r += (u0 if slo < S(0) else -u0) * vel[3 * hi]
        r += (u1 if slo < S(0) else -u1) * vel[3 * hi + 1]
        r += (u2 if slo < S(0) else -u2) * vel[3 * hi + 2]
        rate[e] = r


def shell_passive[
    DTYPE: DType
](
    shell: FlexShell[DTYPE],
    timestep: Scalar[DTYPE],
    xpos: List[Scalar[DTYPE]],
    vel: List[Scalar[DTYPE]],
    length: List[Scalar[DTYPE]],
    rate: List[Scalar[DTYPE]],
    mut spring: List[Scalar[DTYPE]],
    mut damper: List[Scalar[DTYPE]],
):
    """The membrane's and the bending's elastic force (`spring`) and damping
    force (`damper`) per vertex, world frame, 3 per vertex: MuJoCo's
    `qfrc_spring` and `qfrc_damper` on the vertices' slides. `length` and
    `rate` from `shell_edges` for the same state.

    ⚠ EVERY OUTPUT IS SUMMED IN THE ORDER OF THE PLAIN LOOPS (triangle by
    triangle, edge by edge, then the stencil's columns), so the result is
    bit-identical to them. What changed is where the sums live: through
    raw pointers, and the bending stencil's four-term sums in registers.
    Written as `sb[k] += b * x[j]` on `List`s, every term was a load and a
    store the compiler could not keep in a register (it cannot prove the
    lists apart), so each sum was a chain of store-to-load round trips:
    146 us a call on D0's towel, now 32."""
    comptime S = Scalar[DTYPE]
    var nv3 = 3 * shell.nvert
    spring.clear()
    spring.resize(nv3, S(0))
    damper.clear()
    damper.resize(nv3, S(0))
    var kD = shell.damping / timestep if timestep > S(0) else S(0)
    var sp = spring.unsafe_ptr()
    var dp = damper.unsafe_ptr()
    var xp = xpos.unsafe_ptr()
    var vp = vel.unsafe_ptr()
    var lp = length.unsafe_ptr()
    var rp = rate.unsafe_ptr()
    var el = shell.elem.unsafe_ptr()
    var ee = shell.elemedge.unsafe_ptr()
    var l0 = shell.length0.unsafe_ptr()
    # the membrane (`mj_stretchForce`: on each edge's first vertex
    # `-t (x_a - x_b)`, on its second `+t (x_a - x_b)`)
    if len(shell.stiffness) > 0 and shell.stiffness[0] != S(0):
        var kp = shell.stiffness.unsafe_ptr()
        for t in range(shell.elem_count()):
            var p = 6 * t
            var k00 = kp[unsafe_offset=p]
            var k01 = kp[unsafe_offset=p + 1]
            var k02 = kp[unsafe_offset=p + 2]
            var k11 = kp[unsafe_offset=p + 3]
            var k12 = kp[unsafe_offset=p + 4]
            var k22 = kp[unsafe_offset=p + 5]
            var i0 = ee[unsafe_offset=3 * t]
            var i1 = ee[unsafe_offset=3 * t + 1]
            var i2 = ee[unsafe_offset=3 * t + 2]
            var s0 = lp[unsafe_offset=i0] * lp[unsafe_offset=i0] - l0[unsafe_offset=i0] * l0[unsafe_offset=i0]
            var s1 = lp[unsafe_offset=i1] * lp[unsafe_offset=i1] - l0[unsafe_offset=i1] * l0[unsafe_offset=i1]
            var s2 = lp[unsafe_offset=i2] * lp[unsafe_offset=i2] - l0[unsafe_offset=i2] * l0[unsafe_offset=i2]
            var ten0 = k00 * s0 + k01 * s1 + k02 * s2
            var ten1 = k01 * s0 + k11 * s1 + k12 * s2
            var ten2 = k02 * s0 + k12 * s1 + k22 * s2
            # edge 0 = (a0, a1), edge 1 = (a1, a2), edge 2 = (a2, a0): the
            # local order (1, 2), (2, 0), (0, 1) of `_ea` / `_eb`
            var a0 = el[unsafe_offset=3 * t + _ea(0)]
            var a1 = el[unsafe_offset=3 * t + _ea(1)]
            var a2 = el[unsafe_offset=3 * t + _ea(2)]
            var g = Array[S, 9](fill=S(0))
            for x in range(3):
                g[x] = xp[unsafe_offset=3 * a0 + x] - xp[unsafe_offset=3 * a1 + x]
                g[3 + x] = xp[unsafe_offset=3 * a1 + x] - xp[unsafe_offset=3 * a2 + x]
                g[6 + x] = xp[unsafe_offset=3 * a2 + x] - xp[unsafe_offset=3 * a0 + x]
            for x in range(3):
                sp[unsafe_offset=3 * a0 + x] -= ten0 * g[x]
                sp[unsafe_offset=3 * a1 + x] -= ten0 * -g[x]
            for x in range(3):
                sp[unsafe_offset=3 * a1 + x] -= ten1 * g[3 + x]
                sp[unsafe_offset=3 * a2 + x] -= ten1 * -g[3 + x]
            for x in range(3):
                sp[unsafe_offset=3 * a2 + x] -= ten2 * g[6 + x]
                sp[unsafe_offset=3 * a0 + x] -= ten2 * -g[6 + x]
            if kD != S(0):
                var dL0 = rp[unsafe_offset=i0] * timestep
                var dL1 = rp[unsafe_offset=i1] * timestep
                var dL2 = rp[unsafe_offset=i2] * timestep
                s0 = dL0 * (S(2) * lp[unsafe_offset=i0] - dL0) * kD
                s1 = dL1 * (S(2) * lp[unsafe_offset=i1] - dL1) * kD
                s2 = dL2 * (S(2) * lp[unsafe_offset=i2] - dL2) * kD
                ten0 = k00 * s0 + k01 * s1 + k02 * s2
                ten1 = k01 * s0 + k11 * s1 + k12 * s2
                ten2 = k02 * s0 + k12 * s1 + k22 * s2
                for x in range(3):
                    dp[unsafe_offset=3 * a0 + x] -= ten0 * g[x]
                    dp[unsafe_offset=3 * a1 + x] -= ten0 * -g[x]
                for x in range(3):
                    dp[unsafe_offset=3 * a1 + x] -= ten1 * g[3 + x]
                    dp[unsafe_offset=3 * a2 + x] -= ten1 * -g[3 + x]
                for x in range(3):
                    dp[unsafe_offset=3 * a2 + x] -= ten2 * g[6 + x]
                    dp[unsafe_offset=3 * a0 + x] -= ten2 * -g[6 + x]
    # the bending
    if len(shell.bending) > 0:
        var damp = shell.damping
        var sbl = List[S](length=nv3, fill=S(0))
        var dbl = List[S](length=nv3, fill=S(0))
        var sb = sbl.unsafe_ptr()
        var db = dbl.unsafe_ptr()
        var bp = shell.bending.unsafe_ptr()
        var eg = shell.edge.unsafe_ptr()
        var fl = shell.flap.unsafe_ptr()
        for e in range(shell.edge_count()):
            if fl[unsafe_offset=2 * e + 1] == -1:
                continue
            var v = Array[Int, 4](fill=0)
            v[0] = eg[unsafe_offset=2 * e]
            v[1] = eg[unsafe_offset=2 * e + 1]
            v[2] = fl[unsafe_offset=2 * e]
            v[3] = fl[unsafe_offset=2 * e + 1]
            var P = Array[S, 12](fill=S(0))
            var V = Array[S, 12](fill=S(0))
            for k in range(4):
                for x in range(3):
                    P[3 * k + x] = xp[unsafe_offset=3 * v[k] + x]
                    V[3 * k + x] = vp[unsafe_offset=3 * v[k] + x]
            var ed = Array[S, 9](fill=S(0))
            for k in range(3):
                for x in range(3):
                    ed[3 * k + x] = P[3 * (k + 1) + x] - P[x]
            # frc[1] = ed1 x ed2, frc[2] = ed2 x ed0, frc[3] = ed0 x ed1
            var fr = Array[S, 12](fill=S(0))
            fr[3] = ed[4] * ed[8] - ed[5] * ed[7]
            fr[4] = ed[5] * ed[6] - ed[3] * ed[8]
            fr[5] = ed[3] * ed[7] - ed[4] * ed[6]
            fr[6] = ed[7] * ed[2] - ed[8] * ed[1]
            fr[7] = ed[8] * ed[0] - ed[6] * ed[2]
            fr[8] = ed[6] * ed[1] - ed[7] * ed[0]
            fr[9] = ed[1] * ed[5] - ed[2] * ed[4]
            fr[10] = ed[2] * ed[3] - ed[0] * ed[5]
            fr[11] = ed[0] * ed[4] - ed[1] * ed[3]
            for x in range(3):
                fr[x] = -(fr[3 + x] + fr[6 + x] + fr[9 + x])
            var B = Array[S, 17](fill=S(0))
            for k in range(17):
                B[k] = bp[unsafe_offset=17 * e + k]
            # the four vertices are distinct, so each (i, x) is its own
            # output: its four terms, then the curved one, in registers
            for i in range(4):
                for x in range(3):
                    var idx = 3 * v[i] + x
                    var s = sb[unsafe_offset=idx]
                    var dd = db[unsafe_offset=idx]
                    for j in range(4):
                        s += B[4 * i + j] * P[3 * j + x]
                        dd += B[4 * i + j] * V[3 * j + x]
                    s += B[16] * fr[3 * i + x]
                    sb[unsafe_offset=idx] = s
                    db[unsafe_offset=idx] = dd
        # `mj_flexScatter(..., -1)` and `(..., -damping)`
        for k in range(nv3):
            sp[unsafe_offset=k] += -sb[unsafe_offset=k]
            if damp != S(0):
                dp[unsafe_offset=k] += -damp * db[unsafe_offset=k]


@always_inline
def _sgn(v: Int, a: Int) -> Int:
    """The sign of local vertex `v` on the triangle's edge `a`: +1 its first
    vertex, -1 its second, 0 not on it."""
    return 1 if v == _ea(a) else (-1 if v == _eb(a) else 0)


@always_inline
def _stencil_slot(i: Int, j: Int) -> Int:
    """The slot of stencil vertices `i < j` (0, 1 the edge; 2, 3 its flap)
    in `stencil_pair`: (0,1) (0,2) (0,3) (1,2) (1,3) (2,3)."""
    return (0 if j == 1 else (1 if j == 2 else 2)) if i == 0 else ((3 if j == 2 else 4) if i == 1 else 5)


@always_inline
def _edge_block[
    DTYPE: DType, I: Int, J: Int
](
    km: Array[Scalar[DTYPE], 9],
    ev: Array[Scalar[DTYPE], 9],
    ten: Array[Scalar[DTYPE], 3],
) -> Array[Scalar[DTYPE], 9]:
    """One triangle's membrane block (local vertices `I`, `J`):
    `sum_ab 2 K_ab s_a s_b e_a e_b'` over the edges `a`, `b` that hold `I`
    and `J`, then the geometric `sum_a t_a s_a s_b` on the diagonal. The
    edges that do not hold the vertex (sign 0) are dropped at compile time;
    the others are summed in the plain loops' order."""
    comptime S = Scalar[DTYPE]
    var blk = Array[S, 9](fill=S(0))
    comptime for a in range(3):
        comptime sa = _sgn(I, a)
        comptime if sa != 0:
            comptime for bb in range(3):
                comptime sbb = _sgn(J, bb)
                comptime if sbb != 0:
                    var w = S(2) * km[3 * a + bb] * S(sa) * S(sbb)
                    for r in range(3):
                        for c in range(3):
                            blk[3 * r + c] += w * ev[3 * a + r] * ev[3 * bb + c]
    var geo = S(0)
    comptime for a in range(3):
        comptime sa = _sgn(I, a)
        comptime sbb = _sgn(J, a)
        comptime if sa != 0 and sbb != 0:
            geo += ten[a] * S(sa) * S(sbb)
    blk[0] += geo
    blk[4] += geo
    blk[8] += geo
    return blk^


def shell_stiffness[
    DTYPE: DType
](
    shell: FlexShell[DTYPE],
    scale: Scalar[DTYPE],
    xpos: List[Scalar[DTYPE]],
    length: List[Scalar[DTYPE]],
    mut diag: List[Scalar[DTYPE]],
    mut offd: List[Scalar[DTYPE]],
):
    """`scale K` in 3x3 vertex blocks, row-major: `diag[9 i : 9 i + 9]` is
    vertex `i`'s own block, `offd[9 p : 9 p + 9]` the block (row
    `pair_a[p]`, column `pair_b[p]`) of pair `p`; the block (b, a) is its
    transpose. `scale` is `h^2 + h damping` for the `discrete` metric.

    ⚠ The same sums in the same order as plain loops over `List`s, through
    raw pointers and with the edge signs resolved at compile time
    (`_edge_block`): bit-identical, 150 us a call on D0's towel, now 44."""
    comptime S = Scalar[DTYPE]
    diag.clear()
    diag.resize(9 * shell.nvert, S(0))
    offd.clear()
    offd.resize(9 * shell.pair_count(), S(0))
    var dg = diag.unsafe_ptr()
    var od = offd.unsafe_ptr()
    var xp = xpos.unsafe_ptr()
    var lp = length.unsafe_ptr()
    var el = shell.elem.unsafe_ptr()
    var ee = shell.elemedge.unsafe_ptr()
    var eg = shell.edge.unsafe_ptr()
    var l0 = shell.length0.unsafe_ptr()
    # the bending stencils, on the convex ones (`flexBendConvex`)
    if len(shell.bending) > 0:
        var bp = shell.bending.unsafe_ptr()
        var fl = shell.flap.unsafe_ptr()
        var spp = shell.stencil_pair.unsafe_ptr()
        for e in range(shell.edge_count()):
            if fl[unsafe_offset=2 * e + 1] == -1:
                continue
            var b = 17 * e
            if bp[unsafe_offset=b] + bp[unsafe_offset=b + 5] + bp[unsafe_offset=b + 10] + bp[unsafe_offset=b + 15] < S(0):
                continue
            var v = Array[Int, 4](fill=0)
            v[0] = eg[unsafe_offset=2 * e]
            v[1] = eg[unsafe_offset=2 * e + 1]
            v[2] = fl[unsafe_offset=2 * e]
            v[3] = fl[unsafe_offset=2 * e + 1]
            comptime for i in range(4):
                comptime for j in range(4):
                    var q = scale * bp[unsafe_offset=b + 4 * i + j]
                    if q != S(0):
                        comptime if i == j:
                            for r in range(3):
                                dg[unsafe_offset=9 * v[i] + 4 * r] += q
                        elif i < j:
                            # the stencil's (i, j) and (j, i) are the two
                            # blocks of one pair, both `q I3`: the stored one
                            # takes (i, j) only, the other is its transpose
                            var p = spp[unsafe_offset=6 * e + _stencil_slot(i, j)]
                            for r in range(3):
                                od[unsafe_offset=9 * p + 4 * r] += q
    # the membrane's Hessian per edge, then the diagonal by invariance
    if len(shell.stiffness) > 0 and shell.stiffness[0] != S(0):
        var ehl = List[S](length=9 * shell.edge_count(), fill=S(0))
        var eh = ehl.unsafe_ptr()
        var kp = shell.stiffness.unsafe_ptr()
        for t in range(shell.elem_count()):
            var p6 = 6 * t
            var km = Array[S, 9](fill=S(0))
            km[0] = kp[unsafe_offset=p6]
            km[1] = kp[unsafe_offset=p6 + 1]
            km[2] = kp[unsafe_offset=p6 + 2]
            km[3] = km[1]
            km[4] = kp[unsafe_offset=p6 + 3]
            km[5] = kp[unsafe_offset=p6 + 4]
            km[6] = km[2]
            km[7] = km[5]
            km[8] = kp[unsafe_offset=p6 + 5]
            var s = Array[S, 3](fill=S(0))
            comptime for e in range(3):
                var id = ee[unsafe_offset=3 * t + e]
                s[e] = lp[unsafe_offset=id] * lp[unsafe_offset=id] - l0[unsafe_offset=id] * l0[unsafe_offset=id]
            var ten = Array[S, 3](fill=S(0))
            comptime for e in range(3):
                var te = km[3 * e] * s[0] + km[3 * e + 1] * s[1] + km[3 * e + 2] * s[2]
                ten[e] = te if te > S(0) else S(0)
            var ev = Array[S, 9](fill=S(0))
            comptime for e in range(3):
                var a = el[unsafe_offset=3 * t + _ea(e)]
                var b = el[unsafe_offset=3 * t + _eb(e)]
                for x in range(3):
                    ev[3 * e + x] = xp[unsafe_offset=3 * a + x] - xp[unsafe_offset=3 * b + x]
            comptime for e in range(3):
                # the block is the edge's (first, second) in the GLOBAL
                # order of `shell.edge`, which may be the local one reversed
                var id = ee[unsafe_offset=3 * t + e]
                var blk: Array[S, 9]
                if eg[unsafe_offset=2 * id] != el[unsafe_offset=3 * t + _ea(e)]:
                    blk = _edge_block[DTYPE, _eb(e), _ea(e)](km, ev, ten)
                else:
                    blk = _edge_block[DTYPE, _ea(e), _eb(e)](km, ev, ten)
                for k in range(9):
                    eh[unsafe_offset=9 * id + k] += blk[k]
        var ep = shell.edge_pair.unsafe_ptr()
        for e in range(shell.edge_count()):
            var v0 = eg[unsafe_offset=2 * e]
            var v1 = eg[unsafe_offset=2 * e + 1]
            var p = ep[unsafe_offset=e]
            for r in range(3):
                for c in range(3):
                    var h = scale * eh[unsafe_offset=9 * e + 3 * r + c]
                    # the edge's block is (v0, v1), v0 < v1: the pair's
                    od[unsafe_offset=9 * p + 3 * r + c] += h
                    dg[unsafe_offset=9 * v0 + 3 * r + c] -= h
                    dg[unsafe_offset=9 * v1 + 3 * c + r] -= h
