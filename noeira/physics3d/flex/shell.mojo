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
    `rate` from `shell_edges` for the same state."""
    comptime S = Scalar[DTYPE]
    var nv3 = 3 * shell.nvert
    spring.clear()
    spring.resize(nv3, S(0))
    damper.clear()
    damper.resize(nv3, S(0))
    var kD = shell.damping / timestep if timestep > S(0) else S(0)
    # the membrane
    if len(shell.stiffness) > 0 and shell.stiffness[0] != S(0):
        for t in range(shell.elem_count()):
            var p = 6 * t
            var k00 = shell.stiffness[p]
            var k01 = shell.stiffness[p + 1]
            var k02 = shell.stiffness[p + 2]
            var k11 = shell.stiffness[p + 3]
            var k12 = shell.stiffness[p + 4]
            var k22 = shell.stiffness[p + 5]
            var s = Array[S, 3](fill=S(0))
            for e in range(3):
                var id = shell.elemedge[3 * t + e]
                s[e] = length[id] * length[id] - shell.length0[id] * shell.length0[id]
            var ten0 = k00 * s[0] + k01 * s[1] + k02 * s[2]
            var ten1 = k01 * s[0] + k11 * s[1] + k12 * s[2]
            var ten2 = k02 * s[0] + k12 * s[1] + k22 * s[2]
            _membrane_force[DTYPE](shell, t, xpos, ten0, ten1, ten2, spring)
            if kD != S(0):
                for e in range(3):
                    var id = shell.elemedge[3 * t + e]
                    var dL = rate[id] * timestep
                    s[e] = dL * (S(2) * length[id] - dL) * kD
                ten0 = k00 * s[0] + k01 * s[1] + k02 * s[2]
                ten1 = k01 * s[0] + k11 * s[1] + k12 * s[2]
                ten2 = k02 * s[0] + k12 * s[1] + k22 * s[2]
                _membrane_force[DTYPE](shell, t, xpos, ten0, ten1, ten2, damper)
    # the bending
    if len(shell.bending) > 0:
        var damp = shell.damping
        var sb = List[S](length=nv3, fill=S(0))
        var db = List[S](length=nv3, fill=S(0))
        for e in range(shell.edge_count()):
            if shell.flap[2 * e + 1] == -1:
                continue
            var v = Array[Int, 4](fill=0)
            v[0] = shell.edge[2 * e]
            v[1] = shell.edge[2 * e + 1]
            v[2] = shell.flap[2 * e]
            v[3] = shell.flap[2 * e + 1]
            var ed = Array[S, 9](fill=S(0))
            for k in range(3):
                for x in range(3):
                    ed[3 * k + x] = xpos[3 * v[k + 1] + x] - xpos[3 * v[0] + x]
            # frc[1] = ed1 x ed2, frc[2] = ed2 x ed0, frc[3] = ed0 x ed1
            var fr = Array[S, 12](fill=S(0))
            _cross[DTYPE](ed, 1, 2, fr, 1)
            _cross[DTYPE](ed, 2, 0, fr, 2)
            _cross[DTYPE](ed, 0, 1, fr, 3)
            for x in range(3):
                fr[x] = -(fr[3 + x] + fr[6 + x] + fr[9 + x])
            var b16 = shell.bending[17 * e + 16]
            for i in range(4):
                for x in range(3):
                    for j in range(4):
                        var bij = shell.bending[17 * e + 4 * i + j]
                        sb[3 * v[i] + x] += bij * xpos[3 * v[j] + x]
                        db[3 * v[i] + x] += bij * vel[3 * v[j] + x]
                    sb[3 * v[i] + x] += b16 * fr[3 * i + x]
        # `mj_flexScatter(..., -1)` and `(..., -damping)`
        for k in range(nv3):
            spring[k] += -sb[k]
            if damp != S(0):
                damper[k] += -damp * db[k]


@always_inline
def _cross[
    DTYPE: DType
](
    ed: Array[Scalar[DTYPE], 9],
    a: Int,
    b: Int,
    mut out: Array[Scalar[DTYPE], 12],
    o: Int,
):
    out[3 * o] = ed[3 * a + 1] * ed[3 * b + 2] - ed[3 * a + 2] * ed[3 * b + 1]
    out[3 * o + 1] = ed[3 * a + 2] * ed[3 * b] - ed[3 * a] * ed[3 * b + 2]
    out[3 * o + 2] = ed[3 * a] * ed[3 * b + 1] - ed[3 * a + 1] * ed[3 * b]


@always_inline
def _membrane_force[
    DTYPE: DType
](
    shell: FlexShell[DTYPE],
    t: Int,
    xpos: List[Scalar[DTYPE]],
    ten0: Scalar[DTYPE],
    ten1: Scalar[DTYPE],
    ten2: Scalar[DTYPE],
    mut force: List[Scalar[DTYPE]],
):
    """`mj_stretchForce`: on each edge's first vertex `-t (x_a - x_b)`, on
    its second `+t (x_a - x_b)`."""
    for e in range(3):
        var ten = ten0 if e == 0 else (ten1 if e == 1 else ten2)
        var a = shell.elem[3 * t + _ea(e)]
        var b = shell.elem[3 * t + _eb(e)]
        for x in range(3):
            var g = xpos[3 * a + x] - xpos[3 * b + x]
            force[3 * a + x] -= ten * g
            force[3 * b + x] -= ten * -g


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
    transpose. `scale` is `h^2 + h damping` for the `discrete` metric."""
    comptime S = Scalar[DTYPE]
    diag.clear()
    diag.resize(9 * shell.nvert, S(0))
    offd.clear()
    offd.resize(9 * shell.pair_count(), S(0))
    # the bending stencils, on the convex ones (`flexBendConvex`)
    if len(shell.bending) > 0:
        for e in range(shell.edge_count()):
            if shell.flap[2 * e + 1] == -1:
                continue
            var b = 17 * e
            if (
                shell.bending[b] + shell.bending[b + 5] + shell.bending[b + 10]
                + shell.bending[b + 15] < S(0)
            ):
                continue
            var v = Array[Int, 4](fill=0)
            v[0] = shell.edge[2 * e]
            v[1] = shell.edge[2 * e + 1]
            v[2] = shell.flap[2 * e]
            v[3] = shell.flap[2 * e + 1]
            for i in range(4):
                for j in range(4):
                    var q = scale * shell.bending[b + 4 * i + j]
                    if q == S(0):
                        continue
                    if i == j:
                        for r in range(3):
                            diag[9 * v[i] + 4 * r] += q
                    elif i < j:
                        # the stencil's (i, j) and (j, i) are the two blocks
                        # of one pair, both `q I3`: the stored one takes
                        # (i, j) only, the other is its transpose
                        var p = _pair_of[DTYPE](shell, e, i, j)
                        for r in range(3):
                            offd[9 * p + 4 * r] += q
    # the membrane's Hessian per edge, then the diagonal by invariance
    if len(shell.stiffness) > 0 and shell.stiffness[0] != S(0):
        var eh = List[S](length=9 * shell.edge_count(), fill=S(0))
        for t in range(shell.elem_count()):
            var p6 = 6 * t
            var km = Array[S, 9](fill=S(0))
            km[0] = shell.stiffness[p6]
            km[1] = shell.stiffness[p6 + 1]
            km[2] = shell.stiffness[p6 + 2]
            km[3] = km[1]
            km[4] = shell.stiffness[p6 + 3]
            km[5] = shell.stiffness[p6 + 4]
            km[6] = km[2]
            km[7] = km[5]
            km[8] = shell.stiffness[p6 + 5]
            var s = Array[S, 3](fill=S(0))
            for e in range(3):
                var id = shell.elemedge[3 * t + e]
                s[e] = length[id] * length[id] - shell.length0[id] * shell.length0[id]
            var ten = Array[S, 3](fill=S(0))
            for e in range(3):
                var te = km[3 * e] * s[0] + km[3 * e + 1] * s[1] + km[3 * e + 2] * s[2]
                ten[e] = te if te > S(0) else S(0)
            var ev = Array[S, 9](fill=S(0))
            for e in range(3):
                var a = shell.elem[3 * t + _ea(e)]
                var b = shell.elem[3 * t + _eb(e)]
                for x in range(3):
                    ev[3 * e + x] = xpos[3 * a + x] - xpos[3 * b + x]
            for e in range(3):
                var i = _ea(e)
                var j = _eb(e)
                var id = shell.elemedge[3 * t + e]
                if shell.edge[2 * id] != shell.elem[3 * t + i]:
                    var sw = i
                    i = j
                    j = sw
                var blk = Array[S, 9](fill=S(0))
                for a in range(3):
                    var sa = S(1) if i == _ea(a) else (S(-1) if i == _eb(a) else S(0))
                    if sa == S(0):
                        continue
                    for bb in range(3):
                        var sbb = S(1) if j == _ea(bb) else (S(-1) if j == _eb(bb) else S(0))
                        if sbb == S(0):
                            continue
                        var w = S(2) * km[3 * a + bb] * sa * sbb
                        for r in range(3):
                            for c in range(3):
                                blk[3 * r + c] += w * ev[3 * a + r] * ev[3 * bb + c]
                var geo = S(0)
                for a in range(3):
                    var sa = S(1) if i == _ea(a) else (S(-1) if i == _eb(a) else S(0))
                    var sbb = S(1) if j == _ea(a) else (S(-1) if j == _eb(a) else S(0))
                    if sa == S(0) or sbb == S(0):
                        continue
                    geo += ten[a] * sa * sbb
                blk[0] += geo
                blk[4] += geo
                blk[8] += geo
                for k in range(9):
                    eh[9 * id + k] += blk[k]
        for e in range(shell.edge_count()):
            var v0 = shell.edge[2 * e]
            var v1 = shell.edge[2 * e + 1]
            var p = shell.edge_pair[e]
            for r in range(3):
                for c in range(3):
                    var h = scale * eh[9 * e + 3 * r + c]
                    # the edge's block is (v0, v1), v0 < v1: the pair's
                    offd[9 * p + 3 * r + c] += h
                    diag[9 * v0 + 3 * r + c] -= h
                    diag[9 * v1 + 3 * c + r] -= h


@always_inline
def _pair_of[DTYPE: DType](shell: FlexShell[DTYPE], e: Int, i: Int, j: Int) -> Int:
    """The pair of stencil vertices `i < j` (0, 1 the edge; 2, 3 its flap)
    of inner edge `e`."""
    var k = (0 if j == 1 else (1 if j == 2 else 2)) if i == 0 else ((3 if j == 2 else 4) if i == 1 else 5)
    return shell.stencil_pair[6 * e + k]
