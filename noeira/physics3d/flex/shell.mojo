"""A 2D flex (a shell: cloth, a towel): its passive force and its stiffness.

MuJoCo 4.2's `flexcomp dim="2"` with `elastic2d` (membrane, bending or
both), not interpolated: each VERTEX is a body on three world slides (as an
interpolated flex's nodes are), the triangles carry a membrane, the inner
edges a bending.

THE MEMBRANE (`mj_flexPassiveStretch`, `engine_core_util.h`). Per triangle,
on its three edges in the local order (1,2), (2,0), (0,1): the elongation
`s_e = L_e^2 - L0_e^2`, the tension `K s` with `K` the triangle's packed
symmetric 3x3 metric (`flex_stiffness`, the first 6 of its 21 numbers), and
on the edge's first vertex the force `-tension_e (x_a - x_b)`, on its second
the opposite. Its damping (Rayleigh, Kharevych et al.) is the same with
`s_e = dL (2 L - dL) damping / h`, `dL = Ldot h`.

THE BENDING (`mj_flexPassiveBend`, MuJoCo 4.2; `flex/bend.mojo` states the
model). Three passes: each inner edge's angle less its rest value (and the
angle's rate), each triangle's matrix times its three edges' values summed
into a torque per edge, each edge's torque times its gradient on its four
vertices. Its damping is the same with the rates, times `damping`.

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
  * the bending's `G_t' M_t G_t` per triangle, on its patch: its three
    vertices and the vertex across each of its inner edges, up to six
    (`mj_shellBendPatch`). Never indefinite, and it follows the state.

A negative `damping` damps nothing in the metric (`mj_effFlexDamping`); the
force keeps it.

The arrays are MuJoCo's compiled ones; nothing here compiles a flexcomp.
Gate: `tests/physics3d/test_flex_shell_vs_mujoco.mojo`.
"""

from std.math import sqrt

from .bend import SHELL_BEND_SIZE, shell_edge_grads, wrap_angle


# the compiler's edge order inside a triangle (`mj_stretchEdges[0]`):
# (1, 2), (2, 0), (0, 1)
@always_inline
def _ea(e: Int) -> Int:
    return 1 if e == 0 else (2 if e == 1 else 0)


@always_inline
def _eb(e: Int) -> Int:
    return 2 if e == 0 else (0 if e == 1 else 1)


def _neighbours(
    elem: List[Int], nvert: Int, mut own: List[Bool]
) raises -> List[Int]:
    """`FlexShell.nbr`, and `FlexShell.own` in `own`. An edge of more than two triangles keeps the first and
    the last, as MuJoCo's `flex_edgeflap` does."""
    var first = Dict[Int, Int]()
    var last = Dict[Int, Int]()
    var out = List[Int](length=len(elem), fill=-1)
    own = List[Bool](length=len(elem), fill=False)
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
                    own[3 * t + k] = first[key] == opp
    return out^


struct FlexShell[DTYPE: DType](Copyable, Movable):
    """One 2D flex's compiled arrays, local to the flex (vertex `i` is the
    flex's i-th vertex).

    `stiffness` holds 6 numbers per triangle (the packed membrane metric) or
    is empty (no membrane); `bending` one per edge then 6 per triangle
    (`flex/bend.mojo`) or is empty (no bending). `pair_*`: every vertex pair a
    block of `K` couples (the edges, and with bending every two vertices of a
    triangle's patch), `pair_a < pair_b`."""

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
    # the pair of each edge
    var edge_pair: List[Int]
    # with bending, per triangle (`mj_shellBendPatch`): its patch's vertices, 6
    # (-1 past the last); the pair of each two of them, 15 in the order (0,1)
    # (0,2) .. (4,5), -1 where there is none; and for each of its edges, 12 in
    # all, where the edge's four vertices (edge, edge, flap, flap) are in the
    # patch, -1 for an edge that does not bend this triangle
    var patch: List[Int]
    var patch_pair: List[Int]
    var patch_slot: List[Int]
    # per triangle and edge (in the local order above), the third vertex of
    # the triangle on the other side, -1 on the boundary. From the triangles
    # alone: `flap`, MuJoCo's array, is -1 throughout without bending until
    # 4.0.1. For the contacts (`flex/tri.mojo`)
    var nbr: List[Int]
    # and is this triangle the first of the two, which keeps a contact on the
    # edge they share
    var own: List[Bool]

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
        self.patch = List[Int]()
        self.patch_pair = List[Int]()
        self.patch_slot = List[Int]()
        self.own = List[Bool]()
        self.nbr = _neighbours(self.elem, nvert, self.own)
        var ne = len(self.length0)
        if len(self.edge) != 2 * ne or len(self.flap) != 2 * ne:
            raise Error("FlexShell: edge and flap need 2 numbers per edge")
        if len(self.elem) % 3 != 0 or len(self.elemedge) != len(self.elem):
            raise Error("FlexShell: elem and elemedge need 3 numbers per triangle")
        if len(self.stiffness) != 0 and len(self.stiffness) != 2 * len(self.elem):
            raise Error("FlexShell: stiffness needs 6 numbers per triangle, or none")
        if len(self.bending) != 0 and (
            len(self.bending) != ne + SHELL_BEND_SIZE * (len(self.elem) // 3)
        ):
            raise Error("FlexShell: bending needs a number per edge and 6 per triangle, or none")
        for e in range(ne):
            if self.edge[2 * e] >= self.edge[2 * e + 1]:
                raise Error("FlexShell: an edge's first vertex must be the lower (MuJoCo's order)")
        var index = Dict[Int, Int]()
        for e in range(ne):
            self.edge_pair.append(self._pair(index, self.edge[2 * e], self.edge[2 * e + 1]))
        if len(self.bending) > 0:
            for t in range(len(self.elem) // 3):
                self._patch(index, t)

    def _patch(mut self, mut index: Dict[Int, Int], t: Int) raises:
        """Triangle t's `patch`, `patch_pair` and `patch_slot`."""
        var v = List[Int]()
        for k in range(3):
            v.append(self.elem[3 * t + k])
        for k in range(3):
            var e = self.elemedge[3 * t + k]
            var f0 = self.flap[2 * e]
            var f1 = self.flap[2 * e + 1]
            if f1 < 0 or (f0 != v[k] and f1 != v[k]):
                continue
            var opp = f1 if f0 == v[k] else f0
            if opp not in v:
                v.append(opp)
        var n = len(v)
        for i in range(6):
            self.patch.append(v[i] if i < n else -1)
        for i in range(6):
            for j in range(i + 1, 6):
                self.patch_pair.append(self._pair(index, v[i], v[j]) if j < n else -1)
        for k in range(3):
            var e = self.elemedge[3 * t + k]
            var ev = [self.edge[2 * e], self.edge[2 * e + 1], self.flap[2 * e], self.flap[2 * e + 1]]
            var bends = ev[3] >= 0 and (ev[2] == v[k] or ev[3] == v[k])
            for a in range(4):
                var at = -1
                if bends:
                    for i in range(n):
                        if v[i] == ev[a]:
                            at = i
                            break
                self.patch_slot.append(at)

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
    triangle, edge by edge), so the result is bit-identical to them. The sums
    go through raw pointers: on `List`s every term was a load and a store the
    compiler could not keep in a register (it cannot prove the lists apart):
    146 us a call on D0's towel against 32, measured with the bending of
    MuJoCo 4.0."""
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
        var ne = shell.edge_count()
        var grads = List[S]()
        var theta = List[S]()
        var valid = List[Bool]()
        shell_edge_grads[DTYPE](ne, shell.edge, shell.flap, xpos, grads, theta, valid)
        var eg = shell.edge.unsafe_ptr()
        var fl = shell.flap.unsafe_ptr()
        var bp = shell.bending.unsafe_ptr()
        var gp = grads.unsafe_ptr()
        # the angles off their rest value, and their rates
        var ql = List[S](length=ne, fill=S(0))
        var wl = List[S](length=ne, fill=S(0))
        var qp = ql.unsafe_ptr()
        var wp = wl.unsafe_ptr()
        for e in range(ne):
            if not valid[e]:
                continue
            qp[unsafe_offset=e] = wrap_angle[DTYPE](theta[e] - bp[unsafe_offset=e])
            if damp != S(0):
                var r = S(0)
                for i in range(4):
                    var v = eg[unsafe_offset=2 * e + i] if i < 2 else fl[unsafe_offset=2 * e + i - 2]
                    var g = 12 * e + 3 * i
                    r += (
                        gp[unsafe_offset=g] * vp[unsafe_offset=3 * v]
                        + gp[unsafe_offset=g + 1] * vp[unsafe_offset=3 * v + 1]
                        + gp[unsafe_offset=g + 2] * vp[unsafe_offset=3 * v + 2]
                    )
                wp[unsafe_offset=e] = r
        # each triangle's matrix, into a torque per edge
        var tsl = List[S](length=ne, fill=S(0))
        var tdl = List[S](length=ne, fill=S(0))
        var ts = tsl.unsafe_ptr()
        var td = tdl.unsafe_ptr()
        for t in range(shell.elem_count()):
            var m = ne + SHELL_BEND_SIZE * t
            var i0 = ee[unsafe_offset=3 * t]
            var i1 = ee[unsafe_offset=3 * t + 1]
            var i2 = ee[unsafe_offset=3 * t + 2]
            var m00 = bp[unsafe_offset=m]
            var m01 = bp[unsafe_offset=m + 1]
            var m02 = bp[unsafe_offset=m + 2]
            var m11 = bp[unsafe_offset=m + 3]
            var m12 = bp[unsafe_offset=m + 4]
            var m22 = bp[unsafe_offset=m + 5]
            var q0 = qp[unsafe_offset=i0]
            var q1 = qp[unsafe_offset=i1]
            var q2 = qp[unsafe_offset=i2]
            ts[unsafe_offset=i0] += m00 * q0 + m01 * q1 + m02 * q2
            ts[unsafe_offset=i1] += m01 * q0 + m11 * q1 + m12 * q2
            ts[unsafe_offset=i2] += m02 * q0 + m12 * q1 + m22 * q2
            if damp != S(0):
                q0 = wp[unsafe_offset=i0]
                q1 = wp[unsafe_offset=i1]
                q2 = wp[unsafe_offset=i2]
                td[unsafe_offset=i0] += m00 * q0 + m01 * q1 + m02 * q2
                td[unsafe_offset=i1] += m01 * q0 + m11 * q1 + m12 * q2
                td[unsafe_offset=i2] += m02 * q0 + m12 * q1 + m22 * q2
        # the torques on the vertices, summed apart from the membrane's force
        var sbl = List[S](length=nv3, fill=S(0))
        var dbl = List[S](length=nv3, fill=S(0))
        var sb = sbl.unsafe_ptr()
        var db = dbl.unsafe_ptr()
        for e in range(ne):
            if not valid[e]:
                continue
            for i in range(4):
                var v = eg[unsafe_offset=2 * e + i] if i < 2 else fl[unsafe_offset=2 * e + i - 2]
                for x in range(3):
                    var g = gp[unsafe_offset=12 * e + 3 * i + x]
                    sb[unsafe_offset=3 * v + x] += g * ts[unsafe_offset=e]
                    db[unsafe_offset=3 * v + x] += g * td[unsafe_offset=e]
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
    # the bending, a triangle's patch at a time (`shellBendTriPatch`)
    if len(shell.bending) > 0:
        var ne = shell.edge_count()
        var grads = List[S]()
        var theta = List[S]()
        var valid = List[Bool]()
        shell_edge_grads[DTYPE](ne, shell.edge, shell.flap, xpos, grads, theta, valid)
        var gp = grads.unsafe_ptr()
        var bp = shell.bending.unsafe_ptr()
        var pp = shell.patch.unsafe_ptr()
        var ppp = shell.patch_pair.unsafe_ptr()
        var psp = shell.patch_slot.unsafe_ptr()
        for t in range(shell.elem_count()):
            var m = ne + SHELL_BEND_SIZE * t
            var zero = True
            for k in range(SHELL_BEND_SIZE):
                if bp[unsafe_offset=m + k] != S(0):
                    zero = False
            if zero:
                continue
            # the angles' gradients on the patch, 18 numbers each
            var G = Array[S, 54](fill=S(0))
            for k in range(3):
                var e = ee[unsafe_offset=3 * t + k]
                if not valid[e] or psp[unsafe_offset=12 * t + 4 * k] < 0:
                    continue
                for a in range(4):
                    var at = 18 * k + 3 * psp[unsafe_offset=12 * t + 4 * k + a]
                    for x in range(3):
                        G[at + x] += gp[unsafe_offset=12 * e + 3 * a + x]
            var MG = Array[S, 54](fill=S(0))
            for c in range(18):
                var g0 = G[c]
                var g1 = G[18 + c]
                var g2 = G[36 + c]
                MG[c] = bp[unsafe_offset=m] * g0 + bp[unsafe_offset=m + 1] * g1 + bp[unsafe_offset=m + 2] * g2
                MG[18 + c] = bp[unsafe_offset=m + 1] * g0 + bp[unsafe_offset=m + 3] * g1 + bp[unsafe_offset=m + 4] * g2
                MG[36 + c] = bp[unsafe_offset=m + 2] * g0 + bp[unsafe_offset=m + 4] * g1 + bp[unsafe_offset=m + 5] * g2
            var slot = 0
            for i in range(6):
                var vi = pp[unsafe_offset=6 * t + i]
                if vi < 0:
                    break
                for r in range(3):
                    for c in range(3):
                        dg[unsafe_offset=9 * vi + 3 * r + c] += scale * (
                            G[3 * i + r] * MG[3 * i + c]
                            + G[18 + 3 * i + r] * MG[18 + 3 * i + c]
                            + G[36 + 3 * i + r] * MG[36 + 3 * i + c]
                        )
                for j in range(i + 1, 6):
                    var p = ppp[unsafe_offset=15 * t + slot]
                    slot += 1
                    if p < 0:
                        continue
                    # the pair's block is (lower vertex, higher vertex)
                    var lo = i if vi < pp[unsafe_offset=6 * t + j] else j
                    var hi = i + j - lo
                    for r in range(3):
                        for c in range(3):
                            od[unsafe_offset=9 * p + 3 * r + c] += scale * (
                                G[3 * lo + r] * MG[3 * hi + c]
                                + G[18 + 3 * lo + r] * MG[18 + 3 * hi + c]
                                + G[36 + 3 * lo + r] * MG[36 + 3 * hi + c]
                            )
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
