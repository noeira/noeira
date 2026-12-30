"""`<flexcomp type="grid" dim="2">`, a shell (cloth), compiled here.

What MuJoCo 4.2's compiler does for a 2D grid whose every vertex is a body
(`dof="full"`, the default), read in `user_mesh.cc` (`GridData`),
`user_flexcomp.cc` (`mjCFlexcomp::Make`, `mjCFlex::Compile`,
`CreateFlapStencil`, `ComputeStiffness<Stencil2D>`, `MetricTensor`,
`ComputeShellBending`) and written out as one routine, `compile_shell_grid`,
whose arrays are held one by one against MuJoCo's compiled model
(`tests/physics3d/test_flex_shell_compile_vs_mujoco.mojo`):

- VERTICES (`GridData`): `count[0] x count[1]` points `spacing` apart,
  centred, then moved to `pos`; index `ix*ny + iy`. Each is a body on three
  world slides named `name_<i>`, of mass `mass / n` and inertia `mass/n *
  2 inertiabox^2 / 3` on each axis.
- TRIANGLES: two per lattice square, `(0, 1, 2)` and `(0, 2, 3)` of its
  corners `(ix, iy) (ix+1, iy) (ix+1, iy+1) (ix, iy+1)`.
- EDGES: each triangle's local edges `(1, 2) (2, 0) (0, 1)` in triangle
  order, numbered at first sight, stored lower vertex first (`flex_edge`);
  each triangle's three edge numbers (`flex_elemedge`).
- FLAPS (`CreateFlapStencil`, `flex_edgeflap`): per edge, the vertex
  opposite it in the triangle that first named it, and in the second
  (-1 on the boundary).
- MEMBRANE (`elastic2d` stretch or both): per triangle the packed
  symmetric 3 x 3 metric of `MetricTensor`, 21 numbers per triangle of which
  the first 6 are used; Lame's parameters in plane stress, the measure the
  area times the thickness.
- BENDING (`elastic2d` bend or both, `ComputeShellBending`, MuJoCo 4.2): the
  rest angle of each inner edge, then per triangle the 3 x 3 matrix on its
  edges' angles of an area-weighted Crouzeix-Raviart plate of rigidity
  `E t^3 / (12 (1 - nu^2))` (`flex/bend.mojo` states what it means).
- REST LENGTHS: the edges' lengths at the rest positions, as `mj_flex`
  measures them.

NOT HERE (`read_flexcomps` refuses each by name): rotated flexcomps, pins,
a flexcomp inside a body, the other grid `dof`s, yield, `selfcollide`.
"""

from std.math import abs, atan2, sqrt

comptime _MJEPS: Float64 = 1e-14


struct ShellGrid[DTYPE: DType](Movable):
    """A compiled 2D grid flex: MuJoCo's `flex_*` arrays for it, and its
    vertex bodies."""

    var nvert: Int
    var vert: List[Scalar[Self.DTYPE]]
    var elem: List[Int]
    var edge: List[Int]
    var elemedge: List[Int]
    var flap: List[Int]
    # 21 per triangle (MuJoCo's stride), empty without a membrane
    var stiffness: List[Scalar[Self.DTYPE]]
    # one per edge then 6 per triangle, empty without bending
    var bending: List[Scalar[Self.DTYPE]]
    var length0: List[Scalar[Self.DTYPE]]
    var body_mass: Scalar[Self.DTYPE]
    var body_inertia: Scalar[Self.DTYPE]

    def __init__(out self):
        self.nvert = 0
        self.vert = List[Scalar[Self.DTYPE]]()
        self.elem = List[Int]()
        self.edge = List[Int]()
        self.elemedge = List[Int]()
        self.flap = List[Int]()
        self.stiffness = List[Scalar[Self.DTYPE]]()
        self.bending = List[Scalar[Self.DTYPE]]()
        self.length0 = List[Scalar[Self.DTYPE]]()
        self.body_mass = Scalar[Self.DTYPE](0)
        self.body_inertia = Scalar[Self.DTYPE](0)

    def membrane(self) -> List[Scalar[Self.DTYPE]]:
        """The 6 numbers per triangle `FlexShell` takes, or none."""
        var out = List[Scalar[Self.DTYPE]]()
        if len(self.stiffness) == 0:
            return out^
        for t in range(len(self.elem) // 3):
            for q in range(6):
                out.append(self.stiffness[21 * t + q])
        return out^


# `elastic2d`: none 0, bend 1, stretch 2, both 3 (`mjtElastic2D`)
comptime ELASTIC2D_NONE = 0
comptime ELASTIC2D_BEND = 1
comptime ELASTIC2D_STRETCH = 2
comptime ELASTIC2D_BOTH = 3


@always_inline
def _ea(e: Int) -> Int:
    return 1 if e == 0 else (2 if e == 1 else 0)


@always_inline
def _eb(e: Int) -> Int:
    return 2 if e == 0 else (0 if e == 1 else 1)


def _cross[S: DType](
    b0: Scalar[S], b1: Scalar[S], b2: Scalar[S], c0: Scalar[S], c1: Scalar[S], c2: Scalar[S],
) -> Array[Scalar[S], 3]:
    """`mjuu_crossvec`."""
    var a = Array[Scalar[S], 3](fill=Scalar[S](0))
    a[0] = b1 * c2 - b2 * c1
    a[1] = b2 * c0 - b0 * c2
    a[2] = b0 * c1 - b1 * c0
    return a^


def _dot3[S: DType](a: Array[Scalar[S], 3], b: Array[Scalar[S], 3]) -> Scalar[S]:
    """`mjuu_dot3`."""
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _normvec[S: DType](mut v: Array[Scalar[S], 3]) -> Scalar[S]:
    """`mjuu_normvec`: the norm (0 under mjEPS), `v` divided by it unless it
    is within mjEPS of 1."""
    var nrm = Scalar[S](0)
    for i in range(3):
        nrm += v[i] * v[i]
    if nrm < Scalar[S](_MJEPS):
        return Scalar[S](0)
    nrm = sqrt(nrm)
    if abs(nrm - Scalar[S](1)) > Scalar[S](_MJEPS):
        for i in range(3):
            v[i] = v[i] / nrm
    return nrm


def _sub[S: DType](x: List[Scalar[S]], a: Int, b: Int) -> Array[Scalar[S], 3]:
    """`x[a] - x[b]`, vertices."""
    var r = Array[Scalar[S], 3](fill=Scalar[S](0))
    for k in range(3):
        r[k] = x[3 * a + k] - x[3 * b + k]
    return r^


def _area_stencil[S: DType](x: List[Scalar[S]], v0: Int, v1: Int, v2: Int) -> Scalar[S]:
    """`ComputeVolume<Stencil2D>`: through `mjuu_normvec`."""
    var e1 = _sub[S](x, v1, v0)
    var e2 = _sub[S](x, v2, v0)
    var n = _cross[S](e1[0], e1[1], e1[2], e2[0], e2[1], e2[2])
    return _normvec[S](n) / Scalar[S](2)


def _membrane[S: DType](
    mut k: List[Scalar[S]], x: List[Scalar[S]], v: Array[Int, 3], t: Int,
    young: Scalar[S], poisson: Scalar[S], thickness: Scalar[S],
):
    """`ComputeStiffness<Stencil2D>` and `MetricTensor` into `k[21 t:]`."""
    comptime Sc = Scalar[S]
    var volume = _area_stencil[S](x, v[0], v[1], v[2])
    var measure = abs(volume) * thickness
    var mu = young / (Sc(2) * (Sc(1) + poisson))
    var lam = young * poisson / (Sc(1) - poisson * poisson)
    var mu_k = mu * measure
    var la_k = lam / Sc(2) * measure
    # `ComputeBasis<Stencil2D>`: faces (1, 2) (2, 0) (0, 1); edge e takes
    # faceL = face[e1], faceR = face[e2] with (e1, e2) = edge2face[e], the
    # same table as the faces
    var basis = List[Sc](length=27, fill=Sc(0))
    for e in range(3):
        var fl = _ea(e)
        var fr = _eb(e)
        var l0 = v[_ea(fl)]
        var l1 = v[_eb(fl)]
        var r0 = v[_ea(fr)]
        var r1 = v[_eb(fr)]
        var el = _sub[S](x, l0, l1)
        var er = _sub[S](x, r1, r0)
        var nrm = _cross[S](er[0], er[1], er[2], el[0], el[1], el[2])
        _ = _normvec[S](nrm)
        var bl = _cross[S](nrm[0], nrm[1], nrm[2], el[0], el[1], el[2])
        var br = _cross[S](er[0], er[1], er[2], nrm[0], nrm[1], nrm[2])
        for i in range(3):
            for j in range(3):
                basis[9 * e + 3 * i + j] = (bl[i] * br[j] + br[i] * bl[j]) / (
                    Sc(8) * volume * volume
                )
    var trE = Array[Sc, 3](fill=Sc(0))
    for e in range(3):
        for i in range(3):
            trE[e] += basis[9 * e + 4 * i]
    var trEE = Array[Sc, 9](fill=Sc(0))
    for e1 in range(3):
        for e2 in range(3):
            for i in range(3):
                for j in range(3):
                    trEE[3 * e1 + e2] += basis[9 * e1 + 3 * i + j] * basis[9 * e2 + 3 * j + i]
    var kk = Array[Sc, 9](fill=Sc(0))
    for e1 in range(3):
        for e2 in range(3):
            kk[3 * e1 + e2] = mu_k * trEE[3 * e1 + e2] + la_k * trE[e2] * trE[e1]
    var id = 0
    for e1 in range(3):
        for e2 in range(e1, 3):
            k[21 * t + id] = kk[3 * e1 + e2]
            id += 1


def _shell_bending[S: DType](
    x: List[Scalar[S]], elem: List[Int], elemedge: List[Int], edge: List[Int],
    flap: List[Int], rigidity: Scalar[S], poisson: Scalar[S],
) -> List[Scalar[S]]:
    """`ComputeShellBending` (MuJoCo 4.2): the rest angle of each edge, then
    of each triangle the upper triangle of its 3 x 3 stiffness on its edges'
    angles, in the order of `elemedge`. A boundary edge has angle 0 and no
    part in its triangle's matrix."""
    comptime assert S.is_floating_point(), "S must be a floating point type"
    comptime Sc = Scalar[S]
    comptime TINY = Sc(1e-15)
    var nt = len(elem) // 3
    var ne = len(edge) // 2
    var out = List[Sc](length=ne + 6 * nt, fill=Sc(0))
    var area = List[Sc](length=nt, fill=Sc(0))
    var nrm = List[Sc](length=3 * nt, fill=Sc(0))
    for t in range(nt):
        var e1 = _sub[S](x, elem[3 * t + 1], elem[3 * t])
        var e2 = _sub[S](x, elem[3 * t + 2], elem[3 * t])
        var c = _cross[S](e1[0], e1[1], e1[2], e2[0], e2[1], e2[2])
        var length = sqrt(_dot3[S](c, c))
        if length > TINY:
            area[t] = Sc(0.5) * length
            for k in range(3):
                nrm[3 * t + k] = c[k] / length
    # the triangles of each edge's two flaps
    var side = List[Int](length=2 * ne, fill=-1)
    for t in range(nt):
        for k in range(3):
            var e = elemedge[3 * t + k]
            var opp = elem[3 * t + k]
            if flap[2 * e] == opp and side[2 * e] < 0:
                side[2 * e] = t
            elif flap[2 * e + 1] == opp and side[2 * e + 1] < 0:
                side[2 * e + 1] = t
    for e in range(ne):
        if flap[2 * e + 1] < 0:
            continue
        var e0 = _sub[S](x, edge[2 * e + 1], edge[2 * e])
        var e1 = _sub[S](x, flap[2 * e], edge[2 * e])
        var e2 = _sub[S](x, flap[2 * e + 1], edge[2 * e])
        var n1 = _cross[S](e0[0], e0[1], e0[2], e1[0], e1[1], e1[2])
        var n2 = _cross[S](e2[0], e2[1], e2[2], e0[0], e0[1], e0[2])
        var l2 = _dot3[S](e0, e0)
        if (
            l2 <= TINY * TINY or _dot3[S](n1, n1) <= TINY * TINY
            or _dot3[S](n2, n2) <= TINY * TINY
        ):
            continue
        var c = _cross[S](n1[0], n1[1], n1[2], n2[0], n2[1], n2[2])
        out[e] = atan2(_dot3[S](c, e0) / sqrt(l2), _dot3[S](n1, n2))
    for t in range(nt):
        if area[t] <= TINY:
            continue
        # the triangle's own frame
        var u = _sub[S](x, elem[3 * t + 1], elem[3 * t])
        var ulen = sqrt(_dot3[S](u, u))
        if ulen <= TINY:
            continue
        for k in range(3):
            u[k] = u[k] / ulen
        var n = Array[Sc, 3](fill=Sc(0))
        for k in range(3):
            n[k] = nrm[3 * t + k]
        var v = _cross[S](n[0], n[1], n[2], u[0], u[1], u[2])
        var dp = _sub[S](x, elem[3 * t + 2], elem[3 * t])
        var px = Array[Sc, 3](fill=Sc(0))
        var py = Array[Sc, 3](fill=Sc(0))
        px[1] = ulen
        px[2] = _dot3[S](dp, u)
        py[2] = _dot3[S](dp, v)
        # the curvature (uu, vv, uv) an angle at each edge makes
        var B = Array[Sc, 9](fill=Sc(0))
        for k in range(3):
            var e = elemedge[3 * t + k]
            if flap[2 * e + 1] < 0:
                continue
            var s = 0 if side[2 * e] == t else (1 if side[2 * e + 1] == t else -1)
            if s < 0:
                continue
            var other = side[2 * e + 1 - s]
            if other < 0:
                continue
            var both = area[t] + area[other]
            if both <= TINY:
                continue
            var ex = px[_eb(k)] - px[_ea(k)]
            var ey = py[_eb(k)] - py[_ea(k)]
            var lk = sqrt(ex * ex + ey * ey)
            if lk <= TINY:
                continue
            var nu = ey / lk
            var nv = -ex / lk
            # the angle's sign, by this triangle's normal
            var f0 = _sub[S](x, edge[2 * e + 1], edge[2 * e])
            var f1 = _sub[S](x, flap[2 * e + s], edge[2 * e])
            var nf = _cross[S](f0[0], f0[1], f0[2], f1[0], f1[1], f1[2])
            if s == 1:
                nf = _cross[S](f1[0], f1[1], f1[2], f0[0], f0[1], f0[2])
            var sgn = Sc(1) if _dot3[S](n, nf) >= Sc(0) else Sc(-1)
            var coeff = sgn * lk / both
            B[k] = coeff * nu * nu
            B[3 + k] = coeff * nv * nv
            B[6 + k] = coeff * nu * nv
        var scale = area[t] * rigidity
        var at = ne + 6 * t
        for i in range(3):
            for j in range(i, 3):
                out[at] = scale * (
                    B[i] * B[j] + B[3 + i] * B[3 + j]
                    + poisson * (B[i] * B[3 + j] + B[3 + i] * B[j])
                    + Sc(2) * (Sc(1) - poisson) * B[6 + i] * B[6 + j]
                )
                at += 1
    return out^


@no_inline
def _mul[DTYPE: DType](a: Scalar[DTYPE], b: Scalar[DTYPE]) -> Scalar[DTYPE]:
    """`a * b` rounded on its own: the call boundary keeps LLVM from fusing
    it into the sum that uses it (MuJoCo's compiler rounds each)."""
    return a * b


def _rot_vec_quat[
    DTYPE: DType
](v: Array[Scalar[DTYPE], 3], q: Array[Scalar[DTYPE], 4]) -> Array[Scalar[DTYPE], 3]:
    """`mjuu_rotVecQuat` (user_util.cc): a zero vector stays zero, the
    identity copies, else `t = w v + q x v`, `v + 2 q x t`.

    ⚠ EVERY PRODUCT ROUNDED ON ITS OWN (`_mul`), as MuJoCo's binaries since
    4.1 round it. Those before fused some of them (clang's default on arm64),
    and 5 of the 84 coordinates of a rotated 7 x 4 grid differ by one ulp
    between the two."""
    comptime S = Scalar[DTYPE]
    if v[0] == S(0) and v[1] == S(0) and v[2] == S(0):
        return Array[S, 3](fill=S(0))
    if q[0] == S(1) and q[1] == S(0) and q[2] == S(0) and q[3] == S(0):
        return v.copy()
    var t0 = _mul[DTYPE](q[0], v[0]) + _mul[DTYPE](q[2], v[2]) - _mul[DTYPE](q[3], v[1])
    var t1 = _mul[DTYPE](q[0], v[1]) + _mul[DTYPE](q[3], v[0]) - _mul[DTYPE](q[1], v[2])
    var t2 = _mul[DTYPE](q[0], v[2]) + _mul[DTYPE](q[1], v[1]) - _mul[DTYPE](q[2], v[0])
    var r = Array[S, 3](fill=S(0))
    r[0] = v[0] + _mul[DTYPE](S(2), _mul[DTYPE](q[2], t2) - _mul[DTYPE](q[3], t1))
    r[1] = v[1] + _mul[DTYPE](S(2), _mul[DTYPE](q[3], t0) - _mul[DTYPE](q[1], t2))
    r[2] = v[2] + _mul[DTYPE](S(2), _mul[DTYPE](q[1], t1) - _mul[DTYPE](q[2], t0))
    return r^


def compile_shell_grid[
    DTYPE: DType
](
    cx: Int,
    cy: Int,
    sx: Scalar[DTYPE],
    sy: Scalar[DTYPE],
    pos: Array[Scalar[DTYPE], 3],
    mass: Scalar[DTYPE],
    inertiabox: Scalar[DTYPE],
    young: Scalar[DTYPE],
    poisson: Scalar[DTYPE],
    thickness: Scalar[DTYPE],
    elastic2d: Int,
    # the flexcomp's orientation (w, x, y, z), as `mjs_resolveOrientation`
    # leaves it; identity by default
    qw: Scalar[DTYPE] = Scalar[DTYPE](1),
    qx: Scalar[DTYPE] = Scalar[DTYPE](0),
    qy: Scalar[DTYPE] = Scalar[DTYPE](0),
    qz: Scalar[DTYPE] = Scalar[DTYPE](0),
) raises -> ShellGrid[DTYPE]:
    comptime S = Scalar[DTYPE]
    var quat = Array[S, 4](fill=S(0))
    quat[0] = qw
    quat[1] = qx
    quat[2] = qy
    quat[3] = qz
    if cx < 2 or cy < 2:
        raise Error("compile_shell_grid: a 2D grid needs at least 2 x 2 points")
    var g = ShellGrid[DTYPE]()
    var n = cx * cy
    g.nvert = n
    # `GridData`, then `mjuu_trnVecPose` with the identity (a zero point is
    # rotated to zeros, any other copied; then the position added)
    for ix in range(cx):
        for iy in range(cy):
            var px = sx * (S(ix) - S(0.5) * S(cx - 1))
            var py = sy * (S(iy) - S(0.5) * S(cy - 1))
            g.vert.append(px)
            g.vert.append(py)
            g.vert.append(S(0))
            if ix < cx - 1 and iy < cy - 1:
                var q0 = cy * ix + iy
                var q1 = cy * (ix + 1) + iy
                var q2 = cy * (ix + 1) + iy + 1
                var q3 = cy * ix + iy + 1
                g.elem.append(q0)
                g.elem.append(q1)
                g.elem.append(q2)
                g.elem.append(q0)
                g.elem.append(q2)
                g.elem.append(q3)
    # the rotation (`mjuu_rotVecQuat`), each product rounded on its own
    # as MuJoCo rounds it (`_mul`)
    for i in range(n):
        var v = Array[S, 3](fill=S(0))
        for k in range(3):
            v[k] = g.vert[3 * i + k]
        var r = _rot_vec_quat[DTYPE](v, quat)
        for k in range(3):
            g.vert[3 * i + k] = r[k]
    # ⚠ THE POSE IS ADDED TO THE STORED PRODUCT, NOT IN THE SAME EXPRESSION
    # (`parser/flexcomp.mojo` measured it): in one expression the product and
    # the sum are fused into one rounding, MuJoCo rounds each
    for i in range(n):
        for r in range(3):
            g.vert[3 * i + r] = g.vert[3 * i + r] + pos[r]
    # bodies (`mjCFlexcomp::Make`)
    g.body_mass = mass / S(n)
    g.body_inertia = g.body_mass * (S(2) * inertiabox * inertiabox) / S(3)
    # edges, numbered at first sight; flaps (`CreateFlapStencil`)
    var nt = len(g.elem) // 3
    var index = Dict[Int, Int]()
    g.elemedge = List[Int](length=3 * nt, fill=0)
    for t in range(nt):
        for e in range(3):
            var va = g.elem[3 * t + _ea(e)]
            var vb = g.elem[3 * t + _eb(e)]
            var lo = min(va, vb)
            var hi = max(va, vb)
            var key = lo * n + hi
            var opp = g.elem[3 * t + (_eb(e) + 1) % 3]
            if key in index:
                var k = index[key]
                g.elemedge[3 * t + e] = k
                g.flap[2 * k + 1] = opp
            else:
                var k = len(g.edge) // 2
                index[key] = k
                g.edge.append(lo)
                g.edge.append(hi)
                g.flap.append(opp)
                g.flap.append(-1)
                g.elemedge[3 * t + e] = k
    var ne = len(g.edge) // 2
    # rest lengths (`mj_flex` at qpos0)
    for e in range(ne):
        var u = _sub[DTYPE](g.vert, g.edge[2 * e + 1], g.edge[2 * e])
        g.length0.append(sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]))
    # membrane
    if young > S(0) and (elastic2d == ELASTIC2D_STRETCH or elastic2d == ELASTIC2D_BOTH) and thickness > S(0):
        g.stiffness = List[S](length=21 * nt, fill=S(0))
        for t in range(nt):
            var v = Array[Int, 3](fill=0)
            for i in range(3):
                v[i] = g.elem[3 * t + i]
            _membrane[DTYPE](g.stiffness, g.vert, v, t, young, poisson, thickness)
    # bending
    if young > S(0) and (elastic2d == ELASTIC2D_BEND or elastic2d == ELASTIC2D_BOTH):
        var rigidity = young * thickness * thickness * thickness / (
            S(12) * (S(1) - poisson * poisson)
        )
        g.bending = _shell_bending[DTYPE](
            g.vert, g.elem, g.elemedge, g.edge, g.flap, rigidity, poisson
        )
    return g^
