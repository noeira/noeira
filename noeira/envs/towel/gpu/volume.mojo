"""A volume flex on the device (G6e4): MuJoCo's interpolated flex
(`<flexcomp dof="trilinear">` or `"quadratic"`), its passive force and its
vertices, per world.

The host routines are the reference, and they are MuJoCo's at round-off
(`noeira/physics3d/flex/interp.mojo`, gated by
`tests/physics3d/test_flex_interp_passive_vs_mujoco.mojo`). Each kernel here
is the same arithmetic in the same order, so in float64 it is the host's to
the bit:

- `vpk`, the passive force (`flex_interp_passive`, MuJoCo's
  `mj_flexPassiveInterp`): phase 1, one thread a cell: the cell's rotation
  (`mat2rot`, MuJoCo's iterate from the identity) and each of its nodes'
  elastic and damping contributions, rotated back; phase 2, one thread a
  node: its contributions summed in cell order, as the host adds them cell
  by cell, then the damping scaled once. The cells' rotations are kept
  (`ROT`): `discrete` freezes them for the step's metric.
- `vmk`, the corotated stiffness under `discrete` (`flex/metric.mojo`):
  Mtilde's 3x3 block `dw R'K R` for each pair of nodes that share a cell
  (`dw = h^2 + h * damping`, the rotation `vpk` keeps), and the smooth
  force's shift `-h K qvel`; the host enters the same matrix as the rows
  of the cells' stiffness modes, MuJoCo as the matrix (this form).
- `vvk`, the vertices (`flex_interp_vertices`, `mj_flexInterpVert`): each
  vertex's `(ORDER+1)^3` nodes and shape functions are the host's, computed
  once (`volume_vertex_tables`), so a vertex is one dot product a
  coordinate, summed in the host's order.

The rotation's half-angle sine and cosine are `interp.portable_sin_cos`
(fdlibm's kernels in float64): NVIDIA has no float64 `sin`/`cos` in the
standard library, and its float32 ones are approximations. They are within
an ulp of a libm's, so the iterate is the host's to an ulp or two (FMA
contraction aside).

The flex is centred and its nodes sit on three world-axis slides (the host
routines' assumption, asserted by their gate), so a node's world position
and velocity are what the caller passes: rest position plus `qpos`, and
`qvel`.

`ORDER` is the flex's (1 trilinear, 2 quadratic), a compile-time parameter:
a cell's state is `3 (ORDER+1)^3` values a thread (81 at order 2), in
registers and local memory.

PER-WORLD PARAMETERS (`volume_params.mojo`): `vpk` and `vmk` read a
world's factors from `PW`: the stiffness factor (`PW_STIFF`, young x size)
on `K`, the damping factor on the flex's damping, the size on the rest
positions (`params.rest_pos`, about the block's base). At factors of 1
every product is the scene's to the bit.
"""

from std.math import sqrt
from max.gpu import thread_idx, block_idx
from max.gpu.sync import barrier

from noeira.physics3d.flex.interp import (
    flex_phi,
    flex_dphi,
    quat_to_mat9,
    mat2rot,
    flex_cell_lookup,
    flex_basis,
    FLEX_MINVAL,
)
from .config import TOWEL_GDT
from .params import NPW, PW_DAMP, PW_SIZE, PW_CX, rest_pos
from .volume_params import PW_STIFF

comptime GDT = TOWEL_GDT
comptime F = Scalar[GDT]
comptime P = Pointer[F, MutAnyOrigin]
comptime X = Float64
comptime PX = Pointer[X, MutAnyOrigin]
comptime PI = Pointer[Int32, MutAnyOrigin]
comptime VTPB = 128  # a world's threads, over its cells, then its nodes


@always_inline
def npe_of(order: Int) -> Int:
    """A cell's nodes."""
    return (order + 1) * (order + 1) * (order + 1)


@always_inline
def _cell_rotation[ORDER: Int](
    xe: Array[F, 3 * (ORDER + 1) * (ORDER + 1) * (ORDER + 1)], dref: Array[F, 3]
) -> Array[F, 4]:
    """`flex_cell_rotation` on a cell's node positions: the quaternion
    `(w, x, y, z)` that takes the world to the cell's corotated frame."""
    comptime ZERO = F(0)
    comptime PC = F(0.5)
    var mat = Array[F, 9](fill=ZERO)
    var n = 0
    comptime for i in range(ORDER + 1):
        comptime for j in range(ORDER + 1):
            comptime for k in range(ORDER + 1):
                var g0 = flex_dphi[GDT](PC, i, ORDER) * flex_phi[GDT](PC, j, ORDER) * flex_phi[GDT](PC, k, ORDER)
                var g1 = flex_phi[GDT](PC, i, ORDER) * flex_dphi[GDT](PC, j, ORDER) * flex_phi[GDT](PC, k, ORDER)
                var g2 = flex_phi[GDT](PC, i, ORDER) * flex_phi[GDT](PC, j, ORDER) * flex_dphi[GDT](PC, k, ORDER)
                for r in range(3):
                    var x = xe[3 * n + r]
                    mat[3 * r + 0] += x * g0
                    mat[3 * r + 1] += x * g1
                    mat[3 * r + 2] += x * g2
                n += 1
    for c in range(3):
        if dref[c] > F(FLEX_MINVAL):
            var inv = F(1) / dref[c]
            mat[c] = mat[c] * inv
            mat[3 + c] = mat[3 + c] * inv
            mat[6 + c] = mat[6 + c] * inv
    var q = Array[F, 4](fill=ZERO)
    q[0] = F(1)
    _ = mat2rot[GDT, PORTABLE_TRIG=True](mat, q)
    q[1] = -q[1]
    q[2] = -q[2]
    q[3] = -q[3]
    return q^


@always_inline
def _rest(N0: PX, PW: PX, w: Int, g: Int, r: Int) -> F:
    """Node g's rest coordinate r in world w (its size about its centre)."""
    return F(rest_pos(N0[unsafe_offset=3 * g + r], PW[unsafe_offset=w * NPW + PW_CX + r], PW[unsafe_offset=w * NPW + PW_SIZE]))


def vpk[ORDER: Int](
    NODE0: PX, STIFF: P, XN: PX, VN: PX, CB: P, ROT: P, FRC: P, DMP: P, NCP: PI, NCL: PI,
    cx_: Int64, cy_: Int64, cz_: Int64, damping: Float64, PW: PX,
):
    """World w's node forces: FRC the elastic force, DMP the damping force
    (times the flex's damping), 3 per node, `flex_interp_passive`'s, at the
    world's parameters (`PW`: K times the stiffness factor, the damping
    times its factor, the rest positions at its size). XN and
    VN are the nodes' world positions and velocities (3 per node, the
    world's at `w * 3 * nn`). CB holds each cell's 6 values a node (elastic
    then damping, world frame), ROT each cell's rotation (row-major, world
    to cell). NCP / NCL: node n's contributions, `cell * NPE + local` in
    increasing cell order."""
    comptime NPE = (ORDER + 1) * (ORDER + 1) * (ORDER + 1)
    comptime ND = 3 * NPE
    var w = block_idx.x
    var t = thread_idx.x
    var cx = Int(cx_)
    var cy = Int(cy_)
    var cz = Int(cz_)
    var ny = cy * ORDER + 1
    var nz = cz * ORDER + 1
    var nn = (cx * ORDER + 1) * ny * nz
    var ncell = cx * cy * cz
    var xb = w * 3 * nn
    var cbw = w * ncell * NPE * 6
    var kf = F(PW[unsafe_offset=w * NPW + PW_STIFF])
    var dampw = F(damping * PW[unsafe_offset=w * NPW + PW_DAMP])
    # 1. each cell: its rotation, then its nodes' contributions
    var fe = t
    while fe < ncell:
        var k0 = fe * ND * ND
        var cb = cbw + fe * NPE * 6
        if STIFF[unsafe_offset=k0] == F(0):
            # an empty cell (the body does not reach it): nothing
            for q in range(NPE * 6):
                CB[unsafe_offset=cb + q] = F(0)
            for q in range(9):
                ROT[unsafe_offset=(w * ncell + fe) * 9 + q] = F(1) if q % 4 == 0 else F(0)
            fe += VTPB
            continue
        var ci = fe // (cy * cz)
        var cj = (fe // cz) % cy
        var ck = fe % cz
        var idx = Array[Int32, NPE](fill=0)
        var xe = Array[F, ND](fill=F(0))
        var ve = Array[F, ND](fill=F(0))
        var local = 0
        comptime for li in range(ORDER + 1):
            comptime for lj in range(ORDER + 1):
                comptime for lk in range(ORDER + 1):
                    var g = (ci * ORDER + li) * ny * nz + (cj * ORDER + lj) * nz + (ck * ORDER + lk)
                    idx[local] = Int32(g)
                    for r in range(3):
                        xe[3 * local + r] = F(XN[unsafe_offset=xb + 3 * g + r])
                        ve[3 * local + r] = F(VN[unsafe_offset=xb + 3 * g + r])
                    local += 1
        var g_lo = (ci * ORDER) * ny * nz + (cj * ORDER) * nz + ck * ORDER
        var g_hi = ((ci + 1) * ORDER) * ny * nz + ((cj + 1) * ORDER) * nz + (ck + 1) * ORDER
        var dref = Array[F, 3](fill=F(0))
        for r in range(3):
            dref[r] = _rest(NODE0, PW, w, g_hi, r) - _rest(NODE0, PW, w, g_lo, r)
        var q = _cell_rotation[ORDER](xe, dref)
        var rm = quat_to_mat9[GDT](q)
        for k in range(9):
            ROT[unsafe_offset=(w * ncell + fe) * 9 + k] = rm[k]
        # into the corotated frame: positions become displacements
        var de = Array[F, ND](fill=F(0))
        for n in range(NPE):
            var px = xe[3 * n]
            var py = xe[3 * n + 1]
            var pz = xe[3 * n + 2]
            var vx = ve[3 * n]
            var vy = ve[3 * n + 1]
            var vz = ve[3 * n + 2]
            var g = Int(idx[n])
            for r in range(3):
                de[3 * n + r] = rm[3 * r] * px + rm[3 * r + 1] * py + rm[3 * r + 2] * pz - _rest(NODE0, PW, w, g, r)
                ve[3 * n + r] = rm[3 * r] * vx + rm[3 * r + 1] * vy + rm[3 * r + 2] * vz
        # K times displacement and K times velocity, rotated back
        for n in range(NPE):
            var fs0 = F(0)
            var fs1 = F(0)
            var fs2 = F(0)
            var fd0 = F(0)
            var fd1 = F(0)
            var fd2 = F(0)
            for col in range(ND):
                var d_c = de[col]
                var v_c = ve[col]
                var ka = STIFF[unsafe_offset=k0 + (3 * n) * ND + col]
                var kb = STIFF[unsafe_offset=k0 + (3 * n + 1) * ND + col]
                var kc = STIFF[unsafe_offset=k0 + (3 * n + 2) * ND + col]
                fs0 += ka * d_c
                fs1 += kb * d_c
                fs2 += kc * d_c
                fd0 += ka * v_c
                fd1 += kb * v_c
                fd2 += kc * v_c
            fs0 = fs0 * kf
            fs1 = fs1 * kf
            fs2 = fs2 * kf
            fd0 = fd0 * kf
            fd1 = fd1 * kf
            fd2 = fd2 * kf
            for r in range(3):
                CB[unsafe_offset=cb + 6 * n + r] = rm[r] * fs0 + rm[3 + r] * fs1 + rm[6 + r] * fs2
                CB[unsafe_offset=cb + 6 * n + 3 + r] = rm[r] * fd0 + rm[3 + r] * fd1 + rm[6 + r] * fd2
        fe += VTPB
    barrier()
    # 2. each node: its contributions in cell order (the host adds cell by cell)
    var nd_ = t
    while nd_ < nn:
        var f0 = F(0)
        var f1 = F(0)
        var f2 = F(0)
        var d0 = F(0)
        var d1 = F(0)
        var d2 = F(0)
        for p in range(Int(NCP[unsafe_offset=nd_]), Int(NCP[unsafe_offset=nd_ + 1])):
            var o = cbw + Int(NCL[unsafe_offset=p]) * 6
            f0 += CB[unsafe_offset=o]
            f1 += CB[unsafe_offset=o + 1]
            f2 += CB[unsafe_offset=o + 2]
            d0 += CB[unsafe_offset=o + 3]
            d1 += CB[unsafe_offset=o + 4]
            d2 += CB[unsafe_offset=o + 5]
        var ob = xb + 3 * nd_
        FRC[unsafe_offset=ob] = f0
        FRC[unsafe_offset=ob + 1] = f1
        FRC[unsafe_offset=ob + 2] = f2
        DMP[unsafe_offset=ob] = d0 * dampw
        DMP[unsafe_offset=ob + 1] = d1 * dampw
        DMP[unsafe_offset=ob + 2] = d2 * dampw
        nd_ += VTPB


def vvk[ORDER: Int](VI: PI, VB: PX, XN: PX, XV: PX, nn_: Int64, nvert_: Int64):
    """World w's vertices from its nodes (`flex_interp_vertices`): vertex v
    is `sum_j XN[VI[v, j]] VB[v, j]` over its cell's nodes, in the host's
    order; positions in float64 (the chain's `MIX`)."""
    comptime NPE = (ORDER + 1) * (ORDER + 1) * (ORDER + 1)
    var w = block_idx.x
    var nn = Int(nn_)
    var nvert = Int(nvert_)
    var xb = w * 3 * nn
    var vb = w * 3 * nvert
    var v = thread_idx.x
    while v < nvert:
        var r0 = X(0)
        var r1 = X(0)
        var r2 = X(0)
        for j in range(NPE):
            var g = Int(VI[unsafe_offset=v * NPE + j])
            var b = VB[unsafe_offset=v * NPE + j]
            r0 += XN[unsafe_offset=xb + 3 * g] * b
            r1 += XN[unsafe_offset=xb + 3 * g + 1] * b
            r2 += XN[unsafe_offset=xb + 3 * g + 2] * b
        XV[unsafe_offset=vb + 3 * v] = r0
        XV[unsafe_offset=vb + 3 * v + 1] = r1
        XV[unsafe_offset=vb + 3 * v + 2] = r2
        v += VTPB


def volume_node_cells(order: Int, cx: Int, cy: Int, cz: Int, mut ncp: List[Int32], mut ncl: List[Int32]):
    """Each node's contributions (`vpk`'s NCP / NCL): `cell * NPE + local`
    for every cell that holds it, in increasing cell order."""
    var npe = npe_of(order)
    var ny = cy * order + 1
    var nz = cz * order + 1
    var nn = (cx * order + 1) * ny * nz
    var lists = List[List[Int32]]()
    for _ in range(nn):
        lists.append(List[Int32]())
    for fe in range(cx * cy * cz):
        var ci = fe // (cy * cz)
        var cj = (fe // cz) % cy
        var ck = fe % cz
        var local = 0
        for li in range(order + 1):
            for lj in range(order + 1):
                for lk in range(order + 1):
                    var g = (ci * order + li) * ny * nz + (cj * order + lj) * nz + (ck * order + lk)
                    lists[g].append(Int32(fe * npe + local))
                    local += 1
    ncp.clear()
    ncl.clear()
    ncp.append(0)
    for g in range(nn):
        for e in lists[g]:
            ncl.append(e)
        ncp.append(Int32(len(ncl)))


def volume_vertex_tables(
    order: Int, cx: Int, cy: Int, cz: Int, vert0: List[Float64], vertcell: List[Int],
    mut vi: List[Int32], mut vb: List[Float64],
):
    """Each vertex's nodes and shape functions (`vvk`'s VI / VB), the host's
    `flex_cell_lookup` and `flex_basis` in float64."""
    var npe = npe_of(order)
    var idx = List[Int](length=npe, fill=0)
    var basis = List[Float64](length=npe, fill=0.0)
    var coord = Array[Float64, 3](fill=0.0)
    var local = Array[Float64, 3](fill=0.0)
    vi.clear()
    vb.clear()
    for v in range(len(vertcell)):
        for a in range(3):
            coord[a] = vert0[3 * v + a]
        flex_cell_lookup[DType.float64](coord, cx, cy, cz, order, vertcell[v], local, idx)
        flex_basis[DType.float64](local, order, basis)
        for j in range(npe):
            vi.append(Int32(idx[j]))
            vb.append(basis[j])


def vmk[ORDER: Int](
    STIFF: P, ROT: P, VN: PX, CB2: P, PP: PI, PB: PI, PC: PI, PL: PI, MB: P, SH: P,
    cx_: Int64, cy_: Int64, cz_: Int64, npair_: Int64, h64: Float64, damping: Float64, dw0: F, PW: PX,
):
    """World w's corotated stiffness under `discrete` (`flex/metric.mojo`):
    for each pair of nodes that share a cell, the 3x3 block `dw * sum over
    the cells R' K_ab R` of Mtilde (`dw = h^2 + h * damping`, `K` MINUS the
    stored matrix, `R` the cell's rotation `vpk` left in ROT), into MB (9
    a pair, row-major); and each node's share of the smooth force's shift
    `-h K qvel` into SH (3 a node). VN are the nodes' velocities (3 a node,
    the world's at `w * 3 * nn`).

    Phase 1, one thread a cell: its NPE^2 blocks `R' K_ab R` into CB2.
    Phase 2, one thread a node a: its pairs (a, b), b ascending (PP; PB the
    b of each), each the sum of its cells' blocks in cell order (PC / PL:
    `cell * NPE^2 + la * NPE + lb`). Mtilde is stored with both
    triangles, so (a, b) and (b, a) are both pairs.

    The host enters the same matrix as rows `D J'J` over the cell's
    stiffness modes (`flex_stiffness_modes`, a residual below 1e-11 of the
    largest diagonal), MuJoCo as the matrix itself (`mj_effBuild`); this is
    MuJoCo's form.

    At world w's parameters (`PW`): K times the stiffness factor, `dw`
    from the damping times its factor (`h^2 + h * damping`, in float64); at
    a factor of 1 the host's `dw0` (the device would contract the sum into
    an FMA and round it otherwise)."""
    comptime NPE = (ORDER + 1) * (ORDER + 1) * (ORDER + 1)
    comptime ND = 3 * NPE
    var w = block_idx.x
    var t = thread_idx.x
    var cx = Int(cx_)
    var cy = Int(cy_)
    var cz = Int(cz_)
    var ny = cy * ORDER + 1
    var nz = cz * ORDER + 1
    var nn = (cx * ORDER + 1) * ny * nz
    var ncell = cx * cy * cz
    var npair = Int(npair_)
    var cbw = w * ncell * NPE * NPE * 9
    var kf = F(PW[unsafe_offset=w * NPW + PW_STIFF])
    var fdamp = PW[unsafe_offset=w * NPW + PW_DAMP]
    var dw = dw0 if fdamp == 1.0 else F(h64 * h64 + h64 * (damping * fdamp))
    var h = F(h64)
    # 1. each cell's blocks
    var fe = t
    while fe < ncell:
        var k0 = fe * ND * ND
        var cb = cbw + fe * NPE * NPE * 9
        var rm = Array[F, 9](fill=F(0))
        for k in range(9):
            rm[k] = ROT[unsafe_offset=(w * ncell + fe) * 9 + k]
        for la in range(NPE):
            for lb in range(NPE):
                # T = K_ab R, then R' T (K = -STIFF)
                var tt = Array[F, 9](fill=F(0))
                for k in range(3):
                    for j in range(3):
                        var s = F(0)
                        for l in range(3):
                            s += -STIFF[unsafe_offset=k0 + (3 * la + k) * ND + 3 * lb + l] * rm[3 * l + j]
                        tt[3 * k + j] = s
                var o = cb + (la * NPE + lb) * 9
                for i in range(3):
                    for j in range(3):
                        CB2[unsafe_offset=o + 3 * i + j] = rm[i] * tt[j] + rm[3 + i] * tt[3 + j] + rm[6 + i] * tt[6 + j]
        fe += VTPB
    barrier()
    # 2. each node's pairs, and its shift
    var a = t
    while a < nn:
        var s0 = F(0)
        var s1 = F(0)
        var s2 = F(0)
        for p in range(Int(PP[unsafe_offset=a]), Int(PP[unsafe_offset=a + 1])):
            var acc = Array[F, 9](fill=F(0))
            for q in range(Int(PC[unsafe_offset=p]), Int(PC[unsafe_offset=p + 1])):
                var o = cbw + Int(PL[unsafe_offset=q]) * 9
                for k in range(9):
                    acc[k] += CB2[unsafe_offset=o + k]
            for k in range(9):
                acc[k] = acc[k] * kf
            var mb = (w * npair + p) * 9
            for k in range(9):
                MB[unsafe_offset=mb + k] = dw * acc[k]
            var b = Int(PB[unsafe_offset=p])
            var v0 = F(VN[unsafe_offset=w * 3 * nn + 3 * b])
            var v1 = F(VN[unsafe_offset=w * 3 * nn + 3 * b + 1])
            var v2 = F(VN[unsafe_offset=w * 3 * nn + 3 * b + 2])
            s0 += acc[0] * v0 + acc[1] * v1 + acc[2] * v2
            s1 += acc[3] * v0 + acc[4] * v1 + acc[5] * v2
            s2 += acc[6] * v0 + acc[7] * v1 + acc[8] * v2
        SH[unsafe_offset=w * 3 * nn + 3 * a] = -h * s0
        SH[unsafe_offset=w * 3 * nn + 3 * a + 1] = -h * s1
        SH[unsafe_offset=w * 3 * nn + 3 * a + 2] = -h * s2
        a += VTPB


def volume_pair_tables(
    order: Int, cx: Int, cy: Int, cz: Int,
    mut pp: List[Int32], mut pb: List[Int32], mut pc: List[Int32], mut pl: List[Int32],
):
    """`vmk`'s pairs: node a's pairs (a, b) with b ascending (PP, PB), each
    pair's blocks `cell * NPE^2 + la * NPE + lb` in increasing cell order
    (PC, PL)."""
    var npe = npe_of(order)
    var ny = cy * order + 1
    var nz = cz * order + 1
    var nn = (cx * order + 1) * ny * nz
    # for each node a: (b, contribution) in cell order
    var rows = List[List[Int]]()
    for _ in range(nn):
        rows.append(List[Int]())
    for fe in range(cx * cy * cz):
        var ci = fe // (cy * cz)
        var cj = (fe // cz) % cy
        var ck = fe % cz
        var idx = List[Int]()
        for li in range(order + 1):
            for lj in range(order + 1):
                for lk in range(order + 1):
                    idx.append((ci * order + li) * ny * nz + (cj * order + lj) * nz + (ck * order + lk))
        for la in range(npe):
            for lb in range(npe):
                # b, then the contribution, packed: the sort keeps cell order
                rows[idx[la]].append(idx[lb] * (1 << 32) + fe * npe * npe + la * npe + lb)
    pp.clear()
    pb.clear()
    pc.clear()
    pl.clear()
    pp.append(0)
    pc.append(0)
    for a in range(nn):
        # stable by b: insertion sort on b keeps each b's contributions in cell order
        var r = rows[a].copy()
        for i in range(1, len(r)):
            var x = r[i]
            var j = i
            while j > 0 and (r[j - 1] >> 32) > (x >> 32):
                r[j] = r[j - 1]
                j -= 1
            r[j] = x
        var k = 0
        while k < len(r):
            var b = r[k] >> 32
            pb.append(Int32(b))
            while k < len(r) and (r[k] >> 32) == b:
                pl.append(Int32(r[k] & ((1 << 32) - 1)))
                k += 1
            pc.append(Int32(len(pl)))
        pp.append(Int32(len(pb)))
