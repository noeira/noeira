"""The towel's shell on the device: the passive force (the membrane's and
the bending's spring and damper) and the stiffness in the `discrete`
metric (the 3x3 vertex blocks of K and the shift `-h K qvel`), the CPU's
shell code (`flex/shell.mojo`) for one shell, every world at once.

One block of `TPB` threads per world. Every sum is a gather (per vertex,
per edge, per pair) over host-built incidence lists (`tables.mojo`), in the
order the CPU's loops add the terms: no atomic, and the float64 build
matches the CPU to its fused multiply-adds.

The vertices' positions are float64 in every build (`MIX`): in float32 the
membrane's strain is a difference of nearly equal lengths, and float32
positions alone put it past the float64 answer by more than the solve's
tolerance.

Each world's membrane and bending tables are the scene's times its
factors, its damping is each shell's times its factor, and its rest
positions and lengths are the scene's at its size, each shell's about its
own centre (`params.mojo`, G6b). The shells' table (`params.NSHM` a shell)
follows the rest lengths in X0, in float64 as the factors are: a world's
damping is the float64 product the single shell's `PW_DAMP` held.
"""

from std.math import sqrt
from .config import TOWEL_GDT
from .params import NPW, PW_MEM, PW_BEND, PW_DAMP, PW_SIZE, NSHM, SH_DAMP, SH_CX, rest_pos
from max.gpu import thread_idx, block_idx
from max.gpu.sync import barrier
from max.gpu.host import DeviceContext

from noeira.physics3d.fields import Model, Data, DynDims
from noeira.physics3d.fields.spec_fields import SpecFields
from noeira.physics3d.types import ConeType
from noeira.physics3d.parser.full_parser import parse_xml_full
from noeira.physics3d.parser.expander import expand_mjcf, flexcomps_of_mjcf
from noeira.physics3d.parser.runtime_load import dims_from_flat, build_model_runtime, spec_fields_runtime
from noeira.physics3d.integrator.euler import EulerIntegrator
from noeira.physics3d.dynamics.actuation import apply_actions_fields
from noeira.physics3d.flex import FlexWorld, add_flexes
from noeira.physics3d.flex.shell import FlexShell, shell_edges, shell_passive, shell_stiffness, _edge_block, _ea, _eb
from noeira.physics3d.flex.bend import SHELL_BEND_SIZE, dihedral_grad, wrap_angle
from noeira.physics3d.kinematics.quat_math import atan2_device

comptime DT = DType.float64
comptime S = Scalar[DT]
comptime Integ = EulerIntegrator[
    DT, DynDims, ConeType.ELLIPTIC, 1, "newton", MAX_CONDIM=3, NOSLIP_ITER=0,
    CRBA_TREEWALK=True, FLEX=FlexWorld[DT], DISCRETE=True,
]

comptime GDT = TOWEL_GDT
comptime F = Scalar[GDT]
comptime P = Pointer[F, MutAnyOrigin]
comptime MIX = True  # the positions in float64 in every build
# the positions' type: float64 under G2_MIX, else the build's
comptime XDT = DType.float64 if MIX else GDT
comptime X = Scalar[XDT]
comptime PX = Pointer[X, MutAnyOrigin]
comptime PI = Pointer[Int32, MutAnyOrigin]
comptime TPB = 256

# the int topology's header: counts, flags, then offsets into the buffer
comptime H_NV = 0
comptime H_NT = 1
comptime H_NE = 2
comptime H_NP = 3
comptime H_MEM = 4
comptime H_BEND = 5
comptime H_NQ = 6
comptime H_NDOF = 7
comptime H_ELEM = 8
comptime H_EE = 9
comptime H_EDGE = 10
comptime H_FLAP = 11
comptime H_PA = 12
comptime H_PB = 13
comptime H_EPAIR = 14
comptime H_QADR = 15
comptime H_DADR = 16
comptime H_VTRI_P = 17
comptime H_VTRI = 18
comptime H_VST_P = 19
comptime H_VST = 20
comptime H_VED_P = 21
comptime H_VED = 22
comptime H_VPR_P = 23
comptime H_VPR = 24
comptime H_ETRI_P = 25
comptime H_ETRI = 26
comptime H_PST_P = 27
comptime H_PST = 28
comptime H_PEDGE = 29
comptime H_STIFF = 30  # offsets into the float topology
comptime H_BENDF = 31
comptime H_L0 = 32
comptime H_VERT0 = 33
comptime H_VSH = 34  # each vertex's shell
comptime H_ESH = 35  # each triangle's shell
comptime H_VPT_P = 36  # each vertex's (triangle, slot) in the bending patches
comptime H_VPT = 37
comptime H_PCOL = 38  # per triangle, edge and patch slot: which of the edge's 4 vertices, or -1
comptime HDR = 40
# the float topology's scalars
comptime FT_DAMP = 0  # the scene's; g2k reads the world's (`params.PW_DAMP`)
comptime FT_TS = 1
comptime FT_H = 2
comptime FT0 = 4


@always_inline
def _blk(I: Int, J: Int, km: Array[F, 9], ev: Array[F, 9], ten: Array[F, 3]) -> Array[F, 9]:
    """`_edge_block[I, J]` for runtime local vertices I != J."""
    if I == 0:
        if J == 1:
            return _edge_block[GDT, 0, 1](km, ev, ten)
        return _edge_block[GDT, 0, 2](km, ev, ten)
    if I == 1:
        if J == 0:
            return _edge_block[GDT, 1, 0](km, ev, ten)
        return _edge_block[GDT, 1, 2](km, ev, ten)
    if J == 0:
        return _edge_block[GDT, 2, 0](km, ev, ten)
    return _edge_block[GDT, 2, 1](km, ev, ten)


@always_inline
def _ti(TI: PI, k: Int) -> Int:
    return Int(TI[unsafe_offset=k])


@always_inline
def _patch_grad(TI: PI, SC: P, o_ee: Int, o_pc: Int, SG: Int, t: Int, s: Int) -> Array[F, 9]:
    """The gradients of triangle t's three edge angles on the vertex in slot
    s of its patch, 3 numbers an edge."""
    var g = Array[F, 9](fill=F(0))
    for k in range(3):
        var a = _ti(TI, o_pc + 18 * t + 6 * k + s)
        if a >= 0:
            var at = SG + 12 * _ti(TI, o_ee + 3 * t + k) + 3 * a
            for x in range(3):
                g[3 * k + x] = SC[unsafe_offset=at + x]
    return g^


@always_inline
def _patch_block(TF: P, m: Int, fb: F, gi: Array[F, 9], gj: Array[F, 9]) -> Array[F, 9]:
    """`G_i' M G_j`: triangle t's bending block of two vertices of its patch,
    `M` its matrix at `m` in the table, times the world's factor."""
    var m00 = fb * TF[unsafe_offset=m]
    var m01 = fb * TF[unsafe_offset=m + 1]
    var m02 = fb * TF[unsafe_offset=m + 2]
    var m11 = fb * TF[unsafe_offset=m + 3]
    var m12 = fb * TF[unsafe_offset=m + 4]
    var m22 = fb * TF[unsafe_offset=m + 5]
    var out = Array[F, 9](fill=F(0))
    for c in range(3):
        var h0 = m00 * gj[c] + m01 * gj[3 + c] + m02 * gj[6 + c]
        var h1 = m01 * gj[c] + m11 * gj[3 + c] + m12 * gj[6 + c]
        var h2 = m02 * gj[c] + m12 * gj[3 + c] + m22 * gj[6 + c]
        for r in range(3):
            out[3 * r + c] = gi[r] * h0 + gi[3 + r] * h1 + gi[6 + r] * h2
    return out^


@always_inline
def _kd(X0: PX, o_shm: Int, sh: Int, fdamp: Float64, timestep: F) -> F:
    """Shell sh's damping in world w (its own times the world's factor, in
    float64) over the timestep: the membrane damper's rate."""
    var damping = F(X0[unsafe_offset=o_shm + NSHM * sh + SH_DAMP] * fdamp)
    return damping / timestep if timestep > F(0) else F(0)


def g2k(TI: PI, TF: P, ST: PX, X0: PX, XS: PX, nsnap_: Int64, SC: P, OB: P, scw_: Int64, ow_: Int64, PW: PX):
    """World w: its membrane and bending tables times its factors, its
    damping, its rest positions and lengths at its size (`params.mojo`); a
    factor of 1 is the scene's, bit for bit."""
    var w = block_idx.x
    var tid = thread_idx.x

    var n = _ti(TI, H_NV)
    var nt = _ti(TI, H_NT)
    var ne = _ti(TI, H_NE)
    var npair = _ti(TI, H_NP)
    var has_mem = _ti(TI, H_MEM) != 0
    var has_bend = _ti(TI, H_BEND) != 0
    var nq = _ti(TI, H_NQ)
    var ndof = _ti(TI, H_NDOF)
    var o_el = _ti(TI, H_ELEM)
    var o_ee = _ti(TI, H_EE)
    var o_eg = _ti(TI, H_EDGE)
    var o_fl = _ti(TI, H_FLAP)
    var o_pa = _ti(TI, H_PA)
    var o_pb = _ti(TI, H_PB)
    var o_qa = _ti(TI, H_QADR)
    var o_da = _ti(TI, H_DADR)
    var o_vtp = _ti(TI, H_VTRI_P)
    var o_vt = _ti(TI, H_VTRI)
    var o_vsp = _ti(TI, H_VST_P)
    var o_vs = _ti(TI, H_VST)
    var o_vep = _ti(TI, H_VED_P)
    var o_ve = _ti(TI, H_VED)
    var o_vpp = _ti(TI, H_VPR_P)
    var o_vp = _ti(TI, H_VPR)
    var o_etp = _ti(TI, H_ETRI_P)
    var o_et = _ti(TI, H_ETRI)
    var o_psp = _ti(TI, H_PST_P)
    var o_ps = _ti(TI, H_PST)
    var o_pe = _ti(TI, H_PEDGE)
    var o_k = _ti(TI, H_STIFF)
    var o_b = _ti(TI, H_BENDF)
    var o_l0 = _ti(TI, H_L0)
    var o_v0 = _ti(TI, H_VERT0)
    var fm = F(PW[unsafe_offset=w * NPW + PW_MEM])
    var fb = F(PW[unsafe_offset=w * NPW + PW_BEND])
    var ssz = PW[unsafe_offset=w * NPW + PW_SIZE]
    var o_vpt_p = _ti(TI, H_VPT_P)
    var o_vpt = _ti(TI, H_VPT)
    var o_pc = _ti(TI, H_PCOL)
    var o_vsh = _ti(TI, H_VSH)
    var o_esh = _ti(TI, H_ESH)
    var o_shm = 3 * n + ne  # the shells' table, in X0 after the rest lengths
    var fdamp = PW[unsafe_offset=w * NPW + PW_DAMP]
    var timestep = TF[unsafe_offset=FT_TS]
    var hstep = TF[unsafe_offset=FT_H]

    var snap = w % Int(nsnap_)
    var qp = snap * (nq + ndof)
    var qv = qp + nq
    var sc = w * Int(scw_)
    var ob = w * Int(ow_)
    var SX = w * 3 * _ti(TI, H_NV)  # into XS
    var SV = sc + 3 * n
    var SL = sc + 6 * n
    var SR = SL + ne
    var STN = SR + ne
    var SEH = STN + 6 * nt
    var SS = SEH + 9 * ne  # the edges' strains (G2_MIX)
    # the bending, an edge: its angle's gradient (12), its angle off the rest
    # and its rate, its torques (spring, damper)
    var SG = SS + ne
    var SQ = SG + 12 * ne
    var STQ = SQ + 2 * ne
    var OSP = ob
    var ODM = ob + 3 * n
    var ODG = ob + 6 * n
    var OOF = ob + 15 * n
    var OSH = OOF + 9 * npair

    # 1. the vertices' positions and velocities (`ShellBody.state`)
    var i = tid
    while i < n:
        var qa = _ti(TI, o_qa + i)
        var cb = o_shm + NSHM * _ti(TI, o_vsh + i) + SH_CX
        for r in range(3):
            var x0 = X(rest_pos(Float64(X0[unsafe_offset=3 * i + r]), X0[unsafe_offset=cb + r], ssz))
            if qa < 0:
                XS[unsafe_offset=SX + 3 * i + r] = x0
                SC[unsafe_offset=SV + 3 * i + r] = F(0)
            else:
                XS[unsafe_offset=SX + 3 * i + r] = x0 + ST[unsafe_offset=qp + qa + r]
                SC[unsafe_offset=SV + 3 * i + r] = F(ST[unsafe_offset=qv + _ti(TI, o_da + i) + r])
        i += TPB
    barrier()

    # 2. the edges' lengths and rates (`shell_edges`)
    var e = tid
    while e < ne:
        var v1 = _ti(TI, o_eg + 2 * e)
        var v2 = _ti(TI, o_eg + 2 * e + 1)
        var x0 = XS[unsafe_offset=SX + 3 * v2] - XS[unsafe_offset=SX + 3 * v1]
        var x1 = XS[unsafe_offset=SX + 3 * v2 + 1] - XS[unsafe_offset=SX + 3 * v1 + 1]
        var x2 = XS[unsafe_offset=SX + 3 * v2 + 2] - XS[unsafe_offset=SX + 3 * v1 + 2]
        var xnorm = sqrt(x0 * x0 + x1 * x1 + x2 * x2)
        if xnorm < X(1e-15):
            x0 = X(1)
            x1 = X(0)
            x2 = X(0)
        else:
            var xinv = X(1) / xnorm
            x0 *= xinv
            x1 *= xinv
            x2 *= xinv
        var u0 = F(x0)
        var u1 = F(x1)
        var u2 = F(x2)
        var norm = F(xnorm)
        SC[unsafe_offset=SL + e] = norm
        comptime if MIX:
            var xl0 = X0[unsafe_offset=3 * n + e] * X(ssz)
            SC[unsafe_offset=SS + e] = F(xnorm * xnorm - xl0 * xl0)
        var lo = min(v1, v2)
        var hi = max(v1, v2)
        var neg = lo == v1
        var rr = F(0)
        rr += (-u0 if neg else u0) * SC[unsafe_offset=SV + 3 * lo]
        rr += (-u1 if neg else u1) * SC[unsafe_offset=SV + 3 * lo + 1]
        rr += (-u2 if neg else u2) * SC[unsafe_offset=SV + 3 * lo + 2]
        rr += (u0 if neg else -u0) * SC[unsafe_offset=SV + 3 * hi]
        rr += (u1 if neg else -u1) * SC[unsafe_offset=SV + 3 * hi + 1]
        rr += (u2 if neg else -u2) * SC[unsafe_offset=SV + 3 * hi + 2]
        SC[unsafe_offset=SR + e] = rr
        if has_bend:
            # its angle's gradient, the angle off its rest value, its rate
            # (`shell_edge_grads`); 0 on the boundary and where it has none
            var g = Array[F, 12](fill=F(0))
            var q = F(0)
            var rate = F(0)
            var f1 = _ti(TI, o_fl + 2 * e + 1)
            if f1 >= 0:
                var v = Array[Int, 4](fill=0)
                v[0] = v1
                v[1] = v2
                v[2] = _ti(TI, o_fl + 2 * e)
                v[3] = f1
                var rel = Array[F, 12](fill=F(0))
                for k in range(1, 4):
                    for x in range(3):
                        rel[3 * k + x] = F(XS[unsafe_offset=SX + 3 * v[k] + x] - XS[unsafe_offset=SX + 3 * v1 + x])
                var sine = F(0)
                var cosine = F(0)
                if dihedral_grad[GDT](rel, g, sine, cosine):
                    q = wrap_angle[GDT](atan2_device[GDT](sine, cosine) - TF[unsafe_offset=o_b + e])
                    for k in range(4):
                        rate += (
                            g[3 * k] * SC[unsafe_offset=SV + 3 * v[k]]
                            + g[3 * k + 1] * SC[unsafe_offset=SV + 3 * v[k] + 1]
                            + g[3 * k + 2] * SC[unsafe_offset=SV + 3 * v[k] + 2]
                        )
            for k in range(12):
                SC[unsafe_offset=SG + 12 * e + k] = g[k]
            SC[unsafe_offset=SQ + 2 * e] = q
            SC[unsafe_offset=SQ + 2 * e + 1] = rate
        e += TPB
    barrier()

    # 3. each triangle's tensions, spring then damper (`shell_passive`)
    var t = tid
    while t < nt:
        if has_mem:
            var kD = _kd(X0, o_shm, _ti(TI, o_esh + t), fdamp, timestep)
            var p = o_k + 6 * t
            var k00 = fm * TF[unsafe_offset=p]
            var k01 = fm * TF[unsafe_offset=p + 1]
            var k02 = fm * TF[unsafe_offset=p + 2]
            var k11 = fm * TF[unsafe_offset=p + 3]
            var k12 = fm * TF[unsafe_offset=p + 4]
            var k22 = fm * TF[unsafe_offset=p + 5]
            var i0 = _ti(TI, o_ee + 3 * t)
            var i1 = _ti(TI, o_ee + 3 * t + 1)
            var i2 = _ti(TI, o_ee + 3 * t + 2)
            var l0a = SC[unsafe_offset=SL + i0]
            var l0b = SC[unsafe_offset=SL + i1]
            var l0c = SC[unsafe_offset=SL + i2]
            var r0a = TF[unsafe_offset=o_l0 + i0] * F(ssz)
            var r0b = TF[unsafe_offset=o_l0 + i1] * F(ssz)
            var r0c = TF[unsafe_offset=o_l0 + i2] * F(ssz)
            var s0 = l0a * l0a - r0a * r0a
            var s1 = l0b * l0b - r0b * r0b
            var s2 = l0c * l0c - r0c * r0c
            comptime if MIX:
                s0 = SC[unsafe_offset=SS + i0]
                s1 = SC[unsafe_offset=SS + i1]
                s2 = SC[unsafe_offset=SS + i2]
            SC[unsafe_offset=STN + 6 * t] = k00 * s0 + k01 * s1 + k02 * s2
            SC[unsafe_offset=STN + 6 * t + 1] = k01 * s0 + k11 * s1 + k12 * s2
            SC[unsafe_offset=STN + 6 * t + 2] = k02 * s0 + k12 * s1 + k22 * s2
            if kD != F(0):
                var dL0 = SC[unsafe_offset=SR + i0] * timestep
                var dL1 = SC[unsafe_offset=SR + i1] * timestep
                var dL2 = SC[unsafe_offset=SR + i2] * timestep
                s0 = dL0 * (F(2) * l0a - dL0) * kD
                s1 = dL1 * (F(2) * l0b - dL1) * kD
                s2 = dL2 * (F(2) * l0c - dL2) * kD
                SC[unsafe_offset=STN + 6 * t + 3] = k00 * s0 + k01 * s1 + k02 * s2
                SC[unsafe_offset=STN + 6 * t + 4] = k01 * s0 + k11 * s1 + k12 * s2
                SC[unsafe_offset=STN + 6 * t + 5] = k02 * s0 + k12 * s1 + k22 * s2
        t += TPB
    # and each edge's bending torques, its triangles in order
    if has_bend:
        e = tid
        while e < ne:
            var ts = F(0)
            var td = F(0)
            for q in range(_ti(TI, o_etp + e), _ti(TI, o_etp + e + 1)):
                var tt = _ti(TI, o_et + 2 * q)
                var le = _ti(TI, o_et + 2 * q + 1)
                var m = o_b + ne + SHELL_BEND_SIZE * tt
                # row `le` of the triangle's symmetric matrix
                var c0 = m + le
                var c1 = m + (1 if le == 0 else (3 if le == 1 else 4))
                var c2 = m + (2 if le == 0 else (4 if le == 1 else 5))
                var i0 = SQ + 2 * _ti(TI, o_ee + 3 * tt)
                var i1 = SQ + 2 * _ti(TI, o_ee + 3 * tt + 1)
                var i2 = SQ + 2 * _ti(TI, o_ee + 3 * tt + 2)
                var a0 = fb * TF[unsafe_offset=c0]
                var a1 = fb * TF[unsafe_offset=c1]
                var a2 = fb * TF[unsafe_offset=c2]
                ts += a0 * SC[unsafe_offset=i0] + a1 * SC[unsafe_offset=i1] + a2 * SC[unsafe_offset=i2]
                td += a0 * SC[unsafe_offset=i0 + 1] + a1 * SC[unsafe_offset=i1 + 1] + a2 * SC[unsafe_offset=i2 + 1]
            SC[unsafe_offset=STQ + 2 * e] = ts
            SC[unsafe_offset=STQ + 2 * e + 1] = td
            e += TPB
    barrier()

    # 4. each edge's membrane Hessian block: its triangles in order
    #    (`shell_stiffness`'s `eh`)
    e = tid
    while e < ne:
        if has_mem:
            var eh = Array[F, 9](fill=F(0))
            for q in range(_ti(TI, o_etp + e), _ti(TI, o_etp + e + 1)):
                var tt = _ti(TI, o_et + 2 * q)
                var le = _ti(TI, o_et + 2 * q + 1)
                var p6 = o_k + 6 * tt
                var km = Array[F, 9](fill=F(0))
                km[0] = fm * TF[unsafe_offset=p6]
                km[1] = fm * TF[unsafe_offset=p6 + 1]
                km[2] = fm * TF[unsafe_offset=p6 + 2]
                km[3] = km[1]
                km[4] = fm * TF[unsafe_offset=p6 + 3]
                km[5] = fm * TF[unsafe_offset=p6 + 4]
                km[6] = km[2]
                km[7] = km[5]
                km[8] = fm * TF[unsafe_offset=p6 + 5]
                var ten = Array[F, 3](fill=F(0))
                for a in range(3):
                    var te = SC[unsafe_offset=STN + 6 * tt + a]
                    ten[a] = te if te > F(0) else F(0)
                var ev = Array[F, 9](fill=F(0))
                for a in range(3):
                    var va = _ti(TI, o_el + 3 * tt + _ea(a))
                    var vb = _ti(TI, o_el + 3 * tt + _eb(a))
                    for x in range(3):
                        ev[3 * a + x] = F(XS[unsafe_offset=SX + 3 * va + x] - XS[unsafe_offset=SX + 3 * vb + x])
                var blk: Array[F, 9]
                if _ti(TI, o_eg + 2 * e) != _ti(TI, o_el + 3 * tt + _ea(le)):
                    blk = _blk(_eb(le), _ea(le), km, ev, ten)
                else:
                    blk = _blk(_ea(le), _eb(le), km, ev, ten)
                for k in range(9):
                    eh[k] += blk[k]
            for k in range(9):
                SC[unsafe_offset=SEH + 9 * e + k] = eh[k]
        e += TPB
    barrier()

    # 5. per vertex: the force (membrane by triangle, then the bending's
    #    running sums) and the diagonal block (bending, then the edges)
    i = tid
    while i < n:
        var sp = Array[F, 3](fill=F(0))
        var dp = Array[F, 3](fill=F(0))
        if has_mem:
            for q in range(_ti(TI, o_vtp + i), _ti(TI, o_vtp + i + 1)):
                var tt = _ti(TI, o_vt + 2 * q)
                var role = _ti(TI, o_vt + 2 * q + 1)
                var a0 = _ti(TI, o_el + 3 * tt + 1)
                var a1 = _ti(TI, o_el + 3 * tt + 2)
                var a2 = _ti(TI, o_el + 3 * tt)
                var nsets = 2 if _kd(X0, o_shm, _ti(TI, o_esh + tt), fdamp, timestep) != F(0) else 1
                for ks in range(nsets):
                    var t0 = SC[unsafe_offset=STN + 6 * tt + 3 * ks]
                    var t1 = SC[unsafe_offset=STN + 6 * tt + 3 * ks + 1]
                    var t2 = SC[unsafe_offset=STN + 6 * tt + 3 * ks + 2]
                    for x in range(3):
                        var g0 = F(XS[unsafe_offset=SX + 3 * a0 + x] - XS[unsafe_offset=SX + 3 * a1 + x])
                        var g1 = F(XS[unsafe_offset=SX + 3 * a1 + x] - XS[unsafe_offset=SX + 3 * a2 + x])
                        var g2 = F(XS[unsafe_offset=SX + 3 * a2 + x] - XS[unsafe_offset=SX + 3 * a0 + x])
                        var acc = sp[x] if ks == 0 else dp[x]
                        if role == 0:
                            acc -= t0 * g0
                            acc -= t2 * -g2
                        elif role == 1:
                            acc -= t0 * -g0
                            acc -= t1 * g1
                        else:
                            acc -= t1 * -g1
                            acc -= t2 * g2
                        if ks == 0:
                            sp[x] = acc
                        else:
                            dp[x] = acc
        var dg = Array[F, 9](fill=F(0))
        if has_bend:
            var sb = Array[F, 3](fill=F(0))
            var db = Array[F, 3](fill=F(0))
            for q in range(_ti(TI, o_vsp + i), _ti(TI, o_vsp + i + 1)):
                var ee = _ti(TI, o_vs + 2 * q)
                var at = SG + 12 * ee + 3 * _ti(TI, o_vs + 2 * q + 1)
                for x in range(3):
                    var g = SC[unsafe_offset=at + x]
                    sb[x] += g * SC[unsafe_offset=STQ + 2 * ee]
                    db[x] += g * SC[unsafe_offset=STQ + 2 * ee + 1]
            # the stiffness: the patches that hold the vertex
            for q in range(_ti(TI, o_vpt_p + i), _ti(TI, o_vpt_p + i + 1)):
                var tt = _ti(TI, o_vpt + 2 * q)
                var gi = _patch_grad(TI, SC, o_ee, o_pc, SG, tt, _ti(TI, o_vpt + 2 * q + 1))
                var blk = _patch_block(TF, o_b + ne + SHELL_BEND_SIZE * tt, fb, gi, gi)
                for k in range(9):
                    dg[k] += blk[k]
            for x in range(3):
                sp[x] += -sb[x]
                var damping = F(X0[unsafe_offset=o_shm + NSHM * _ti(TI, o_vsh + i) + SH_DAMP] * fdamp)
                if damping != F(0):
                    dp[x] += -damping * db[x]
        if has_mem:
            for q in range(_ti(TI, o_vep + i), _ti(TI, o_vep + i + 1)):
                var ee = _ti(TI, o_ve + 2 * q)
                var side = _ti(TI, o_ve + 2 * q + 1)
                for r in range(3):
                    for c in range(3):
                        var hh = F(1) * SC[unsafe_offset=SEH + 9 * ee + 3 * r + c]
                        if side == 0:
                            dg[3 * r + c] -= hh
                        else:
                            dg[3 * c + r] -= hh
        for x in range(3):
            OB[unsafe_offset=OSP + 3 * i + x] = sp[x]
            OB[unsafe_offset=ODM + 3 * i + x] = dp[x]
        for k in range(9):
            OB[unsafe_offset=ODG + 9 * i + k] = dg[k]
        i += TPB

    # 6. per pair: its block (the bending patches', then its edge's)
    var p = tid
    while p < npair:
        var od = Array[F, 9](fill=F(0))
        if has_bend:
            for q in range(_ti(TI, o_psp + p), _ti(TI, o_psp + p + 1)):
                var tt = _ti(TI, o_ps + 2 * q)
                var ij = _ti(TI, o_ps + 2 * q + 1)
                var gi = _patch_grad(TI, SC, o_ee, o_pc, SG, tt, ij // 6)
                var gj = _patch_grad(TI, SC, o_ee, o_pc, SG, tt, ij % 6)
                var blk = _patch_block(TF, o_b + ne + SHELL_BEND_SIZE * tt, fb, gi, gj)
                for k in range(9):
                    od[k] += blk[k]
        if has_mem:
            var ee = _ti(TI, o_pe + p)
            if ee >= 0:
                for k in range(9):
                    od[k] += F(1) * SC[unsafe_offset=SEH + 9 * ee + k]
        for k in range(9):
            OB[unsafe_offset=OOF + 9 * p + k] = od[k]
        p += TPB
    barrier()

    # 7. per vertex: the shift `-h K qvel` (its own block, then its pairs)
    i = tid
    while i < n:
        var da = _ti(TI, o_da + i)
        var shv = Array[F, 3](fill=F(0))
        if da >= 0:
            for r in range(3):
                for c in range(3):
                    var k = OB[unsafe_offset=ODG + 9 * i + 3 * r + c]
                    shv[r] -= hstep * k * F(ST[unsafe_offset=qv + da + c])
            for q in range(_ti(TI, o_vpp + i), _ti(TI, o_vpp + i + 1)):
                var pp = _ti(TI, o_vp + 2 * q)
                var side = _ti(TI, o_vp + 2 * q + 1)
                var other = _ti(TI, o_pb + pp) if side == 0 else _ti(TI, o_pa + pp)
                var dother = _ti(TI, o_da + other)
                if dother < 0:
                    continue
                for r in range(3):
                    for c in range(3):
                        var k = OB[unsafe_offset=OOF + 9 * pp + 3 * r + c]
                        if side == 0:
                            shv[r] -= hstep * k * F(ST[unsafe_offset=qv + dother + c])
                        else:
                            shv[c] -= hstep * k * F(ST[unsafe_offset=qv + dother + r])
        for x in range(3):
            OB[unsafe_offset=OSH + 3 * i + x] = shv[x]
        i += TPB
