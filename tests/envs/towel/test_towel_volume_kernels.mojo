"""`volume.vpk` and `volume.vvk` (G6e4) against the host routines, on states
MuJoCo reaches. NVIDIA: the positions are float64 on the device, as in the
rest of the towel's chain.

THE STATES. Each case is one of `test_flex_interp_passive_vs_mujoco`'s
models (a flex kicked, falling on a plane and a tilted box, deforming and
turning for 1.2 s); every 40th state of MuJoCo's rollout is one world: the
nodes' world positions and velocities (a centred flex on world-axis
slides). The host's `flex_interp_passive` and `flex_interp_vertices` give
the reference on the same states.

  [1] the elastic force, the damping force and the vertices, against the
      host's: relative to the largest force of the case (or, for the
      vertices, absolute). Float64: the same arithmetic in the same order,
      up to the compilers' fused multiply-adds (`TOL64`). Float32: the
      chain's precision (`TOL32`).
  [2] against MuJoCo's own `qfrc_spring`, `qfrc_damper` and
      `flexvert_xpos` on the same states, at the host gate's bound in
      float64: what the host holds, the device holds.
  [4] `vmk`, the corotated stiffness under `discrete`: Mtilde's blocks
      `dw R'K R` and the shift `-h K qvel`, against the host's (its
      stiffness modes' rows, `flex_metric_rows`: `dw sum J'J` and
      `-h sum (J.v) J`), relative to the largest entry (`TOL_MT`).
  [3] not vacuous: the flex touched something, the forces are not small,
      some cell turned (more than four rotation iterations on the host:
      4.2's Newton steps converge in few; 6 to 21 at most a case here).
  [0] on the host first: `interp.portable_sin_cos`, the device's sine and
      cosine (fdlibm's kernels), within 1 ulp of the libm's over 200,001
      points of [-10, 10].

Cases: one trilinear cell (an ellipsoid in its box); 2x1x3 trilinear cells
on a grid; 2x3x4 cells on an ellipsoid, some vertices assigned to another
cell or to none; one quadratic cell (27 nodes).

    pixi run mojo build -I . [-D NOEIRA_TOWEL_F64] tests/envs/towel/test_towel_volume_kernels.mojo -o <bin>
"""

from std.math import abs, sin, cos
from std.python import Python, PythonObject
from max.gpu.host import DeviceContext, DeviceBuffer

from noeira.physics3d.flex import FlexInterp, flex_interp_passive, flex_interp_vertices
from noeira.physics3d.flex.metric import flex_stiffness_modes, flex_metric_rows
from noeira.physics3d.flex.interp import portable_sin_cos
from noeira.envs.towel.gpu.config import TOWEL_F64
from noeira.envs.towel.gpu.volume_params import BlockParams, pack_block_params
from noeira.envs.towel.gpu.volume import (
    vpk, vvk, vmk, VTPB, GDT, F, P, PX, PI, npe_of, volume_node_cells, volume_vertex_tables, volume_pair_tables,
)

comptime DT = DType.float64
comptime S = Scalar[DT]
# relative to the case's largest force (the vertices absolute). Float64:
# measured 3.8e-13 at worst (the 2x3x4 case's damping, 9 Dec 2026): the
# rotation's iteration stops on a test an ulp can move by one iteration
# (fused multiply-adds on the device), and the device then sits CLOSER to
# MuJoCo than the host does (1.5e-12 against the host's own 1e-11 gate).
comptime TOL64 = 1e-12
comptime TOL32 = 1e-4
comptime TOL = TOL64 if TOWEL_F64 else TOL32
# [4] float64: measured 3.0e-13 (Mtilde) and 3.8e-13 (the shift) at worst,
# the 2x3x4 case: the rotation's iterate, as for the passive force (the
# modes' residual was 1e-15 on every case, under `FLEX_MODE_TOL` 1e-11)
comptime TOL_MT = 1e-12 if TOWEL_F64 else 1e-4
comptime TOL_MJ = 1e-11  # the host gate's bound against MuJoCo
comptime TOL_MJ_VERT = 1e-14

comptime HEAD = String("""<mujoco>
  <option solver="Newton" tolerance="1e-6" timestep="1e-3" integrator="Euler"/>
  <size memory="20M"/>
  <worldbody>
    <geom type="plane" size="3 3 .1"/>
    <geom type="box" pos="0.3 0 0.15" size=".3 .5 .15" euler="0 12 0"/>
""")
comptime TAIL = String("""  </worldbody>
</mujoco>
""")
comptime ELAST_SOFT = String('<elasticity young="1e3" poisson="0.49" damping="0.1"/><contact selfcollide="none"/></flexcomp>')
comptime ELAST_MID = String('<elasticity young="2e3" poisson="0.3" damping="0.05"/><contact selfcollide="none"/></flexcomp>')
comptime ELAST_STIFF = String('<elasticity young="1e4" poisson="0.1" damping="0.0001"/><contact selfcollide="none"/></flexcomp>')


def _floats(o: PythonObject) raises -> List[S]:
    var n = Int(py=o.size)
    var l = o.flatten().tolist()
    var out = List[S](capacity=n)
    for i in range(n):
        out.append(S(Float64(py=l[i])))
    return out^


def _ints(o: PythonObject) raises -> List[Int]:
    var n = Int(py=o.size)
    var l = o.flatten().tolist()
    var out = List[Int](capacity=n)
    for i in range(n):
        out.append(Int(py=l[i]))
    return out^


def _fbuf(ctx: DeviceContext[], l: List[Float64]) raises -> DeviceBuffer[GDT]:
    var b = ctx.enqueue_create_buffer[GDT](max(len(l), 1))
    with b.map_to_host() as hb:
        for k in range(len(l)):
            hb[k] = F(l[k])
    return b^


def _xbuf(ctx: DeviceContext[], l: List[Float64]) raises -> DeviceBuffer[DType.float64]:
    var b = ctx.enqueue_create_buffer[DType.float64](max(len(l), 1))
    with b.map_to_host() as hb:
        for k in range(len(l)):
            hb[k] = l[k]
    return b^


def _ibuf(ctx: DeviceContext[], l: List[Int32]) raises -> DeviceBuffer[DType.int32]:
    var b = ctx.enqueue_create_buffer[DType.int32](max(len(l), 1))
    with b.map_to_host() as hb:
        for k in range(len(l)):
            hb[k] = l[k]
    return b^


def _case[ORDER: Int](ctx: DeviceContext[], label: String, flexcomp: String, move_every: Int = 0) raises -> Int:
    """One model's rollout, its states as worlds; returns the failed checks."""
    var mujoco = Python.import_module("mujoco")
    var m = mujoco.MjModel.from_xml_string(HEAD + flexcomp + TAIL)
    var d = mujoco.MjData(m)
    var nv = Int(py=m.nv)
    var order = Int(py=m.flex_interp[0])
    var nn = Int(py=m.flex_nodenum[0])
    if order != ORDER or Int(py=m.nflex) != 1 or nv != 3 * nn or not Bool(py=m.flex_centered[0]):
        raise Error("test_towel_volume_kernels: one centred flex of this order on slides expected")
    var flex = FlexInterp[DT](
        order, Int(py=m.flex_cellnum[0][0]), Int(py=m.flex_cellnum[0][1]), Int(py=m.flex_cellnum[0][2]),
        S(Float64(py=m.flex_damping[0])), _floats(m.flex_node0), _floats(m.flex_stiffness),
    )
    var nvert = Int(py=m.flex_vertnum[0])
    if move_every > 0:
        var nat = _ints(m.flex_vertcell)
        for v in range(nvert):
            if v % move_every == 0:
                m.flex_vertcell[v] = (nat[v] + 1) % flex.cell_count()
            elif v % 7 == 0:
                m.flex_vertcell[v] = -1
    var vert0 = _floats(m.flex_vert0)
    var vertcell = _ints(m.flex_vertcell)
    var dofadr = List[Int](capacity=nn)
    for i in range(nn):
        dofadr.append(Int(py=m.body_dofadr[m.flex_nodebodyid[i]]))
    for i in range(nv):
        d.qvel[i] = 0.3 * Float64(py=Python.import_module("numpy").sin(1.7 * Float64(i)))

    # the rollout's states, each a world, and MuJoCo's answers on them
    var XN = List[Float64]()
    var VN = List[Float64]()
    var MS = List[Float64]()
    var MD = List[Float64]()
    var MX = List[Float64]()
    var most_con = 0
    for step in range(1200):
        mujoco.mj_step(m, d)
        if step % 40 == 39:
            mujoco.mj_forward(m, d)
            var xb = d.xpos.flatten().tolist()
            var qv = d.qvel.flatten().tolist()
            var qs = d.qfrc_spring.flatten().tolist()
            var qd = d.qfrc_damper.flatten().tolist()
            for i in range(nn):
                var b = Int(py=m.flex_nodebodyid[i])
                for r in range(3):
                    XN.append(Float64(py=xb[3 * b + r]))
                    VN.append(Float64(py=qv[dofadr[i] + r]))
                    MS.append(Float64(py=qs[dofadr[i] + r]))
                    MD.append(Float64(py=qd[dofadr[i] + r]))
            var mx = d.flexvert_xpos.flatten().tolist()
            for k in range(3 * nvert):
                MX.append(Float64(py=mx[k]))
            most_con = max(most_con, Int(py=d.ncon))
    var nw = len(XN) // (3 * nn)

    # the host's answers
    var HS = List[Float64]()
    var HD = List[Float64]()
    var HX = List[Float64]()
    var most_iters = 0
    var frc = List[S](length=3 * nn, fill=S(0))
    var dmp = List[S](length=3 * nn, fill=S(0))
    var vx = List[S](length=3 * nvert, fill=S(0))
    for w in range(nw):
        var xpos = List[S]()
        var vel = List[S]()
        for k in range(3 * nn):
            xpos.append(S(XN[w * 3 * nn + k]))
            vel.append(S(VN[w * 3 * nn + k]))
        most_iters = max(most_iters, flex_interp_passive[DT](flex, xpos, vel, frc, dmp))
        flex_interp_vertices[DT](flex.order, flex.cx, flex.cy, flex.cz, vert0, vertcell, xpos, vx)
        for k in range(3 * nn):
            HS.append(Float64(frc[k]))
            HD.append(Float64(dmp[k]))
        for k in range(3 * nvert):
            HX.append(Float64(vx[k]))

    # the device's
    var ncp = List[Int32]()
    var ncl = List[Int32]()
    volume_node_cells(order, flex.cx, flex.cy, flex.cz, ncp, ncl)
    var vi = List[Int32]()
    var vb = List[Float64]()
    var v0f = List[Float64]()
    for k in range(len(vert0)):
        v0f.append(Float64(vert0[k]))
    volume_vertex_tables(order, flex.cx, flex.cy, flex.cz, v0f, vertcell, vi, vb)
    var n0 = List[Float64]()
    for k in range(len(flex.node0)):
        n0.append(Float64(flex.node0[k]))
    var kk = List[Float64]()
    for k in range(len(flex.stiffness)):
        kk.append(Float64(flex.stiffness[k]))
    var NODE0 = _xbuf(ctx, n0)
    # every world at the scene's parameters (`volume_params.mojo`)
    var pw0 = pack_block_params(BlockParams(), 0.0, 0.0, 0.0)
    var pwl = List[Float64]()
    for _w in range(nw):
        pwl.extend(pw0.copy())
    var PWb = _xbuf(ctx, pwl)
    var STIFF = _fbuf(ctx, kk)
    var XNb = _xbuf(ctx, XN)
    var VNb = _xbuf(ctx, VN)
    var npe = npe_of(order)
    var ncell = flex.cell_count()
    var CB = ctx.enqueue_create_buffer[GDT](nw * ncell * npe * 6)
    var ROT = ctx.enqueue_create_buffer[GDT](nw * ncell * 9)
    var FRC = ctx.enqueue_create_buffer[GDT](nw * 3 * nn)
    var DMP = ctx.enqueue_create_buffer[GDT](nw * 3 * nn)
    var NCP = _ibuf(ctx, ncp)
    var NCL = _ibuf(ctx, ncl)
    var VI = _ibuf(ctx, vi)
    var VB = _xbuf(ctx, vb)
    var XV = ctx.enqueue_create_buffer[DType.float64](nw * 3 * nvert)
    ctx.enqueue_function[vpk[ORDER]](
        rebind[PX](NODE0.unsafe_ptr()), rebind[P](STIFF.unsafe_ptr()), rebind[PX](XNb.unsafe_ptr()),
        rebind[PX](VNb.unsafe_ptr()), rebind[P](CB.unsafe_ptr()), rebind[P](ROT.unsafe_ptr()),
        rebind[P](FRC.unsafe_ptr()), rebind[P](DMP.unsafe_ptr()), rebind[PI](NCP.unsafe_ptr()),
        rebind[PI](NCL.unsafe_ptr()), Int64(flex.cx), Int64(flex.cy), Int64(flex.cz), Float64(flex.damping),
        rebind[PX](PWb.unsafe_ptr()), grid_dim=nw, block_dim=VTPB,
    )
    ctx.enqueue_function[vvk[ORDER]](
        rebind[PI](VI.unsafe_ptr()), rebind[PX](VB.unsafe_ptr()), rebind[PX](XNb.unsafe_ptr()),
        rebind[PX](XV.unsafe_ptr()), Int64(nn), Int64(nvert), grid_dim=nw, block_dim=VTPB,
    )
    # [4] the corotated stiffness under `discrete`
    var h = 1e-3  # HEAD's timestep
    var dw = h * h + h * Float64(flex.damping)
    var pp = List[Int32]()
    var pb = List[Int32]()
    var pc = List[Int32]()
    var pl = List[Int32]()
    volume_pair_tables(order, flex.cx, flex.cy, flex.cz, pp, pb, pc, pl)
    var npair = len(pb)
    var PPb = _ibuf(ctx, pp)
    var PBb = _ibuf(ctx, pb)
    var PCb = _ibuf(ctx, pc)
    var PLb = _ibuf(ctx, pl)
    var CB2 = ctx.enqueue_create_buffer[GDT](nw * ncell * npe * npe * 9)
    var MBb = ctx.enqueue_create_buffer[GDT](nw * npair * 9)
    var SHb = ctx.enqueue_create_buffer[GDT](nw * 3 * nn)
    ctx.enqueue_function[vmk[ORDER]](
        rebind[P](STIFF.unsafe_ptr()), rebind[P](ROT.unsafe_ptr()), rebind[PX](VNb.unsafe_ptr()),
        rebind[P](CB2.unsafe_ptr()), rebind[PI](PPb.unsafe_ptr()), rebind[PI](PBb.unsafe_ptr()),
        rebind[PI](PCb.unsafe_ptr()), rebind[PI](PLb.unsafe_ptr()), rebind[P](MBb.unsafe_ptr()),
        rebind[P](SHb.unsafe_ptr()), Int64(flex.cx), Int64(flex.cy), Int64(flex.cz), Int64(npair),
        h, Float64(flex.damping), F(dw), rebind[PX](PWb.unsafe_ptr()), grid_dim=nw, block_dim=VTPB,
    )
    ctx.synchronize()

    var modes = List[S]()
    var mode_cell = List[Int]()
    var resid = flex_stiffness_modes[DT](flex, modes, mode_cell)
    var nd3 = 3 * nn
    var e_mt = 0.0
    var e_sh = 0.0
    var big_mt = 0.0
    var big_sh = 0.0
    var rows = List[S]()
    with MBb.map_to_host() as hm:
        with SHb.map_to_host() as hs:
            for w in range(nw):
                var xpos = List[S]()
                for k in range(nd3):
                    xpos.append(S(XN[w * nd3 + k]))
                flex_metric_rows[DT](flex, modes, mode_cell, xpos, rows)
                var nmo = len(mode_cell)
                # the host's dw * sum J'J, densely, and its shift -h K v
                var kd = List[Float64](length=nd3 * nd3, fill=0.0)
                for mo in range(nmo):
                    var rb = mo * nd3
                    for i in range(nd3):
                        var ri = Float64(rows[rb + i])
                        if ri != 0.0:
                            for j in range(nd3):
                                kd[i * nd3 + j] += ri * Float64(rows[rb + j])
                var dev = List[Float64](length=nd3 * nd3, fill=0.0)
                for a in range(nn):
                    for p in range(Int(pp[a]), Int(pp[a + 1])):
                        var b = Int(pb[p])
                        for i in range(3):
                            for j in range(3):
                                dev[(3 * a + i) * nd3 + 3 * b + j] = Float64(hm[(w * npair + p) * 9 + 3 * i + j])
                for i in range(nd3):
                    var shh = 0.0
                    for j in range(nd3):
                        var hv = dw * kd[i * nd3 + j]
                        e_mt = max(e_mt, abs(dev[i * nd3 + j] - hv))
                        big_mt = max(big_mt, abs(hv))
                        shh += kd[i * nd3 + j] * VN[w * nd3 + j]
                    shh = -h * shh
                    e_sh = max(e_sh, abs(Float64(hs[w * nd3 + i]) - shh))
                    big_sh = max(big_sh, abs(shh))

    var es = 0.0
    var ed = 0.0
    var ex = 0.0
    var ms = 0.0
    var md = 0.0
    var mxv = 0.0
    var big_s = 0.0
    var big_d = 0.0
    with FRC.map_to_host() as hf:
        with DMP.map_to_host() as hd:
            for k in range(nw * 3 * nn):
                es = max(es, abs(Float64(hf[k]) - HS[k]))
                ed = max(ed, abs(Float64(hd[k]) - HD[k]))
                ms = max(ms, abs(Float64(hf[k]) - MS[k]))
                md = max(md, abs(Float64(hd[k]) - MD[k]))
                big_s = max(big_s, abs(HS[k]))
                big_d = max(big_d, abs(HD[k]))
    with XV.map_to_host() as hx:
        for k in range(nw * 3 * nvert):
            ex = max(ex, abs(hx[k] - HX[k]))
            mxv = max(mxv, abs(hx[k] - MX[k]))
    print(" ", label, "| order", order, "cells", flex.cx, flex.cy, flex.cz, "nodes", nn, "vertices", nvert,
          "| worlds", nw, "contacts up to", most_con, "rotation iterations up to", most_iters)
    print("    device - host: spring", es, "damper", ed, "of", big_s, big_d, "| vertices", ex)
    print("    device - MuJoCo: spring", ms, "damper", md, "| vertices", mxv)
    print("    [4] dw R'KR against the host's modes: Mtilde", e_mt, "of", big_mt, "| shift", e_sh, "of", big_sh,
          "| the modes' residual", Float64(resid), "| pairs", npair)
    var fails = 0
    if es > TOL * big_s or ed > TOL * big_d or ex > TOL:
        print("    FAIL [1] the device is not the host")
        fails += 1
    comptime if TOWEL_F64:
        if ms > TOL_MJ * big_s or md > TOL_MJ * big_d or mxv > TOL_MJ_VERT:
            print("    FAIL [2] the device is not MuJoCo")
            fails += 1
    if e_mt > TOL_MT * big_mt or e_sh > TOL_MT * big_sh or big_mt == 0.0 or big_sh == 0.0:
        print("    FAIL [4] the corotated stiffness is not the host's")
        fails += 1
    if most_con == 0 or big_s < 1.0 or big_d < 0.1 or most_iters <= 4:
        print("    FAIL [3] vacuous: no contact, small forces or no turn")
        fails += 1
    return fails


def _trig_check() raises -> Int:
    """[0]: the portable sine and cosine against the libm's, in ulps."""
    var worst = 0.0
    for i in range(200001):
        var x = -10.0 + 1e-4 * Float64(i)
        var sc = portable_sin_cos(x)
        var s0 = sin(x)
        var c0 = cos(x)
        # one ulp of each: the spacing of doubles at the value
        var us = max(abs(s0) * 2.220446049250313e-16, 4.9e-324)
        var uc = max(abs(c0) * 2.220446049250313e-16, 4.9e-324)
        worst = max(worst, abs(sc[0] - s0) / us, abs(sc[1] - c0) / uc)
    print("  [0] portable sin/cos against the libm: worst", worst, "ulp")
    if worst > 1.0:
        print("    FAIL [0] the portable sine or cosine is off the libm's by more than an ulp")
        return 1
    return 0


def main() raises:
    var ctx = DeviceContext()
    print("volume kernels (G6e4),", "float64" if TOWEL_F64 else "float32")
    var fails = _trig_check()
    fails += _case[1](ctx, "one trilinear cell",
        String('<flexcomp type="ellipsoid" count="8 8 8" spacing=".07 .07 .07" pos="0 0 1" dim="3" radius=".001" mass="5" name="a" dof="trilinear">') + ELAST_SOFT)
    fails += _case[1](ctx, "2x1x3 trilinear cells, grid",
        String('<flexcomp type="grid" count="7 5 9" spacing=".06 .06 .06" pos="0 0 1" dim="3" radius=".001" mass="5" name="a" dof="trilinear" cellcount="2 1 3">') + ELAST_MID)
    fails += _case[1](ctx, "2x3x4 trilinear cells, ellipsoid, vertices moved",
        String('<flexcomp type="ellipsoid" count="9 9 9" spacing=".06 .06 .06" pos="0 0 1" dim="3" radius=".001" mass="5" name="a" dof="trilinear" cellcount="2 3 4">') + ELAST_MID, 5)
    fails += _case[2](ctx, "one quadratic cell",
        String('<flexcomp type="grid" count="8 8 8" spacing=".07 .07 .07" pos="0 0 1" dim="3" radius=".001" mass="5" name="a" dof="quadratic">') + ELAST_STIFF)
    if fails > 0:
        raise Error(String("test_towel_volume_kernels: ", fails, " check(s) failed"))
    print("test_towel_volume_kernels: ALL PASS")
