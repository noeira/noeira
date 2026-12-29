"""`volume_contacts.vck` (G6e4) against the host's contacts of a volume
flex, on the SO-101 picking a soft block (`tests/physics3d/
so101_block_ref.py`). NVIDIA: the positions are float64 on the device, as
in the rest of the towel's chain.

THE STATES. The host engine (`EulerIntegrator`, `FlexWorld`; MuJoCo's to
its own round-off, `test_so101_soft_block_vs_mujoco`) runs the pick; every
`EVERY`th step is one world: the block's vertices at the step's start
(`flex_interp_vertices` on its nodes) and the walk geoms' poses there
(`FlexWorld._geom_world_pose`, the plane's z axis as `after_detection`
forms it). The reference is that step's flex contacts as the host leaves
them (in MuJoCo's order) with their sides.

  [1] every world: the same number of contacts, each paired with the
      nearest of its body; its position, normal and depth (`TOL64` in float64, the same arithmetic
      up to the compilers' fused multiply-adds; `TOL32` in float32), its
      side's nodes the same in the same order and their weights.
      Neighbouring tetrahedra's copies of a contact are merged; of two as
      deep, round-off picks the one that stays: such a pair (as deep, at the
      same point of the block) is counted, 1 % of the contacts at the most.
  [1f] float32 (the chain's default): the plane's contacts are computed in
      float64 and held as in [1], so the reduction keeps the host's; a
      geom's go through the convex routine in float32, and what that
      defines is held: the depth, and the position ALONG the host's
      normal, within `DEPTH32` (ten times `ccd_tolerance`); a world's
      count may differ only by contacts the host has at the margin within
      `DEPTH32` (that flip with the round-off). NOT held, reported: the
      position along the surface (a box face on a tetrahedron's face
      touches on a patch, and EPA's witness is any point of it: 4.7 mm
      apart, 3.1e-7 along the normal, measured on an RTX 5090), the
      weights that follow it, and a normal where two directions of
      penetration tie (0.072 at a depth of 8e-5).
  [3] exact ties (the finer block's case): four worlds of the block flat on
      the desk on a dyadic grid, the distances among the contacts exact and
      every contact equally deep (two worlds) or half of them (two), against `plane_flex_contacts` and
      `reduce_flex_contacts` on the same vertices: the desk's 50 kept
      contacts and their sides exactly (the rollout's never tie exactly:
      a reduction keeping the last on a tie passed [1]).
  [2] not vacuous: the desk and both jaws touched the block; the case that
      asks for it reduced a geom's candidates (more than 50, the host's
      `ncand`).

Cases: the gate's block (4x4x4 vertices, one cell; 2250 steps); a finer
block of 2x2x1 cells (8x8x4 vertices: 64 on the desk, so the desk's are
reduced; 2400 steps).

    pixi run mojo build -I . [-D NOEIRA_TOWEL_F64] tests/envs/towel/test_towel_volume_contacts.mojo -o <bin>
"""

from std.math import abs
from std.testing import assert_true
from std.python import Python, PythonObject
from max.gpu.host import DeviceContext, DeviceBuffer

from noeira.physics3d.fields import Model, Data, DynDims
from noeira.physics3d.types import ConeType
from noeira.physics3d.parser.full_parser import parse_xml_full
from noeira.physics3d.parser.expander import expand_mjcf, flexcomps_of_mjcf
from noeira.physics3d.parser.runtime_load import dims_from_flat, build_model_runtime, spec_fields_runtime
from noeira.physics3d.integrator.euler import EulerIntegrator
from noeira.physics3d.dynamics.actuation import apply_actions_fields
from noeira.physics3d.gpu.constants import (
    META_IDX_NUM_CONTACTS, CONTACT_SIZE, CONTACT_IDX_BODY_A, CONTACT_IDX_BODY_B, CONTACT_IDX_POS_X,
    CONTACT_IDX_NX, CONTACT_IDX_DIST, CONTACT_IDX_INCLUDEMARGIN, MODEL_GEOM_SIZE, GEOM_IDX_TYPE, GEOM_IDX_GAP,
)
from noeira.physics3d.constants import GEOM_PLANE
from noeira.physics3d.constraints.contact_sides import side_index
from noeira.physics3d.kinematics.quat_math import quat_rotate
from noeira.physics3d.flex import FlexWorld, add_flexes, flex_interp_vertices
from noeira.physics3d.collision.ccd_workspace import CCD_WS_SIZE
from noeira.envs.towel.gpu.config import TOWEL_F64
from noeira.envs.towel.gpu.volume_contacts import (
    vck, build_volume_contact_tables, rec_v, VCTPB, CREC, GQS, GSV, NFLV, V_FG, GDT, F, P, PX, PI,
)
from noeira.physics3d.flex.collide import FlexContact, plane_flex_contacts, reduce_flex_contacts, flex_vertex_weights

comptime DT = DType.float64
comptime S = Scalar[DT]
comptime TOL64 = 1e-12
comptime TOL32 = 1e-4
comptime TOL = TOL64 if TOWEL_F64 else TOL32
# a normal's error times its contact's depth: the witnesses' round-off
# (measured, float64: 6.2e-8 on a contact 6.7e-10 deep, 4.1e-17)
comptime ROUND_N = 1e-15 if TOWEL_F64 else 1e-7
# float32: a geom's contact depth, and its position along the normal,
# within ten times the convex routine's tolerance (`ccd_tolerance` 1e-6)
comptime DEPTH32 = 1e-5
# two copies of one contact, on neighbouring tetrahedra (`flex/dedup.mojo`:
# within 2 sqrt(ccd_tolerance) of the edge or the face they share, 2 cm)
comptime COPY = 5e-5
comptime EVERY = 10
comptime NBLK = 8  # the pool's blocks
comptime MAXC = 512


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


def _case(
    ctx: DeviceContext[], label: String, count: Int, cz: Int, cells: Int, steps: Int, want_reduce: Bool,
) raises -> Int:
    var sys = Python.import_module("sys")
    sys.path.insert(0, "tests/physics3d")
    var ref_ = Python.import_module("so101_block_ref")
    var d0r = Python.import_module("d0_fold_ref")
    var mujoco = Python.import_module("mujoco")
    var scene = String(py=ref_.scene_xml(
        1e-14, 500, "elliptic", False, Python.list(count, count, cz), Python.list(cells, cells, 1)
    ))
    var mm = mujoco.MjModel.from_xml_string(scene)
    var md = mujoco.MjData(mm)
    var tq = ref_.targets(mm)
    var ts = tq[0]
    var qs = tq[1]
    for j in range(6):
        md.qpos[j] = qs[0][j]
    mujoco.mj_forward(mm, md)

    var flat = expand_mjcf(scene, String("."))
    var fmd = parse_xml_full(flat, String("."))
    var dims = dims_from_flat(fmd, max_contacts=1024, nmesh_verts=20000)
    var m = Model[DT, DynDims](dims)
    build_model_runtime[DT](fmd, dims, m)
    var sf = spec_fields_runtime[DT](fmd, dims, m)
    var d = Data[DT, DynDims, 1](dims)
    var integ = EulerIntegrator[
        DT, DynDims, ConeType.ELLIPTIC, 1, "newton", MAX_CONDIM=3, NOSLIP_ITER=0,
        CRBA_TREEWALK=True, FLEX=FlexWorld[DT], DISCRETE=True,
    ](dims)
    var specs = flexcomps_of_mjcf(scene, String("."))
    add_flexes[DT, DynDims](integ.flex, specs, fmd, m, dims)
    var nq = dims.get_nq()
    var nv = dims.get_nv()
    var q0 = md.qpos.tolist()
    for i in range(nq):
        d.qpos.data[i] = S(Float64(py=q0[i]))
    for i in range(nv):
        d.qvel.data[i] = S(0)
    var act = List[S](length=6, fill=S(0))
    var h = Float64(py=mm.opt.timestep)

    var tab = build_volume_contact_tables[DT, DynDims](integ.flex, 0, m, dims.get_nbody())
    var fb = integ.flex.flexes[0].copy()
    var order = fb.nodes.flex.order
    var npe = (order + 1) * (order + 1) * (order + 1)
    var nn = fb.nodes.flex.node_count()
    var nvert = len(fb.vertcell)
    var ng = len(tab.walk_geom)
    # a contact flips with the round-off at margin + gap; the records hold
    # the margin, so the scene must have no gap
    assert_true(Float64(fb.gap) == 0.0, "a flex gap: the flip check reads the margin only")
    var desk = -1
    for k in range(ng):
        if Int(Float64(m.geoms.data[tab.walk_geom[k] * MODEL_GEOM_SIZE + GEOM_IDX_TYPE])) == GEOM_PLANE:
            desk = k
        assert_true(Float64(m.geoms.data[tab.walk_geom[k] * MODEL_GEOM_SIZE + GEOM_IDX_GAP]) == 0.0, "a geom gap")
    # the jaws' bodies: MuJoCo's names
    var fixed_body = Int(py=mm.geom_bodyid[mujoco.mj_name2id(mm, mujoco.mjtObj.mjOBJ_GEOM, "fixed_finger_tip")])
    var moving_body = Int(py=mm.geom_bodyid[mujoco.mj_name2id(mm, mujoco.mjtObj.mjOBJ_GEOM, "moving_jaw_tip")])

    # the rollout on the host: the worlds and their reference contacts
    var XV = List[Float64]()
    var GQ = List[Float64]()
    var RC = List[Float64]()  # body_b, pos 3, nrm 3, dist, n, nodes npe, weights npe
    var RS = List[Int]()  # each world's first reference contact
    var xn = List[S](length=3 * nn, fill=S(0))
    var vx = List[S](length=3 * nvert, fill=S(0))
    var ncand = 0
    var rrec = 10 + 2 * npe
    for s in range(steps):
        var c = d0r.ctrl(Float64(s) * h, ts, qs)
        var ctrl = List[Float64]()
        for j in range(6):
            ctrl.append(Float64(py=c[j]))
        var snap = s % EVERY == 0
        if snap:
            for i in range(nn):
                var qa = fb.nodes.qadr[i]
                for r in range(3):
                    xn[3 * i + r] = fb.nodes.flex.node0[3 * i + r] + d.qpos.data[qa + r]
            flex_interp_vertices[DT](order, fb.nodes.flex.cx, fb.nodes.flex.cy, fb.nodes.flex.cz, fb.vert0, fb.vertcell, xn, vx)
            for k in range(3 * nvert):
                XV.append(Float64(vx[k]))
        for i in range(nv):
            d.qfrc.data[i] = S(0)
        apply_actions_fields[DT](sf, d, ctrl, act, fmd.timestep)
        integ.flex.apply_passive[DynDims, 1](d)
        integ.step["cpu"](d, m)
        if not snap:
            continue
        ncand = max(ncand, integ.flex.ncand)
        for k in range(ng):
            var pose = integ.flex._geom_world_pose[DT, DynDims, 1](d, m, tab.walk_geom[k] * MODEL_GEOM_SIZE)
            var z = quat_rotate[DT](pose[3], pose[4], pose[5], pose[6], S(0), S(0), S(1))
            for r in range(7):
                GQ.append(Float64(pose[r]))
            GQ.append(Float64(z[0]))
            GQ.append(Float64(z[1]))
            GQ.append(Float64(z[2]))
        RS.append(len(RC) // rrec)
        var ncon = Int(Float64(d.meta.data[META_IDX_NUM_CONTACTS]))
        for ci in range(ncon):
            var o = ci * CONTACT_SIZE
            var k = side_index(Int(Float64(d.contacts.data[o + CONTACT_IDX_BODY_A])))
            if k < 0:
                continue
            RC.append(Float64(d.contacts.data[o + CONTACT_IDX_BODY_B]))
            for r in range(3):
                RC.append(Float64(d.contacts.data[o + CONTACT_IDX_POS_X + r]))
            for r in range(3):
                RC.append(Float64(d.contacts.data[o + CONTACT_IDX_NX + r]))
            RC.append(Float64(d.contacts.data[o + CONTACT_IDX_DIST]))
            RC.append(Float64(d.contacts.data[o + CONTACT_IDX_INCLUDEMARGIN]))
            var a = integ.flex.side_start[k]
            var e = integ.flex.side_start[k + 1]
            RC.append(Float64(e - a))
            for j in range(npe):
                var node = -1
                if a + j < e:
                    var b = integ.flex.side_bodies[a + j]
                    for i in range(nn):
                        if fb.node_body[i] == b:
                            node = i
                RC.append(Float64(node))
            for j in range(npe):
                RC.append(integ.flex.side_weights[a + j] if a + j < e else 0.0)
    var nw = len(RS)
    RS.append(len(RC) // rrec)

    # [3] exact ties: the block flat on the desk, its vertices on a dyadic
    # grid (1/128 m), the bottom layer t/1024 m into the desk: every
    # contact as deep as every other, and the distances among them exact,
    # so the reduction's first-on-a-tie rule decides; the reference is the
    # host's routines on the same vertices (the arm where world 0 has it)
    var ntie = 4 if want_reduce else 0
    var TR = List[Float64]()  # pos 3, n, nodes npe, weights npe
    var TS = List[Int]()
    var dsk = Int(tab.vi[V_FG]) + GSV * desk
    var dpos = Array[S, 3](fill=S(0))
    var dnrm = Array[S, 3](fill=S(0))
    for r in range(3):
        dpos[r] = S(GQ[GQS * desk + r])
        dnrm[r] = S(GQ[GQS * desk + 7 + r])
    for t in range(1, ntie + 1):
        var vs = List[S](length=3 * nvert, fill=S(0))
        for v in range(nvert):
            var i = Int(Float64(fb.vert0[3 * v]) * Float64(count - 1) + 0.5)
            var j = Int(Float64(fb.vert0[3 * v + 1]) * Float64(count - 1) + 0.5)
            var kz = Int(Float64(fb.vert0[3 * v + 2]) * Float64(cz - 1) + 0.5)
            vs[3 * v] = S(0.25 + Float64(i) / 128.0)
            vs[3 * v + 1] = S(Float64(2 * j - (count - 1)) / 256.0)
            # worlds 3 and 4: the half at i >= count / 2 shallower by
            # 1/2048, so the tie for the deepest is not the grid's symmetry
            # (from either corner of a symmetric grid the farthest points
            # make the same set: a reduction taking the LAST deepest passed)
            var lift = 1.0 / 2048.0 if t >= 3 and i >= count // 2 else 0.0
            vs[3 * v + 2] = dpos[2] + S(Float64(kz) / 128.0 - Float64(t) / 1024.0 + lift)
            XV.append(Float64(vs[3 * v]))
            XV.append(Float64(vs[3 * v + 1]))
            XV.append(Float64(vs[3 * v + 2]))
        for k in range(GQS * ng):
            GQ.append(GQ[k])
        var cons = List[FlexContact[DT]]()
        plane_flex_contacts[DT](dpos, dnrm, fb.radius, S(tab.vf[dsk + 6]), vs, cons)
        reduce_flex_contacts[DT](cons)
        TS.append(len(TR) // (4 + 2 * npe))
        for c in range(len(cons)):
            var node = List[Int]()
            var weight = List[S]()
            flex_vertex_weights[DT](order, fb.nodes.flex.cx, fb.nodes.flex.cy, fb.nodes.flex.cz, fb.vert0, cons[c].vert, node, weight)
            TR.append(Float64(cons[c].px))
            TR.append(Float64(cons[c].py))
            TR.append(Float64(cons[c].pz))
            TR.append(Float64(len(node)))
            for q in range(npe):
                TR.append(Float64(node[q]) if q < len(node) else -1.0)
            for q in range(npe):
                TR.append(Float64(weight[q]) if q < len(node) else 0.0)
    TS.append(len(TR) // (4 + 2 * npe))
    var nwt = nw + ntie

    # the device
    var GQb = _xbuf(ctx, GQ)
    var XVb = _xbuf(ctx, XV)
    var VI = _ibuf(ctx, tab.vi)
    var VF = _xbuf(ctx, tab.vf)
    var MV = _fbuf(ctx, tab.mv)
    var MEA = _fbuf(ctx, tab.mea)
    var ME = _fbuf(ctx, tab.me)
    var WS = ctx.enqueue_create_buffer[GDT](NBLK * VCTPB * CCD_WS_SIZE)
    var CAND = ctx.enqueue_create_buffer[DType.float64](NBLK * tab.nitem * CREC)
    var MD = ctx.enqueue_create_buffer[DType.float64](NBLK * tab.maxg)
    var LS = ctx.enqueue_create_buffer[DType.int32](NBLK * tab.maxg)
    var rec = rec_v(order)
    var OUT = ctx.enqueue_create_buffer[DType.float64](nwt * MAXC * rec)
    var OI = ctx.enqueue_create_buffer[DType.int32](nwt * NFLV)
    var CNT = _ibuf(ctx, [Int32(0)])
    if order == 1:
        ctx.enqueue_function[vck[1]](
            rebind[PI](VI.unsafe_ptr()), rebind[PX](VF.unsafe_ptr()), rebind[PX](XVb.unsafe_ptr()),
            rebind[PX](GQb.unsafe_ptr()), rebind[P](MV.unsafe_ptr()), rebind[P](MEA.unsafe_ptr()),
            rebind[P](ME.unsafe_ptr()), rebind[P](WS.unsafe_ptr()), rebind[PX](CAND.unsafe_ptr()),
            rebind[PX](MD.unsafe_ptr()), rebind[PI](LS.unsafe_ptr()), rebind[PX](OUT.unsafe_ptr()),
            rebind[PI](OI.unsafe_ptr()), rebind[PI](CNT.unsafe_ptr()), Int64(nwt), Int64(MAXC),
            grid_dim=NBLK, block_dim=VCTPB,
        )
    else:
        raise Error("test_towel_volume_contacts: a trilinear block expected")
    ctx.synchronize()

    var fails = 0
    var count_off = 0
    var side_off = 0
    var flags = 0
    var e_pos = 0.0
    var e_dist = 0.0
    var e_w = 0.0
    var ncon_all = 0
    var n_desk = 0
    var n_fixed = 0
    var n_moving = 0
    var most = 0
    var node_lists = 0
    var worst_n = 0.0
    var worst_n_dist = 0.0
    var worst_n_body = 0
    var normal_off = 0
    var e_pos_plane = 0.0
    var count_unexplained = 0
    var e_along = 0.0
    var moved = 0
    var copies = 0
    with OUT.map_to_host() as ho:
        with OI.map_to_host() as hi:
            for w in range(nw):
                var nd = Int(hi[w * NFLV])
                var nr = RS[w + 1] - RS[w]
                if hi[w * NFLV + 1] != 0 or hi[w * NFLV + 2] != 0:
                    flags += 1
                most = max(most, nr)
                if nd != nr:
                    count_off += 1
                    # the host's contacts at the margin, within the narrow
                    # phase's float32 round-off: those that may flip
                    var marg = 0
                    for k in range(nr):
                        var r = (RS[w] + k) * rrec
                        if abs(RC[r + 7] - RC[r + 8]) < DEPTH32:
                            marg += 1
                    if abs(nd - nr) > marg:
                        count_unexplained += 1
                    if count_off <= 3:
                        print("    world", w, "(step", w * EVERY, ") contacts device", nd, "host", nr,
                              "| host contacts at the margin", marg)
                    continue
                var used = List[Bool](length=nr, fill=False)
                for k in range(nr):
                    var r = (RS[w] + k) * rrec
                    # the host's contact against the device's nearest of the
                    # same body: which of two copies as deep the merging
                    # keeps, and with it its place in the list, is round-off
                    var kd = -1
                    var near = 1e30
                    for j in range(nr):
                        var bj = (w * MAXC + j) * rec
                        if used[j] or Float64(tab.walk_body[Int(ho[bj])]) != RC[r]:
                            continue
                        var ej = abs(ho[bj + 2] - RC[r + 7])
                        for q in range(3):
                            ej = max(ej, abs(ho[bj + 3 + q] - RC[r + 1 + q]))
                        if ej < near:
                            near = ej
                            kd = j
                    if kd < 0:
                        side_off += 1
                        continue
                    used[kd] = True
                    if kd != k:
                        moved += 1
                    var b = (w * MAXC + kd) * rec
                    var gi = Int(ho[b])
                    var body = tab.walk_body[gi]
                    ncon_all += 1
                    if gi == desk:
                        n_desk += 1
                    if body == fixed_body:
                        n_fixed += 1
                    if body == moving_body:
                        n_moving += 1
                    var ep = 0.0
                    var along = 0.0
                    # (`along`, and `eq`: of the block's own surface point)
                    var eq = 0.0
                    for q in range(3):
                        ep = max(ep, abs(ho[b + 3 + q] - RC[r + 1 + q]))
                        var dq = (
                            ho[b + 3 + q] + ho[b + 6 + q] * (Float64(fb.radius) + 0.5 * ho[b + 2])
                            - RC[r + 1 + q] - RC[r + 4 + q] * (Float64(fb.radius) + 0.5 * RC[r + 7])
                        )
                        eq = max(eq, abs(dq))
                        along += dq * RC[r + 4 + q]
                    e_dist = max(e_dist, abs(ho[b + 2] - RC[r + 7]))
                    if TOWEL_F64 and gi != desk and ep > TOL and eq <= COPY:
                        # another copy of the contact: as deep, at the same
                        # place of the block, on another tetrahedron
                        copies += 1
                        continue
                    if gi == desk:
                        e_pos_plane = max(e_pos_plane, ep)
                    else:
                        e_pos = max(e_pos, ep)
                        e_along = max(e_along, abs(along))
                    # the sides as weights on every node: a weight the
                    # host rounds to zero and drops, the device may keep
                    # at 1e-17 (fused multiply-adds), and the row is the same
                    var n = Int(ho[b + 9])
                    var nh = Int(RC[r + 9])
                    var dense = List[Float64](length=nn, fill=0.0)
                    for j in range(n):
                        dense[Int(ho[b + 10 + j])] += ho[b + 10 + npe + j]
                    for j in range(nh):
                        dense[Int(RC[r + 10 + j])] -= RC[r + 10 + npe + j]
                    for i in range(nn):
                        e_w = max(e_w, abs(dense[i]))
                    if n != nh:
                        node_lists += 1
                    var en = 0.0
                    for q in range(3):
                        en = max(en, abs(ho[b + 6 + q] - RC[r + 4 + q]))
                    # the normal of a contact barely touching is the
                    # direction between two witnesses a depth apart: their
                    # round-off over the depth (`ROUND_N`), and a closed
                    # form's between the bodies without the block's radius
                    var gap = min(abs(RC[r + 7]), abs(RC[r + 7] + Float64(fb.radius)))
                    var en_ok = en <= TOL or en * gap <= ROUND_N
                    if not en_ok:
                        normal_off += 1
                    if en > worst_n:
                        worst_n = en
                        worst_n_dist = RC[r + 7]
                        worst_n_body = body
    print(" ", label, "| vertices", nvert, "active tetrahedra", tab.vi[2], "walk geoms", ng, "| worlds", nw,
          "| contacts", ncon_all, "(desk", n_desk, "fixed jaw", n_fixed, "moving jaw", n_moving, ") up to", most,
          "a world | host candidates of one geom up to", ncand)
    print("    device - host: position on the desk", e_pos_plane, "on a geom", e_pos, "(along the normal", e_along, ") normal", worst_n, "depth", e_dist, "weights", e_w,
          "| worlds with another count", count_off, "| contacts with another body or side", side_off,
          "| worlds flagged", flags, "| at another place in the list", moved, "| another of two copies kept", copies)
    print("    the worst normal's contact: depth", worst_n_dist, "body", worst_n_body,
          "| normals past the bound", normal_off,
          "| contacts whose side keeps another number of nodes (a zero weight against round-off)", node_lists)
    comptime if TOWEL_F64:
        if count_off > 0 or side_off > 0 or flags > 0 or e_pos > TOL or e_pos_plane > TOL or normal_off > 0 or e_dist > TOL or e_w > TOL or copies * 100 > ncon_all:
            print("    FAIL [1] the device's contacts are not the host's")
            fails += 1
    else:
        # float32: the plane's contacts are float64 (exact, and so is the
        # reduction's choice); a geom's are the convex routine's in float32,
        # held on what that defines (see [1f])
        if count_unexplained > 0 or side_off > 0 or flags > 0 or e_pos_plane > TOL64 or e_dist > DEPTH32 or e_along > DEPTH32:
            print("    FAIL [1f] the device's contacts are not the host's")
            fails += 1
    # [3]
    var tie_off = 0
    var tie_n = 0
    var ndev = List[Int]()
    with OI.map_to_host() as hi:
        for t in range(ntie):
            ndev.append(Int(hi[(nw + t) * NFLV]))
    with OUT.map_to_host() as ho:
        for t in range(ntie):
            var w = nw + t
            var tr = 4 + 2 * npe
            var nref = TS[t + 1] - TS[t]
            var k = 0
            var bad = False
            for c in range(ndev[t]):
                var b = (w * MAXC + c) * rec
                if Int(ho[b]) != desk:
                    break
                if k >= nref:
                    bad = True
                    break
                var r = (TS[t] + k) * tr
                for q in range(3):
                    if abs(ho[b + 3 + q] - TR[r + q]) > TOL64:
                        bad = True
                var n = Int(ho[b + 9])
                if n != Int(TR[r + 3]):
                    bad = True
                else:
                    for j in range(n):
                        if Int(ho[b + 10 + j]) != Int(TR[r + 4 + j]) or abs(ho[b + 10 + npe + j] - TR[r + 4 + npe + j]) > TOL64:
                            bad = True
                k += 1
            if k != nref:
                bad = True
            tie_n += nref
            if bad:
                tie_off += 1
    if ntie > 0:
        print("    [3] exact ties: worlds", ntie, "| desk contacts kept", tie_n, "| worlds not the host's", tie_off)
        if tie_off > 0 or tie_n != 50 * ntie:
            print("    FAIL [3] the reduction on exact ties is not the host's")
            fails += 1
    if n_desk == 0 or n_fixed == 0 or n_moving == 0 or (want_reduce and ncand <= 50):
        print("    FAIL [2] vacuous: the desk or a jaw never touched, or no reduction")
        fails += 1
    return fails


def main() raises:
    var ctx = DeviceContext()
    print("volume contacts (G6e4),", "float64" if TOWEL_F64 else "float32")
    var fails = _case(ctx, "the gate's block (4x4x4, one cell)", 4, 4, 1, 2250, False)
    fails += _case(ctx, "a finer block (8x8x4, 2x2x1 cells)", 8, 4, 2, 2400, True)
    if fails > 0:
        raise Error(String("test_towel_volume_contacts: ", fails, " check(s) failed"))
    print("test_towel_volume_contacts: ALL PASS")
