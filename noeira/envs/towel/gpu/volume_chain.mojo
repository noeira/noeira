"""A robot and a VOLUME flex (G6e4), N worlds stepped together on an NVIDIA
GPU: the SO-101 picking a soft block (`tests/physics3d/so101_block_ref.py`)
as the CPU engine steps it (`EulerIntegrator`, `DISCRETE=True`, Newton,
elliptic cones, `FlexWorld`), one kernel per stage over every world,
nothing back to the host between steps.

The towel's chain (`towel_gpu_env.mojo`) with the shell's stages replaced
by the volume's (`volume.mojo`, `volume_contacts.mojo`):

  vgk      the nodes' world positions and velocities from the state
           (`apply_flex_passive`: rest position plus `qpos`, and `qvel`)
  vpk      the passive force (elastic, damping) and each cell's rotation
  armk     the arm's smooth dynamics; the nodes' mass, bias and `fnet`
           (the passive force where the towel's had the shell's)
  vvk      the vertices from the nodes
  vgeomk   the walk geoms' poses (`FlexWorld._geom_world_pose`)
  vck      the volume's contacts with them, reduced, with their sides
  rigk     the rigid contacts (`chain.rig_detect`: physics3d's block kernel)
  vconk    both merged in MuJoCo's order (`_mujoco_order`), each volume
           contact's flex side its NPE node bodies and weights
  rowk     the contacts' rows
  vmk      the corotated stiffness's blocks of Mtilde and the shift
  vmtk     Mtilde in its static pattern, the smooth force
  packk, newton_pool, integk   as the towel's

The build must be the volume's: `-D NOEIRA_TOWEL_VOLUME=1` (trilinear) or
`=2` (quadratic) sizes a contact's flex side and the solve's support
(`config.mojo`); the robot's sizes are the towel's (`TOWEL_NB` ...).

Under `discrete` the CPU enters the volume's stiffness as rows of the
cells' stiffness modes; this chain enters it as Mtilde's blocks (MuJoCo's
form, `vmk`). Both are the same minimum to the solver's tolerance.

LIMITS: one interpolated flex and no shell; its nodes are bodies NB + k
on three world slides at dofs NA + 3k (checked); the walk geoms on the
arm's bodies or the world; the contacts' condim 3.

PER-WORLD PARAMETERS (`volume_params.mojo`): every world carries its
block's factors in `PW` (the scene's at construction); `set_params`
writes them (the env stages them for a world's next reset instead).

Gated against the CPU on the SO-101 block scene in
`tests/envs/towel/test_towel_volume_chain.mojo`.
"""

from max.gpu import thread_idx, block_idx
from max.gpu.host import DeviceContext, DeviceBuffer

from noeira.physics3d.fields import Model, DynDims
from noeira.physics3d.fields.spec_fields import SpecFields
from noeira.physics3d.parser.full_parser import parse_xml_full
from noeira.physics3d.parser.expander import expand_mjcf, flexcomps_of_mjcf
from noeira.physics3d.parser.runtime_load import dims_from_flat, build_model_runtime, spec_fields_runtime
from noeira.physics3d.flex import FlexWorld, add_flexes
from noeira.physics3d.flex.world import bodyflex_signature
from noeira.physics3d.flex.collide import FLEX_MAXCONPAIR
from noeira.physics3d.constraints.contact_sides import side_code
from noeira.physics3d.collision.contact_detection import mix_contact_params
from noeira.physics3d.collision.ccd_workspace import CCD_WS_SIZE, COLL_CCD_LANES
from noeira.physics3d.collision.broadphase_sap import _hf_len
from noeira.physics3d.kinematics.quat_math import quat_rotate, gpu_quat_rotate, gpu_quat_mul
from noeira.physics3d.gpu.constants import (
    CONTACT_SIZE, CONTACT_IDX_BODY_A, CONTACT_IDX_BODY_B, CONTACT_IDX_POS_X, CONTACT_IDX_NX, CONTACT_IDX_DIST,
    CONTACT_IDX_INCLUDEMARGIN, CONTACT_IDX_CONDIM, CONTACT_IDX_FRICTION, CONTACT_IDX_FRICTION_SPIN,
    CONTACT_IDX_FRICTION_ROLL, CONTACT_IDX_SOLREF_0, CONTACT_IDX_SOLREF_1, CONTACT_IDX_SOLIMP_0,
    METADATA_SIZE, META_IDX_NUM_CONTACTS, MODEL_GEOM_SIZE, MODEL_JOINT_SIZE, GEOM_IDX_TYPE, GEOM_IDX_BODY,
    GEOM_IDX_POS_X, GEOM_IDX_POS_Y, GEOM_IDX_POS_Z, GEOM_IDX_QUAT_X, GEOM_IDX_QUAT_Y, GEOM_IDX_QUAT_Z,
    GEOM_IDX_QUAT_W, GEOM_IDX_CONTYPE, GEOM_IDX_CONAFFINITY, GEOM_IDX_MARGIN, GEOM_IDX_PRIORITY,
    GEOM_IDX_CONDIM, GEOM_IDX_FRICTION, GEOM_IDX_FRICTION_SPIN, GEOM_IDX_FRICTION_ROLL, GEOM_IDX_SOLREF_0,
    GEOM_IDX_SOLIMP_0, MODEL_META_IDX_SOLVER_ITERATIONS, MODEL_META_IDX_SOLVER_TOLERANCE,
    MODEL_META_IDX_LS_ITERATIONS, MODEL_META_IDX_LS_TOLERANCE, MODEL_META_IDX_WARMSTART_DISABLED,
    MODEL_ACTUATOR_SIZE, ACT_IDX_CTRL_LIMITED, ACT_IDX_CTRL_MIN, ACT_IDX_CTRL_MAX,
)
from std.time import perf_counter_ns
from .config import TOWEL_GDT, TOWEL_VOLUME, TOWEL_SIDE, TOWEL_RNG, TOWEL_PROFILE
from . import newton as nwm
from . import arm_rows as g5k
from .chain import (
    rig_detect, rig_check, RSTAGE, packk, integk, _sig, RCMAX, NST, TPBG, NPAR, RNMV, P_GEOM, P_ROWS,
    FL_G4_OVER, FL_GTYPE, FL_CMAX, FL_RIG,
)
from .tables import TowelTables, TowelCaps, solve_tables, fill_arm_tables, fill_rigid_tables
from .params import NPW, PW_FRIC, PW_SIZE, PW_CX, FM_MAX, FM_GEOM, FM_SHELL, NFMX, rest_pos
from .volume_params import BlockParams, pack_block_params
from .volume import vpk, vvk, vmk, volume_node_cells, volume_vertex_tables, volume_pair_tables, VTPB, npe_of
from .volume_contacts import (
    vck, build_volume_contact_tables, VolumeContactTables, rec_v, VCTPB, CREC, GQS, NFLV, FLV_PROF,
)

comptime GDT = TOWEL_GDT
comptime F = Scalar[GDT]
comptime P = Pointer[F, MutAnyOrigin]
comptime PX = Pointer[Float64, MutAnyOrigin]
comptime PI = Pointer[Int32, MutAnyOrigin]
comptime PL = Pointer[Int64, MutAnyOrigin]
comptime ORDER = TOWEL_VOLUME
comptime NPE = TOWEL_SIDE
comptime VREC = 10 + 2 * NPE  # `rec_v(ORDER)`: vck's record
comptime DT64 = DType.float64
comptime MINMU = 1e-5  # mjMINMU, `mix_contact_params`' friction floor
comptime NVPROF = 14  # the step's stages, in order (`vprof_names`)
comptime NVCKPROF = 6  # vck's counts summed over worlds and steps (`vck_prof_names`)


def vck_prof_names() -> List[String]:
    """What `VolumeChain.profile` adds after the steps: vck's convex
    routine's misses and hits, its cycles on the hits and on the misses (all
    threads), the first pass's and the later passes' cycles (thread 0, a
    world each)."""
    return ["gjk misses", "gjk hits", "hit cycles", "miss cycles", "pass1 cycles", "pass2-4 cycles"]


def vprof_names() -> List[String]:
    """The stages `VolumeChain.profile` times, in the step's order."""
    return ["vgk", "vpk", "armk", "vvk", "vgeomk", "vck", "rigk", "vconk", "rowk", "vmk", "vmtk", "packk",
            "newton", "integk"]


# ── kernels ────────────────────────────────────────────────────────────


def vgk(SX: PX, N0: PX, NQA: PI, NDA: PI, XN: PX, VN: PX, nq_: Int64, nv_: Int64, nn_: Int64, PW: PX):
    """World w's nodes: position `node0 + qpos` and velocity `qvel` on their
    slides (`apply_flex_passive`, `after_detection`), float64; `node0` at
    the world's size (`params.rest_pos`, `volume_params.mojo`)."""
    var w = block_idx.x
    var ssz = PW[unsafe_offset=w * NPW + PW_SIZE]
    var nq = Int(nq_)
    var nn = Int(nn_)
    var sw = w * (nq + Int(nv_))
    var i = thread_idx.x
    while i < nn:
        var qa = Int(NQA[unsafe_offset=i])
        var da = Int(NDA[unsafe_offset=i])
        for r in range(3):
            var x0 = rest_pos(N0[unsafe_offset=3 * i + r], PW[unsafe_offset=w * NPW + PW_CX + r], ssz)
            XN[unsafe_offset=w * 3 * nn + 3 * i + r] = x0 + SX[unsafe_offset=sw + qa + r]
            VN[unsafe_offset=w * 3 * nn + 3 * i + r] = SX[unsafe_offset=sw + nq + da + r]
        i += VTPB


def vgeomk(AWS: P, GB: PI, GL: PX, GQ: PX, nwk_: Int64):
    """Walk geom `gi`'s pose in world w (`FlexWorld._geom_world_pose`, from
    `armk`'s FK of the step's start), as `vck` reads it: position, the
    quaternion (x, y, z, w), the z axis."""
    var w = block_idx.x
    var nwk = Int(nwk_)
    var gi = thread_idx.x
    while gi < nwk:
        var gbody = Int(GB[unsafe_offset=gi])
        var pos = Array[F, 3](fill=F(0))
        for r in range(3):
            pos[r] = F(GL[unsafe_offset=7 * gi + r])
        var qx = F(GL[unsafe_offset=7 * gi + 3])
        var qy = F(GL[unsafe_offset=7 * gi + 4])
        var qz = F(GL[unsafe_offset=7 * gi + 5])
        var qw = F(GL[unsafe_offset=7 * gi + 6])
        if gbody > 0:
            var aw = w * g5k.AW
            var bp = Array[F, 3](fill=F(0))
            for r in range(3):
                bp[r] = AWS[unsafe_offset=aw + g5k.A_XPOS + 3 * gbody + r]
            var bqx = AWS[unsafe_offset=aw + g5k.A_XQUAT + 4 * gbody]
            var bqy = AWS[unsafe_offset=aw + g5k.A_XQUAT + 4 * gbody + 1]
            var bqz = AWS[unsafe_offset=aw + g5k.A_XQUAT + 4 * gbody + 2]
            var bqw = AWS[unsafe_offset=aw + g5k.A_XQUAT + 4 * gbody + 3]
            if pos[0] == F(0) and pos[1] == F(0) and pos[2] == F(0) and qx == F(0) and qy == F(0) and qz == F(0) and qw == F(1):
                pos = bp.copy()
                qx = bqx
                qy = bqy
                qz = bqz
                qw = bqw
            else:
                var rp = gpu_quat_rotate(bqx, bqy, bqz, bqw, pos[0], pos[1], pos[2])
                for r in range(3):
                    pos[r] = bp[r] + rp[r]
                var wq = gpu_quat_mul(bqx, bqy, bqz, bqw, qx, qy, qz, qw)
                qx = wq[0]
                qy = wq[1]
                qz = wq[2]
                qw = wq[3]
        var z = quat_rotate[GDT](qx, qy, qz, qw, F(0), F(0), F(1))
        var o = (w * nwk + gi) * GQS
        for r in range(3):
            GQ[unsafe_offset=o + r] = Float64(pos[r])
        GQ[unsafe_offset=o + 3] = Float64(qx)
        GQ[unsafe_offset=o + 4] = Float64(qy)
        GQ[unsafe_offset=o + 5] = Float64(qz)
        GQ[unsafe_offset=o + 6] = Float64(qw)
        GQ[unsafe_offset=o + 7] = Float64(z[0])
        GQ[unsafe_offset=o + 8] = Float64(z[1])
        GQ[unsafe_offset=o + 9] = Float64(z[2])
        gi += 32


def vconk(
    OUTV: PX, OIV: PI, PARV: PX, WB: PI, NBD: PI, GK: PL, RC: P, SM: P,
    CF: P, CS: PI, CW: P, NCW: PI, STAT: PI, cmax_: Int64, maxc_: Int64, FMV: PX, PW: PX,
):
    """The volume's contacts and the rigid ones merged into the rows' slots
    (`cmax` a world), in MuJoCo's order (`_mujoco_order`: both runs sorted
    by bodyflex signature, a rigid contact before a flex one of a key no
    smaller). A volume contact is written as `FlexWorld._emit_contact`
    does: side A its nodes' bodies and weights, side B the walk geom's
    body (or -1, the world), its parameters the walk geom's mixed with the
    flex's (`PARV`, `NPAR` each: `mix_contact_params`, then the margin),
    the slide friction re-mixed at the world's friction factor (`FMV`,
    `NFMX` a walk geom: the towel's `conk` rule)."""
    var w = block_idx.x
    var tid = thread_idx.x
    var cmax = Int(cmax_)
    var maxc = Int(maxc_)
    var nf = Int(OIV[unsafe_offset=w * NFLV])
    var raw_f = nf
    var flags = 0
    if OIV[unsafe_offset=w * NFLV + 1] != 0 or nf > maxc:
        flags |= FL_G4_OVER
        nf = min(nf, maxc)
    if OIV[unsafe_offset=w * NFLV + 2] != 0:
        flags |= FL_GTYPE
    var nrig = Int(SM[unsafe_offset=w * METADATA_SIZE + META_IDX_NUM_CONTACTS])
    if nrig < 0 or nrig > RCMAX:
        flags |= FL_RIG
        nrig = max(0, min(nrig, RCMAX))
    var nc = nrig + nf
    var raw_r = nrig + raw_f
    if nc > cmax:
        flags |= FL_CMAX
        nc = cmax
    if tid == 0:
        NCW[unsafe_offset=w] = Int32(nc)
        var sb = w * NST
        STAT[unsafe_offset=sb] = Int32(nf)
        STAT[unsafe_offset=sb + 1] = 0
        STAT[unsafe_offset=sb + 2] = Int32(flags)
        STAT[unsafe_offset=sb + 7] = Int32(nrig)
        STAT[unsafe_offset=sb + P_GEOM] = max(STAT[unsafe_offset=sb + P_GEOM], Int32(raw_f))
        STAT[unsafe_offset=sb + P_ROWS] = max(STAT[unsafe_offset=sb + P_ROWS], Int32(raw_r))
    var rb = w * RCMAX * CONTACT_SIZE
    var q = tid
    while q < nrig + nf:
        if q < nrig:
            var ro = rb + q * CONTACT_SIZE
            var rk = _sig(Int(RC[unsafe_offset=ro + CONTACT_IDX_BODY_A]), Int(RC[unsafe_offset=ro + CONTACT_IDX_BODY_B]))
            var before = 0
            for f in range(nf):
                if Int(GK[unsafe_offset=Int(OUTV[unsafe_offset=(w * maxc + f) * VREC])]) < rk:
                    before += 1
            var dsl = q + before
            if dsl < cmax:
                var o = (w * cmax + dsl) * CONTACT_SIZE
                for t in range(CONTACT_SIZE):
                    CF[unsafe_offset=o + t] = RC[unsafe_offset=ro + t]
                for t in range(g5k.CSS):
                    CS[unsafe_offset=(w * cmax + dsl) * g5k.CSS + t] = 0
                for t in range(g5k.CWS):
                    CW[unsafe_offset=(w * cmax + dsl) * g5k.CWS + t] = F(0)
            q += TPBG
            continue
        var c = q - nrig
        var b = (w * maxc + c) * VREC
        var gi = Int(OUTV[unsafe_offset=b])
        var kc = Int(GK[unsafe_offset=gi])
        var rbefore = 0
        for i in range(nrig):
            var ro = rb + i * CONTACT_SIZE
            if _sig(Int(RC[unsafe_offset=ro + CONTACT_IDX_BODY_A]), Int(RC[unsafe_offset=ro + CONTACT_IDX_BODY_B])) <= kc:
                rbefore += 1
        var dsl = c + rbefore
        if dsl >= cmax:
            q += TPBG
            continue
        var o = (w * cmax + dsl) * CONTACT_SIZE
        var so = (w * cmax + dsl) * g5k.CSS
        var wo = (w * cmax + dsl) * g5k.CWS
        for t in range(CONTACT_SIZE):
            CF[unsafe_offset=o + t] = F(0)
        for t in range(g5k.CSS):
            CS[unsafe_offset=so + t] = 0
        for t in range(g5k.CWS):
            CW[unsafe_offset=wo + t] = F(0)
        # side A: the nodes' bodies and weights (vck dropped the zero weights)
        var n = Int(OUTV[unsafe_offset=b + 9])
        CS[unsafe_offset=so] = Int32(n)
        for i in range(n):
            CS[unsafe_offset=so + 2 + i] = NBD[unsafe_offset=Int(OUTV[unsafe_offset=b + 10 + i])]
            CW[unsafe_offset=wo + i] = F(OUTV[unsafe_offset=b + 10 + NPE + i])
        CF[unsafe_offset=o + CONTACT_IDX_BODY_A] = F(side_code(0))
        CF[unsafe_offset=o + CONTACT_IDX_BODY_B] = F(Int(WB[unsafe_offset=gi]))
        CF[unsafe_offset=o + CONTACT_IDX_DIST] = F(OUTV[unsafe_offset=b + 2])
        for r in range(3):
            CF[unsafe_offset=o + CONTACT_IDX_POS_X + r] = F(OUTV[unsafe_offset=b + 3 + r])
            CF[unsafe_offset=o + CONTACT_IDX_NX + r] = F(OUTV[unsafe_offset=b + 6 + r])
        var pp = NPAR * gi
        CF[unsafe_offset=o + CONTACT_IDX_INCLUDEMARGIN] = F(PARV[unsafe_offset=pp + 12])
        CF[unsafe_offset=o + CONTACT_IDX_CONDIM] = F(PARV[unsafe_offset=pp])
        var fr = PARV[unsafe_offset=pp + 1]
        var fmode = Int(FMV[unsafe_offset=NFMX * gi])
        if fmode != FM_GEOM:
            var fw = FMV[unsafe_offset=NFMX * gi + 2] * PW[unsafe_offset=w * NPW + PW_FRIC]
            var fa = FMV[unsafe_offset=NFMX * gi + 1]
            if fmode == FM_MAX:
                fr = fa if fa > fw else fw
            else:
                fr = fw
            if fr < MINMU:
                fr = MINMU
        CF[unsafe_offset=o + CONTACT_IDX_FRICTION] = F(fr)
        CF[unsafe_offset=o + CONTACT_IDX_FRICTION_SPIN] = F(PARV[unsafe_offset=pp + 2])
        CF[unsafe_offset=o + CONTACT_IDX_FRICTION_ROLL] = F(PARV[unsafe_offset=pp + 3])
        CF[unsafe_offset=o + CONTACT_IDX_SOLREF_0] = F(PARV[unsafe_offset=pp + 4])
        CF[unsafe_offset=o + CONTACT_IDX_SOLREF_1] = F(PARV[unsafe_offset=pp + 5])
        for i in range(5):
            CF[unsafe_offset=o + CONTACT_IDX_SOLIMP_0 + i] = F(PARV[unsafe_offset=pp + 6 + i])
        q += TPBG


def vmtk(RP: PI, SRCK: PI, SRCI: PI, AWS: P, OUTA: P, MBV: P, SH: P, MTV: P, FS: P,
         nv_: Int64, nn_: Int64, npair_: Int64, mst_: Int64, fst_: Int64):
    """Mtilde into the solve's slots, one thread a row. A slot's source: 0
    the arm's M (`r * NA + c`), 1 a node block's diagonal: the dof's mass
    plus `vmk`'s entry, 3 `vmk`'s entry (index `pair * 9 + 3 r + c`). Then
    FSM = fnet plus `vmk`'s shift."""
    var w = block_idx.x
    var nv = Int(nv_)
    var nn = Int(nn_)
    var aw = w * g5k.AW
    var ob = w * (g5k.AW + 4 * nv)
    var mb = w * Int(npair_) * 9
    var r = thread_idx.x
    while r < nv:
        for p in range(Int(RP[unsafe_offset=r]), Int(RP[unsafe_offset=r + 1])):
            var kind = Int(SRCK[unsafe_offset=p])
            var ix = Int(SRCI[unsafe_offset=p])
            var v: F
            if kind == 0:
                v = AWS[unsafe_offset=aw + g5k.A_M + ix]
            elif kind == 1:
                v = OUTA[unsafe_offset=ob + g5k.AW + r] + MBV[unsafe_offset=mb + ix]
            else:
                v = MBV[unsafe_offset=mb + ix]
            MTV[unsafe_offset=w * Int(mst_) + p] = v
        var fs: F
        if r < g5k.NA:
            fs = AWS[unsafe_offset=aw + g5k.A_FNET + r]
        else:
            fs = OUTA[unsafe_offset=ob + g5k.AW + 2 * nv + r] + SH[unsafe_offset=w * 3 * nn + (r - g5k.NA)]
        FS[unsafe_offset=w * Int(fst_) + r] = fs
        r += g5k.TPB


# ── the host's tables ──────────────────────────────────────────────────


struct VolumeTables(Movable):
    """The chain's tables for one scene: the towel's shared ones (the arm,
    the rigid detection, Mtilde's pattern, the solve: `TowelTables`) and the
    volume's."""

    var t: TowelTables
    var ct: VolumeContactTables
    var nn: Int  # the nodes
    var ncell: Int
    var cx: Int
    var cy: Int
    var cz: Int
    var npair: Int  # `vmk`'s (node, node) pairs, both triangles
    var damping: Float64
    var maxc: Int  # vck's contacts a world: 50 a walk geom
    var N0l: List[Float64]
    var STIFFl: List[Float64]
    var NCPl: List[Int32]
    var NCLl: List[Int32]
    var VIl: List[Int32]
    var VBl: List[Float64]
    var PPl: List[Int32]
    var PBl: List[Int32]
    var PCl: List[Int32]
    var PLl: List[Int32]
    var NQAl: List[Int32]
    var NDAl: List[Int32]
    var NBDl: List[Int32]
    var GLl: List[Float64]
    var GBl: List[Int32]
    var WBl: List[Int32]
    var GKl: List[Int64]
    var PARl: List[Float64]
    var FMVl: List[Float64]  # `NFMX` a walk geom: the friction's mix mode, the geom's, the flex's
    var BASEl: List[Float64]  # the block's base centre: the nodes' mean x and y, their least z
    var QPOS0l: List[Float64]  # the model's `qpos0`

    def __init__(out self):
        self.t = TowelTables()
        self.ct = VolumeContactTables()
        self.nn = 0
        self.ncell = 0
        self.cx = 0
        self.cy = 0
        self.cz = 0
        self.npair = 0
        self.damping = 0.0
        self.maxc = 0
        self.N0l = List[Float64]()
        self.STIFFl = List[Float64]()
        self.NCPl = List[Int32]()
        self.NCLl = List[Int32]()
        self.VIl = List[Int32]()
        self.VBl = List[Float64]()
        self.PPl = List[Int32]()
        self.PBl = List[Int32]()
        self.PCl = List[Int32]()
        self.PLl = List[Int32]()
        self.NQAl = List[Int32]()
        self.NDAl = List[Int32]()
        self.NBDl = List[Int32]()
        self.GLl = List[Float64]()
        self.GBl = List[Int32]()
        self.WBl = List[Int32]()
        self.GKl = List[Int64]()
        self.PARl = List[Float64]()
        self.FMVl = List[Float64]()
        self.BASEl = List[Float64]()
        self.QPOS0l = List[Float64]()


def build_volume_tables(scene: String, asset_dir: String = String(".")) raises -> VolumeTables:
    """The chain's tables for `scene`, from the CPU's own model (the same
    parser, loader and flex world the CPU steps). Raises on a scene the
    chain's static sizes do not cover."""
    comptime S = Scalar[DT64]
    var vt = VolumeTables()
    var flat = expand_mjcf(scene, asset_dir)
    var fmd = parse_xml_full(flat, asset_dir)
    var dims = dims_from_flat(fmd, max_contacts=1024, nmesh_verts=RNMV)
    var m = Model[DT64, DynDims](dims)
    build_model_runtime[DT64](fmd, dims, m)
    var sf = spec_fields_runtime[DT64](fmd, dims, m)
    var world = FlexWorld[DT64]()
    add_flexes[DT64, DynDims](world, flexcomps_of_mjcf(scene, asset_dir), fmd, m, dims)
    if len(world.flexes) != 1 or len(world.shells) != 0:
        raise Error("volume chain: the scene needs one interpolated flex and no shell")
    ref fb = world.flexes[0]
    ref fl = fb.nodes.flex
    if fl.order != ORDER:
        raise Error(String("volume chain: a flex of order ", fl.order, " on a build for ", ORDER, " (NOEIRA_TOWEL_VOLUME)"))
    var nq = dims.get_nq()
    var nv = dims.get_nv()
    var NA = g5k.NA
    var nn = fl.node_count()
    if nv != NA + 3 * nn or nq != nv or dims.get_nact() != g5k.NU:
        raise Error(String("volume chain: the scene's dofs are not NA ", NA, " then three a node, or not NU ", g5k.NU, " servos"))
    for k in range(nn):
        if fb.node_body[k] != g5k.NB + k or fb.nodes.qadr[k] != NA + 3 * k or fb.nodes.dofadr[k] != NA + 3 * k:
            raise Error("volume chain: node k is not body NB + k on dofs NA + 3k")
    var s_rng = 0
    for g in range(dims.get_ngeom()):
        var go = g * MODEL_GEOM_SIZE
        if Float64(m.geoms.data[go + GEOM_IDX_CONTYPE]) != 0.0 or Float64(m.geoms.data[go + GEOM_IDX_CONAFFINITY]) != 0.0:
            s_rng = g + 1
    if s_rng > TOWEL_RNG:
        raise Error(String("volume chain: the scene's collidable geoms reach ", s_rng, "; build with -D NOEIRA_TOWEL_RNG=", s_rng))
    var t = TowelTables()
    t.nq = nq
    t.nv = nv
    t.nvert = nn
    t.h = fmd.timestep
    fill_arm_tables(t, m, sf, dims, nn)
    fill_rigid_tables(t, m, dims)
    for i in range(nq):
        vt.QPOS0l.append(Float64(sf.qpos0.data[i]))
    for a in range(g5k.NU):
        var o = a * MODEL_ACTUATOR_SIZE
        if Float64(sf.actuators.data[o + ACT_IDX_CTRL_LIMITED]) == 0.0:
            raise Error(String("volume chain: actuator ", a, " has no ctrlrange"))
        t.ctrl_lo.append(Float64(sf.actuators.data[o + ACT_IDX_CTRL_MIN]))
        t.ctrl_hi.append(Float64(sf.actuators.data[o + ACT_IDX_CTRL_MAX]))
    var nbody = t.nbody

    # ---- the volume: passive force, vertices, stiffness blocks
    vt.nn = nn
    vt.cx = fl.cx
    vt.cy = fl.cy
    vt.cz = fl.cz
    vt.ncell = fl.cx * fl.cy * fl.cz
    vt.damping = Float64(fl.damping)
    for k in range(len(fl.node0)):
        vt.N0l.append(Float64(fl.node0[k]))
    var bx = 0.0
    var by = 0.0
    var bz = 1e300
    for k in range(nn):
        bx += vt.N0l[3 * k]
        by += vt.N0l[3 * k + 1]
        bz = min(bz, vt.N0l[3 * k + 2])
    vt.BASEl = [bx / Float64(nn), by / Float64(nn), bz]
    for k in range(len(fl.stiffness)):
        vt.STIFFl.append(Float64(fl.stiffness[k]))
    volume_node_cells(ORDER, fl.cx, fl.cy, fl.cz, vt.NCPl, vt.NCLl)
    var v0 = List[Float64]()
    for k in range(len(fb.vert0)):
        v0.append(Float64(fb.vert0[k]))
    volume_vertex_tables(ORDER, fl.cx, fl.cy, fl.cz, v0, fb.vertcell, vt.VIl, vt.VBl)
    volume_pair_tables(ORDER, fl.cx, fl.cy, fl.cz, vt.PPl, vt.PBl, vt.PCl, vt.PLl)
    vt.npair = len(vt.PBl)
    for k in range(nn):
        vt.NQAl.append(Int32(fb.nodes.qadr[k]))
        vt.NDAl.append(Int32(fb.nodes.dofadr[k]))
        vt.NBDl.append(Int32(fb.node_body[k]))

    # ---- the volume's contacts: the walk geoms' poses, keys and parameters
    vt.ct = build_volume_contact_tables[DT64, DynDims](world, 0, m, nbody)
    var key0 = nbody + world.flex_mjid[0]
    for k in range(len(vt.ct.walk_geom)):
        var go = vt.ct.walk_geom[k] * MODEL_GEOM_SIZE
        var gbody = Int(Float64(m.geoms.data[go + GEOM_IDX_BODY]))
        if gbody >= g5k.NB:
            raise Error("volume chain: a walk geom on a body past the arm's")
        vt.GLl.append(Float64(m.geoms.data[go + GEOM_IDX_POS_X]))
        vt.GLl.append(Float64(m.geoms.data[go + GEOM_IDX_POS_Y]))
        vt.GLl.append(Float64(m.geoms.data[go + GEOM_IDX_POS_Z]))
        vt.GLl.append(Float64(m.geoms.data[go + GEOM_IDX_QUAT_X]))
        vt.GLl.append(Float64(m.geoms.data[go + GEOM_IDX_QUAT_Y]))
        vt.GLl.append(Float64(m.geoms.data[go + GEOM_IDX_QUAT_Z]))
        vt.GLl.append(Float64(m.geoms.data[go + GEOM_IDX_QUAT_W]))
        vt.GBl.append(Int32(gbody))
        vt.WBl.append(Int32(gbody if gbody > 0 else -1))
        vt.GKl.append(Int64(bodyflex_signature(gbody, key0)))
        var par = mix_contact_params[DT64](
            Int(Float64(m.geoms.data[go + GEOM_IDX_PRIORITY])),
            Int(Float64(m.geoms.data[go + GEOM_IDX_CONDIM])),
            S(Float64(m.geoms.data[go + GEOM_IDX_FRICTION])),
            S(Float64(m.geoms.data[go + GEOM_IDX_FRICTION_SPIN])),
            S(Float64(m.geoms.data[go + GEOM_IDX_FRICTION_ROLL])),
            S(Float64(m.geoms.data[go + GEOM_IDX_SOLREF_0])),
            S(Float64(m.geoms.data[go + GEOM_IDX_SOLREF_0 + 1])),
            S(Float64(m.geoms.data[go + GEOM_IDX_SOLIMP_0])),
            S(Float64(m.geoms.data[go + GEOM_IDX_SOLIMP_0 + 1])),
            S(Float64(m.geoms.data[go + GEOM_IDX_SOLIMP_0 + 2])),
            S(Float64(m.geoms.data[go + GEOM_IDX_SOLIMP_0 + 3])),
            S(Float64(m.geoms.data[go + GEOM_IDX_SOLIMP_0 + 4])),
            fb.priority, fb.condim, fb.friction[0], fb.friction[1], fb.friction[2], fb.solref[0], fb.solref[1],
            fb.solimp[0], fb.solimp[1], fb.solimp[2], fb.solimp[3], fb.solimp[4],
        )
        if Int(Float64(par[0])) != 3:
            raise Error("volume chain: a volume contact of condim other than 3")
        for q in range(12):
            vt.PARl.append(Float64(par[q]))
        vt.PARl.append(Float64(S(Float64(m.geoms.data[go + GEOM_IDX_MARGIN])) + fb.margin))
        var gprio = Int(Float64(m.geoms.data[go + GEOM_IDX_PRIORITY]))
        vt.FMVl.append(Float64(FM_MAX if gprio == fb.priority else (FM_GEOM if gprio > fb.priority else FM_SHELL)))
        vt.FMVl.append(Float64(m.geoms.data[go + GEOM_IDX_FRICTION]))
        vt.FMVl.append(Float64(fb.friction[0]))
    vt.maxc = max(1, FLEX_MAXCONPAIR * len(vt.ct.walk_geom))

    # ---- Mtilde's static pattern (vmtk) and the solve's static int block
    var RPl = List[Int32](length=nv + 1, fill=0)
    var COLl = List[Int]()
    for r in range(NA):
        for c in range(NA):
            COLl.append(c)
            t.SKl.append(Int32(0))
            t.SIl.append(Int32(r * NA + c))
        RPl[r + 1] = Int32(len(COLl))
    for a in range(nn):
        for r in range(3):
            for p in range(Int(vt.PPl[a]), Int(vt.PPl[a + 1])):
                var b = Int(vt.PBl[p])
                for c in range(3):
                    COLl.append(NA + 3 * b + c)
                    t.SKl.append(Int32(1 if (b == a and r == c) else 3))
                    t.SIl.append(Int32(9 * p + 3 * r + c))
            RPl[NA + 3 * a + r + 1] = Int32(len(COLl))
    for r in range(nv):
        for p in range(Int(RPl[r]) + 1, Int(RPl[r + 1])):
            if COLl[p] <= COLl[p - 1]:
                raise Error("volume chain: Mtilde's pattern is not ascending in a row")
    var cm = 512
    t.caps = TowelCaps(vt.maxc, 0, 0, cm, cm)
    var st = solve_tables(RPl, COLl, nv, cm, False, False)
    t.nl = st.nl
    t.tcap = st.tcap
    t.PIS = st.PIS.copy()
    t.nnz = len(COLl)
    t.RPl = RPl^
    t.tol = Float64(m.meta.data[MODEL_META_IDX_SOLVER_TOLERANCE])
    t.lstol = Float64(m.meta.data[MODEL_META_IDX_LS_TOLERANCE])
    t.niter = Int(Float64(m.meta.data[MODEL_META_IDX_SOLVER_ITERATIONS]))
    t.lsiter = Int(Float64(m.meta.data[MODEL_META_IDX_LS_ITERATIONS]))
    t.wsf = 0 if Float64(m.meta.data[MODEL_META_IDX_WARMSTART_DISABLED]) != 0.0 else 1
    vt.t = t^
    return vt^


# ── the chain ──────────────────────────────────────────────────────────


def _ib(ctx: DeviceContext[], l: List[Int32]) raises -> DeviceBuffer[DType.int32]:
    var b = ctx.enqueue_create_buffer[DType.int32](max(len(l), 1))
    with b.map_to_host() as hb:
        for i in range(len(l)):
            hb[i] = l[i]
    return b^


def _xb(ctx: DeviceContext[], l: List[Float64]) raises -> DeviceBuffer[DType.float64]:
    var b = ctx.enqueue_create_buffer[DType.float64](max(len(l), 1))
    with b.map_to_host() as hb:
        for i in range(len(l)):
            hb[i] = l[i]
    return b^


def _fb(ctx: DeviceContext[], l: List[Float64]) raises -> DeviceBuffer[GDT]:
    var b = ctx.enqueue_create_buffer[GDT](max(len(l), 1))
    with b.map_to_host() as hb:
        for i in range(len(l)):
            hb[i] = F(l[i])
    return b^


struct VolumeChain(Movable):
    """N worlds of the scene, their physics step on the device (see the
    module's docstring). The state is loaded and read back by the host
    (`load_states`, `states`); the servos' ctrl is set by `set_ctrl`."""

    var n_envs: Int
    var pool_blocks: Int
    var nq: Int
    var nv: Int
    var nn: Int
    var nvert: Int
    var ncell: Int
    var cx: Int
    var cy: Int
    var cz: Int
    var npair: Int
    var nwk: Int
    var nbody: Int
    var maxc: Int
    var cmax: Int
    var nl: nwm.NL
    var tcap: Int
    var h: Float64
    var damping: Float64
    var tol: Float64
    var lstol: Float64
    var niter: Int
    var lsiter: Int
    var wsf: Int
    var qpos0: List[Float64]  # the model's
    var ctrl_lo: List[Float64]  # the servos' ctrlrange
    var ctrl_hi: List[Float64]
    var node0: List[Float64]  # the nodes' rest positions (a node is `node0 + qpos` on its slides)
    var base: List[Float64]  # the size's centre (`volume_params.mojo`)
    var prof: List[Int]  # `-D NOEIRA_TOWEL_PROFILE`: ns by stage (`vprof_names`), then the steps
    var prof_t: Int
    var nvck: Int
    var nitem: Int
    var maxg: Int
    # the state
    var SX: DeviceBuffer[DType.float64]
    var ST: DeviceBuffer[GDT]
    var QP: DeviceBuffer[DType.float64]
    var CT: DeviceBuffer[DType.float64]
    var STAT: DeviceBuffer[DType.int32]
    var CNT: DeviceBuffer[DType.int32]
    var flag: DeviceBuffer[DType.int32]
    var PW: DeviceBuffer[DType.float64]
    # the arm
    var MB: DeviceBuffer[GDT]
    var AI: DeviceBuffer[DType.int32]
    var VM: DeviceBuffer[GDT]
    var AWS: DeviceBuffer[GDT]
    var AWI: DeviceBuffer[DType.int32]
    var OUTA: DeviceBuffer[GDT]
    var FVS: DeviceBuffer[DType.int32]
    # the volume
    var N0X: DeviceBuffer[DType.float64]
    var STIFF: DeviceBuffer[GDT]
    var NQA: DeviceBuffer[DType.int32]
    var NDA: DeviceBuffer[DType.int32]
    var NBD: DeviceBuffer[DType.int32]
    var XN: DeviceBuffer[DType.float64]
    var VN: DeviceBuffer[DType.float64]
    var CB: DeviceBuffer[GDT]
    var ROT: DeviceBuffer[GDT]
    var PF: DeviceBuffer[GDT]
    var NCP: DeviceBuffer[DType.int32]
    var NCL: DeviceBuffer[DType.int32]
    var VI: DeviceBuffer[DType.int32]
    var VB: DeviceBuffer[DType.float64]
    var XV: DeviceBuffer[DType.float64]
    var CB2: DeviceBuffer[GDT]
    var PP: DeviceBuffer[DType.int32]
    var PB: DeviceBuffer[DType.int32]
    var PC: DeviceBuffer[DType.int32]
    var PLb: DeviceBuffer[DType.int32]
    var MBV: DeviceBuffer[GDT]
    var SH: DeviceBuffer[GDT]
    # the volume's contacts
    var VIc: DeviceBuffer[DType.int32]
    var VFc: DeviceBuffer[DType.float64]
    var MV: DeviceBuffer[GDT]
    var MEA: DeviceBuffer[GDT]
    var ME: DeviceBuffer[GDT]
    var WS: DeviceBuffer[GDT]
    var CAND: DeviceBuffer[DType.float64]
    var MD: DeviceBuffer[DType.float64]
    var LS: DeviceBuffer[DType.int32]
    var OUTV: DeviceBuffer[DType.float64]
    var OIV: DeviceBuffer[DType.int32]
    var GQ: DeviceBuffer[DType.float64]
    var GL: DeviceBuffer[DType.float64]
    var GB: DeviceBuffer[DType.int32]
    var WB: DeviceBuffer[DType.int32]
    var GK: DeviceBuffer[DType.int64]
    var PARV: DeviceBuffer[DType.float64]
    var FMV: DeviceBuffer[DType.float64]
    # the merged contacts and their rows
    var CF: DeviceBuffer[GDT]
    var CS: DeviceBuffer[DType.int32]
    var CW: DeviceBuffer[GDT]
    var NCW: DeviceBuffer[DType.int32]
    var BT: DeviceBuffer[DType.int32]
    var IW: DeviceBuffer[GDT]
    var OR: DeviceBuffer[GDT]
    var OS: DeviceBuffer[GDT]
    var RP: DeviceBuffer[DType.int32]
    var SK: DeviceBuffer[DType.int32]
    var SI: DeviceBuffer[DType.int32]
    # the rigid detection
    var GEO: DeviceBuffer[GDT]
    var EXC: DeviceBuffer[GDT]
    var PRS: DeviceBuffer[GDT]
    var MMT: DeviceBuffer[GDT]
    var MVT: DeviceBuffer[GDT]
    var MPL: DeviceBuffer[GDT]
    var MPV: DeviceBuffer[GDT]
    var MPM: DeviceBuffer[GDT]
    var MVP: DeviceBuffer[GDT]
    var MVE: DeviceBuffer[GDT]
    var MED: DeviceBuffer[GDT]
    var HFM: DeviceBuffer[GDT]
    var HFD: DeviceBuffer[GDT]
    var RC: DeviceBuffer[GDT]
    var SM: DeviceBuffer[GDT]
    var WSR: DeviceBuffer[GDT]
    var RXP: DeviceBuffer[GDT]  # `rig_detect`'s body poses, its staging rows
    var RXQ: DeviceBuffer[GDT]
    var RSG: DeviceBuffer[GDT]
    # the solve
    var pf: DeviceBuffer[GDT]
    var pi: DeviceBuffer[DType.int32]
    var Hb: DeviceBuffer[GDT]
    var HTb: DeviceBuffer[DType.int32]
    var Vb: DeviceBuffer[GDT]
    var Cb: DeviceBuffer[GDT]
    var CIb: DeviceBuffer[DType.int32]
    var SRb: DeviceBuffer[GDT]
    var SRIb: DeviceBuffer[DType.int32]
    var Ob: DeviceBuffer[DType.int32]
    var TMb: DeviceBuffer[DType.int64]

    def __init__(
        out self, ctx: DeviceContext[], n_envs: Int, scene: String, pool_blocks: Int = 680,
        asset_dir: String = String("."),
    ) raises:
        """`n_envs` worlds of `scene`, every one at rest (`qpos` 0, `qvel`
        0) until `load_states`. `pool_blocks`: the blocks the contacts and
        the solve run on (at most `n_envs` are used)."""
        comptime assert TOWEL_VOLUME == 1 or TOWEL_VOLUME == 2, "the chain of a volume: build with -D NOEIRA_TOWEL_VOLUME=1 or 2"
        if n_envs < 1 or pool_blocks < 1:
            raise Error("VolumeChain: n_envs and pool_blocks must be at least 1")
        var vt = build_volume_tables(scene, asset_dir)
        ref t = vt.t
        var nw = n_envs
        var NBP = min(nw, pool_blocks)
        self.n_envs = nw
        self.pool_blocks = NBP
        self.nq = t.nq
        self.nv = t.nv
        self.nn = vt.nn
        self.nvert = Int(vt.ct.vi[0])
        self.ncell = vt.ncell
        self.cx = vt.cx
        self.cy = vt.cy
        self.cz = vt.cz
        self.npair = vt.npair
        self.nwk = len(vt.ct.walk_geom)
        self.nbody = t.nbody
        self.maxc = vt.maxc
        self.cmax = t.caps.cmax
        self.nl = t.nl
        self.tcap = t.tcap
        self.h = t.h
        self.damping = vt.damping
        self.tol = t.tol
        self.lstol = t.lstol
        self.niter = t.niter
        self.lsiter = t.lsiter
        self.wsf = t.wsf
        self.qpos0 = vt.QPOS0l.copy()
        self.ctrl_lo = t.ctrl_lo.copy()
        self.ctrl_hi = t.ctrl_hi.copy()
        self.node0 = vt.N0l.copy()
        self.nvck = NBP
        self.nitem = vt.ct.nitem
        self.maxg = max(vt.ct.maxg, 1)
        var nq = self.nq
        var nv = self.nv
        var nn = self.nn
        var snw = nq + nv
        var nl = t.nl

        self.SX = ctx.enqueue_create_buffer[DType.float64](nw * snw)
        self.ST = ctx.enqueue_create_buffer[GDT](nw * snw)
        self.QP = ctx.enqueue_create_buffer[DType.float64](nw * nq)
        self.SX.enqueue_fill(0.0)
        self.ST.enqueue_fill(F(0))
        self.QP.enqueue_fill(0.0)
        self.CT = ctx.enqueue_create_buffer[DType.float64](nw * g5k.NU)
        self.CT.enqueue_fill(0.0)
        self.STAT = ctx.enqueue_create_buffer[DType.int32](nw * NST)
        self.STAT.enqueue_fill(0)
        self.CNT = ctx.enqueue_create_buffer[DType.int32](2)
        self.CNT.enqueue_fill(0)
        self.flag = ctx.enqueue_create_buffer[DType.int32](nw)
        self.flag.enqueue_fill(0)
        self.base = vt.BASEl.copy()
        self.prof = List[Int](length=NVPROF + 1 + NVCKPROF, fill=0)
        self.prof_t = 0
        var pw0 = pack_block_params(BlockParams(), self.base[0], self.base[1], self.base[2])
        self.PW = ctx.enqueue_create_buffer[DType.float64](nw * NPW)
        with self.PW.map_to_host() as hb:
            for w in range(nw):
                for k in range(NPW):
                    hb[w * NPW + k] = pw0[k]

        self.MB = _fb(ctx, t.MBl)
        self.AI = _ib(ctx, t.AIl)
        self.VM = _fb(ctx, t.VMl)
        self.AWS = ctx.enqueue_create_buffer[GDT](nw * g5k.AW)
        self.AWI = ctx.enqueue_create_buffer[DType.int32](nw * g5k.AWI)
        self.OUTA = ctx.enqueue_create_buffer[GDT](nw * (g5k.AW + 4 * nv))
        self.AWS.enqueue_fill(F(0))
        self.AWI.enqueue_fill(0)
        self.OUTA.enqueue_fill(F(0))
        var fvs = List[Int32]()
        for k in range(nn):
            fvs.append(Int32(k))
        self.FVS = _ib(ctx, fvs)

        self.N0X = _xb(ctx, vt.N0l)
        self.STIFF = _fb(ctx, vt.STIFFl)
        self.NQA = _ib(ctx, vt.NQAl)
        self.NDA = _ib(ctx, vt.NDAl)
        self.NBD = _ib(ctx, vt.NBDl)
        self.XN = ctx.enqueue_create_buffer[DType.float64](nw * 3 * nn)
        self.VN = ctx.enqueue_create_buffer[DType.float64](nw * 3 * nn)
        self.CB = ctx.enqueue_create_buffer[GDT](nw * self.ncell * NPE * 6)
        self.ROT = ctx.enqueue_create_buffer[GDT](nw * self.ncell * 9)
        self.PF = ctx.enqueue_create_buffer[GDT](2 * nw * 3 * nn)
        self.PF.enqueue_fill(F(0))
        self.NCP = _ib(ctx, vt.NCPl)
        self.NCL = _ib(ctx, vt.NCLl)
        self.VI = _ib(ctx, vt.VIl)
        self.VB = _xb(ctx, vt.VBl)
        self.XV = ctx.enqueue_create_buffer[DType.float64](nw * 3 * self.nvert)
        self.CB2 = ctx.enqueue_create_buffer[GDT](nw * self.ncell * NPE * NPE * 9)
        self.PP = _ib(ctx, vt.PPl)
        self.PB = _ib(ctx, vt.PBl)
        self.PC = _ib(ctx, vt.PCl)
        self.PLb = _ib(ctx, vt.PLl)
        self.MBV = ctx.enqueue_create_buffer[GDT](nw * self.npair * 9)
        self.SH = ctx.enqueue_create_buffer[GDT](nw * 3 * nn)

        self.VIc = _ib(ctx, vt.ct.vi)
        self.VFc = _xb(ctx, vt.ct.vf)
        self.MV = _fb(ctx, vt.ct.mv)
        self.MEA = _fb(ctx, vt.ct.mea)
        self.ME = _fb(ctx, vt.ct.me)
        self.WS = ctx.enqueue_create_buffer[GDT](NBP * VCTPB * CCD_WS_SIZE)
        self.WS.enqueue_fill(F(0))
        self.CAND = ctx.enqueue_create_buffer[DType.float64](NBP * max(self.nitem, 1) * CREC)
        self.MD = ctx.enqueue_create_buffer[DType.float64](NBP * self.maxg)
        self.LS = ctx.enqueue_create_buffer[DType.int32](NBP * self.maxg)
        self.OUTV = ctx.enqueue_create_buffer[DType.float64](nw * self.maxc * VREC)
        self.OIV = ctx.enqueue_create_buffer[DType.int32](nw * NFLV)
        self.OIV.enqueue_fill(0)
        self.GQ = ctx.enqueue_create_buffer[DType.float64](nw * max(self.nwk, 1) * GQS)
        self.GL = _xb(ctx, vt.GLl)
        self.GB = _ib(ctx, vt.GBl)
        self.WB = _ib(ctx, vt.WBl)
        self.GK = ctx.enqueue_create_buffer[DType.int64](max(len(vt.GKl), 1))
        with self.GK.map_to_host() as hb:
            for k in range(len(vt.GKl)):
                hb[k] = vt.GKl[k]
        self.PARV = _xb(ctx, vt.PARl)
        self.FMV = _xb(ctx, vt.FMVl)

        var cmax = self.cmax
        self.CF = ctx.enqueue_create_buffer[GDT](nw * cmax * CONTACT_SIZE)
        self.CS = ctx.enqueue_create_buffer[DType.int32](nw * cmax * g5k.CSS)
        self.CW = ctx.enqueue_create_buffer[GDT](nw * cmax * g5k.CWS)
        self.NCW = ctx.enqueue_create_buffer[DType.int32](nw)
        self.BT = _ib(ctx, t.BTl)
        self.IW = _fb(ctx, t.IWl)
        self.OR = ctx.enqueue_create_buffer[GDT](nw * cmax * g5k.ORC)
        self.OS = ctx.enqueue_create_buffer[GDT](nw * g5k.ORS)
        self.RP = _ib(ctx, t.RPl)
        self.SK = _ib(ctx, t.SKl)
        self.SI = _ib(ctx, t.SIl)

        self.GEO = _fb(ctx, t.geoms)
        self.EXC = ctx.enqueue_create_buffer[GDT](2)
        self.PRS = ctx.enqueue_create_buffer[GDT](64)
        self.EXC.enqueue_fill(F(0))
        self.PRS.enqueue_fill(F(0))
        self.MMT = _fb(ctx, t.mesh_meta)
        self.MVT = _fb(ctx, t.mesh_verts)
        self.MPL = _fb(ctx, t.mesh_polys)
        self.MPV = _fb(ctx, t.mesh_polyvert)
        self.MPM = _fb(ctx, t.mesh_polymap)
        self.MVP = _fb(ctx, t.mesh_vert_polymap)
        self.MVE = _fb(ctx, t.mesh_vert_edgeadr)
        self.MED = _fb(ctx, t.mesh_edges)
        self.HFM = _fb(ctx, t.hfield_meta)
        self.HFD = ctx.enqueue_create_buffer[GDT](max(_hf_len(0), 1))
        self.HFD.enqueue_fill(F(0))
        self.RC = ctx.enqueue_create_buffer[GDT](nw * RCMAX * CONTACT_SIZE)
        self.SM = ctx.enqueue_create_buffer[GDT](nw * METADATA_SIZE)
        self.WSR = ctx.enqueue_create_buffer[GDT](nw * COLL_CCD_LANES * CCD_WS_SIZE)
        rig_check(nw)
        self.RXP = ctx.enqueue_create_buffer[GDT](nw * g5k.NB * 3)
        self.RXQ = ctx.enqueue_create_buffer[GDT](nw * g5k.NB * 4)
        self.RSG = ctx.enqueue_create_buffer[GDT](nw * RSTAGE)
        self.RC.enqueue_fill(F(0))
        self.SM.enqueue_fill(F(0))
        self.WSR.enqueue_fill(F(0))

        self.pf = ctx.enqueue_create_buffer[GDT](nw * nl.pf())
        self.pf.enqueue_fill(F(0))
        var pib = nl.pib()
        self.pi = ctx.enqueue_create_buffer[DType.int32](nw * pib)
        with self.pi.map_to_host() as hb:
            for w in range(nw):
                for k in range(pib):
                    hb[w * pib + k] = t.PIS[k]
        self.Hb = ctx.enqueue_create_buffer[GDT](NBP * t.tcap * nwm.TT)
        self.HTb = ctx.enqueue_create_buffer[DType.int32](NBP * (2 * nl.ntl * nl.ntl + t.tcap))
        self.HTb.enqueue_fill(0)
        self.Vb = ctx.enqueue_create_buffer[GDT](nw * nwm.NVEC * nl.np)
        self.Vb.enqueue_fill(F(0))
        self.Cb = ctx.enqueue_create_buffer[GDT](nw * nl.mc * nwm.CW)
        self.CIb = ctx.enqueue_create_buffer[DType.int32](nw * nl.mc)
        self.SRb = ctx.enqueue_create_buffer[GDT](nw * nwm.NS * 3)
        self.SRIb = ctx.enqueue_create_buffer[DType.int32](nw * nwm.NS)
        self.Ob = ctx.enqueue_create_buffer[DType.int32](nw * nwm.NOUT)
        self.Ob.enqueue_fill(0)
        self.TMb = ctx.enqueue_create_buffer[DType.int64](nw * nwm.NTM if nwm.TIMERS else 1)
        self.TMb.enqueue_fill(0)
        ctx.synchronize()

    # ── the host's handles ─────────────────────────────────────────────

    def load_states(mut self, ctx: DeviceContext[], qpos: List[Float64], qvel: List[Float64], qws: List[Float64]) raises:
        """Every world's state: `qpos` (nq a world), `qvel` and the solve's
        warm start `qws` (`qacc_warmstart`, nv a world each); the flags
        cleared."""
        var nw = self.n_envs
        var nq = self.nq
        var nv = self.nv
        if len(qpos) != nw * nq or len(qvel) != nw * nv or len(qws) != nw * nv:
            raise Error("VolumeChain.load_states: nq, nv and nv values a world")
        with self.SX.map_to_host() as hb:
            for w in range(nw):
                for i in range(nq):
                    hb[w * (nq + nv) + i] = qpos[w * nq + i]
                for i in range(nv):
                    hb[w * (nq + nv) + nq + i] = qvel[w * nv + i]
        with self.ST.map_to_host() as hb:
            for w in range(nw):
                for i in range(nq):
                    hb[w * (nq + nv) + i] = F(qpos[w * nq + i])
                for i in range(nv):
                    hb[w * (nq + nv) + nq + i] = F(qvel[w * nv + i])
        with self.QP.map_to_host() as hb:
            for k in range(nw * nq):
                hb[k] = qpos[k]
        var pfs = self.nl.pf()
        var o = self.nl.o_qws()
        with self.pf.map_to_host() as hb:
            for w in range(nw):
                for i in range(nv):
                    hb[w * pfs + o + i] = F(qws[w * nv + i])
        self.flag.enqueue_fill(0)
        ctx.synchronize()

    def set_ctrl(mut self, ctx: DeviceContext[], ctrl: List[Float64]) raises:
        """Every world's servo targets (NU a world), held until the next call."""
        if len(ctrl) != self.n_envs * g5k.NU:
            raise Error("VolumeChain.set_ctrl: NU values a world")
        with self.CT.map_to_host() as hb:
            for k in range(len(ctrl)):
                hb[k] = ctrl[k]

    def states(mut self, ctx: DeviceContext[]) raises -> List[Float64]:
        """Every world's `qpos` then `qvel` (float64)."""
        var out = List[Float64](length=self.n_envs * (self.nq + self.nv), fill=0.0)
        ctx.synchronize()
        with self.SX.map_to_host() as hb:
            for k in range(len(out)):
                out[k] = hb[k]
        return out^

    def set_params(mut self, ctx: DeviceContext[], params: List[BlockParams]) raises:
        """Each world's block parameters (`volume_params.mojo`), one a world,
        from the next step on."""
        if len(params) != self.n_envs:
            raise Error("VolumeChain.set_params: one BlockParams a world")
        ctx.synchronize()
        with self.PW.map_to_host() as hb:
            for w in range(self.n_envs):
                params[w].check()
                var o = pack_block_params(params[w], self.base[0], self.base[1], self.base[2])
                for k in range(NPW):
                    hb[w * NPW + k] = o[k]

    def flags(mut self, ctx: DeviceContext[]) raises -> List[Int]:
        """Each world's flags since `load_states` (`chain.FL_*`)."""
        var out = List[Int](length=self.n_envs, fill=0)
        ctx.synchronize()
        with self.flag.map_to_host() as hb:
            for w in range(self.n_envs):
                out[w] = Int(hb[w])
        return out^

    def stats(mut self, ctx: DeviceContext[]) raises -> List[Int]:
        """Each world's last step's `chain.NST` counters: volume contacts,
        0, flags, active contacts, scalar rows, Newton iterations, line
        search evaluations, rigid contacts, then the peaks."""
        var out = List[Int](length=self.n_envs * NST, fill=0)
        ctx.synchronize()
        with self.STAT.map_to_host() as hb:
            for k in range(len(out)):
                out[k] = Int(hb[k])
        return out^

    def newton_timers(mut self, ctx: DeviceContext[]) raises -> List[Int]:
        """Built with `-D NOEIRA_TOWEL_NEWTON_TIMERS=1`: Newton's phase
        timers (`newton.NTM` slots: ns, or counts for the factors), summed
        over the worlds since the chain was built; zeros otherwise."""
        var o = List[Int](length=nwm.NTM, fill=0)
        comptime if nwm.TIMERS:
            ctx.synchronize()
            with self.TMb.map_to_host() as hb:
                for w in range(self.n_envs):
                    for k in range(nwm.NTM):
                        o[k] += Int(hb[w * nwm.NTM + k])
        return o^

    # ── the step ───────────────────────────────────────────────────────

    def step(mut self, ctx: DeviceContext[]) raises:
        """One physics step of every world at its ctrl."""
        var nw = self.n_envs
        var nq = self.nq
        var nv = self.nv
        var nn = self.nn
        var nl = self.nl
        self.CNT.enqueue_fill(0)
        self._mark(ctx, -1)
        ctx.enqueue_function[vgk](
            rebind[PX](self.SX.unsafe_ptr()), rebind[PX](self.N0X.unsafe_ptr()), rebind[PI](self.NQA.unsafe_ptr()),
            rebind[PI](self.NDA.unsafe_ptr()), rebind[PX](self.XN.unsafe_ptr()), rebind[PX](self.VN.unsafe_ptr()),
            Int64(nq), Int64(nv), Int64(nn), rebind[PX](self.PW.unsafe_ptr()),
            grid_dim=nw, block_dim=VTPB)
        self._mark(ctx, 0)
        ctx.enqueue_function[vpk[ORDER]](
            rebind[PX](self.N0X.unsafe_ptr()), rebind[P](self.STIFF.unsafe_ptr()), rebind[PX](self.XN.unsafe_ptr()),
            rebind[PX](self.VN.unsafe_ptr()), rebind[P](self.CB.unsafe_ptr()), rebind[P](self.ROT.unsafe_ptr()),
            rebind[P](self.PF.unsafe_ptr()), rebind[P](self.PF.unsafe_ptr().unsafe_offset(3 * nw * nn)),
            rebind[PI](self.NCP.unsafe_ptr()), rebind[PI](self.NCL.unsafe_ptr()),
            Int64(self.cx), Int64(self.cy), Int64(self.cz), self.damping, rebind[PX](self.PW.unsafe_ptr()),
            grid_dim=nw, block_dim=VTPB)
        self._mark(ctx, 1)
        ctx.enqueue_function[g5k.armk](
            rebind[g5k.P](self.MB.unsafe_ptr()), rebind[g5k.PI](self.AI.unsafe_ptr()),
            rebind[g5k.P](self.ST.unsafe_ptr()), rebind[g5k.PX](self.CT.unsafe_ptr()),
            rebind[g5k.P](self.PF.unsafe_ptr()), rebind[g5k.P](self.VM.unsafe_ptr()),
            rebind[g5k.P](self.AWS.unsafe_ptr()), rebind[g5k.PI](self.AWI.unsafe_ptr()),
            rebind[g5k.P](self.OUTA.unsafe_ptr()),
            Int64(nw), Int64(nq), Int64(nv), Int64(nn), F(self.h),
            rebind[g5k.PX](self.SX.unsafe_ptr()), Int64(3 * nn), rebind[g5k.PX](self.PW.unsafe_ptr()),
            rebind[g5k.PI](self.FVS.unsafe_ptr()), Int64(nw * nn),
            grid_dim=nw, block_dim=g5k.TPB)
        self._mark(ctx, 2)
        ctx.enqueue_function[vvk[ORDER]](
            rebind[PI](self.VI.unsafe_ptr()), rebind[PX](self.VB.unsafe_ptr()), rebind[PX](self.XN.unsafe_ptr()),
            rebind[PX](self.XV.unsafe_ptr()), Int64(nn), Int64(self.nvert),
            grid_dim=nw, block_dim=VTPB)
        self._mark(ctx, 3)
        ctx.enqueue_function[vgeomk](
            rebind[P](self.AWS.unsafe_ptr()), rebind[PI](self.GB.unsafe_ptr()), rebind[PX](self.GL.unsafe_ptr()),
            rebind[PX](self.GQ.unsafe_ptr()), Int64(self.nwk),
            grid_dim=nw, block_dim=32)
        self._mark(ctx, 4)
        ctx.enqueue_function[vck[ORDER]](
            rebind[PI](self.VIc.unsafe_ptr()), rebind[PX](self.VFc.unsafe_ptr()), rebind[PX](self.XV.unsafe_ptr()),
            rebind[PX](self.GQ.unsafe_ptr()), rebind[P](self.MV.unsafe_ptr()), rebind[P](self.MEA.unsafe_ptr()),
            rebind[P](self.ME.unsafe_ptr()), rebind[P](self.WS.unsafe_ptr()), rebind[PX](self.CAND.unsafe_ptr()),
            rebind[PX](self.MD.unsafe_ptr()), rebind[PI](self.LS.unsafe_ptr()), rebind[PX](self.OUTV.unsafe_ptr()),
            rebind[PI](self.OIV.unsafe_ptr()), rebind[PI](self.CNT.unsafe_ptr()), Int64(nw), Int64(self.maxc),
            grid_dim=self.nvck, block_dim=VCTPB)
        self._mark(ctx, 5)
        comptime if TOWEL_PROFILE:
            with self.OIV.map_to_host() as hb:
                var b = NVPROF + 1
                for w in range(nw):
                    var o = w * NFLV + FLV_PROF
                    var c = Int(hb[o])
                    self.prof[b] += c % 65536
                    self.prof[b + 1] += c // 65536
                    self.prof[b + 2] += Int(hb[o + 1])
                    self.prof[b + 3] += Int(hb[o + 4])
                    self.prof[b + 4] += Int(hb[o + 2])
                    self.prof[b + 5] += Int(hb[o + 3])
            self._mark(ctx, -1)
        rig_detect(
            ctx, nw,
            rebind[g5k.P](self.AWS.unsafe_ptr()), rebind[g5k.P](self.GEO.unsafe_ptr()),
            rebind[g5k.P](self.MB.unsafe_ptr().unsafe_offset(g5k.M_BODY)), rebind[g5k.P](self.MB.unsafe_ptr().unsafe_offset(g5k.M_META)),
            rebind[g5k.P](self.EXC.unsafe_ptr()), rebind[g5k.P](self.PRS.unsafe_ptr()),
            rebind[g5k.P](self.MMT.unsafe_ptr()), rebind[g5k.P](self.MVT.unsafe_ptr()),
            rebind[g5k.P](self.MPL.unsafe_ptr()), rebind[g5k.P](self.MPV.unsafe_ptr()),
            rebind[g5k.P](self.MPM.unsafe_ptr()), rebind[g5k.P](self.MVP.unsafe_ptr()),
            rebind[g5k.P](self.MVE.unsafe_ptr()), rebind[g5k.P](self.MED.unsafe_ptr()),
            rebind[g5k.P](self.HFM.unsafe_ptr()), rebind[g5k.P](self.HFD.unsafe_ptr()),
            rebind[g5k.P](self.RC.unsafe_ptr()), rebind[g5k.P](self.SM.unsafe_ptr()),
            rebind[g5k.P](self.WSR.unsafe_ptr()), rebind[g5k.P](self.RXP.unsafe_ptr()),
            rebind[g5k.P](self.RXQ.unsafe_ptr()), rebind[g5k.P](self.RSG.unsafe_ptr()),
        )
        self._mark(ctx, 6)
        ctx.enqueue_function[vconk](
            rebind[PX](self.OUTV.unsafe_ptr()), rebind[PI](self.OIV.unsafe_ptr()), rebind[PX](self.PARV.unsafe_ptr()),
            rebind[PI](self.WB.unsafe_ptr()), rebind[PI](self.NBD.unsafe_ptr()), rebind[PL](self.GK.unsafe_ptr()),
            rebind[P](self.RC.unsafe_ptr()), rebind[P](self.SM.unsafe_ptr()),
            rebind[P](self.CF.unsafe_ptr()), rebind[PI](self.CS.unsafe_ptr()), rebind[P](self.CW.unsafe_ptr()),
            rebind[PI](self.NCW.unsafe_ptr()), rebind[PI](self.STAT.unsafe_ptr()),
            Int64(self.cmax), Int64(self.maxc), rebind[PX](self.FMV.unsafe_ptr()), rebind[PX](self.PW.unsafe_ptr()),
            grid_dim=nw, block_dim=TPBG)
        self._mark(ctx, 7)
        ctx.enqueue_function[g5k.rowk](
            rebind[g5k.P](self.MB.unsafe_ptr()), rebind[g5k.P](self.CF.unsafe_ptr()),
            rebind[g5k.PI](self.CS.unsafe_ptr()), rebind[g5k.P](self.CW.unsafe_ptr()),
            rebind[g5k.PI](self.NCW.unsafe_ptr()), rebind[g5k.PI](self.BT.unsafe_ptr()),
            rebind[g5k.P](self.IW.unsafe_ptr()), rebind[g5k.P](self.VM.unsafe_ptr()),
            rebind[g5k.P](self.ST.unsafe_ptr()), rebind[g5k.P](self.AWS.unsafe_ptr()),
            rebind[g5k.P](self.OR.unsafe_ptr()), rebind[g5k.P](self.OS.unsafe_ptr()),
            Int64(nq), Int64(nv), Int64(self.cmax), Int64(self.nbody), rebind[g5k.PX](self.PW.unsafe_ptr()),
            grid_dim=nw, block_dim=g5k.TPB)
        self._mark(ctx, 8)
        ctx.enqueue_function[vmk[ORDER]](
            rebind[P](self.STIFF.unsafe_ptr()), rebind[P](self.ROT.unsafe_ptr()), rebind[PX](self.VN.unsafe_ptr()),
            rebind[P](self.CB2.unsafe_ptr()), rebind[PI](self.PP.unsafe_ptr()), rebind[PI](self.PB.unsafe_ptr()),
            rebind[PI](self.PC.unsafe_ptr()), rebind[PI](self.PLb.unsafe_ptr()), rebind[P](self.MBV.unsafe_ptr()),
            rebind[P](self.SH.unsafe_ptr()), Int64(self.cx), Int64(self.cy), Int64(self.cz), Int64(self.npair),
            self.h, self.damping, F(self.h * self.h + self.h * self.damping), rebind[PX](self.PW.unsafe_ptr()),
            grid_dim=nw, block_dim=VTPB)
        self._mark(ctx, 9)
        ctx.enqueue_function[vmtk](
            rebind[PI](self.RP.unsafe_ptr()), rebind[PI](self.SK.unsafe_ptr()), rebind[PI](self.SI.unsafe_ptr()),
            rebind[P](self.AWS.unsafe_ptr()), rebind[P](self.OUTA.unsafe_ptr()), rebind[P](self.MBV.unsafe_ptr()),
            rebind[P](self.SH.unsafe_ptr()),
            rebind[P](self.pf.unsafe_ptr().unsafe_offset(nl.o_mtv())), rebind[P](self.pf.unsafe_ptr().unsafe_offset(nl.o_fsm())),
            Int64(nv), Int64(nn), Int64(self.npair), Int64(nl.pf()), Int64(nl.pf()),
            grid_dim=nw, block_dim=g5k.TPB)
        self._mark(ctx, 10)
        ctx.enqueue_function[packk](
            rebind[g5k.P](self.OR.unsafe_ptr()), rebind[g5k.P](self.OS.unsafe_ptr()),
            rebind[g5k.PI](self.NCW.unsafe_ptr()), rebind[g5k.P](self.AWS.unsafe_ptr()),
            rebind[g5k.P](self.OUTA.unsafe_ptr()), rebind[g5k.P](self.pf.unsafe_ptr()),
            rebind[g5k.PI](self.pi.unsafe_ptr()), rebind[g5k.PI](self.STAT.unsafe_ptr()),
            Int64(0), Int64(1), Int64(nv),
            F(self.tol), F(self.lstol), Int64(self.niter), Int64(self.lsiter), Int64(self.wsf),
            Int64(self.cmax), Int64(nl.np), Int64(nl.mtcap), Int64(nl.mc),
            grid_dim=nw, block_dim=TPBG)
        self._mark(ctx, 11)
        ctx.enqueue_function[nwm.newton_pool[0]](
            rebind[nwm.P](self.pf.unsafe_ptr()), rebind[nwm.PI](self.pi.unsafe_ptr()), Int64(nw),
            rebind[nwm.P](self.Hb.unsafe_ptr()), rebind[nwm.PI](self.HTb.unsafe_ptr()), Int64(self.tcap),
            rebind[nwm.P](self.Vb.unsafe_ptr()),
            rebind[nwm.P](self.Cb.unsafe_ptr()), rebind[nwm.PI](self.CIb.unsafe_ptr()),
            rebind[nwm.P](self.SRb.unsafe_ptr()), rebind[nwm.PI](self.SRIb.unsafe_ptr()),
            rebind[nwm.PI](self.Ob.unsafe_ptr()), rebind[nwm.PL](self.TMb.unsafe_ptr()),
            rebind[nwm.PI](self.CNT.unsafe_ptr().unsafe_offset(1)), Int64(nw), Int64(nl.np), Int64(nl.mtcap), Int64(nl.mc),
            grid_dim=self.pool_blocks, block_dim=nwm.TPB)
        self._mark(ctx, 12)
        ctx.enqueue_function[integk](
            rebind[g5k.P](self.Vb.unsafe_ptr()), rebind[g5k.P](self.pf.unsafe_ptr()),
            rebind[g5k.PX](self.SX.unsafe_ptr()), rebind[g5k.P](self.ST.unsafe_ptr()),
            rebind[g5k.PX](self.QP.unsafe_ptr()), rebind[g5k.PI](self.flag.unsafe_ptr()),
            rebind[g5k.PI](self.Ob.unsafe_ptr()), rebind[g5k.PI](self.STAT.unsafe_ptr()),
            Int64(nq), Int64(nv), self.h, Int64(0), Int64(1), Int64(nl.np), Int64(nl.mtcap), Int64(nl.mc),
            grid_dim=nw, block_dim=TPBG)
        self._mark(ctx, 13)
        comptime if TOWEL_PROFILE:
            self.prof[NVPROF] += 1

    def _mark(mut self, ctx: DeviceContext[], k: Int) raises:
        """`-D NOEIRA_TOWEL_PROFILE`: the wall time since the last mark into
        stage k's total (k = -1 starts a step); nothing otherwise."""
        comptime if TOWEL_PROFILE:
            ctx.synchronize()
            var now = Int(perf_counter_ns())
            if k >= 0:
                self.prof[k] += now - self.prof_t
            self.prof_t = now

    def profile(self) -> List[Int]:
        """`-D NOEIRA_TOWEL_PROFILE`: ns by stage (`vprof_names`) over the
        steps since the chain was built, then the steps, then vck's counts
        (`vck_prof_names`); zeros otherwise."""
        return self.prof.copy()
