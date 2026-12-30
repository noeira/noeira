"""The glue kernels of the towel scene's physics step on the device.

A physics step is, in order: `shell.g2k`, `arm_rows.armk`, `geomk`,
`flex_contacts.g4k`, `flex_contacts.g4s_pool`, `rigk`, `conk`,
`arm_rows.rowk`, `arm_rows.mtk`, `packk`, `newton.newton_pool`, `integk`.

- `geomk`: the walk geoms' poses from the arm's FK, as `_shell_contacts`
  forms them (`_geom_world_pos`);
- `rigk`: the rigid geoms against each other, by the engine's own
  `_detect_contacts_sap_env` (the routine `detect_contacts_sap` runs per
  env on the CPU), one thread a world, on the arm's FK;
- `conk`: the shell's contacts (against a geom, then against itself) as
  the engine's contact records and sides (`FlexWorld._emit_contact`,
  `_tri_side`), merged with `rigk`'s as `_mujoco_order` merges them;
- `packk`: the rows and the scalar rows into the solve's slots (the
  contacts with `act_dist < 0`), the solver's options, the scale
  `1 / sum(1 / efm_wp)` (`newton_solve`, DISCRETE);
- `integk`: `_finalize_integrate_env` for hinges and slides with the
  integrator's `eulerdamp` off (`mj_discrete` is `mj_advance`), the warm
  start saved, the state kept in float64, and the step's flags ORed into
  the world's.

`STAT` holds, per world, the last physics step's counts and flags (slot 2:
the `FL_*` bits below).
"""

from std.memory import stack_allocation
from max.gpu import thread_idx, block_idx
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier

from noeira.physics3d.constraints.contact_sides import side_code
from noeira.physics3d.kinematics.quat_math import quat_rotate, gpu_quat_rotate, gpu_quat_mul
from noeira.physics3d.constants import GEOM_PLANE
from noeira.physics3d.gpu.constants import (
    CONTACT_SIZE, CONTACT_IDX_BODY_A, CONTACT_IDX_BODY_B, CONTACT_IDX_POS_X, CONTACT_IDX_NX, CONTACT_IDX_DIST,
    CONTACT_IDX_INCLUDEMARGIN, CONTACT_IDX_FRICTION, CONTACT_IDX_FRICTION_SPIN, CONTACT_IDX_FRICTION_ROLL,
    CONTACT_IDX_CONDIM, CONTACT_IDX_SOLREF_0, CONTACT_IDX_SOLREF_1, CONTACT_IDX_SOLIMP_0, MJ_MAXVAL,
)
from noeira.core.tiles import RowMajor, Tile
from noeira.physics3d.fields import Dims
from max.gpu.host import DeviceContext
from noeira.physics3d.collision.broadphase_sap import (
    _detect_contacts_sap_env, _detect_contacts_sap_block_kernel, _hf_len,
)
from noeira.physics3d.collision.ccd_workspace import (
    CCD_WS_SIZE, COLL_CCD_LANES, COLL_TPB, COLL_STAGE_SLOTS, COLL_BLOCK_KERNEL, coll_flat_words,
)
from noeira.physics3d.gpu.constants import (
    METADATA_SIZE, META_IDX_NUM_CONTACTS, MODEL_GEOM_SIZE, MODEL_BODY_SIZE, MODEL_META_SIZE, MODEL_PAIR_SIZE,
    MAX_GPU_MESHES, MODEL_MESH_META_SIZE, MODEL_MESH_POLY_SIZE, MAX_GPU_HFIELDS, MODEL_HFIELD_META_SIZE,
    mesh_max_poly, mesh_max_polyvert, mesh_max_edge,
)
from . import flex_contacts as g4m
from .config import TOWEL_RNG
from . import newton as nwm
from . import arm_rows as g5k
from .params import NPW, PW_FRIC, FM_MAX, FM_GEOM, FM_PAIR, NFMX

comptime GDT = g5k.GDT
comptime F = Scalar[GDT]
comptime P = Pointer[F, MutAnyOrigin]
comptime PX = Pointer[Float64, MutAnyOrigin]
comptime PI = Pointer[Int32, MutAnyOrigin]
comptime PL = Pointer[Int64, MutAnyOrigin]
comptime SHI = Pointer[Int32, MutAnyOrigin, address_space=AddressSpace.shared]
comptime RCMAX = 1024  # the rigid detection's contacts a world (`rigk`, static: its `Dims`)
comptime NST = 16  # per world and step: geom contacts, self, flags, active, scalar rows, iters, ls evals, rigid;
# then the peaks since the buffer was cleared, before any cap: geom contacts, self contacts, self pairs,
# merged rows, active contacts, the solve's pattern in tiles (`P_*`)
comptime P_GEOM = 8
comptime P_SELF = 9
comptime P_PAIRS = 10
comptime P_ROWS = 11
comptime P_ACTIVE = 12
comptime P_TILES = 13
comptime TPBG = 256
comptime NPAR = 13  # mix_contact_params' 12, then includemargin
comptime MINVAL_SCALE = 1e-15  # newton_solve's MJ_MINVAL_SCALE
comptime MINMU = 1e-5  # mjMINMU, `mix_contact_params`' friction floor
# flags
comptime FL_G4_OVER = 1
comptime FL_MESH = 2
comptime FL_GTYPE = 4  # a contact `g4k` does not build: a walk geom's type, or a pinned vertex on a plane
comptime FL_SELF = 8
comptime FL_CMAX = 16
comptime FL_NT = 32
comptime FL_SUP = 64
comptime FL_MC = 128
comptime FL_NS = 256
comptime FL_RIG = 512  # rigid contacts past RCMAX
comptime FL_TILES = nwm.FL_TILES  # the solve's pattern past its tiles (`tcap`)
# the rigid detection's static sizes: the scene's model as the CPU builds it
# (the host checks each); excludes and pairs are 1-row tables the Dims call
# empty. RNG: the geoms up to the last that can collide (`config.TOWEL_RNG`;
# D0's 42: its 43rd is the `target` marker, contype 0 and conaffinity 0)
comptime RNG = TOWEL_RNG
comptime RNMV = 20000  # dims_from_flat's nmesh_verts budget
comptime RD = Dims[
    nq=g5k.NA, nv=g5k.NA, nbody=g5k.NB, njoint=g5k.NJ, max_contacts=RCMAX, ngeom=RNG, nexclude=0,
    nmesh_verts=RNMV, npair=0, nhfield_data=0,
]()
comptime SELF_KEY: Int = 1 << 62  # flex/world.mojo's _SELF_CONTACT_KEY
# the block kernel's static batch (`rig_detect`): a bound on the worlds, not
# their count (its tiles' row counts; the host checks nw against it)
comptime RBATCH = 8192
comptime RSTAGE = COLL_STAGE_SLOTS * CONTACT_SIZE  # its staging row a world


@always_inline
def _t[*dims: Int](p: P) -> Tile[GDT, *dims]:
    return Tile[GDT, *dims](ptr=p, layout=RowMajor[*dims]())


def rigk[ONLY_FLAGGED: Bool = False](
    AWS: P, GEO: P, BOD: P, MET: P, EXC: P, PRS: P, MMT: P, MVT: P, MPL: P, MPV: P, MPM: P, MVP: P, MVE: P,
    MED: P, HFM: P, HFD: P, RC: P, SM: P, WS: P,
):
    """World w's rigid contacts: the CPU's routine on the arm's 8 bodies
    (`xpos`, `xquat` of `armk`'s FK) and D0's geoms, into RC (CPU records,
    MuJoCo's order) and SM's contact count, one thread a world. With
    `ONLY_FLAGGED`, only the worlds the block kernel sent back (`ncon` -1,
    `rig_detect`), as physics3d's serial fallback; on lane 0's CCD row,
    the row the block kernel keeps the hill climb's warm slots on."""
    var w = block_idx.x
    if thread_idx.x != 0:
        return
    comptime if ONLY_FLAGGED:
        if SM[unsafe_offset=w * METADATA_SIZE + META_IDX_NUM_CONTACTS] >= F(0):
            return
    var ab = AWS.unsafe_offset(w * g5k.AW)
    _detect_contacts_sap_env[GDT, 1, HFIELD_ENABLED=False](
        0, RD,
        _t[1, g5k.NB * 3](ab.unsafe_offset(g5k.A_XPOS)),
        _t[1, g5k.NB * 4](ab.unsafe_offset(g5k.A_XQUAT)),
        _t[RNG, MODEL_GEOM_SIZE](GEO),
        _t[g5k.NB, MODEL_BODY_SIZE](BOD),
        _t[MODEL_META_SIZE](MET),
        _t[1, 2](EXC),
        _t[1, MODEL_PAIR_SIZE](PRS),
        _t[MAX_GPU_MESHES, MODEL_MESH_META_SIZE](MMT),
        _t[RNMV, 3](MVT),
        _t[mesh_max_poly(RNMV), MODEL_MESH_POLY_SIZE](MPL),
        _t[mesh_max_polyvert(RNMV)](MPV),
        _t[mesh_max_polyvert(RNMV)](MPM),
        _t[RNMV, 2](MVP),
        _t[RNMV](MVE),
        _t[mesh_max_edge(RNMV)](MED),
        _t[MAX_GPU_HFIELDS * MODEL_HFIELD_META_SIZE](HFM),
        _t[_hf_len(0)](HFD),
        _t[1, RCMAX * CONTACT_SIZE](RC.unsafe_offset(w * RCMAX * CONTACT_SIZE)),
        _t[1, METADATA_SIZE](SM.unsafe_offset(w * METADATA_SIZE)),
        _t[COLL_CCD_LANES, CCD_WS_SIZE](WS.unsafe_offset(w * COLL_CCD_LANES * CCD_WS_SIZE)),
    )


def rposk(AWS: P, XP: P, XQ: P):
    """World w's body poses from `armk`'s FK into the block kernel's rows:
    XP `[w, NB * 3]`, XQ `[w, NB * 4]`."""
    var w = block_idx.x
    var t = thread_idx.x
    var ab = w * g5k.AW
    var i = t
    while i < g5k.NB * 3:
        XP[unsafe_offset=w * g5k.NB * 3 + i] = AWS[unsafe_offset=ab + g5k.A_XPOS + i]
        i += COLL_TPB
    i = t
    while i < g5k.NB * 4:
        XQ[unsafe_offset=w * g5k.NB * 4 + i] = AWS[unsafe_offset=ab + g5k.A_XQUAT + i]
        i += COLL_TPB


def rig_check(nw: Int) raises:
    """The block kernel's bounds: `RBATCH` worlds, and its CCD rows'
    offsets within 31 bits."""
    if nw > RBATCH:
        raise Error("towel gpu: more worlds than the rigid detection's RBATCH (" + String(RBATCH) + ")")
    if nw * COLL_CCD_LANES * CCD_WS_SIZE >= (1 << 31):
        raise Error("towel gpu: the rigid detection's CCD rows past 31 bits at " + String(nw) + " worlds")


def rig_detect(
    ctx: DeviceContext[], nw: Int, AWS: P, GEO: P, BOD: P, MET: P, EXC: P, PRS: P, MMT: P, MVT: P, MPL: P,
    MPV: P, MPM: P, MVP: P, MVE: P, MED: P, HFM: P, HFD: P, RC: P, SM: P, WS: P, XP: P, XQ: P, STG: P,
) raises:
    """Every world's rigid contacts, as physics3d's `detect_contacts_sap`
    runs them on NVIDIA: the block kernel (`_detect_contacts_sap_block_kernel`,
    one block of `COLL_TPB` threads a world over the candidate pairs, the
    serial routine's records bit for bit), then `rigk` on the worlds it sent
    back. XP, XQ: `rposk`'s rows; STG: `RSTAGE` a world; WS: `COLL_CCD_LANES`
    CCD rows a world. Its tables are rigk's (no exclude, pair or height
    field: the empty tables are never read)."""
    comptime assert COLL_BLOCK_KERNEL, "rig_detect: physics3d's block kernel is off"
    ctx.enqueue_function[rposk](AWS, XP, XQ, grid_dim=nw, block_dim=COLL_TPB)
    ctx.enqueue_function[
        _detect_contacts_sap_block_kernel[
            GDT, g5k.NA, g5k.NA, g5k.NB, g5k.NJ, RCMAX, RNG, 0, RNMV, RBATCH, 0, _hf_len(0),
        ]
    ](
        _t[RBATCH, g5k.NB * 3](XP),
        _t[RBATCH, g5k.NB * 4](XQ),
        _t[RNG, MODEL_GEOM_SIZE](GEO),
        _t[g5k.NB, MODEL_BODY_SIZE](BOD),
        _t[MODEL_META_SIZE](MET),
        _t[0, 2](EXC),
        _t[0, MODEL_PAIR_SIZE](PRS),
        _t[MAX_GPU_MESHES, MODEL_MESH_META_SIZE](MMT),
        _t[RNMV, 3](MVT),
        _t[mesh_max_poly(RNMV), MODEL_MESH_POLY_SIZE](MPL),
        _t[mesh_max_polyvert(RNMV)](MPV),
        _t[mesh_max_polyvert(RNMV)](MPM),
        _t[RNMV, 2](MVP),
        _t[RNMV](MVE),
        _t[mesh_max_edge(RNMV)](MED),
        _t[MAX_GPU_HFIELDS * MODEL_HFIELD_META_SIZE](HFM),
        _t[RBATCH * _hf_len(0)](HFD),
        _t[RBATCH, RCMAX * CONTACT_SIZE](RC),
        _t[RBATCH, METADATA_SIZE](SM),
        _t[RBATCH * COLL_CCD_LANES, CCD_WS_SIZE](WS),
        _t[RBATCH, RSTAGE](STG),
        _t[coll_flat_words(RBATCH)](HFD),
        grid_dim=nw, block_dim=COLL_TPB)
    ctx.enqueue_function[rigk[True]](
        AWS, GEO, BOD, MET, EXC, PRS, MMT, MVT, MPL, MPV, MPM, MVP, MVE, MED, HFM, HFD, RC, SM, WS,
        grid_dim=nw, block_dim=1)


@always_inline
def _sig(a: Int, b: Int) -> Int:
    """`bodyflex_signature`, the world spelled -1 or 0."""
    var x = a if a > 0 else 0
    var y = b if b > 0 else 0
    var lo = x if x < y else y
    var hi = y if x < y else x
    return (lo << 16) + hi


def geomk(AWS: P, GB: PI, GL: PX, GP: PX, nwk_: Int64):
    """Walk geom `gi`'s pose (pos 3, mat 9 row-major), world w."""
    var w = block_idx.x
    var gi = thread_idx.x
    var nwk = Int(nwk_)
    if gi >= nwk:
        return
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
    var o = (w * nwk + gi) * g4m.NP
    for r in range(3):
        GP[unsafe_offset=o + r] = Float64(pos[r])
    for c in range(3):
        var ax = quat_rotate[GDT](
            qx, qy, qz, qw, F(1) if c == 0 else F(0), F(1) if c == 1 else F(0), F(1) if c == 2 else F(0),
        )
        GP[unsafe_offset=o + 3 + c] = Float64(ax[0])
        GP[unsafe_offset=o + 6 + c] = Float64(ax[1])
        GP[unsafe_offset=o + 9 + c] = Float64(ax[2])


def conk(
    OUT4: PX, OI: PI, SOUT: PX, SOI: PI, GTY: PI, VBD: PI, ELM: PI, PAR: PX,
    CF: P, CS: PI, CW: P, NCW: PI, STAT: PI, k_: Int64, K_: Int64, nwk_: Int64, RC: P, SM: P, GK: PL,
    cmax_: Int64, maxc_: Int64, maxs_: Int64, PW: PX, FMX: PX, ESH: PI, VSH: PI, nsh_: Int64,
):
    """The shell's contacts and the rigid ones merged into the rows' slots
    (`cmax` a world); `maxc` and `maxs` are g4k's and g4s's caps. A shell
    contact's entry in PAR and FMX is its (walk geom, shell), or its two
    triangles' (shell, shell) past the `nwk * nsh` geom entries (ESH, VSH:
    a triangle's, a vertex's shell). Its slide friction is mixed by the
    entry's mode in FMX (`params.FM_*`) with world w's factor
    (`params.PW_FRIC`); the rest of PAR is the scene's."""
    var w = block_idx.x
    var tid = thread_idx.x
    var nwk = Int(nwk_)
    var nsh = Int(nsh_)
    var cmax = Int(cmax_)
    var maxc = Int(maxc_)
    var maxs = Int(maxs_)
    var fo = w * g4m.NFLAG
    var ncg = Int(OI[unsafe_offset=fo])
    var nself = Int(SOI[unsafe_offset=fo])
    # what `maxc` and `maxs` hold: the contacts before the merging
    var raw_g = Int(OI[unsafe_offset=fo + 4])
    var raw_s = Int(SOI[unsafe_offset=fo + 4])
    var raw_r = ncg + nself
    var raw_p = Int(SOI[unsafe_offset=fo + 2])
    var flags = 0
    if OI[unsafe_offset=fo + 1] != 0:
        flags |= FL_G4_OVER
        ncg = min(ncg, maxc)
    if OI[unsafe_offset=fo + 2] != 0:
        flags |= FL_MESH
    if OI[unsafe_offset=fo + 3] != 0:
        flags |= FL_GTYPE
    # g4s: [0] self-contacts, [1] pairs past maxp, [2] the pair count, [3] self-contacts past maxs, [4] self-contacts before the merging
    if SOI[unsafe_offset=fo + 1] != 0 or SOI[unsafe_offset=fo + 3] != 0:
        flags |= FL_SELF
        nself = min(nself, maxs)
    var nrig = Int(SM[unsafe_offset=w * METADATA_SIZE + META_IDX_NUM_CONTACTS])
    if nrig < 0 or nrig > RCMAX:
        flags |= FL_RIG
        nrig = max(0, min(nrig, RCMAX))
    var nf = ncg + nself
    var nc = nrig + nf
    raw_r += nrig
    if nc > cmax:
        flags |= FL_CMAX
        nc = cmax
    if tid == 0:
        NCW[unsafe_offset=w] = Int32(nc)
        var sb = (w * Int(K_) + Int(k_)) * NST
        STAT[unsafe_offset=sb] = Int32(ncg)
        STAT[unsafe_offset=sb + 1] = Int32(nself)
        STAT[unsafe_offset=sb + 2] = Int32(flags)
        STAT[unsafe_offset=sb + 7] = Int32(nrig)
        STAT[unsafe_offset=sb + P_GEOM] = max(STAT[unsafe_offset=sb + P_GEOM], Int32(raw_g))
        STAT[unsafe_offset=sb + P_SELF] = max(STAT[unsafe_offset=sb + P_SELF], Int32(raw_s))
        STAT[unsafe_offset=sb + P_PAIRS] = max(STAT[unsafe_offset=sb + P_PAIRS], Int32(raw_p))
        STAT[unsafe_offset=sb + P_ROWS] = max(STAT[unsafe_offset=sb + P_ROWS], Int32(raw_r))
    # `_mujoco_order`: both runs are sorted by signature; a rigid contact
    # goes before a flex one of a key no smaller (they never tie)
    var rb = w * RCMAX * CONTACT_SIZE
    var q = tid
    while q < nrig + nf:
        if q < nrig:
            var ro = rb + q * CONTACT_SIZE
            var rk = _sig(Int(RC[unsafe_offset=ro + CONTACT_IDX_BODY_A]), Int(RC[unsafe_offset=ro + CONTACT_IDX_BODY_B]))
            var before = 0
            for f in range(nf):
                var kf = Int(GK[unsafe_offset=Int(OUT4[unsafe_offset=(w * maxc + f) * g4m.REC])]) if f < ncg else SELF_KEY
                if kf < rk:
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
        var kc = Int(GK[unsafe_offset=Int(OUT4[unsafe_offset=(w * maxc + c) * g4m.REC])]) if c < ncg else SELF_KEY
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
        for q in range(CONTACT_SIZE):
            CF[unsafe_offset=o + q] = F(0)
        for q in range(g5k.CSS):
            CS[unsafe_offset=so + q] = 0
        for q in range(g5k.CWS):
            CW[unsafe_offset=wo + q] = F(0)
        var pe: Int
        var b: Int
        var src: PX
        if c < ncg:
            src = OUT4
            b = (w * maxc + c) * g4m.REC
            var gi = Int(OUT4[unsafe_offset=b])
            var el = Int(OUT4[unsafe_offset=b + 1])
            var plane = Int(GTY[unsafe_offset=2 * gi]) == GEOM_PLANE
            pe = gi * nsh + Int(VSH[unsafe_offset=el] if plane else ESH[unsafe_offset=el])
            if plane:
                CS[unsafe_offset=so] = 1
                CS[unsafe_offset=so + 2] = VBD[unsafe_offset=el]
                CW[unsafe_offset=wo] = F(1)
            else:
                CS[unsafe_offset=so] = 3
                for i in range(3):
                    CS[unsafe_offset=so + 2 + i] = VBD[unsafe_offset=Int(ELM[unsafe_offset=3 * el + i])]
                    CW[unsafe_offset=wo + i] = F(OUT4[unsafe_offset=b + 9 + i])
            var gb = Int(GTY[unsafe_offset=2 * gi + 1])
            CF[unsafe_offset=o + CONTACT_IDX_BODY_B] = F(gb if gb > 0 else -1)
            CF[unsafe_offset=o + CONTACT_IDX_INCLUDEMARGIN] = F(PAR[unsafe_offset=NPAR * pe + 12])
        else:
            src = SOUT
            b = (w * maxs + (c - ncg)) * g4m.REC2
            var e1 = Int(SOUT[unsafe_offset=b])
            var e2 = Int(SOUT[unsafe_offset=b + 1])
            pe = nwk * nsh + Int(ESH[unsafe_offset=e1]) * nsh + Int(ESH[unsafe_offset=e2])
            CS[unsafe_offset=so] = 3
            CS[unsafe_offset=so + 1] = 3
            for i in range(3):
                # side A: element 2, side B: element 1
                CS[unsafe_offset=so + 2 + i] = VBD[unsafe_offset=Int(ELM[unsafe_offset=3 * e2 + i])]
                CW[unsafe_offset=wo + i] = F(SOUT[unsafe_offset=b + 9 + i])
                CS[unsafe_offset=so + 2 + g5k.SIDE + i] = VBD[unsafe_offset=Int(ELM[unsafe_offset=3 * e1 + i])]
                CW[unsafe_offset=wo + g5k.SIDE + i] = F(SOUT[unsafe_offset=b + 12 + i])
            CF[unsafe_offset=o + CONTACT_IDX_BODY_B] = F(side_code(1))
        CF[unsafe_offset=o + CONTACT_IDX_BODY_A] = F(side_code(0))
        CF[unsafe_offset=o + CONTACT_IDX_DIST] = F(src[unsafe_offset=b + 2])
        for r in range(3):
            CF[unsafe_offset=o + CONTACT_IDX_POS_X + r] = F(src[unsafe_offset=b + 3 + r])
            CF[unsafe_offset=o + CONTACT_IDX_NX + r] = F(src[unsafe_offset=b + 6 + r])
        var pp = NPAR * pe
        CF[unsafe_offset=o + CONTACT_IDX_CONDIM] = F(PAR[unsafe_offset=pp])
        var fr = PAR[unsafe_offset=pp + 1]
        var fmode = Int(FMX[unsafe_offset=NFMX * pe])
        if fmode != FM_GEOM:
            var ff = PW[unsafe_offset=w * NPW + PW_FRIC]
            var fw = FMX[unsafe_offset=NFMX * pe + 2] * ff
            var fa = FMX[unsafe_offset=NFMX * pe + 1]
            if fmode == FM_PAIR:
                fa = fa * ff
            if fmode == FM_MAX or fmode == FM_PAIR:
                fr = fa if fa > fw else fw
            else:
                fr = fw
            if fr < MINMU:
                fr = MINMU
        CF[unsafe_offset=o + CONTACT_IDX_FRICTION] = F(fr)
        CF[unsafe_offset=o + CONTACT_IDX_FRICTION_SPIN] = F(PAR[unsafe_offset=pp + 2])
        CF[unsafe_offset=o + CONTACT_IDX_FRICTION_ROLL] = F(PAR[unsafe_offset=pp + 3])
        CF[unsafe_offset=o + CONTACT_IDX_SOLREF_0] = F(PAR[unsafe_offset=pp + 4])
        CF[unsafe_offset=o + CONTACT_IDX_SOLREF_1] = F(PAR[unsafe_offset=pp + 5])
        for i in range(5):
            CF[unsafe_offset=o + CONTACT_IDX_SOLIMP_0 + i] = F(PAR[unsafe_offset=pp + 6 + i])
        q += TPBG


def packk(
    OR: P, OS: P, NCW: PI, AWS: P, OUTA: P, pf: P, pi: PI, STAT: PI,
    k_: Int64, K_: Int64, nv_: Int64, tol: F, lstol: F, niter_: Int64, lsiter_: Int64, ws_: Int64,
    cmax_: Int64, np_: Int64, mtcap_: Int64, mc_: Int64,
):
    var w = block_idx.x
    var tid = thread_idx.x
    var nv = Int(nv_)
    var cmax = Int(cmax_)
    var l = nwm.nl_of(np_, mtcap_, mc_)
    var fo = w * l.pf()
    var io = w * l.pib()
    var nc = Int(NCW[unsafe_offset=w])
    var part = rebind[SHI](stack_allocation[TPBG + 1, Int32, address_space=AddressSpace.shared]())
    var fls = rebind[SHI](stack_allocation[TPBG, Int32, address_space=AddressSpace.shared]())
    var chunk = (nc + TPBG - 1) // TPBG
    var lo = min(nc, tid * chunk)
    var hi = min(nc, lo + chunk)
    var cnt = 0
    for c in range(lo, hi):
        if OR[unsafe_offset=(w * cmax + c) * g5k.ORC] < F(0):
            cnt += 1
    part[unsafe_offset=tid] = Int32(cnt)
    barrier()
    if tid == 0:
        var acc: Int32 = 0
        for t in range(TPBG):
            var x = part[unsafe_offset=t]
            part[unsafe_offset=t] = acc
            acc += x
        part[unsafe_offset=TPBG] = acc
    barrier()
    var j = Int(part[unsafe_offset=tid])
    var fl = 0
    for c in range(lo, hi):
        var orr = (w * cmax + c) * g5k.ORC
        if not (OR[unsafe_offset=orr] < F(0)):
            continue
        if j < l.mc:
            if Int(OR[unsafe_offset=orr + 4]) != 2:
                fl |= FL_NT
            var nraw = Int(OR[unsafe_offset=orr + 11])
            var cp = fo + l.o_cp() + j * 10
            pf[unsafe_offset=cp] = OR[unsafe_offset=orr + 1]
            pf[unsafe_offset=cp + 1] = OR[unsafe_offset=orr + 2]
            pf[unsafe_offset=cp + 2] = OR[unsafe_offset=orr + 3]
            pf[unsafe_offset=cp + 3] = OR[unsafe_offset=orr + 5]
            pf[unsafe_offset=cp + 4] = OR[unsafe_offset=orr + 6]
            pf[unsafe_offset=cp + 5] = OR[unsafe_offset=orr + 7]
            pf[unsafe_offset=cp + 6] = OR[unsafe_offset=orr + 8]
            pf[unsafe_offset=cp + 7] = OR[unsafe_offset=orr + 9]
            pf[unsafe_offset=cp + 8] = OR[unsafe_offset=orr + 10]
            pf[unsafe_offset=cp + 9] = F(0)
            # the support is the dofs where a row is not zero (the CPU's
            # `cn_ix`, newton_solve.mojo): a vertex of weight 0 drops out
            var nsup = 0
            for a in range(nraw):
                var jn = OR[unsafe_offset=orr + 12 + g5k.NSUP + a]
                var j0 = OR[unsafe_offset=orr + 12 + 2 * g5k.NSUP + a]
                var j1 = OR[unsafe_offset=orr + 12 + 3 * g5k.NSUP + a]
                if jn == F(0) and j0 == F(0) and j1 == F(0):
                    continue
                if nsup == nwm.SUP:
                    fl |= FL_SUP
                    break
                pi[unsafe_offset=io + l.i_sup() + j * nwm.SUP + nsup] = Int32(Int(OR[unsafe_offset=orr + 12 + a]))
                pf[unsafe_offset=fo + l.o_jn() + j * nwm.SUP + nsup] = jn
                pf[unsafe_offset=fo + l.o_jt0() + j * nwm.SUP + nsup] = j0
                pf[unsafe_offset=fo + l.o_jt1() + j * nwm.SUP + nsup] = j1
                nsup += 1
            pi[unsafe_offset=io + l.i_nsup() + j] = Int32(nsup)
            for a in range(nsup, nwm.SUP):
                pi[unsafe_offset=io + l.i_sup() + j * nwm.SUP + a] = 0
                pf[unsafe_offset=fo + l.o_jn() + j * nwm.SUP + a] = F(0)
                pf[unsafe_offset=fo + l.o_jt0() + j * nwm.SUP + a] = F(0)
                pf[unsafe_offset=fo + l.o_jt1() + j * nwm.SUP + a] = F(0)
        else:
            fl |= FL_MC
        j += 1
    fls[unsafe_offset=tid] = Int32(fl)
    barrier()
    if tid == 0:
        var flags = 0
        for t in range(TPBG):
            flags |= Int(fls[unsafe_offset=t])
        var nact = min(Int(part[unsafe_offset=TPBG]), l.mc)
        var os_ = w * g5k.ORS
        var ns = Int(OS[unsafe_offset=os_])
        if ns > nwm.NS:
            flags |= FL_NS
            ns = nwm.NS
        for r in range(ns):
            var b = os_ + 1 + 7 * r
            for q in range(5):
                pf[unsafe_offset=fo + l.o_sr() + 5 * r + q] = OS[unsafe_offset=b + 2 + q]
            pi[unsafe_offset=io + l.i_sdof() + r] = Int32(Int(OS[unsafe_offset=b]))
            pi[unsafe_offset=io + l.i_skind() + r] = Int32(Int(OS[unsafe_offset=b + 1]))
        # `1 / sum(1 / efm_wp)`, d->M's trace (newton_solve, DISCRETE)
        var sde = F(0)
        var aw = w * g5k.AW
        var ob = w * (g5k.AW + 4 * nv)
        for i in range(nv):
            var wp = AWS[unsafe_offset=aw + g5k.A_WP + i] if i < g5k.NA else OUTA[unsafe_offset=ob + g5k.AW + 3 * nv + i]
            sde += F(1) / wp
        if sde < F(MINVAL_SCALE):
            sde = F(MINVAL_SCALE)
        pf[unsafe_offset=fo + l.o_sc()] = F(1) / sde
        pf[unsafe_offset=fo + l.o_sc() + 1] = tol
        pf[unsafe_offset=fo + l.o_sc() + 2] = lstol
        pi[unsafe_offset=io] = Int32(nv)
        pi[unsafe_offset=io + 1] = Int32(nact)
        pi[unsafe_offset=io + 2] = Int32(ns)
        pi[unsafe_offset=io + 3] = Int32(Int(niter_))
        pi[unsafe_offset=io + 4] = Int32(Int(lsiter_))
        pi[unsafe_offset=io + 5] = Int32(Int(ws_))
        pi[unsafe_offset=io + 6] = 0
        pi[unsafe_offset=io + 7] = 0
        var sb = (w * Int(K_) + Int(k_)) * NST
        STAT[unsafe_offset=sb + 2] = STAT[unsafe_offset=sb + 2] | Int32(flags)
        STAT[unsafe_offset=sb + 3] = Int32(nact)
        STAT[unsafe_offset=sb + P_ACTIVE] = max(STAT[unsafe_offset=sb + P_ACTIVE], part[unsafe_offset=TPBG])
        STAT[unsafe_offset=sb + 4] = Int32(ns)


def integk(
    V: P, pf: P, SX: PX, ST: P, QP: PX, FLAG: PI, outi: PI, STAT: PI,
    nq_: Int64, nv_: Int64, h: Float64, k_: Int64, K_: Int64, np_: Int64, mtcap_: Int64, mc_: Int64,
):
    """`_finalize_integrate_env` (hinges and slides, `qpos` and `dof` at the
    same index, checked on the host), the warm start saved."""
    var w = block_idx.x
    var tid = thread_idx.x
    var nq = Int(nq_)
    var nv = Int(nv_)
    var K = Int(K_)
    var k = Int(k_)
    var l = nwm.nl_of(np_, mtcap_, mc_)
    var sw = w * (nq + nv)
    var i = tid
    while i < nv:
        var qa = V[unsafe_offset=w * nwm.NVEC * l.np + l.v_q() + i]
        pf[unsafe_offset=w * l.pf() + l.o_qws() + i] = qa
        var qv = SX[unsafe_offset=sw + nq + i] + Float64(qa) * h
        if qv != qv:
            qv = 0.0
        elif qv > MJ_MAXVAL:
            qv = MJ_MAXVAL
        elif qv < -MJ_MAXVAL:
            qv = -MJ_MAXVAL
        SX[unsafe_offset=sw + nq + i] = qv
        ST[unsafe_offset=sw + nq + i] = F(qv)
        var qp = SX[unsafe_offset=sw + i] + qv * h
        SX[unsafe_offset=sw + i] = qp
        ST[unsafe_offset=sw + i] = F(qp)
        QP[unsafe_offset=w * nq + i] = qp
        i += TPBG
    if tid == 0:
        var sb = (w * K + k) * NST
        STAT[unsafe_offset=sb + 5] = outi[unsafe_offset=nwm.NOUT * w]
        STAT[unsafe_offset=sb + 6] = outi[unsafe_offset=nwm.NOUT * w + 1]
        STAT[unsafe_offset=sb + 2] = STAT[unsafe_offset=sb + 2] | outi[unsafe_offset=nwm.NOUT * w + 2]
        STAT[unsafe_offset=sb + P_TILES] = max(STAT[unsafe_offset=sb + P_TILES], outi[unsafe_offset=nwm.NOUT * w + 3])
        FLAG[unsafe_offset=w] = FLAG[unsafe_offset=w] | STAT[unsafe_offset=sb + 2]
