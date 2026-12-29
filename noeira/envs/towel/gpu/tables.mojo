"""The host-side tables of the towel's device chain, built once from the CPU
env's own model (`So101TowelEnv`: the same scene, parser and flex world the
CPU steps), and the checks that the scene is one the chain's static sizes
cover.

The chain takes the SO-101 and one 2D flex: six position servos on the
first six hinges (bodies 0-7), every towel vertex a free body of three
slides on the world (no pinned vertex), one shell whose self-collision is
the sweep-and-prune path, condim-3 contacts, and the rigid detection's
static sizes (`chain.RNG` geoms, `chain.RNMV` mesh vertices, no pair,
exclude or height field). `build_towel_tables` raises on anything else.

SEVERAL SHELLS (G6e3b) run as one shell of several pieces
(`_merged_shell`): their vertices, triangles, edges and pairs one after
another, each triangle's shell in `H_ESH` (and `ESHl`), each vertex's in
`VSHl`. They share what the chain holds once (`_same_chain`: the
collision bitmasks, condim, self-collision, midphase, timestep, which
elastic terms they have; margin and gap 0). Each has its own material
(`SHMl`, `params.NSHM` a shell: damping, slide friction, radius, centre;
its elastic tables and vertex masses are its own already), and the
contact parameters are mixed per (walk geom, shell) and per (shell,
shell) pair (`PARl`, `FMXl`), as the CPU mixes them
(`FlexWorld._shell_pair_contacts`: `mj_contactParam(-1, -1, f1, f2)`). The
self kernel's sweep then finds both every shell's self pairs and the
pairs of two shells (`FlexWorld._shell_pair_contacts`): with margin and
gap 0 the CPU tests both alike (the boxes with the radius, no vertex body
shared, the convex routine at margin 0, the two materials mixed),
and `g4s` keeps a pair of one shell if self-collision is on, of two if
their bitmasks meet (`H_PAIR`), the lower shell's triangle first. The
task reads the first shell (`ntask` vertices). Their contacts come in
another order than the CPU's (by shell there), which the solve does not
see beyond roundoff.

The towel's size is the scene's: the body count, the solve's sizes and
the contact caps come from it (`towel_caps`). The caps are D0's at 15x15
and grow with the vertices; a world past one raises a flag (`chain.FL_*`).
"""

from noeira.envs.towel.so101_towel_env import TowelEnv
from noeira.envs.towel.towel_tasks import TowelTask
from noeira.physics3d.fields import DynDims, Model
from noeira.physics3d.fields.spec_fields import SpecFields
from noeira.physics3d.flex.world import bodyflex_signature, ShellBody
from noeira.physics3d.flex.shell import FlexShell
from noeira.physics3d.collision.contact_detection import mix_contact_params
from noeira.physics3d.parser.flat_model import servo_metric_gains
from noeira.physics3d.constants import GEOM_PLANE, GEOM_SPHERE, GEOM_CAPSULE, GEOM_BOX, GEOM_MESH
from noeira.physics3d.joint_types import JNT_HINGE, JNT_SLIDE
from noeira.physics3d.gpu.constants import (
    MODEL_GEOM_SIZE, GEOM_IDX_TYPE, GEOM_IDX_BODY, GEOM_IDX_POS_X, GEOM_IDX_POS_Y, GEOM_IDX_POS_Z,
    GEOM_IDX_QUAT_X, GEOM_IDX_QUAT_Y, GEOM_IDX_QUAT_Z, GEOM_IDX_QUAT_W, GEOM_IDX_RADIUS, GEOM_IDX_HALF_LENGTH,
    GEOM_IDX_HALF_X, GEOM_IDX_HALF_Y, GEOM_IDX_HALF_Z, GEOM_IDX_RBOUND, GEOM_IDX_CONTYPE, GEOM_IDX_CONAFFINITY,
    GEOM_IDX_MARGIN, GEOM_IDX_GAP, GEOM_IDX_PRIORITY, GEOM_IDX_CONDIM, GEOM_IDX_FRICTION, GEOM_IDX_FRICTION_SPIN,
    GEOM_IDX_FRICTION_ROLL, GEOM_IDX_SOLREF_0, GEOM_IDX_SOLIMP_0,
    MODEL_META_IDX_CCD_TOLERANCE, MODEL_META_IDX_CCD_ITERATIONS, MJ_CCD_TOLERANCE, MJ_CCD_ITERATIONS,
    MODEL_BODY_SIZE, MODEL_JOINT_SIZE, MODEL_META_SIZE, MODEL_ACTUATOR_SIZE, BODY_IDX_MASS, BODY_IDX_PARENT,
    BODY_IDX_ROOTID, JOINT_IDX_TYPE, JOINT_IDX_DOF_ADR, JOINT_IDX_QPOS_ADR,
    ACT_IDX_KIND, ACT_IDX_GEAR, ACT_IDX_CTRL_MIN, ACT_IDX_CTRL_MAX, ACT_IDX_CTRL_LIMITED, ACT_IDX_FORCE_MIN,
    ACT_IDX_FORCE_MAX, ACT_IDX_FORCE_LIMITED, ACT_IDX_KP, ACT_IDX_KV, ACT_IDX_TRN_N, ACT_IDX_TRN_QADR_0,
    ACT_IDX_TRN_DADR_0, ACT_IDX_TRN_COEF_0, ACT_IDX_BIAS0, ACT_IDX_BIAS1, ACT_IDX_ACT_ADR,
    MODEL_META_IDX_SOLVER_ITERATIONS, MODEL_META_IDX_SOLVER_TOLERANCE, MODEL_META_IDX_LS_ITERATIONS,
    MODEL_META_IDX_LS_TOLERANCE, MODEL_META_IDX_WARMSTART_DISABLED, MODEL_META_IDX_SPECULATIVE,
)
from . import shell as g2m
from . import flex_contacts as g4m
from . import newton as nwm
from . import arm_rows as g5k
from .params import FM_MAX, FM_GEOM, FM_SHELL, FM_PAIR, NSHM, SH_CX
from .config import TOWEL_RNG, TOWEL_ORDER
from .chain import RNG, RNMV


@fieldwise_init
struct TowelCaps(TrivialRegisterPassable):
    """A world's capacities, from the shell's vertices `n` and triangles
    `nt`: the shell's contacts against geoms (`maxc`, g4k) and against
    itself (`maxs`), the candidate self pairs (`maxp`), the merged contact
    rows (`cmax`) and the solve's active contacts (`mc`, as many as the
    rows: every row can be active). `maxc` and `maxs` hold the contacts
    BEFORE the triangles' shared ones are merged. D0's (n 225, nt 392) are
    1024, 2048, 6272, 1024 and 1024."""

    var maxc: Int
    var maxs: Int
    var maxp: Int
    var cmax: Int
    var mc: Int


def towel_caps(n: Int, nt: Int) -> TowelCaps:
    """Measured over the G6a cases (8x8 to 24x24, a 12 cm towel, the
    folding test's states; `So101TowelBatchedGpuEnv.peaks`): up to 1.2
    geom contacts, 3.0 self contacts and 3.7 merged rows a vertex (the
    small and the dense towels), and 7.4 candidate self pairs a triangle
    (24x24). On those cases the caps are 1.7x (the 12 cm towel's merged
    rows) to 9x the peaks, never less than D0's G5 caps.

    ⚠ THE SELF CONTACTS ARE TWICE THAT SINCE MuJoCo 4.2's MERGING: 4.9 a
    vertex before it (the Panda's fold, 1,093 of 225 vertices, 578 rows
    after), where a world past the cap is flagged and ends."""
    var rows = max(1024, 4 * n)
    return TowelCaps(max(1024, 4 * n), max(2048, 8 * n), max(2048, 16 * nt), rows, rows)


def towel_caps_shells(n: Int, nt: Int) -> TowelCaps:
    """`towel_caps` for several shells (G6e3b): one shell lying on another
    makes about 7.6 contacts a vertex of the upper (MuJoCo 4.0.1, a 7x7
    towel resting on a 10x10, Dec 2026), and as many candidate pairs a
    triangle, so the self contacts, the pairs and the rows take one and a
    half to three times one shell's."""
    var c = towel_caps(n, nt)
    return TowelCaps(c.maxc, max(2048, 16 * n), max(2048, 24 * nt), max(1024, 12 * n), max(1024, 12 * n))


def towel_tile_cap(static_tiles: Int, ntl: Int) -> Int:
    """The Hessian's tiles a solve block holds, from the scene's pattern
    after the fill (`static_tiles`) and its tiles a side: twice the scene's,
    at least the scene's plus 8 a tile column, at most the whole lower
    triangle. Measured over D0's fold with MuJoCo's contacts (the grid
    order, Dec 2026), the pattern peaks at 125 / 82 tiles at 15x15, 378 / 315 at 24x24 and
    855 / 746 at 32x32: the cap is 2.1x, 2.0x and 1.8x those peaks."""
    return min(ntl * (ntl + 1) // 2, max(2 * static_tiles, static_tiles + 8 * ntl))


def dof_positions(RP: List[Int32], COL: List[Int], nv: Int, na: Int, np_: Int, rcm: Bool) -> List[Int]:
    """Each dof's position in the solve's H (`newton.NL.i_pos`): the arm's
    `na` first, in order; then the free vertices (dofs na + 3k..+2, kept
    together) in reverse Cuthill-McKee order of Mtilde's pattern (`rcm`),
    or in the model's order; the padding (nv..np) its own. Mtilde couples a
    vertex with those of its triangles and flaps, so the order keeps
    neighbours in nearby tiles: a tile Cholesky fills less (D0: about 1.3x
    fewer tile updates). Contacts are not in it: they change every step.
    Measured on an RTX 5090 (Dec 2026, float32, 1024 worlds), against the
    model's order: D0's factor 9-12 % faster (world-steps/s +2-3 %); 24x24
    folding 11.7 -> 6.6 ms a world-step in the factor (+29 %), at rest and
    held +7-9 %; 32x32 (radius 1.2 mm) +7-12 %.

    Cuthill-McKee from a pseudo-peripheral start (George and Liu: a
    vertex of least degree, then the farthest of least degree from it
    while the BFS gets deeper), every component in turn from its own,
    neighbours by increasing degree (then index), the order reversed."""
    var pos = List[Int](length=np_, fill=0)
    for d in range(np_):
        pos[d] = d
    var nvert = (nv - na) // 3
    if not rcm or nvert == 0:
        return pos^
    # the vertex graph: u ~ v when a dof of u has a column in v's
    var adj = List[List[Int]]()
    for _ in range(nvert):
        adj.append(List[Int]())
    for u in range(nvert):
        for r in range(3):
            var d = na + 3 * u + r
            for p in range(Int(RP[d]), Int(RP[d + 1])):
                var c = COL[p]
                if c < na:
                    continue
                var v = (c - na) // 3
                if v == u:
                    continue
                var seen = False
                for q in range(len(adj[u])):
                    if adj[u][q] == v:
                        seen = True
                        break
                if not seen:
                    adj[u].append(v)
    var deg = List[Int](length=nvert, fill=0)
    for u in range(nvert):
        deg[u] = len(adj[u])

    var done = List[Bool](length=nvert, fill=False)
    var cm = List[Int]()
    var lev = List[Int](length=nvert, fill=-1)
    while len(cm) < nvert:
        # the component's least-degree vertex
        var start = -1
        for u in range(nvert):
            if not done[u] and (start < 0 or deg[u] < deg[start]):
                start = u
        # pseudo-peripheral: BFS levels from start; move to the deepest
        # level's least-degree vertex while the depth grows
        var depth = -1
        for _it in range(nvert):
            for u in range(nvert):
                lev[u] = -1
            lev[start] = 0
            var qq: List[Int] = [start]
            var h = 0
            var dmax = 0
            while h < len(qq):
                var u = qq[h]
                h += 1
                for q in range(len(adj[u])):
                    var v = adj[u][q]
                    if lev[v] < 0 and not done[v]:
                        lev[v] = lev[u] + 1
                        dmax = max(dmax, lev[v])
                        qq.append(v)
            if dmax <= depth:
                break
            depth = dmax
            var nxt = -1
            for q in range(len(qq)):
                var u = qq[q]
                if lev[u] == dmax and (nxt < 0 or deg[u] < deg[nxt]):
                    nxt = u
            start = nxt
        # Cuthill-McKee from it
        done[start] = True
        var q0 = len(cm)
        cm.append(start)
        var h2 = q0
        while h2 < len(cm):
            var u = cm[h2]
            h2 += 1
            var nb = List[Int]()
            for q in range(len(adj[u])):
                var v = adj[u][q]
                if not done[v]:
                    done[v] = True
                    nb.append(v)
            # by degree, then index (insertion sort: a vertex has few)
            for a in range(1, len(nb)):
                var x = nb[a]
                var b = a
                while b > 0 and (deg[nb[b - 1]] > deg[x] or (deg[nb[b - 1]] == deg[x] and nb[b - 1] > x)):
                    nb[b] = nb[b - 1]
                    b -= 1
                nb[b] = x
            for a in range(len(nb)):
                cm.append(nb[a])
    for k in range(nvert):
        var u = cm[nvert - 1 - k]
        for r in range(3):
            pos[na + 3 * u + r] = na + 3 * k + r
    return pos^


struct SolveTables(Movable):
    """The solve's static tables for Mtilde's pattern (`solve_tables`)."""

    var nl: nwm.NL
    var PIS: List[Int32]  # the static int block: positions, the pattern, its column bitsets
    var tcap: Int

    def __init__(out self, nl: nwm.NL, var PIS: List[Int32], tcap: Int):
        self.nl = nl
        self.PIS = PIS^
        self.tcap = tcap


def solve_tables(RPl: List[Int32], COLl: List[Int], nv: Int, mc: Int, rcm: Bool, whole_lower: Bool) raises -> SolveTables:
    """The solve's layout (`nwm.nl_for`), its static int block and its tile
    cap from Mtilde's pattern (RPl, COLl: CSR, columns ascending a row) and
    the active-contact cap `mc`. `rcm`: the free vertices in reverse
    Cuthill-McKee order (`dof_positions`), else the model's; `whole_lower`:
    the tile cap is the whole lower triangle, else `towel_tile_cap` of the
    pattern after the fill."""
    var nnz = len(COLl)
    var l = nwm.nl_for(nv, nnz, mc)
    if l.ntl > nwm.NTLMAX:
        raise Error("towel gpu: more dofs than the solve's shared column bitsets hold (NTLMAX tiles of 32)")
    var PIS = List[Int32](length=l.pib(), fill=0)
    var pos = dof_positions(RPl, COLl, nv, g5k.NA, l.np, rcm)
    for d in range(l.np):
        PIS[l.i_pos() + d] = Int32(pos[d])
    var mask = List[Bool](length=l.ntl * l.ntl, fill=False)
    for r in range(nv):
        PIS[l.i_rp() + r] = RPl[r]
        for p in range(Int(RPl[r]), Int(RPl[r + 1])):
            PIS[l.i_col() + p] = Int32(COLl[p])
            var pr = pos[r]
            var pc = pos[COLl[p]]
            if pc <= pr:
                mask[(pr // nwm.T) * l.ntl + pc // nwm.T] = True
    for r in range(nv, l.np + 1):
        PIS[l.i_rp() + r] = Int32(nnz)
    for tl in range(l.ntl):
        mask[tl * l.ntl + tl] = True
    # the scene's pattern as column bitsets (word q of column j: rows 32q..32q+31)
    var nwd = l.nw()
    for j in range(l.ntl):
        for q in range(nwd):
            var word = 0
            for b in range(32):
                var i = q * 32 + b
                if i < l.ntl and mask[i * l.ntl + j]:
                    word |= 1 << b
            PIS[l.i_bits() + j * nwd + q] = Int32(word - (1 << 32) if word >= (1 << 31) else word)
    var filled = _static_pattern(mask, l.ntl)
    var nst = 0
    for k in range(l.ntl * l.ntl):
        if filled[k]:
            nst += 1
    # several shells: one lying on another couples their dofs, which lie
    # far apart (shell by shell), and the factor fills between them: the
    # whole lower triangle (a small scene's; a large one needs a reordering)
    var tcap = l.ntl * (l.ntl + 1) // 2 if whole_lower else towel_tile_cap(nst, l.ntl)
    return SolveTables(l, PIS^, tcap)


def _static_pattern(mask: List[Bool], ntl: Int) -> List[Bool]:
    """`mask` (ntl x ntl, row-major, lower) with a tile Cholesky's fill."""
    var m = mask.copy()
    for k in range(ntl):
        for i in range(k + 1, ntl):
            if not m[i * ntl + k]:
                continue
            for j in range(k + 1, i + 1):
                if m[j * ntl + k]:
                    m[i * ntl + j] = True
    return m^


comptime S = Scalar[DType.float64]


def _same_chain[D: DType](a: ShellBody[D], b: ShellBody[D]) -> Bool:
    """The values the chain holds once for every shell (a shell's material,
    `SHMl` and the mixed contact parameters, is its own)."""
    if a.margin != b.margin or a.gap != b.gap or a.condim != b.condim:
        return False
    if a.contype != b.contype or a.conaffinity != b.conaffinity:
        return False
    if a.selfcollide != b.selfcollide or a.midphase != b.midphase or a.timestep != b.timestep:
        return False
    if (len(a.shell.stiffness) > 0) != (len(b.shell.stiffness) > 0) or (len(a.shell.bending) > 0) != (
        len(b.shell.bending) > 0
    ):
        return False
    if len(a.friction) != len(b.friction) or len(a.solref) != len(b.solref) or len(a.solimp) != len(b.solimp):
        return False
    return True


def _merged_shell[D: DType](shells: List[ShellBody[D]], mut esh: List[Int]) raises -> ShellBody[D]:
    """The scene's shells as one (the module's docstring): their vertices,
    triangles and edges one after another (a flap's -1 kept), the pairs
    rebuilt by `FlexShell` from them (every shell's edge pairs, then every
    shell's flap pairs: no pair joins two shells), each triangle's shell
    in `esh`. One shell is returned as it is."""
    if len(shells) < 1:
        raise Error("towel gpu: the scene has no shell")
    for f in range(1, len(shells)):
        if not _same_chain(shells[0], shells[f]):
            raise Error(String("towel gpu: shell ", f, " differs from shell 0 in a value the chain holds once"
                               " (bitmasks, condim, margin, gap, self-collision, midphase, timestep, elastic terms)"))
    if len(shells) > 1 and (shells[0].margin != Scalar[D](0) or shells[0].gap != Scalar[D](0)):
        raise Error("towel gpu: several shells with a margin or a gap (their pair would not be the self path's)")
    var elem = List[Int]()
    var elemedge = List[Int]()
    var edge = List[Int]()
    var flap = List[Int]()
    var stiffness = List[Scalar[D]]()
    var bending = List[Scalar[D]]()
    var bend_mat = List[Scalar[D]]()
    var length0 = List[Scalar[D]]()
    var vert0 = List[Scalar[D]]()
    var qadr = List[Int]()
    var dofadr = List[Int]()
    var vert_body = List[Int]()
    var nv = 0
    var ne = 0
    for f in range(len(shells)):
        ref sb = shells[f]
        ref sh = sb.shell
        for k in range(len(sh.elem)):
            elem.append(sh.elem[k] + nv)
            elemedge.append(sh.elemedge[k] + ne)
        for _k in range(sh.elem_count()):
            esh.append(f)
        for k in range(len(sh.edge)):
            edge.append(sh.edge[k] + nv)
            flap.append(sh.flap[k] + nv if sh.flap[k] >= 0 else sh.flap[k])
        stiffness.extend(sh.stiffness.copy())
        # the rest angles of every shell come first, then the matrices
        for k in range(min(len(sh.bending), sh.edge_count())):
            bending.append(sh.bending[k])
        for k in range(sh.edge_count(), len(sh.bending)):
            bend_mat.append(sh.bending[k])
        length0.extend(sh.length0.copy())
        vert0.extend(sb.vert0.copy())
        qadr.extend(sb.qadr.copy())
        dofadr.extend(sb.dofadr.copy())
        vert_body.extend(sb.vert_body.copy())
        nv += sh.nvert
        ne += sh.edge_count()
    if len(shells) == 1:
        return shells[0].copy()
    bending.extend(bend_mat^)
    var fs = FlexShell[D](nv, elem^, elemedge^, edge^, flap^, stiffness^, bending^, length0^, shells[0].shell.damping)
    var out = ShellBody[D](fs^, vert0^, qadr^, dofadr^, shells[0].timestep)
    out.vert_body = vert_body^
    out.radius = shells[0].radius
    out.margin = shells[0].margin
    out.gap = shells[0].gap
    out.condim = shells[0].condim
    out.priority = shells[0].priority
    out.contype = shells[0].contype
    out.conaffinity = shells[0].conaffinity
    out.friction = shells[0].friction.copy()
    out.solref = shells[0].solref.copy()
    out.solimp = shells[0].solimp.copy()
    out.selfcollide = shells[0].selfcollide
    out.midphase = shells[0].midphase
    return out^


def _f64[D: DType](v: List[Scalar[D]]) -> List[Float64]:
    var o = List[Float64](capacity=len(v))
    for x in v:
        o.append(Float64(x))
    return o^


def _csr(lists: List[List[Int]], mut ptr: List[Int32], mut data: List[Int32]):
    """Pairs (item, slot) per row, as a CSR of pairs."""
    ptr.append(0)
    for l in lists:
        for x in l:
            data.append(Int32(x))
        ptr.append(Int32(len(data) // 2))


struct TowelTables(Movable):
    """Everything the device chain reads that does not change with a step.
    The `*l` lists are uploaded as they are (`batched_env.mojo`)."""

    # sizes
    var nq: Int
    var nv: Int
    var nbody: Int
    var caps: TowelCaps
    var nl: nwm.NL
    var tcap: Int  # the Hessian's tiles a solve block holds (`towel_tile_cap`)
    var n: Int  # the shell's vertices (every shell's: `_merged_shell`)
    var nshell: Int  # the scene's shells (G6e3b)
    var ntask: Int  # the vertices the task reads: the first shell's
    var nt: Int
    var ne: Int
    var npair: Int
    var nvert: Int  # the free vertices, each a body (n less the pinned ones)
    var nwk: Int  # the walk geoms
    var ni: Int  # the walk's items
    var xsw: Int
    var scw: Int
    var ow2: Int
    var nnz: Int
    var h: Float64
    var cx: Float64  # the first shell's centre (its rest box's; the task's, `params.PW_CX`)
    var cy: Float64
    var cz: Float64
    var tol: Float64
    var lstol: Float64
    var niter: Int
    var lsiter: Int
    var wsf: Int
    # the shell (g2k)
    var TI2l: List[Int32]
    var TF2l: List[Float64]
    var X02l: List[Float64]
    # the shell's contacts (g4k, g4s)
    var TI4l: List[Int32]
    var TF4l: List[Float64]
    var X04l: List[Float64]
    # the glue (geomk, conk)
    var GTYl: List[Int32]
    var GBl: List[Int32]
    var GLl: List[Float64]
    var PARl: List[Float64]
    var FMXl: List[Float64]  # per PAR entry (`params.NFMX`): the friction mix's mode (`params.FM_*`), the geom's
    # slide friction, the shell's (or the two shells' mix)
    var SHMl: List[Float64]  # per shell (`params.NSHM`): damping, slide friction, radius, centre
    var VSHl: List[Int32]  # each vertex's shell
    var ESHl: List[Int32]  # each triangle's shell
    var ELMl: List[Int32]
    var VBDl: List[Int32]
    var GKl: List[Int64]
    # the arm and the rows (armk, rowk)
    var MBl: List[Float64]
    var AIl: List[Int32]
    var VMl: List[Float64]
    var BTl: List[Int32]
    var IWl: List[Float64]
    # Mtilde's pattern (mtk) and the solve's static int block
    var RPl: List[Int32]
    var SKl: List[Int32]
    var SIl: List[Int32]
    var VPPl: List[Int32]
    var VPLl: List[Int32]
    var VDAl: List[Int32]  # a shell vertex's first dof, -1 pinned
    var FVSl: List[Int32]  # free vertex k (dofs NA + 3k): its shell vertex
    var PABl: List[Int32]
    var PIS: List[Int32]
    # the rigid detection (rigk): the model's own tables
    var geoms: List[Float64]
    var mesh_meta: List[Float64]
    var mesh_verts: List[Float64]
    var mesh_polys: List[Float64]
    var mesh_polyvert: List[Float64]
    var mesh_polymap: List[Float64]
    var mesh_vert_polymap: List[Float64]
    var mesh_vert_edgeadr: List[Float64]
    var mesh_edges: List[Float64]
    var hfield_meta: List[Float64]
    # the env: the reset state, the observation's and the reward's tables
    var SX0l: List[Float64]
    var VT0l: List[Float64]
    var QAl: List[Int32]
    var V0l: List[Float64]
    var KPl: List[Int32]  # the task's keypoints (G6e: `towel_tasks.mojo`)
    var ctrl_lo: List[Float64]
    var ctrl_hi: List[Float64]

    def __init__(out self):
        self.nq = 0
        self.nv = 0
        self.nbody = 0
        self.caps = TowelCaps(0, 0, 0, 0, 0)
        self.nl = nwm.NL(0, 0, 0, 0)
        self.tcap = 0
        self.n = 0
        self.nshell = 0
        self.ntask = 0
        self.nt = 0
        self.ne = 0
        self.npair = 0
        self.nvert = 0
        self.nwk = 0
        self.ni = 0
        self.xsw = 0
        self.scw = 0
        self.ow2 = 0
        self.nnz = 0
        self.h = 0.0
        self.cx = 0.0
        self.cy = 0.0
        self.cz = 0.0
        self.tol = 0.0
        self.lstol = 0.0
        self.niter = 0
        self.lsiter = 0
        self.wsf = 0
        self.TI2l = List[Int32]()
        self.TF2l = List[Float64]()
        self.X02l = List[Float64]()
        self.TI4l = List[Int32]()
        self.TF4l = List[Float64]()
        self.X04l = List[Float64]()
        self.GTYl = List[Int32]()
        self.GBl = List[Int32]()
        self.GLl = List[Float64]()
        self.PARl = List[Float64]()
        self.FMXl = List[Float64]()
        self.SHMl = List[Float64]()
        self.VSHl = List[Int32]()
        self.ESHl = List[Int32]()
        self.ELMl = List[Int32]()
        self.VBDl = List[Int32]()
        self.GKl = List[Int64]()
        self.MBl = List[Float64]()
        self.AIl = List[Int32]()
        self.VMl = List[Float64]()
        self.BTl = List[Int32]()
        self.IWl = List[Float64]()
        self.RPl = List[Int32]()
        self.SKl = List[Int32]()
        self.SIl = List[Int32]()
        self.VPPl = List[Int32]()
        self.VPLl = List[Int32]()
        self.VDAl = List[Int32]()
        self.FVSl = List[Int32]()
        self.PABl = List[Int32]()
        self.PIS = List[Int32]()
        self.geoms = List[Float64]()
        self.mesh_meta = List[Float64]()
        self.mesh_verts = List[Float64]()
        self.mesh_polys = List[Float64]()
        self.mesh_polyvert = List[Float64]()
        self.mesh_polymap = List[Float64]()
        self.mesh_vert_polymap = List[Float64]()
        self.mesh_vert_edgeadr = List[Float64]()
        self.mesh_edges = List[Float64]()
        self.hfield_meta = List[Float64]()
        self.SX0l = List[Float64]()
        self.VT0l = List[Float64]()
        self.QAl = List[Int32]()
        self.V0l = List[Float64]()
        self.KPl = List[Int32]()
        self.ctrl_lo = List[Float64]()
        self.ctrl_hi = List[Float64]()


def fill_arm_tables(mut t: TowelTables, m: Model[DType.float64, DynDims], sf: SpecFields[DType.float64, DynDims],
                    dims: DynDims, nvert: Int) raises:
    """`armk`'s and `rowk`'s tables: the arm's model block (bodies, joints,
    meta, the servos, `dof_invweight0`), the servos' dofs, the masses of
    the `nvert` bodies past the arm's (a towel's free vertices, or a
    volume's nodes: body NB + k each, three slides on the world), and the
    body table (parent, root, first dof, dof count) with each body's
    `body_invweight0`."""
    var NA = g5k.NA
    var NU = g5k.NU
    var nbody = dims.get_nbody()
    var MBl = List[Float64](length=g5k.M_SIZE, fill=0.0)
    for k in range(g5k.NB * MODEL_BODY_SIZE):
        MBl[g5k.M_BODY + k] = Float64(m.bodies.data[k])
    for k in range(g5k.NJ * MODEL_JOINT_SIZE):
        MBl[g5k.M_JOINT + k] = Float64(m.joints.data[k])
    for k in range(MODEL_META_SIZE):
        MBl[g5k.M_META + k] = Float64(m.meta.data[k])
    for k in range(NA):
        MBl[g5k.M_DIW + k] = Float64(m.dof_invweight0.data[k])
    var AIl = List[Int32]()
    for a in range(NU):
        var o = a * MODEL_ACTUATOR_SIZE
        if Int(Float64(sf.actuators.data[o + ACT_IDX_TRN_N])) != 1 or Int(Float64(sf.actuators.data[o + ACT_IDX_ACT_ADR])) >= 0:
            raise Error("towel gpu: a servo with a transmission over several dofs or an activation")
        var b = g5k.M_ACT + a * g5k.AS
        MBl[b] = Float64(sf.actuators.data[o + ACT_IDX_KP])
        MBl[b + 1] = Float64(sf.actuators.data[o + ACT_IDX_KV])
        MBl[b + 2] = Float64(sf.actuators.data[o + ACT_IDX_BIAS0])
        MBl[b + 3] = Float64(sf.actuators.data[o + ACT_IDX_BIAS1])
        MBl[b + 4] = Float64(sf.actuators.data[o + ACT_IDX_GEAR])
        MBl[b + 5] = Float64(sf.actuators.data[o + ACT_IDX_TRN_COEF_0])
        MBl[b + 6] = Float64(sf.actuators.data[o + ACT_IDX_CTRL_LIMITED])
        MBl[b + 7] = Float64(sf.actuators.data[o + ACT_IDX_CTRL_MIN])
        MBl[b + 8] = Float64(sf.actuators.data[o + ACT_IDX_CTRL_MAX])
        MBl[b + 9] = Float64(sf.actuators.data[o + ACT_IDX_FORCE_LIMITED])
        MBl[b + 10] = Float64(sf.actuators.data[o + ACT_IDX_FORCE_MIN])
        MBl[b + 11] = Float64(sf.actuators.data[o + ACT_IDX_FORCE_MAX])
        var gg = servo_metric_gains[DType.float64](
            Int(Float64(sf.actuators.data[o + ACT_IDX_KIND])), sf.actuators.data[o + ACT_IDX_KV], sf.actuators.data[o + ACT_IDX_BIAS1],
        )
        MBl[b + 12] = Float64(gg[0])
        MBl[b + 13] = Float64(gg[1])
        AIl.append(Int32(Int(Float64(sf.actuators.data[o + ACT_IDX_TRN_QADR_0]))))
        AIl.append(Int32(Int(Float64(sf.actuators.data[o + ACT_IDX_TRN_DADR_0]))))
    var VMl = List[Float64]()
    for v in range(nvert):
        # free vertex v is body NB + v (VM, BTI and IW read it so)
        VMl.append(Float64(m.bodies.data[(g5k.NB + v) * MODEL_BODY_SIZE + BODY_IDX_MASS]))
    if nbody < g5k.NB + nvert:
        raise Error("towel gpu: fewer bodies than the arm's and the vertices'")
    t.nbody = nbody
    var BTl = List[Int32](length=nbody * 4, fill=0)
    var IWl = List[Float64](length=nbody, fill=0.0)
    for b in range(nbody):
        BTl[b * 4] = Int32(Int(Float64(m.bodies.data[b * MODEL_BODY_SIZE + BODY_IDX_PARENT])))
        BTl[b * 4 + 1] = Int32(Int(Float64(m.bodies.data[b * MODEL_BODY_SIZE + BODY_IDX_ROOTID])))
        BTl[b * 4 + 2] = -1
        IWl[b] = Float64(m.body_invweight0.data[b * 2])
    for j in range(dims.get_njoint()):
        var jb = Int(Float64(m.joints.data[j * MODEL_JOINT_SIZE + 1]))
        var jd = Int(Float64(m.joints.data[j * MODEL_JOINT_SIZE + JOINT_IDX_DOF_ADR]))
        if BTl[jb * 4 + 2] < 0:
            BTl[jb * 4 + 2] = Int32(jd)
        elif jd != Int(BTl[jb * 4 + 2]) + Int(BTl[jb * 4 + 3]):
            raise Error("towel gpu: a body's dofs are not contiguous")
        BTl[jb * 4 + 3] += 1
    for b in range(g5k.NB, nbody):
        if BTl[b * 4 + 3] == 0:
            continue
        if BTl[b * 4 + 3] != 3 or BTl[b * 4] != 0:
            raise Error("towel gpu: a vertex or node body is not three slides on the world")
    t.MBl = MBl^
    t.AIl = AIl^
    t.VMl = VMl^
    t.BTl = BTl^
    t.IWl = IWl^


def fill_rigid_tables(mut t: TowelTables, m: Model[DType.float64, DynDims], dims: DynDims) raises:
    """`rigk`'s tables (the CPU's rigid detection on static sizes): the
    model's geoms and meshes, after the checks that its sizes are this
    scene's."""
    if dims.get_ngeom() < RNG or dims.get_nmesh_verts() != RNMV or dims.get_nexclude() != 0 or dims.get_npair() != 0 \
            or dims.get_nhfield_data() != 0:
        raise Error("towel gpu: rigk's static sizes are not this scene's")
    if Float64(m.meta.data[MODEL_META_IDX_SPECULATIVE]) != 0.0:
        raise Error("towel gpu: speculative contacts are made on the host")
    for g in range(dims.get_ngeom()):
        var go = g * MODEL_GEOM_SIZE
        if g < RNG:
            if Int(Float64(m.geoms.data[go + GEOM_IDX_BODY])) >= g5k.NB:
                raise Error("towel gpu: a rigid geom on a body past the arm's")
        elif Float64(m.geoms.data[go + GEOM_IDX_CONTYPE]) != 0.0 or Float64(m.geoms.data[go + GEOM_IDX_CONAFFINITY]) != 0.0:
            raise Error("towel gpu: a geom past rigk's that can collide")
    t.geoms = _f64(m.geoms.data)
    t.mesh_meta = _f64(m.mesh_meta.data)
    t.mesh_verts = _f64(m.mesh_verts.data)
    t.mesh_polys = _f64(m.mesh_polys.data)
    t.mesh_polyvert = _f64(m.mesh_polyvert.data)
    t.mesh_polymap = _f64(m.mesh_polymap.data)
    t.mesh_vert_polymap = _f64(m.mesh_vert_polymap.data)
    t.mesh_vert_edgeadr = _f64(m.mesh_vert_edgeadr.data)
    t.mesh_edges = _f64(m.mesh_edges.data)
    t.hfield_meta = _f64(m.hfield_meta.data)


def _check_robot[N: Int, T: TowelTask](mut e: TowelEnv[N, T]) raises:
    """The robot's sizes this build was compiled for (`config.TOWEL_NB`,
    ...) against the scene's: the bodies before the first vertex's (the
    world included), the dofs before the vertices', the servos, and the
    geoms up to the last that can collide (rigk may walk more, if they
    cannot collide). Raises naming the `-D` values the scene needs."""
    ref m = e.m
    ref dims = e.dims
    if len(e.integ.flex.shells) < 1:
        raise Error("towel gpu: the scene should have a shell")
    if N != g5k.NU:
        raise Error(String("towel gpu: an env of ", N, " servos on a build for ", g5k.NU, " (NOEIRA_TOWEL_NU)"))
    # the free vertices (a pinned one has no body and no dof: G6e)
    var n = 0
    for f in range(len(e.integ.flex.shells)):
        for v in range(e.integ.flex.shells[f].shell.nvert):
            if e.integ.flex.shells[f].dofadr[v] >= 0:
                n += 1
    var s_na = e.nv - 3 * n
    var s_nu = dims.get_nact()
    var j0 = dims.get_njoint() - 3 * n  # the first vertex's first slide
    if s_na < 1 or j0 < 0 or j0 >= dims.get_njoint():
        raise Error("towel gpu: the scene's dofs are not an arm's then three a vertex")
    var s_nb = Int(Float64(m.joints.data[j0 * MODEL_JOINT_SIZE + 1]))
    var s_rng = 0
    for g in range(dims.get_ngeom()):
        var go = g * MODEL_GEOM_SIZE
        if Float64(m.geoms.data[go + GEOM_IDX_CONTYPE]) != 0.0 or Float64(m.geoms.data[go + GEOM_IDX_CONAFFINITY]) != 0.0:
            s_rng = g + 1
    var rng = TOWEL_RNG
    if s_nb != g5k.NB or s_na != g5k.NA or s_nu != g5k.NU or rng < s_rng or rng > dims.get_ngeom():
        raise Error(String(
            "towel gpu: this scene's robot has NB ", s_nb, " bodies, NA ", s_na, " dofs, NU ", s_nu,
            " servos and RNG ", s_rng, " geoms; this build's are NB ", g5k.NB, ", NA ", g5k.NA, ", NU ", g5k.NU,
            ", RNG ", rng, ". Build with -D NOEIRA_TOWEL_NB=", s_nb, " -D NOEIRA_TOWEL_NA=", s_na,
            " -D NOEIRA_TOWEL_NU=", s_nu, " -D NOEIRA_TOWEL_RNG=", s_rng, " (config.mojo)",
        ))


def build_towel_tables[N: Int, T: TowelTask](mut e: TowelEnv[N, T]) raises -> TowelTables:
    """The chain's tables for `e`'s scene (`e` freshly built: its `Data` is
    the reset state). Builds the flex world's geom cache (the walk order and
    the mesh hull boxes), which the CPU otherwise builds at its first step."""
    var t = TowelTables()
    if not e.integ.flex.geom_cache_ready:
        e.integ.flex._build_geom_cache[DType.float64, DynDims, 1](e.d, e.m, e.dims.get_ngeom())
    ref m = e.m
    ref sf = e.sf
    ref dims = e.dims
    ref flex = e.integ.flex
    var nq = e.nq
    var nv = e.nv
    var NA = g5k.NA
    var NU = g5k.NU
    _check_robot(e)
    var nvert = (nv - NA) // 3
    if dims.get_nact() != NU or nvert * 3 + NA != nv or nq != nv:
        raise Error("towel gpu: the scene should have NU servos, NA + 3 * nvert dofs, nq == nv")
    for j in range(dims.get_njoint()):
        var jt = Int(Float64(m.joints.data[j * MODEL_JOINT_SIZE + JOINT_IDX_TYPE]))
        var qa = Int(Float64(m.joints.data[j * MODEL_JOINT_SIZE + JOINT_IDX_QPOS_ADR]))
        var da = Int(Float64(m.joints.data[j * MODEL_JOINT_SIZE + JOINT_IDX_DOF_ADR]))
        if not (jt == JNT_HINGE or jt == JNT_SLIDE) or qa != da:
            raise Error("towel gpu: a joint that is not a hinge or slide at qpos == dof")
    var esh = List[Int]()  # each triangle's shell
    var sb = _merged_shell(flex.shells, esh)
    ref sh0 = sb.shell
    var nshell = len(flex.shells)
    for f in range(1, nshell):
        if len(flex.shell_geom_order[f]) != len(flex.shell_geom_order[0]):
            raise Error("towel gpu: two shells whose geoms are not the same walk")
        for k in range(len(flex.shell_geom_order[0])):
            if flex.shell_geom_order[f][k] != flex.shell_geom_order[0][k]:
                raise Error("towel gpu: two shells whose geoms are not the same walk")
    var n = sh0.nvert
    # the free vertices, in the shell's order: free vertex k has the dofs
    # NA + 3k; a pinned vertex (`<pin>`, G6e) has none and stays on its
    # rest place, on the world
    var FVSl = List[Int32]()
    for v in range(n):
        if (sb.qadr[v] < 0) != (sb.dofadr[v] < 0):
            raise Error("towel gpu: a vertex pinned in qpos and not in qvel")
        if sb.dofadr[v] < 0:
            if sb.vert_body[v] != 0:
                raise Error("towel gpu: a pinned vertex not on the world")
            continue
        var k = len(FVSl)
        if sb.dofadr[v] != NA + 3 * k or sb.qadr[v] != NA + 3 * k:
            raise Error("towel gpu: free vertex k's dofs are not NA + 3k")
        FVSl.append(Int32(v))
    if len(FVSl) != nvert:
        raise Error("towel gpu: the free vertices are not the dofs past the arm's")
    t.FVSl = FVSl.copy()
    var nt = sh0.elem_count()
    var ne = sh0.edge_count()
    var npair = sh0.pair_count()
    var h = e.h
    t.nq = nq
    t.nv = nv
    t.n = n
    t.nshell = nshell
    t.ntask = flex.shells[0].shell.nvert
    t.nt = nt
    t.ne = ne
    t.npair = npair
    t.nvert = nvert
    t.h = h

    # ---- the shell's incidence (g2k)
    var vtri = List[List[Int]]()
    var vst = List[List[Int]]()
    var ved = List[List[Int]]()
    var vpr = List[List[Int]]()
    for _ in range(n):
        vtri.append(List[Int]())
        vst.append(List[Int]())
        ved.append(List[Int]())
        vpr.append(List[Int]())
    var etri = List[List[Int]]()
    for _ in range(ne):
        etri.append(List[Int]())
    var pst = List[List[Int]]()
    for _ in range(npair):
        pst.append(List[Int]())
    var pedge = List[Int](length=npair, fill=-1)
    for tt in range(nt):
        vtri[sh0.elem[3 * tt + 1]] += [tt, 0]
        vtri[sh0.elem[3 * tt + 2]] += [tt, 1]
        vtri[sh0.elem[3 * tt]] += [tt, 2]
        for le in range(3):
            etri[sh0.elemedge[3 * tt + le]] += [tt, le]
    for e2 in range(ne):
        ved[sh0.edge[2 * e2]] += [e2, 0]
        ved[sh0.edge[2 * e2 + 1]] += [e2, 1]
        pedge[sh0.edge_pair[e2]] = e2
        if sh0.flap[2 * e2 + 1] == -1:
            continue
        var vv: List[Int] = [sh0.edge[2 * e2], sh0.edge[2 * e2 + 1], sh0.flap[2 * e2], sh0.flap[2 * e2 + 1]]
        for k in range(4):
            vst[vv[k]] += [e2, k]
    # the bending's patches (`FlexShell.patch`): each vertex's, each pair's
    # (its block's row, the lower vertex, then its column), and the gradients
    # a slot gathers
    var vpt = List[List[Int]]()
    for _ in range(n):
        vpt.append(List[Int]())
    var pcol = List[Int](length=18 * nt, fill=-1)
    if len(sh0.bending) > 0:
        for tt in range(nt):
            for k in range(3):
                if sh0.patch_slot[12 * tt + 4 * k] < 0:
                    continue
                for a in range(4):
                    pcol[18 * tt + 6 * k + sh0.patch_slot[12 * tt + 4 * k + a]] = a
            var slot = 0
            for i in range(6):
                var vi = sh0.patch[6 * tt + i]
                if vi < 0:
                    break
                vpt[vi] += [tt, i]
                for j in range(i + 1, 6):
                    var p = sh0.patch_pair[15 * tt + slot]
                    slot += 1
                    if p >= 0:
                        var lo = i if vi < sh0.patch[6 * tt + j] else j
                        pst[p] += [tt, 6 * lo + (i + j - lo)]
    for p in range(npair):
        vpr[sh0.pair_a[p]] += [p, 0]
        vpr[sh0.pair_b[p]] += [p, 1]
    var TI2l = List[Int32](length=g2m.HDR, fill=0)
    TI2l[g2m.H_NV] = Int32(n)
    TI2l[g2m.H_NT] = Int32(nt)
    TI2l[g2m.H_NE] = Int32(ne)
    TI2l[g2m.H_NP] = Int32(npair)
    TI2l[g2m.H_MEM] = 1 if (len(sh0.stiffness) > 0 and sh0.stiffness[0] != S(0)) else 0
    TI2l[g2m.H_BEND] = 1 if len(sh0.bending) > 0 else 0
    TI2l[g2m.H_NQ] = Int32(nq)
    TI2l[g2m.H_NDOF] = Int32(nv)

    @always_inline
    def put(mut TI: List[Int32], slot: Int, v: List[Int]):
        TI[slot] = Int32(len(TI))
        for x in v:
            TI.append(Int32(x))

    put(TI2l, g2m.H_ELEM, sh0.elem)
    put(TI2l, g2m.H_EE, sh0.elemedge)
    put(TI2l, g2m.H_EDGE, sh0.edge)
    put(TI2l, g2m.H_FLAP, sh0.flap)
    put(TI2l, g2m.H_PA, sh0.pair_a)
    put(TI2l, g2m.H_PB, sh0.pair_b)
    put(TI2l, g2m.H_EPAIR, sh0.edge_pair)
    put(TI2l, g2m.H_QADR, sb.qadr)
    put(TI2l, g2m.H_DADR, sb.dofadr)
    put(TI2l, g2m.H_PEDGE, pedge)
    put(TI2l, g2m.H_PCOL, pcol)
    var all = [vtri^, vst^, ved^, vpr^, etri^, pst^, vpt^]
    var slots_p: List[Int] = [g2m.H_VTRI_P, g2m.H_VST_P, g2m.H_VED_P, g2m.H_VPR_P, g2m.H_ETRI_P, g2m.H_PST_P, g2m.H_VPT_P]
    var slots_d: List[Int] = [g2m.H_VTRI, g2m.H_VST, g2m.H_VED, g2m.H_VPR, g2m.H_ETRI, g2m.H_PST, g2m.H_VPT]
    for k in range(7):
        var ptr = List[Int32]()
        var dat = List[Int32]()
        _csr(all[k], ptr, dat)
        TI2l[slots_p[k]] = Int32(len(TI2l))
        TI2l.extend(ptr^)
        TI2l[slots_d[k]] = Int32(len(TI2l))
        TI2l.extend(dat^)
    var TF2l = List[Float64](length=g2m.FT0, fill=0.0)
    TF2l[g2m.FT_DAMP] = Float64(sh0.damping)
    TF2l[g2m.FT_TS] = Float64(sb.timestep)
    TF2l[g2m.FT_H] = h
    TI2l[g2m.H_STIFF] = Int32(len(TF2l))
    TF2l.extend(_f64(sh0.stiffness))
    TI2l[g2m.H_BENDF] = Int32(len(TF2l))
    TF2l.extend(_f64(sh0.bending))
    TI2l[g2m.H_L0] = Int32(len(TF2l))
    TF2l.extend(_f64(sh0.length0))
    TI2l[g2m.H_VERT0] = Int32(len(TF2l))
    TF2l.extend(_f64(sb.vert0))
    t.scw = 6 * n + 2 * ne + 6 * nt + 9 * ne + ne + 16 * ne
    t.ow2 = 18 * n + 9 * npair
    var X02l = List[Float64]()
    for k in range(3 * n):
        X02l.append(Float64(sb.vert0[k]))
    for k in range(ne):
        X02l.append(Float64(sh0.length0[k]))
    t.TI2l = TI2l^
    t.TF2l = TF2l^
    t.X02l = X02l^

    # ---- the walk and the shell's contact tables (g4k, g4s, geomk, conk)
    var nbody = dims.get_nbody()
    var key0 = nbody + flex.shell_mjid[0]
    var walk = List[Int]()
    for g in flex.shell_geom_order[0]:
        var go = g * MODEL_GEOM_SIZE
        var gct = Int(Float64(m.geoms.data[go + GEOM_IDX_CONTYPE]))
        var gca = Int(Float64(m.geoms.data[go + GEOM_IDX_CONAFFINITY]))
        if (gct & sb.conaffinity) == 0 and (sb.contype & gca) == 0:
            continue
        var gt = Int(Float64(m.geoms.data[go + GEOM_IDX_TYPE]))
        if not (gt == GEOM_PLANE or gt == GEOM_SPHERE or gt == GEOM_BOX or gt == GEOM_CAPSULE or gt == GEOM_MESH):
            raise Error("towel gpu: a geom type the CPU does not build against a shell")
        var key = bodyflex_signature(Int(Float64(m.geoms.data[go + GEOM_IDX_BODY])), key0)
        var j = len(walk)
        walk.append(g)
        while j > 0 and bodyflex_signature(Int(Float64(m.geoms.data[walk[j - 1] * MODEL_GEOM_SIZE + GEOM_IDX_BODY])), key0) > key:
            walk[j] = walk[j - 1]
            j -= 1
        walk[j] = g
    var nwk = len(walk)
    var TI4l = List[Int32](length=g4m.HDR, fill=0)
    var TF4l = List[Float64](length=g4m.FT0, fill=0.0)
    TF4l[g4m.FT_RT] = Float64(sb.radius)
    var ccd_tol = Float64(m.meta.data[MODEL_META_IDX_CCD_TOLERANCE])
    if ccd_tol <= 0.0:
        ccd_tol = MJ_CCD_TOLERANCE
    var ccd_iter = Int(Float64(m.meta.data[MODEL_META_IDX_CCD_ITERATIONS]))
    if ccd_iter < 1:
        ccd_iter = MJ_CCD_ITERATIONS
    TF4l[g4m.FT_TOL] = ccd_tol
    TI4l[g4m.H_CCDIT] = Int32(ccd_iter)
    TI4l[g4m.H_SELF] = 1 if (sb.selfcollide == 3 or sb.selfcollide == 4) and sb.midphase and (sb.contype & sb.conaffinity) != 0 else 0
    if sb.selfcollide != 0 and TI4l[g4m.H_SELF] == 0:
        raise Error("towel gpu: a self-collision path other than the sweep and prune's")
    # two shells: their bitmasks (the chain's one pair: `canCollide2` is contype & conaffinity)
    TI4l[g4m.H_PAIR] = 1 if nshell > 1 and (sb.contype & sb.conaffinity) != 0 else 0
    TI4l[g4m.H_NV] = Int32(n)
    TI4l[g4m.H_NT] = Int32(nt)
    TI4l[g4m.H_NG] = Int32(nwk)
    TI4l[g4m.H_NQ] = Int32(nq)
    TI4l[g4m.H_MID] = 1 if sb.midphase else 0
    TI4l[g4m.H_ELEM] = Int32(len(TI4l))
    for k in range(3 * nt):
        TI4l.append(Int32(sh0.elem[k]))
    TI4l[g4m.H_NBR] = Int32(len(TI4l))
    for v in sh0.nbr:
        TI4l.append(Int32(v))
    TI4l[g4m.H_OWN] = Int32(len(TI4l))
    for v in sh0.own:
        TI4l.append(Int32(1) if v else Int32(0))
    TI4l[g4m.H_ESH] = Int32(len(TI4l))
    for k in range(nt):
        TI4l.append(Int32(esh[k]))
    TI4l[g4m.H_QADR] = Int32(len(TI4l))
    for i in range(n):
        TI4l.append(Int32(sb.qadr[i]))
    TI4l[g4m.H_VBODY] = Int32(len(TI4l))
    for i in range(n):
        TI4l.append(Int32(sb.vert_body[i]))
    TI4l[g4m.H_GTYPE] = Int32(len(TI4l))
    for g in walk:
        TI4l.append(Int32(Int(Float64(m.geoms.data[g * MODEL_GEOM_SIZE + GEOM_IDX_TYPE]))))
    TI4l[g4m.H_GBODY] = Int32(len(TI4l))
    for g in walk:
        TI4l.append(Int32(Int(Float64(m.geoms.data[g * MODEL_GEOM_SIZE + GEOM_IDX_BODY]))))
    TI4l[g4m.H_ISTART] = Int32(len(TI4l))
    var ni = 0
    var GTYl = List[Int32]()
    var GBl = List[Int32]()
    var GLl = List[Float64]()
    var PARl = List[Float64]()
    var FMXl = List[Float64]()
    for g in walk:
        TI4l.append(Int32(ni))
        var go = g * MODEL_GEOM_SIZE
        var gt = Int(Float64(m.geoms.data[go + GEOM_IDX_TYPE]))
        var gbd = Int(Float64(m.geoms.data[go + GEOM_IDX_BODY]))
        if gbd >= g5k.NB:
            raise Error("towel gpu: a walk geom on a body past the arm's")
        ni += n if gt == GEOM_PLANE else nt
        var size = [Float64(m.geoms.data[go + GEOM_IDX_HALF_X]), Float64(m.geoms.data[go + GEOM_IDX_HALF_Y]),
                    Float64(m.geoms.data[go + GEOM_IDX_HALF_Z])]
        var gr = Float64(m.geoms.data[go + GEOM_IDX_RADIUS])
        var hl = Float64(m.geoms.data[go + GEOM_IDX_HALF_LENGTH])
        var gbox = [0.0, 0.0, 0.0]
        var gcen = [0.0, 0.0, 0.0]
        if gt == GEOM_MESH:
            if not flex.mesh_box_ok[g]:
                raise Error("towel gpu: a mesh without its hull box")
            for k in range(3):
                gcen[k] = Float64(flex.mesh_box[6 * g + k])
                gbox[k] = Float64(flex.mesh_box[6 * g + 3 + k])
        elif gt == GEOM_BOX:
            gbox = size.copy()
        elif gt == GEOM_SPHERE:
            gbox = [gr, gr, gr]
        else:
            gbox = [gr, gr, gr + hl]
        var margin = S(Float64(m.geoms.data[go + GEOM_IDX_MARGIN])) + sb.margin
        var gap = S(Float64(m.geoms.data[go + GEOM_IDX_GAP])) + sb.gap
        for k in range(3):
            TF4l.append(size[k])
        TF4l.append(gr)
        TF4l.append(hl)
        TF4l.append(Float64(m.geoms.data[go + GEOM_IDX_RBOUND]))
        for k in range(3):
            TF4l.append(gbox[k])
        for k in range(3):
            TF4l.append(gcen[k])
        TF4l.append(Float64(margin + gap))
        GTYl.append(Int32(gt))
        GTYl.append(Int32(gbd))
        GBl.append(Int32(gbd))
        GLl.append(Float64(m.geoms.data[go + GEOM_IDX_POS_X]))
        GLl.append(Float64(m.geoms.data[go + GEOM_IDX_POS_Y]))
        GLl.append(Float64(m.geoms.data[go + GEOM_IDX_POS_Z]))
        GLl.append(Float64(m.geoms.data[go + GEOM_IDX_QUAT_X]))
        GLl.append(Float64(m.geoms.data[go + GEOM_IDX_QUAT_Y]))
        GLl.append(Float64(m.geoms.data[go + GEOM_IDX_QUAT_Z]))
        GLl.append(Float64(m.geoms.data[go + GEOM_IDX_QUAT_W]))
        # one entry a shell: the geom's values mixed with that shell's
        var gprio = Int(Float64(m.geoms.data[go + GEOM_IDX_PRIORITY]))
        for f in range(nshell):
            ref sf = flex.shells[f]
            var par = mix_contact_params[DType.float64](
                gprio,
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
                sf.priority, sf.condim, sf.friction[0], sf.friction[1], sf.friction[2], sf.solref[0], sf.solref[1],
                sf.solimp[0], sf.solimp[1], sf.solimp[2], sf.solimp[3], sf.solimp[4],
            )
            if Int(Float64(par[0])) != 3:
                raise Error("towel gpu: a shell contact of condim other than 3")
            for k in range(12):
                PARl.append(Float64(par[k]))
            PARl.append(Float64(margin))
            FMXl.append(Float64(FM_MAX if gprio == sf.priority else (FM_GEOM if gprio > sf.priority else FM_SHELL)))
            FMXl.append(Float64(m.geoms.data[go + GEOM_IDX_FRICTION]))
            FMXl.append(Float64(sf.friction[0]))
    TI4l.append(Int32(ni))
    TI4l[g4m.H_NI] = Int32(ni)
    # then one entry a (shell, shell): a shell's own contacts (the diagonal)
    # and two shells' (`FlexWorld._shell_pair_contacts`: the two mixed)
    for f1 in range(nshell):
        for f2 in range(nshell):
            ref s1 = flex.shells[f1]
            ref s2 = flex.shells[f2]
            var parS = mix_contact_params[DType.float64](
                s1.priority, s1.condim, s1.friction[0], s1.friction[1], s1.friction[2], s1.solref[0], s1.solref[1],
                s1.solimp[0], s1.solimp[1], s1.solimp[2], s1.solimp[3], s1.solimp[4],
                s2.priority, s2.condim, s2.friction[0], s2.friction[1], s2.friction[2], s2.solref[0], s2.solref[1],
                s2.solimp[0], s2.solimp[1], s2.solimp[2], s2.solimp[3], s2.solimp[4],
            )
            if Int(Float64(parS[0])) != 3:
                raise Error("towel gpu: a shell contact of condim other than 3")
            for k in range(12):
                PARl.append(Float64(parS[k]))
            PARl.append(0.0)
            if f1 == f2:
                # the shell's own friction, scaled (`FM_SHELL`): G6e3b's entry
                FMXl.append(Float64(FM_SHELL))
                FMXl.append(0.0)
                FMXl.append(Float64(s1.friction[0]))
            elif s1.priority == s2.priority:
                # the larger of the two, each scaled (`FM_PAIR`)
                FMXl.append(Float64(FM_PAIR))
                FMXl.append(Float64(s1.friction[0]))
                FMXl.append(Float64(s2.friction[0]))
            else:
                # the higher priority's, scaled
                FMXl.append(Float64(FM_SHELL))
                FMXl.append(0.0)
                FMXl.append(Float64(s1.friction[0] if s1.priority > s2.priority else s2.friction[0]))
    # the shells' table and maps; the first shell's centre is the task's
    var SHMl = List[Float64]()
    var VSHl = List[Int32]()
    var v0 = 0
    for f in range(nshell):
        ref sf = flex.shells[f]
        var nvf = sf.shell.nvert
        var lo = [Float64(sb.vert0[3 * v0]), Float64(sb.vert0[3 * v0 + 1]), Float64(sb.vert0[3 * v0 + 2])]
        var hi = lo.copy()
        for i in range(v0, v0 + nvf):
            for r in range(3):
                lo[r] = min(lo[r], Float64(sb.vert0[3 * i + r]))
                hi[r] = max(hi[r], Float64(sb.vert0[3 * i + r]))
            VSHl.append(Int32(f))
        SHMl.append(Float64(sf.shell.damping))
        SHMl.append(Float64(sf.friction[0]))
        SHMl.append(Float64(sf.radius))
        for r in range(3):
            SHMl.append(0.5 * (lo[r] + hi[r]))
        v0 += nvf
    if v0 != n or len(SHMl) != NSHM * nshell:
        raise Error("towel gpu: the shells' vertices are not the merged shell's")
    var ESHl = List[Int32]()
    for k in range(nt):
        ESHl.append(Int32(esh[k]))
    t.cx = SHMl[SH_CX]
    t.cy = SHMl[SH_CX + 1]
    t.cz = SHMl[SH_CX + 2]
    # g2k reads the maps in its header and the table after X0's rest lengths
    t.TI2l[g2m.H_VSH] = Int32(len(t.TI2l))
    for v in VSHl:
        t.TI2l.append(v)
    t.TI2l[g2m.H_ESH] = Int32(len(t.TI2l))
    for v in ESHl:
        t.TI2l.append(v)
    if len(t.X02l) != 3 * n + ne:
        raise Error("towel gpu: X0 is not the rest positions and lengths")
    t.X02l.extend(SHMl.copy())
    # g4k and g4s read them through their own tables
    TI4l[g4m.H_VSH] = Int32(len(TI4l))
    for v in VSHl:
        TI4l.append(v)
    TI4l[g4m.H_SHM] = Int32(len(TF4l))
    TF4l.extend(SHMl.copy())
    t.SHMl = SHMl^
    t.VSHl = VSHl^
    t.ESHl = ESHl^
    t.nwk = nwk
    t.ni = ni
    t.xsw = 3 * n + 6 * nt + 6
    var ELMl = List[Int32]()
    for k in range(3 * nt):
        ELMl.append(Int32(sh0.elem[k]))
    var VBDl = List[Int32]()
    for i in range(n):
        VBDl.append(Int32(sb.vert_body[i]))
    var X04l = List[Float64]()
    for k in range(3 * n):
        X04l.append(Float64(sb.vert0[k]))
    var GKl = List[Int64]()
    for g in walk:
        GKl.append(Int64(bodyflex_signature(Int(Float64(m.geoms.data[g * MODEL_GEOM_SIZE + GEOM_IDX_BODY])), key0)))
    t.TI4l = TI4l^
    t.TF4l = TF4l^
    t.X04l = X04l^
    t.GTYl = GTYl^
    t.GBl = GBl^
    t.GLl = GLl^
    t.PARl = PARl^
    t.FMXl = FMXl^
    t.ELMl = ELMl^
    t.VBDl = VBDl^
    t.GKl = GKl^

    # ---- the arm's model block, the servos, the masses, the body table (armk, rowk)
    for v in range(nvert):
        if sb.vert_body[Int(t.FVSl[v])] != g5k.NB + v:
            raise Error("towel gpu: free vertex k is not body NB + k")
    fill_arm_tables(t, m, sf, dims, nvert)
    # ---- the rigid detection's tables (rigk: the CPU's routine, static sizes)
    fill_rigid_tables(t, m, dims)

    # ---- Mtilde's static pattern (mtk) and the solve's static int block
    var rows_c = List[List[Int]]()
    var rows_k = List[List[Int]]()
    var rows_i = List[List[Int]]()
    for _r in range(nv):
        rows_c.append(List[Int]())
        rows_k.append(List[Int]())
        rows_i.append(List[Int]())
    for r in range(NA):
        for c2 in range(NA):
            rows_c[r].append(c2)
            rows_k[r].append(0)
            rows_i[r].append(r * NA + c2)
    for k in range(nvert):
        var da = NA + 3 * k
        var v = Int(FVSl[k])  # KD holds the shell's vertices
        for r in range(3):
            for c2 in range(3):
                rows_c[da + r].append(da + c2)
                if r == c2:
                    rows_k[da + r].append(1)
                    rows_i[da + r].append(9 * v + 3 * r + r)
                else:
                    rows_k[da + r].append(2)
                    rows_i[da + r].append(9 * v + 3 * max(r, c2) + min(r, c2))
    var VPPl = List[Int32](length=nvert + 1, fill=0)
    var vp = List[List[Int]]()
    for _v in range(nvert):
        vp.append(List[Int]())
    var PABl = List[Int32]()
    for p in range(npair):
        var a = sh0.pair_a[p]
        var b = sh0.pair_b[p]
        PABl.append(Int32(a))
        PABl.append(Int32(b))
        # a pair with a pinned vertex couples no two dofs (`FlexWorld`'s
        # metric: a pinned vertex's block couples to no dof) and adds no
        # shift (its velocity is 0)
        if sb.dofadr[a] < 0 or sb.dofadr[b] < 0:
            continue
        var ka = (sb.dofadr[a] - NA) // 3
        var kb = (sb.dofadr[b] - NA) // 3
        vp[ka].append(2 * p)
        vp[kb].append(2 * p + 1)
        var da = sb.dofadr[a]
        var db = sb.dofadr[b]
        for r in range(3):
            for c2 in range(3):
                rows_c[db + c2].append(da + r)
                rows_k[db + c2].append(3)
                rows_i[db + c2].append(9 * p + 3 * r + c2)
                rows_c[da + r].append(db + c2)
                rows_k[da + r].append(3)
                rows_i[da + r].append(9 * p + 3 * r + c2)
    var RPl = List[Int32](length=nv + 1, fill=0)
    var SKl = List[Int32]()
    var SIl = List[Int32]()
    var COLl = List[Int]()
    for r in range(nv):
        var n2 = len(rows_c[r])
        var order = List[Int]()
        for q in range(n2):
            order.append(q)
        for q in range(1, n2):
            var tq = order[q]
            var u = q
            while u > 0 and rows_c[r][order[u - 1]] > rows_c[r][tq]:
                order[u] = order[u - 1]
                u -= 1
            order[u] = tq
        for q in range(n2):
            if q > 0 and rows_c[r][order[q]] == rows_c[r][order[q - 1]]:
                raise Error("towel gpu: a repeated (row, col) in Mtilde's pattern")
            COLl.append(rows_c[r][order[q]])
            SKl.append(Int32(rows_k[r][order[q]]))
            SIl.append(Int32(rows_i[r][order[q]]))
        RPl[r + 1] = Int32(len(COLl))
    var nnz = len(COLl)
    t.caps = towel_caps(n, nt) if nshell == 1 else towel_caps_shells(n, nt)
    # several shells: their contacts couple vertices this order (Mtilde's
    # alone) knows nothing of, and on two stacked towels it fills more
    # than the model's order (RTX 5090: 395 tiles at peak, not 245; the
    # factor 2.8x slower while folding): the model's order there. And one
    # lying on another couples their dofs, which lie far apart (shell by
    # shell), and the factor fills between them: the whole lower triangle
    # (a small scene's; a large one needs a reordering)
    var st = solve_tables(RPl, COLl, nv, t.caps.mc, TOWEL_ORDER == 1 and nshell == 1, nshell > 1)
    t.nl = st.nl
    for v in range(nvert):
        VPPl[v + 1] = VPPl[v] + Int32(len(vp[v]))
    var VPLl = List[Int32]()
    for v in range(nvert):
        for q in range(len(vp[v])):
            VPLl.append(Int32(vp[v][q]))
    var VDAl = List[Int32]()
    for v in range(n):
        VDAl.append(Int32(sb.dofadr[v]))
    t.tcap = st.tcap
    t.nnz = nnz
    t.RPl = RPl^
    t.SKl = SKl^
    t.SIl = SIl^
    t.VPPl = VPPl^
    t.VPLl = VPLl^
    t.VDAl = VDAl^
    t.PABl = PABl^
    t.PIS = st.PIS.copy()
    t.tol = Float64(m.meta.data[MODEL_META_IDX_SOLVER_TOLERANCE])
    t.lstol = Float64(m.meta.data[MODEL_META_IDX_LS_TOLERANCE])
    t.niter = Int(Float64(m.meta.data[MODEL_META_IDX_SOLVER_ITERATIONS]))
    t.lsiter = Int(Float64(m.meta.data[MODEL_META_IDX_LS_ITERATIONS]))
    t.wsf = 0 if Float64(m.meta.data[MODEL_META_IDX_WARMSTART_DISABLED]) != 0.0 else 1

    # ---- the env: the reset state (`e`'s Data), the task's keypoints, the reward's tables
    for i in range(nq):
        t.SX0l.append(Float64(e.d.qpos.data[i]))
    for i in range(nv):
        t.SX0l.append(Float64(e.d.qvel.data[i]))
    for i in range(n):
        t.QAl.append(Int32(sb.qadr[i]))
    # V0: the rest positions (the reset state's) the task reads, the first
    # shell's (`e.v0`); past it, the other shells' at the reset state
    for q in range(3 * n):
        t.VT0l.append(Float64(sb.vert0[q]))
        if q < len(e.v0):
            t.V0l.append(Float64(e.v0[q]))
        else:
            var qa = sb.qadr[q // 3]
            t.V0l.append(Float64(sb.vert0[q]) + (Float64(e.d.qpos.data[qa + q % 3]) if qa >= 0 else 0.0))
    for c in range(len(e.kp)):
        t.KPl.append(Int32(e.kp[c]))
    t.ctrl_lo = e.ctrl_lo.copy()
    t.ctrl_hi = e.ctrl_hi.copy()
    return t^
