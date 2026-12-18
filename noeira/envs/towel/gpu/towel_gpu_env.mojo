"""A robot and a towel, N worlds stepped together on an NVIDIA GPU:
`TowelEnv` (`noeira/envs/towel/so101_towel_env.mojo`) as a `BatchedEnv`
whose physics step runs entirely on the device. The robot is the SO-101
unless the build names another's sizes (G6d, `config.TOWEL_NB`: the
Panda's, NB 17, NA 9, NU 9, RNG 12); NU is its servo count below.

Same definition as the CPU env: the action (NU values in [-1, 1], clamped,
mapped onto `ctrlrange`, held for `frame_skip` physics steps), the
observation (2 NU + 3 NKP: the NU actuated joints' `qpos` and `qvel`, the
task's NKP keypoints), the reward (the task's; G6e: `TASK`, a
`towel_tasks.TowelTask`, D0's fold by default: the four corners, minus the
fold's stay and miss metrics), the
episode (`max_steps` policy steps, then `done`; `terminated` stays 0), the
reset (arm at `arm_q0`, everything else at `qpos0`, velocities and warm
start 0). One difference: a world whose chain raised a flag (a capacity the
chain's static sizes do not cover, `chain.FL_*`) ends its episode, as the
CPU env ends one whose physics step raised; `flags()` says which.

PER-WORLD PARAMETERS (G6b, `params.mojo`): each world's towel may scale
the scene's Young's modulus, thickness, damping, vertex mass, slide
friction and size (`set_params`, a `TowelParams` a world). A world takes its new
parameters at its next reset, so an episode keeps its own; until then, and
at `TowelParams()`, it is the scene's, bit for bit.

THE STEP is the CPU engine's (`EulerIntegrator`, `DISCRETE=True`, Newton,
elliptic cones, `FlexWorld`), one kernel per stage over every world
(`chain.mojo` lists them), nothing back to the host between steps. The
state is float64 on the device in every build; the chain's arithmetic is
float32 by default and float64 when built with `-D NOEIRA_TOWEL_F64`
(`config.mojo`). The observation and the reward are computed from the
float64 state and handed to the driver in the framework's `DT`; their
float64 values stay readable (`obs64`, `reward64`).

THE SCENE is the SO-101 and one towel (`tests/physics3d/d0_fold_ref.py`'s
`scene_xml`; D0's is 15x15) of any resolution and size whose dofs the
solve's shared column bitsets hold (`newton.NTLMAX` tiles of 32: about
45x45). The self-collision stages the triangles in shared memory up to
about 1,200 (an RTX 5090), past that in a global scratch by block. The
buffers and the contact caps are sized from the scene (`tables.towel_caps`,
`tables.towel_tile_cap`); `tables.build_towel_tables` raises on a scene of
another shape.

MEMORY. The self-collision's and the solve's scratch (the EPA workspaces,
the Hessian's tiles, `tcap` a block) belong to a fixed pool of
`pool_blocks` thread blocks that take worlds from an atomic counter, so
they do not grow with the worlds. At D0, 4,096 worlds fit a 32 GB RTX 5090
in float32 (`nvidia-smi` peaked at 19.9 GB over a process that built
1,024, 2,048 and 4,096 worlds in turn, with a dense Hessian a block); the
largest single buffer is the rigid detection's CCD workspace (`WSR`,
`COLL_CCD_LANES` rows a world).

Gated against `So101TowelEnv` in `tests/envs/towel/test_towel_gpu_env.mojo`.
"""

from max.gpu.host import DeviceContext, DeviceBuffer, DeviceAttribute, FuncAttribute
from max.gpu.memory import AddressSpace

from noeira.nn.constants import DT
from noeira.nn.core.target_storage import require_ctx
from noeira.deep_agents.training.batched_env import BatchedEnv
from noeira.envs.towel.so101_towel_env import TowelEnv
from noeira.envs.towel.towel_tasks import TowelTask, FoldTask
from noeira.physics3d.collision.ccd_workspace import CCD_WS_SIZE, COLL_CCD_LANES
from noeira.physics3d.collision.broadphase_sap import _hf_len
from noeira.physics3d.gpu.constants import CONTACT_SIZE, METADATA_SIZE
from .config import TOWEL_GDT, TOWEL_NP, TOWEL_PROFILE, TOWEL_NU, TOWEL_DYN_ORDER
from std.time import perf_counter_ns
from std.sys import get_defined_int
from . import shell as g2m
from . import flex_contacts as g4m
from . import newton as nwm
from . import arm_rows as g5k
from .chain import geomk, rig_detect, rig_check, RSTAGE, conk, packk, integk, RCMAX, NST, TPBG, P_GEOM, P_SELF, P_PAIRS, P_ROWS, P_ACTIVE, P_TILES
from .env_kernels import actk, resetk, obsk, ETPB, OBS_STEP, OBS_RESET_ALL, OBS_RESET_DONE
from .tables import TowelTables, TowelCaps, build_towel_tables
from .order import ordk, TPBO
from .params import TowelParams, NPW, pack_params

comptime GDT = TOWEL_GDT
comptime F = Scalar[GDT]
comptime PD = Pointer[Scalar[DT], MutAnyOrigin]
comptime PXX = Pointer[Float64, MutAnyOrigin]
comptime PII = Pointer[Int32, MutAnyOrigin]
comptime PFF = Pointer[F, MutAnyOrigin]


def _ib(ctx: DeviceContext[], l: List[Int32]) raises -> DeviceBuffer[DType.int32]:
    var b = ctx.enqueue_create_buffer[DType.int32](max(len(l), 1))
    with b.map_to_host() as hb:
        for k in range(len(l)):
            hb[k] = l[k]
    return b^


def _xb(ctx: DeviceContext[], l: List[Float64]) raises -> DeviceBuffer[DType.float64]:
    var b = ctx.enqueue_create_buffer[DType.float64](max(len(l), 1))
    with b.map_to_host() as hb:
        for k in range(len(l)):
            hb[k] = l[k]
    return b^


def _fb(ctx: DeviceContext[], l: List[Float64]) raises -> DeviceBuffer[GDT]:
    var b = ctx.enqueue_create_buffer[GDT](max(len(l), 1))
    with b.map_to_host() as hb:
        for k in range(len(l)):
            hb[k] = F(l[k])
        if len(l) == 0:
            hb[0] = F(0)
    return b^


comptime NPROF = 12  # the physics step's kernels, in order (`prof_names`)


def prof_names() -> List[String]:
    """The kernels `So101TowelBatchedGpuEnv.profile` times, in its order."""
    return ["g2k", "armk", "geomk", "g4k", "g4s", "rigk", "conk", "rowk", "mtk", "packk", "newton", "integk"]


struct So101TowelBatchedGpuEnv[TASK: TowelTask = FoldTask](BatchedEnv):
    """See the module's docstring. `BATCH` in the trait's methods must be
    the `n_envs` the env was built with. TASK: what the env observes of the
    towel and what it rewards (`towel_tasks.mojo`, G6e; D0's fold by
    default), the CPU env's own."""

    comptime ENV_TARGET: StaticString = "gpu"
    comptime OBS_DIM: Int = 2 * TOWEL_NU + 3 * Self.TASK.NKP
    comptime ACT_DIM: Int = TOWEL_NU

    # sizes and the env's settings
    var n_envs: Int
    var pool_blocks: Int
    var pool4: Int  # the self kernel's blocks (`g4s_pool`): its per-thread workspace is large
    var frame_skip: Int
    var max_steps: Int
    var nq: Int
    var nv: Int
    var n: Int
    var nshell: Int  # the scene's shells (G6e3b: `tables._merged_shell`)
    var nphys: Int  # physics steps since every world was reset (`order.ordk`'s period)
    var ntask: Int  # the vertices the task reads (the first shell's)
    var npair: Int
    var nvert: Int
    var nwk: Int
    var xsw: Int
    var scw: Int
    var ow2: Int
    var nnz: Int
    var nbody: Int
    var caps: TowelCaps
    var nl: nwm.NL
    var tcap: Int
    var prof: List[Int]  # `-D NOEIRA_TOWEL_PROFILE`: ns by kernel (`prof_names`), then the steps
    var prof_t: Int
    var smem4: Int  # g4s's staging, in shared memory if it fits (`g4s_shared`)
    var g4s_shared: Bool
    var h: Float64
    var cen: List[Float64]  # the first shell's centre (`tables.TowelTables.cx`)
    var tol: Float64
    var lstol: Float64
    var niter: Int
    var lsiter: Int
    var wsf: Int
    # the driver's slabs (DT)
    var _obs: DeviceBuffer[DT]
    var _action: DeviceBuffer[DT]
    var _reward: DeviceBuffer[DT]
    var _done: DeviceBuffer[DT]
    var _terminated: DeviceBuffer[DT]
    # the env's own
    var obs64: DeviceBuffer[DType.float64]
    var reward64: DeviceBuffer[DType.float64]
    var steps: DeviceBuffer[DType.int32]
    var flag: DeviceBuffer[DType.int32]
    var SX0: DeviceBuffer[DType.float64]
    var VT0: DeviceBuffer[DType.float64]
    var QA: DeviceBuffer[DType.int32]
    var V0: DeviceBuffer[DType.float64]
    var KP: DeviceBuffer[DType.int32]  # the task's keypoints
    var LO: DeviceBuffer[DType.float64]
    var HI: DeviceBuffer[DType.float64]
    # the state: float64, its copy in GDT, the float64 qpos, the ctrl
    var SX: DeviceBuffer[DType.float64]
    var ST: DeviceBuffer[GDT]
    var QP: DeviceBuffer[DType.float64]
    var CT: DeviceBuffer[DType.float64]
    var STAT: DeviceBuffer[DType.int32]
    var CNT: DeviceBuffer[DType.int32]
    # the shell
    var TI2: DeviceBuffer[DType.int32]
    var TF2: DeviceBuffer[GDT]
    var X02: DeviceBuffer[DType.float64]
    var XS2: DeviceBuffer[DType.float64]
    var SC2: DeviceBuffer[GDT]
    var OB2: DeviceBuffer[GDT]
    # the arm
    var MB: DeviceBuffer[GDT]
    var AI: DeviceBuffer[DType.int32]
    var VM: DeviceBuffer[GDT]
    var AWS: DeviceBuffer[GDT]
    var AWI: DeviceBuffer[DType.int32]
    var OUTA: DeviceBuffer[GDT]
    # the shell's contacts
    var TI4: DeviceBuffer[DType.int32]
    var TF4: DeviceBuffer[DType.float64]
    var X04: DeviceBuffer[DType.float64]
    var GP: DeviceBuffer[DType.float64]
    var XS4: DeviceBuffer[DType.float64]
    var CN: DeviceBuffer[DType.int32]
    var OUT4: DeviceBuffer[DType.float64]
    var OI: DeviceBuffer[DType.int32]
    var VAL: DeviceBuffer[DType.float32]
    var RK: DeviceBuffer[DType.int32]
    var PC: DeviceBuffer[DType.int32]
    var PR: DeviceBuffer[DType.int32]
    var WS: DeviceBuffer[GDT]
    var GST: DeviceBuffer[DType.float64]
    var MESH: DeviceBuffer[GDT]
    var SR4: DeviceBuffer[GDT]
    var SOUT: DeviceBuffer[DType.float64]
    var SOI: DeviceBuffer[DType.int32]
    # the glue
    var GTY: DeviceBuffer[DType.int32]
    var GB: DeviceBuffer[DType.int32]
    var GL: DeviceBuffer[DType.float64]
    var PAR: DeviceBuffer[DType.float64]
    var FMX: DeviceBuffer[DType.float64]
    var SHM: DeviceBuffer[DType.float64]  # the shells' table (`params.NSHM` a shell)
    var VSH: DeviceBuffer[DType.int32]  # each vertex's shell
    var ESH: DeviceBuffer[DType.int32]  # each triangle's shell
    # the worlds' physical parameters (`params.mojo`): their own, the pending
    var PW: DeviceBuffer[DType.float64]
    var PWN: DeviceBuffer[DType.float64]
    var ELM: DeviceBuffer[DType.int32]
    var VBD: DeviceBuffer[DType.int32]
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
    var VPP: DeviceBuffer[DType.int32]
    var VPL: DeviceBuffer[DType.int32]
    var VDA: DeviceBuffer[DType.int32]
    var FVS: DeviceBuffer[DType.int32]  # free vertex k's shell vertex (G6e: pins)
    var PAB: DeviceBuffer[DType.int32]
    var GK: DeviceBuffer[DType.int64]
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
        out self,
        ctx: DeviceContext[],
        n_envs: Int,
        scene: String,
        arm_q0: List[Float64],
        frame_skip: Int,
        max_steps: Int,
        pool_blocks: Int = 680,
        asset_dir: String = String("."),
    ) raises:
        """`n_envs` worlds of `scene` (see the module's docstring), every one
        at the reset state. `pool_blocks`: the thread blocks the
        self-collision and the solve run on (680 = four per SM on an RTX
        5090; at most `n_envs` are used)."""
        if n_envs < 1 or pool_blocks < 1:
            raise Error("So101TowelBatchedGpuEnv: n_envs and pool_blocks must be at least 1")
        var e = TowelEnv[TOWEL_NU, Self.TASK](scene, arm_q0, frame_skip, max_steps, asset_dir)
        var t = build_towel_tables(e)
        var nw = n_envs
        var NB4 = min(nw, pool_blocks)
        self.n_envs = nw
        self.pool_blocks = NB4
        # the self kernel's threads: as many as `pool_blocks` blocks of 64
        # (its EPA workspace, `CCD_WS_SIZE` a thread, is 1 GB in float32
        # at 680 x 64); `-D NOEIRA_TOWEL_G4S_POOL=<blocks>` sets them
        comptime G4S_POOL = get_defined_int["NOEIRA_TOWEL_G4S_POOL", 0]()
        var NB4S = min(nw, G4S_POOL if G4S_POOL > 0 else max(1, pool_blocks * 64 // g4m.TPBS))
        self.pool4 = NB4S
        self.frame_skip = frame_skip
        self.max_steps = max_steps
        self.nq = t.nq
        self.nv = t.nv
        self.n = t.n
        self.nshell = t.nshell
        self.nphys = 0
        self.ntask = t.ntask
        self.npair = t.npair
        self.nvert = t.nvert
        self.nwk = t.nwk
        self.xsw = t.xsw
        self.scw = t.scw
        self.ow2 = t.ow2
        self.nnz = t.nnz
        self.nbody = t.nbody
        self.caps = t.caps
        self.nl = t.nl
        self.tcap = t.tcap
        self.prof = List[Int](length=NPROF + 1, fill=0)
        self.prof_t = 0
        self.smem4 = g4m.g4s_smem_bytes(t.nt)
        self.g4s_shared = self.smem4 <= ctx.device().get_attribute(DeviceAttribute.MAX_SHARED_MEMORY_PER_BLOCK_OPTIN) - 4096
        self.h = t.h
        self.cen = [t.cx, t.cy, t.cz]
        self.tol = t.tol
        self.lstol = t.lstol
        self.niter = t.niter
        self.lsiter = t.lsiter
        self.wsf = t.wsf
        var nq = t.nq
        var nv = t.nv
        var n = t.n
        var nt = t.nt
        var snw = nq + nv
        var NU = g5k.NU

        self._obs = ctx.enqueue_create_buffer[DT](nw * Self.OBS_DIM)
        self._action = ctx.enqueue_create_buffer[DT](nw * Self.ACT_DIM)
        self._reward = ctx.enqueue_create_buffer[DT](nw)
        self._done = ctx.enqueue_create_buffer[DT](nw)
        self._terminated = ctx.enqueue_create_buffer[DT](nw)
        self._obs.enqueue_fill(Scalar[DT](0))
        self._action.enqueue_fill(Scalar[DT](0))
        self._reward.enqueue_fill(Scalar[DT](0))
        self._done.enqueue_fill(Scalar[DT](0))
        self._terminated.enqueue_fill(Scalar[DT](0))
        self.obs64 = ctx.enqueue_create_buffer[DType.float64](nw * Self.OBS_DIM)
        self.reward64 = ctx.enqueue_create_buffer[DType.float64](nw)
        self.obs64.enqueue_fill(0.0)
        self.reward64.enqueue_fill(0.0)
        self.steps = ctx.enqueue_create_buffer[DType.int32](nw)
        self.flag = ctx.enqueue_create_buffer[DType.int32](nw)
        self.steps.enqueue_fill(0)
        self.flag.enqueue_fill(0)
        self.SX0 = _xb(ctx, t.SX0l)
        self.VT0 = _xb(ctx, t.VT0l)
        self.QA = _ib(ctx, t.QAl)
        self.V0 = _xb(ctx, t.V0l)
        self.KP = _ib(ctx, t.KPl)
        self.LO = _xb(ctx, t.ctrl_lo)
        self.HI = _xb(ctx, t.ctrl_hi)

        self.SX = ctx.enqueue_create_buffer[DType.float64](nw * snw)
        self.ST = ctx.enqueue_create_buffer[GDT](nw * snw)
        self.QP = ctx.enqueue_create_buffer[DType.float64](nw * nq)
        self.CT = ctx.enqueue_create_buffer[DType.float64](nw * NU)
        self.CT.enqueue_fill(0.0)
        self.STAT = ctx.enqueue_create_buffer[DType.int32](nw * NST)
        self.STAT.enqueue_fill(0)
        self.CNT = ctx.enqueue_create_buffer[DType.int32](2)
        self.CNT.enqueue_fill(0)

        self.TI2 = _ib(ctx, t.TI2l)
        self.TF2 = _fb(ctx, t.TF2l)
        self.X02 = _xb(ctx, t.X02l)
        self.XS2 = ctx.enqueue_create_buffer[DType.float64](nw * 3 * n)
        self.SC2 = ctx.enqueue_create_buffer[GDT](nw * t.scw)
        self.OB2 = ctx.enqueue_create_buffer[GDT](nw * t.ow2)

        self.MB = _fb(ctx, t.MBl)
        self.AI = _ib(ctx, t.AIl)
        self.VM = _fb(ctx, t.VMl)
        self.AWS = ctx.enqueue_create_buffer[GDT](nw * g5k.AW)
        self.AWI = ctx.enqueue_create_buffer[DType.int32](nw * g5k.AWI)
        self.OUTA = ctx.enqueue_create_buffer[GDT](nw * (g5k.AW + 4 * nv))
        self.AWS.enqueue_fill(F(0))
        self.AWI.enqueue_fill(0)
        self.OUTA.enqueue_fill(F(0))

        self.TI4 = _ib(ctx, t.TI4l)
        self.TF4 = _xb(ctx, t.TF4l)
        self.X04 = _xb(ctx, t.X04l)
        self.GP = ctx.enqueue_create_buffer[DType.float64](nw * t.nwk * g4m.NP)
        self.XS4 = ctx.enqueue_create_buffer[DType.float64](nw * t.xsw)
        self.CN = ctx.enqueue_create_buffer[DType.int32](nw * t.ni)
        var caps = t.caps
        var nl = t.nl
        self.OUT4 = ctx.enqueue_create_buffer[DType.float64](nw * caps.maxc * g4m.REC)
        self.OI = ctx.enqueue_create_buffer[DType.int32](nw * g4m.NFLAG)
        var n2 = 2 * nt
        self.VAL = ctx.enqueue_create_buffer[DType.float32](NB4S * n2)
        self.RK = ctx.enqueue_create_buffer[DType.int32](NB4S * n2)
        self.PC = ctx.enqueue_create_buffer[DType.int32](NB4S * n2)
        self.PR = ctx.enqueue_create_buffer[DType.int32](NB4S * caps.maxp * 2)
        self.WS = ctx.enqueue_create_buffer[GDT](NB4S * g4m.TPBS * CCD_WS_SIZE)
        self.GST = ctx.enqueue_create_buffer[DType.float64](1 if self.g4s_shared else NB4S * (self.smem4 // 8))
        self.WS.enqueue_fill(F(0))
        self.MESH = ctx.enqueue_create_buffer[GDT](8)
        with self.MESH.map_to_host() as hb:
            for k in range(8):
                hb[k] = F(0)
            hb[3] = F(-1)
        self.SR4 = ctx.enqueue_create_buffer[GDT](NB4S * caps.maxp * 8)
        self.SOUT = ctx.enqueue_create_buffer[DType.float64](nw * caps.maxs * g4m.REC2)
        self.SOI = ctx.enqueue_create_buffer[DType.int32](nw * g4m.NFLAG)

        self.GTY = _ib(ctx, t.GTYl)
        self.GB = _ib(ctx, t.GBl)
        self.GL = _xb(ctx, t.GLl)
        self.PAR = _xb(ctx, t.PARl)
        self.FMX = _xb(ctx, t.FMXl)
        self.SHM = _xb(ctx, t.SHMl)
        self.VSH = _ib(ctx, t.VSHl)
        self.ESH = _ib(ctx, t.ESHl)
        var pw0 = pack_params(TowelParams(), t.cx, t.cy, t.cz)
        self.PW = ctx.enqueue_create_buffer[DType.float64](nw * NPW)
        self.PWN = ctx.enqueue_create_buffer[DType.float64](nw * NPW)
        with self.PWN.map_to_host() as hb:
            for w in range(nw):
                for k in range(NPW):
                    hb[w * NPW + k] = pw0[k]
        with self.PW.map_to_host() as hb:
            for w in range(nw):
                for k in range(NPW):
                    hb[w * NPW + k] = pw0[k]
        self.ELM = _ib(ctx, t.ELMl)
        self.VBD = _ib(ctx, t.VBDl)
        self.CF = ctx.enqueue_create_buffer[GDT](nw * caps.cmax * CONTACT_SIZE)
        self.CS = ctx.enqueue_create_buffer[DType.int32](nw * caps.cmax * g5k.CSS)
        self.CW = ctx.enqueue_create_buffer[GDT](nw * caps.cmax * g5k.CWS)
        self.NCW = ctx.enqueue_create_buffer[DType.int32](nw)
        self.BT = _ib(ctx, t.BTl)
        self.IW = _fb(ctx, t.IWl)
        self.OR = ctx.enqueue_create_buffer[GDT](nw * caps.cmax * g5k.ORC)
        self.OS = ctx.enqueue_create_buffer[GDT](nw * g5k.ORS)
        self.RP = _ib(ctx, t.RPl)
        self.SK = _ib(ctx, t.SKl)
        self.SI = _ib(ctx, t.SIl)
        self.VPP = _ib(ctx, t.VPPl)
        self.VPL = _ib(ctx, t.VPLl)
        self.VDA = _ib(ctx, t.VDAl)
        self.FVS = _ib(ctx, t.FVSl)
        self.PAB = _ib(ctx, t.PABl)
        self.GK = ctx.enqueue_create_buffer[DType.int64](max(len(t.GKl), 1))
        with self.GK.map_to_host() as hb:
            for k in range(len(t.GKl)):
                hb[k] = t.GKl[k]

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
        self.Hb = ctx.enqueue_create_buffer[GDT](NB4 * t.tcap * nwm.TT)
        # per block: the contacts' tile marks (read as cleared), the tiles' slots, the columns' rows
        self.HTb = ctx.enqueue_create_buffer[DType.int32](NB4 * (2 * nl.ntl * nl.ntl + t.tcap))
        self.HTb.enqueue_fill(0)
        self.Vb = ctx.enqueue_create_buffer[GDT](nw * nwm.NVEC * nl.np)
        self.Vb.enqueue_fill(F(0))
        self.Cb = ctx.enqueue_create_buffer[GDT](nw * nl.mc * nwm.CW)
        self.CIb = ctx.enqueue_create_buffer[DType.int32](nw * nl.mc)
        self.SRb = ctx.enqueue_create_buffer[GDT](nw * nwm.NS * 3)
        self.SRIb = ctx.enqueue_create_buffer[DType.int32](nw * nwm.NS)
        self.Ob = ctx.enqueue_create_buffer[DType.int32](nw * nwm.NOUT)
        self.Ob.enqueue_fill(0)
        # the solve's per-phase timers, written only when they are built in
        self.TMb = ctx.enqueue_create_buffer[DType.int64](nw * nwm.NTM if nwm.TIMERS else 1)
        self.TMb.enqueue_fill(0)
        self._reset(ctx, True)
        ctx.synchronize()

    # ── the device step ────────────────────────────────────────────────

    def _reset(mut self, ctx: DeviceContext[], all: Bool) raises:
        """Every world (`all`) or those whose `done` is set back at the reset
        state, and their observation."""
        var nw = self.n_envs
        if all:
            self.nphys = 0
        ctx.enqueue_function[resetk](
            rebind[PD](self._done.unsafe_ptr()), Int64(1 if all else 0),
            rebind[PXX](self.SX0.unsafe_ptr()), rebind[PXX](self.SX.unsafe_ptr()), rebind[PFF](self.ST.unsafe_ptr()),
            rebind[PXX](self.QP.unsafe_ptr()), rebind[PFF](self.pf.unsafe_ptr().unsafe_offset(self.nl.o_qws())),
            rebind[PII](self.steps.unsafe_ptr()), rebind[PII](self.flag.unsafe_ptr()), Int64(self.nq), Int64(self.nv),
            Int64(self.nl.pf()), rebind[PXX](self.PW.unsafe_ptr()), rebind[PXX](self.PWN.unsafe_ptr()),
            grid_dim=nw, block_dim=ETPB)
        self._obs_kernel(ctx, OBS_RESET_ALL if all else OBS_RESET_DONE)

    def _obs_kernel(mut self, ctx: DeviceContext[], mode: Int) raises:
        ctx.enqueue_function[obsk[Self.TASK]](
            rebind[PXX](self.SX.unsafe_ptr()), rebind[PXX](self.VT0.unsafe_ptr()), rebind[PII](self.QA.unsafe_ptr()),
            rebind[PXX](self.V0.unsafe_ptr()), rebind[PII](self.KP.unsafe_ptr()),
            rebind[PXX](self.obs64.unsafe_ptr()), rebind[PXX](self.reward64.unsafe_ptr()),
            rebind[PD](self._obs.unsafe_ptr()), rebind[PD](self._reward.unsafe_ptr()),
            rebind[PD](self._done.unsafe_ptr()), rebind[PD](self._terminated.unsafe_ptr()),
            rebind[PII](self.steps.unsafe_ptr()), rebind[PII](self.flag.unsafe_ptr()),
            Int64(self.nq), Int64(self.nv), Int64(self.ntask), Int64(self.max_steps), Int64(mode),
            rebind[PXX](self.PW.unsafe_ptr()),
            grid_dim=self.n_envs, block_dim=ETPB)

    def _newton[NPC: Int](mut self, ctx: DeviceContext[]) raises:
        """Every world's solve; `NPC` > 0 is the build's `config.TOWEL_NP`,
        taken when the scene's padded dof count is it."""
        var nw = self.n_envs
        var nl = self.nl
        ctx.enqueue_function[nwm.newton_pool[NPC]](
            rebind[nwm.P](self.pf.unsafe_ptr()), rebind[nwm.PI](self.pi.unsafe_ptr()), Int64(nw),
            rebind[nwm.P](self.Hb.unsafe_ptr()), rebind[nwm.PI](self.HTb.unsafe_ptr()), Int64(self.tcap),
            rebind[nwm.P](self.Vb.unsafe_ptr()),
            rebind[nwm.P](self.Cb.unsafe_ptr()), rebind[nwm.PI](self.CIb.unsafe_ptr()),
            rebind[nwm.P](self.SRb.unsafe_ptr()), rebind[nwm.PI](self.SRIb.unsafe_ptr()),
            rebind[nwm.PI](self.Ob.unsafe_ptr()), rebind[nwm.PL](self.TMb.unsafe_ptr()),
            rebind[nwm.PI](self.CNT.unsafe_ptr().unsafe_offset(1)), Int64(nw), Int64(nl.np), Int64(nl.mtcap), Int64(nl.mc),
            grid_dim=self.pool_blocks, block_dim=nwm.TPB)

    def _mark(mut self, ctx: DeviceContext[], k: Int) raises:
        """`-D NOEIRA_TOWEL_PROFILE`: the wall time since the last mark into
        kernel k's total (k = -1 starts a step); nothing otherwise."""
        comptime if TOWEL_PROFILE:
            ctx.synchronize()
            var now = Int(perf_counter_ns())
            if k >= 0:
                self.prof[k] += now - self.prof_t
            self.prof_t = now

    def profile(self) -> List[Int]:
        """`-D NOEIRA_TOWEL_PROFILE`: ns by kernel (`prof_names`) over the
        physics steps since the env was built, then the steps; zeros
        otherwise."""
        return self.prof.copy()

    def _physics_step(mut self, ctx: DeviceContext[]) raises:
        """One physics step of every world at its held ctrl."""
        var nw = self.n_envs
        var nq = self.nq
        var nv = self.nv
        var n = self.n
        var caps = self.caps
        var nl = self.nl
        self.CNT.enqueue_fill(0)
        self._mark(ctx, -1)
        ctx.enqueue_function[g2m.g2k](
            rebind[g2m.PI](self.TI2.unsafe_ptr()), rebind[g2m.P](self.TF2.unsafe_ptr()),
            rebind[g2m.PX](self.SX.unsafe_ptr()), rebind[g2m.PX](self.X02.unsafe_ptr()),
            rebind[g2m.PX](self.XS2.unsafe_ptr()), Int64(nw),
            rebind[g2m.P](self.SC2.unsafe_ptr()), rebind[g2m.P](self.OB2.unsafe_ptr()), Int64(self.scw), Int64(self.ow2),
            rebind[g2m.PX](self.PW.unsafe_ptr()),
            grid_dim=nw, block_dim=g2m.TPB)
        self._mark(ctx, 0)
        ctx.enqueue_function[g5k.armk](
            rebind[g5k.P](self.MB.unsafe_ptr()), rebind[g5k.PI](self.AI.unsafe_ptr()),
            rebind[g5k.P](self.ST.unsafe_ptr()), rebind[g5k.PX](self.CT.unsafe_ptr()),
            rebind[g5k.P](self.OB2.unsafe_ptr()), rebind[g5k.P](self.VM.unsafe_ptr()),
            rebind[g5k.P](self.AWS.unsafe_ptr()), rebind[g5k.PI](self.AWI.unsafe_ptr()),
            rebind[g5k.P](self.OUTA.unsafe_ptr()),
            Int64(nw), Int64(nq), Int64(nv), Int64(self.nvert), F(self.h),
            rebind[g5k.PX](self.SX.unsafe_ptr()), Int64(self.ow2), rebind[g5k.PX](self.PW.unsafe_ptr()),
            rebind[g5k.PI](self.FVS.unsafe_ptr()), Int64(n),
            grid_dim=nw, block_dim=g5k.TPB)
        self._mark(ctx, 1)
        ctx.enqueue_function[geomk](
            rebind[g5k.P](self.AWS.unsafe_ptr()), rebind[g5k.PI](self.GB.unsafe_ptr()),
            rebind[g5k.PX](self.GL.unsafe_ptr()), rebind[g5k.PX](self.GP.unsafe_ptr()), Int64(self.nwk),
            grid_dim=nw, block_dim=32)
        self._mark(ctx, 2)
        ctx.enqueue_function[g4m.g4k](
            rebind[g4m.PI](self.TI4.unsafe_ptr()), rebind[g4m.PX](self.TF4.unsafe_ptr()),
            rebind[g4m.PX](self.QP.unsafe_ptr()), rebind[g4m.PX](self.X04.unsafe_ptr()),
            rebind[g4m.PX](self.GP.unsafe_ptr()), rebind[g4m.PX](self.XS4.unsafe_ptr()),
            rebind[g4m.PI](self.CN.unsafe_ptr()), rebind[g4m.PX](self.OUT4.unsafe_ptr()),
            rebind[g4m.PI](self.OI.unsafe_ptr()), Int64(nw), Int64(self.xsw), Int64(caps.maxc),
            rebind[g4m.PX](self.PW.unsafe_ptr()),
            grid_dim=nw, block_dim=g4m.TPB)
        self._mark(ctx, 3)
        if self.g4s_shared:
            ctx.enqueue_function[g4m.g4s_pool[AddressSpace.shared]](
                rebind[g4m.PI](self.TI4.unsafe_ptr()), rebind[g4m.PX](self.TF4.unsafe_ptr()),
                rebind[g4m.PX](self.XS4.unsafe_ptr()), rebind[g4m.P32](self.VAL.unsafe_ptr()),
                rebind[g4m.PI](self.RK.unsafe_ptr()), rebind[g4m.PI](self.PC.unsafe_ptr()),
                rebind[g4m.PI](self.PR.unsafe_ptr()), rebind[g4m.P](self.WS.unsafe_ptr()),
                rebind[g4m.P](self.MESH.unsafe_ptr()), rebind[g4m.P](self.SR4.unsafe_ptr()),
                rebind[g4m.PX](self.SOUT.unsafe_ptr()), rebind[g4m.PI](self.SOI.unsafe_ptr()),
                Int64(self.xsw), rebind[g4m.PI](self.CNT.unsafe_ptr()), Int64(nw), Int64(caps.maxp), Int64(caps.maxs),
                rebind[g4m.PX](self.GST.unsafe_ptr()),
                grid_dim=self.pool4, block_dim=g4m.TPBS, shared_mem_bytes=self.smem4,
                func_attribute=FuncAttribute.MAX_DYNAMIC_SHARED_SIZE_BYTES(UInt32(self.smem4)))
        else:
            ctx.enqueue_function[g4m.g4s_pool[AddressSpace.generic]](
                rebind[g4m.PI](self.TI4.unsafe_ptr()), rebind[g4m.PX](self.TF4.unsafe_ptr()),
                rebind[g4m.PX](self.XS4.unsafe_ptr()), rebind[g4m.P32](self.VAL.unsafe_ptr()),
                rebind[g4m.PI](self.RK.unsafe_ptr()), rebind[g4m.PI](self.PC.unsafe_ptr()),
                rebind[g4m.PI](self.PR.unsafe_ptr()), rebind[g4m.P](self.WS.unsafe_ptr()),
                rebind[g4m.P](self.MESH.unsafe_ptr()), rebind[g4m.P](self.SR4.unsafe_ptr()),
                rebind[g4m.PX](self.SOUT.unsafe_ptr()), rebind[g4m.PI](self.SOI.unsafe_ptr()),
                Int64(self.xsw), rebind[g4m.PI](self.CNT.unsafe_ptr()), Int64(nw), Int64(caps.maxp), Int64(caps.maxs),
                rebind[g4m.PX](self.GST.unsafe_ptr()),
                grid_dim=self.pool4, block_dim=g4m.TPBS)
        self._mark(ctx, 4)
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
        self._mark(ctx, 5)
        ctx.enqueue_function[conk](
            rebind[g5k.PX](self.OUT4.unsafe_ptr()), rebind[g5k.PI](self.OI.unsafe_ptr()),
            rebind[g5k.PX](self.SOUT.unsafe_ptr()), rebind[g5k.PI](self.SOI.unsafe_ptr()),
            rebind[g5k.PI](self.GTY.unsafe_ptr()), rebind[g5k.PI](self.VBD.unsafe_ptr()),
            rebind[g5k.PI](self.ELM.unsafe_ptr()), rebind[g5k.PX](self.PAR.unsafe_ptr()),
            rebind[g5k.P](self.CF.unsafe_ptr()), rebind[g5k.PI](self.CS.unsafe_ptr()),
            rebind[g5k.P](self.CW.unsafe_ptr()), rebind[g5k.PI](self.NCW.unsafe_ptr()),
            rebind[g5k.PI](self.STAT.unsafe_ptr()), Int64(0), Int64(1), Int64(self.nwk),
            rebind[g5k.P](self.RC.unsafe_ptr()), rebind[g5k.P](self.SM.unsafe_ptr()),
            rebind[Pointer[Int64, MutAnyOrigin]](self.GK.unsafe_ptr()),
            Int64(caps.cmax), Int64(caps.maxc), Int64(caps.maxs),
            rebind[g5k.PX](self.PW.unsafe_ptr()), rebind[g5k.PX](self.FMX.unsafe_ptr()),
            rebind[g5k.PI](self.ESH.unsafe_ptr()), rebind[g5k.PI](self.VSH.unsafe_ptr()), Int64(self.nshell),
            grid_dim=nw, block_dim=TPBG)
        self._mark(ctx, 6)
        ctx.enqueue_function[g5k.rowk](
            rebind[g5k.P](self.MB.unsafe_ptr()), rebind[g5k.P](self.CF.unsafe_ptr()),
            rebind[g5k.PI](self.CS.unsafe_ptr()), rebind[g5k.P](self.CW.unsafe_ptr()),
            rebind[g5k.PI](self.NCW.unsafe_ptr()), rebind[g5k.PI](self.BT.unsafe_ptr()),
            rebind[g5k.P](self.IW.unsafe_ptr()), rebind[g5k.P](self.VM.unsafe_ptr()),
            rebind[g5k.P](self.ST.unsafe_ptr()), rebind[g5k.P](self.AWS.unsafe_ptr()),
            rebind[g5k.P](self.OR.unsafe_ptr()), rebind[g5k.P](self.OS.unsafe_ptr()),
            Int64(nq), Int64(nv), Int64(caps.cmax), Int64(self.nbody), rebind[g5k.PX](self.PW.unsafe_ptr()),
            grid_dim=nw, block_dim=g5k.TPB)
        self._mark(ctx, 7)
        ctx.enqueue_function[g5k.mtk](
            rebind[g5k.PI](self.RP.unsafe_ptr()), rebind[g5k.PI](self.SK.unsafe_ptr()),
            rebind[g5k.PI](self.SI.unsafe_ptr()),
            rebind[g5k.P](self.OB2.unsafe_ptr().unsafe_offset(6 * n)), rebind[g5k.P](self.OB2.unsafe_ptr().unsafe_offset(15 * n)),
            rebind[g5k.P](self.AWS.unsafe_ptr()), rebind[g5k.P](self.OUTA.unsafe_ptr()),
            rebind[g5k.P](self.ST.unsafe_ptr()),
            rebind[g5k.PI](self.VPP.unsafe_ptr()), rebind[g5k.PI](self.VPL.unsafe_ptr()),
            rebind[g5k.PI](self.VDA.unsafe_ptr()), rebind[g5k.PI](self.PAB.unsafe_ptr()),
            rebind[g5k.P](self.pf.unsafe_ptr().unsafe_offset(nl.o_mtv())), rebind[g5k.P](self.pf.unsafe_ptr().unsafe_offset(nl.o_fsm())),
            Int64(nq), Int64(nv), Int64(self.nvert), Int64(self.npair), Int64(self.nnz),
            F(self.h), rebind[g5k.PX](self.PW.unsafe_ptr()), Int64(self.ow2), Int64(nl.pf()), Int64(nl.pf()),
            rebind[g5k.PI](self.FVS.unsafe_ptr()),
            rebind[g5k.PX](self.SHM.unsafe_ptr()), rebind[g5k.PI](self.VSH.unsafe_ptr()),
            grid_dim=nw, block_dim=g5k.TPB)
        self._mark(ctx, 8)
        ctx.enqueue_function[packk](
            rebind[g5k.P](self.OR.unsafe_ptr()), rebind[g5k.P](self.OS.unsafe_ptr()),
            rebind[g5k.PI](self.NCW.unsafe_ptr()), rebind[g5k.P](self.AWS.unsafe_ptr()),
            rebind[g5k.P](self.OUTA.unsafe_ptr()), rebind[g5k.P](self.pf.unsafe_ptr()),
            rebind[g5k.PI](self.pi.unsafe_ptr()), rebind[g5k.PI](self.STAT.unsafe_ptr()),
            Int64(0), Int64(1), Int64(nv),
            F(self.tol), F(self.lstol), Int64(self.niter), Int64(self.lsiter), Int64(self.wsf),
            Int64(caps.cmax), Int64(nl.np), Int64(nl.mtcap), Int64(nl.mc),
            grid_dim=nw, block_dim=TPBG)
        comptime if TOWEL_DYN_ORDER > 0:
            if self.nshell > 1 and self.nphys % TOWEL_DYN_ORDER == 0:
                ctx.enqueue_function[ordk](
                    rebind[g5k.PI](self.pi.unsafe_ptr()), Int64(nl.np), Int64(nl.mtcap), Int64(nl.mc),
                    grid_dim=nw, block_dim=TPBO)
        self.nphys += 1
        self._mark(ctx, 9)
        comptime if TOWEL_NP > 0:
            if nl.np == TOWEL_NP:
                self._newton[TOWEL_NP](ctx)
            else:
                self._newton[0](ctx)
        else:
            self._newton[0](ctx)
        self._mark(ctx, 10)
        ctx.enqueue_function[integk](
            rebind[g5k.P](self.Vb.unsafe_ptr()), rebind[g5k.P](self.pf.unsafe_ptr()),
            rebind[g5k.PX](self.SX.unsafe_ptr()), rebind[g5k.P](self.ST.unsafe_ptr()),
            rebind[g5k.PX](self.QP.unsafe_ptr()), rebind[g5k.PI](self.flag.unsafe_ptr()),
            rebind[g5k.PI](self.Ob.unsafe_ptr()), rebind[g5k.PI](self.STAT.unsafe_ptr()),
            Int64(nq), Int64(nv), self.h, Int64(0), Int64(1), Int64(nl.np), Int64(nl.mtcap), Int64(nl.mc),
            grid_dim=nw, block_dim=TPBG)
        self._mark(ctx, 11)
        comptime if TOWEL_PROFILE:
            self.prof[NPROF] += 1

    # ── per-world parameters ───────────────────────────────────────────

    def set_params(mut self, ctx: DeviceContext[], params: List[TowelParams]) raises:
        """Each world's physical parameters (`params.mojo`), one a world,
        taken by the world at its next reset (`reset_batch`, or
        `selective_reset_batch` once its episode is done)."""
        var nw = self.n_envs
        if len(params) != nw:
            raise Error("So101TowelBatchedGpuEnv.set_params: one TowelParams a world")
        for w in range(nw):
            params[w].check()
        ctx.synchronize()
        with self.PWN.map_to_host() as hb:
            for w in range(nw):
                var o = pack_params(params[w], self.cen[0], self.cen[1], self.cen[2])
                for k in range(NPW):
                    hb[w * NPW + k] = o[k]

    def params_host(self, ctx: DeviceContext[]) raises -> List[Float64]:
        """The worlds' current parameter slots (`NPW` a world, `params.mojo`)."""
        var out = List[Float64](length=self.n_envs * NPW, fill=0.0)
        ctx.synchronize()
        with self.PW.map_to_host() as hb:
            for k in range(self.n_envs * NPW):
                out[k] = hb[k]
        return out^

    # ── BatchedEnv ─────────────────────────────────────────────────────

    def _check_batch[BATCH: Int](self) raises:
        if BATCH != self.n_envs:
            raise Error("So101TowelBatchedGpuEnv: BATCH must be the env's n_envs")

    def reset_batch[
        BATCH: Int
    ](mut self, ctx: Optional[DeviceContext[]], rng_seed: UInt64,) raises:
        """Every world at the reset state (deterministic: `rng_seed` unused)."""
        self._check_batch[BATCH]()
        var c = require_ctx["So101TowelBatchedGpuEnv.reset_batch"](ctx)
        self._reset(c, True)

    def step_batch[
        BATCH: Int
    ](mut self, ctx: Optional[DeviceContext[]], rng_seed: UInt64,) raises:
        """One policy step of every world: the action slab's targets held for
        `frame_skip` physics steps, then obs, reward, done."""
        self._check_batch[BATCH]()
        var c = require_ctx["So101TowelBatchedGpuEnv.step_batch"](ctx)
        c.enqueue_function[actk](
            rebind[PD](self._action.unsafe_ptr()), rebind[PXX](self.LO.unsafe_ptr()), rebind[PXX](self.HI.unsafe_ptr()),
            rebind[PXX](self.CT.unsafe_ptr()), Int64(g5k.NU), grid_dim=self.n_envs, block_dim=32)
        for _ in range(self.frame_skip):
            self._physics_step(c)
        self._obs_kernel(c, OBS_STEP)

    def selective_reset_batch[
        BATCH: Int
    ](mut self, ctx: Optional[DeviceContext[]], rng_seed: UInt64,) raises:
        """The worlds whose `done` is set at the reset state, their obs
        refreshed; `done` and the reward are left as the step wrote them."""
        self._check_batch[BATCH]()
        var c = require_ctx["So101TowelBatchedGpuEnv.selective_reset_batch"](ctx)
        self._reset(c, False)

    def obs_ptr(self) -> Pointer[Scalar[DT], MutAnyOrigin]:
        return rebind[PD](self._obs.unsafe_ptr())

    def action_ptr(self) -> Pointer[Scalar[DT], MutAnyOrigin]:
        return rebind[PD](self._action.unsafe_ptr())

    def reward_ptr(self) -> Pointer[Scalar[DT], MutAnyOrigin]:
        return rebind[PD](self._reward.unsafe_ptr())

    def done_ptr(self) -> Pointer[Scalar[DT], MutAnyOrigin]:
        return rebind[PD](self._done.unsafe_ptr())

    def terminated_ptr(self) -> Pointer[Scalar[DT], MutAnyOrigin]:
        return rebind[PD](self._terminated.unsafe_ptr())

    # ── host access ────────────────────────────────────────────────────

    def load_states(
        mut self, ctx: DeviceContext[], states: List[Float64], warm_starts: List[Float64], steps: List[Int],
    ) raises:
        """Every world at a given state, for tests and benches: `states` is
        [n_envs, nq + nv] (`qpos` then `qvel`, float64), `warm_starts`
        [n_envs, nv] (the solver's warm start, `qacc_warmstart`), `steps`
        [n_envs] the policy steps the episode has already taken (the time
        limit counts from it). The flags are cleared and the observation
        refreshed; the state is not checked."""
        var nw = self.n_envs
        var snw = self.nq + self.nv
        if len(states) != nw * snw or len(warm_starts) != nw * self.nv or len(steps) != nw:
            raise Error("So101TowelBatchedGpuEnv.load_states: wrong sizes")
        self.nphys = 0  # every world moved: the order is rebuilt at the next step
        ctx.synchronize()
        with self.SX.map_to_host() as hb:
            for k in range(nw * snw):
                hb[k] = states[k]
        with self.ST.map_to_host() as hb:
            for k in range(nw * snw):
                hb[k] = F(states[k])
        with self.QP.map_to_host() as hb:
            for w in range(nw):
                for i in range(self.nq):
                    hb[w * self.nq + i] = states[w * snw + i]
        with self.pf.map_to_host() as hb:
            for w in range(nw):
                for i in range(self.nv):
                    hb[w * self.nl.pf() + self.nl.o_qws() + i] = F(warm_starts[w * self.nv + i])
        with self.steps.map_to_host() as hb:
            for w in range(nw):
                hb[w] = Int32(steps[w])
        self.flag.enqueue_fill(0)
        self._obs_kernel(ctx, OBS_RESET_ALL)
        ctx.synchronize()

    def flags(mut self, ctx: DeviceContext[]) raises -> List[Int]:
        """Per world, the chain's flags (`chain.FL_*`, ORed) since its last
        reset; non-zero ends the episode."""
        ctx.synchronize()
        var o = List[Int](capacity=self.n_envs)
        with self.flag.map_to_host() as hb:
            for w in range(self.n_envs):
                o.append(Int(hb[w]))
        return o^

    def peaks(mut self, ctx: DeviceContext[]) raises -> List[Int]:
        """The largest counts any world reached since the env was built,
        before any cap, then the caps: [geom contacts, self contacts, self
        pairs, merged rows, active contacts, the solve's pattern in tiles,
        maxc, maxs, maxp, cmax, mc, tcap]. A count past its cap raised a
        flag (`flags`)."""
        ctx.synchronize()
        var o = List[Int](length=6, fill=0)
        var slots: List[Int] = [P_GEOM, P_SELF, P_PAIRS, P_ROWS, P_ACTIVE, P_TILES]
        with self.STAT.map_to_host() as hb:
            for w in range(self.n_envs):
                for k in range(6):
                    o[k] = max(o[k], Int(hb[w * NST + slots[k]]))
        o.append(self.caps.maxc)
        o.append(self.caps.maxs)
        o.append(self.caps.maxp)
        o.append(self.caps.cmax)
        o.append(self.caps.mc)
        o.append(self.tcap)
        return o^

    def rigid_contacts(mut self, ctx: DeviceContext[]) raises -> List[Int]:
        """Each world's rigid contacts at the last physics step (STAT slot
        7, `conk`'s count of `rig_detect`'s records)."""
        ctx.synchronize()
        var o = List[Int](length=self.n_envs, fill=0)
        with self.STAT.map_to_host() as hb:
            for w in range(self.n_envs):
                o[w] = Int(hb[w * NST + 7])
        return o^

    def clear_peaks(mut self, ctx: DeviceContext[]) raises:
        """Start `peaks`' counts again (a bench reads them state by state)."""
        ctx.synchronize()
        with self.STAT.map_to_host() as hb:
            for w in range(self.n_envs):
                for k in range(P_GEOM, P_TILES + 1):
                    hb[w * NST + k] = 0

    def newton_timers(mut self, ctx: DeviceContext[]) raises -> List[Int]:
        """Built with `-D NOEIRA_TOWEL_NEWTON_TIMERS=1`: Newton's phase
        timers (`newton.NTM` slots: ns, or counts for the factors), summed
        over the worlds since the env was built; then the iterations and
        the line search's evaluations of the last solve, summed over the
        worlds. Without the timers the slots are 0."""
        ctx.synchronize()
        var o = List[Int](length=nwm.NTM + 2, fill=0)
        comptime if nwm.TIMERS:
            with self.TMb.map_to_host() as hb:
                for w in range(self.n_envs):
                    for k in range(nwm.NTM):
                        o[k] += Int(hb[w * nwm.NTM + k])
        with self.Ob.map_to_host() as hb:
            for w in range(self.n_envs):
                o[nwm.NTM] += Int(hb[w * nwm.NOUT])
                o[nwm.NTM + 1] += Int(hb[w * nwm.NOUT + 1])
        return o^

    def obs64_host(mut self, ctx: DeviceContext[]) raises -> List[Float64]:
        """The last observation of every world in float64, [n_envs, OBS_DIM]."""
        ctx.synchronize()
        var o = List[Float64](capacity=self.n_envs * Self.OBS_DIM)
        with self.obs64.map_to_host() as hb:
            for k in range(self.n_envs * Self.OBS_DIM):
                o.append(hb[k])
        return o^

    def reward64_host(mut self, ctx: DeviceContext[]) raises -> List[Float64]:
        """The last reward of every world in float64."""
        ctx.synchronize()
        var o = List[Float64](capacity=self.n_envs)
        with self.reward64.map_to_host() as hb:
            for k in range(self.n_envs):
                o.append(hb[k])
        return o^

    def done_host(mut self, ctx: DeviceContext[]) raises -> List[Bool]:
        """The `done` slab as the last step wrote it."""
        ctx.synchronize()
        var o = List[Bool](capacity=self.n_envs)
        with self._done.map_to_host() as hb:
            for k in range(self.n_envs):
                o.append(Float64(hb[k]) > 0.5)
        return o^

    def obs_host(mut self, ctx: DeviceContext[]) raises -> List[Float64]:
        """The observation slab the driver reads (`DT`), [n_envs, OBS_DIM]."""
        ctx.synchronize()
        var o = List[Float64](capacity=self.n_envs * Self.OBS_DIM)
        with self._obs.map_to_host() as hb:
            for k in range(self.n_envs * Self.OBS_DIM):
                o.append(Float64(hb[k]))
        return o^

    def set_actions(mut self, ctx: DeviceContext[], actions: List[Float64]) raises:
        """The action slab from the host, [n_envs, ACT_DIM] (a driver writes it
        on the device through `action_ptr`)."""
        if len(actions) != self.n_envs * Self.ACT_DIM:
            raise Error("So101TowelBatchedGpuEnv.set_actions: wrong size")
        ctx.synchronize()
        with self._action.map_to_host() as hb:
            for k in range(len(actions)):
                hb[k] = Scalar[DT](actions[k])
