"""`volume_chain.VolumeChain` (G6e4) against the CPU engine on the SO-101
picking a soft block (`tests/physics3d/so101_block_ref.py`, elliptic
cones). NVIDIA, a volume build:

    pixi run mojo build -I . -D NOEIRA_TOWEL_VOLUME=1 [-D NOEIRA_TOWEL_F64] \\
        tests/envs/towel/test_towel_volume_chain.mojo -o <bin>

THE STATES. The CPU engine (`EulerIntegrator`, `DISCRETE=True`,
`FlexWorld`: MuJoCo's to its own round-off,
`test_so101_soft_block_vs_mujoco`) runs the pick at the scene's solver
tolerance `SOLVER_TOL`; every `EVERY`th step is one world, loaded with
that step's `qpos`, `qvel` and warm start (`qacc_warmstart`) and the
step's servo targets.

  [1] one step: every world's `qpos` and `qvel` after one device step
      against the CPU's after its step from the same state (`TOL1`), and
      the same number of contacts (the CPU's after its detection, the
      chain's merged rows).
  [2] a rollout: `K` steps from each world's start, the targets the
      CPU's step by step, against the CPU's state K steps on (`TOLK`).
  [3] no world raised a flag (a capacity of the chain, `chain.FL_*`).
  [5] the whole pick from step 0 in one world: the block's centre against
      the CPU's, the steps it is held, no flag. In float32 the centre is
      held within `TOLC` only, and the pick is FOLLOWED: every `WIN` steps the
      CPU starts from the DEVICE'S state, and `WIN` steps on the two are
      within `TOLW` (but for `NSPLIT` windows). MuJoCo 4.2 merges the contacts
      neighbouring tetrahedra share, a yes or a no, and at the jaws' first
      touch (steps 880 to 900) a state 5e-6 away takes another path, 0.5 to
      1 mm away: the CPU, from the device's state there, takes the device's.
  [4] not vacuous: worlds where both jaws touch the block, where the
      desk does, and where the block is held off the desk.

The CPU enters the volume's stiffness as rows of its cells' modes, the
chain as Mtilde's blocks (`volume.vmk`): one minimum, each found to the
solver's tolerance, so a step differs by what the tolerance leaves.
"""

from std.math import abs
from std.testing import assert_true
from std.python import Python, PythonObject
from max.gpu.host import DeviceContext

from noeira.physics3d.fields import Model, Data, DynDims
from noeira.physics3d.types import ConeType
from noeira.physics3d.parser.full_parser import parse_xml_full
from noeira.physics3d.parser.expander import expand_mjcf, flexcomps_of_mjcf
from noeira.physics3d.parser.runtime_load import dims_from_flat, build_model_runtime, spec_fields_runtime
from noeira.physics3d.integrator.euler import EulerIntegrator
from noeira.physics3d.dynamics.actuation import apply_actions_fields
from noeira.physics3d.gpu.constants import META_IDX_NUM_CONTACTS, CONTACT_SIZE, CONTACT_IDX_BODY_B
from noeira.physics3d.flex import FlexWorld, add_flexes
from noeira.envs.towel.gpu.config import TOWEL_F64
from noeira.envs.towel.gpu.chain import NST
from noeira.envs.towel.gpu.volume_chain import VolumeChain

comptime DT = DType.float64
comptime S = Scalar[DT]
comptime SOLVER_TOL = 1e-10
comptime SOLVER_ITER = 100
comptime EVERY = 10
comptime K = 25
# measured on an RTX 5090 (10 Dec 2026), a world's worst |qpos| or |qvel|:
#                         float64            float32
#   one step, no jaw      1e-17 (nodes)      1.0e-6 (nodes), 3.6e-8 (arm)
#   one step, a jaw       8.9e-12            6.5e-3 (nodes), 5.8e-5 (arm)
#   K steps, no jaw       4.9e-14            1.4e-6
#   K steps, a jaw        4.4e-9             3.2e-2
#   the whole pick        1.1e-11 m          7.7e-6 m (the block's centre)
# The float32 worlds where a jaw touches: a jaw's box face on a
# tetrahedron's face is a patch, and float32 EPA's witness lands anywhere
# on it (4.7 mm from the host's, `test_towel_volume_contacts` [1f]); the
# contact's weights follow it to other nodes. The block's centre and the
# hold are the CPU's ([5]). The CPU against itself at a 1000x tighter
# tolerance: 3.2e-8 a step, 4.9e-8 over K (the chain follows the CPU's
# Newton path far closer than the tolerance asks).
comptime TOL1 = 1e-10 if TOWEL_F64 else 1e-5  # one step, no jaw touching
comptime TOL1J = 1e-10 if TOWEL_F64 else 3e-2  # one step, a jaw touching
comptime TOLK = 5e-8 if TOWEL_F64 else 2e-5  # K steps, no jaw touching in them (float32: 1.4e-6)
comptime TOLKJ = 5e-8 if TOWEL_F64 else 2e-1  # K steps, a jaw touching
comptime TOLC = 1e-9 if TOWEL_F64 else 5e-3  # [5]: the block's centre (m); float64 1.3e-10, float32 1.1e-3 measured
comptime WIN = 10
comptime TOLW = 5e-5  # [5], float32: a position after WIN steps from the device's state (m)
comptime NSPLIT = 2


def cpu_from(scene: String, starts: List[Int], nsteps: Int, nq: Int, nv: Int, QPOS: List[Float64],
             QVEL: List[Float64], QWS: List[Float64], CTRL: List[Float64]) raises -> List[Float64]:
    """The CPU engine on `scene` from each start's state and warm start,
    `nsteps` steps at the recorded targets: each start's `qpos` then
    `qvel` after them."""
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
    add_flexes[DT, DynDims](integ.flex, flexcomps_of_mjcf(scene, String(".")), fmd, m, dims)
    var act = List[S](length=6, fill=S(0))
    var out = List[Float64]()
    for w in range(len(starts)):
        var s = starts[w]
        for i in range(nq):
            d.qpos.data[i] = S(QPOS[s * nq + i])
        for i in range(nv):
            d.qvel.data[i] = S(QVEL[s * nv + i])
            d.qacc_warmstart.data[i] = S(QWS[s * nv + i])
        for j in range(nsteps):
            var ctrl = List[Float64]()
            for a in range(6):
                ctrl.append(CTRL[(s + j) * 6 + a])
            for i in range(nv):
                d.qfrc.data[i] = S(0)
            apply_actions_fields[DT](sf, d, ctrl, act, fmd.timestep)
            integ.flex.apply_passive[DynDims, 1](d)
            integ.step["cpu"](d, m)
        for i in range(nq):
            out.append(Float64(d.qpos.data[i]))
        for i in range(nv):
            out.append(Float64(d.qvel.data[i]))
    return out^


def worst(st: List[Float64], starts: List[Int], ahead: Int, nq: Int, nv: Int, QPOS: List[Float64],
          QVEL: List[Float64]) -> Float64:
    """The largest |qpos| or |qvel| difference of `st` (each start's state
    `ahead` steps on) from the recorded run's."""
    var e = 0.0
    for w in range(len(starts)):
        var s = starts[w] + ahead
        var b = w * (nq + nv)
        for i in range(nq):
            e = max(e, abs(st[b + i] - QPOS[s * nq + i]))
        for i in range(nv):
            e = max(e, abs(st[b + nq + i] - QVEL[s * nv + i]))
    return e


def main() raises:
    var sys = Python.import_module("sys")
    sys.path.insert(0, "tests/physics3d")
    var ref_ = Python.import_module("so101_block_ref")
    var d0r = Python.import_module("d0_fold_ref")
    var mujoco = Python.import_module("mujoco")
    var scene = String(py=ref_.scene_xml(SOLVER_TOL, SOLVER_ITER, "elliptic"))
    var mm = mujoco.MjModel.from_xml_string(scene)
    var md = mujoco.MjData(mm)
    var tq = ref_.targets(mm)
    var ts = tq[0]
    var qs = tq[1]
    for j in range(6):
        md.qpos[j] = qs[0][j]
    mujoco.mj_forward(mm, md)
    var names = List[String]()
    var gbody = List[Int]()
    for g in range(Int(py=mm.ngeom)):
        names.append(String(py=mujoco.mj_id2name(mm, mujoco.mjtObj.mjOBJ_GEOM, g)))
        gbody.append(Int(py=mm.geom_bodyid[g]))
    var jaw_fixed = -1
    var jaw_moving = -1
    for g in range(len(names)):
        if names[g].startswith("fixed_finger"):
            jaw_fixed = gbody[g]
        elif names[g].startswith("moving_jaw"):
            jaw_moving = gbody[g]

    # ---- the CPU's pick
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
    add_flexes[DT, DynDims](integ.flex, flexcomps_of_mjcf(scene, String(".")), fmd, m, dims)
    var nq = dims.get_nq()
    var nv = dims.get_nv()
    var q0 = md.qpos.tolist()
    for i in range(nq):
        d.qpos.data[i] = S(Float64(py=q0[i]))
    var nz0 = List[Float64]()
    var nb0 = List[Float64]()  # the nodes' bodies' positions (x, y, z each)
    for k in range(Int(py=mm.flex_nodenum[0])):
        var bp = mm.body_pos[Int(py=mm.flex_nodebodyid[k])]
        nz0.append(Float64(py=bp[2]))
        for r in range(3):
            nb0.append(Float64(py=bp[r]))
    var act = List[S](length=6, fill=S(0))
    var h = Float64(py=mm.opt.timestep)
    var steps = Int(Float64(py=ref_.T_END) / h + 0.5)
    # by step: the state it starts from, its warm start, its targets; the
    # contacts it made (count, jaws, desk) and its lowest node
    var QPOS = List[Float64]()
    var QVEL = List[Float64]()
    var QWS = List[Float64]()
    var CTRL = List[Float64]()
    var NCON = List[Int]()
    var JAWS = List[Bool]()
    var ANYJAW = List[Bool]()
    var DESK = List[Bool]()
    var LOW = List[Float64]()
    for s in range(steps + 1):
        for i in range(nq):
            QPOS.append(Float64(d.qpos.data[i]))
        for i in range(nv):
            QVEL.append(Float64(d.qvel.data[i]))
            QWS.append(Float64(d.qacc_warmstart.data[i]))
        # the block's lowest node, in the world (its body's position plus its slide)
        var low = 1e9
        for k in range(len(nz0)):
            low = min(low, nz0[k] + Float64(d.qpos.data[6 + 3 * k + 2]))
        LOW.append(low)
        var c = d0r.ctrl(Float64(min(s, steps - 1)) * h, ts, qs)
        var ctrl = List[Float64]()
        for j in range(6):
            ctrl.append(Float64(py=c[j]))
            CTRL.append(Float64(py=c[j]))
        if s == steps:
            break
        for i in range(nv):
            d.qfrc.data[i] = S(0)
        apply_actions_fields[DT](sf, d, ctrl, act, fmd.timestep)
        integ.flex.apply_passive[DynDims, 1](d)
        integ.step["cpu"](d, m)
        var nc = Int(Float64(d.meta.data[META_IDX_NUM_CONTACTS]))
        NCON.append(nc)
        var fx = False
        var mv = False
        var dk = False
        for k in range(nc):
            var bb = Int(Float64(d.contacts.data[k * CONTACT_SIZE + CONTACT_IDX_BODY_B]))
            if bb == jaw_fixed:
                fx = True
            elif bb == jaw_moving:
                mv = True
            elif bb == -1:
                dk = True
        JAWS.append(fx and mv)
        ANYJAW.append(fx or mv)
        DESK.append(dk)
    print("CPU pick:", steps, "steps | nq", nq, "nv", nv, "| jaws body", jaw_fixed, jaw_moving)

    # ---- the device: one world every EVERY steps (a rollout needs K after it)
    var starts = List[Int]()
    var s0 = 0
    while s0 + K <= steps:
        starts.append(s0)
        s0 += EVERY
    var nw = len(starts)
    var ctx = DeviceContext()
    var ch = VolumeChain(ctx, nw, scene)
    if ch.nq != nq or ch.nv != nv:
        raise Error("the chain's sizes are not the CPU's")

    def load(mut ch: VolumeChain, ctx: DeviceContext[], starts: List[Int], nq: Int, nv: Int,
             QPOS: List[Float64], QVEL: List[Float64], QWS: List[Float64]) raises:
        var qp = List[Float64]()
        var qv = List[Float64]()
        var qw = List[Float64]()
        for w in range(len(starts)):
            var s = starts[w]
            for i in range(nq):
                qp.append(QPOS[s * nq + i])
            for i in range(nv):
                qv.append(QVEL[s * nv + i])
                qw.append(QWS[s * nv + i])
        ch.load_states(ctx, qp, qv, qw)

    def set_ctrl(mut ch: VolumeChain, ctx: DeviceContext[], starts: List[Int], j: Int, CTRL: List[Float64]) raises:
        var c = List[Float64]()
        for w in range(len(starts)):
            for a in range(6):
                c.append(CTRL[(starts[w] + j) * 6 + a])
        ch.set_ctrl(ctx, c)

    # [1] one step
    load(ch, ctx, starts, nq, nv, QPOS, QVEL, QWS)
    set_ctrl(ch, ctx, starts, 0, CTRL)
    ch.step(ctx)
    var st = ch.states(ctx)
    var stat = ch.stats(ctx)
    var e1q = 0.0
    var e1v = 0.0
    var w1 = -1
    var count_off = 0
    for w in range(nw):
        var s = starts[w] + 1
        var b = w * (nq + nv)
        var eq = 0.0
        var ev = 0.0
        for i in range(nq):
            eq = max(eq, abs(st[b + i] - QPOS[s * nq + i]))
        for i in range(nv):
            ev = max(ev, abs(st[b + nq + i] - QVEL[s * nv + i]))
        if max(eq, ev) > max(e1q, e1v):
            w1 = w
        e1q = max(e1q, eq)
        e1v = max(e1v, ev)
        var ncd = stat[w * NST] + stat[w * NST + 7]
        if ncd != NCON[starts[w]]:
            count_off += 1
            if count_off <= 5:
                print("    step", starts[w], "contacts CPU", NCON[starts[w]], "device", ncd,
                      "(volume", stat[w * NST], "rigid", stat[w * NST + 7], ")")
    print("[1] one step,", nw, "worlds | worst qpos", e1q, "qvel", e1v, "(world", w1, "step",
          starts[w1] if w1 >= 0 else -1, ") | contact counts off", count_off)
    # by kind: the arm's dofs or the nodes', in worlds where a jaw touches or not
    var e1jq = 0.0
    var e1nq = 0.0
    var ek = List[Float64](length=4, fill=0.0)  # (jaw, arm), (jaw, nodes), (no jaw, arm), (no jaw, nodes)
    for w in range(nw):
        var s = starts[w] + 1
        var b = w * (nq + nv)
        var kj = 0 if ANYJAW[starts[w]] else 2
        for i in range(nv):
            var x = abs(st[b + nq + i] - QVEL[s * nv + i])
            var kk = kj + (0 if i < 6 else 1)
            ek[kk] = max(ek[kk], x)
        for i in range(nq):
            var x = abs(st[b + i] - QPOS[s * nq + i])
            if ANYJAW[starts[w]]:
                e1jq = max(e1jq, x)
            else:
                e1nq = max(e1nq, x)
    print("    qvel by kind | a jaw touching: arm", ek[0], "nodes", ek[1], "| no jaw: arm", ek[2], "nodes", ek[3])
    var fl1 = ch.flags(ctx)

    # [2] a rollout of K steps
    load(ch, ctx, starts, nq, nv, QPOS, QVEL, QWS)
    for j in range(K):
        set_ctrl(ch, ctx, starts, j, CTRL)
        ch.step(ctx)
    st = ch.states(ctx)
    var eKq = 0.0
    var eKv = 0.0
    var wK = -1
    var eKj = 0.0
    var eKn = 0.0
    for w in range(nw):
        var s = starts[w] + K
        var b = w * (nq + nv)
        var e = 0.0
        for i in range(nq):
            var x = abs(st[b + i] - QPOS[s * nq + i])
            eKq = max(eKq, x)
            e = max(e, x)
        for i in range(nv):
            var x = abs(st[b + nq + i] - QVEL[s * nv + i])
            eKv = max(eKv, x)
            e = max(e, x)
        if e >= max(eKq, eKv):
            wK = w
        var jw = False
        for j in range(K):
            if ANYJAW[starts[w] + j]:
                jw = True
        if jw:
            eKj = max(eKj, e)
        else:
            eKn = max(eKn, e)
    print("[2] rollout of", K, "steps | worst qpos", eKq, "qvel", eKv, "(world", wK, "step",
          starts[wK] if wK >= 0 else -1, ") | no jaw touching in them", eKn, "| a jaw", eKj)
    var flK = ch.flags(ctx)
    var nflag = 0
    for w in range(nw):
        if fl1[w] != 0 or flK[w] != 0:
            nflag += 1
            if nflag <= 3:
                print("    world", w, "step", starts[w], "flags", fl1[w], flK[w])
    print("[3] worlds with a flag", nflag)
    var njaw = 0
    var ndesk = 0
    var nheld = 0
    for w in range(nw):
        if JAWS[starts[w]]:
            njaw += 1
        if DESK[starts[w]]:
            ndesk += 1
        if LOW[starts[w]] > 0.02 and not DESK[starts[w]]:
            nheld += 1
    print("[4] worlds: both jaws touching", njaw, "| the desk touching", ndesk, "| held off the desk", nheld)
    # [5] the whole pick from step 0 in one world: the block's centre
    # against the CPU's, and the block held off the desk through the hold
    var one = List[Int]()
    one.append(0)
    var ch1 = VolumeChain(ctx, 1, scene)
    load(ch1, ctx, one, nq, nv, QPOS, QVEL, QWS)
    var dcen = 0.0
    var DQ = List[Float64]()  # the device's states, from step 0
    var DV = List[Float64]()
    for i in range(nq):
        DQ.append(QPOS[i])
    for i in range(nv):
        DV.append(QVEL[i])
    var held1 = 0
    var nnode = len(nz0)
    for j in range(steps):
        set_ctrl(ch1, ctx, one, j, CTRL)
        ch1.step(ctx)
        var s1 = ch1.states(ctx)
        for i in range(nq):
            DQ.append(s1[i])
        for i in range(nv):
            DV.append(s1[nq + i])
        var low = 1e9
        for r in range(3):
            var cd = 0.0
            var cc = 0.0
            for k in range(nnode):
                cd += nb0[3 * k + r] + s1[6 + 3 * k + r]
                cc += nb0[3 * k + r] + QPOS[(j + 1) * nq + 6 + 3 * k + r]
            dcen = max(dcen, abs(cd - cc) / Float64(nnode))
        for k in range(nnode):
            low = min(low, nz0[k] + s1[6 + 3 * k + 2])
        if j + 1 >= 1800 and low > 0.02:
            held1 += 1
    var held_cpu = 0
    for j in range(1800, steps + 1):
        if LOW[j] > 0.02:
            held_cpu += 1
    var fl5 = ch1.flags(ctx)
    print("[5] the whole pick from step 0 | the block's centre off the CPU's by", dcen, "m at worst | held above 2 cm:",
          held1, "steps, the CPU", held_cpu, "| flags", fl5[0])

    var nsplit = 0
    comptime if not TOWEL_F64:
        var fr = List[Int]()
        for s in range(0, steps - WIN + 1, WIN):
            fr.append(s)
        var o = cpu_from(scene, fr, WIN, nq, nv, DQ, DV, QWS, CTRL)
        var within = 0.0
        for w in range(len(fr)):
            var e = 0.0
            for i in range(nq):
                e = max(e, abs(o[w * (nq + nv) + i] - DQ[(fr[w] + WIN) * nq + i]))
            if e > TOLW:
                nsplit += 1
                print("    from the device's state at", fr[w], "the CPU is", e, "off it", WIN, "steps on")
            else:
                within = max(within, e)
        print("    the CPU from the device's states:", len(fr), "windows of", WIN, "steps, past the bound", nsplit,
              "| the others within", within)

    # the third column: the CPU from the same states at a tolerance 1000x
    # tighter, against the run's: what the solver's tolerance leaves
    var tight = String(py=ref_.scene_xml(SOLVER_TOL * 1e-3, 500, "elliptic"))
    var c1 = worst(cpu_from(tight, starts, 1, nq, nv, QPOS, QVEL, QWS, CTRL), starts, 1, nq, nv, QPOS, QVEL)
    var cK = worst(cpu_from(tight, starts, K, nq, nv, QPOS, QVEL, QWS, CTRL), starts, K, nq, nv, QPOS, QVEL)
    print("TOLERANCE the CPU at", SOLVER_TOL * 1e-3, "against the run at", SOLVER_TOL,
          "| one step", c1, "| rollout", cK)
    print("BOUNDS one step", TOL1, "(a jaw", TOL1J, ") | rollout", TOLK, "(a jaw", TOLKJ, ") | the centre", TOLC)
    var ok = True
    if not (max(ek[2], ek[3], e1nq) <= TOL1 and max(ek[0], ek[1], e1jq) <= TOL1J):
        print("FAIL [1] a step is not the CPU's")
        ok = False
    if count_off != 0:
        print("FAIL [1] a contact count is not the CPU's")
        ok = False
    if not (eKn <= TOLK and eKj <= TOLKJ):
        print("FAIL [2] a rollout is not the CPU's")
        ok = False
    if nflag != 0:
        print("FAIL [3] a world raised a flag")
        ok = False
    if nsplit > NSPLIT or dcen > TOLC or held1 != held_cpu or fl5[0] != 0:
        print("FAIL [5] the whole pick is not the CPU's")
        ok = False
    if njaw < 20 or ndesk < 20 or nheld < 20:
        print("FAIL [4] the worlds do not cover the pick")
        ok = False
    assert_true(ok, "test_towel_volume_chain")
    print("test_towel_volume_chain: ALL PASS")
