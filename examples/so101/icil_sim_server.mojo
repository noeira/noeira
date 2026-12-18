"""so101_icil — the prop-pool simulator as a SERVER for a policy that lives
in another process (the PyTorch reference, `tools/icil/closed_loop.py`).

Closed loop BEFORE the Mojo inference port: does the model trained on
`icil_generate.mojo`'s store perform a task from one demonstration, in
physics? The client owns the episodes and the verdicts; this side knows
nothing of tasks. It resets a scene, executes end-effector actions, and sends
back what the cameras see.

    pixi run -e nvidia mojo build -I . examples/so101/icil_sim_server.mojo -o icil_sim_server
    mkfifo /dev/shm/b0/cmd /dev/shm/b0/rep
    ./icil_sim_server --dir /dev/shm/b0 --task-seed 501 \\
        --crop-front 16,36,224,168 --resize 224

THE WIRE (two FIFOs in `--dir`, made by the client; native byte order)
---------------------------------------------------------------------
`cmd`, client -> server: 8 x int32 `[op, n, draw, 0...]`, then
    op 1 RESET   `PNQ` x f64, a scene's full `qpos` (a stored trajectory's
                 frame 0). `draw`: the generator's draw index, which seeds the
                 props' colours and the lights (so `--task-seed` must be the
                 store's).
    op 2 STEP    `n` x 7 x f32 actions, executed in order.
    op 3 SETTLE  `n` control steps with the arm held.
    op 4 QUIT
`rep`, server -> client, after ops 1-3: 8 x int32 `[0x1C11, op, frames, jaw
    open, 0...]`, `PNQ` x f64 `qpos`, 9 x f64 tool pose, then the three views
    (front, wrist, side) as `R x R x 3` u8 each — cropped, masked and resized
    exactly as the generator stores them.

WHAT AN ACTION DOES — the store's labels, read back
---------------------------------------------------
A label is the step the tool REACHED between two frames: fingertip
displacement (m, world), rotation (axis x angle, world), and the jaw's next
state (1 open). So the target of an action is the pose the arm is IN plus the
action, not a commanded pose plus the action: integrating on the command side
counts the arm's lag twice at every jaw toggle, where the label already holds
the settle. The target goes through ONE local IK descent from the current
joint reference — fingertip point, pinch yaw, and the finger's outward lean,
all three read from the target pose — then the generator's own executor
(`pseudo_task.Tracker`: integral sag correction, the wait for the arm, the
dwell of a jaw toggle). After a move the arm is held until it is within
`REACH_LAG` of the reference (or stops getting closer), so the next frame
starts where the label says it should. A label that toggles the jaw also
holds the arm's settle before it: the move is made and reached FIRST, then the
jaw toggles with the integral frozen.

`--labels cmd`: for a model trained on the store's `actions_cmd`, the steps of
the COMMANDED pose. The server then keeps a commanded pose, starting at the
ready pose's, adds each action to IT, and executes exactly as the generator's
`pseudo_task.phys_rollout` does: the reference ramps over a frame's control
steps, the arm is waited for only past `LAG_MAX`, and before a jaw toggle it
first comes to rest on its reference.

⚠ THE UNFOLD IS GIVEN. Every stored trajectory starts by carrying the folded
arm up to the same ready pose, a joint-space line no end-effector action
reproduces from the fold. RESET does it, as scripted, before the first frame
is sent: the policy starts at the frame where a trajectory leaves the ready
pose. It carries no information about the task.
"""

from std.ffi import external_call
from std.math import atan2, ceil, cos, pi, sin, sqrt
from std.memory.alloc import unsafe_alloc
from std.sys import argv

from max.gpu.host import DeviceContext
from noeira.envs.phyics3d_env import Phyics3dEnv
from noeira.experimental.icil.pool import (
    PoolEnv, PoolCfg, PoolRig, make_pool_rig, pool_props, prop_qadr, park_pose,
    N_POOL, PNQ, POOL_FAMILY_PATH,
)
from noeira.experimental.icil.pseudo_task import (
    Tracker, MAX_DQ, SETTLE_MAX, STALL_STEPS, SETTLE_LAG, READY_LIFT,
    READY_ELBOW, READY_WRIST,
)
from noeira.experimental.icil.tower_kin import (
    TowerExpertEnv, Rig, JAW_OPEN, make_rig, mat_mul, rot_from_axes,
)
from noeira.io.proc import Pipe, WritePipe
from noeira.physics3d.fields import Data, Model
from noeira.physics3d.kinematics.forward_kinematics import forward_kinematics
from noeira.physics3d.parser.runtime_load import parse_model_runtime
from noeira.physics3d.raytrace import BatchedCameraRenderer
from noeira.physics3d.raytrace.randomize import (
    ColourJitter, DomainRandConfig, SurfaceGroup, VisualRandomizer, geom_labels,
)
from noeira.physics3d.raytrace.visual import build_visual_model
from noeira.tasks.family import scene_path
from noeira.tasks.so101_icil_xml import So101IcilModel
from noeira.tasks.so101_tower_expert_plan import N_ARM, TIP_REACH
from noeira.tasks.so101_tower_rig import (
    RIG_DT, RIG_CAM_W, RIG_CAM_H, RIG_NPIX, RIG_SAMPLES, RIG_LOOK_CALIBRATED,
    RIG_DR_TARGET, apply_tower_look, rig_background, rig_byte,
    rig_visual_group_mask,
)
from noeira.tasks.spec import load_family
from noeira.vision.area_resize import AreaAxis

comptime KIN_TASK = "so101_tower_cube_in_bowl"
comptime LANES = 1
comptime N_VIEWS = 3
comptime MD = Phyics3dEnv[So101IcilModel, PoolCfg, RIG_DT, False].MD
comptime Renderer = BatchedCameraRenderer[
    RIG_DT, MD, LANES, RIG_CAM_W, RIG_CAM_H, False, False, RIG_SAMPLES
]

comptime OP_RESET = 1
comptime OP_STEP = 2
comptime OP_SETTLE = 3
comptime OP_QUIT = 4
comptime MAGIC = 0x1C11
comptime MAX_CHUNK = 64

comptime DILATION = 3
comptime DWELL = 10
"""The generator's: control steps per frame, and per jaw close (an open: twice)."""
comptime REACH_LAG: Float64 = 0.004
comptime REACH_WAIT = 80
comptime REACH_STALL = 8
comptime REACH_GAIN: Float64 = 0.0003
"""After a move: hold until every joint is this close to the reference (rad),
at most this many control steps, or until `REACH_STALL` steps bring it no
closer than `REACH_GAIN` (fingers on the desk never reach a reference below
it). ⚠ 0.03 rad left the fingertip 2-5 mm short EVERY frame, all the same
way: replayed labels drifted 60 mm from their own trajectory (27 Nov)."""
comptime LEAN_MAX: Float64 = 50.0 * 3.141592653589793 / 180.0
comptime IK_W_TILT: Float64 = 0.05
comptime IK_W_YAW: Float64 = 0.2
"""Position rows weigh 1 (metres): where the pose is out of reach the
fingertip point wins over the lean and the yaw."""


def _read[
    dtype: DType
](fp: Int, buf: Pointer[Scalar[dtype], MutAnyOrigin], nbytes: Int) raises:
    var n = external_call["fread", Int](buf, Int(1), nbytes, fp)
    if n != nbytes:
        raise Error(
            "icil_sim_server: the client closed the wire (" + String(n) + " of "
            + String(nbytes) + " bytes)"
        )


def _write[
    dtype: DType
](fp: Int, buf: Pointer[Scalar[dtype], MutAnyOrigin], nbytes: Int) raises:
    var n = external_call["fwrite", Int](buf, Int(1), nbytes, fp)
    if n != nbytes:
        raise Error("icil_sim_server: the client stopped reading")


def _camera(ref names: List[String], suffix: String) raises -> Int:
    for i in range(len(names)):
        if names[i].endswith(suffix):
            return i
    raise Error("no camera named *" + suffix + " in the pool scene")


def _rotvec_to_mat(x: Float64, y: Float64, z: Float64) -> List[Float64]:
    """Rodrigues, row-major (the layout of `tower_kin.rot_from_axes`)."""
    var th = sqrt(x * x + y * y + z * z)
    if th < 1e-12:
        return [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    var kx = x / th
    var ky = y / th
    var kz = z / th
    var c = cos(th)
    var s = sin(th)
    var t = 1.0 - c
    return [
        c + kx * kx * t, kx * ky * t - kz * s, kx * kz * t + ky * s,
        ky * kx * t + kz * s, c + ky * ky * t, ky * kz * t - kx * s,
        kz * kx * t - ky * s, kz * ky * t + kx * s, c + kz * kz * t,
    ]


def _unfold(mut env: PoolEnv, mut prig: PoolRig, mut tr: Tracker):
    """The scripted start of every trajectory (`pseudo_task.kin_rollout`)."""
    var q_fold = tr.ref_q.copy()
    var q_ready: List[Float64] = [
        q_fold[0], READY_LIFT, READY_ELBOW, READY_WRIST, q_fold[4],
    ]
    var dq_r = 0.0
    for i in range(N_ARM):
        var dqi = abs(q_ready[i] - q_fold[i])
        if dqi > dq_r:
            dq_r = dqi
    var n_r = Int(ceil(dq_r / MAX_DQ))
    tr.jaw = JAW_OPEN
    var q = List[Float64](length=N_ARM, fill=0.0)
    for k in range(1, n_r + 1):
        var al = Float64(k) / Float64(n_r)
        for i in range(N_ARM):
            q[i] = q_fold[i] + (q_ready[i] - q_fold[i]) * al
        tr.go(env, prig, q, DILATION)


def _act(
    mut kenv: TowerExpertEnv, mut rig: Rig, mut env: PoolEnv, mut prig: PoolRig,
    mut tr: Tracker, ref a: List[Float64], was_open: Bool, lo_jaw: Float64,
    cmd_mode: Bool, mut cmd: List[Float64],
) -> Bool:
    """One action (see the header). Returns the jaw's state after it.
    `cmd_mode`: the action steps the commanded pose `cmd` (updated here)."""
    var lp = cmd.copy() if cmd_mode else prig.live_pose(env)
    var fz: List[Float64] = [lp[3], lp[4], lp[5]]
    var gx: List[Float64] = [lp[6], lp[7], lp[8]]
    var r2 = mat_mul(_rotvec_to_mat(a[3], a[4], a[5]), rot_from_axes(fz, gx))
    var tip: List[Float64] = [lp[0] + a[0], lp[1] + a[1], lp[2] + a[2]]
    var yaw = atan2(r2[3], r2[0])
    # the finger axis is the rotation's -z column; its lean is outward, in
    # the vertical plane through the base
    var rad = atan2(tip[1], tip[0])
    var lean = atan2(-r2[2] * cos(rad) - r2[5] * sin(rad), r2[8])
    if lean < 1e-4:
        lean = 1e-4
    if lean > LEAN_MAX:
        lean = LEAN_MAX
    if cmd_mode:
        for k in range(3):
            cmd[k] = tip[k]
        cmd[3] = -r2[2]
        cmd[4] = -r2[5]
        cmd[5] = -r2[8]
        cmd[6] = r2[0]
        cmd[7] = r2[3]
        cmd[8] = r2[6]
    var target: List[Float64] = [tip[0], tip[1], tip[2] + TIP_REACH]
    var saved = List[Float64]()
    for i in range(N_ARM):
        saved.append(Float64(kenv.d.qpos.data[i]))
    var q = List[Float64](length=N_ARM, fill=0.0)
    _ = rig.planner.arm._ik_once(
        kenv, target, tr.ref_q, yaw, IK_W_TILT, IK_W_YAW, 60, q, lean, False,
    )
    for i in range(N_ARM):
        kenv.d.qpos.data[i] = saved[i]
    kenv._fields_fk()
    # no frame of the store moves a joint further than this
    var dq = 0.0
    for i in range(N_ARM):
        var di = abs(q[i] - tr.ref_q[i])
        if di > dq:
            dq = di
    if dq > MAX_DQ:
        for i in range(N_ARM):
            q[i] = tr.ref_q[i] + (q[i] - tr.ref_q[i]) * MAX_DQ / dq

    var open = a[6] >= 0.5
    var toggled = open != was_open
    if cmd_mode:
        # `pseudo_task.phys_rollout`, frame for frame
        if toggled:
            var ws = 0
            var best_lag = tr.lag(env)
            var stalled_s = 0
            while ws < SETTLE_MAX and stalled_s < STALL_STEPS and not (
                ws >= 3 and prig.settled(env) and tr.lag(env) < SETTLE_LAG
            ):
                tr.step(env, prig)
                ws += 1
                var lgs = tr.lag(env)
                if lgs < best_lag - 0.002:
                    best_lag = lgs
                    stalled_s = 0
                else:
                    stalled_s += 1
            tr.freeze = True
        tr.jaw = JAW_OPEN if open else lo_jaw
        var n_go = DILATION
        if toggled:
            n_go = 2 * DWELL if open else DWELL
        tr.go(env, prig, q, n_go)
        if toggled:
            tr.freeze = False
        return open
    # the move, then the wait for the arm to be where the label says
    tr.go(env, prig, q, DILATION)
    var w = 0
    var best = tr.lag(env)
    var stalled = 0
    while w < REACH_WAIT and stalled < REACH_STALL and best > REACH_LAG:
        tr.step(env, prig)
        w += 1
        var lg = tr.lag(env)
        if lg < best - REACH_GAIN:
            best = lg
            stalled = 0
        else:
            stalled += 1
    if toggled:
        # as `pseudo_task.phys_rollout`: the jaw moves with the integral
        # frozen; an open is given twice the time, to swing clear
        tr.freeze = True
        tr.jaw = JAW_OPEN if open else lo_jaw
        tr.go(env, prig, q, 2 * DWELL if open else DWELL)
        tr.freeze = False
    return open


def main() raises:
    var args = argv()
    var dir = String("")
    var task_seed = 7
    var crop: List[Int] = [0, 0, RIG_CAM_W, RIG_CAM_H]
    var resize = 224
    var cmd_mode = False
    var i = 1
    while i < len(args):
        var a = String(args[i])
        var more = i + 1 < len(args)
        if a == "--dir" and more:
            dir = String(args[i + 1])
            i += 1
        elif a == "--task-seed" and more:
            task_seed = Int(String(args[i + 1]))
            i += 1
        elif a == "--labels" and more:
            var lb_ = String(args[i + 1])
            if lb_ != "reached" and lb_ != "cmd":
                raise Error("--labels wants reached or cmd")
            cmd_mode = lb_ == "cmd"
            i += 1
        elif a == "--resize" and more:
            resize = Int(String(args[i + 1]))
            i += 1
        elif a == "--crop-front" and more:
            var parts = String(args[i + 1]).split(",")
            if len(parts) != 4:
                raise Error("--crop-front wants x0,y0,w,h")
            for k in range(4):
                crop[k] = Int(String(parts[k]))
            i += 1
        else:
            raise Error(
                "usage: icil_sim_server --dir D [--task-seed S]"
                + " [--crop-front x0,y0,w,h] [--resize R] [--labels reached|cmd]; got " + a
            )
        i += 1
    if dir == "" or resize <= 0:
        raise Error("icil_sim_server: --dir (holding the FIFOs cmd and rep) is required")

    var ctx = DeviceContext()
    var kenv = TowerExpertEnv(ctx)
    var rig = make_rig(kenv, String(KIN_TASK))
    var penv = PoolEnv(ctx)
    var prig = make_pool_rig(penv, rig.planner.arm.lo, rig.planner.arm.hi)
    var props = pool_props()
    var lo_jaw = rig.planner.arm.lo[5]

    # ── the renderer, as `icil_generate.mojo` builds it ──────────────────
    var fam = load_family(String(POOL_FAMILY_PATH))
    var fmd = parse_model_runtime(scene_path(fam))
    var m = Model[RIG_DT, MD]()
    So101IcilModel.init_fields[RIG_DT](ctx, m)
    m.upload_all(ctx)
    var d = Data[RIG_DT, MD, LANES]()
    d.upload_all(ctx)
    ctx.synchronize()
    var cam_names = List[String]()
    for c in range(len(fmd.camera_names)):
        cam_names.append(String(fmd.camera_names[c]))
    var cams: List[Int] = [
        _camera(cam_names, String("overhead_cam")),
        _camera(cam_names, String("wrist_cam")),
        _camera(cam_names, String("side_cam")),
    ]
    var r = Renderer(ctx, m, cams[0])
    var vis0 = build_visual_model[RIG_DT, MD](
        fmd, m, group_mask=rig_visual_group_mask(String(RIG_LOOK_CALIBRATED))
    )
    apply_tower_look(vis0, fmd, String(RIG_LOOK_CALIBRATED))
    r.set_visual(ctx, vis0^)
    r.background = rig_background(String(RIG_LOOK_CALIBRATED))
    var base_bg = r.background
    var labels = geom_labels(fmd)
    var keep = List[Bool]()
    var n_keep = 0
    for k in range(r.vis.ngeom):
        var lb = labels[r.vis.src_geom[k]]
        var kp = lb.startswith("robot_gripper/") or lb.startswith("robot_moving_jaw")
        for pk in range(N_POOL):
            if lb.startswith(props[pk].name + "_"):
                kp = True
        keep.append(kp)
        if kp:
            n_keep += 1
    if n_keep == 0:
        raise Error("the mask keeps no geom: the body names changed")
    var groups = List[SurfaceGroup]()
    for pk in range(N_POOL):
        var pre: List[String] = [props[pk].name + "_"]
        groups.append(SurfaceGroup(
            props[pk].name, pre.copy(), ColourJitter(180.0, 0.45, 0.30, 0.0, 0.5),
        ))
    var no_cams = List[Int]()
    var colour_cfg = DomainRandConfig(
        True, UInt64(task_seed), 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0.0,
        0.0, 0.0, 0.0, 0.0,
    )
    var light_cfg = DomainRandConfig(
        True, UInt64(task_seed) + 1, 1.0, 40.0, 0.5, 0.10, 0.05, 0.6, 0.0, 2, 0.3,
        0.0, 0.0, 0.0, 0.0,
    )
    var colours = VisualRandomizer[RIG_DT](
        colour_cfg, groups^, r.vis, m, labels, no_cams.copy(), base_bg, RIG_DR_TARGET,
    )
    var out_w = List[Int]()
    var out_h = List[Int]()
    var ax_x = List[AreaAxis]()
    var ax_y = List[AreaAxis]()
    for v in range(N_VIEWS):
        out_w.append(crop[2] if v == 0 else RIG_CAM_W)
        out_h.append(crop[3] if v == 0 else RIG_CAM_H)
        ax_x.append(AreaAxis.make(out_w[v], resize))
        ax_y.append(AreaAxis.make(out_h[v], resize))
    var h_rgb = ctx.enqueue_create_host_buffer[RIG_DT](LANES * RIG_NPIX * 3)
    var h_seg = ctx.enqueue_create_host_buffer[RIG_DT](LANES * RIG_NPIX)
    var win = unsafe_alloc[Scalar[DType.uint8]](RIG_NPIX * 3).as_unsafe_any_origin()
    var view_bytes = resize * resize * 3
    var img_b = unsafe_alloc[Scalar[DType.uint8]](N_VIEWS * view_bytes).as_unsafe_any_origin()
    var hdr = unsafe_alloc[Scalar[DType.int32]](8).as_unsafe_any_origin()
    var rep = unsafe_alloc[Scalar[DType.int32]](8).as_unsafe_any_origin()
    var q_b = unsafe_alloc[Scalar[DType.float64]](PNQ).as_unsafe_any_origin()
    var pose_b = unsafe_alloc[Scalar[DType.float64]](9).as_unsafe_any_origin()
    var act_b = unsafe_alloc[Scalar[DType.float32]](MAX_CHUNK * 7).as_unsafe_any_origin()

    print("icil_sim_server: ready on", dir, "| device", ctx.device().get_name(), "| mask keeps",
          n_keep, "of", r.vis.ngeom, "geoms | views", resize, "x", resize,
          "| actions step the", "COMMANDED pose" if cmd_mode else "REACHED pose")
    var cmd = Pipe(String("cat ") + dir + "/cmd")
    var out = WritePipe(String("cat > ") + dir + "/rep")

    var tr = Tracker(penv)
    var cpose = List[Float64](length=9, fill=0.0)
    var jaw_open = True
    var frames = 0
    var episodes = 0
    while True:
        _read[DType.int32](cmd._fp, hdr, 32)
        var op = Int(hdr[unsafe_offset = 0])
        var n = Int(hdr[unsafe_offset = 1])
        if op == OP_QUIT:
            break
        if op == OP_RESET:
            var draw = Int(hdr[unsafe_offset = 2])
            _read[DType.float64](cmd._fp, q_b, PNQ * 8)
            var q0 = List[Float64]()
            for k in range(PNQ):
                q0.append(Float64(q_b[unsafe_offset = k]))
            # a prop is on the desk when it is not at its park pose
            var active = List[Int]()
            for k in range(N_POOL):
                var pp = park_pose(k)
                var dd = 0.0
                for j in range(3):
                    dd += (q0[prop_qadr(k) + j] - pp[j]) ** 2
                if sqrt(dd) > 0.01:
                    active.append(k)
            prig.reset_to(penv, q0, active)
            tr = Tracker(penv)
            _unfold(penv, prig, tr)
            cpose = rig.tool_pose(kenv, tr.ref_q)
            jaw_open = True
            frames = 0
            episodes += 1
            # the draw's colours, then the target trajectory's lights
            _ = colours.apply(draw, r.vis, m)
            var lights = VisualRandomizer[RIG_DT](
                light_cfg, List[SurfaceGroup](), r.vis, m, labels, no_cams.copy(),
                base_bg, RIG_DR_TARGET,
            )
            r.background = lights.apply(2 * draw, r.vis, m)
            lights.upload(ctx, r.vis, m)
        elif op == OP_STEP:
            if n < 1 or n > MAX_CHUNK:
                raise Error("icil_sim_server: a STEP of " + String(n) + " actions")
            _read[DType.float32](cmd._fp, act_b, n * 7 * 4)
            for s in range(n):
                var a = List[Float64]()
                for k in range(7):
                    a.append(Float64(act_b[unsafe_offset = s * 7 + k]))
                jaw_open = _act(
                    kenv, rig, penv, prig, tr, a, jaw_open, lo_jaw, cmd_mode, cpose,
                )
                frames += 1
        elif op == OP_SETTLE:
            for _s in range(n):
                tr.step(penv, prig)
        else:
            raise Error("icil_sim_server: unknown op " + String(op))

        # ── what the cameras see now ─────────────────────────────────────
        for k in range(PNQ):
            d.qpos.data[k] = Scalar[RIG_DT](Float64(penv.d.qpos.data[k]))
        forward_kinematics["cpu", RIG_DT, MD, LANES](d, m)
        d.qpos.upload_resident(ctx)
        d.xpos.upload_resident(ctx)
        d.xquat.upload_resident(ctx)
        for v in range(N_VIEWS):
            r.render(ctx, d, m, cams[v])
            ctx.enqueue_copy(h_rgb, r.rgb)
            ctx.enqueue_copy(h_seg, r.seg)
            ctx.synchronize()
            var p = h_rgb.unsafe_ptr()
            var sg = h_seg.unsafe_ptr()
            var x0 = crop[0] if v == 0 else 0
            var y0 = crop[1] if v == 0 else 0
            var ow = out_w[v]
            var oh = out_h[v]
            for y in range(oh):
                for x in range(ow):
                    var q = (y0 + y) * RIG_CAM_W + x0 + x
                    var sid = Int(sg[unsafe_offset = q])
                    var on = sid >= 0 and sid < len(keep) and keep[sid]
                    for c in range(3):
                        var bt = UInt8(0)
                        if on:
                            bt = rig_byte(Float64(p[unsafe_offset = q * 3 + c]))
                        win[unsafe_offset = (y * ow + x) * 3 + c] = bt
            var dst0 = v * view_bytes
            for oy in range(resize):
                for ox in range(resize):
                    var acc0 = 0.0
                    var acc1 = 0.0
                    var acc2 = 0.0
                    for ky in range(ax_y[v].start[oy], ax_y[v].start[oy + 1]):
                        var row = ax_y[v].idx[ky] * ow * 3
                        for kx in range(ax_x[v].start[ox], ax_x[v].start[ox + 1]):
                            var w = ax_y[v].w[ky] * ax_x[v].w[kx]
                            var s3 = row + ax_x[v].idx[kx] * 3
                            acc0 += w * Float64(Int(win[unsafe_offset = s3]))
                            acc1 += w * Float64(Int(win[unsafe_offset = s3 + 1]))
                            acc2 += w * Float64(Int(win[unsafe_offset = s3 + 2]))
                    var d3 = dst0 + (oy * resize + ox) * 3
                    img_b[unsafe_offset = d3] = UInt8(Int(acc0 + 0.5))
                    img_b[unsafe_offset = d3 + 1] = UInt8(Int(acc1 + 0.5))
                    img_b[unsafe_offset = d3 + 2] = UInt8(Int(acc2 + 0.5))

        for k in range(8):
            rep[unsafe_offset = k] = Int32(0)
        rep[unsafe_offset = 0] = Int32(MAGIC)
        rep[unsafe_offset = 1] = Int32(op)
        rep[unsafe_offset = 2] = Int32(frames)
        rep[unsafe_offset = 3] = Int32(1 if jaw_open else 0)
        for k in range(PNQ):
            q_b[unsafe_offset = k] = Float64(penv.d.qpos.data[k])
        var lp = prig.live_pose(penv)
        for k in range(9):
            pose_b[unsafe_offset = k] = lp[k]
        _write[DType.int32](out._fp, rep, 32)
        _write[DType.float64](out._fp, q_b, PNQ * 8)
        _write[DType.float64](out._fp, pose_b, 72)
        _write[DType.uint8](out._fp, img_b, N_VIEWS * view_bytes)
        _ = external_call["fflush", Int32](out._fp)
    print("icil_sim_server: done,", episodes, "episodes")
