"""The pseudo-demonstration generator: valid pseudo-task pairs on the prop pool,
rendered, in the store the SynthICL reference trainer reads. Steps P1b
and P1c of the track (`noeira/experimental/icil/README.md`); the store's contract is below.

    pixi run -e apple mojo run -I . examples/so101/icil_generate.mojo \\
        --pairs 20 --out runs/icil/smoke --preview 4

Per pair: a grasped prop A, another prop B, sometimes a third that only stands
there, one pseudo-task (`experimental/icil/pseudo_task.mojo`), two scenes
drawn independently (`experimental/icil/pool.sample_scene`). A pair is KEPT
when, on both scenes, the arm reaches the task and the physics rollout is true
(`icil_pairs_check.mojo` measures the yield: 58 % of draws on 27 Nov).

## What is rendered: THE PHYSICS ROLLOUT

Every frame is the physics env's state once the frame's reference has been
followed: the prop as it really sits between the jaws, and falling where it
is let go. The kinematic rollout is the plan and the filter, not the picture.

## What an episode shares, and what it re-draws

The two trajectories of an episode show THE SAME PROPS IN THE SAME COLOURS, as
a demonstration and its execution do. Per episode: each prop's colour (any
hue). Per trajectory: where the props stand, where the arm starts, and the
lights. The cameras do not move.

## The store

`<out>/episode_<n>.h5`, one per pair, two groups (`trajectory_0` the first
scene, `trajectory_1` the second; the trainer draws either as the context):

    images_front   u8 [T, h, w, 3]   the rig's OVERHEAD camera
    images_wrist   u8 [T, h, w, 3]   the rig's wrist camera
    images_side    u8 [T, h, w, 3]   the third camera (not on the real rig:
                                     `props/icil_side_cam.xml`)
    actions        f32 [T, 7]   reached fingertip delta to the next frame
                                (world m), the gripper's rotation delta as a
                                rotation vector (world), the jaw commanded
                                for the next frame (1 open, 0 closed); the
                                last row is zeros with the last jaw
    actions_cmd    f32 [T, 7]   the same step, of the COMMANDED tool pose (the
                                kinematic rollout's joints through the arm's
                                FK): even, and free of the arm's lag. `actions`
                                is what the tool reached; a trainer picks one.
    robot_states   f32 [T, 7]   fingertip point, rotation vector, jaw — read
                                by the trainer for statistics only
    waypoints_idx  i64 [K]      the frames a context shows
    assigned_wps   i64 [T]      the move each frame belongs to
    qpos           f64 [T, nq]  the sim state each frame was rendered from

and `<out>/manifest.tsv`: episode, task kind, A, B, the scene seeds, frames.
A two-view model trains on the first two image sets (`image_keys` and
`image_aux_num_views` in the reference's `make_configs`).

⚠ MASKED. A pixel is kept when the tracer's segmentation says it is a prop,
the gripper or its jaw; everything else is black, as in the reference's
training frames. Rendered at the rig's 320 x 240, 4 samples, calibrated look.

⚠ `--crop-front x0,y0,w,h`: the overhead camera sees the whole desk and the
props cover about 1.5 % of it. The store keeps this pixel window of it
instead. THE SAME WINDOW MUST BE CUT FROM THE REAL OVERHEAD FRAMES.

⚠ `--resize R`: every view is stored R x R (an exact area average,
`vision/area_resize.AreaAxis`; the 4:3 frame is squashed, as the trainer's own
resize would). The reference loader resizes EVERY frame of both trajectories
on the CPU at each read unless the stored size is already the model's: at
320 x 240 the loader was 92 % of a training step (27 Nov). 224 for the DINOv2
backbone, 256 for DINOv3.

`--mismatch`: the CONTROL store of the track's P2 gate. `trajectory_1` runs a
DIFFERENT task on the same props (another kind, or another grasped prop), so
whichever of the two the loader takes as the demonstration, it shows the wrong
task on the right objects. A model that reads the scene and not the
demonstration scores the same on this store as on a matched one. Never train
on it. The manifest's `kind_1 a_1 b_1` columns name the second task.
The second task comes from its own random stream, and colours and lights are
indexed by the DRAW, so with the same `--seed` and `--task-seed` a matched
store and a mismatched one hold the SAME `trajectory_0` wherever both kept the
draw (join on the manifest's `seed_0`): the comparison is paired
(`tools/icil/train_reference.py --control`).

`--wp-noise`: every move's target shifted per TRAJECTORY, as SynthICL's
generator does (`pseudo_task.perturbed`: +-5 mm per axis, 0.04 rad about a
random axis, its vertical part only; the last two steps exact). Without it
the two trajectories of a pair follow the same waypoints exactly, and a model
fitted to them has never seen a state off its path. It did not lift the closed loop (`noeira/experimental/icil/README.md`).

`--preview K`: for the first K pairs, `<out>/pair_<n>_<kind>.png` — per
trajectory and camera, the frames at `waypoints_idx`, side by side; and
`<out>/views.png`, the three cameras' first frame UNMASKED, to see what each
one frames.
"""

from std.memory.alloc import unsafe_alloc
from std.os import makedirs
from std.sys import argv
from std.time import perf_counter_ns

from max.gpu.host import DeviceContext
from noeira.envs.phyics3d_env import Phyics3dEnv
from noeira.experimental.icil.h5_episode import EpisodeFile, close_group, write_array
from noeira.experimental.icil.pool import (
    PoolEnv, PoolCfg, Rng, make_pool_rig, pool_props, sample_scene, prop_qadr,
    N_POOL, PNQ, POOL_FAMILY_PATH,
)
from noeira.experimental.icil.pseudo_task import (
    GraspRange, PseudoTask, sample_task, kin_rollout, phys_rollout, task_name,
    perturbed, N_TASK_KINDS, WP_NOISE_POS, WP_NOISE_ROT,
)
from noeira.experimental.icil.tower_kin import (
    TowerExpertEnv, make_rig, mat_mul, mat_t, mat_to_rotvec, rot_from_axes,
)
from noeira.io.png import save_png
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
from noeira.tasks.so101_tower_expert_plan import ACT, N_ARM
from noeira.tasks.so101_tower_rig import (
    RIG_DT, RIG_CAM_W, RIG_CAM_H, RIG_NPIX, RIG_SAMPLES, RIG_LOOK_CALIBRATED,
    RIG_DR_TARGET, apply_tower_look, rig_background, rig_byte,
    rig_visual_group_mask,
)
from noeira.tasks.spec import load_family
from noeira.utils.fmt import fixed
from noeira.vision.area_resize import AreaAxis

comptime KIN_TASK = "so101_tower_cube_in_bowl"
comptime LANES = 32
comptime MAX_T = 80
comptime N_VIEWS = 3
comptime FRAME_BYTES = RIG_NPIX * 3
comptime SHEET_COLS = 7
comptime MD = Phyics3dEnv[So101IcilModel, PoolCfg, RIG_DT, False].MD
comptime Renderer = BatchedCameraRenderer[
    RIG_DT, MD, LANES, RIG_CAM_W, RIG_CAM_H, False, False, RIG_SAMPLES
]


def _slice(ref q: List[Float64], start: Int, n: Int) -> List[Float64]:
    var out = List[Float64]()
    for i in range(n):
        out.append(q[start + i])
    return out^


def _camera(ref names: List[String], suffix: String) raises -> Int:
    for i in range(len(names)):
        if names[i].endswith(suffix):
            return i
    raise Error("no camera named *" + suffix + " in the pool scene")


def _rotvec(ref pose: List[Float64], f: Int) -> List[Float64]:
    var fz: List[Float64] = [pose[f * 9 + 3], pose[f * 9 + 4], pose[f * 9 + 5]]
    var gx: List[Float64] = [pose[f * 9 + 6], pose[f * 9 + 7], pose[f * 9 + 8]]
    return mat_to_rotvec(rot_from_axes(fz, gx))


def _delta_rotvec(ref pose: List[Float64], f: Int) -> List[Float64]:
    """The rotation from frame `f` to `f + 1`, in the world."""
    var fz0: List[Float64] = [pose[f * 9 + 3], pose[f * 9 + 4], pose[f * 9 + 5]]
    var gx0: List[Float64] = [pose[f * 9 + 6], pose[f * 9 + 7], pose[f * 9 + 8]]
    var g = f + 1
    var fz1: List[Float64] = [pose[g * 9 + 3], pose[g * 9 + 4], pose[g * 9 + 5]]
    var gx1: List[Float64] = [pose[g * 9 + 6], pose[g * 9 + 7], pose[g * 9 + 8]]
    return mat_to_rotvec(mat_mul(rot_from_axes(fz1, gx1), mat_t(rot_from_axes(fz0, gx0))))


def main() raises:
    var args = argv()
    var n_pairs = 4
    var seed0 = 30000
    var task_seed = 7
    var out_dir = String("runs/icil/smoke")
    var preview = 2
    var deflate = 4
    var max_draws = 0
    var crop: List[Int] = [0, 0, RIG_CAM_W, RIG_CAM_H]
    var resize = 0
    var mismatch = False
    var wp_noise = False
    var i = 1
    while i < len(args):
        var a = String(args[i])
        var more = i + 1 < len(args)
        if a == "--pairs" and more:
            n_pairs = Int(String(args[i + 1]))
            i += 1
        elif a == "--seed" and more:
            seed0 = Int(String(args[i + 1]))
            i += 1
        elif a == "--task-seed" and more:
            task_seed = Int(String(args[i + 1]))
            i += 1
        elif a == "--out" and more:
            out_dir = String(args[i + 1])
            i += 1
        elif a == "--preview" and more:
            preview = Int(String(args[i + 1]))
            i += 1
        elif a == "--deflate" and more:
            deflate = Int(String(args[i + 1]))
            i += 1
        elif a == "--max-draws" and more:
            max_draws = Int(String(args[i + 1]))
            i += 1
        elif a == "--mismatch":
            mismatch = True
        elif a == "--wp-noise":
            wp_noise = True
        elif a == "--resize" and more:
            resize = Int(String(args[i + 1]))
            i += 1
        elif a == "--crop-front" and more:
            var parts = String(args[i + 1]).split(",")
            if len(parts) != 4:
                raise Error("--crop-front needs x0,y0,w,h")
            for k in range(4):
                crop[k] = Int(String(parts[k]))
            if (
                crop[0] < 0 or crop[1] < 0 or crop[2] < 1 or crop[3] < 1
                or crop[0] + crop[2] > RIG_CAM_W or crop[1] + crop[3] > RIG_CAM_H
            ):
                raise Error("--crop-front is outside the 320 x 240 frame")
            i += 1
        else:
            raise Error(
                "usage: icil_generate.mojo [--pairs N] [--out DIR] [--seed S]"
                + " [--task-seed S] [--preview K] [--deflate L] [--max-draws N]"
                + " [--crop-front x0,y0,w,h] [--resize R] [--mismatch] [--wp-noise]; got " + a
            )
        i += 1
    if max_draws <= 0:
        max_draws = 20 * n_pairs
    makedirs(out_dir, exist_ok=True)

    print("=" * 78)
    print("so101_icil — PSEUDO-DEMONSTRATION PAIRS on the prop pool, SynthICL layout")
    print("=" * 78)
    print("  pairs", n_pairs, "->", out_dir, "| scenes from seed", seed0,
          "| tasks from seed", task_seed, "| previews", preview, "| overhead window",
          crop[0], crop[1], crop[2], crop[3], "| waypoint noise", wp_noise)

    var ctx = DeviceContext()
    var kenv = TowerExpertEnv(ctx)
    var rig = make_rig(kenv, String(KIN_TASK))
    var penv = PoolEnv(ctx)
    var prig = make_pool_rig(penv, rig.planner.arm.lo, rig.planner.arm.hi)
    var props = pool_props()
    var rng = Rng(UInt64(task_seed))
    var grasp = GraspRange()
    var graspable = List[Int]()
    for k in range(N_POOL):
        if props[k].graspable():
            graspable.append(k)

    # ── the renderer: the rig's pixels and look, on the pool scene ───────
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
    print("  device :", ctx.device().get_name(), "|", LANES, "lanes |", RIG_CAM_W, "x", RIG_CAM_H,
          "| cameras overhead", cams[0], "wrist", cams[1], "side", cams[2],
          "| mask keeps", n_keep, "of", r.vis.ngeom, "drawn geoms")
    if n_keep == 0:
        raise Error("the mask keeps no geom: the body names changed")

    # ── per episode: the props' colours. Per trajectory: the lights. ─────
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
    for v in range(N_VIEWS):
        out_w.append(crop[2] if v == 0 else RIG_CAM_W)
        out_h.append(crop[3] if v == 0 else RIG_CAM_H)
    var h_rgb = ctx.enqueue_create_host_buffer[RIG_DT](LANES * RIG_NPIX * 3)
    var h_seg = ctx.enqueue_create_host_buffer[RIG_DT](LANES * RIG_NPIX)
    var img = List[Pointer[Scalar[DType.uint8], MutAnyOrigin]]()
    for _v in range(N_VIEWS):
        img.append(
            unsafe_alloc[Scalar[DType.uint8]](MAX_T * FRAME_BYTES).as_unsafe_any_origin()
        )
    # `--resize`: what is written, when it is not the rendered window itself
    var img_r = List[Pointer[Scalar[DType.uint8], MutAnyOrigin]]()
    var ax_x = List[AreaAxis]()
    var ax_y = List[AreaAxis]()
    for v in range(N_VIEWS):
        var rr = resize if resize > 0 else 1
        img_r.append(
            unsafe_alloc[Scalar[DType.uint8]](MAX_T * rr * rr * 3).as_unsafe_any_origin()
        )
        ax_x.append(AreaAxis.make(out_w[v], rr))
        ax_y.append(AreaAxis.make(out_h[v], rr))
    var act_b = unsafe_alloc[Scalar[DType.float32]](MAX_T * 7).as_unsafe_any_origin()
    var actc_b = unsafe_alloc[Scalar[DType.float32]](MAX_T * 7).as_unsafe_any_origin()
    var st_b = unsafe_alloc[Scalar[DType.float32]](MAX_T * 7).as_unsafe_any_origin()
    var wp_b = unsafe_alloc[Scalar[DType.int64]](MAX_T).as_unsafe_any_origin()
    var as_b = unsafe_alloc[Scalar[DType.int64]](MAX_T).as_unsafe_any_origin()
    var q_b = unsafe_alloc[Scalar[DType.float64]](MAX_T * PNQ).as_unsafe_any_origin()
    var view_names: List[String] = [
        String("images_front"), String("images_wrist"), String("images_side"),
    ]
    var sheet_w = SHEET_COLS * RIG_CAM_W
    var sheet_h = 2 * N_VIEWS * RIG_CAM_H

    var written = 0
    var draws = 0
    var kept_px = List[Int](length=N_VIEWS, fill=0)
    var all_px = List[Int](length=N_VIEWS, fill=0)
    var manifest = String("episode\tkind\ta\tb\tseed_0\tseed_1\tframes_0\tframes_1\tkind_1\ta_1\tb_1\n")
    var t0 = perf_counter_ns()
    var t_render = 0
    var views_done = False
    var sheet_views = List[UInt8]()
    while written < n_pairs and draws < max_draws:
        var kind = rng.below(N_TASK_KINDS)
        var a = graspable[rng.below(len(graspable))]
        var b = rng.below(N_POOL - 1)
        if b >= a:
            b += 1
        var active: List[Int] = [a, b]
        if rng.below(2) == 0:
            var c = rng.below(N_POOL)
            if c != a and c != b:
                active.append(c)
        var task = sample_task(rng, kind, a, b, grasp, props)
        # the task of each trajectory: the same one, unless `--mismatch`
        var tasks: List[PseudoTask] = [task.copy(), task.copy()]
        var kinds: List[Int] = [kind, kind]
        var grasped: List[Int] = [a, a]
        var others: List[Int] = [b, b]
        if mismatch:
            var mrng = Rng(UInt64(task_seed) + UInt64(1000003) * UInt64(draws + 1))
            var kind2 = kind
            var a2 = a
            var b2 = b
            while kind2 == kind and a2 == a:
                kind2 = mrng.below(N_TASK_KINDS)
                var ca = active[mrng.below(len(active))]
                if not props[ca].graspable():
                    continue
                var cb = active[mrng.below(len(active))]
                if cb == ca:
                    continue
                a2 = ca
                b2 = cb
            tasks[1] = sample_task(mrng, kind2, a2, b2, grasp, props)
            kinds[1] = kind2
            grasped[1] = a2
            others[1] = b2
        var seeds: List[Int] = [seed0 + 2 * draws, seed0 + 2 * draws + 1]
        var draw = draws
        draws += 1
        var ns = List[Int]()
        var grips = List[List[Int]]()
        var wps = List[List[Int]]()
        var assigned = List[List[Int]]()
        var states = List[List[Float64]]()
        var poses = List[List[Float64]]()
        var cmds = List[List[Float64]]()
        var valid = True
        for j in range(2):
            var srng = Rng(UInt64(seeds[j]))
            var q0 = sample_scene(srng, active)
            prig.reset_to(penv, q0, active)
            var qs = prig.qpos(penv)
            var aj = grasped[j]
            var bj = others[j]
            # `--wp-noise`: from the scene's own stream, after the scene, so
            # a matched and a mismatched store still share `trajectory_0`
            var task_j = tasks[j].copy()
            if wp_noise:
                task_j = perturbed(tasks[j], srng, WP_NOISE_POS, WP_NOISE_ROT)
            var kin = kin_rollout(
                kenv, rig, task_j, _slice(qs, 0, 6), _slice(qs, prop_qadr(aj), 7),
                _slice(qs, prop_qadr(bj), 7), props[aj], props[bj], 0.02,
            )
            if not kin.ok:
                valid = False
                break
            var out = phys_rollout(penv, prig, kin, qs, active, aj, 3, 10)
            if not out.reproduced(25.0) or not out.even():
                valid = False
                break
            ns.append(kin.n)
            grips.append(kin.grip.copy())
            wps.append(kin.wp_idx.copy())
            assigned.append(kin.assigned.copy())
            states.append(out.states.copy())
            poses.append(out.poses.copy())
            # the commanded tool pose of every frame
            var cmd = List[Float64]()
            var q5 = List[Float64](length=N_ARM, fill=0.0)
            for f in range(kin.n):
                for i5 in range(N_ARM):
                    q5[i5] = kin.q[f * ACT + i5]
                var cp = rig.tool_pose(kenv, q5)
                for k in range(9):
                    cmd.append(cp[k])
            cmds.append(cmd^)
        if not valid:
            continue

        # the episode's prop colours, then (per trajectory) its lights
        _ = colours.apply(draw, r.vis, m)
        var file = EpisodeFile(out_dir + "/episode_" + String(written) + ".h5")
        var sheet = List[UInt8]()
        if written < preview:
            sheet = List[UInt8](length=sheet_w * sheet_h * 3, fill=UInt8(0))
        for j in range(2):
            var T = ns[j]
            var lights = VisualRandomizer[RIG_DT](
                light_cfg, List[SurfaceGroup](), r.vis, m, labels, no_cams.copy(),
                base_bg, RIG_DR_TARGET,
            )
            r.background = lights.apply(2 * draw + j, r.vis, m)
            lights.upload(ctx, r.vis, m)
            # ── pixels: the physics states, lanes = frames ───────────────
            var tr = perf_counter_ns()
            var done = 0
            while done < T:
                var n = T - done
                if n > LANES:
                    n = LANES
                for l in range(LANES):
                    var f = done + (l if l < n else 0)
                    for k in range(PNQ):
                        d.qpos.data[l * PNQ + k] = Scalar[RIG_DT](states[j][f * PNQ + k])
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
                    if not views_done and preview > 0:
                        # the three cameras' first frame, UNMASKED
                        if v == 0:
                            sheet_views = List[UInt8](
                                length=N_VIEWS * RIG_CAM_W * RIG_CAM_H * 3, fill=UInt8(0),
                            )
                        for y in range(RIG_CAM_H):
                            for x in range(RIG_CAM_W):
                                for c in range(3):
                                    sheet_views[
                                        (y * N_VIEWS * RIG_CAM_W + v * RIG_CAM_W + x) * 3 + c
                                    ] = rig_byte(Float64(
                                        p[unsafe_offset = (y * RIG_CAM_W + x) * 3 + c]
                                    ))
                        if v == N_VIEWS - 1:
                            save_png(
                                out_dir + "/views.png", sheet_views,
                                N_VIEWS * RIG_CAM_W, RIG_CAM_H, 3,
                            )
                            views_done = True
                    var x0 = crop[0] if v == 0 else 0
                    var y0 = crop[1] if v == 0 else 0
                    var ow = out_w[v]
                    var oh = out_h[v]
                    for l in range(n):
                        var base = (done + l) * ow * oh * 3
                        for y in range(oh):
                            for x in range(ow):
                                var q = (y0 + y) * RIG_CAM_W + x0 + x
                                var sid = Int(sg[unsafe_offset = l * RIG_NPIX + q])
                                var on = sid >= 0 and sid < len(keep) and keep[sid]
                                all_px[v] += 1
                                if on:
                                    kept_px[v] += 1
                                for c in range(3):
                                    var bt = UInt8(0)
                                    if on:
                                        bt = rig_byte(Float64(
                                            p[unsafe_offset = (l * RIG_NPIX + q) * 3 + c]
                                        ))
                                    img[v][unsafe_offset = base + (y * ow + x) * 3 + c] = bt
                done += n
            t_render += perf_counter_ns() - tr
            # ── labels, from the physics rollout's own tool poses ────────
            for f in range(T):
                var jaw_next = grips[j][f + 1] if f + 1 < T else grips[j][f]
                if f + 1 < T:
                    var dr = _delta_rotvec(poses[j], f)
                    for k in range(3):
                        act_b[unsafe_offset = f * 7 + k] = Float32(
                            poses[j][(f + 1) * 9 + k] - poses[j][f * 9 + k]
                        )
                        act_b[unsafe_offset = f * 7 + 3 + k] = Float32(dr[k])
                else:
                    for k in range(6):
                        act_b[unsafe_offset = f * 7 + k] = Float32(0.0)
                act_b[unsafe_offset = f * 7 + 6] = Float32(jaw_next)
                if f + 1 < T:
                    var dc = _delta_rotvec(cmds[j], f)
                    for k in range(3):
                        actc_b[unsafe_offset = f * 7 + k] = Float32(
                            cmds[j][(f + 1) * 9 + k] - cmds[j][f * 9 + k]
                        )
                        actc_b[unsafe_offset = f * 7 + 3 + k] = Float32(dc[k])
                else:
                    for k in range(6):
                        actc_b[unsafe_offset = f * 7 + k] = Float32(0.0)
                actc_b[unsafe_offset = f * 7 + 6] = Float32(jaw_next)
                var rv = _rotvec(poses[j], f)
                for k in range(3):
                    st_b[unsafe_offset = f * 7 + k] = Float32(poses[j][f * 9 + k])
                    st_b[unsafe_offset = f * 7 + 3 + k] = Float32(rv[k])
                st_b[unsafe_offset = f * 7 + 6] = Float32(grips[j][f])
                as_b[unsafe_offset = f] = Int64(assigned[j][f])
                for k in range(PNQ):
                    q_b[unsafe_offset = f * PNQ + k] = states[j][f * PNQ + k]
            for k in range(len(wps[j])):
                wp_b[unsafe_offset = k] = Int64(wps[j][k])
            var g = file.group(String("trajectory_") + String(j))
            for v in range(N_VIEWS):
                if resize > 0:
                    var ow = out_w[v]
                    var oh = out_h[v]
                    for f in range(T):
                        var src0 = f * ow * oh * 3
                        var dst0 = f * resize * resize * 3
                        for oy in range(resize):
                            for ox in range(resize):
                                var acc0 = 0.0
                                var acc1 = 0.0
                                var acc2 = 0.0
                                for ky in range(ax_y[v].start[oy], ax_y[v].start[oy + 1]):
                                    var row = src0 + ax_y[v].idx[ky] * ow * 3
                                    for kx in range(ax_x[v].start[ox], ax_x[v].start[ox + 1]):
                                        var w = ax_y[v].w[ky] * ax_x[v].w[kx]
                                        var s3 = row + ax_x[v].idx[kx] * 3
                                        acc0 += w * Float64(Int(img[v][unsafe_offset = s3]))
                                        acc1 += w * Float64(Int(img[v][unsafe_offset = s3 + 1]))
                                        acc2 += w * Float64(Int(img[v][unsafe_offset = s3 + 2]))
                                var d3 = dst0 + (oy * resize + ox) * 3
                                img_r[v][unsafe_offset = d3] = UInt8(Int(acc0 + 0.5))
                                img_r[v][unsafe_offset = d3 + 1] = UInt8(Int(acc1 + 0.5))
                                img_r[v][unsafe_offset = d3 + 2] = UInt8(Int(acc2 + 0.5))
                    write_array[DType.uint8](
                        g, view_names[v], [T, resize, resize, 3], img_r[v], deflate,
                    )
                else:
                    write_array[DType.uint8](
                        g, view_names[v], [T, out_h[v], out_w[v], 3], img[v], deflate,
                    )
            write_array[DType.float32](g, String("actions"), [T, 7], act_b)
            write_array[DType.float32](g, String("actions_cmd"), [T, 7], actc_b)
            write_array[DType.float32](g, String("robot_states"), [T, 7], st_b)
            write_array[DType.int64](g, String("waypoints_idx"), [len(wps[j])], wp_b)
            write_array[DType.int64](g, String("assigned_wps"), [T], as_b)
            write_array[DType.float64](g, String("qpos"), [T, PNQ], q_b)
            close_group(g)
            if written < preview:
                for col in range(SHEET_COLS):
                    if col >= len(wps[j]):
                        break
                    var f = wps[j][col]
                    for v in range(N_VIEWS):
                        var row0 = (j * N_VIEWS + v) * RIG_CAM_H
                        var ow = out_w[v]
                        var oh = out_h[v]
                        for y in range(oh):
                            for x in range(ow):
                                var src = f * ow * oh * 3 + (y * ow + x) * 3
                                var dst = ((row0 + y) * sheet_w + col * RIG_CAM_W + x) * 3
                                for c in range(3):
                                    sheet[dst + c] = img[v][unsafe_offset = src + c]
        if written < preview:
            save_png(
                out_dir + "/pair_" + String(written) + "_" + task_name(kind) + "_"
                + props[a].name + "_" + props[b].name + ".png",
                sheet, sheet_w, sheet_h, 3,
            )
        manifest += (
            String(written) + "\t" + task_name(kind) + "\t" + props[a].name + "\t"
            + props[b].name + "\t" + String(seeds[0]) + "\t" + String(seeds[1]) + "\t"
            + String(ns[0]) + "\t" + String(ns[1]) + "\t" + task_name(kinds[1]) + "\t"
            + props[grasped[1]].name + "\t" + props[others[1]].name + "\n"
        )
        written += 1
        print("  episode", written - 1, "|", task_name(kind), props[a].name, "/",
              props[b].name, "| props on the desk", len(active), "| frames", ns[0],
              ns[1], "| draws so far", draws)

    with open(out_dir + "/manifest.tsv", "w") as fh:
        fh.write(manifest)
    var secs = Float64(perf_counter_ns() - t0) / 1e9
    print("-" * 78)
    print("  wrote", written, "pairs from", draws, "draws in", fixed(secs, 1),
          "s | rendering", fixed(Float64(t_render) / 1e9, 1), "s ->", out_dir)
    for v in range(N_VIEWS):
        print("   ", view_names[v], out_w[v], "x", out_h[v], "| kept pixels",
              fixed(100.0 * Float64(kept_px[v]) / Float64(all_px[v] if all_px[v] > 0 else 1), 1),
              "%")
    if written < n_pairs:
        raise Error("only " + String(written) + " pairs in " + String(draws) + " draws")
