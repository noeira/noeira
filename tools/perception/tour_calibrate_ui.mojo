"""Calibrate a head's cameras with the board on screen: aim, sweep, look, solve.

    pixi run build-imgui                   # ONCE, the UI
    pixi run build-opencv                  # ONCE, the cameras and the board's detector

    tour_calibrate_ui --dir D [--session FILE] [--square-mm 30] [--square-y-mm S] [--marker-mm 22] [--board 5x7]
                      [--preview 1280x960 | --preview none] [--port /dev/ttyACM0]
                      [--window 1600x900] [--font 1.0] [--min-corners 12] [--boot 0]
    tour_calibrate_ui --dir D --check      # no window: cameras, detection, head and plan, then out

`D` is a calibration tour (`noeira/perception/tour_log.mojo`); with `--session` it is started if it does not
exist. What is already recorded in it is read back, so the window can be closed and opened again.

## What you do

1. Prop the board somewhere in front of the head. NOTHING HAS TO BE MEASURED OR EXACT: where the board is,
   how far and how tilted, is solved from the images. It must be FLAT, and it must NOT MOVE during a sweep.
2. Look at the two live views: the corners found are drawn on the board, and their count is in the panel.
3. **start sweep**: the head visits the session's views; each still frame is saved and shown with its
   corners, and the cells of each image where corners were seen fill in green.
4. Move the board (nearer, farther, lower, turned) and sweep again. Aim for the cells still empty, and for
   at least one board near (0.4 m) and one far (0.8 m), one leaning and one turned.
5. **calibrate**: the lenses, the pair and the neck's check appear below the views and are written to
   `D/pair_calibration.json`. Sweep again and calibrate again if a number is not good yet.

## ⚠⚠ THE HEAD MOVES ONLY FROM A BUTTON, AND ONLY TWO BUTTONS MOVE IT

**start sweep** and **centre the head**. Nothing moves at start-up, the plan is checked against the servos'
limits before the torque comes on, and the torque goes off at the end of a sweep, on **STOP**, on any error
and when the window closes. A run that dies with the torque on leaves a head that only resists being turned:
`tour_record release` turns it off.

## Two camera modes, and why

The size the tour records in (the session's: 2048 x 1536 uncompressed on this head) gives one frame every
1.75 s, which is no way to aim a board. So between sweeps the cameras run in a fast mode (`--preview`,
1280 x 960 MJPG at 30 fps) and are reopened in the session's mode for each sweep. `--preview none` keeps the
session's mode throughout.

⚠ THE PREVIEW FINDS FEWER CORNERS THAN THE SWEEP WILL: it has 1.6 times fewer pixels across the board. A
board the preview finds is found by the sweep; one it misses at 0.8 m may still be found.

⚠ NOTHING IS CALIBRATED FROM THE PREVIEW. Only the sweep's saved frames are used.

## What "enough" is

The panel counts, per camera, the views in which the board was found and the cells of the image covered,
and the frames in which BOTH cameras found it (they give the pair). The solver needs 10 views per camera
and 5 frames with both; a calibration worth keeping has several times that, the image's border cells
covered, and `turns seen / read` within 1 % of 1 on both axes. That last number is the one the fit did not
produce (see `noeira/perception/tour_calibration.mojo`).
"""

from std.math import pi
from std.os.path import exists
from std.sys import argv
from std.time import perf_counter_ns

from noeira.io.json import load_json
from noeira.perception.tour_calibration import (
    GRID_X, GRID_Y, MIN_PAIR_FRAMES, MIN_VIEWS, BoardSpec, Coverage, Sight, calibrate_from_sights, detect_tour, r3,
    sight_of, write_calibration,
)
from noeira.perception.tour_log import (
    KIND_SWEEP, ROLE_VOID, TourFrame, TourPlacement, create_tour, parse_session, read_tour, resume_tour,
    void_placement,
)
from noeira.perception.tour_rig import Clock, Shot, open_cameras, plan_refusal, save_shot, sweep_plan
from noeira.render.imgui import (
    IgTexture, ig_begin_panel, ig_begin_window, ig_button, ig_end, ig_last_item_rect, ig_overlay_line,
    ig_progress_bar, ig_same_line, ig_separator, ig_separator_text, ig_set_font_scale, ig_text, ig_text_colored,
    ig_text_disabled, ig_text_wrapped,
)
from noeira.render.renderer3d import Renderer3D
from noeira.robot.pan_tilt import NeckSettle, PanTiltNeck
from noeira.vision.camera_thread import CameraReader

comptime TEX_W = 1024
comptime TEX_H = 768
"""The views are drawn from textures of this size, whatever the cameras' mode."""
comptime PANEL_W = 350

comptime MODE_AIM = 0
comptime MODE_SETTLE = 1
comptime MODE_TAKE = 2
comptime MODE_CENTRE = 3

comptime ACT_NONE = 0
comptime ACT_SWEEP = 1
comptime ACT_CENTRE = 2
comptime ACT_CALIBRATE = 3
comptime ACT_VOID = 4

comptime GREEN = 0xFF40E060
comptime AMBER = 0xFF20A0FF
"""ImGui packs colours ABGR."""


def opt(args: List[String], name: String, default: String) -> String:
    for i in range(len(args)):
        if args[i] == name and i + 1 < len(args):
            return args[i + 1].copy()
    return default.copy()


def has(args: List[String], name: String) -> Bool:
    for i in range(len(args)):
        if args[i] == name:
            return True
    return False


def pair_of(text: String, what: String) raises -> Tuple[Int, Int]:
    var parts = text.split("x")
    if len(parts) != 2:
        raise Error("tour_calibrate_ui: " + what + " is WIDTHxHEIGHT, not '" + text + "'")
    return (Int(String(parts[0])), Int(String(parts[1])))


def deg1(a: Float64) -> String:
    var v = a * 180.0 / pi
    var r = Float64(Int(v * 10.0 + 0.5) if v >= 0.0 else -Int(0.5 - v * 10.0)) / 10.0
    return String(r)


def to_rgba(src: List[UInt8], sw: Int, sh: Int, mut rgba: List[UInt8]):
    """An RGB frame of any size onto the view's texture, nearest pixel."""
    for y in range(TEX_H):
        var row = (y * sh // TEX_H) * sw
        for x in range(TEX_W):
            var s = (row + x * sw // TEX_W) * 3
            var d = (y * TEX_W + x) * 4
            rgba[d] = src[s]
            rgba[d + 1] = src[s + 1]
            rgba[d + 2] = src[s + 2]
            rgba[d + 3] = 255


def stop_all(mut cams: List[CameraReader]):
    for i in range(len(cams)):
        try:
            cams[i].stop()
        except e:
            pass


def frames_with_all(sights: List[List[Sight]], n_frames: Int) -> Int:
    """Frames in which every camera found the board."""
    var count = List[Int](length=n_frames, fill=0)
    for s in range(len(sights)):
        for i in range(len(sights[s])):
            if sights[s][i].frame < n_frames:
                count[sights[s][i].frame] += 1
    var n = 0
    for f in range(n_frames):
        if count[f] == len(sights):
            n += 1
    return n


def main() raises:
    var raw = argv()
    var args = List[String]()
    for i in range(1, len(raw)):
        args.append(String(raw[i]))
    var dir = opt(args, "--dir", "")
    if dir.byte_length() == 0:
        raise Error("tour_calibrate_ui: --dir is required (see the file's header)")
    var shape = pair_of(opt(args, "--board", "5x7"), "--board")
    var square_given = opt(args, "--square-mm", "")
    var square_mm = square_given.copy() if square_given.byte_length() > 0 else String("30")
    var spec = BoardSpec(
        shape[0], shape[1], Float64(square_mm) / 1000.0, Float64(opt(args, "--marker-mm", "22")) / 1000.0,
        Float64(opt(args, "--square-y-mm", square_mm)) / 1000.0,
    )
    var min_corners = Int(opt(args, "--min-corners", "12"))
    var boot = Int(opt(args, "--boot", "0"))
    var win = pair_of(opt(args, "--window", "1600x900"), "--window")
    var preview_arg = opt(args, "--preview", "1280x960")
    var use_preview = preview_arg != "none"
    var pw = 0
    var ph = 0
    if use_preview:
        var pp = pair_of(preview_arg, "--preview")
        pw = pp[0]
        ph = pp[1]

    # ── the tour: started, or read back with the board found again in what it holds ──
    if not exists(dir + "/session.json"):
        var from_file = opt(args, "--session", "")
        if from_file.byte_length() == 0:
            raise Error("tour_calibrate_ui: " + dir + " is not a tour: give --session FILE to start it")
        var fresh = parse_session(load_json(from_file))
        fresh.clock = "Unix time, ns: time(2) at the start of each run plus the run's monotonic clock"
        _ = create_tour(dir, fresh)
        print("tour started in " + dir)
    var w = resume_tour(dir)
    var n_streams = len(w.session.streams)
    var first_role = String("")
    if len(w.session.sweeps) > 0:
        first_role = w.session.sweeps[0].role.copy()
    var role = opt(args, "--role", first_role)
    var sw = w.session.sweep_of(role)
    if sw < 0:
        raise Error("tour_calibrate_ui: the session has no sweep for the role '" + role + "'")
    var plan = sweep_plan(w.session, sw)
    var chain = w.session.neck.copy()
    var full_w = w.session.streams[0].width
    var full_h = w.session.streams[0].height

    var sights = List[List[Sight]]()
    var covers = List[Coverage]()
    var place_of_frame = List[Int]()
    var live_places = List[Int]()
    # The placements not given up, oldest first.
    var before = read_tour(dir)
    for f in range(len(before.frames)):
        place_of_frame.append(before.frames[f].placement)
    for p in range(len(before.placements)):
        if before.placements[p].role != ROLE_VOID:
            live_places.append(p)
    if len(before.frames) > 0:
        print("reading the board in the " + String(len(before.frames)) + " frames already recorded ...")
    for s in range(n_streams):
        var cover = Coverage(w.session.streams[s].width, w.session.streams[s].height)
        var found = detect_tour(before, s, spec, min_corners, cover)
        if len(before.frames) > 0:
            print("  " + w.session.streams[s].name + ": the board in " + String(len(found)) + " frames")
        sights.append(found^)
        covers.append(cover^)
    var n_both = frames_with_all(sights, len(place_of_frame))

    # ── the head: opened, read, nothing written ──
    var neck = PanTiltNeck(opt(args, "--port", "/dev/ttyACM0"))
    var refused = plan_refusal(plan, chain, neck)
    var clock = Clock()
    var at = neck.read()
    var torque = neck.torque_on()

    var board = spec.open()
    var board_xyz = spec.corner_xyz(board)
    var corners = List[Float32]()
    var ids = List[Int32]()

    print("cameras:")
    var full = not use_preview
    # The cameras are in the session's mode (the one a sweep records in).
    var cams = open_cameras(w.session) if full else open_cameras(w.session, pw, ph, "MJPG", 30.0)
    var cur_w = full_w if full else pw
    var cur_h = full_h if full else ph
    var aim = List[List[UInt8]]()
    for i in range(n_streams):
        aim.append(List[UInt8](length=cams[i].frame_bytes(), fill=0))

    if has(args, "--check"):
        # no window: what the aiming mode gives for three seconds, then out. Nothing moves, nothing is written.
        var t_end = Int(perf_counter_ns()) + 3_000_000_000
        var got = List[Int](length=n_streams, fill=0)
        var best = List[Int](length=n_streams, fill=0)
        var worst_ms = 0.0
        while Int(perf_counter_ns()) < t_end:
            for i in range(n_streams):
                if cams[i].take_latest(aim[i]) > 0:
                    var t0 = Int(perf_counter_ns())
                    var n = board.detect(aim[i], cur_w, cur_h, 3, corners, ids)
                    worst_ms = max(worst_ms, Float64(Int(perf_counter_ns()) - t0) * 1.0e-6)
                    got[i] += 1
                    best[i] = max(best[i], n)
        for i in range(n_streams):
            print("  " + w.session.streams[i].name + ": " + String(got[i]) + " frames looked at in 3 s (" + String(cams[i].frames_delivered())
                  + " delivered), at most " + String(best[i]) + " of " + String(spec.corners()) + " corners found")
        print("  detection: " + r3(worst_ms) + " ms at worst for a " + String(cur_w) + "x" + String(cur_h) + " frame")
        print("head: pan " + deg1(chain.pan_of(at.pan_steps)) + " deg, tilt " + deg1(chain.tilt_of(at.tilt_steps)) + " deg, torque " + ("ON" if torque else "off"))
        print("sweep of " + String(plan.count()) + " views: " + ("within the servos' limits" if refused.byte_length() == 0 else "REFUSED, " + refused))
        stop_all(cams)
        board.close()
        return

    var r = Renderer3D(win[0], win[1])
    var title = String("head calibration: ") + dir
    try:
        r.init(title)
    except e:
        stop_all(cams)
        raise Error("tour_calibrate_ui: no window (" + String(e) + "): run it from the desktop session of the machine the head is on")
    if not r.imgui_init():
        stop_all(cams)
        raise Error("tour_calibrate_ui: ImGui declined this device")
    ig_set_font_scale(Float32(Float64(opt(args, "--font", "1.0"))))
    var texes = List[IgTexture]()
    for _ in range(n_streams):
        texes.append(IgTexture(r.device.value(), TEX_W, TEX_H))
    var rgba = List[UInt8](length=TEX_W * TEX_H * 4, fill=0)

    var view_w = Float32((win[0] - PANEL_W - 30 - 20 * n_streams) // n_streams)
    var view_h = view_w * 0.75
    var shown = List[List[Float32]]()
    # The corners drawn on each view, xy in the pixels of the frame they were found in.
    var shown_w = List[Int]()
    var fresh_at = List[Int]()
    var has_new = List[Bool]()
    var turn = 0
    var detect_ms = 0.0
    for _ in range(n_streams):
        shown.append(List[Float32]())
        shown_w.append(cur_w)
        fresh_at.append(0)
        has_new.append(False)

    var mode = MODE_AIM
    var pending = ACT_NONE
    var status = String("put the board down where it cannot move, look at the views, then start a sweep") if refused.byte_length() == 0 else String("the sweep is refused: ") + refused
    var shot = Shot()
    var settle = NeckSettle()
    var t_state = 0
    var view = 0
    var attempt = 0
    var cur_p = -1
    var sweep_saved = 0
    var sweep_both = 0
    var sweep_seen = List[Int](length=n_streams, fill=0)
    var void_asked_at = 0
    var neck_read_at = 0
    var results = List[String]()
    var result_note = String("")
    var pan_ratio = 0.0
    var tilt_ratio = 0.0
    var moved_note = String("")
    var sweeping = False
    # From **start sweep** until its placement is finished, stopped or failed.
    var quit = False

    try:
        while not r.check_quit() and not quit:
            var now = Int(perf_counter_ns())
            var failure = String("")
            var stopped = False

            # ── what a button asked for at the last frame (its message has been drawn) ──
            var act = pending
            pending = ACT_NONE
            try:
                if act == ACT_SWEEP or act == ACT_CENTRE:
                    if neck.torque_on():
                        status = String("the torque is already on (another run?): press release first")
                    elif act == ACT_SWEEP and refused.byte_length() > 0:
                        status = String("the sweep is refused: ") + refused
                    elif act == ACT_CENTRE:
                        neck.arm()
                        neck.goto(chain.pan_steps(0.0), chain.tilt_steps(0.0))
                        settle = NeckSettle()
                        t_state = now
                        mode = MODE_CENTRE
                        status = String("going to the centre")
                    else:
                        if not full:
                            # `full` first: if the cameras do not come up, the end of the loop reopens the aiming mode
                            stop_all(cams)
                            full = True
                            cur_w = full_w
                            cur_h = full_h
                            cams = open_cameras(w.session)
                        cur_p = w.add_placement(TourPlacement(
                            "board_" + String(w.next_placement), role, "static", 0.0, 0.0, 0.0, 0.0, 0.01, pi / 180.0,
                        ))
                        live_places.append(cur_p)
                        sweep_saved = 0
                        sweep_both = 0
                        for i in range(n_streams):
                            sweep_seen[i] = 0
                        view = 0
                        attempt = 0
                        sweeping = True
                        neck.arm()
                        neck.goto(chain.pan_steps(plan.pans[0]), chain.tilt_steps(plan.tilts[0]))
                        settle = NeckSettle()
                        t_state = Int(perf_counter_ns())
                        mode = MODE_SETTLE
                        status = String("placement ") + String(cur_p) + ": sweeping"
                elif act == ACT_VOID and len(live_places) > 0:
                    var gone = live_places[len(live_places) - 1]
                    void_placement(dir, gone)
                    _ = live_places.pop()
                    for s in range(n_streams):
                        var kept = List[Sight]()
                        var cover = Coverage(w.session.streams[s].width, w.session.streams[s].height)
                        for i in range(len(sights[s])):
                            if place_of_frame[sights[s][i].frame] != gone:
                                cover.add(sights[s][i])
                                kept.append(sights[s][i].copy())
                        sights[s] = kept^
                        covers[s] = cover^
                    n_both = frames_with_all(sights, len(place_of_frame))
                    status = String("placement ") + String(gone) + " given up: its frames stay on disk and are not used"
                elif act == ACT_CALIBRATE:
                    w.flush()
                    var tour = read_tour(dir)
                    var t0 = Int(perf_counter_ns())
                    var cal = calibrate_from_sights(tour, sights, spec.square_m, boot, spec.square_y_m)
                    write_calibration(dir, cal)
                    results = cal.lines.copy()
                    pan_ratio = cal.pan_ratio
                    tilt_ratio = cal.tilt_ratio
                    moved_note = String("")
                    for i in range(len(cal.moved)):
                        moved_note += (", " if i > 0 else "") + String(cal.moved[i])
                    result_note = String("from ") + String(len(live_places)) + " placements, " + String(n_both) + " frames with both cameras"
                    status = String("solved in ") + r3(Float64(Int(perf_counter_ns()) - t0) * 1.0e-9) + " s; written to " + dir + "/pair_calibration.json"
            except e:
                failure = String(e)

            # ── the sweep, one step per frame drawn ──
            try:
                if mode == MODE_AIM:
                    # every queue is emptied at every frame drawn, but ONE view is searched and redrawn per
                    # frame, in turn: a search costs 40 ms, and two in one frame make the buttons sluggish
                    for i in range(n_streams):
                        if cams[i].take_latest(aim[i]) > 0:
                            has_new[i] = True
                    turn = (turn + 1) % n_streams
                    if has_new[turn] and now - fresh_at[turn] > 120_000_000:
                        var i = turn
                        has_new[i] = False
                        fresh_at[i] = now
                        var t0 = Int(perf_counter_ns())
                        var n = board.detect(aim[i], cur_w, cur_h, 3, corners, ids)
                        detect_ms = Float64(Int(perf_counter_ns()) - t0) * 1.0e-6
                        shown[i] = List[Float32]()
                        for k in range(n * 2):
                            shown[i].append(corners[k])
                        shown_w[i] = cur_w
                        to_rgba(aim[i], cur_w, cur_h, rgba)
                        _ = texes[i].upload(rgba)
                    if now - neck_read_at > 200_000_000:
                        neck_read_at = now
                        at = neck.read()
                        torque = neck.torque_on()
                elif mode == MODE_SETTLE:
                    if settle.poll(neck):
                        shot.start(cams, neck, 1)
                        mode = MODE_TAKE
                    elif now - t_state > 10_000_000_000:
                        attempt += 1
                        if attempt >= 2:
                            failure = String("the head did not come to rest at view ") + String(view)
                        else:
                            neck.goto(chain.pan_steps(plan.pans[view]), chain.tilt_steps(plan.tilts[view]))
                            settle = NeckSettle()
                            t_state = now
                elif mode == MODE_TAKE:
                    if shot.poll(cams, neck, clock):
                        if not shot.still():
                            attempt += 1
                            if attempt >= 2:
                                failure = String("the head moved during the frame at view ") + String(view)
                            else:
                                neck.goto(chain.pan_steps(plan.pans[view]), chain.tilt_steps(plan.tilts[view]))
                                settle = NeckSettle()
                                t_state = now
                                mode = MODE_SETTLE
                        else:
                            var f = TourFrame(cur_p, KIND_SWEEP, 0)
                            f.pan_cmd = plan.pans[view]
                            f.tilt_cmd = plan.tilts[view]
                            var fi = save_shot(w, shot, f^, clock)
                            while len(place_of_frame) <= fi:
                                place_of_frame.append(cur_p)
                            var seen_by = 0
                            for i in range(n_streams):
                                var n = board.detect(shot.pixels[i], full_w, full_h, 3, corners, ids)
                                shown[i] = List[Float32]()
                                for k in range(n * 2):
                                    shown[i].append(corners[k])
                                shown_w[i] = full_w
                                if n >= min_corners:
                                    var s = sight_of(fi, n, corners, ids, board_xyz)
                                    covers[i].add(s)
                                    sights[i].append(s^)
                                    sweep_seen[i] += 1
                                    seen_by += 1
                                to_rgba(shot.pixels[i], full_w, full_h, rgba)
                                _ = texes[i].upload(rgba)
                            if seen_by == n_streams:
                                sweep_both += 1
                                n_both += 1
                            at = shot.after
                            sweep_saved += 1
                            view += 1
                            attempt = 0
                            settle = NeckSettle()
                            t_state = Int(perf_counter_ns())
                            if view >= plan.count():
                                neck.goto(chain.pan_steps(0.0), chain.tilt_steps(0.0))
                                mode = MODE_CENTRE
                            else:
                                neck.goto(chain.pan_steps(plan.pans[view]), chain.tilt_steps(plan.tilts[view]))
                                mode = MODE_SETTLE
                    elif shot.waited_s() > 20.0:
                        failure = String("no frame from a camera in 20 s")
                elif mode == MODE_CENTRE:
                    if settle.poll(neck) or now - t_state > 10_000_000_000:
                        neck.release()
                        torque = False
                        w.flush()
                        mode = MODE_AIM
                        if sweeping:
                            status = String("placement ") + String(cur_p) + ": " + String(sweep_saved) + " views saved, the board in " + String(sweep_both) + " with every camera. Move the board and sweep again, or calibrate"
                            sweeping = False
                        else:
                            status = String("at the centre, torque off")
            except e:
                failure = String(e)

            # ── the window ──
            r.imgui_new_frame()
            ig_begin_panel(String("panel"), 0.0, 0.0, Float32(PANEL_W), Float32(win[1]))
            ig_separator_text(String("tour"))
            ig_text_wrapped(dir.copy())
            ig_text(String("board ") + String(spec.squares_x) + "x" + String(spec.squares_y) + ", squares " + String(spec.square_m * 1000.0) + " mm")
            if spec.square_y_m != spec.square_m:
                ig_text(String("  and ") + String(spec.square_y_m * 1000.0) + " mm along the " + String(spec.squares_y))
            if square_given.byte_length() == 0:
                ig_text_colored(String("as designed, NOT measured: --square-mm"), 1.0, 0.7, 0.2)

            ig_separator_text(String("head"))
            ig_text(String("pan  ") + deg1(chain.pan_of(at.pan_steps)) + " deg, left +   (step " + String(at.pan_steps) + ")")
            ig_text(String("tilt ") + deg1(chain.tilt_of(at.tilt_steps)) + " deg, up +     (step " + String(at.tilt_steps) + ")")
            if mode != MODE_AIM or torque:
                ig_text_colored(String("TORQUE ON"), 1.0, 0.3, 0.3)
            else:
                ig_text_disabled(String("torque off: the head can be turned by hand"))

            ig_separator_text(String("cameras"))
            if full:
                ig_text(String("recording mode ") + String(cur_w) + "x" + String(cur_h) + " " + w.session.streams[0].pixel_format)
            else:
                ig_text(String("aiming mode ") + String(cur_w) + "x" + String(cur_h) + " MJPG (not recorded)")
            for i in range(n_streams):
                var n = len(shown[i]) // 2
                var line = w.session.streams[i].name + ": " + String(n) + " of " + String(spec.corners()) + " corners"
                if n >= min_corners:
                    ig_text_colored(line, 0.3, 0.9, 0.4)
                elif n > 0:
                    ig_text_colored(line, 1.0, 0.7, 0.2)
                else:
                    ig_text_disabled(line)
            if mode == MODE_AIM:
                ig_text_disabled(String("detection ") + r3(detect_ms) + " ms a frame")

            ig_separator_text(String("recorded"))
            ig_text(String(len(live_places)) + " board positions, " + String(len(place_of_frame)) + " frames")
            for i in range(n_streams):
                var line = w.session.streams[i].name + ": " + String(covers[i].views) + " views, cells " + String(covers[i].filled()) + "/" + String(GRID_X * GRID_Y) + ", border " + String(covers[i].edge()) + "/" + String(2 * GRID_X + 2 * GRID_Y - 4)
                if covers[i].views >= 4 * MIN_VIEWS and covers[i].filled() >= 40:
                    ig_text_colored(line, 0.3, 0.9, 0.4)
                elif covers[i].views >= MIN_VIEWS:
                    ig_text_colored(line, 1.0, 0.7, 0.2)
                else:
                    ig_text(line)
            var both_line = String("every camera at once: ") + String(n_both) + " frames"
            if n_both >= 6 * MIN_PAIR_FRAMES:
                ig_text_colored(both_line, 0.3, 0.9, 0.4)
            elif n_both >= MIN_PAIR_FRAMES:
                ig_text_colored(both_line, 1.0, 0.7, 0.2)
            else:
                ig_text(both_line)
            ig_text_disabled(String("green: 40 views and 40 cells a camera, 30 frames with all"))

            ig_separator_text(String("actions"))
            if mode == MODE_AIM:
                if ig_button(String("start sweep (") + String(plan.count()) + " views)", 320.0, 44.0):
                    pending = ACT_SWEEP
                    status = String("switching the cameras to the recording mode ...") if not full else String("starting")
                if ig_button(String("centre the head"), 156.0, 30.0):
                    pending = ACT_CENTRE
                ig_same_line()
                var can_solve = n_both >= MIN_PAIR_FRAMES
                for i in range(n_streams):
                    can_solve = can_solve and covers[i].views >= MIN_VIEWS
                if ig_button(String("calibrate"), 156.0, 30.0):
                    if can_solve:
                        pending = ACT_CALIBRATE
                        status = String("solving ... (the window does not answer meanwhile)")
                    else:
                        status = String("not enough yet: ") + String(MIN_VIEWS) + " views a camera and " + String(MIN_PAIR_FRAMES) + " frames with all of them at least"
                if len(live_places) > 0:
                    var last = live_places[len(live_places) - 1]
                    if void_asked_at > 0 and now - void_asked_at < 4_000_000_000:
                        if ig_button(String("yes, give up placement ") + String(last), 320.0, 30.0):
                            pending = ACT_VOID
                            void_asked_at = 0
                    elif ig_button(String("the board moved: give up placement ") + String(last), 320.0, 30.0):
                        void_asked_at = now
                if torque:
                    if ig_button(String("release the torque"), 320.0, 30.0):
                        neck.release()
                        torque = False
                        status = String("torque off")
            else:
                if sweeping and mode != MODE_CENTRE:
                    ig_progress_bar(Float32(view) / Float32(max(plan.count(), 1)), 320.0, 22.0, String("view ") + String(view + 1) + " of " + String(plan.count()))
                else:
                    ig_text(String("going to the centre"))
                if ig_button(String("STOP (torque off)"), 320.0, 44.0):
                    stopped = True
                if sweeping:
                    var line = String("this board:")
                    for i in range(n_streams):
                        line += " " + w.session.streams[i].name + " " + String(sweep_seen[i])
                    ig_text(line + ", all " + String(sweep_both))
            ig_separator()
            ig_text_wrapped(status.copy())
            ig_end()

            for i in range(n_streams):
                _ = ig_begin_window(
                    w.session.streams[i].name.copy(), Float32(PANEL_W + 10) + Float32(i) * (view_w + 20.0), 10.0,
                    view_w + 16.0, view_h + 40.0,
                )
                texes[i].image(view_w, view_h)
                var rect = ig_last_item_rect()
                # the cells where corners were recorded, so that the empty ones show where the board is still to appear
                var cw = view_w / Float32(GRID_X)
                var ch = view_h / Float32(GRID_Y)
                for gy in range(GRID_Y):
                    for gx in range(GRID_X):
                        var c = covers[i].cells[gy * GRID_X + gx]
                        if c == 0:
                            continue
                        var x0 = rect[0] + Float32(gx) * cw + 3.0
                        var y0 = rect[1] + Float32(gy) * ch + 3.0
                        var x1 = x0 + cw - 6.0
                        var y1 = y0 + ch - 6.0
                        var col = UInt32(0xB040E060) if c >= 20 else UInt32(0x6040E060)
                        ig_overlay_line(x0, y0, x1, y0, col, 1.5)
                        ig_overlay_line(x1, y0, x1, y1, col, 1.5)
                        ig_overlay_line(x1, y1, x0, y1, col, 1.5)
                        ig_overlay_line(x0, y1, x0, y0, col, 1.5)
                # the corners found in the frame shown
                var k = view_w / Float32(shown_w[i])
                var cross = UInt32(GREEN) if len(shown[i]) // 2 >= min_corners else UInt32(AMBER)
                for c in range(len(shown[i]) // 2):
                    var x = rect[0] + shown[i][c * 2] * k
                    var y = rect[1] + shown[i][c * 2 + 1] * k
                    ig_overlay_line(x - 5.0, y, x + 5.0, y, cross, 2.0)
                    ig_overlay_line(x, y - 5.0, x, y + 5.0, cross, 2.0)
                ig_end()

            _ = ig_begin_window(
                String("calibration"), Float32(PANEL_W + 10), view_h + 60.0, Float32(win[0] - PANEL_W - 20),
                Float32(win[1]) - view_h - 70.0,
            )
            if len(results) == 0:
                ig_text(String("How to:"))
                ig_text_wrapped(String("1. PUT THE BOARD DOWN where it cannot move: on a chair, a shelf, against a wall, 0.3 to 1 m from the head. Not held by hand: the two cameras do not expose together, and the head's turns are checked against a board that stays where it is."))
                ig_text_wrapped(String("2. With the head at the centre the board is whole in both views (anywhere in them). Where exactly, how far, how it leans: free, the solver finds it."))
                ig_text_wrapped(String("3. 'start sweep', and hands off the board until the head is back at the centre (2 to 3 minutes). The head turns, so the board crosses the pictures by itself; near their edges it is lost, which is expected."))
                ig_text_wrapped(String("4. Put the board somewhere else and sweep again, 3 or 4 times in all: once near (0.3 m), once far (0.8 m), once low or high, once leaning or turned by 30 degrees. The cells left without a green frame say where a board is still missing."))
                ig_text_wrapped(String("5. 'calibrate'. If the board was knocked during a sweep, give that placement up and sweep it again."))
            else:
                ig_text_disabled(result_note.copy())
                if moved_note.byte_length() > 0:
                    ig_text_colored(String("THE BOARD MOVED during placement ") + moved_note + ": put it down (not in the hand), give that placement up and sweep again", 1.0, 0.4, 0.3)
                if pan_ratio > 0.0 and tilt_ratio > 0.0:
                    var good = abs(pan_ratio - 1.0) < 0.01 and abs(tilt_ratio - 1.0) < 0.01
                    var verdict = String("turns seen / read: pan ") + r3(pan_ratio) + ", tilt " + r3(tilt_ratio)
                    if good:
                        ig_text_colored(verdict + "   within 1 %: the lens agrees with the neck", 0.3, 0.9, 0.4)
                    else:
                        ig_text_colored(verdict + "   MORE THAN 1 % OFF: more views, nearer and farther", 1.0, 0.4, 0.3)
                for i in range(len(results)):
                    ig_text(results[i].copy())
            ig_end()

            r.begin_frame()
            r.end_frame()

            # ── a stop or a failure: torque off first, then everything else ──
            if stopped or failure.byte_length() > 0:
                try:
                    neck.release()
                    torque = False
                except e:
                    failure += "  AND THE TORQUE COULD NOT BE TURNED OFF: " + String(e)
                    torque = True
                try:
                    w.flush()
                except e:
                    pass
                if sweeping:
                    status = String("placement ") + String(cur_p) + " stopped after " + String(sweep_saved) + " of " + String(plan.count()) + " views"
                    status += String(" by hand") if stopped else String(": ") + failure
                    status += ". Its frames are kept (they are good if the board did not move); torque off"
                elif failure.byte_length() > 0:
                    status = String("FAILED: ") + failure
                else:
                    status = String("stopped, torque off")
                sweeping = False
                mode = MODE_AIM

            # ── back to the aiming mode once nothing is being recorded ──
            if mode == MODE_AIM and full and use_preview:
                stop_all(cams)
                try:
                    cams = open_cameras(w.session, pw, ph, "MJPG", 30.0)
                    full = False
                    cur_w = pw
                    cur_h = ph
                    for i in range(n_streams):
                        aim[i] = List[UInt8](length=cams[i].frame_bytes(), fill=0)
                        has_new[i] = False
                except e:
                    status = String("THE CAMERAS DID NOT COME BACK: ") + String(e)
                    quit = True
    finally:
        try:
            neck.release()
        except e:
            print("⚠ THE TORQUE COULD NOT BE TURNED OFF: run `tour_record release`")
        stop_all(cams)
        try:
            w.flush()
        except e:
            pass
        for i in range(n_streams):
            texes[i].close()
        board.close()
    print(status)
    print(String(len(live_places)) + " board positions, " + String(len(place_of_frame)) + " frames in " + dir)
