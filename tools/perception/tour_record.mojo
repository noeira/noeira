"""Record a stop-and-scan tour with a head on a pan and tilt neck (`noeira/perception/tour_log.mojo`).

    tour_record init    --dir D --session FILE [--date 2026-12-03] [--room R] [--operator O] [--exposure-ms T]
    tour_record exposure --session FILE | --dir D [--ms 20,40,80,160,320]
                                                            what automatic exposure settles to and what each
                                                            fixed time gives, where the head is; moves nothing
    tour_record status  [--dir D] [--port P]                 where the head is, what the servos hold (reads only)
    tour_record burst   --dir D --station NAME [--n 3] [--x X --y Y --yaw-deg A --height H] [--note text]
                                                            frames where the head is now; moves nothing
    tour_record place   --dir D --station NAME --role memory|held_out --x X --y Y --yaw-deg A --height H
                        [--condition static] [--note text] [--go]
                                                            the sweep of that role; without --go it only says what it would do
    tour_record void    --dir D --placement N               give a placement up (its frames stay, unused)
    tour_record check   --dir D [--decode-every K] [--max-skew S]
    tour_record release [--port P]                           torque off

`FILE` is a `session.json` written by hand for the head: its streams (each `device` is the camera's path), its
neck and the sweep of each role. One call of `place` is one putting down of the stand: the head goes to every view
of the role's sweep, waits until it is still, and a frame of every stream is saved. The head then comes back to
the centre and the torque is turned off.

⚠ ONLY `place --go` MOVES THE HEAD. Everything else reads, and `release` turns the torque off.

⚠ ONE FIXED EXPOSURE FOR A TOUR, CHOSEN IN THE LIGHT OF THE DAY: `exposure` before `init`, then
`init --exposure-ms T`. It becomes the session's setting `exposure_ms`, which every later command applies to
the cameras when it opens them (`noeira/perception/tour_rig.mojo` says why automatic exposure is not used).

⚠ A STILL FRAME IS THE SECOND ONE AFTER THE HEAD STOPPED. The cameras give no exposure time, and at one frame a
second the first frame to arrive may have been exposed while the head still turned.

⚠ THE STREAMS OF ONE FRAME ARE NOT TAKEN TOGETHER: free-running cameras at a frame a second are up to a second
apart. Nothing moves in a still room, so `check` is run here with a limit of `--max-skew` seconds (5 by default).
A head whose cameras are synchronised should be checked at half a frame period.

The host clock is Unix time in nanoseconds: `time(2)` at the start of the run plus the run's monotonic clock.
"""

from std.math import pi
from std.os.path import exists
from std.sys import argv
from std.time import perf_counter_ns, sleep

from noeira.io.json import load_json
from noeira.perception.tour_log import (
    KIND_BURST, KIND_SWEEP, ROLE_NOISE, StreamStamp, TourFrame, TourLimits, TourPlacement, TourSession, TourWriter,
    check_tour, create_tour, parse_session, read_tour, resume_tour, void_placement,
)
from noeira.perception.tour_rig import (
    EXPOSURE_AUTOMATIC, EXPOSURE_UNSET, Clock, FrameLight, exposure_of, frame_light, fresh_frame, let_frames_pass,
    open_cameras, plan_refusal, save_shot, set_exposure, sweep_plan, take_still,
)
from noeira.robot.pan_tilt import PanTiltNeck


def opt(args: List[String], name: String, default: String = "") -> String:
    """The words after `name` up to the next flag, joined by spaces."""
    for i in range(len(args)):
        if args[i] == name and i + 1 < len(args):
            var v = args[i + 1].copy()
            var j = i + 2
            while j < len(args) and not args[j].startswith("--"):
                v += " " + args[j]
                j += 1
            return v
    return default.copy()


def has(args: List[String], name: String) -> Bool:
    for i in range(len(args)):
        if args[i] == name:
            return True
    return False


def need(args: List[String], name: String) raises -> String:
    var v = opt(args, name)
    if v.byte_length() == 0:
        raise Error("tour_record: " + name + " is required")
    return v


def deg(a: Float64) -> String:
    var v = a * 180.0 / pi
    var r = Float64(Int(v * 10.0 + 0.5) if v >= 0.0 else -Int(0.5 - v * 10.0)) / 10.0
    return String(r)


def placement_of(args: List[String], role: String) raises -> TourPlacement:
    var p = TourPlacement(
        need(args, "--station"), role, opt(args, "--condition", "static"), Float64(opt(args, "--x", "0")),
        Float64(opt(args, "--y", "0")), Float64(opt(args, "--yaw-deg", "0")) * pi / 180.0, Float64(opt(args, "--height", "0")),
    )
    p.sigma_xy = Float64(opt(args, "--sigma-xy", "0.01"))
    p.sigma_yaw = Float64(opt(args, "--sigma-yaw-deg", "1")) * pi / 180.0
    p.note = opt(args, "--note")
    return p^


def cmd_init(args: List[String]) raises:
    var dir = need(args, "--dir")
    var session = parse_session(load_json(need(args, "--session")))
    if has(args, "--date"):
        session.date = opt(args, "--date")
    if has(args, "--room"):
        session.room = opt(args, "--room")
    if has(args, "--operator"):
        session.operator = opt(args, "--operator")
    session.clock = "Unix time, ns: time(2) at the start of each run plus the run's monotonic clock"
    if has(args, "--exposure-ms"):
        session.set("exposure_ms", opt(args, "--exposure-ms"))
    var exposure = exposure_of(session)
    _ = create_tour(dir, session)
    print("tour started in " + dir + ": " + String(len(session.streams)) + " streams, " + String(len(session.sweeps)) + " sweeps")
    if exposure > 0.0:
        print("exposure fixed at " + String(exposure * 1000.0) + " ms for every frame of this tour")
    elif exposure == EXPOSURE_AUTOMATIC:
        print("⚠ exposure AUTOMATIC: it takes about 13 s to settle, so each view is exposed for the one before it.")
        print("  For a tour: `exposure --session FILE`, then start again in a new folder with --exposure-ms T")
    else:
        print("⚠ the session has no exposure_ms: the cameras' controls are left as they are found")


def tenth(v: Float64) -> String:
    return String(Float64(Int(v * 10.0 + 0.5)) / 10.0)


def light(f: FrameLight) -> String:
    return "mean " + String(Int(f.mean + 0.5)) + ", burnt " + tenth(f.burnt) + " %, black " + tenth(f.black) + " %"


def cmd_exposure(args: List[String]) raises:
    var session: TourSession
    if has(args, "--dir"):
        session = read_tour(need(args, "--dir")).session.copy()
    else:
        session = parse_session(load_json(need(args, "--session")))
    var times = List[Float64]()
    var asked = opt(args, "--ms", "20,40,80,160,320").split(",")
    for i in range(len(asked)):
        times.append(Float64(String(asked[i])) / 1000.0)
    session.set("exposure_ms", "automatic")
    print("cameras:")
    var cams = open_cameras(session)
    var n = len(cams)
    var pixels = List[List[UInt8]]()
    for i in range(n):
        pixels.append(List[UInt8](length=cams[i].frame_bytes(), fill=0))
    var failed = String("")
    try:
        # automatic: followed until it stops moving, 30 frames at most
        print("automatic exposure, one line a frame until it holds still:")
        var last = List[Float64](length=n, fill=-1.0)
        var held = 0
        for _ in range(30):
            var line = String("  ")
            var moved = False
            for i in range(n):
                fresh_frame(cams[i], pixels[i], 20.0)
                var f = frame_light(pixels[i], session.streams[i].width, session.streams[i].height)
                if last[i] < 0.0 or abs(f.mean - last[i]) > 0.01 * max(last[i], 1.0):
                    moved = True
                last[i] = f.mean
                line += session.streams[i].name + ": " + light(f) + "    "
            print(line)
            held = 0 if moved else held + 1
            if held >= 4:
                break
        if held < 4:
            print("  ⚠ still moving after 30 frames")
        print("fixed exposure:")
        for t in range(len(times)):
            for i in range(n):
                _ = set_exposure(cams[i].resolved_node(), times[t])
            let_frames_pass(cams, 3, 20.0)
            var line = "  " + String(Int(times[t] * 1000.0 + 0.5)) + " ms    "
            for i in range(n):
                fresh_frame(cams[i], pixels[i], 20.0)
                line += session.streams[i].name + ": " + light(frame_light(pixels[i], session.streams[i].width, session.streams[i].height)) + "    "
            print(line)
    except e:
        failed = String(e)
    for i in range(n):
        try:
            _ = set_exposure(cams[i].resolved_node(), EXPOSURE_AUTOMATIC)
        except e2:
            print("  ⚠ " + String(e2))
        cams[i].stop()
    if failed.byte_length() > 0:
        raise Error("tour_record: " + failed)
    print("the cameras are back in automatic exposure. This is one view, where the head is: a time that burns")
    print("little here burns more towards a window. Then: init --dir D --session FILE --exposure-ms T")


def cmd_status(args: List[String]) raises:
    var neck = PanTiltNeck(opt(args, "--port", "/dev/ttyACM0"))
    print(neck.describe(), end="")
    if has(args, "--dir"):
        var tour = read_tour(need(args, "--dir"))
        var at = neck.read()
        print(
            "head: pan " + deg(tour.session.neck.pan_of(at.pan_steps)) + " deg (left +), tilt "
            + deg(tour.session.neck.tilt_of(at.tilt_steps)) + " deg (up +)"
        )
        print("tour: " + String(len(tour.placements)) + " placements, " + String(len(tour.frames)) + " frames")


def cmd_burst(args: List[String]) raises:
    var dir = need(args, "--dir")
    var n = Int(opt(args, "--n", "3"))
    var w = resume_tour(dir)
    var clock = Clock()
    var neck = PanTiltNeck(opt(args, "--port", "/dev/ttyACM0"))
    print("cameras:")
    var cams = open_cameras(w.session)
    var p = w.add_placement(placement_of(args, ROLE_NOISE))
    var at = neck.read()
    print("placement " + String(p) + ": " + String(n) + " frames where the head is (steps " + String(at.pan_steps) + ", " + String(at.tilt_steps) + ")")
    for _ in range(n):
        var t0 = Int(perf_counter_ns())
        var shot = take_still(cams, neck, clock, 1, Float64(opt(args, "--timeout", "20")))
        var t1 = Int(perf_counter_ns())
        var f = TourFrame(p, KIND_BURST, 0)
        f.pan_cmd = w.session.neck.pan_of(at.pan_steps)
        f.tilt_cmd = w.session.neck.tilt_of(at.tilt_steps)
        var skew = Float64(abs(shot.t_ns[len(shot.t_ns) - 1] - shot.t_ns[0])) * 1.0e-9
        var still = shot.still()
        var i = save_shot(w, shot, f^, clock)
        var t2 = Int(perf_counter_ns())
        print(
            "  frame " + String(i) + ": capture " + String(Float64(t1 - t0) * 1.0e-9) + " s, save " + String(Float64(t2 - t1) * 1.0e-9)
            + " s, streams " + String(skew) + " s apart" + ("" if still else "  NOT STILL")
        )
    for i in range(len(cams)):
        print("  " + w.session.streams[i].name + ": " + String(cams[i].frames_delivered()) + " frames delivered, " + String(cams[i].read_failures()) + " read failures")
        cams[i].stop()


def cmd_place(args: List[String]) raises:
    var dir = need(args, "--dir")
    var role = need(args, "--role")
    var w = resume_tour(dir)
    var sw = w.session.sweep_of(role)
    if sw < 0:
        raise Error("tour_record: the session has no sweep for the role '" + role + "'")
    var place = placement_of(args, role)
    _ = need(args, "--x")
    _ = need(args, "--y")
    _ = need(args, "--yaw-deg")
    _ = need(args, "--height")
    var neck = PanTiltNeck(opt(args, "--port", "/dev/ttyACM0"))
    var chain = w.session.neck.copy()

    # the whole plan is checked against the servos' limits before anything moves
    var views = sweep_plan(w.session, sw)
    var pans = views.pans.copy()
    var tilts = views.tilts.copy()
    var refused = plan_refusal(views, chain, neck)
    if refused.byte_length() > 0:
        raise Error("tour_record: " + refused)
    var plan = String("")
    for v in range(len(pans)):
        plan += " (" + deg(pans[v]) + "," + deg(tilts[v]) + ")"
    print(
        "station " + place.station + " (" + role + ") at x " + String(place.x) + " y " + String(place.y) + " m, heading "
        + deg(place.base_yaw) + " deg, height " + String(place.base_height) + " m"
    )
    print(String(len(pans)) + " views, (pan,tilt) in degrees, left and up positive:" + plan)
    print(neck.describe(), end="")
    if not has(args, "--go"):
        print("nothing moved and nothing was written: add --go to record this placement")
        return
    if neck.torque_on():
        raise Error("tour_record: the torque is already on (another run?): `release` first")

    var clock = Clock()
    print("cameras:")
    var cams = open_cameras(w.session)
    var p = w.add_placement(place^)
    var saved = 0
    var worst = 0
    var failed = String("")
    neck.arm()
    try:
        for v in range(len(pans)):
            var ps = chain.pan_steps(pans[v])
            var ts = chain.tilt_steps(tilts[v])
            var done = False
            for _ in range(2):
                neck.goto(ps, ts)
                if not neck.wait_still():
                    continue
                var shot = take_still(cams, neck, clock, 1, Float64(opt(args, "--timeout", "20")))
                if not shot.still():
                    continue
                var f = TourFrame(p, KIND_SWEEP, 0)
                f.pan_cmd = pans[v]
                f.tilt_cmd = tilts[v]
                worst = max(worst, max(abs(shot.after.pan_steps - ps), abs(shot.after.tilt_steps - ts)))
                var i = save_shot(w, shot, f^, clock)
                print("  frame " + String(i) + ": pan " + deg(pans[v]) + " tilt " + deg(tilts[v]) + " (steps " + String(shot.after.pan_steps) + ", " + String(shot.after.tilt_steps) + ")")
                saved += 1
                done = True
                break
            if not done:
                raise Error("the head did not come to rest at pan " + deg(pans[v]) + " tilt " + deg(tilts[v]) + " deg")
        neck.goto(chain.pan_steps(0.0), chain.tilt_steps(0.0))
        if not neck.wait_still():
            failed = String("the head did not come back to the centre")
    except e:
        failed = String(e)
    # the torque goes off whatever happened: the head holds its pose without it
    neck.release()
    for i in range(len(cams)):
        cams[i].stop()
    w.flush()
    if failed.byte_length() > 0:
        print("placement " + String(p) + " FAILED after " + String(saved) + " views: " + failed)
        print("torque off. Give it up with: void --dir " + dir + " --placement " + String(p) + ", then record it again")
        raise Error("tour_record: " + failed)
    print(
        "placement " + String(p) + ": " + String(saved) + " views saved, the head within " + String(worst)
        + " steps of each; torque off, head at the centre"
    )


def cmd_check(args: List[String]) raises:
    var tour = read_tour(need(args, "--dir"))
    var limits = TourLimits(max_skew_s=Float64(opt(args, "--max-skew", "5")), decode_every=Int(opt(args, "--decode-every", "0")))
    var rep = check_tour(tour, limits)
    print(rep.summary(Int(opt(args, "--show", "40"))))
    if not rep.ok():
        raise Error("tour_record: the tour is not usable as it is")


def main() raises:
    var raw = argv()
    var args = List[String]()
    for i in range(1, len(raw)):
        args.append(String(raw[i]))
    var cmd = args[0].copy() if len(args) > 0 else String("")
    if cmd == "init":
        cmd_init(args)
    elif cmd == "exposure":
        cmd_exposure(args)
    elif cmd == "status":
        cmd_status(args)
    elif cmd == "burst":
        cmd_burst(args)
    elif cmd == "place":
        cmd_place(args)
    elif cmd == "void":
        void_placement(need(args, "--dir"), Int(need(args, "--placement")))
        print("placement " + need(args, "--placement") + " given up")
    elif cmd == "check":
        cmd_check(args)
    elif cmd == "release":
        var neck = PanTiltNeck(opt(args, "--port", "/dev/ttyACM0"))
        neck.release()
        print(neck.describe(), end="")
    else:
        raise Error("tour_record: init, exposure, status, burst, place, void, check or release (see the file's header)")
