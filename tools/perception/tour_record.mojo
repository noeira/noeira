"""Record a stop-and-scan tour with a head on a pan and tilt neck (`noeira/perception/tour_log.mojo`).

    tour_record init    --dir D --session FILE [--date 2026-12-03] [--room R] [--operator O] [--exposure-ms T]
                        [--gain G] [--white-balance K]       (the last two: an Orbbec head)
    tour_record exposure --session FILE | --dir D [--ms 20,40,80,160,320] [--gain 16,32,64]
                                                            what automatic exposure settles to and what each
                                                            fixed time gives, where the head is; moves nothing
    tour_record status  [--dir D] [--port P]                 where the head is, what the servos hold (reads only)
    tour_record burst   --dir D --station NAME [--n 3] [--x X --y Y --yaw-deg A --height H] [--note text]
                                                            frames where the head is now; moves nothing
    tour_record place   --dir D --station NAME --role memory|held_out --x X --y Y --yaw-deg A --height H
                        [--condition static] [--note text] [--go]
                                                            the sweep of that role; without --go it only says what it would do
    tour_record void    --dir D --placement N               give a placement up (its frames stay, unused)
    tour_record check   --dir D [--decode-every K] [--max-skew S] [--min-depth-valid 0.5]
    tour_record poses   --dir D [--stream NAME]              every frame's pose as a table on the standard output,
                                                            for tools in other languages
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

⚠ AN ORBBEC HEAD (a session whose streams name the device `orbbec:<serial>`, or `orbbec:`) differs in four
ways, all in `tour_rig.mojo`'s header: `init` reads the camera and completes the session with its lens values,
its depth unit and its transforms; a fixed exposure is a time AND a gain, with white balance beside them; the
streams of a frame ARE taken together, so `check` holds them to half a frame period on the camera's clock
whatever `--max-skew` says; and depth, the projector's state and the accelerometer go in every row.

⚠ PITCH AND ROLL COME FROM THE ACCELEROMETER when the session holds its offset (`accelerometer` in
session.json, see `tour_log.mojo`): the stand does not have to be level, its lean is in `check`'s answer, and it
must not be touched while the head is still. A view during which it shook is taken again (`SHAKEN`).

The host clock is Unix time in nanoseconds: the system's real-time clock at the start of the run plus the run's
monotonic clock.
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
    EXPOSURE_AUTOMATIC, EXPOSURE_UNSET, Clock, FrameLight, Head, Still, exposure_of, frame_light, fresh_frame, let_frames_pass,
    open_cameras, orbbec_fill_session, plan_refusal, save_still, session_is_orbbec, set_exposure, sweep_plan,
)
from noeira.robot.pan_tilt import PanTiltNeck

comptime SHAKEN = 0.1
"""A still frame whose accelerometer samples spread by more, in m/s2, is taken again: a quiet stand gives 0.01 to
0.05. `check` refuses a saved one at twice this."""
comptime TRIES = 4
"""For each view."""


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
    session.clock = "Unix time, ns: the real-time clock at the start of each run plus the run's monotonic clock"
    if has(args, "--exposure-ms"):
        session.set("exposure_ms", opt(args, "--exposure-ms"))
    if has(args, "--gain"):
        session.set("gain", opt(args, "--gain"))
    if has(args, "--white-balance"):
        session.set("white_balance_k", opt(args, "--white-balance"))
    var orbbec = session_is_orbbec(session)
    if orbbec:
        if exposure_of(session, 0.0, 1.0e9) > 0.0 and session.setting("gain").byte_length() == 0:
            raise Error("tour_record: on this camera a fixed exposure is a time and a gain: --exposure-ms T --gain G")
        print("camera: " + orbbec_fill_session(session))
    var exposure = exposure_of(session, 0.0, 1.0e9) if orbbec else exposure_of(session)
    _ = create_tour(dir, session)
    print("tour started in " + dir + ": " + String(len(session.streams)) + " streams, " + String(len(session.sweeps)) + " sweeps")
    if orbbec:
        for i in range(len(session.streams)):
            print(
                "  " + session.streams[i].name + " (" + session.streams[i].kind + "): " + String(session.streams[i].width) + "x"
                + String(session.streams[i].height) + ", fx " + String(session.streams[i].fx) + ", mount " + String(session.streams[i].mount_x)
                + " " + String(session.streams[i].mount_y) + " " + String(session.streams[i].mount_z)
            )
        if len(session.acc_offset) == 3:
            print("pitch and roll from gravity; accelerometer offset " + String(session.acc_offset[0]) + " " + String(session.acc_offset[1])
                  + " " + String(session.acc_offset[2]) + " m/s2 (" + session.acc_offset_source + ")")
        else:
            print("⚠ the session has no accelerometer offset: poses will be the servos' over a stand taken as level")
        if session.setting("white_balance_k").byte_length() == 0 or session.setting("white_balance_k") == "automatic":
            print("⚠ white balance is not fixed: the room's colours will differ from view to view (--white-balance K)")
    if exposure > 0.0 and orbbec:
        print("exposure fixed at " + String(exposure * 1000.0) + " ms, gain " + session.setting("gain") + ", for every frame of this tour")
    elif exposure > 0.0:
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
    if session_is_orbbec(session):
        exposure_orbbec(session.copy(), times, opt(args, "--gain", "16,32,64"))
        return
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


def exposure_orbbec(var session: TourSession, times: List[Float64], gains: String) raises:
    """What automatic exposure and white balance settle to on an Orbbec head, then each time at each gain."""
    session.set("exposure_ms", "automatic")
    session.set("white_balance_k", "automatic")
    var clock = Clock()
    print("camera:")
    var head = Head.open(session)
    var colour = 0
    for i in range(len(session.streams)):
        if session.streams[i].kind == "color":
            colour = i
    var w = session.streams[colour].width
    var h = session.streams[colour].height
    var rgb = List[UInt8]()
    var failed = String("")
    try:
        print("automatic, one line every half second until it holds still:")
        var last = -1.0
        var held = 0
        for _ in range(40):
            for _ in range(15):
                _ = head.orbbec.wait(1000)
            var said = head.color_frame(rgb)
            var f = frame_light(rgb, w, h)
            print("  " + said + "    " + light(f))
            held = held + 1 if (last >= 0.0 and abs(f.mean - last) <= 0.01 * max(last, 1.0)) else 0
            last = f.mean
            if held >= 4:
                break
        if held < 4:
            print("  ⚠ still moving after 20 s")
        print("fixed, the white balance left automatic:")
        var gs = gains.split(",")
        for t in range(len(times)):
            for g in range(len(gs)):
                head.set_exposure(times[t], Float64(String(gs[g])))
                for _ in range(8):
                    _ = head.orbbec.wait(1000)
                var said = head.color_frame(rgb)
                print("  " + said + "    " + light(frame_light(rgb, w, h)))
    except e:
        failed = String(e)
    try:
        head.set_automatic()
    except e2:
        print("  ⚠ " + String(e2))
    head.stop()
    _ = clock
    if failed.byte_length() > 0:
        raise Error("tour_record: " + failed)
    print("the camera is back in automatic exposure and white balance. This is one view, where the head is: a")
    print("pair that burns little here burns more towards a window. Then:")
    print("  init --dir D --session FILE --exposure-ms T --gain G --white-balance K")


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
    var head = Head.open(w.session)
    var failed = String("")
    try:
        var p = w.add_placement(placement_of(args, ROLE_NOISE))
        var at = neck.read()
        print("placement " + String(p) + ": " + String(n) + " frames where the head is (steps " + String(at.pan_steps) + ", " + String(at.tilt_steps) + ")")
        for _ in range(n):
            var t0 = Int(perf_counter_ns())
            var shot = head.take_still(neck, clock, Float64(opt(args, "--timeout", "20")))
            var t1 = Int(perf_counter_ns())
            var f = TourFrame(p, KIND_BURST, 0)
            f.pan_cmd = w.session.neck.pan_of(at.pan_steps)
            f.tilt_cmd = w.session.neck.tilt_of(at.tilt_steps)
            var skew = shot.skew_s()
            var still = shot.still()
            var told = still_words(w.session, shot)
            var i = save_still(w, head, shot, f^, clock)
            var t2 = Int(perf_counter_ns())
            print(
                "  frame " + String(i) + ": capture " + String(Float64(t1 - t0) * 1.0e-9) + " s, save " + String(Float64(t2 - t1) * 1.0e-9)
                + " s, streams " + String(skew) + " s apart" + told + ("" if still else "  NOT STILL")
            )
        print(head.describe(w.session), end="")
    except e:
        failed = String(e)
    head.stop()
    w.flush()
    if failed.byte_length() > 0:
        raise Error("tour_record: " + failed)


def still_words(session: TourSession, shot: Still) -> String:
    """What a still frame says beyond its pictures: depth read, the projector, inertial samples."""
    var s = String("")
    for i in range(len(shot.stamps)):
        if shot.stamps[i].valid >= 0.0:
            s += ", " + session.streams[i].name + " " + tenth(shot.stamps[i].valid * 100.0) + " % read"
    if shot.laser >= 0.0:
        s += ", projector " + String(Int(shot.laser))
    if len(shot.acc) > 0:
        s += ", " + String(len(shot.acc)) + " accelerometer samples" + ((" (" + String(shot.imu_lost) + " LOST)") if shot.imu_lost > 0 else String(""))
    return s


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
    var head = Head.open(w.session)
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
            var shaken = False
            for attempt in range(TRIES):
                neck.goto(ps, ts)
                if not neck.wait_still():
                    continue
                var shot = head.take_still(neck, clock, Float64(opt(args, "--timeout", "20")))
                if not shot.still():
                    continue
                var g = shot.gravity(clock)
                shaken = len(w.session.acc_offset) == 3 and g.n > 0 and g.std > SHAKEN
                if shaken:
                    print("  the stand shook at pan " + deg(pans[v]) + " tilt " + deg(tilts[v]) + " (" + String(g.std) + " m/s2), try " + String(attempt + 1) + " of " + String(TRIES))
                    sleep(0.5)
                    continue
                var f = TourFrame(p, KIND_SWEEP, 0)
                f.pan_cmd = pans[v]
                f.tilt_cmd = tilts[v]
                worst = max(worst, max(abs(shot.after.pan_steps - ps), abs(shot.after.tilt_steps - ts)))
                var told = still_words(w.session, shot)
                var at_pan = shot.after.pan_steps
                var at_tilt = shot.after.tilt_steps
                var i = save_still(w, head, shot, f^, clock)
                print("  frame " + String(i) + ": pan " + deg(pans[v]) + " tilt " + deg(tilts[v]) + " (steps " + String(at_pan) + ", " + String(at_tilt) + ")" + told)
                saved += 1
                done = True
                break
            if not done:
                raise Error(String("the stand kept shaking at pan " if shaken else "the head did not come to rest at pan ") + deg(pans[v]) + " tilt " + deg(tilts[v]) + " deg")
        neck.goto(chain.pan_steps(0.0), chain.tilt_steps(0.0))
        if not neck.wait_still():
            failed = String("the head did not come back to the centre")
    except e:
        failed = String(e)
    # the torque goes off whatever happened: the head holds its pose without it
    neck.release()
    head.stop()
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
    var limits = TourLimits(
        max_skew_s=Float64(opt(args, "--max-skew", "5")), decode_every=Int(opt(args, "--decode-every", "0")),
        min_depth_valid=Float64(opt(args, "--min-depth-valid", "0.5")),
    )
    var rep = check_tour(tour, limits)
    print(rep.summary(Int(opt(args, "--show", "40"))))
    if not rep.ok():
        raise Error("tour_record: the tour is not usable as it is")


def cmd_poses(args: List[String]) raises:
    """Each frame of a placement: where the stream's camera is, and its rotation (head axes to the room's, row by
    row: x along the view, y left, z up)."""
    var tour = read_tour(need(args, "--dir"))
    var stream = 0
    if has(args, "--stream"):
        stream = tour.session.stream_of(need(args, "--stream"))
        if stream < 0:
            raise Error("tour_record: no stream '" + need(args, "--stream") + "' in this tour")
    print("frame,placement,role,kind,settled,x,y,z,r00,r01,r02,r10,r11,r12,r20,r21,r22,from_gravity")
    for i in range(len(tour.frames)):
        var p = tour.frames[i].placement
        if p < 0 or p >= len(tour.placements):
            continue
        var at = tour.pose(i, stream)
        var line = String(i) + "," + String(p) + "," + tour.placements[p].role + "," + tour.frames[i].kind + ","
        line += String(1 if tour.frames[i].settled else 0) + "," + String(at.x) + "," + String(at.y) + "," + String(at.z)
        for k in range(9):
            line += "," + String(at.rot[k])
        print(line + "," + String(1 if len(tour.up(i)) == 3 else 0))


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
    elif cmd == "poses":
        cmd_poses(args)
    elif cmd == "release":
        var neck = PanTiltNeck(opt(args, "--port", "/dev/ttyACM0"))
        neck.release()
        print(neck.describe(), end="")
    else:
        raise Error("tour_record: init, exposure, status, burst, place, void, check, poses or release (see the file's header)")
