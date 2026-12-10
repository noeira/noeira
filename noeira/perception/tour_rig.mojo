"""What records a tour on a head: the cameras, the neck and the clock around `tour_log`'s writer.

    var clock = Clock()
    var cams = open_cameras(w.session)                  # the session's devices, sizes and pixel format
    var plan = sweep_plan(w.session, sweep)             # the views of one sweep, in the order they are taken
    neck.goto(...); neck.wait_still()
    var shot = take_still(cams, neck, clock, 1, 20.0)   # one still frame of every stream
    _ = save_shot(w, shot, frame^, clock)

Shared by the recorder (`tools/perception/tour_record.mojo`), which waits on each step, and the calibration
UI (`tools/perception/tour_calibrate_ui.mojo`), which polls `Shot.poll` between two drawn frames.

⚠ A STILL FRAME IS THE SECOND ONE AFTER THE QUEUES ARE EMPTIED. The cameras give no exposure time: a frame
already queued, or being exposed while the head stopped, may show it moving. The first frame to arrive after
the drain may have started its exposure before it; the second did not.

⚠ A UVC CAMERA FORGETS ITS CONTROLS AT EVERY POWER-UP, so `open_cameras` sets them each time, from the
session's setting `exposure_ms` (a time in milliseconds, or `automatic`; without the setting nothing is
touched). Measured on the two IMX335 USB cameras at 2048 x 1536 YUYV, announced at one frame a second
(2026-12-03, a room lit by one lamp):
- `exposure_dynamic_framerate` comes back ON at power-up, and the camera then gives a frame every 2.0 s
  instead of every 1.0 s. It is turned off in both cases.
- AUTOMATIC EXPOSURE TAKES ABOUT 13 s TO SETTLE after the light changes, and after the camera is opened: it
  moves once every two or three frames. A view taken 2 s after the head turned is exposed for the view before
  it. A fixed time has no such memory, gives the two cameras the same brightness within 4 %, and is written
  in each frame's `_exposure` column.
- a new fixed time shows in the third frame after it is set, so three frames are let through before the
  cameras are handed over.
"""

from std.ffi import external_call
from std.time import perf_counter_ns, sleep

from noeira.io.proc import quote_arg, run_capture
from noeira.perception.tour_log import NeckChain, StreamStamp, TourFrame, TourSession, TourWriter
from noeira.robot.pan_tilt import NeckReading, PanTiltNeck
from noeira.vision.camera_thread import CameraReader


struct Clock(Copyable, ImplicitlyCopyable, Movable):
    """Unix time in nanoseconds: `time(2)` when it was made, plus the monotonic clock since."""

    var offset: Int

    def __init__(out self):
        var unix = Int(external_call["time", Int64, Int](0))
        self.offset = unix * 1_000_000_000 - Int(perf_counter_ns())

    def now(self) -> Int:
        return self.offset + Int(perf_counter_ns())

    def at(self, perf_ns: Int) -> Int:
        return self.offset + perf_ns


comptime EXPOSURE_UNSET = -1.0
comptime EXPOSURE_AUTOMATIC = 0.0


def exposure_of(session: TourSession) raises -> Float64:
    """What the setting `exposure_ms` asks for: a time in seconds, `EXPOSURE_AUTOMATIC`, or `EXPOSURE_UNSET`
    when the session does not have it."""
    var v = session.setting("exposure_ms")
    if v.byte_length() == 0:
        return EXPOSURE_UNSET
    if v == "automatic":
        return EXPOSURE_AUTOMATIC
    for i in range(v.byte_length()):
        var c = Int(v.as_bytes()[i])
        if not ((c >= 0x30 and c <= 0x39) or c == 0x2E):
            raise Error("tour_rig: the setting exposure_ms is '" + v + "': a time in milliseconds or 'automatic'")
    var ms = Float64(v)
    if ms < 5.0 or ms > 1000.0:
        raise Error("tour_rig: exposure_ms " + v + " is outside 5..1000 ms")
    return ms / 1000.0


def _control(listing: String, name: String) -> String:
    """The value of one control in the answer of `v4l2-ctl -C`, or "". A menu control answers `3 (its label)`:
    the number is what is returned."""
    var rows = listing.split("\n")
    for i in range(len(rows)):
        var row = String(String(rows[i]).strip())
        if row.startswith(name + ":"):
            var words = String(String(row.removeprefix(name + ":")).strip()).split(" ")
            return String(words[0])
    return String("")


def _said(output: String) -> String:
    """A command's output without the lines a preloaded library adds to every process."""
    var kept = String("")
    var rows = output.split("\n")
    for i in range(len(rows)):
        var row = String(String(rows[i]).strip())
        if row.byte_length() == 0 or row.startswith("[intercept]"):
            continue
        kept += ("; " if kept.byte_length() > 0 else "") + row
    return kept


def set_exposure(node: String, exposure_s: Float64) raises -> String:
    """Turn the dynamic frame rate off on one V4L2 node and set its exposure: a time, or `EXPOSURE_AUTOMATIC`.
    Returns what was set, in words. Raises when the camera does not read back what was asked: a tour meant
    for one exposure must not be recorded in another."""
    var dev = "v4l2-ctl -d " + quote_arg(node)
    var units = Int(exposure_s * 1000.0 + 0.5) * 10  # the control counts 100 us, in steps of 1 ms
    var ask = String(" -c exposure_dynamic_framerate=0")
    if exposure_s > 0.0:
        ask += " -c auto_exposure=1 -c exposure_time_absolute=" + String(units)
    else:
        ask += " -c auto_exposure=3"
    var said = _said(run_capture(dev + ask + " 2>&1"))
    var back = run_capture(dev + " -C exposure_dynamic_framerate,auto_exposure,exposure_time_absolute 2>&1")
    var mode = String("1") if exposure_s > 0.0 else String("3")
    var ok = _control(back, "exposure_dynamic_framerate") == "0" and _control(back, "auto_exposure") == mode
    if exposure_s > 0.0:
        ok = ok and _control(back, "exposure_time_absolute") == String(units)
    if not ok:
        raise Error(
            "tour_rig: " + node + " did not take its exposure controls (is v4l2-ctl installed?): " + said + " | "
            + _said(back)
        )
    if exposure_s > 0.0:
        return "exposure fixed at " + String(units // 10) + " ms, dynamic frame rate off"
    return String("exposure automatic (about 13 s to settle after a change of light), dynamic frame rate off")


def let_frames_pass(cams: List[CameraReader], n: Int, timeout_s: Float64) raises:
    """Wait until every camera has produced `n` more frames."""
    var base = List[Int]()
    for i in range(len(cams)):
        base.append(cams[i].frames_delivered())
    var t0 = Int(perf_counter_ns())
    while True:
        var behind = 0
        for i in range(len(cams)):
            if cams[i].frames_delivered() - base[i] < n:
                behind += 1
        if behind == 0:
            return
        if Float64(Int(perf_counter_ns()) - t0) * 1.0e-9 > timeout_s:
            raise Error("tour_rig: a camera gave fewer than " + String(n) + " frames in " + String(timeout_s) + " s")
        sleep(0.02)


def open_cameras(
    session: TourSession, width: Int = 0, height: Int = 0, fourcc: String = "", fps: Float64 = 0.0
) raises -> List[CameraReader]:
    """The session's cameras, started, with the exposure its setting `exposure_ms` asks for. With `width` > 0
    they come up in that mode instead of the session's (a fast one to aim with; never one to record in), and
    with automatic exposure: a time chosen for a frame a second is too long for a fast mode."""
    var exposure = exposure_of(session)
    if exposure > 0.0 and width > 0:
        exposure = EXPOSURE_AUTOMATIC
    var cams = List[CameraReader]()
    for i in range(len(session.streams)):
        if session.streams[i].channels != 3:
            raise Error("tour_rig: stream '" + session.streams[i].name + "' is not a colour stream")
        if session.streams[i].device.byte_length() == 0:
            raise Error("tour_rig: stream '" + session.streams[i].name + "' names no device")
        var w = width if width > 0 else session.streams[i].width
        var h = height if width > 0 else session.streams[i].height
        var want = fourcc.copy() if width > 0 else session.streams[i].pixel_format.copy()
        var rate = fps if width > 0 else max(session.streams[i].rate_hz, 1.0)
        var c = CameraReader.at_path(session.streams[i].device, w, h, rate, slots=2, rgb=True, fourcc=want)
        try:
            c.start(20000)
        except e:
            for k in range(len(cams)):
                cams[k].stop()
            raise Error("tour_rig: stream '" + session.streams[i].name + "': " + String(e))
        var got = c.negotiated_fourcc()
        print(
            "  " + session.streams[i].name + ": " + session.streams[i].device + " -> " + c.resolved_node() + ", "
            + String(w) + "x" + String(h) + " " + got + " at " + String(c.negotiated_fps()) + " fps"
        )
        if want.byte_length() > 0 and got != want:
            c.stop()
            for k in range(len(cams)):
                cams[k].stop()
            raise Error("tour_rig: stream '" + session.streams[i].name + "' came up in " + got + ", not in " + want)
        if exposure != EXPOSURE_UNSET:
            try:
                print("    " + set_exposure(c.resolved_node(), exposure))
            except e:
                c.stop()
                for k in range(len(cams)):
                    cams[k].stop()
                raise Error(String(e))
        cams.append(c^)
    if exposure != EXPOSURE_UNSET and width == 0:
        try:
            let_frames_pass(cams, 3, 20.0)
        except e:
            for k in range(len(cams)):
                cams[k].stop()
            raise Error(String(e))
    return cams^


def fresh_frame(mut cam: CameraReader, mut pixels: List[UInt8], timeout_s: Float64) raises:
    """Empty the camera's queue and take the next frame to arrive."""
    _ = cam.drain()
    var t0 = Int(perf_counter_ns())
    while True:
        if cam.depth() > 0 and cam.take(pixels):
            return
        if Float64(Int(perf_counter_ns()) - t0) * 1.0e-9 > timeout_s:
            raise Error("tour_rig: no frame from a camera in " + String(timeout_s) + " s")
        sleep(0.01)


@fieldwise_init
struct FrameLight(Copyable, ImplicitlyCopyable, Movable):
    """How a picture is exposed: its mean grey (0..255) and the shares of its pixels that are burnt (grey of
    250 or more) and black (8 or less), in percent."""

    var mean: Float64
    var burnt: Float64
    var black: Float64


def frame_light(pixels: List[UInt8], width: Int, height: Int) -> FrameLight:
    """Over one pixel in four each way of an RGB picture."""
    var total = 0
    var burnt = 0
    var black = 0
    var n = 0
    for y in range(0, height, 4):
        var row = y * width * 3
        for x in range(0, width, 4):
            var o = row + x * 3
            var grey = (Int(pixels[o]) * 77 + Int(pixels[o + 1]) * 150 + Int(pixels[o + 2]) * 29) >> 8
            total += grey
            if grey >= 250:
                burnt += 1
            if grey <= 8:
                black += 1
            n += 1
    if n == 0:
        return FrameLight(0.0, 0.0, 0.0)
    return FrameLight(Float64(total) / Float64(n), 100.0 * Float64(burnt) / Float64(n), 100.0 * Float64(black) / Float64(n))


struct Shot(Movable):
    """One still frame of every stream, and the taking of it."""

    var pixels: List[List[UInt8]]
    var t_ns: List[Int]
    var before: NeckReading
    var after: NeckReading
    var seen: List[Int]
    var skip: Int
    var missing: Int
    """Streams whose frame has not come yet; 0 when the shot is complete."""
    var t0: Int

    def __init__(out self):
        self.pixels = List[List[UInt8]]()
        self.t_ns = List[Int]()
        self.before = NeckReading(0, 0, 0)
        self.after = NeckReading(0, 0, 0)
        self.seen = List[Int]()
        self.skip = 0
        self.missing = 0
        self.t0 = 0

    def start(mut self, mut cams: List[CameraReader], mut neck: PanTiltNeck, skip: Int) raises:
        """Read the neck, empty every queue: frame number `skip` + 1 of each stream from now is the one kept."""
        if len(self.pixels) != len(cams):
            self.pixels = List[List[UInt8]]()
            for i in range(len(cams)):
                self.pixels.append(List[UInt8](length=cams[i].frame_bytes(), fill=0))
        self.t_ns = List[Int]()
        self.seen = List[Int]()
        for i in range(len(cams)):
            if len(self.pixels[i]) != cams[i].frame_bytes():
                self.pixels[i] = List[UInt8](length=cams[i].frame_bytes(), fill=0)
            self.t_ns.append(-1)
            self.seen.append(0)
        self.skip = skip
        self.before = neck.read()
        for i in range(len(cams)):
            _ = cams[i].drain()
        self.t0 = Int(perf_counter_ns())
        self.missing = len(cams)

    def poll(mut self, mut cams: List[CameraReader], mut neck: PanTiltNeck, clock: Clock) raises -> Bool:
        """Take what has arrived. True once every stream has its frame; the neck is then read again."""
        if self.missing == 0:
            return True
        for i in range(len(cams)):
            if self.seen[i] > self.skip or cams[i].depth() == 0:
                continue
            if cams[i].take(self.pixels[i]):
                self.seen[i] += 1
                if self.seen[i] > self.skip:
                    self.t_ns[i] = clock.now()
                    self.missing -= 1
        if self.missing == 0:
            self.after = neck.read()
            return True
        return False

    def waited_s(self) -> Float64:
        return Float64(Int(perf_counter_ns()) - self.t0) * 1.0e-9

    def still(self) -> Bool:
        """The neck read the same before the first frame and after the last."""
        return abs(self.after.pan_steps - self.before.pan_steps) <= 1 and abs(self.after.tilt_steps - self.before.tilt_steps) <= 1


def take_still(mut cams: List[CameraReader], mut neck: PanTiltNeck, clock: Clock, skip: Int, timeout_s: Float64) raises -> Shot:
    """Empty every queue, then keep frame number `skip` + 1 of each stream as it arrives."""
    var shot = Shot()
    shot.start(cams, neck, skip)
    while not shot.poll(cams, neck, clock):
        if shot.waited_s() > timeout_s:
            raise Error("tour_rig: no frame from a camera in " + String(timeout_s) + " s")
        sleep(0.004)
    return shot^


def save_shot(mut w: TourWriter, shot: Shot, var f: TourFrame, clock: Clock) raises -> Int:
    """Write the shot's pictures and its row; returns the frame's number."""
    var first = shot.t_ns[0]
    var exposure = exposure_of(w.session)
    if exposure <= 0.0:
        exposure = -1.0  # automatic, or not set: the camera does not say what it used
    for i in range(len(shot.t_ns)):
        w.save_image(w.next_frame, i, shot.pixels[i])
        f.stamps.append(StreamStamp(shot.t_ns[i], -1.0, -1.0, exposure, -1.0))
        first = min(first, shot.t_ns[i])
    f.t_host_ns = first
    f.read_neck(w.session.neck, shot.after.pan_steps, shot.after.tilt_steps, clock.at(shot.after.t_ns))
    f.settled = shot.still()
    w.log_neck(clock.at(shot.before.t_ns), shot.before.pan_steps, shot.before.tilt_steps, f.pan_cmd, f.tilt_cmd)
    w.log_neck(clock.at(shot.after.t_ns), shot.after.pan_steps, shot.after.tilt_steps, f.pan_cmd, f.tilt_cmd)
    return w.add_frame(f^)


struct SweepPlan(Copyable, Movable):
    """The views of one sweep in the order they are taken, radians (pan + left, tilt + up)."""

    var pans: List[Float64]
    var tilts: List[Float64]

    def __init__(out self):
        self.pans = List[Float64]()
        self.tilts = List[Float64]()

    def count(self) -> Int:
        return len(self.pans)


def sweep_plan(session: TourSession, sweep: Int) -> SweepPlan:
    """Row by row of tilt, back and forth in pan, so that the head never crosses its whole travel between two views."""
    var plan = SweepPlan()
    var n_t = len(session.sweeps[sweep].tilts)
    var n_p = len(session.sweeps[sweep].pans)
    for b in range(n_t):
        for a in range(n_p):
            var a2 = a if b % 2 == 0 else n_p - 1 - a
            plan.pans.append(session.sweeps[sweep].pans[a2])
            plan.tilts.append(session.sweeps[sweep].tilts[b])
    return plan^


def plan_refusal(plan: SweepPlan, chain: NeckChain, neck: PanTiltNeck) -> String:
    """Why the servos' limits refuse the plan (a view, or the centre the head returns to), or ""."""
    for v in range(plan.count()):
        var r = neck.refusal(chain.pan_steps(plan.pans[v]), chain.tilt_steps(plan.tilts[v]))
        if r.byte_length() > 0:
            return "view " + String(v) + ": " + r
    var home = neck.refusal(chain.pan_steps(0.0), chain.tilt_steps(0.0))
    if home.byte_length() > 0:
        return "the centre: " + home
    return String("")
