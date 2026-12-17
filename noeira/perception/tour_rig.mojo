"""What records a tour on a head: the cameras, the neck and the clock around `tour_log`'s writer.

    var clock = Clock()
    var cams = open_cameras(w.session)                  # the session's devices, sizes and pixel format
    var plan = sweep_plan(w.session, sweep)             # the views of one sweep, in the order they are taken
    neck.goto(...); neck.wait_still()
    var shot = take_still(cams, neck, clock, 1, 20.0)   # one still frame of every stream
    _ = save_shot(w, shot, frame^, clock)

Shared by the recorder (`tools/perception/tour_record.mojo`), which waits on each step, and the calibration
UI (`tools/perception/tour_calibrate_ui.mojo`), which polls `Shot.poll` between two drawn frames.

    var head = Head.open(w.session)                     # UVC cameras, or one Orbbec depth camera
    var still = head.take_still(neck, clock, 20.0)      # every stream, depth and the IMU included
    _ = save_still(w, still, frame^, clock)

`Head` is what the recorder uses: it takes the session's cameras whichever kind they are. A session whose
streams name the device `orbbec:<serial>` (or `orbbec:` for the first camera found) is an Orbbec depth
camera read through its SDK (`noeira/vision/orbbec`): one `color` stream, and optionally `depth` (as
measured, in the left infrared camera's image) with `depth_registered` (resampled into colour's image by the
SDK). See "The Orbbec head" below for what differs.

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

## The Orbbec head (measured on a Gemini 336L, SDK 2.10.6, 2026-12-09)

⚠ AT 30 FRAMES A SECOND "THE SECOND FRAME AFTER" IS NOT A STILL FRAME. A colour frame reaches the host about
60 ms after its exposure began (30 ms of exposure, 31 ms between the camera's time for the frame and its
arrival), so the second frame set to arrive after the queue is emptied may have begun 28 ms BEFORE. The
frame set kept is the first one that ARRIVED at least `ORBBEC_LEAD_S` (0.15 s) after the neck was read.

- The frames carry what the UVC cameras did not: the camera's time, a sensor time (the camera's time minus
  half the exposure, in both streams), exposure, gain, the projector's state. They go in the frame's row.
- Fixed exposure is the pair exposure AND gain (`exposure_ms`, `gain`), and white balance has its own
  setting (`white_balance_k`). Each is written, read back, and then read once more in the metadata of a
  frame: a tour meant for one exposure is not recorded in another. Depth keeps its automatic exposure.
- The accelerometer's mean goes in the row in the head's frame (x along the view, y left, z up), from the
  sensor's axes through the camera's own IMU-to-colour rotation. THE CAMERA'S OWN TILT AND ROLL ON THE HEAD
  ARE NOT IN IT: a camera mounted a degree nose-down reads a degree of pitch at tilt 0. `imu.csv` holds
  every sample in the SENSOR's axes and the SDK's units.
"""

from std.ffi import external_call
from std.math import sqrt
from std.time import perf_counter_ns, sleep

from noeira.io.proc import quote_arg, run_capture
from noeira.perception.tour_log import (
    STREAM_DEPTH, STREAM_DEPTH_REGISTERED, NeckChain, StreamStamp, TourFrame, TourSession, TourTransform, TourWriter,
)
from noeira.robot.pan_tilt import NeckReading, PanTiltNeck
from noeira.vision.camera_thread import CameraReader
from noeira.vision.orbbec import (
    ImuSample, OrbbecCamera, OrbbecMode, orbbec_sdk_version, orbbec_shim_available,
    OB_ACCEL, OB_COLOR, OB_DEPTH, OB_DEPTH_ALIGNED, OB_FMT_Y16, OB_FMT_YUYV, OB_GYRO,
    OB_M_EXPOSURE, OB_M_GAIN, OB_M_LASER_POWER_LEVEL, OB_M_LASER_STATUS, OB_M_SENSOR_TIMESTAMP, OB_M_WHITE_BALANCE,
    OB_P_COLOR_AUTO_EXPOSURE, OB_P_COLOR_AUTO_WHITE_BALANCE, OB_P_COLOR_EXPOSURE, OB_P_COLOR_GAIN,
    OB_P_COLOR_WHITE_BALANCE, OB_P_DEPTH_UNIT,
)
from noeira.vision.yuyv import yuyv_to_bgr


struct Clock(Copyable, ImplicitlyCopyable, Movable):
    """Unix time in nanoseconds: the system's real-time clock when it was made, plus the monotonic clock since.

    Until 2026-12-09 the start was `time(2)`, whole seconds: every time of a session was late by one unknown
    amount under a second. Times of one session stayed right against each other; against another clock (a
    camera driver's arrival time) they did not."""

    var offset: Int

    def __init__(out self):
        var ts = List[Int64](length=2, fill=0)  # struct timespec: seconds, nanoseconds
        # CLOCK_REALTIME is 0 on Linux and on macOS.
        _ = external_call["clock_gettime", Int32, Int32, Pointer[Int64, MutUntrackedOrigin]](
            Int32(0), rebind[Pointer[Int64, MutUntrackedOrigin]](Pointer(to=ts[0]))
        )
        var mono = Int(perf_counter_ns())
        self.offset = Int(ts[0]) * 1_000_000_000 + Int(ts[1]) - mono

    def now(self) -> Int:
        return self.offset + Int(perf_counter_ns())

    def at(self, perf_ns: Int) -> Int:
        return self.offset + perf_ns


comptime EXPOSURE_UNSET = -1.0
comptime EXPOSURE_AUTOMATIC = 0.0


def exposure_of(session: TourSession, least_ms: Float64 = 5.0, most_ms: Float64 = 1000.0) raises -> Float64:
    """What the setting `exposure_ms` asks for: a time in seconds, `EXPOSURE_AUTOMATIC`, or `EXPOSURE_UNSET`
    when the session does not have it. The bounds are the UVC cameras' unless given."""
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
    if ms < least_ms or ms > most_ms:
        raise Error("tour_rig: exposure_ms " + v + " is outside " + String(least_ms) + ".." + String(most_ms) + " ms")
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


# ═══════════════════════════════════════════════════════════════════════════
# The Orbbec head
# ═══════════════════════════════════════════════════════════════════════════

comptime ORBBEC_DEVICE = "orbbec:"
comptime ORBBEC_LEAD_S: Float64 = 0.15
"""A frame set is still when it arrived this long after the neck was read (see the header)."""
comptime ORBBEC_COLOR_EXPOSURE_UNIT_S: Float64 = 1.0e-4
"""The colour exposure property and metadata count 100 microseconds [vendor; the sensor time agrees]."""
comptime ORBBEC_DEPTH_EXPOSURE_UNIT_S: Float64 = 1.0e-6


def session_is_orbbec(session: TourSession) raises -> Bool:
    """True when the session's streams are an Orbbec camera's. All of them, or none."""
    var n = 0
    for i in range(len(session.streams)):
        if session.streams[i].device.startswith(ORBBEC_DEVICE):
            n += 1
    if n != 0 and n != len(session.streams):
        raise Error("tour_rig: " + String(n) + " of " + String(len(session.streams)) + " streams are an Orbbec's: a head is one or the other")
    return n > 0


struct OrbbecStreams(Copyable, ImplicitlyCopyable, Movable):
    """Which of the session's streams is which; -1 when the session does not have it."""

    var color: Int
    var depth: Int
    var registered: Int

    def __init__(out self):
        self.color = -1
        self.depth = -1
        self.registered = -1


def orbbec_streams(session: TourSession) raises -> OrbbecStreams:
    """The session's streams as an Orbbec gives them: one `color`, then `depth`, then `depth_registered` (which
    needs the two others and has colour's size). Anything else is refused."""
    var out = OrbbecStreams()
    var device = session.streams[0].device.copy()
    for i in range(len(session.streams)):
        var name = session.streams[i].name.copy()
        if session.streams[i].device != device:
            raise Error("tour_rig: stream '" + name + "' is on '" + session.streams[i].device + "', not on '" + device + "'")
        if session.streams[i].kind == "color" and out.color < 0:
            if session.streams[i].channels != 3 or (session.streams[i].pixel_format != "YUYV" and session.streams[i].pixel_format != "YUY2"):
                raise Error("tour_rig: the Orbbec's colour stream is read as YUYV, three channels (stream '" + name + "')")
            out.color = i
        elif session.streams[i].kind == STREAM_DEPTH and out.depth < 0:
            out.depth = i
        elif session.streams[i].kind == STREAM_DEPTH_REGISTERED and out.registered < 0:
            out.registered = i
        else:
            raise Error("tour_rig: stream '" + name + "' (" + session.streams[i].kind + ") is not one an Orbbec head records, or is there twice")
    if out.color < 0:
        raise Error("tour_rig: an Orbbec head needs its colour stream")
    if out.registered >= 0:
        if out.depth < 0:
            raise Error("tour_rig: depth_registered is made from depth: the session needs both")
        if session.streams[out.registered].width != session.streams[out.color].width or session.streams[out.registered].height != session.streams[out.color].height:
            raise Error("tour_rig: depth_registered is in colour's image and has its size")
    return out


def _orbbec_serial(session: TourSession) -> String:
    return String(session.streams[0].device.removeprefix(ORBBEC_DEVICE))


def _number(text: String, what: String) raises -> Float64:
    if text.byte_length() == 0:
        raise Error("tour_rig: " + what + " is empty")
    for i in range(text.byte_length()):
        var c = Int(text.as_bytes()[i])
        if not ((c >= 0x30 and c <= 0x39) or c == 0x2E):
            raise Error("tour_rig: " + what + " is '" + text + "', not a number")
    return Float64(text)


def _set_checked(cam: OrbbecCamera, prop: Int, value: Float64, what: String) raises:
    """Write a property and require the camera to read it back."""
    var limits = cam.range(prop)
    if value < limits[0] or value > limits[1]:
        raise Error("tour_rig: " + what + " " + String(value) + " is outside the camera's " + String(limits[0]) + ".." + String(limits[1]))
    cam.set(prop, value)
    var back = cam.get(prop)
    if back != value:
        raise Error("tour_rig: the camera reads " + what + " back as " + String(back) + ", " + String(value) + " was written")


def orbbec_apply_settings(cam: OrbbecCamera, session: TourSession) raises -> String:
    """Give the colour camera the session's exposure, gain and white balance; returns what was set, in words.

    - `exposure_ms`: absent, nothing is touched; `automatic`; or a time, which needs `gain` beside it.
    - `white_balance_k`: absent, nothing is touched; `automatic`; or a temperature in kelvin.
    Each value is read back. Depth's exposure is left automatic."""
    var said = String("")
    var limits = cam.range(OB_P_COLOR_EXPOSURE)
    var exposure = exposure_of(
        session, limits[0] * ORBBEC_COLOR_EXPOSURE_UNIT_S * 1000.0, limits[1] * ORBBEC_COLOR_EXPOSURE_UNIT_S * 1000.0
    )
    if exposure == EXPOSURE_AUTOMATIC:
        cam.set(OB_P_COLOR_AUTO_EXPOSURE, 1.0)
        if cam.get(OB_P_COLOR_AUTO_EXPOSURE) != 1.0:
            raise Error("tour_rig: the camera did not take automatic exposure")
        said += "exposure automatic"
    elif exposure > 0.0:
        var gain = _number(session.setting("gain"), "the setting gain (a fixed exposure_ms needs it on this camera)")
        cam.set(OB_P_COLOR_AUTO_EXPOSURE, 0.0)
        if cam.get(OB_P_COLOR_AUTO_EXPOSURE) != 0.0:
            raise Error("tour_rig: the camera did not leave automatic exposure")
        var units = Float64(Int(exposure / ORBBEC_COLOR_EXPOSURE_UNIT_S + 0.5))
        _set_checked(cam, OB_P_COLOR_EXPOSURE, units, "the exposure")
        _set_checked(cam, OB_P_COLOR_GAIN, gain, "the gain")
        said += "exposure fixed at " + String(units / 10.0) + " ms, gain " + String(Int(gain))
    else:
        said += "exposure left as found"
    var wb = session.setting("white_balance_k")
    if wb == "automatic":
        cam.set(OB_P_COLOR_AUTO_WHITE_BALANCE, 1.0)
        if cam.get(OB_P_COLOR_AUTO_WHITE_BALANCE) != 1.0:
            raise Error("tour_rig: the camera did not take automatic white balance")
        said += ", white balance automatic"
    elif wb.byte_length() > 0:
        cam.set(OB_P_COLOR_AUTO_WHITE_BALANCE, 0.0)
        if cam.get(OB_P_COLOR_AUTO_WHITE_BALANCE) != 0.0:
            raise Error("tour_rig: the camera did not leave automatic white balance")
        _set_checked(cam, OB_P_COLOR_WHITE_BALANCE, _number(wb, "the setting white_balance_k"), "the white balance")
        said += ", white balance fixed at " + wb + " K"
    else:
        said += ", white balance left as found"
    return said


def _lens_into(cam: OrbbecCamera, mut session: TourSession, stream: Int, of: Int) raises:
    """The camera's own lens values for a stream, where the session gives none (fx 0)."""
    if session.streams[stream].fx != 0.0:
        return
    var l = cam.lens(of, session.streams[stream].width, session.streams[stream].height)
    session.streams[stream].model = "pinhole"
    session.streams[stream].fx = l.fx
    session.streams[stream].fy = l.fy
    session.streams[stream].cx = l.cx
    session.streams[stream].cy = l.cy
    # OpenCV's order: k1 k2 p1 p2 k3, then k4 k5 k6 when the camera has them
    session.streams[stream].dist = [l.k1, l.k2, l.p1, l.p2, l.k3]
    if l.k4 != 0.0 or l.k5 != 0.0 or l.k6 != 0.0:
        session.streams[stream].dist.append(l.k4)
        session.streams[stream].dist.append(l.k5)
        session.streams[stream].dist.append(l.k6)


def orbbec_fill_session(mut session: TourSession) raises -> String:
    """Complete a session with what its camera stores, before a tour is started with it. Opens the camera.

    Filled where the session is silent: each stream's lens values (the registered depth takes colour's,
    distortion included: the shim asks the SDK to register into the colour picture as delivered), the
    depth unit, the transforms depth to colour and IMU to colour, the raw depth's mount from colour's, what
    registers the depth. Always: the camera's serial number in every stream's `device`, and the settings that
    say what the camera and its times are. Returns what the camera is, in words."""
    var which = orbbec_streams(session)
    var cam = OrbbecCamera.open(_orbbec_serial(session))
    try:
        var serial = cam.serial()
        var colour_name = session.streams[which.color].name.copy()
        for i in range(len(session.streams)):
            session.streams[i].device = String(ORBBEC_DEVICE) + serial
        _lens_into(cam, session, which.color, OB_COLOR)
        var unit = cam.get(OB_P_DEPTH_UNIT)
        if which.depth >= 0:
            _lens_into(cam, session, which.depth, OB_DEPTH)
            if session.streams[which.depth].depth_unit_mm == 0.0:
                session.streams[which.depth].depth_unit_mm = unit
            var x = cam.extrinsic(OB_DEPTH, OB_COLOR)
            var t: List[Float64] = [x.trans_mm[0] * 0.001, x.trans_mm[1] * 0.001, x.trans_mm[2] * 0.001]
            if session.transform_of(session.streams[which.depth].name, colour_name) < 0:
                session.transforms.append(
                    TourTransform(session.streams[which.depth].name, colour_name, x.rot.copy(), t.copy(), "the camera's own values")
                )
            # depth's optical centre sits at t in colour's frame (x right, y down, z ahead); the head's frame
            # is x ahead, y left, z up
            var d = session.streams[which.depth].copy()
            var c = session.streams[which.color].copy()
            if d.mount_x == 0.0 and d.mount_y == 0.0 and d.mount_z == 0.0 and (c.mount_x != 0.0 or c.mount_y != 0.0 or c.mount_z != 0.0):
                session.streams[which.depth].mount_x = c.mount_x + t[2]
                session.streams[which.depth].mount_y = c.mount_y - t[0]
                session.streams[which.depth].mount_z = c.mount_z - t[1]
        if which.registered >= 0:
            _lens_into(cam, session, which.registered, OB_COLOR)
            if session.streams[which.registered].depth_unit_mm == 0.0:
                session.streams[which.registered].depth_unit_mm = unit
            var r = session.streams[which.registered].copy()
            if r.mount_x == 0.0 and r.mount_y == 0.0 and r.mount_z == 0.0:
                session.streams[which.registered].mount_x = session.streams[which.color].mount_x
                session.streams[which.registered].mount_y = session.streams[which.color].mount_y
                session.streams[which.registered].mount_z = session.streams[which.color].mount_z
            if session.registration.byte_length() == 0:
                session.registration = (
                    "Orbbec SDK " + orbbec_sdk_version() + ", its Align filter with TargetDistortion on: '"
                    + session.streams[which.depth].name + "' resampled into the picture of '" + colour_name
                    + "' as delivered, its lens's distortion included"
                )
        if session.transform_of("imu", colour_name) < 0:
            var xi = cam.extrinsic(OB_ACCEL, OB_COLOR)
            var ti: List[Float64] = [xi.trans_mm[0] * 0.001, xi.trans_mm[1] * 0.001, xi.trans_mm[2] * 0.001]
            session.transforms.append(TourTransform("imu", colour_name, xi.rot.copy(), ti^, "the camera's own values (accelerometer)"))
        session.set("camera", cam.name() + ", serial " + serial + ", firmware " + cam.firmware() + ", " + cam.connection())
        session.set("camera_sdk", "Orbbec SDK " + orbbec_sdk_version())
        session.set(
            "camera_times",
            "t_host_ns: the frame's arrival on the host, by the SDK. t_device: the camera's clock. t_sensor: t_device minus half the exposure (read on two frames, not Orbbec's statement)",
        )
        session.set("imu", "imu.csv is in the sensor's axes and the SDK's units; the frames' acc and gyro are in the head's frame")
        return cam.name() + ", serial " + serial + ", firmware " + cam.firmware() + ", " + cam.connection()
    finally:
        cam.close()


@fieldwise_init
struct Gravity(Copyable, ImplicitlyCopyable, Movable):
    """The mean of a still frame's accelerometer samples, in the SENSOR's axes."""

    var x: Float64
    var y: Float64
    var z: Float64
    var std: Float64
    var n: Int


struct Still(Movable):
    """One still frame of every stream, whichever kind the cameras are."""

    var pixels: List[List[UInt8]]
    """Per stream: its 8-bit picture (RGB for colour), empty for a depth stream."""
    var depth: List[List[UInt16]]
    """Per stream: its depth picture, empty for any other stream."""
    var stamps: List[StreamStamp]
    var before: NeckReading
    var after: NeckReading
    var laser: Float64
    var acc: List[ImuSample]
    """Every accelerometer sample since the last still frame, in the sensor's axes."""
    var gyro: List[ImuSample]
    var imu_lost: Int

    def __init__(out self):
        self.pixels = List[List[UInt8]]()
        self.depth = List[List[UInt16]]()
        self.stamps = List[StreamStamp]()
        self.before = NeckReading(0, 0, 0)
        self.after = NeckReading(0, 0, 0)
        self.laser = -1.0
        self.acc = List[ImuSample]()
        self.gyro = List[ImuSample]()
        self.imu_lost = 0

    def still(self) -> Bool:
        """The neck read the same before the first frame and after the last."""
        return abs(self.after.pan_steps - self.before.pan_steps) <= 1 and abs(self.after.tilt_steps - self.before.tilt_steps) <= 1

    def gravity(self, clock: Clock) -> Gravity:
        """The accelerometer over the samples that arrived between the two readings of the neck."""
        var t_lo = clock.at(self.before.t_ns)
        var t_hi = clock.at(self.after.t_ns)
        var g = Gravity(0.0, 0.0, 0.0, 0.0, 0)
        for i in range(len(self.acc)):
            if self.acc[i].t_host_us * 1000 >= t_lo and self.acc[i].t_host_us * 1000 <= t_hi:
                g.x += self.acc[i].x
                g.y += self.acc[i].y
                g.z += self.acc[i].z
                g.n += 1
        if g.n == 0:
            return g
        g.x /= Float64(g.n)
        g.y /= Float64(g.n)
        g.z /= Float64(g.n)
        var spread = 0.0
        for i in range(len(self.acc)):
            if self.acc[i].t_host_us * 1000 >= t_lo and self.acc[i].t_host_us * 1000 <= t_hi:
                var dx = self.acc[i].x - g.x
                var dy = self.acc[i].y - g.y
                var dz = self.acc[i].z - g.z
                spread += dx * dx + dy * dy + dz * dz
        g.std = sqrt(spread / Float64(g.n))
        return g

    def skew_s(self) -> Float64:
        """Between the streams' arrivals on the host."""
        var lo = self.stamps[0].t_host_ns
        var hi = lo
        for i in range(len(self.stamps)):
            lo = min(lo, self.stamps[i].t_host_ns)
            hi = max(hi, self.stamps[i].t_host_ns)
        return Float64(hi - lo) * 1.0e-9


def depth_valid(values: List[UInt16]) -> Float64:
    """The share of a depth picture that holds a reading."""
    if len(values) == 0:
        return 0.0
    var n = 0
    for i in range(len(values)):
        if values[i] != 0:
            n += 1
    return Float64(n) / Float64(len(values))


def _meta_s(cam: OrbbecCamera, stream: Int, field: Int, unit_s: Float64) raises -> Float64:
    var v = cam.meta(stream, field)
    if v:
        return Float64(v.value()) * unit_s
    return -1.0


def _orbbec_start(cam: OrbbecCamera, session: TourSession, which: OrbbecStreams) raises:
    """Give an opened camera the session's settings, start its streams, and hold its first frames to them."""
    var c = session.streams[which.color].copy()
    print("  " + cam.name() + ", serial " + cam.serial() + ", firmware " + cam.firmware() + ", " + cam.connection())
    print("    " + orbbec_apply_settings(cam, session))
    var depth_mode = OrbbecMode.off()
    if which.depth >= 0:
        var d = session.streams[which.depth].copy()
        var unit = cam.get(OB_P_DEPTH_UNIT)
        # 0 = a session `init` has not completed yet (`exposure --session FILE` comes before it): nothing to contradict
        var said = d.depth_unit_mm
        var said_registered = session.streams[which.registered].depth_unit_mm if which.registered >= 0 else 0.0
        if (said != 0.0 and unit != said) or (said_registered != 0.0 and unit != said_registered):
            raise Error("tour_rig: the camera's depth unit is " + String(unit) + " mm, the session says " + String(d.depth_unit_mm))
        depth_mode = OrbbecMode(d.width, d.height, Int(d.rate_hz + 0.5), OB_FMT_Y16)
    var imu_hz = 200
    var asked = session.setting("imu_hz")
    if asked.byte_length() > 0:
        imu_hz = Int(_number(asked, "the setting imu_hz"))
    var mapped = cam.global_time(True)
    cam.start(color=OrbbecMode(c.width, c.height, Int(c.rate_hz + 0.5), OB_FMT_YUYV), depth=depth_mode, sync=True, imu_hz=imu_hz)
    print(
        "    colour " + String(c.width) + "x" + String(c.height) + " YUYV at " + String(Int(c.rate_hz + 0.5)) + " /s"
        + ((", depth " + depth_mode.describe()) if which.depth >= 0 else String(""))
        + ", IMU at " + String(imu_hz) + " Hz" + ("" if mapped else ", the camera's clock NOT mapped to the host's")
    )
    # a new exposure is in the frames after a few of them; the last one must say what was asked
    var got = 0
    for _ in range(40):
        if cam.wait(1000):
            got += 1
            if got >= 6:
                break
    if got < 6:
        raise Error("tour_rig: the camera gave " + String(got) + " frame sets in its first seconds")
    var exposure = exposure_of(session, 0.0, 1.0e9)
    if exposure > 0.0:
        var told = _meta_s(cam, OB_COLOR, OB_M_EXPOSURE, ORBBEC_COLOR_EXPOSURE_UNIT_S)
        var gain = cam.meta(OB_COLOR, OB_M_GAIN)
        if told >= 0.0 and abs(told - exposure) > 0.51 * ORBBEC_COLOR_EXPOSURE_UNIT_S:
            raise Error("tour_rig: the frames are exposed for " + String(told * 1000.0) + " ms, the session asks for " + String(exposure * 1000.0))
        if gain and Float64(gain.value()) != _number(session.setting("gain"), "the setting gain"):
            raise Error("tour_rig: the frames' gain is " + String(gain.value()) + ", the session asks for " + session.setting("gain"))


struct Head(Movable):
    """The session's cameras, started: UVC cameras read through OpenCV, or one Orbbec through its SDK."""

    var cams: List[CameraReader]
    var orbbec: OrbbecCamera
    var which: OrbbecStreams
    var n_streams: Int
    var imu_rot: List[Float64]
    """The IMU's axes to the colour camera's, row by row."""
    var scratch: List[UInt8]
    var yuyv: List[UInt8]

    def __init__(out self, var cams: List[CameraReader], var orbbec: OrbbecCamera, which: OrbbecStreams, n_streams: Int, var imu_rot: List[Float64]):
        self.cams = cams^
        self.orbbec = orbbec^
        self.which = which
        self.n_streams = n_streams
        self.imu_rot = imu_rot^
        self.scratch = List[UInt8]()
        self.yuyv = List[UInt8]()

    @staticmethod
    def open(session: TourSession) raises -> Self:
        """Start the session's cameras with its settings. Prints what came up."""
        var identity: List[Float64] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        if not session_is_orbbec(session):
            return Self(open_cameras(session), OrbbecCamera.closed(), OrbbecStreams(), len(session.streams), identity^)
        if not orbbec_shim_available():
            raise Error("tour_rig: the session's camera is an Orbbec and the shim is not built (pixi run build-orbbec)")
        var which = orbbec_streams(session)
        var cam = OrbbecCamera.open(_orbbec_serial(session))
        var rot = identity.copy()
        try:
            _orbbec_start(cam, session, which)
        except e:
            cam.close()
            raise Error(String(e))
        var k = session.transform_of("imu", session.streams[which.color].name)
        if k >= 0:
            rot = session.transforms[k].rot.copy()
        return Self(List[CameraReader](), cam^, which, len(session.streams), rot^)

    def is_orbbec(self) -> Bool:
        return self.orbbec.is_open()

    def stop(mut self):
        """Stops every camera; one that fails to stop does not keep the others running."""
        for i in range(len(self.cams)):
            try:
                self.cams[i].stop()
            except:
                pass
        self.orbbec.close()

    def describe(self, session: TourSession) -> String:
        """What the cameras delivered, for the end of a run."""
        var s = String("")
        for i in range(len(self.cams)):
            s += "  " + session.streams[i].name + ": " + String(self.cams[i].frames_delivered()) + " frames delivered, "
            s += String(self.cams[i].read_failures()) + " read failures\n"
        return s

    def take_still(mut self, mut neck: PanTiltNeck, clock: Clock, timeout_s: Float64) raises -> Still:
        """One still frame of every stream. The neck is read before and after; `Still.still()` says whether it
        moved in between."""
        var out = Still()
        if not self.is_orbbec():
            var shot = take_still(self.cams, neck, clock, 1, timeout_s)
            out.before = shot.before
            out.after = shot.after
            for i in range(len(shot.t_ns)):
                out.stamps.append(StreamStamp(shot.t_ns[i], -1.0, -1.0, -1.0, -1.0))
                out.depth.append(List[UInt16]())
            swap(out.pixels, shot.pixels)
            return out^

        out.before = neck.read()
        var not_before = clock.at(out.before.t_ns) + Int(ORBBEC_LEAD_S * 1.0e9)
        _ = self.orbbec.flush()
        var t0 = Int(perf_counter_ns())
        while True:
            if Float64(Int(perf_counter_ns()) - t0) * 1.0e-9 > timeout_s:
                raise Error("tour_rig: no still frame set from the camera in " + String(timeout_s) + " s")
            if not self.orbbec.wait(1000):
                continue
            if self.orbbec.frame(OB_COLOR).t_host_us * 1000 >= not_before:
                break
        for _ in range(self.n_streams):
            out.pixels.append(List[UInt8]())
            out.depth.append(List[UInt16]())
            out.stamps.append(StreamStamp(-1, -1.0, -1.0, -1.0, -1.0))

        var c = self.orbbec.frame(OB_COLOR)
        _ = self.orbbec.copy(OB_COLOR, self.yuyv)
        yuyv_to_bgr(self.yuyv, c.width, c.height, out.pixels[self.which.color], rgb=True)
        out.stamps[self.which.color] = StreamStamp(
            c.t_host_us * 1000, Float64(c.t_device_us) * 1.0e-6, _meta_s(self.orbbec, OB_COLOR, OB_M_SENSOR_TIMESTAMP, 1.0e-6),
            _meta_s(self.orbbec, OB_COLOR, OB_M_EXPOSURE, ORBBEC_COLOR_EXPOSURE_UNIT_S), _meta_s(self.orbbec, OB_COLOR, OB_M_GAIN, 1.0),
        )
        if self.which.depth >= 0:
            var d = self.orbbec.depth(out.depth[self.which.depth], self.scratch)
            var stamp = StreamStamp(
                d.t_host_us * 1000, Float64(d.t_device_us) * 1.0e-6, _meta_s(self.orbbec, OB_DEPTH, OB_M_SENSOR_TIMESTAMP, 1.0e-6),
                _meta_s(self.orbbec, OB_DEPTH, OB_M_EXPOSURE, ORBBEC_DEPTH_EXPOSURE_UNIT_S), _meta_s(self.orbbec, OB_DEPTH, OB_M_GAIN, 1.0),
                depth_valid(out.depth[self.which.depth]),
            )
            out.stamps[self.which.depth] = stamp
            var on = self.orbbec.meta(OB_DEPTH, OB_M_LASER_STATUS)
            var level = self.orbbec.meta(OB_DEPTH, OB_M_LASER_POWER_LEVEL)
            if on and level:
                out.laser = Float64(level.value()) if on.value() != 0 else 0.0
            if self.which.registered >= 0:
                _ = self.orbbec.depth(out.depth[self.which.registered], self.scratch, aligned=True)
                stamp.valid = depth_valid(out.depth[self.which.registered])
                out.stamps[self.which.registered] = stamp
        out.after = neck.read()
        out.imu_lost = self.orbbec.imu(OB_ACCEL, out.acc) + self.orbbec.imu(OB_GYRO, out.gyro)
        return out^

    def color_frame(mut self, mut rgb: List[UInt8]) raises -> String:
        """The held frame set's colour picture as RGB, and what its metadata says of it, in words. Orbbec only."""
        var c = self.orbbec.frame(OB_COLOR)
        _ = self.orbbec.copy(OB_COLOR, self.yuyv)
        yuyv_to_bgr(self.yuyv, c.width, c.height, rgb, rgb=True)
        var said = String("exposure not told")
        var units = self.orbbec.meta(OB_COLOR, OB_M_EXPOSURE)
        if units:
            said = "exposure " + String(Float64(units.value()) / 10.0) + " ms"  # the metadata counts 100 us
        var gain = self.orbbec.meta(OB_COLOR, OB_M_GAIN)
        if gain:
            said += ", gain " + String(gain.value())
        var wb = self.orbbec.meta(OB_COLOR, OB_M_WHITE_BALANCE)
        if wb:
            said += ", white balance " + String(wb.value()) + " K"
        return said

    def set_exposure(self, exposure_s: Float64, gain: Float64) raises:
        """A fixed colour exposure and gain, read back. Orbbec only."""
        self.orbbec.set(OB_P_COLOR_AUTO_EXPOSURE, 0.0)
        _set_checked(self.orbbec, OB_P_COLOR_EXPOSURE, Float64(Int(exposure_s / ORBBEC_COLOR_EXPOSURE_UNIT_S + 0.5)), "the exposure")
        _set_checked(self.orbbec, OB_P_COLOR_GAIN, gain, "the gain")

    def set_automatic(self) raises:
        """Automatic exposure and white balance. Orbbec only."""
        self.orbbec.set(OB_P_COLOR_AUTO_EXPOSURE, 1.0)
        self.orbbec.set(OB_P_COLOR_AUTO_WHITE_BALANCE, 1.0)

    def to_head(self, x: Float64, y: Float64, z: Float64) -> List[Float64]:
        """A vector in the IMU's axes, in the head's frame (x along the view, y left, z up)."""
        var r = self.imu_rot.copy()
        var cx = r[0] * x + r[1] * y + r[2] * z   # in colour's optical frame: right, down, ahead
        var cy = r[3] * x + r[4] * y + r[5] * z
        var cz = r[6] * x + r[7] * y + r[8] * z
        return [cz, -cx, -cy]


def save_still(mut w: TourWriter, head: Head, still: Still, var f: TourFrame, clock: Clock) raises -> Int:
    """Write the still frame's pictures, its inertial samples and its row; returns the frame's number.

    The accelerometer's mean is over the samples that arrived between the two readings of the neck."""
    var first = still.stamps[0].t_host_ns
    var exposure = -1.0
    if not head.is_orbbec():
        exposure = exposure_of(w.session)
        if exposure <= 0.0:
            exposure = -1.0  # automatic, or not set: a UVC camera does not say what it used
    for i in range(len(still.stamps)):
        if w.session.streams[i].is_depth():
            w.save_depth(w.next_frame, i, still.depth[i])
        else:
            w.save_image(w.next_frame, i, still.pixels[i])
        var stamp = still.stamps[i]
        if not head.is_orbbec():
            stamp.exposure = exposure
        f.stamps.append(stamp)
        first = min(first, stamp.t_host_ns)
    f.t_host_ns = first
    f.laser = still.laser
    f.read_neck(w.session.neck, still.after.pan_steps, still.after.tilt_steps, clock.at(still.after.t_ns))
    f.settled = still.still()

    var t_lo = clock.at(still.before.t_ns)
    var t_hi = clock.at(still.after.t_ns)
    for i in range(len(still.acc)):
        var a = still.acc[i]
        w.log_imu(a.t_host_us * 1000, Float64(a.t_device_us) * 1.0e-6, "acc", a.x, a.y, a.z, a.temperature)
    var g = still.gravity(clock)
    if g.n > 0:
        var mean = head.to_head(g.x, g.y, g.z)
        f.acc_x = mean[0]
        f.acc_y = mean[1]
        f.acc_z = mean[2]
        f.acc_std = g.std
        f.acc_n = g.n
    var gx = 0.0
    var gy = 0.0
    var gz = 0.0
    var gn = 0
    for i in range(len(still.gyro)):
        var r = still.gyro[i]
        w.log_imu(r.t_host_us * 1000, Float64(r.t_device_us) * 1.0e-6, "gyro", r.x, r.y, r.z, r.temperature)
        if r.t_host_us * 1000 >= t_lo and r.t_host_us * 1000 <= t_hi:
            gx += r.x
            gy += r.y
            gz += r.z
            gn += 1
    if gn > 0 and g.n > 0:
        var mean = head.to_head(gx / Float64(gn), gy / Float64(gn), gz / Float64(gn))
        f.gyro_x = mean[0]
        f.gyro_y = mean[1]
        f.gyro_z = mean[2]
    w.log_neck(clock.at(still.before.t_ns), still.before.pan_steps, still.before.tilt_steps, f.pan_cmd, f.tilt_cmd)
    w.log_neck(clock.at(still.after.t_ns), still.after.pan_steps, still.after.tilt_steps, f.pan_cmd, f.tilt_cmd)
    return w.add_frame(f^)
