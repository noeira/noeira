"""The log of a stop-and-scan tour: what a camera on a pan and tilt neck saw, from where.

    var w = create_tour(dir, session)                   # writes session.json and the tables' headers
    var p = w.add_placement(TourPlacement("s03", "memory", "static", x, y, yaw, height))
    w.save_image(w.next_frame, 0, left_rgb)             # one image per stream, then the row
    w.save_image(w.next_frame, 1, right_rgb)
    _ = w.add_frame(frame)

    var tour = read_tour(dir)
    var report = check_tour(tour)                       # before leaving the room
    var views = tour_views(tour, 0, "memory")           # poses for a `PoseMemory`, with their frames

A TOUR is how a room is recorded for a memory of posed references
(`pose_memory.mojo`): the stand is put down at a measured STATION, at a measured
heading, and the neck sweeps a grid of pans and tilts, one frame per view once
the head is still. A PLACEMENT is one such putting down. The camera's pose is not
measured: it is computed from the placement, the neck's reading and the
constants of the neck (`tour_camera_pose`), so the log keeps all three.

## The folder

    session.json     once: streams with their intrinsics, the neck, the sweeps expected, settings
    placements.csv   one row per placement
    frames.csv       one row per saved frame, with one group of columns per stream
    neck.csv         every servo reading taken, not only the frames'
    imu.csv          every inertial sample, when the head has a sensor
    <stream>/000123.png   8-bit pixels as delivered: no resize, no undistortion

Plain files, so that tools in any language read a tour without this module. The
tables are comma separated with a header row and no quoting: a text field may
not hold a comma or a line break, and the writer refuses one. Angles are in
radians, lengths in metres, host times in nanoseconds of the clock named in
`session.json`. An absent number is an empty field.

Frames: the room and the stand are x forwards, y left, z up. Pan is positive to
the LEFT and tilt positive looking UP, whatever the servos' own signs are
(`NeckChain` holds those). The accelerometer's mean is given in the head's frame
(x along the view, y left, z up): at rest it points up, and its pitch is the
head's.

⚠ A ROW IS WRITTEN AFTER ITS IMAGES. `add_frame` refuses a frame whose image
files are not on disk, so a row always has its pictures, and a tour cut short by
a crash is a shorter tour (`resume_tour` continues it), not a broken one.

⚠ THE CHECKS ARE ABOUT THE TOUR, NOT ONLY THE FILES. A log can be perfectly
written and useless: a view taken while the head still moved, a station recorded
at one heading when the neck only pans 60 degrees each way, a test view taken
from a pose the memory already holds. `check_tour` names each of these while the
stand is still in the room. It only reads 8-bit streams: a depth stream's
encoding is not defined in format 1.
"""

from std.math import atan2, cos, pi, sin, sqrt
from std.os import makedirs
from std.os.path import exists

from noeira.io.fileio import file_size, write_text_atomic
from noeira.io.json import JsonDoc, JsonWriter, load_json
from noeira.io.png import PngImage, load_png_file, save_png
from .pose_memory import RefPose

comptime TOUR_FORMAT = 1
comptime ROLE_MEMORY = "memory"
"""Placements whose sweep becomes the memory's references."""
comptime ROLE_HELD_OUT = "held_out"
"""Placements kept for testing: never at a memory pose."""
comptime ROLE_NOISE = "noise"
"""Placements that measure the sensor (repeated frames facing a wall)."""
comptime ROLE_VOID = "void"
"""A placement that was given up (its sweep cut short, the stand knocked): its
frames stay on disk and nothing uses them."""
comptime KIND_SWEEP = "sweep"
comptime KIND_BURST = "burst"
comptime KIND_MOVING = "moving"
comptime KIND_MARK = "mark"


# ═══════════════════════════════════════════════════════════════════════════
# What a session declares
# ═══════════════════════════════════════════════════════════════════════════


struct TourStream(Copyable, Movable):
    """One camera stream: a folder of images and a group of columns."""

    var name: String
    """The folder and the column prefix: lower-case letters, digits, underscore."""
    var kind: String
    """`color`, `ir`, `depth` or `depth_registered`."""
    var width: Int
    var height: Int
    var channels: Int
    var rate_hz: Float64
    var pixel_format: String
    """As the device delivered it (`MJPG`, `YUY2`, ...), before decoding."""
    var device: String
    var model: String
    """`pinhole`, `fisheye`, or empty when the stream is not calibrated."""
    var fx: Float64
    var fy: Float64
    var cx: Float64
    var cy: Float64
    var dist: List[Float64]
    var mount_x: Float64
    """The optical centre in the head's frame, from the tilt axis, at tilt 0."""
    var mount_y: Float64
    var mount_z: Float64

    def __init__(out self, name: String, kind: String, width: Int, height: Int, channels: Int):
        self.name = name.copy()
        self.kind = kind.copy()
        self.width = width
        self.height = height
        self.channels = channels
        self.rate_hz = 0.0
        self.pixel_format = String("")
        self.device = String("")
        self.model = String("")
        self.fx = 0.0
        self.fy = 0.0
        self.cx = 0.0
        self.cy = 0.0
        self.dist = List[Float64]()
        self.mount_x = 0.0
        self.mount_y = 0.0
        self.mount_z = 0.0


struct NeckChain(Copyable, Movable):
    """From the stand to the head: a pan axis, then a tilt axis ahead of and above it.

    The stand's reference point is on the pan axis, at the height the placement
    records. The tilt axis is `tilt_x` ahead of the pan axis and `tilt_z` above
    that point.
    """

    var tilt_x: Float64
    var tilt_z: Float64
    var steps_per_turn: Int
    var pan_zero: Int
    var tilt_zero: Int
    var pan_sign: Int
    """+1 when the servo's count grows as the head turns LEFT."""
    var tilt_sign: Int
    """+1 when the servo's count grows as the head looks UP."""
    var source: String
    """Where the constants were read (a drawing, a file and its revision)."""

    def __init__(out self, tilt_x: Float64 = 0.0, tilt_z: Float64 = 0.0, steps_per_turn: Int = 4096,
                 pan_zero: Int = 2048, tilt_zero: Int = 2048, pan_sign: Int = 1, tilt_sign: Int = 1,
                 source: String = ""):
        self.tilt_x = tilt_x
        self.tilt_z = tilt_z
        self.steps_per_turn = steps_per_turn
        self.pan_zero = pan_zero
        self.tilt_zero = tilt_zero
        self.pan_sign = pan_sign
        self.tilt_sign = tilt_sign
        self.source = source.copy()

    def pan_of(self, steps: Int) -> Float64:
        return Float64(self.pan_sign * (steps - self.pan_zero)) * 2.0 * pi / Float64(self.steps_per_turn)

    def tilt_of(self, steps: Int) -> Float64:
        return Float64(self.tilt_sign * (steps - self.tilt_zero)) * 2.0 * pi / Float64(self.steps_per_turn)

    def pan_steps(self, pan: Float64) -> Int:
        """The count to command for a pan: the nearest step."""
        return self.pan_zero + self.pan_sign * _round(pan * Float64(self.steps_per_turn) / (2.0 * pi))

    def tilt_steps(self, tilt: Float64) -> Int:
        return self.tilt_zero + self.tilt_sign * _round(tilt * Float64(self.steps_per_turn) / (2.0 * pi))


def _round(v: Float64) -> Int:
    return Int(v + 0.5) if v >= 0.0 else -Int(0.5 - v)


@fieldwise_init
struct TourSweep(Copyable, Movable):
    """The views every placement of one role must hold: each pan at each tilt."""

    var role: String
    var pans: List[Float64]
    var tilts: List[Float64]


struct TourSession(Copyable, Movable):
    var format: Int
    var date: String
    var room: String
    var operator: String
    var stand: String
    """What carries the neck, and where its height is measured from."""
    var room_frame: String
    """Origin, axes, how it was measured."""
    var clock: String
    """The host clock every `*_host_ns` uses."""
    var streams: List[TourStream]
    var neck: NeckChain
    var sweeps: List[TourSweep]
    var headings_per_station: Int
    """How many headings, evenly spread, each station of role `memory` needs."""
    var setting_keys: List[String]
    var setting_values: List[String]

    def __init__(out self):
        self.format = TOUR_FORMAT
        self.date = String("")
        self.room = String("")
        self.operator = String("")
        self.stand = String("")
        self.room_frame = String("")
        self.clock = String("")
        self.streams = List[TourStream]()
        self.neck = NeckChain()
        self.sweeps = List[TourSweep]()
        self.headings_per_station = 1
        self.setting_keys = List[String]()
        self.setting_values = List[String]()

    def set(mut self, key: String, value: String):
        """A free setting (exposure, focus, a firmware version): kept as text. A key already there is replaced."""
        for i in range(len(self.setting_keys)):
            if self.setting_keys[i] == key:
                self.setting_values[i] = value.copy()
                return
        self.setting_keys.append(key.copy())
        self.setting_values.append(value.copy())

    def setting(self, key: String) -> String:
        """The setting's text, or "" when the session does not have it."""
        for i in range(len(self.setting_keys)):
            if self.setting_keys[i] == key:
                return self.setting_values[i].copy()
        return String("")

    def sweep_of(self, role: String) -> Int:
        for i in range(len(self.sweeps)):
            if self.sweeps[i].role == role:
                return i
        return -1


struct TourPlacement(Copyable, Movable):
    var placement: Int
    """Set by the writer."""
    var station: String
    var role: String
    var condition: String
    """`static`, `people` or `moved`: what the room was like."""
    var x: Float64
    var y: Float64
    var base_yaw: Float64
    var base_height: Float64
    var sigma_xy: Float64
    """The measure's own estimated error."""
    var sigma_yaw: Float64
    var note: String

    def __init__(out self, station: String, role: String, condition: String, x: Float64, y: Float64,
                 base_yaw: Float64, base_height: Float64, sigma_xy: Float64 = 0.01,
                 sigma_yaw: Float64 = 0.01, note: String = ""):
        self.placement = -1
        self.station = station.copy()
        self.role = role.copy()
        self.condition = condition.copy()
        self.x = x
        self.y = y
        self.base_yaw = base_yaw
        self.base_height = base_height
        self.sigma_xy = sigma_xy
        self.sigma_yaw = sigma_yaw
        self.note = note.copy()


@fieldwise_init
struct StreamStamp(Copyable, ImplicitlyCopyable, Movable):
    """What one stream says of one frame. A negative value is absent. `exposure` is in seconds."""

    var t_host_ns: Int
    var t_device: Float64
    var t_sensor: Float64
    var exposure: Float64
    var gain: Float64


struct TourFrame(Copyable, Movable):
    var frame: Int
    var placement: Int
    """-1 in a moving segment."""
    var segment: Int
    var kind: String
    var t_host_ns: Int
    var pan_cmd: Float64
    var tilt_cmd: Float64
    var pan_steps: Int
    var tilt_steps: Int
    var pan: Float64
    var tilt: Float64
    var neck_t_host_ns: Int
    var settled: Bool
    """Both servos held their target and nothing moved before the frame."""
    var acc_x: Float64
    var acc_y: Float64
    var acc_z: Float64
    var acc_std: Float64
    var acc_n: Int
    """Samples in the mean; 0 when the head has no accelerometer."""
    var gyro_x: Float64
    var gyro_y: Float64
    var gyro_z: Float64
    var stamps: List[StreamStamp]
    """One per stream, in the session's order."""

    def __init__(out self, placement: Int, kind: String, t_host_ns: Int):
        self.frame = -1
        self.placement = placement
        self.segment = 0
        self.kind = kind.copy()
        self.t_host_ns = t_host_ns
        self.pan_cmd = 0.0
        self.tilt_cmd = 0.0
        self.pan_steps = 0
        self.tilt_steps = 0
        self.pan = 0.0
        self.tilt = 0.0
        self.neck_t_host_ns = t_host_ns
        self.settled = False
        self.acc_x = 0.0
        self.acc_y = 0.0
        self.acc_z = 0.0
        self.acc_std = 0.0
        self.acc_n = 0
        self.gyro_x = 0.0
        self.gyro_y = 0.0
        self.gyro_z = 0.0
        self.stamps = List[StreamStamp]()

    def read_neck(mut self, neck: NeckChain, pan_steps: Int, tilt_steps: Int, t_host_ns: Int):
        """The servos' counts, and the angles they stand for."""
        self.pan_steps = pan_steps
        self.tilt_steps = tilt_steps
        self.pan = neck.pan_of(pan_steps)
        self.tilt = neck.tilt_of(tilt_steps)
        self.neck_t_host_ns = t_host_ns


# ═══════════════════════════════════════════════════════════════════════════
# The camera's pose
# ═══════════════════════════════════════════════════════════════════════════


def _wrap(a: Float64) -> Float64:
    var r = a
    while r > pi:
        r -= 2.0 * pi
    while r <= -pi:
        r += 2.0 * pi
    return r


def tour_camera_pose(place: TourPlacement, neck: NeckChain, stream: TourStream, pan: Float64, tilt: Float64) -> RefPose:
    """Where a stream's camera is, for a level stand: placement, then pan, then tilt, then the mount."""
    var c = cos(tilt)
    var s = sin(tilt)
    # the mount turned about the tilt axis (looking up lifts what is ahead), then set on that axis
    var qx = neck.tilt_x + c * stream.mount_x - s * stream.mount_z
    var qy = stream.mount_y
    var qz = neck.tilt_z + s * stream.mount_x + c * stream.mount_z
    var yaw = place.base_yaw + pan
    var cy = cos(yaw)
    var sy = sin(yaw)
    return RefPose(place.x + cy * qx - sy * qy, place.y + sy * qx + cy * qy, place.base_height + qz, _wrap(yaw), tilt)


# ═══════════════════════════════════════════════════════════════════════════
# Text
# ═══════════════════════════════════════════════════════════════════════════


def _pad6(n: Int) -> String:
    var s = String(n)
    while s.byte_length() < 6:
        s = "0" + s
    return s


def _clean(field: String, what: String) raises -> String:
    if field.find(",") >= 0 or field.find("\n") >= 0 or field.find("\r") >= 0:
        raise Error("tour_log: " + what + " '" + field + "' holds a comma or a line break, which the tables cannot carry")
    return field.copy()


def _name_ok(name: String) -> Bool:
    if name.byte_length() == 0:
        return False
    for b in name.as_bytes():
        var c = Int(b)
        var lower = c >= 0x61 and c <= 0x7A
        var digit = c >= 0x30 and c <= 0x39
        if not (lower or digit or c == 0x5F):
            return False
    return True


def _opt(v: Float64) -> String:
    return String("") if v < 0.0 else String(v)


def _opt_int(v: Int) -> String:
    return String("") if v < 0 else String(v)


def stream_image_path(dir: String, stream: String, frame: Int) -> String:
    return dir + "/" + stream + "/" + _pad6(frame) + ".png"


def _frames_header(session: TourSession) -> String:
    var h = String("frame,placement,segment,kind,t_host_ns,pan_cmd,tilt_cmd,pan_steps,tilt_steps,pan,tilt,neck_t_host_ns,settled,acc_x,acc_y,acc_z,acc_std,acc_n,gyro_x,gyro_y,gyro_z")
    for i in range(len(session.streams)):
        var n = session.streams[i].name.copy()
        h += "," + n + "_t_host_ns," + n + "_t_device," + n + "_t_sensor," + n + "_exposure," + n + "_gain"
    return h


comptime _PLACEMENTS_HEADER = "placement,station,role,condition,x,y,base_yaw,base_height,sigma_xy,sigma_yaw,note"
comptime _NECK_HEADER = "t_host_ns,pan_steps,tilt_steps,pan_cmd,tilt_cmd"
comptime _IMU_HEADER = "t_host_ns,t_device,kind,x,y,z,temperature"


def session_json(s: TourSession) raises -> String:
    var w = JsonWriter()
    w.begin_object()
    w.member("format", s.format)
    w.member("date", s.date)
    w.member("room", s.room)
    w.member("operator", s.operator)
    w.member("stand", s.stand)
    w.member("room_frame", s.room_frame)
    w.member("clock", s.clock)
    w.member("headings_per_station", s.headings_per_station)
    w.key("streams")
    w.begin_array()
    for i in range(len(s.streams)):
        w.begin_object()
        w.member("name", s.streams[i].name)
        w.member("kind", s.streams[i].kind)
        w.member("width", s.streams[i].width)
        w.member("height", s.streams[i].height)
        w.member("channels", s.streams[i].channels)
        w.member("rate_hz", s.streams[i].rate_hz)
        w.member("pixel_format", s.streams[i].pixel_format)
        w.member("device", s.streams[i].device)
        w.member("model", s.streams[i].model)
        w.key("intrinsics")
        w.begin_array()
        w.number(s.streams[i].fx)
        w.number(s.streams[i].fy)
        w.number(s.streams[i].cx)
        w.number(s.streams[i].cy)
        w.end_array()
        w.key("dist")
        w.begin_array()
        for j in range(len(s.streams[i].dist)):
            w.number(s.streams[i].dist[j])
        w.end_array()
        w.key("mount")
        w.begin_array()
        w.number(s.streams[i].mount_x)
        w.number(s.streams[i].mount_y)
        w.number(s.streams[i].mount_z)
        w.end_array()
        w.end_object()
    w.end_array()
    w.key("neck")
    w.begin_object()
    w.member("tilt_x", s.neck.tilt_x)
    w.member("tilt_z", s.neck.tilt_z)
    w.member("steps_per_turn", s.neck.steps_per_turn)
    w.member("pan_zero", s.neck.pan_zero)
    w.member("tilt_zero", s.neck.tilt_zero)
    w.member("pan_sign", s.neck.pan_sign)
    w.member("tilt_sign", s.neck.tilt_sign)
    w.member("source", s.neck.source)
    w.end_object()
    w.key("sweeps")
    w.begin_array()
    for i in range(len(s.sweeps)):
        w.begin_object()
        w.member("role", s.sweeps[i].role)
        w.key("pans")
        w.begin_array()
        for j in range(len(s.sweeps[i].pans)):
            w.number(s.sweeps[i].pans[j])
        w.end_array()
        w.key("tilts")
        w.begin_array()
        for j in range(len(s.sweeps[i].tilts)):
            w.number(s.sweeps[i].tilts[j])
        w.end_array()
        w.end_object()
    w.end_array()
    w.key("settings")
    w.begin_object()
    for i in range(len(s.setting_keys)):
        w.member(s.setting_keys[i], s.setting_values[i])
    w.end_object()
    w.end_object()
    return w.done()


def _need(doc: JsonDoc, node: Int, name: String) raises -> Int:
    var f = doc.field(node, name)
    if f < 0:
        raise Error("tour_log: session.json has no '" + name + "'")
    return f


def parse_session(doc: JsonDoc) raises -> TourSession:
    var root = doc.root()
    var s = TourSession()
    s.format = doc.integer(_need(doc, root, "format"))
    if s.format != TOUR_FORMAT:
        raise Error("tour_log: format " + String(s.format) + ", this reader knows " + String(TOUR_FORMAT))
    s.date = doc.string(_need(doc, root, "date"))
    s.room = doc.string(_need(doc, root, "room"))
    s.operator = doc.string(_need(doc, root, "operator"))
    s.stand = doc.string(_need(doc, root, "stand"))
    s.room_frame = doc.string(_need(doc, root, "room_frame"))
    s.clock = doc.string(_need(doc, root, "clock"))
    s.headings_per_station = doc.integer(_need(doc, root, "headings_per_station"))
    var streams = _need(doc, root, "streams")
    for i in range(doc.size(streams)):
        var n = doc.at(streams, i)
        var st = TourStream(
            doc.string(_need(doc, n, "name")), doc.string(_need(doc, n, "kind")),
            doc.integer(_need(doc, n, "width")), doc.integer(_need(doc, n, "height")),
            doc.integer(_need(doc, n, "channels")),
        )
        st.rate_hz = doc.number(_need(doc, n, "rate_hz"))
        st.pixel_format = doc.string(_need(doc, n, "pixel_format"))
        st.device = doc.string(_need(doc, n, "device"))
        st.model = doc.string(_need(doc, n, "model"))
        var k = _need(doc, n, "intrinsics")
        if doc.size(k) != 4:
            raise Error("tour_log: stream '" + st.name + "' has " + String(doc.size(k)) + " intrinsics, not fx fy cx cy")
        st.fx = doc.number(doc.at(k, 0))
        st.fy = doc.number(doc.at(k, 1))
        st.cx = doc.number(doc.at(k, 2))
        st.cy = doc.number(doc.at(k, 3))
        var dist = _need(doc, n, "dist")
        for j in range(doc.size(dist)):
            st.dist.append(doc.number(doc.at(dist, j)))
        var m = _need(doc, n, "mount")
        if doc.size(m) != 3:
            raise Error("tour_log: stream '" + st.name + "' has a mount of " + String(doc.size(m)) + " numbers, not x y z")
        st.mount_x = doc.number(doc.at(m, 0))
        st.mount_y = doc.number(doc.at(m, 1))
        st.mount_z = doc.number(doc.at(m, 2))
        s.streams.append(st^)
    var neck = _need(doc, root, "neck")
    s.neck = NeckChain(
        doc.number(_need(doc, neck, "tilt_x")), doc.number(_need(doc, neck, "tilt_z")),
        doc.integer(_need(doc, neck, "steps_per_turn")), doc.integer(_need(doc, neck, "pan_zero")),
        doc.integer(_need(doc, neck, "tilt_zero")), doc.integer(_need(doc, neck, "pan_sign")),
        doc.integer(_need(doc, neck, "tilt_sign")), doc.string(_need(doc, neck, "source")),
    )
    var sweeps = _need(doc, root, "sweeps")
    for i in range(doc.size(sweeps)):
        var n = doc.at(sweeps, i)
        var pans = List[Float64]()
        var tilts = List[Float64]()
        var pn = _need(doc, n, "pans")
        for j in range(doc.size(pn)):
            pans.append(doc.number(doc.at(pn, j)))
        var tn = _need(doc, n, "tilts")
        for j in range(doc.size(tn)):
            tilts.append(doc.number(doc.at(tn, j)))
        s.sweeps.append(TourSweep(doc.string(_need(doc, n, "role")), pans^, tilts^))
    var settings = _need(doc, root, "settings")
    for i in range(doc.size(settings)):
        s.setting_keys.append(doc.key_at(settings, i))
        s.setting_values.append(doc.string(doc.at(settings, i)))
    return s^


def _check_session(s: TourSession) raises:
    if len(s.streams) == 0:
        raise Error("tour_log: a session with no stream")
    for i in range(len(s.streams)):
        if not _name_ok(s.streams[i].name):
            raise Error("tour_log: stream name '" + s.streams[i].name + "' (lower-case letters, digits and underscore only)")
        for j in range(i):
            if s.streams[j].name == s.streams[i].name:
                raise Error("tour_log: two streams named '" + s.streams[i].name + "'")
        if s.streams[i].width <= 0 or s.streams[i].height <= 0 or s.streams[i].channels < 1 or s.streams[i].channels > 4:
            raise Error("tour_log: stream '" + s.streams[i].name + "' has no usable size")
    if s.neck.steps_per_turn <= 0 or abs(s.neck.pan_sign) != 1 or abs(s.neck.tilt_sign) != 1:
        raise Error("tour_log: the neck needs its steps per turn and signs of +1 or -1")


# ═══════════════════════════════════════════════════════════════════════════
# Writing
# ═══════════════════════════════════════════════════════════════════════════


def _append(path: String, text: String) raises:
    with open(path, "a") as f:
        f.write(text)


struct TourWriter(Movable):
    var dir: String
    var session: TourSession
    var png_level: Int
    var next_frame: Int
    var next_placement: Int
    var last_t_host_ns: Int
    var neck_lines: String
    var imu_lines: String
    var imu_started: Bool

    def __init__(out self, dir: String, var session: TourSession, png_level: Int):
        self.dir = dir.copy()
        self.session = session^
        self.png_level = png_level
        self.next_frame = 0
        self.next_placement = 0
        self.last_t_host_ns = -1
        self.neck_lines = String("")
        self.imu_lines = String("")
        self.imu_started = False

    def add_placement(mut self, var p: TourPlacement) raises -> Int:
        """Record a putting down of the stand; returns its number."""
        p.placement = self.next_placement
        var line = String(p.placement) + "," + _clean(p.station, "station") + "," + _clean(p.role, "role") + ","
        line += _clean(p.condition, "condition") + "," + String(p.x) + "," + String(p.y) + "," + String(p.base_yaw) + ","
        line += String(p.base_height) + "," + String(p.sigma_xy) + "," + String(p.sigma_yaw) + "," + _clean(p.note, "note") + "\n"
        _append(self.dir + "/placements.csv", line)
        self.next_placement += 1
        return p.placement

    def save_image(self, frame: Int, stream: Int, pixels: List[UInt8]) raises:
        """One stream's picture for frame `frame` (`next_frame`): HWC, 8-bit, RGB order for colour."""
        if frame != self.next_frame:
            raise Error("tour_log: image for frame " + String(frame) + " while the next frame is " + String(self.next_frame))
        if stream < 0 or stream >= len(self.session.streams):
            raise Error("tour_log: no stream " + String(stream))
        var w = self.session.streams[stream].width
        var h = self.session.streams[stream].height
        var c = self.session.streams[stream].channels
        if len(pixels) != w * h * c:
            raise Error(
                "tour_log: " + String(len(pixels)) + " bytes for stream '" + self.session.streams[stream].name
                + "', which is " + String(w) + "x" + String(h) + "x" + String(c)
            )
        save_png(stream_image_path(self.dir, self.session.streams[stream].name, frame), pixels, w, h, c, self.png_level)

    def add_frame(mut self, var f: TourFrame) raises -> Int:
        """Write the frame's row. Its images must already be saved; returns its number."""
        f.frame = self.next_frame
        if len(f.stamps) != len(self.session.streams):
            raise Error("tour_log: a frame with " + String(len(f.stamps)) + " stamps for " + String(len(self.session.streams)) + " streams")
        if f.placement >= self.next_placement:
            raise Error("tour_log: frame of placement " + String(f.placement) + ", which was not added")
        if f.t_host_ns <= self.last_t_host_ns:
            raise Error("tour_log: frame at " + String(f.t_host_ns) + " ns, not after the previous one")
        for i in range(len(self.session.streams)):
            var path = stream_image_path(self.dir, self.session.streams[i].name, f.frame)
            if not exists(path):
                raise Error("tour_log: frame " + String(f.frame) + " has no image for stream '" + self.session.streams[i].name + "'")
        var line = String(f.frame) + "," + _opt_int(f.placement) + "," + String(f.segment) + "," + _clean(f.kind, "kind") + ","
        line += String(f.t_host_ns) + "," + String(f.pan_cmd) + "," + String(f.tilt_cmd) + "," + String(f.pan_steps) + ","
        line += String(f.tilt_steps) + "," + String(f.pan) + "," + String(f.tilt) + "," + String(f.neck_t_host_ns) + ","
        line += String(1 if f.settled else 0) + ","
        if f.acc_n > 0:
            line += String(f.acc_x) + "," + String(f.acc_y) + "," + String(f.acc_z) + "," + String(f.acc_std) + "," + String(f.acc_n) + ","
            line += String(f.gyro_x) + "," + String(f.gyro_y) + "," + String(f.gyro_z)
        else:
            line += ",,,,0,,,"
        for i in range(len(f.stamps)):
            line += "," + _opt_int(f.stamps[i].t_host_ns) + "," + _opt(f.stamps[i].t_device) + "," + _opt(f.stamps[i].t_sensor)
            line += "," + _opt(f.stamps[i].exposure) + "," + _opt(f.stamps[i].gain)
        line += "\n"
        self.flush()
        _append(self.dir + "/frames.csv", line)
        self.last_t_host_ns = f.t_host_ns
        self.next_frame += 1
        return f.frame

    def log_neck(mut self, t_host_ns: Int, pan_steps: Int, tilt_steps: Int, pan_cmd: Float64, tilt_cmd: Float64):
        """A servo reading, kept in memory until the next frame or `flush`."""
        self.neck_lines += String(t_host_ns) + "," + String(pan_steps) + "," + String(tilt_steps) + ","
        self.neck_lines += String(pan_cmd) + "," + String(tilt_cmd) + "\n"

    def log_imu(mut self, t_host_ns: Int, t_device: Float64, kind: String, x: Float64, y: Float64, z: Float64, temperature: Float64) raises:
        """An inertial sample (`kind` is `acc` or `gyro`), kept in memory until the next frame or `flush`."""
        self.imu_lines += String(t_host_ns) + "," + _opt(t_device) + "," + _clean(kind, "kind") + ","
        self.imu_lines += String(x) + "," + String(y) + "," + String(z) + "," + String(temperature) + "\n"

    def flush(mut self) raises:
        if self.neck_lines.byte_length() > 0:
            _append(self.dir + "/neck.csv", self.neck_lines)
            self.neck_lines = String("")
        if self.imu_lines.byte_length() > 0:
            if not self.imu_started and not exists(self.dir + "/imu.csv"):
                _append(self.dir + "/imu.csv", String(_IMU_HEADER) + "\n")
            self.imu_started = True
            _append(self.dir + "/imu.csv", self.imu_lines)
            self.imu_lines = String("")


def create_tour(dir: String, session: TourSession, png_level: Int = 1) raises -> TourWriter:
    """Start a tour in `dir`. Refuses a folder that already holds one."""
    _check_session(session)
    if exists(dir + "/session.json"):
        raise Error("tour_log: '" + dir + "' already holds a tour (resume_tour continues it)")
    makedirs(dir, exist_ok=True)
    for i in range(len(session.streams)):
        makedirs(dir + "/" + session.streams[i].name, exist_ok=True)
    write_text_atomic(dir + "/placements.csv", String(_PLACEMENTS_HEADER) + "\n")
    write_text_atomic(dir + "/frames.csv", _frames_header(session) + "\n")
    write_text_atomic(dir + "/neck.csv", String(_NECK_HEADER) + "\n")
    # last: a folder with a session.json is a tour
    write_text_atomic(dir + "/session.json", session_json(session) + "\n")
    return TourWriter(dir, session.copy(), png_level)


def void_placement(dir: String, placement: Int) raises:
    """Give a placement up: its role becomes `void`, its frames stay, nothing uses them.

    For a sweep that was cut short or a stand that was knocked. The placement is
    recorded again as a new one.
    """
    var path = dir + "/placements.csv"
    var f = open(path, "r")
    var text = f.read()
    f.close()
    var out = String("")
    var found = False
    var first = True
    for raw in text.split("\n"):
        var line = String(raw)
        if line.byte_length() == 0:
            continue
        if first:
            first = False
            out += line + "\n"
            continue
        var fields = List[String]()
        for part in line.split(","):
            fields.append(String(part))
        if len(fields) >= 3 and fields[0] == String(placement):
            fields[2] = String(ROLE_VOID)
            found = True
        for k in range(len(fields)):
            out += fields[k] + ("," if k + 1 < len(fields) else "\n")
    if not found:
        raise Error("tour_log: '" + dir + "' has no placement " + String(placement))
    write_text_atomic(path, out)


def resume_tour(dir: String, png_level: Int = 1) raises -> TourWriter:
    """Continue a tour that was cut short: the next placement and frame follow the rows on disk."""
    var tour = read_tour(dir)
    var w = TourWriter(dir, tour.session.copy(), png_level)
    w.next_placement = len(tour.placements)
    w.next_frame = len(tour.frames)
    if len(tour.frames) > 0:
        w.last_t_host_ns = tour.frames[len(tour.frames) - 1].t_host_ns
    return w^


# ═══════════════════════════════════════════════════════════════════════════
# Reading
# ═══════════════════════════════════════════════════════════════════════════


struct _Table(Movable):
    var path: String
    var header: List[String]
    var rows: List[List[String]]

    def __init__(out self, path: String):
        self.path = path.copy()
        self.header = List[String]()
        self.rows = List[List[String]]()

    def col(self, name: String) raises -> Int:
        for i in range(len(self.header)):
            if self.header[i] == name:
                return i
        raise Error("tour_log: '" + self.path + "' has no column '" + name + "'")


def _read_table(path: String) raises -> _Table:
    var f = open(path, "r")
    var text = f.read()
    f.close()
    var t = _Table(path)
    var first = True
    var n = 0
    for raw in text.split("\n"):
        n += 1
        var line = String(raw)
        if line.byte_length() == 0:
            continue
        var fields = List[String]()
        for part in line.split(","):
            fields.append(String(part))
        if first:
            t.header = fields^
            first = False
            continue
        if len(fields) != len(t.header):
            raise Error(
                "tour_log: '" + path + "' line " + String(n) + " has " + String(len(fields)) + " fields for "
                + String(len(t.header)) + " columns"
            )
        t.rows.append(fields^)
    if first:
        raise Error("tour_log: '" + path + "' is empty")
    return t^


def _f64(s: String, absent: Float64) raises -> Float64:
    if s.byte_length() == 0:
        return absent
    return Float64(s)


def _int(s: String, absent: Int) raises -> Int:
    if s.byte_length() == 0:
        return absent
    return Int(s)


struct Tour(Movable):
    var dir: String
    var session: TourSession
    var placements: List[TourPlacement]
    var frames: List[TourFrame]

    def __init__(out self, dir: String, var session: TourSession):
        self.dir = dir.copy()
        self.session = session^
        self.placements = List[TourPlacement]()
        self.frames = List[TourFrame]()

    def image_path(self, frame: Int, stream: Int) -> String:
        return stream_image_path(self.dir, self.session.streams[stream].name, frame)

    def load_image(self, frame: Int, stream: Int) raises -> PngImage:
        return load_png_file(self.image_path(frame, stream))

    def camera_pose(self, frame: Int, stream: Int) raises -> RefPose:
        """The stream's camera at a frame, from the placement and the neck as read."""
        var p = self.frames[frame].placement
        if p < 0 or p >= len(self.placements):
            raise Error("tour_log: frame " + String(frame) + " has no placement, so no computed pose")
        return tour_camera_pose(
            self.placements[p], self.session.neck, self.session.streams[stream], self.frames[frame].pan, self.frames[frame].tilt
        )


def read_tour(dir: String) raises -> Tour:
    var session = parse_session(load_json(dir + "/session.json"))
    _check_session(session)
    var tour = Tour(dir, session^)

    var pt = _read_table(dir + "/placements.csv")
    var c_station = pt.col("station")
    var c_role = pt.col("role")
    var c_cond = pt.col("condition")
    var c_x = pt.col("x")
    var c_y = pt.col("y")
    var c_yaw = pt.col("base_yaw")
    var c_h = pt.col("base_height")
    var c_sxy = pt.col("sigma_xy")
    var c_syaw = pt.col("sigma_yaw")
    var c_note = pt.col("note")
    var c_pid = pt.col("placement")
    for r in range(len(pt.rows)):
        var p = TourPlacement(
            pt.rows[r][c_station], pt.rows[r][c_role], pt.rows[r][c_cond], Float64(pt.rows[r][c_x]),
            Float64(pt.rows[r][c_y]), Float64(pt.rows[r][c_yaw]), Float64(pt.rows[r][c_h]),
            Float64(pt.rows[r][c_sxy]), Float64(pt.rows[r][c_syaw]), pt.rows[r][c_note],
        )
        p.placement = Int(pt.rows[r][c_pid])
        tour.placements.append(p^)

    var ft = _read_table(dir + "/frames.csv")
    var k_frame = ft.col("frame")
    var k_place = ft.col("placement")
    var k_segment = ft.col("segment")
    var k_kind = ft.col("kind")
    var k_t = ft.col("t_host_ns")
    var k_pan_cmd = ft.col("pan_cmd")
    var k_tilt_cmd = ft.col("tilt_cmd")
    var k_pan_steps = ft.col("pan_steps")
    var k_tilt_steps = ft.col("tilt_steps")
    var k_pan = ft.col("pan")
    var k_tilt = ft.col("tilt")
    var k_neck_t = ft.col("neck_t_host_ns")
    var k_settled = ft.col("settled")
    var k_acc_x = ft.col("acc_x")
    var k_acc_y = ft.col("acc_y")
    var k_acc_z = ft.col("acc_z")
    var k_acc_std = ft.col("acc_std")
    var k_acc_n = ft.col("acc_n")
    var k_gyro_x = ft.col("gyro_x")
    var k_gyro_y = ft.col("gyro_y")
    var k_gyro_z = ft.col("gyro_z")
    var k_stream = List[Int]()
    for i in range(len(tour.session.streams)):
        var n = tour.session.streams[i].name.copy()
        k_stream.append(ft.col(n + "_t_host_ns"))
        k_stream.append(ft.col(n + "_t_device"))
        k_stream.append(ft.col(n + "_t_sensor"))
        k_stream.append(ft.col(n + "_exposure"))
        k_stream.append(ft.col(n + "_gain"))
    for r in range(len(ft.rows)):
        var f = TourFrame(_int(ft.rows[r][k_place], -1), ft.rows[r][k_kind], Int(ft.rows[r][k_t]))
        f.frame = Int(ft.rows[r][k_frame])
        f.segment = Int(ft.rows[r][k_segment])
        f.pan_cmd = Float64(ft.rows[r][k_pan_cmd])
        f.tilt_cmd = Float64(ft.rows[r][k_tilt_cmd])
        f.pan_steps = Int(ft.rows[r][k_pan_steps])
        f.tilt_steps = Int(ft.rows[r][k_tilt_steps])
        f.pan = Float64(ft.rows[r][k_pan])
        f.tilt = Float64(ft.rows[r][k_tilt])
        f.neck_t_host_ns = Int(ft.rows[r][k_neck_t])
        f.settled = Int(ft.rows[r][k_settled]) != 0
        f.acc_n = _int(ft.rows[r][k_acc_n], 0)
        f.acc_x = _f64(ft.rows[r][k_acc_x], 0.0)
        f.acc_y = _f64(ft.rows[r][k_acc_y], 0.0)
        f.acc_z = _f64(ft.rows[r][k_acc_z], 0.0)
        f.acc_std = _f64(ft.rows[r][k_acc_std], 0.0)
        f.gyro_x = _f64(ft.rows[r][k_gyro_x], 0.0)
        f.gyro_y = _f64(ft.rows[r][k_gyro_y], 0.0)
        f.gyro_z = _f64(ft.rows[r][k_gyro_z], 0.0)
        for i in range(len(tour.session.streams)):
            f.stamps.append(StreamStamp(
                _int(ft.rows[r][k_stream[5 * i]], -1), _f64(ft.rows[r][k_stream[5 * i + 1]], -1.0),
                _f64(ft.rows[r][k_stream[5 * i + 2]], -1.0), _f64(ft.rows[r][k_stream[5 * i + 3]], -1.0),
                _f64(ft.rows[r][k_stream[5 * i + 4]], -1.0),
            ))
        tour.frames.append(f^)
    return tour^


struct TourViews(Movable):
    """Poses with the frames they come from, for a `PoseMemory` or a test set."""

    var poses: List[RefPose]
    var frames: List[Int]

    def __init__(out self):
        self.poses = List[RefPose]()
        self.frames = List[Int]()


def tour_views(tour: Tour, stream: Int, role: String, condition: String = "") raises -> TourViews:
    """The settled sweep frames of the placements of one role (and one condition, when given)."""
    var out = TourViews()
    for i in range(len(tour.frames)):
        var p = tour.frames[i].placement
        if p < 0 or p >= len(tour.placements):
            continue
        if tour.frames[i].kind != KIND_SWEEP or not tour.frames[i].settled:
            continue
        if tour.placements[p].role != role:
            continue
        if condition.byte_length() > 0 and tour.placements[p].condition != condition:
            continue
        out.poses.append(tour.camera_pose(i, stream))
        out.frames.append(i)
    return out^


# ═══════════════════════════════════════════════════════════════════════════
# Is the tour usable?
# ═══════════════════════════════════════════════════════════════════════════


struct TourLimits(Copyable, Movable):
    var max_skew_s: Float64
    """Between the streams of one still frame."""
    var neck_tol: Float64
    """Reached angle against the commanded one."""
    var view_tol: Float64
    """A commanded angle against the sweep's."""
    var gravity_tol: Float64
    """The accelerometer's pitch against the neck's tilt."""
    var heading_tol: Float64
    """How far a station's headings may be from evenly spread."""
    var same_xy: Float64
    """Two placements this close, and turned within `same_yaw`, are the same pose."""
    var same_yaw: Float64
    var decode_every: Int
    """Decode one image in this many and compare its size; 0 only checks the files."""

    def __init__(out self, max_skew_s: Float64 = 0.1, neck_tol: Float64 = 0.0175, view_tol: Float64 = 0.001,
                 gravity_tol: Float64 = 0.0175, heading_tol: Float64 = 0.175, same_xy: Float64 = 0.05,
                 same_yaw: Float64 = 0.0873, decode_every: Int = 0):
        self.max_skew_s = max_skew_s
        self.neck_tol = neck_tol
        self.view_tol = view_tol
        self.gravity_tol = gravity_tol
        self.heading_tol = heading_tol
        self.same_xy = same_xy
        self.same_yaw = same_yaw
        self.decode_every = decode_every


struct TourReport(Movable):
    var problems: List[String]
    """Each starts with what it is about: `image:`, `settled:`, `time:`, `skew:`, `neck:`,
    `view:`, `heading:`, `station:`, `held_out:`, `gravity:`, `placement:`, `frame:`."""
    var frames: Int
    var placements: Int
    var images: Int
    var decoded: Int
    var views_expected: Int
    var views_found: Int
    var gravity_checked: Int
    var memory_stations: Int

    def __init__(out self):
        self.problems = List[String]()
        self.frames = 0
        self.placements = 0
        self.images = 0
        self.decoded = 0
        self.views_expected = 0
        self.views_found = 0
        self.gravity_checked = 0
        self.memory_stations = 0

    def ok(self) -> Bool:
        return len(self.problems) == 0

    def count(self, about: String) -> Int:
        """How many problems are about `about` (`image`, `settled`, ...)."""
        var n = 0
        for i in range(len(self.problems)):
            if self.problems[i].startswith(about + ":"):
                n += 1
        return n

    def summary(self, show: Int = 20) -> String:
        var s = String(self.frames) + " frames in " + String(self.placements) + " placements, " + String(self.images)
        s += " images on disk (" + String(self.decoded) + " decoded), " + String(self.views_found) + " of "
        s += String(self.views_expected) + " expected views, " + String(self.memory_stations) + " memory stations, gravity checked on "
        s += String(self.gravity_checked) + " frames: "
        s += String("usable") if self.ok() else String(len(self.problems)) + " problems"
        for i in range(min(show, len(self.problems))):
            s += "\n  " + self.problems[i]
        if len(self.problems) > show:
            s += "\n  ... and " + String(len(self.problems) - show) + " more"
        return s


def _known(value: String, a: String, b: String, c: String, d: String = "") -> Bool:
    return value == a or value == b or value == c or (d.byte_length() > 0 and value == d)


def check_tour(tour: Tour, limits: TourLimits = TourLimits()) raises -> TourReport:
    """What makes this tour unusable, if anything. Reads the files' presence, and their pixels when asked."""
    var rep = TourReport()
    rep.frames = len(tour.frames)
    rep.placements = len(tour.placements)
    var n_streams = len(tour.session.streams)

    for i in range(len(tour.placements)):
        if tour.placements[i].placement != i:
            rep.problems.append("placement: row " + String(i) + " is numbered " + String(tour.placements[i].placement))
        if not _known(tour.placements[i].role, ROLE_MEMORY, ROLE_HELD_OUT, ROLE_NOISE, ROLE_VOID):
            rep.problems.append("placement: " + String(i) + " has the unknown role '" + tour.placements[i].role + "'")
        if not _known(tour.placements[i].condition, "static", "people", "moved"):
            rep.problems.append("placement: " + String(i) + " has the unknown condition '" + tour.placements[i].condition + "'")

    var last_t = -1
    var last_device = List[Float64]()
    for _ in range(n_streams):
        last_device.append(-1.0)
    for i in range(len(tour.frames)):
        var p = tour.frames[i].placement
        # a placement that was given up keeps its frames; they are not held to a still head or a reached view
        var voided = p >= 0 and p < len(tour.placements) and tour.placements[p].role == ROLE_VOID
        var still = (tour.frames[i].kind == KIND_SWEEP or tour.frames[i].kind == KIND_BURST) and not voided
        if tour.frames[i].frame != i:
            rep.problems.append("frame: row " + String(i) + " is numbered " + String(tour.frames[i].frame))
        if not _known(tour.frames[i].kind, KIND_SWEEP, KIND_BURST, KIND_MOVING, KIND_MARK):
            rep.problems.append("frame: " + String(i) + " has the unknown kind '" + tour.frames[i].kind + "'")
        if p >= len(tour.placements) or (p < 0 and still):
            rep.problems.append("frame: " + String(i) + " (" + tour.frames[i].kind + ") names placement " + String(p) + ", which does not exist")
        if tour.frames[i].t_host_ns <= last_t:
            rep.problems.append("time: frame " + String(i) + " is not after frame " + String(i - 1) + " on the host clock")
        last_t = tour.frames[i].t_host_ns
        if still and not tour.frames[i].settled:
            rep.problems.append("settled: frame " + String(i) + " (" + tour.frames[i].kind + ") was taken before the head was still")

        var lo = 0
        var hi = 0
        var stamped = 0
        for s in range(n_streams):
            var path = tour.image_path(i, s)
            if not exists(path) or file_size(path) == 0:
                rep.problems.append("image: frame " + String(i) + " has no file for stream '" + tour.session.streams[s].name + "'")
            else:
                rep.images += 1
                if limits.decode_every > 0 and i % limits.decode_every == 0:
                    var img = load_png_file(path)
                    rep.decoded += 1
                    if img.width != tour.session.streams[s].width or img.height != tour.session.streams[s].height or img.channels != tour.session.streams[s].channels:
                        rep.problems.append(
                            "image: frame " + String(i) + " of stream '" + tour.session.streams[s].name + "' is " + String(img.width) + "x"
                            + String(img.height) + "x" + String(img.channels) + ", not the session's size"
                        )
            var t = tour.frames[i].stamps[s].t_host_ns
            if t >= 0:
                if stamped == 0 or t < lo:
                    lo = t
                if stamped == 0 or t > hi:
                    hi = t
                stamped += 1
            var td = tour.frames[i].stamps[s].t_device
            if td >= 0.0:
                if td < last_device[s]:
                    rep.problems.append("time: frame " + String(i) + ", the device clock of stream '" + tour.session.streams[s].name + "' went back")
                last_device[s] = td
        if still and stamped < n_streams:
            rep.problems.append("time: frame " + String(i) + " has no host time for " + String(n_streams - stamped) + " of its streams")
        if still and Float64(hi - lo) * 1.0e-9 > limits.max_skew_s:
            rep.problems.append("skew: frame " + String(i) + ", its streams are " + String(Float64(hi - lo) * 1.0e-6) + " ms apart")

        if abs(tour.frames[i].pan - tour.session.neck.pan_of(tour.frames[i].pan_steps)) > 1.0e-6 or abs(tour.frames[i].tilt - tour.session.neck.tilt_of(tour.frames[i].tilt_steps)) > 1.0e-6:
            rep.problems.append("neck: frame " + String(i) + ", pan and tilt are not what the session's neck makes of the steps")
        if tour.frames[i].kind == KIND_SWEEP and tour.frames[i].settled and not voided:
            if abs(tour.frames[i].pan - tour.frames[i].pan_cmd) > limits.neck_tol or abs(tour.frames[i].tilt - tour.frames[i].tilt_cmd) > limits.neck_tol:
                rep.problems.append("neck: frame " + String(i) + " settled away from its commanded view")
        if still and tour.frames[i].settled and tour.frames[i].acc_n > 0:
            rep.gravity_checked += 1
            var pitch = atan2(tour.frames[i].acc_x, tour.frames[i].acc_z)
            if abs(pitch - tour.frames[i].tilt) > limits.gravity_tol:
                rep.problems.append(
                    "gravity: frame " + String(i) + ", the accelerometer's pitch is " + String(pitch) + " rad and the neck's tilt "
                    + String(tour.frames[i].tilt)
                )

    # every placement holds the sweep of its role
    for p in range(len(tour.placements)):
        var sw = tour.session.sweep_of(tour.placements[p].role)
        if sw < 0:
            continue
        for a in range(len(tour.session.sweeps[sw].pans)):
            for b in range(len(tour.session.sweeps[sw].tilts)):
                rep.views_expected += 1
                var found = False
                for i in range(len(tour.frames)):
                    if tour.frames[i].placement != p or tour.frames[i].kind != KIND_SWEEP or not tour.frames[i].settled:
                        continue
                    if abs(tour.frames[i].pan_cmd - tour.session.sweeps[sw].pans[a]) <= limits.view_tol and abs(tour.frames[i].tilt_cmd - tour.session.sweeps[sw].tilts[b]) <= limits.view_tol:
                        found = True
                        break
                if found:
                    rep.views_found += 1
                else:
                    rep.problems.append(
                        "view: placement " + String(p) + " (" + tour.placements[p].station + ") has no settled frame at pan "
                        + String(tour.session.sweeps[sw].pans[a]) + ", tilt " + String(tour.session.sweeps[sw].tilts[b])
                    )

    # every memory station is one point, seen at the headings the session asks for, evenly spread
    var done = List[Bool]()
    for _ in range(len(tour.placements)):
        done.append(False)
    for p in range(len(tour.placements)):
        if done[p] or tour.placements[p].role != ROLE_MEMORY:
            continue
        rep.memory_stations += 1
        var headings = List[Float64]()
        for q in range(p, len(tour.placements)):
            if tour.placements[q].role != ROLE_MEMORY or tour.placements[q].station != tour.placements[p].station:
                continue
            done[q] = True
            var dx = tour.placements[q].x - tour.placements[p].x
            var dy = tour.placements[q].y - tour.placements[p].y
            if sqrt(dx * dx + dy * dy) > limits.same_xy:
                rep.problems.append("station: '" + tour.placements[p].station + "' is recorded at two places, placements " + String(p) + " and " + String(q))
            var fresh = True
            for h in range(len(headings)):
                if abs(_wrap(headings[h] - tour.placements[q].base_yaw)) <= limits.same_yaw:
                    fresh = False
            if fresh:
                headings.append(_wrap(tour.placements[q].base_yaw))
        var want = tour.session.headings_per_station
        if len(headings) < want:
            rep.problems.append("heading: station '" + tour.placements[p].station + "' has " + String(len(headings)) + " heading(s), the session asks for " + String(want))
        elif want >= 2:
            # sorted, each gap to the next one is a full turn over their number
            for a in range(len(headings)):
                for b in range(a + 1, len(headings)):
                    if headings[b] < headings[a]:
                        var tmp = headings[a]
                        headings[a] = headings[b]
                        headings[b] = tmp
            var even = 2.0 * pi / Float64(len(headings))
            for a in range(len(headings)):
                var next = headings[(a + 1) % len(headings)]
                var gap = next - headings[a]
                if a == len(headings) - 1:
                    gap += 2.0 * pi
                if abs(gap - even) > limits.heading_tol:
                    rep.problems.append("heading: station '" + tour.placements[p].station + "' has headings " + String(gap) + " rad apart, not evenly spread")
                    break

    # a test view taken from a memory pose tests nothing
    for h in range(len(tour.placements)):
        if tour.placements[h].role != ROLE_HELD_OUT:
            continue
        for m in range(len(tour.placements)):
            if tour.placements[m].role != ROLE_MEMORY:
                continue
            var dx = tour.placements[h].x - tour.placements[m].x
            var dy = tour.placements[h].y - tour.placements[m].y
            if sqrt(dx * dx + dy * dy) <= limits.same_xy and abs(_wrap(tour.placements[h].base_yaw - tour.placements[m].base_yaw)) <= limits.same_yaw:
                rep.problems.append("held_out: placement " + String(h) + " stands where memory placement " + String(m) + " does")
                break
    return rep^
