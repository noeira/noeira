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

    session.json     once: streams with their intrinsics, the neck, the sweeps expected, the transforms
                     between the head's sensors, settings
    placements.csv   one row per placement
    frames.csv       one row per saved frame, with one group of columns per stream
    neck.csv         every servo reading taken, not only the frames'
    imu.csv          every inertial sample, when the head has a sensor
    <stream>/000123.png   pixels as delivered: no resize, no undistortion. 8-bit, or for a depth stream
                          16-bit grey in the sensor's own unit (`depth_unit_mm` millimetres), 0 = no reading

Plain files, so that tools in any language read a tour without this module. The
tables are comma separated with a header row and no quoting: a text field may
not hold a comma or a line break, and the writer refuses one. Angles are in
radians, lengths in metres, host times in nanoseconds of the clock named in
`session.json`, a device's own times in seconds of its clock, exposures in
seconds. An absent number is an empty field.

FORMAT 2 (2026-12-09) added depth: a stream of kind `depth` (as the sensor
measured it, in its own image) or `depth_registered` (resampled into another
stream's image; `registration` says by what), their `depth_unit_mm`, the
session's `transforms`, and in `frames.csv` the column `laser` and one
`<stream>_valid` per stream. A format 1 tour is still read: it has none of
these, and a tour is continued in the format it was started in.

PITCH AND ROLL COME FROM GRAVITY when the session holds the accelerometer's offset
(`accelerometer`: `offset` in m/s2 in the head's frame, and its `source`): the stand
is then not taken as level, and play between the tilt servo and the camera is
seen (`tour_pose`). The rows keep the accelerometer as it was read, so an offset
measured better later corrects a tour already recorded. Without the field, or
on a head with no accelerometer, a pose is the servos' over a level stand.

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
stand is still in the room.
"""

from std.math import asin, atan2, cos, pi, sin, sqrt
from std.os import makedirs
from std.os.path import exists

from noeira.io.fileio import file_size, write_text_atomic
from noeira.io.json import JsonDoc, JsonWriter, load_json
from noeira.io.png import PngGrey16, PngImage, load_png_file, load_png_grey16_file, save_png, save_png_grey16
from .pose_memory import RefPose

comptime TOUR_FORMAT = 2
"""What a new tour is written in. Format 1 (no depth) is still read and continued."""
comptime STREAM_DEPTH = "depth"
"""Depth as the sensor measured it, in its own image."""
comptime STREAM_DEPTH_REGISTERED = "depth_registered"
"""Depth resampled into another stream's image: its intrinsics are that stream's."""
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


def is_depth_kind(kind: String) -> Bool:
    return kind == STREAM_DEPTH or kind == STREAM_DEPTH_REGISTERED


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
    var depth_unit_mm: Float64
    """Millimetres per stored unit of a depth stream; 0 for any other."""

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
        self.depth_unit_mm = 0.0

    def is_depth(self) -> Bool:
        return is_depth_kind(self.kind)


struct TourTransform(Copyable, Movable):
    """From one of the head's sensors to another: `p_to = R p_from + t`.

    `from_frame` and `to_frame` are stream names, or `imu`. A camera's frame is its optical one (x to the
    right of the image, y down, z along the view). `rot` is R row by row, `trans` is t in metres."""

    var from_frame: String
    var to_frame: String
    var rot: List[Float64]
    var trans: List[Float64]
    var source: String
    """Who says so: the camera's own values, a calibration and its file."""

    def __init__(out self, from_frame: String, to_frame: String, var rot: List[Float64], var trans: List[Float64], source: String = ""):
        self.from_frame = from_frame.copy()
        self.to_frame = to_frame.copy()
        self.rot = rot^
        self.trans = trans^
        self.source = source.copy()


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
    var transforms: List[TourTransform]
    """Between the head's sensors (depth to colour, the IMU to a camera). Format 2."""
    var registration: String
    """What resampled the `depth_registered` streams, and into which stream's image. Format 2."""
    var acc_offset: List[Float64]
    """What the accelerometer reads beyond gravity, at rest: m/s2 in the head's frame. Empty when it is not
    known: poses are then the servos' over a level stand. Format 2."""
    var acc_offset_source: String
    """How and when the offset was measured, on which camera."""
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
        self.transforms = List[TourTransform]()
        self.registration = String("")
        self.acc_offset = List[Float64]()
        self.acc_offset_source = String("")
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

    def stream_of(self, name: String) -> Int:
        for i in range(len(self.streams)):
            if self.streams[i].name == name:
                return i
        return -1

    def transform_of(self, from_frame: String, to_frame: String) -> Int:
        for i in range(len(self.transforms)):
            if self.transforms[i].from_frame == from_frame and self.transforms[i].to_frame == to_frame:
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


struct StreamStamp(Copyable, ImplicitlyCopyable, Movable):
    """What one stream says of one frame. A negative value is absent. `t_device` and `t_sensor` are in seconds
    of the device's clock, `exposure` in seconds."""

    var t_host_ns: Int
    var t_device: Float64
    var t_sensor: Float64
    var exposure: Float64
    var gain: Float64
    var valid: Float64
    """For a depth stream, the share of its pixels that hold a reading (0..1). Format 2."""

    def __init__(out self, t_host_ns: Int, t_device: Float64, t_sensor: Float64, exposure: Float64, gain: Float64,
                 valid: Float64 = -1.0):
        self.t_host_ns = t_host_ns
        self.t_device = t_device
        self.t_sensor = t_sensor
        self.exposure = exposure
        self.gain = gain
        self.valid = valid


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
    var laser: Float64
    """The projector's power level while the frame was taken, 0 when it was off; negative when the head has
    none or does not say. Format 2."""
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
        self.laser = -1.0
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


def _servo_rot(yaw: Float64, tilt: Float64) -> List[Float64]:
    """The head's axes over a level stand, row by row: a turn about the vertical, then the tilt."""
    var cy = cos(yaw)
    var sy = sin(yaw)
    var c = cos(tilt)
    var s = sin(tilt)
    return [cy * c, -sy, -cy * s, sy * c, cy, -sy * s, s, 0.0, c]


def _turn(r: List[Float64], x: Float64, y: Float64, z: Float64) -> List[Float64]:
    return [r[0] * x + r[1] * y + r[2] * z, r[3] * x + r[4] * y + r[5] * z, r[6] * x + r[7] * y + r[8] * z]


struct TourPose(Copyable, Movable):
    """Where a stream's camera is, and how it is turned: the whole rotation, roll included."""

    var x: Float64
    var y: Float64
    var z: Float64
    var rot: List[Float64]
    """Row by row, from the head's axes (x along the view, y left, z up) to the room's."""

    def __init__(out self, x: Float64, y: Float64, z: Float64, var rot: List[Float64]):
        self.x = x
        self.y = y
        self.z = z
        self.rot = rot^

    def roll(self) -> Float64:
        """About the view, positive with the head's left side up."""
        return atan2(self.rot[7], self.rot[8])

    def view(self) -> RefPose:
        """As a `PoseMemory` holds it: without the roll."""
        return RefPose(
            self.x, self.y, self.z, atan2(self.rot[3], self.rot[0]), asin(max(-1.0, min(1.0, self.rot[6])))
        )


def tour_pose(place: TourPlacement, neck: NeckChain, stream: TourStream, pan: Float64, tilt: Float64,
              up: List[Float64] = List[Float64]()) raises -> TourPose:
    """Where a stream's camera is: placement, then pan, then tilt, then the mount, then what gravity corrects.

    `up` is the accelerometer's reading at rest less its offset, in the head's frame, of any length; empty, the
    stand is taken as level. With it, the pose the servos give is turned by the SMALLEST rotation that sets
    `up` upright. That rotation has a horizontal axis. So has the lean of a stand, and a pitch of the head that
    the tilt servo does not see: either one is undone exactly, its effect on the heading included, and nothing
    has to say which it was. The position turns with it about the stand's reference point, which is right for a
    lean; for a pitch of the head alone it moves the camera by the neck's height times that angle, under 2 mm a
    degree. The heading itself stays the placement's and the pan servo's: gravity says nothing of it.

    The rotation is the head's, which are the axes of the camera that the accelerometer was turned into."""
    var r = _servo_rot(place.base_yaw + pan, tilt)
    # the mount turned about the tilt axis (looking up lifts what is ahead), set on that axis, then the heading
    var m = _turn(r, stream.mount_x, stream.mount_y, stream.mount_z)
    var ox = cos(place.base_yaw + pan) * neck.tilt_x + m[0]
    var oy = sin(place.base_yaw + pan) * neck.tilt_x + m[1]
    var oz = neck.tilt_z + m[2]
    if len(up) == 0:
        return TourPose(place.x + ox, place.y + oy, place.base_height + oz, r^)
    var n = sqrt(up[0] * up[0] + up[1] * up[1] + up[2] * up[2])
    if not n > 0.0:
        raise Error("tour_log: a pose asked from an accelerometer that reads nothing")
    var g = _turn(r, up[0] / n, up[1] / n, up[2] / n)  # gravity's up, where the servos would have it in the room
    if g[2] < 0.5:
        raise Error("tour_log: gravity and the neck disagree by more than 60 degrees: the accelerometer's axes are not the head's")
    # I + [v] + [v]^2 / (1 + g_z) with v = g x z = (g_y, -g_x, 0): g goes to the vertical
    var k = 1.0 / (1.0 + g[2])
    var fix: List[Float64] = [
        1.0 - k * g[0] * g[0], -k * g[0] * g[1], -g[0],
        -k * g[0] * g[1], 1.0 - k * g[1] * g[1], -g[1],
        g[0], g[1], g[2],
    ]
    var out = List[Float64](length=9, fill=0.0)
    for c in range(3):
        var col = _turn(fix, r[c], r[3 + c], r[6 + c])
        for i in range(3):
            out[3 * i + c] = col[i]
    var o = _turn(fix, ox, oy, oz)
    return TourPose(place.x + o[0], place.y + o[1], place.base_height + o[2], out^)


def tour_camera_pose(place: TourPlacement, neck: NeckChain, stream: TourStream, pan: Float64, tilt: Float64) raises -> RefPose:
    """What the servos alone say, for a level stand. `Tour.camera_pose` is a frame's."""
    return tour_pose(place, neck, stream, pan, tilt).view()


# ═══════════════════════════════════════════════════════════════════════════
# Text
# ═══════════════════════════════════════════════════════════════════════════


def _pad6(n: Int) -> String:
    var s = String(n)
    while s.byte_length() < 6:
        s = "0" + s.copy()
    return s


def _clean(field: String, what: String) raises -> String:
    if field.find(",").or_else(-1) >= 0 or "\n" in field or "\r" in field:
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
    if session.format >= 2:
        h += ",laser"
    for i in range(len(session.streams)):
        var n = session.streams[i].name.copy()
        h += "," + n + "_t_host_ns," + n + "_t_device," + n + "_t_sensor," + n + "_exposure," + n + "_gain"
        if session.format >= 2:
            h += "," + n + "_valid"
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
        if s.format >= 2:
            w.member("depth_unit_mm", s.streams[i].depth_unit_mm)
        w.end_object()
    w.end_array()
    if s.format >= 2:
        w.key("transforms")
        w.begin_array()
        for i in range(len(s.transforms)):
            w.begin_object()
            w.member("from", s.transforms[i].from_frame)
            w.member("to", s.transforms[i].to_frame)
            w.key("rotation")
            w.begin_array()
            for j in range(len(s.transforms[i].rot)):
                w.number(s.transforms[i].rot[j])
            w.end_array()
            w.key("translation")
            w.begin_array()
            for j in range(len(s.transforms[i].trans)):
                w.number(s.transforms[i].trans[j])
            w.end_array()
            w.member("source", s.transforms[i].source)
            w.end_object()
        w.end_array()
        w.member("registration", s.registration)
        if len(s.acc_offset) > 0:
            w.key("accelerometer")
            w.begin_object()
            w.key("offset")
            w.begin_array()
            for i in range(len(s.acc_offset)):
                w.number(s.acc_offset[i])
            w.end_array()
            w.member("source", s.acc_offset_source)
            w.end_object()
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
    if s.format != 1 and s.format != TOUR_FORMAT:
        raise Error("tour_log: format " + String(s.format) + ", this reader knows 1 and " + String(TOUR_FORMAT))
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
        if s.format >= 2:
            st.depth_unit_mm = doc.number(_need(doc, n, "depth_unit_mm"))
        s.streams.append(st^)
    if s.format >= 2:
        var transforms = _need(doc, root, "transforms")
        for i in range(doc.size(transforms)):
            var n = doc.at(transforms, i)
            var rot = List[Float64]()
            var trans = List[Float64]()
            var rn = _need(doc, n, "rotation")
            for j in range(doc.size(rn)):
                rot.append(doc.number(doc.at(rn, j)))
            var tn = _need(doc, n, "translation")
            for j in range(doc.size(tn)):
                trans.append(doc.number(doc.at(tn, j)))
            s.transforms.append(TourTransform(
                doc.string(_need(doc, n, "from")), doc.string(_need(doc, n, "to")), rot^, trans^,
                doc.string(_need(doc, n, "source")),
            ))
        s.registration = doc.string(_need(doc, root, "registration"))
        var acc = doc.field(root, "accelerometer")
        if acc >= 0:
            var offset = _need(doc, acc, "offset")
            if doc.size(offset) != 3:
                raise Error("tour_log: the accelerometer's offset has " + String(doc.size(offset)) + " numbers, not x y z")
            for i in range(3):
                s.acc_offset.append(doc.number(doc.at(offset, i)))
            s.acc_offset_source = doc.string(_need(doc, acc, "source"))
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
        if s.streams[i].is_depth():
            if s.format < 2:
                raise Error("tour_log: stream '" + s.streams[i].name + "' is depth, which format 1 does not hold")
            if s.streams[i].channels != 1 or not s.streams[i].depth_unit_mm > 0.0:
                raise Error(
                    "tour_log: depth stream '" + s.streams[i].name + "' needs one channel and its depth_unit_mm"
                )
        elif s.streams[i].depth_unit_mm != 0.0:
            raise Error("tour_log: stream '" + s.streams[i].name + "' is not depth and has a depth_unit_mm")
    for i in range(len(s.transforms)):
        if len(s.transforms[i].rot) != 9 or len(s.transforms[i].trans) != 3:
            raise Error(
                "tour_log: the transform from '" + s.transforms[i].from_frame + "' to '" + s.transforms[i].to_frame
                + "' needs 9 rotation and 3 translation numbers"
            )
    if len(s.acc_offset) > 0:
        if len(s.acc_offset) != 3:
            raise Error("tour_log: the accelerometer's offset needs 3 numbers")
        if s.format < 2:
            raise Error("tour_log: format 1 does not hold an accelerometer's offset")
        for i in range(3):
            if not abs(s.acc_offset[i]) < 1.0:
                raise Error("tour_log: an accelerometer's offset of " + String(s.acc_offset[i]) + " m/s2 is a tenth of gravity or more")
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
        if self.session.streams[stream].is_depth():
            raise Error("tour_log: stream '" + self.session.streams[stream].name + "' is depth: save_depth writes it")
        var w = self.session.streams[stream].width
        var h = self.session.streams[stream].height
        var c = self.session.streams[stream].channels
        if len(pixels) != w * h * c:
            raise Error(
                "tour_log: " + String(len(pixels)) + " bytes for stream '" + self.session.streams[stream].name
                + "', which is " + String(w) + "x" + String(h) + "x" + String(c)
            )
        save_png(stream_image_path(self.dir, self.session.streams[stream].name, frame), pixels, w, h, c, self.png_level)

    def save_depth(self, frame: Int, stream: Int, values: List[UInt16]) raises:
        """A depth stream's picture for frame `frame` (`next_frame`): row by row, in the stream's own unit, 0
        where the sensor has no reading."""
        if frame != self.next_frame:
            raise Error("tour_log: image for frame " + String(frame) + " while the next frame is " + String(self.next_frame))
        if stream < 0 or stream >= len(self.session.streams):
            raise Error("tour_log: no stream " + String(stream))
        if not self.session.streams[stream].is_depth():
            raise Error("tour_log: stream '" + self.session.streams[stream].name + "' is not depth: save_image writes it")
        var w = self.session.streams[stream].width
        var h = self.session.streams[stream].height
        if len(values) != w * h:
            raise Error(
                "tour_log: " + String(len(values)) + " values for depth stream '" + self.session.streams[stream].name
                + "', which is " + String(w) + "x" + String(h)
            )
        save_png_grey16(stream_image_path(self.dir, self.session.streams[stream].name, frame), values, w, h, self.png_level)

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
        if self.session.format >= 2:
            line += "," + _opt(f.laser)
        for i in range(len(f.stamps)):
            line += "," + _opt_int(f.stamps[i].t_host_ns) + "," + _opt(f.stamps[i].t_device) + "," + _opt(f.stamps[i].t_sensor)
            line += "," + _opt(f.stamps[i].exposure) + "," + _opt(f.stamps[i].gain)
            if self.session.format >= 2:
                line += "," + _opt(f.stamps[i].valid)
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
    f^.close()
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
    f^.close()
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
        """An 8-bit stream's picture. A depth stream is read with `load_depth`."""
        if self.session.streams[stream].is_depth():
            raise Error("tour_log: stream '" + self.session.streams[stream].name + "' is depth: load_depth reads it")
        return load_png_file(self.image_path(frame, stream))

    def load_depth(self, frame: Int, stream: Int) raises -> PngGrey16:
        """A depth stream's picture, in the stream's own unit (`depth_unit_mm`), 0 where there is no reading."""
        if not self.session.streams[stream].is_depth():
            raise Error("tour_log: stream '" + self.session.streams[stream].name + "' is not depth")
        return load_png_grey16_file(self.image_path(frame, stream))

    def up(self, frame: Int) -> List[Float64]:
        """The frame's accelerometer less the session's offset: gravity's up in the head's frame, in m/s2. Empty
        when the head has no accelerometer or its offset is not known."""
        var b = self.session.acc_offset.copy()
        if len(b) != 3 or self.frames[frame].acc_n <= 0:
            return List[Float64]()
        return [self.frames[frame].acc_x - b[0], self.frames[frame].acc_y - b[1], self.frames[frame].acc_z - b[2]]

    def pose(self, frame: Int, stream: Int) raises -> TourPose:
        """The stream's camera at a frame: position and heading from the placement and the neck as read, pitch and
        roll from gravity where `up` has it (`tour_pose`)."""
        var p = self.frames[frame].placement
        if p < 0 or p >= len(self.placements):
            raise Error("tour_log: frame " + String(frame) + " has no placement, so no computed pose")
        return tour_pose(
            self.placements[p], self.session.neck, self.session.streams[stream], self.frames[frame].pan,
            self.frames[frame].tilt, self.up(frame),
        )

    def camera_pose(self, frame: Int, stream: Int) raises -> RefPose:
        """`pose` as a `PoseMemory` holds it."""
        return self.pose(frame, stream).view()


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
    var format2 = tour.session.format >= 2
    var k_laser = ft.col("laser") if format2 else -1
    var k_stream = List[Int]()
    for i in range(len(tour.session.streams)):
        var n = tour.session.streams[i].name.copy()
        k_stream.append(ft.col(n + "_t_host_ns"))
        k_stream.append(ft.col(n + "_t_device"))
        k_stream.append(ft.col(n + "_t_sensor"))
        k_stream.append(ft.col(n + "_exposure"))
        k_stream.append(ft.col(n + "_gain"))
        k_stream.append(ft.col(n + "_valid") if format2 else -1)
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
        if format2:
            f.laser = _f64(ft.rows[r][k_laser], -1.0)
        for i in range(len(tour.session.streams)):
            f.stamps.append(StreamStamp(
                _int(ft.rows[r][k_stream[6 * i]], -1), _f64(ft.rows[r][k_stream[6 * i + 1]], -1.0),
                _f64(ft.rows[r][k_stream[6 * i + 2]], -1.0), _f64(ft.rows[r][k_stream[6 * i + 3]], -1.0),
                _f64(ft.rows[r][k_stream[6 * i + 4]], -1.0),
                _f64(ft.rows[r][k_stream[6 * i + 5]], -1.0) if format2 else -1.0,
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
    """The accelerometer's pitch against the neck's tilt, when its offset is not known and poses are the servos'."""
    var heading_tol: Float64
    """How far a station's headings may be from evenly spread."""
    var same_xy: Float64
    """Two placements this close, and turned within `same_yaw`, are the same pose."""
    var same_yaw: Float64
    var decode_every: Int
    """Decode one image in this many and compare its size; 0 only checks the files."""
    var max_device_skew_s: Float64
    """Between the streams of one still frame that come from ONE device, on that device's clock: half a frame
    period at 30 frames a second."""
    var min_depth_valid: Float64
    """The least share of a depth picture that must hold a reading, on a still frame."""
    var lean_tol: Float64
    """Where poses come from gravity: a frame's lean against its placement's. Wide enough for the play of a neck."""
    var max_lean: Float64
    """A placement's own lean: beyond it, the stand or the accelerometer's axes are not what is thought."""
    var strength_tol: Float64
    """The accelerometer less its offset against 9.81 m/s2. Gravity itself is 9.78 to 9.83 over the Earth."""
    var max_shake: Float64
    """Standard deviation of a still frame's accelerometer samples, m/s2. Around 0.25 the mean was off by 0.4
    degrees (a knock on the stand, 2026-12-17); a quiet frame has 0.01 to 0.05."""

    def __init__(out self, max_skew_s: Float64 = 0.1, neck_tol: Float64 = 0.0175, view_tol: Float64 = 0.001,
                 gravity_tol: Float64 = 0.0175, heading_tol: Float64 = 0.175, same_xy: Float64 = 0.05,
                 same_yaw: Float64 = 0.0873, decode_every: Int = 0, max_device_skew_s: Float64 = 0.0167,
                 min_depth_valid: Float64 = 0.5, lean_tol: Float64 = 0.035, max_lean: Float64 = 0.175,
                 strength_tol: Float64 = 0.06, max_shake: Float64 = 0.2):
        self.max_skew_s = max_skew_s
        self.neck_tol = neck_tol
        self.view_tol = view_tol
        self.gravity_tol = gravity_tol
        self.heading_tol = heading_tol
        self.same_xy = same_xy
        self.same_yaw = same_yaw
        self.decode_every = decode_every
        self.max_device_skew_s = max_device_skew_s
        self.min_depth_valid = min_depth_valid
        self.lean_tol = lean_tol
        self.max_lean = max_lean
        self.strength_tol = strength_tol
        self.max_shake = max_shake


@fieldwise_init
struct TourLean(Copyable, ImplicitlyCopyable, Movable):
    """What gravity finds under a placement, in the stand's axes: the stand's own lean together with the head's
    seat on the tilt servo, which one placement cannot tell apart."""

    var placement: Int
    var nose_up: Float64
    """Radians, positive when the stand leans backwards."""
    var left_up: Float64
    """Radians, positive when its left side is the higher."""
    var spread: Float64
    """The largest difference of one of its frames from the two above."""


def _median(v: List[Float64]) -> Float64:
    var s = v.copy()
    for i in range(1, len(s)):
        var j = i
        while j > 0 and s[j] < s[j - 1]:
            var t = s[j]
            s[j] = s[j - 1]
            s[j - 1] = t
            j -= 1
    var n = len(s)
    return s[n // 2] if n % 2 == 1 else 0.5 * (s[n // 2 - 1] + s[n // 2])


struct TourReport(Movable):
    var problems: List[String]
    """Each starts with what it is about: `image:`, `settled:`, `time:`, `skew:`, `neck:`,
    `view:`, `heading:`, `station:`, `held_out:`, `gravity:`, `depth:`, `placement:`, `frame:`."""
    var frames: Int
    var placements: Int
    var images: Int
    var decoded: Int
    var views_expected: Int
    var views_found: Int
    var gravity_checked: Int
    var memory_stations: Int
    var depth_checked: Int
    """Depth pictures of still frames held to `min_depth_valid`."""
    var leans: List[TourLean]
    """One per placement whose poses come from gravity."""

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
        self.depth_checked = 0
        self.leans = List[TourLean]()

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
        s += String(self.gravity_checked) + " frames, depth on " + String(self.depth_checked) + " pictures: "
        s += String("usable") if self.ok() else String(len(self.problems)) + " problems"
        for i in range(len(self.leans)):
            var l = self.leans[i]
            s += "\n  placement " + String(l.placement) + " leans " + _deg2(l.nose_up) + " deg nose up, " + _deg2(l.left_up)
            s += " left side up; its frames within " + _deg2(l.spread) + " deg (poses corrected from gravity)"
        for i in range(min(show, len(self.problems))):
            s += "\n  " + self.problems[i]
        if len(self.problems) > show:
            s += "\n  ... and " + String(len(self.problems) - show) + " more"
        return s


def _deg2(a: Float64) -> String:
    """In degrees, to a hundredth."""
    return String(Float64(_round(a * 18000.0 / pi)) / 100.0)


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
    var first_laser = -1.0  # of the tour's first still frame that says
    var first_laser_frame = -1
    var by_gravity = len(tour.session.acc_offset) == 3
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
                if limits.decode_every > 0 and i % limits.decode_every == 0 and tour.session.streams[s].is_depth():
                    var dimg = load_png_grey16_file(path)
                    rep.decoded += 1
                    if dimg.width != tour.session.streams[s].width or dimg.height != tour.session.streams[s].height:
                        rep.problems.append(
                            "image: frame " + String(i) + " of stream '" + tour.session.streams[s].name + "' is " + String(dimg.width) + "x"
                            + String(dimg.height) + ", not the session's size"
                        )
                    elif tour.frames[i].stamps[s].valid >= 0.0:
                        var read = 0
                        for k in range(len(dimg.pixels)):
                            if dimg.pixels[k] != 0:
                                read += 1
                        if abs(Float64(read) / Float64(len(dimg.pixels)) - tour.frames[i].stamps[s].valid) > 1.0e-4:
                            rep.problems.append(
                                "depth: frame " + String(i) + ", the picture of stream '" + tour.session.streams[s].name + "' holds a reading on "
                                + String(Float64(read) / Float64(len(dimg.pixels))) + " of its pixels, its row says " + String(tour.frames[i].stamps[s].valid)
                            )
                elif limits.decode_every > 0 and i % limits.decode_every == 0:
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
                # streams of one device share its clock: on a still frame they are one instant
                for s2 in range(s):
                    var td2 = tour.frames[i].stamps[s2].t_device
                    if still and td2 >= 0.0 and tour.session.streams[s].device.byte_length() > 0 and tour.session.streams[s2].device == tour.session.streams[s].device and abs(td - td2) > limits.max_device_skew_s:
                        rep.problems.append(
                            "skew: frame " + String(i) + ", streams '" + tour.session.streams[s2].name + "' and '" + tour.session.streams[s].name
                            + "' of one device are " + String(abs(td - td2) * 1.0e3) + " ms apart on its clock"
                        )
            if still and tour.session.streams[s].is_depth():
                var valid = tour.frames[i].stamps[s].valid
                if valid < 0.0:
                    rep.problems.append("depth: frame " + String(i) + " does not say how much of stream '" + tour.session.streams[s].name + "' holds a reading")
                else:
                    rep.depth_checked += 1
                    if valid < limits.min_depth_valid:
                        rep.problems.append(
                            "depth: frame " + String(i) + ", stream '" + tour.session.streams[s].name + "' holds a reading on only " + String(valid * 100.0)
                            + " % of its pixels"
                        )
        if still and stamped < n_streams:
            rep.problems.append("time: frame " + String(i) + " has no host time for " + String(n_streams - stamped) + " of its streams")
        if still and Float64(hi - lo) * 1.0e-9 > limits.max_skew_s:
            rep.problems.append("skew: frame " + String(i) + ", its streams are " + String(Float64(hi - lo) * 1.0e-6) + " ms apart")
        # one state of the projector for a tour, as one exposure: depth with it and without it are two sensors
        if still and tour.frames[i].laser >= 0.0:
            if first_laser_frame < 0:
                first_laser = tour.frames[i].laser
                first_laser_frame = i
            elif tour.frames[i].laser != first_laser:
                rep.problems.append(
                    "depth: frame " + String(i) + " was taken with the projector at " + String(tour.frames[i].laser) + ", frame "
                    + String(first_laser_frame) + " at " + String(first_laser)
                )

        if abs(tour.frames[i].pan - tour.session.neck.pan_of(tour.frames[i].pan_steps)) > 1.0e-6 or abs(tour.frames[i].tilt - tour.session.neck.tilt_of(tour.frames[i].tilt_steps)) > 1.0e-6:
            rep.problems.append("neck: frame " + String(i) + ", pan and tilt are not what the session's neck makes of the steps")
        if tour.frames[i].kind == KIND_SWEEP and tour.frames[i].settled and not voided:
            if abs(tour.frames[i].pan - tour.frames[i].pan_cmd) > limits.neck_tol or abs(tour.frames[i].tilt - tour.frames[i].tilt_cmd) > limits.neck_tol:
                rep.problems.append("neck: frame " + String(i) + " settled away from its commanded view")
        if still and tour.frames[i].settled and tour.frames[i].acc_n > 0:
            rep.gravity_checked += 1
            if not by_gravity:
                var pitch = atan2(tour.frames[i].acc_x, tour.frames[i].acc_z)
                if abs(pitch - tour.frames[i].tilt) > limits.gravity_tol:
                    rep.problems.append(
                        "gravity: frame " + String(i) + ", the accelerometer's pitch is " + String(pitch) + " rad and the neck's tilt "
                        + String(tour.frames[i].tilt)
                    )
            else:
                var up = tour.up(i)
                var g = sqrt(up[0] * up[0] + up[1] * up[1] + up[2] * up[2])
                if abs(g - 9.81) > limits.strength_tol:
                    rep.problems.append(
                        "gravity: frame " + String(i) + ", the accelerometer less its offset reads " + String(g)
                        + " m/s2: the offset is not this sensor's, or no longer"
                    )
                if tour.frames[i].acc_std > limits.max_shake:
                    rep.problems.append(
                        "gravity: frame " + String(i) + " was shaken (the accelerometer's samples spread by " + String(tour.frames[i].acc_std)
                        + " m/s2): its pitch and roll are not to be trusted"
                    )
        elif still and tour.frames[i].settled and by_gravity:
            rep.problems.append(
                "gravity: frame " + String(i) + " has no accelerometer sample: its pose would be the servos' over a level stand, unlike the others'"
            )

    # the stand does not move under a placement: every one of its frames must find the same lean
    if by_gravity:
        for p in range(len(tour.placements)):
            if tour.placements[p].role == ROLE_VOID:
                continue
            var at = List[Int]()
            var nose = List[Float64]()
            var left = List[Float64]()
            for i in range(len(tour.frames)):
                var kept = tour.frames[i].kind == KIND_SWEEP or tour.frames[i].kind == KIND_BURST
                if tour.frames[i].placement != p or not kept or not tour.frames[i].settled or tour.frames[i].acc_n <= 0:
                    continue
                var up = tour.up(i)
                var w = _turn(_servo_rot(tour.frames[i].pan, tour.frames[i].tilt), up[0], up[1], up[2])
                at.append(i)
                nose.append(atan2(w[0], w[2]))
                left.append(atan2(w[1], w[2]))
            if len(at) == 0:
                continue
            var lean = TourLean(p, _median(nose), _median(left), 0.0)
            if sqrt(lean.nose_up * lean.nose_up + lean.left_up * lean.left_up) > limits.max_lean:
                rep.problems.append(
                    "gravity: placement " + String(p) + " leans " + _deg2(lean.nose_up) + " deg nose up and " + _deg2(lean.left_up)
                    + " left side up: the stand, or the accelerometer's axes"
                )
            for j in range(len(at)):
                var dn = nose[j] - lean.nose_up
                var dl = left[j] - lean.left_up
                var off = sqrt(dn * dn + dl * dl)
                lean.spread = max(lean.spread, off)
                if off > limits.lean_tol:
                    rep.problems.append(
                        "gravity: frame " + String(at[j]) + " is " + _deg2(off) + " deg from the lean of its placement: the stand moved, or the head on its servo"
                    )
            rep.leans.append(lean)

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
