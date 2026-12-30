"""Orbbec depth cameras (Gemini 330 series) through Orbbec's SDK.

    pixi run build-orbbec       # once, on a machine that has the SDK: builds the shim this binds to
    from noeira.vision.orbbec import OrbbecCamera, orbbec_shim_available

    var cam = OrbbecCamera.open()                        # the first camera, or open("CPCA...") by serial number
    var lens = cam.lens(OB_COLOR, 1280, 800)             # the camera's own values
    cam.start(color=OrbbecMode(1280, 800, 30, OB_FMT_YUYV), depth=OrbbecMode(1280, 800, 30, OB_FMT_Y16), imu_hz=200)
    if cam.wait(1000):
        var info = cam.frame(OB_DEPTH)                   # size, the frame's three times, millimetres per unit
        var n = cam.copy(OB_COLOR, bytes)                # the bytes as delivered (YUYV here)
    cam.close()

Every call goes through `orbbec_shim.cpp`, a flat C API over libOrbbecSDK. What matters at the call site:

- **The shim must be built, and the SDK installed.** Neither is in the pixi environment; the shim is not
  tracked. A missing shim is an abort at the first call: ask `orbbec_shim_available()` first.
- **Close it.** There is no destructor: an open camera keeps its streams running.
- **The SDK and `/dev/video*` exclude each other.** While a process holds the camera here, the kernel's video
  nodes of the same camera deliver nothing (seen on the Orin, SDK 2.10.6).
- **Colour arrives as the camera sends it** (YUYV or JPEG bytes), not as BGR: `noeira.vision.yuyv` converts.
- **Depth is 16-bit, little-endian,** `depth_scale_mm` millimetres per unit, in the LEFT INFRARED camera's
  image. `OB_DEPTH_ALIGNED` is the same depth resampled by the SDK into the colour picture AS DELIVERED: the
  colour lens's distortion is put in (the SDK's default leaves it out), so a depth pixel is the colour pixel
  at the same place.
- **No SDK number is written here.** Streams, formats, properties and metadata fields are this module's own
  codes, mapped to the SDK's enums by name inside the shim.
- A frame has three times: the device's clock, the host's clock when the frame arrived, and (after
  `global_time(True)`, where the camera supports it) the device's clock mapped to the host's. What instant of
  the exposure the device's time marks is not established here.
"""

from std.os import abort, getenv
from std.sys import CompilationTarget
from std.pathlib import Path
from std.ffi import _Global, OwnedDLHandle, _get_dylib_function, c_char

comptime Ptr = Pointer


def untracked[T: AnyType, o: Origin](p: Pointer[T, o]) -> Pointer[T, MutUntrackedOrigin]:
    """Re-key a pointer's origin for an FFI call (as in `vision/opencv`)."""
    return rebind[Pointer[T, MutUntrackedOrigin]](p)


# Status codes: mirror `orbbec_shim.cpp`.
comptime OB_OK: Int32 = 0
comptime OB_ERR_CAPACITY: Int32 = -5
comptime OB_ERR_NO_FRAME: Int32 = -6
comptime OB_ERR_NO_DEVICE: Int32 = -7
comptime OB_ERR_ABSENT: Int32 = -8

# Streams.
comptime OB_COLOR = 0
comptime OB_DEPTH = 1
comptime OB_IR_LEFT = 2
comptime OB_IR_RIGHT = 3
comptime OB_ACCEL = 4
comptime OB_GYRO = 5
comptime OB_DEPTH_ALIGNED = 6
"""Depth resampled into the colour picture as delivered, so its lens values are colour's, distortion included.
Frames only: it has no modes and no lens of its own."""

# Pixel formats.
comptime OB_FMT_OTHER = 0
comptime OB_FMT_YUYV = 1
comptime OB_FMT_MJPG = 2
comptime OB_FMT_Y16 = 3
comptime OB_FMT_Y8 = 4
comptime OB_FMT_BGR = 5
comptime OB_FMT_RGB = 6

# Properties (`get`, `set`, `range`). A switch reads 0 or 1.
comptime OB_P_COLOR_AUTO_EXPOSURE = 0
comptime OB_P_COLOR_EXPOSURE = 1
"""In the camera's own unit; 100 microseconds on the Gemini 330 series [vendor, not measured here]."""
comptime OB_P_COLOR_GAIN = 2
comptime OB_P_COLOR_AUTO_WHITE_BALANCE = 3
comptime OB_P_COLOR_WHITE_BALANCE = 4
comptime OB_P_DEPTH_AUTO_EXPOSURE = 5
comptime OB_P_DEPTH_EXPOSURE = 6
comptime OB_P_DEPTH_GAIN = 7
comptime OB_P_LASER = 8
"""0 off, 1 on (other values exist on some models)."""
comptime OB_P_LASER_POWER_LEVEL = 9
comptime OB_P_DEPTH_UNIT = 10
"""Millimetres per depth unit."""
comptime OB_P_COLOR_POWER_LINE = 11
comptime OB_P_COLOR_AUTO_EXPOSURE_PRIORITY = 12
comptime OB_P_COLOR_BRIGHTNESS = 13

# Metadata fields of a frame (`meta`).
comptime OB_M_TIMESTAMP = 0
comptime OB_M_SENSOR_TIMESTAMP = 1
comptime OB_M_FRAME_NUMBER = 2
comptime OB_M_AUTO_EXPOSURE = 3
comptime OB_M_EXPOSURE = 4
comptime OB_M_GAIN = 5
comptime OB_M_AUTO_WHITE_BALANCE = 6
comptime OB_M_WHITE_BALANCE = 7
comptime OB_M_ACTUAL_FRAME_RATE = 8
comptime OB_M_LASER_POWER = 9
comptime OB_M_LASER_POWER_LEVEL = 10
comptime OB_M_LASER_STATUS = 11


def stream_name(stream: Int) -> String:
    if stream == OB_COLOR: return String("color")
    if stream == OB_DEPTH: return String("depth")
    if stream == OB_IR_LEFT: return String("ir_left")
    if stream == OB_IR_RIGHT: return String("ir_right")
    if stream == OB_ACCEL: return String("accel")
    if stream == OB_GYRO: return String("gyro")
    if stream == OB_DEPTH_ALIGNED: return String("depth_aligned")
    return String("stream ") + String(stream)


def format_name(format: Int) -> String:
    if format == OB_FMT_YUYV: return String("YUYV")
    if format == OB_FMT_MJPG: return String("MJPG")
    if format == OB_FMT_Y16: return String("Y16")
    if format == OB_FMT_Y8: return String("Y8")
    if format == OB_FMT_BGR: return String("BGR")
    if format == OB_FMT_RGB: return String("RGB")
    return String("other")


# ── the shim ────────────────────────────────────────────────────────────────


def _lib_name() -> String:
    comptime if CompilationTarget.is_macos():
        return String("libmojo_orbbec.dylib")
    elif CompilationTarget.is_linux():
        return String("libmojo_orbbec.so")
    else:
        comptime assert False, "OS is not supported"


def _candidates() -> List[String]:
    var name = _lib_name()
    var out = List[String]()
    var override = getenv("NOEIRA_ORBBEC_LIB")
    if override.byte_length() > 0:
        out.append(override)
    var root = getenv("PIXI_PROJECT_ROOT")
    if root.byte_length() > 0:
        out.append(root + "/noeira/vision/orbbec/" + name)
    out.append("noeira/vision/orbbec/" + name)
    out.append(name)
    return out^


def orbbec_shim_available() -> Bool:
    """True when the shim's file is found, without loading it."""
    var c = _candidates()
    for i in range(len(c)):
        if Path(c[i]).exists():
            return True
    return False


def _init_handle() -> OwnedDLHandle:
    var c = _candidates()
    for i in range(len(c)):
        try:
            return OwnedDLHandle(c[i])
        except:
            pass
    var tried = String("")
    for i in range(len(c)):
        tried += "\n  - " + c[i]
    abort(
        "Orbbec shim not found. Tried:" + tried
        + "\nBuild it with `pixi run build-orbbec` (it needs Orbbec's SDK v2), or set NOEIRA_ORBBEC_LIB=/path/to/"
        + _lib_name()
    )


comptime lib = _Global["NOEIRA_ORBBEC", _init_handle]()


def _c_string(ref buf: List[UInt8]) -> String:
    var out = String("")
    for i in range(len(buf)):
        if buf[i] == 0:
            break
        out += chr(Int(buf[i]))
    return out^


def orbbec_last_error() raises -> String:
    var p = _get_dylib_function[lib, "nra_ob_last_error", def() thin -> Ptr[c_char, MutUntrackedOrigin]]()()
    return String(unsafe_from_utf8_ptr=p)


def _check(status: Int32, what: String) raises:
    if status == OB_OK:
        return
    var msg = String("orbbec: ") + what + " failed (" + String(status) + ")"
    var detail = orbbec_last_error()
    if detail.byte_length() > 0:
        msg += ": " + detail
    raise Error(msg)


def orbbec_sdk_version() raises -> String:
    """The SDK the shim runs against, as "2.10.6"."""
    var a = Int32(0)
    var b = Int32(0)
    var c = Int32(0)
    var st = _get_dylib_function[
        lib,
        "nra_ob_version",
        def(Ptr[Int32, MutUntrackedOrigin], Ptr[Int32, MutUntrackedOrigin], Ptr[Int32, MutUntrackedOrigin]) thin -> Int32,
    ]()(untracked(Ptr(to=a)), untracked(Ptr(to=b)), untracked(Ptr(to=c)))
    _check(st, "version")
    return String(Int(a)) + "." + String(Int(b)) + "." + String(Int(c))


def orbbec_console_log(level: Int) raises:
    """What the SDK prints: 0 debug, 1 info, 2 warnings, 3 errors (the default), 4 fatal, 5 nothing. The SDK's
    log file is always off."""
    _check(_get_dylib_function[lib, "nra_ob_console_log", def(Int32) thin -> Int32]()(Int32(level)), "console log")


def orbbec_device_count() raises -> Int:
    var n = Int32(0)
    var st = _get_dylib_function[lib, "nra_ob_device_count", def(Ptr[Int32, MutUntrackedOrigin]) thin -> Int32]()(
        untracked(Ptr(to=n))
    )
    _check(st, "device count")
    return Int(n)


# ── what a camera says ──────────────────────────────────────────────────────


@fieldwise_init
struct OrbbecMode(Copyable, ImplicitlyCopyable, Movable):
    """A size, a rate and a pixel format. `width` 0 means "this stream off" in `start`."""

    var width: Int
    var height: Int
    var fps: Int
    var format: Int

    @staticmethod
    def off() -> Self:
        return Self(0, 0, 0, OB_FMT_OTHER)

    def describe(self) -> String:
        return String(self.width) + "x" + String(self.height) + " " + format_name(self.format) + " @ " + String(self.fps)


@fieldwise_init
struct OrbbecLens(Copyable, Movable):
    """The camera's own values for one stream at one size. `model` is the SDK's name for the distortion:
    "none", "brown_conrady" (OpenCV's k1 k2 p1 p2 k3), "brown_conrady_k6" (the same with k4 k5 k6 in the
    denominator), "modified_brown_conrady", "inverse_brown_conrady", "kannala_brandt4"."""

    var width: Int
    var height: Int
    var fx: Float64
    var fy: Float64
    var cx: Float64
    var cy: Float64
    var k1: Float64
    var k2: Float64
    var k3: Float64
    var k4: Float64
    var k5: Float64
    var k6: Float64
    var p1: Float64
    var p2: Float64
    var model: String


@fieldwise_init
struct OrbbecTransform(Copyable, Movable):
    """`p_to = R p_from + t`: `rot` is R row by row (9 values), `trans_mm` is t in millimetres."""

    var rot: List[Float64]
    var trans_mm: List[Float64]


@fieldwise_init
struct OrbbecFrame(Copyable, ImplicitlyCopyable, Movable):
    """One frame of the held frame set, without its pixels."""

    var width: Int
    var height: Int
    var format: Int
    var bytes: Int
    var index: Int
    """The device's frame counter."""
    var bits: Int
    """Valid bits per pixel as the SDK reports them (0 when it does not)."""
    var t_device_us: Int
    var t_host_us: Int
    """The host's clock when the frame arrived, microseconds."""
    var t_global_us: Int
    """The device's time mapped to the host's clock; 0 unless `global_time(True)` took."""
    var depth_scale_mm: Float64
    """Millimetres per unit for depth, 0 for other streams."""


@fieldwise_init
struct ImuSample(Copyable, ImplicitlyCopyable, Movable):
    """One accelerometer or gyro sample, in the sensor's own frame and the SDK's units."""

    var t_device_us: Int
    var t_host_us: Int
    var x: Float64
    var y: Float64
    var z: Float64
    var temperature: Float64


struct OrbbecCamera(Movable):
    """One camera. `open`, then read what it says or `start` streams; `close` when done."""

    var _h: Int
    """The shim's handle as an address; 0 means closed."""

    def __init__(out self, _h: Int):
        self._h = _h

    @staticmethod
    def closed() -> Self:
        return Self(0)

    @staticmethod
    def open(serial: String = String("")) raises -> Self:
        """The camera with that serial number, or the first one found when `serial` is empty."""
        var s = serial
        var h = Int(0)
        var st = _get_dylib_function[
            lib, "nra_ob_open", def(Ptr[c_char, MutUntrackedOrigin], Ptr[Int, MutUntrackedOrigin]) thin -> Int32
        ]()(untracked(s.as_c_string_span().ptr()), untracked(Ptr(to=h)))
        _check(st, "open")
        return Self(h)

    def is_open(self) -> Bool:
        return self._h != 0

    def close(mut self):
        """Stops the streams and lets the camera go. Idempotent."""
        if self._h == 0:
            return
        try:
            _ = _get_dylib_function[lib, "nra_ob_close", def(Int) thin -> Int32]()(self._h)
        except:
            pass
        self._h = 0

    def _info(self, what: Int) raises -> String:
        var buf = List[UInt8](length=256, fill=0)
        var st = _get_dylib_function[
            lib, "nra_ob_info", def(Int, Int32, Ptr[UInt8, MutUntrackedOrigin], Int32) thin -> Int32
        ]()(self._h, Int32(what), untracked(Ptr(to=buf[0])), Int32(256))
        _check(st, "info")
        return _c_string(buf)

    def name(self) raises -> String:
        return self._info(0)

    def serial(self) raises -> String:
        return self._info(1)

    def firmware(self) raises -> String:
        return self._info(2)

    def hardware(self) raises -> String:
        return self._info(3)

    def connection(self) raises -> String:
        return self._info(4)

    def chip(self) raises -> String:
        return self._info(5)

    def modes(self, stream: Int) raises -> List[OrbbecMode]:
        """Every mode the SDK lists for a video stream, in its order."""
        var n = Int32(0)
        var st = _get_dylib_function[
            lib, "nra_ob_mode_count", def(Int, Int32, Ptr[Int32, MutUntrackedOrigin]) thin -> Int32
        ]()(self._h, Int32(stream), untracked(Ptr(to=n)))
        _check(st, "modes of " + stream_name(stream))
        var out = List[OrbbecMode]()
        var get = _get_dylib_function[
            lib,
            "nra_ob_mode",
            def(
                Int, Int32, Int32,
                Ptr[Int32, MutUntrackedOrigin], Ptr[Int32, MutUntrackedOrigin],
                Ptr[Int32, MutUntrackedOrigin], Ptr[Int32, MutUntrackedOrigin],
            ) thin -> Int32,
        ]()
        for i in range(Int(n)):
            var w = Int32(0)
            var h = Int32(0)
            var f = Int32(0)
            var fmt = Int32(0)
            _check(
                get(
                    self._h, Int32(stream), Int32(i),
                    untracked(Ptr(to=w)), untracked(Ptr(to=h)), untracked(Ptr(to=f)), untracked(Ptr(to=fmt)),
                ),
                "mode of " + stream_name(stream),
            )
            out.append(OrbbecMode(Int(w), Int(h), Int(f), Int(fmt)))
        return out^

    def lens(self, stream: Int, width: Int, height: Int) raises -> OrbbecLens:
        """The camera's own lens values for a stream at a size. Sizes are not all scalings of one another:
        ask for the size that is streamed."""
        var v = List[Float64](length=12, fill=0.0)
        var model = List[UInt8](length=64, fill=0)
        var st = _get_dylib_function[
            lib,
            "nra_ob_lens",
            def(Int, Int32, Int32, Int32, Ptr[Float64, MutUntrackedOrigin], Ptr[UInt8, MutUntrackedOrigin], Int32) thin -> Int32,
        ]()(
            self._h, Int32(stream), Int32(width), Int32(height),
            untracked(Ptr(to=v[0])), untracked(Ptr(to=model[0])), Int32(64),
        )
        _check(st, "lens of " + stream_name(stream) + " at " + String(width) + "x" + String(height))
        return OrbbecLens(
            width, height, v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10], v[11], _c_string(model)
        )

    def extrinsic(self, from_stream: Int, to_stream: Int) raises -> OrbbecTransform:
        """The transform from one stream's frame to another's (video streams, accelerometer, gyro)."""
        var rot = List[Float64](length=9, fill=0.0)
        var trans = List[Float64](length=3, fill=0.0)
        var st = _get_dylib_function[
            lib,
            "nra_ob_extrinsic",
            def(Int, Int32, Int32, Ptr[Float64, MutUntrackedOrigin], Ptr[Float64, MutUntrackedOrigin]) thin -> Int32,
        ]()(self._h, Int32(from_stream), Int32(to_stream), untracked(Ptr(to=rot[0])), untracked(Ptr(to=trans[0])))
        _check(st, "transform from " + stream_name(from_stream) + " to " + stream_name(to_stream))
        return OrbbecTransform(rot^, trans^)

    def get(self, prop: Int) raises -> Float64:
        var v = Float64(0.0)
        var st = _get_dylib_function[
            lib, "nra_ob_get_prop", def(Int, Int32, Ptr[Float64, MutUntrackedOrigin]) thin -> Int32
        ]()(self._h, Int32(prop), untracked(Ptr(to=v)))
        _check(st, "get property " + String(prop))
        return v

    def set(self, prop: Int, value: Float64) raises:
        """Writes a property. The camera may clamp or refuse: read it back with `get`."""
        var st = _get_dylib_function[lib, "nra_ob_set_prop", def(Int, Int32, Float64) thin -> Int32]()(
            self._h, Int32(prop), value
        )
        _check(st, "set property " + String(prop))

    def range(self, prop: Int) raises -> List[Float64]:
        """Minimum, maximum, step and default of a property."""
        var v = List[Float64](length=4, fill=0.0)
        var st = _get_dylib_function[
            lib, "nra_ob_prop_range", def(Int, Int32, Ptr[Float64, MutUntrackedOrigin]) thin -> Int32
        ]()(self._h, Int32(prop), untracked(Ptr(to=v[0])))
        _check(st, "range of property " + String(prop))
        return v^

    def global_time(self, on: Bool) raises -> Bool:
        """Asks the camera to map its clock to the host's. False when this camera cannot."""
        var supported = Int32(0)
        var st = _get_dylib_function[
            lib, "nra_ob_global_time", def(Int, Int32, Ptr[Int32, MutUntrackedOrigin]) thin -> Int32
        ]()(self._h, Int32(1 if on else 0), untracked(Ptr(to=supported)))
        _check(st, "global time")
        return supported != 0

    def start(
        self,
        color: OrbbecMode = OrbbecMode.off(),
        depth: OrbbecMode = OrbbecMode.off(),
        ir: OrbbecMode = OrbbecMode.off(),
        sync: Bool = True,
        imu_hz: Int = 0,
    ) raises:
        """Starts the streams asked for.

        - `color.format` is what the camera sends (YUYV or MJPG). Depth is always 16-bit, and `ir` starts BOTH
          infrared cameras in 8-bit.
        - A frame set is delivered only when it holds every video stream asked for; with `sync` the SDK matches
          their times.
        - `imu_hz` (100, 200 or 500) queues accelerometer and gyro samples for `imu`.
        """
        var st = _get_dylib_function[
            lib,
            "nra_ob_start",
            def(Int, Int32, Int32, Int32, Int32, Int32, Int32, Int32, Int32, Int32, Int32, Int32, Int32) thin -> Int32,
        ]()(
            self._h,
            Int32(color.width), Int32(color.height), Int32(color.fps), Int32(color.format),
            Int32(depth.width), Int32(depth.height), Int32(depth.fps),
            Int32(ir.width), Int32(ir.height), Int32(ir.fps),
            Int32(1 if sync else 0), Int32(imu_hz),
        )
        _check(st, "start")

    def stop(self) raises:
        _check(_get_dylib_function[lib, "nra_ob_stop", def(Int) thin -> Int32]()(self._h), "stop")

    def wait(self, timeout_ms: Int) raises -> Bool:
        """Takes the next frame set and holds it until the next call. False when none came in time."""
        var st = _get_dylib_function[lib, "nra_ob_wait", def(Int, Int32) thin -> Int32]()(self._h, Int32(timeout_ms))
        if st == OB_ERR_NO_FRAME:
            return False
        _check(st, "wait")
        return True

    def flush(self) raises -> Int:
        """Throws away the frame sets already queued; returns how many. The set held by `wait` is kept."""
        var n = Int32(0)
        var st = _get_dylib_function[lib, "nra_ob_flush", def(Int, Ptr[Int32, MutUntrackedOrigin]) thin -> Int32]()(
            self._h, untracked(Ptr(to=n))
        )
        _check(st, "flush")
        return Int(n)

    def frame(self, stream: Int) raises -> OrbbecFrame:
        """What the held frame set has for a stream. `OB_DEPTH_ALIGNED` runs the SDK's alignment on first use
        for this set."""
        var ints = List[Int64](length=6, fill=0)
        var times = List[Int64](length=3, fill=0)
        var scale = Float64(0.0)
        var st = _get_dylib_function[
            lib,
            "nra_ob_frame_info",
            def(Int, Int32, Ptr[Int64, MutUntrackedOrigin], Ptr[Int64, MutUntrackedOrigin], Ptr[Float64, MutUntrackedOrigin]) thin -> Int32,
        ]()(self._h, Int32(stream), untracked(Ptr(to=ints[0])), untracked(Ptr(to=times[0])), untracked(Ptr(to=scale)))
        _check(st, "frame of " + stream_name(stream))
        return OrbbecFrame(
            Int(ints[0]), Int(ints[1]), Int(ints[2]), Int(ints[3]), Int(ints[4]), Int(ints[5]),
            Int(times[0]), Int(times[1]), Int(times[2]), scale,
        )

    def copy(self, stream: Int, mut out: List[UInt8]) raises -> Int:
        """Copies the frame's bytes as delivered into `out`, growing it when needed; returns the count.
        `out` may be longer than the frame: use the returned count (a JPEG's size changes every frame)."""
        if len(out) == 0:
            out.resize(1, 0)
        var n = Int64(0)
        var call = _get_dylib_function[
            lib,
            "nra_ob_frame_copy",
            def(Int, Int32, Ptr[UInt8, MutUntrackedOrigin], Int64, Ptr[Int64, MutUntrackedOrigin]) thin -> Int32,
        ]()
        var st = call(self._h, Int32(stream), untracked(Ptr(to=out[0])), Int64(len(out)), untracked(Ptr(to=n)))
        if st == OB_ERR_CAPACITY:
            out.resize(Int(n), 0)
            st = call(self._h, Int32(stream), untracked(Ptr(to=out[0])), Int64(len(out)), untracked(Ptr(to=n)))
        _check(st, "copy of " + stream_name(stream))
        return Int(n)

    def depth(self, mut out: List[UInt16], mut scratch: List[UInt8], aligned: Bool = False) raises -> OrbbecFrame:
        """The held depth frame as 16-bit values, row by row. `scratch` is a byte buffer kept by the caller."""
        var stream = OB_DEPTH_ALIGNED if aligned else OB_DEPTH
        var info = self.frame(stream)
        var n = self.copy(stream, scratch)
        var count = info.width * info.height
        if n != count * 2:
            raise Error(
                "orbbec: a depth frame of " + String(n) + " bytes for " + String(info.width) + "x" + String(info.height)
            )
        if len(out) != count:
            out.resize(count, 0)
        for i in range(count):
            out[i] = UInt16(scratch[2 * i]) | (UInt16(scratch[2 * i + 1]) << 8)
        return info

    def meta(self, stream: Int, field: Int) raises -> Optional[Int]:
        """A metadata field of the held frame, or None when the frame does not carry it."""
        var v = Int64(0)
        var st = _get_dylib_function[
            lib, "nra_ob_frame_meta", def(Int, Int32, Int32, Ptr[Int64, MutUntrackedOrigin]) thin -> Int32
        ]()(self._h, Int32(stream), Int32(field), untracked(Ptr(to=v)))
        if st == OB_ERR_ABSENT:
            return None
        _check(st, "metadata of " + stream_name(stream))
        return Int(v)

    def imu(self, kind: Int, mut out: List[ImuSample]) raises -> Int:
        """Appends the queued samples of `OB_ACCEL` or `OB_GYRO` to `out`, oldest first. Returns how many
        samples were lost to a full queue since `start` (16384 are kept: over a minute at 200 Hz)."""
        if kind != OB_ACCEL and kind != OB_GYRO:
            raise Error("orbbec: imu takes OB_ACCEL or OB_GYRO")
        var cap = 512
        var buf = List[Float64](length=cap * 6, fill=0.0)
        var call = _get_dylib_function[
            lib,
            "nra_ob_imu_drain",
            def(Int, Int32, Ptr[Float64, MutUntrackedOrigin], Int32, Ptr[Int32, MutUntrackedOrigin], Ptr[Int64, MutUntrackedOrigin]) thin -> Int32,
        ]()
        var dropped = Int64(0)
        while True:
            var n = Int32(0)
            var st = call(
                self._h, Int32(0 if kind == OB_ACCEL else 1),
                untracked(Ptr(to=buf[0])), Int32(cap), untracked(Ptr(to=n)), untracked(Ptr(to=dropped)),
            )
            _check(st, "imu")
            for i in range(Int(n)):
                out.append(
                    ImuSample(
                        Int(buf[6 * i]), Int(buf[6 * i + 1]), buf[6 * i + 2], buf[6 * i + 3], buf[6 * i + 4], buf[6 * i + 5]
                    )
                )
            if Int(n) < cap:
                break
        return Int(dropped)
