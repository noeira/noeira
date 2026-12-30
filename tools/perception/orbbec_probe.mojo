"""What an Orbbec camera says and delivers, through `noeira.vision.orbbec`: a bring-up check, and the numbers
to hold against Orbbec's own tools.

    orbbec_probe [--serial S] [--frames 60] [--mjpg] [--no-imu] [--save DIR]

Prints the device, the lens values and transforms it stores, its exposure and laser settings, then streams
colour and depth at 1280 x 800 with the IMU and reports the rate, the frames' times, their metadata, the depth
in view and the accelerometer at rest. `--save DIR` writes the last colour frame, the depth and the depth
aligned to colour as PNG pictures (depth as 8-bit grey over 0 to 6 m, to look at, not to measure with).
Nothing is written to the camera.
"""

from std.sys import argv
from std.math import sqrt, atan2

from noeira.io.png import save_png
from noeira.perception.tour_rig import Clock
from noeira.vision.yuyv import yuyv_to_bgr
from noeira.vision.orbbec import (
    OrbbecCamera, OrbbecMode, OrbbecFrame, ImuSample, orbbec_shim_available, orbbec_sdk_version,
    orbbec_device_count, format_name, stream_name,
    OB_COLOR, OB_DEPTH, OB_IR_LEFT, OB_IR_RIGHT, OB_ACCEL, OB_GYRO, OB_DEPTH_ALIGNED,
    OB_FMT_YUYV, OB_FMT_MJPG, OB_FMT_Y16,
    OB_P_COLOR_AUTO_EXPOSURE, OB_P_COLOR_EXPOSURE, OB_P_COLOR_GAIN, OB_P_COLOR_AUTO_WHITE_BALANCE,
    OB_P_COLOR_WHITE_BALANCE, OB_P_DEPTH_AUTO_EXPOSURE, OB_P_DEPTH_EXPOSURE, OB_P_DEPTH_GAIN, OB_P_LASER,
    OB_P_LASER_POWER_LEVEL, OB_P_DEPTH_UNIT,
    OB_M_TIMESTAMP, OB_M_SENSOR_TIMESTAMP, OB_M_FRAME_NUMBER, OB_M_AUTO_EXPOSURE, OB_M_EXPOSURE, OB_M_GAIN,
    OB_M_WHITE_BALANCE, OB_M_ACTUAL_FRAME_RATE, OB_M_LASER_POWER, OB_M_LASER_POWER_LEVEL, OB_M_LASER_STATUS,
)


def opt(args: List[String], name: String, default: String) -> String:
    for i in range(len(args) - 1):
        if args[i] == name:
            return args[i + 1].copy()
    return default.copy()


def has(args: List[String], name: String) -> Bool:
    for i in range(len(args)):
        if args[i] == name:
            return True
    return False


def fixed(v: Float64, digits: Int) -> String:
    """A number with a fixed count of decimals."""
    var scale = 1.0
    for _ in range(digits):
        scale *= 10.0
    var neg = v < 0.0
    var a = -v if neg else v
    var whole = Int(a * scale + 0.5)
    var s = String(whole // Int(scale))
    if digits > 0:
        var frac = String(whole % Int(scale))
        while frac.byte_length() < digits:
            frac = "0" + frac.copy()
        s += "." + frac
    return ("-" + s) if neg else s


def row(values: List[Float64], digits: Int) -> String:
    var s = String("")
    for i in range(len(values)):
        if i > 0:
            s += ", "
        s += fixed(values[i], digits)
    return s^


def print_lens(cam: OrbbecCamera, stream: Int, width: Int, height: Int) raises:
    var l = cam.lens(stream, width, height)
    print(
        "  " + stream_name(stream) + " " + String(width) + "x" + String(height) + ": f " + fixed(l.fx, 3) + " "
        + fixed(l.fy, 3) + "  c " + fixed(l.cx, 3) + " " + fixed(l.cy, 3) + "  " + l.model
    )
    if l.model != "none":
        print(
            "      k1 " + fixed(l.k1, 6) + " k2 " + fixed(l.k2, 6) + " k3 " + fixed(l.k3, 6) + " k4 " + fixed(l.k4, 6)
            + " k5 " + fixed(l.k5, 6) + " k6 " + fixed(l.k6, 6) + " p1 " + fixed(l.p1, 7) + " p2 " + fixed(l.p2, 7)
        )


def print_transform(cam: OrbbecCamera, a: Int, b: Int) raises:
    var x = cam.extrinsic(a, b)
    print("  " + stream_name(a) + " -> " + stream_name(b) + ": t (mm) " + row(x.trans_mm, 3))
    print("      R " + row(x.rot, 6))


def print_meta(cam: OrbbecCamera, stream: Int, name: String, field: Int) raises -> String:
    var v = cam.meta(stream, field)
    if v:
        return name + " " + String(v.value())
    return name + " -"


struct DepthStats(Copyable, ImplicitlyCopyable, Movable):
    var valid: Float64
    var median: Int
    var centre: Int

    def __init__(out self):
        self.valid = 0.0
        self.median = 0
        self.centre = 0


def _median(hist: List[Int], count: Int) -> Int:
    if count == 0:
        return 0
    var seen = 0
    for v in range(len(hist)):
        seen += hist[v]
        if seen * 2 >= count:
            return v
    return 0


def depth_stats(z: List[UInt16], width: Int, height: Int) -> DepthStats:
    """Share of non-zero pixels, their median, and the median of the 21 x 21 patch at the centre (raw units)."""
    var out = DepthStats()
    var hist = List[Int](length=65536, fill=0)
    var n = 0
    for i in range(width * height):
        var v = Int(z[i])
        if v > 0:
            hist[v] += 1
            n += 1
    out.valid = Float64(n) / Float64(width * height)
    out.median = _median(hist, n)
    var patch = List[Int](length=65536, fill=0)
    var m = 0
    for y in range(height // 2 - 10, height // 2 + 11):
        for x in range(width // 2 - 10, width // 2 + 11):
            var v = Int(z[y * width + x])
            if v > 0:
                patch[v] += 1
                m += 1
    out.centre = _median(patch, m)
    return out


def depth_picture(z: List[UInt16], scale_mm: Float64, far_mm: Float64) -> List[UInt8]:
    """8-bit grey: near is bright, `far_mm` and beyond is dark grey, no reading is black."""
    var out = List[UInt8](length=len(z), fill=0)
    for i in range(len(z)):
        var mm = Float64(Int(z[i])) * scale_mm
        if mm > 0.0:
            var t = 1.0 - mm / far_mm
            if t < 0.0:
                t = 0.0
            out[i] = UInt8(40 + Int(t * 215.0))
    return out^


def imu_report(name: String, s: List[ImuSample], dropped: Int) -> String:
    if len(s) == 0:
        return "  " + name + ": no sample"
    var mx = 0.0
    var my = 0.0
    var mz = 0.0
    for i in range(len(s)):
        mx += s[i].x
        my += s[i].y
        mz += s[i].z
    var n = Float64(len(s))
    mx /= n
    my /= n
    mz /= n
    var sx = 0.0
    var sy = 0.0
    var sz = 0.0
    for i in range(len(s)):
        sx += (s[i].x - mx) * (s[i].x - mx)
        sy += (s[i].y - my) * (s[i].y - my)
        sz += (s[i].z - mz) * (s[i].z - mz)
    var span_s = Float64(s[len(s) - 1].t_device_us - s[0].t_device_us) * 1.0e-6
    var rate = (n - 1.0) / span_s if span_s > 0.0 else 0.0
    return (
        "  " + name + ": " + String(len(s)) + " samples, " + fixed(rate, 1) + " Hz by the device's clock, lost "
        + String(dropped) + "\n      mean " + fixed(mx, 4) + ", " + fixed(my, 4) + ", " + fixed(mz, 4) + "  norm "
        + fixed(sqrt(mx * mx + my * my + mz * mz), 4) + "  std " + fixed(sqrt(sx / n), 4) + ", " + fixed(sqrt(sy / n), 4)
        + ", " + fixed(sqrt(sz / n), 4) + "  temperature " + fixed(s[len(s) - 1].temperature, 1)
    )


def main() raises:
    var raw = argv()
    var args = List[String]()
    for i in range(1, len(raw)):
        args.append(String(raw[i]))
    if not orbbec_shim_available():
        raise Error("orbbec_probe: the shim is not built (pixi run build-orbbec, on a machine with Orbbec's SDK)")
    var frames = Int(opt(args, "--frames", "60"))
    var save = opt(args, "--save", "")
    var color_format = OB_FMT_MJPG if has(args, "--mjpg") else OB_FMT_YUYV

    print("SDK " + orbbec_sdk_version() + ", cameras found: " + String(orbbec_device_count()))
    var cam = OrbbecCamera.open(opt(args, "--serial", ""))
    try:
        print(
            cam.name() + "  serial " + cam.serial() + "  firmware " + cam.firmware() + "  hardware " + cam.hardware()
            + "  " + cam.connection() + "  chip " + cam.chip()
        )
        for stream in [OB_COLOR, OB_DEPTH, OB_IR_LEFT, OB_IR_RIGHT]:
            print("  " + stream_name(stream) + ": " + String(len(cam.modes(stream))) + " modes")

        print("lens values stored in the camera:")
        print_lens(cam, OB_COLOR, 1280, 800)
        print_lens(cam, OB_COLOR, 640, 480)
        print_lens(cam, OB_DEPTH, 1280, 800)
        print_lens(cam, OB_IR_LEFT, 1280, 800)
        print("transforms:")
        print_transform(cam, OB_DEPTH, OB_COLOR)
        print_transform(cam, OB_IR_LEFT, OB_IR_RIGHT)
        print_transform(cam, OB_ACCEL, OB_COLOR)
        print_transform(cam, OB_GYRO, OB_ACCEL)

        print("settings:")
        print(
            "  colour: auto exposure " + fixed(cam.get(OB_P_COLOR_AUTO_EXPOSURE), 0) + ", exposure "
            + fixed(cam.get(OB_P_COLOR_EXPOSURE), 0) + " (range " + row(cam.range(OB_P_COLOR_EXPOSURE), 0) + "), gain "
            + fixed(cam.get(OB_P_COLOR_GAIN), 0) + " (range " + row(cam.range(OB_P_COLOR_GAIN), 0) + ")"
        )
        print(
            "  colour: auto white balance " + fixed(cam.get(OB_P_COLOR_AUTO_WHITE_BALANCE), 0) + ", white balance "
            + fixed(cam.get(OB_P_COLOR_WHITE_BALANCE), 0) + " (range " + row(cam.range(OB_P_COLOR_WHITE_BALANCE), 0) + ")"
        )
        print(
            "  depth: auto exposure " + fixed(cam.get(OB_P_DEPTH_AUTO_EXPOSURE), 0) + ", exposure "
            + fixed(cam.get(OB_P_DEPTH_EXPOSURE), 0) + " (range " + row(cam.range(OB_P_DEPTH_EXPOSURE), 0) + "), gain "
            + fixed(cam.get(OB_P_DEPTH_GAIN), 0)
        )
        print(
            "  laser " + fixed(cam.get(OB_P_LASER), 0) + ", power level " + fixed(cam.get(OB_P_LASER_POWER_LEVEL), 0)
            + " (range " + row(cam.range(OB_P_LASER_POWER_LEVEL), 0) + "), depth unit "
            + fixed(cam.get(OB_P_DEPTH_UNIT), 3) + " mm"
        )
        var global_ok = cam.global_time(True)
        print("  device clock mapped to the host's: " + ("asked" if global_ok else "not supported"))

        var clock = Clock()
        cam.start(
            color=OrbbecMode(1280, 800, 30, color_format),
            depth=OrbbecMode(1280, 800, 30, OB_FMT_Y16),
            imu_hz=0 if has(args, "--no-imu") else 200,
        )
        var got = 0
        var missed = 0
        var first_host = 0
        var last_host = 0
        var first_dev = 0
        var last_dev = 0
        var worst_pair_us = 0
        var sum_late_us = 0.0
        var sum_global_us = 0.0
        var color_bytes = 0
        var t_start = clock.now()
        while got < frames and missed < 20:
            if not cam.wait(1000):
                missed += 1
                continue
            var now_us = clock.now() // 1000
            var c = cam.frame(OB_COLOR)
            var d = cam.frame(OB_DEPTH)
            if got == 0:
                first_host = c.t_host_us
                first_dev = c.t_device_us
                print("  first frame set after " + fixed(Float64(clock.now() - t_start) * 1.0e-9, 2) + " s")
            last_host = c.t_host_us
            last_dev = c.t_device_us
            var gap = c.t_device_us - d.t_device_us
            if gap < 0:
                gap = -gap
            if gap > worst_pair_us:
                worst_pair_us = gap
            sum_late_us += Float64(now_us - c.t_host_us)
            sum_global_us += Float64(c.t_host_us - c.t_global_us)
            color_bytes = c.bytes
            got += 1
        if got < 2:
            raise Error("orbbec_probe: " + String(got) + " frame sets in " + String(missed) + " s of waiting")

        print("stream, " + String(got) + " frame sets of colour " + format_name(color_format) + " and depth at 1280x800:")
        print(
            "  rate " + fixed(Float64(got - 1) / (Float64(last_host - first_host) * 1.0e-6), 2) + " /s by the host's clock, "
            + fixed(Float64(got - 1) / (Float64(last_dev - first_dev) * 1.0e-6), 2) + " /s by the device's"
        )
        print(
            "  colour and depth of one set differ by at most " + String(worst_pair_us) + " us on the device's clock; "
            + "a frame is read " + fixed(sum_late_us / Float64(got) * 1.0e-3, 1) + " ms after its host time"
        )
        print(
            "  host time minus mapped device time: " + fixed(sum_global_us / Float64(got) * 1.0e-3, 2)
            + " ms on average (meaningless when the mapping is off)"
        )

        var c = cam.frame(OB_COLOR)
        var d = cam.frame(OB_DEPTH)
        print(
            "  colour: " + String(c.width) + "x" + String(c.height) + " " + format_name(c.format) + ", "
            + String(color_bytes) + " bytes, index " + String(c.index) + ", device " + String(c.t_device_us) + " us, host "
            + String(c.t_host_us) + " us, mapped " + String(c.t_global_us) + " us"
        )
        print(
            "      " + print_meta(cam, OB_COLOR, "exposure", OB_M_EXPOSURE) + ", " + print_meta(cam, OB_COLOR, "gain", OB_M_GAIN)
            + ", " + print_meta(cam, OB_COLOR, "auto", OB_M_AUTO_EXPOSURE) + ", "
            + print_meta(cam, OB_COLOR, "white balance", OB_M_WHITE_BALANCE) + ", "
            + print_meta(cam, OB_COLOR, "rate", OB_M_ACTUAL_FRAME_RATE) + ", " + print_meta(cam, OB_COLOR, "number", OB_M_FRAME_NUMBER)
        )
        print(
            "      " + print_meta(cam, OB_COLOR, "metadata time", OB_M_TIMESTAMP) + ", "
            + print_meta(cam, OB_COLOR, "sensor time", OB_M_SENSOR_TIMESTAMP)
        )
        print(
            "  depth: " + String(d.width) + "x" + String(d.height) + " " + format_name(d.format) + ", " + String(d.bytes)
            + " bytes, " + String(d.bits) + " bits, " + fixed(d.depth_scale_mm, 3) + " mm a unit, device "
            + String(d.t_device_us) + " us"
        )
        print(
            "      " + print_meta(cam, OB_DEPTH, "exposure", OB_M_EXPOSURE) + ", " + print_meta(cam, OB_DEPTH, "gain", OB_M_GAIN)
            + ", " + print_meta(cam, OB_DEPTH, "laser power", OB_M_LASER_POWER) + ", "
            + print_meta(cam, OB_DEPTH, "laser level", OB_M_LASER_POWER_LEVEL) + ", "
            + print_meta(cam, OB_DEPTH, "laser on", OB_M_LASER_STATUS) + ", "
            + print_meta(cam, OB_DEPTH, "metadata time", OB_M_TIMESTAMP) + ", "
            + print_meta(cam, OB_DEPTH, "sensor time", OB_M_SENSOR_TIMESTAMP)
        )

        var scratch = List[UInt8]()
        var z = List[UInt16]()
        var info = cam.depth(z, scratch)
        var s = depth_stats(z, info.width, info.height)
        print(
            "      " + fixed(s.valid * 100.0, 1) + " % of pixels read, median " + fixed(Float64(s.median) * info.depth_scale_mm, 0)
            + " mm, centre " + fixed(Float64(s.centre) * info.depth_scale_mm, 0) + " mm"
        )
        var za = List[UInt16]()
        var t0 = clock.now()
        var ainfo = cam.depth(za, scratch, aligned=True)
        var align_ms = Float64(clock.now() - t0) * 1.0e-6
        var sa = depth_stats(za, ainfo.width, ainfo.height)
        print(
            "  depth aligned to colour: " + String(ainfo.width) + "x" + String(ainfo.height) + ", "
            + fixed(ainfo.depth_scale_mm, 3) + " mm a unit, " + fixed(sa.valid * 100.0, 1) + " % read, median "
            + fixed(Float64(sa.median) * ainfo.depth_scale_mm, 0) + " mm, centre "
            + fixed(Float64(sa.centre) * ainfo.depth_scale_mm, 0) + " mm; aligned and copied in " + fixed(align_ms, 1) + " ms"
        )

        var raw_color = List[UInt8]()
        var n = cam.copy(OB_COLOR, raw_color)
        var bgr = List[UInt8]()
        if c.format == OB_FMT_YUYV:
            t0 = clock.now()
            yuyv_to_bgr(raw_color, c.width, c.height, bgr, rgb=True)
            var ms = Float64(clock.now() - t0) * 1.0e-6
            var sums = [0, 0, 0]
            for i in range(c.width * c.height):
                sums[0] += Int(bgr[3 * i])
                sums[1] += Int(bgr[3 * i + 1])
                sums[2] += Int(bgr[3 * i + 2])
            var px = Float64(c.width * c.height)
            print(
                "  colour as RGB: mean " + fixed(Float64(sums[0]) / px, 1) + ", " + fixed(Float64(sums[1]) / px, 1) + ", "
                + fixed(Float64(sums[2]) / px, 1) + "; converted in " + fixed(ms, 1) + " ms"
            )
        else:
            print("  colour: " + String(n) + " bytes of JPEG, not decoded here")

        if not has(args, "--no-imu"):
            var acc = List[ImuSample]()
            var gyr = List[ImuSample]()
            var lost_a = cam.imu(OB_ACCEL, acc)
            var lost_g = cam.imu(OB_GYRO, gyr)
            print("IMU while streaming:")
            print(imu_report("accelerometer", acc, lost_a))
            print(imu_report("gyro", gyr, lost_g))
            if len(acc) > 0:
                print(
                    "      accelerometer host time minus the colour frame's, last of each: "
                    + fixed(Float64(acc[len(acc) - 1].t_host_us - c.t_host_us) * 1.0e-3, 1) + " ms; device times "
                    + fixed(Float64(acc[len(acc) - 1].t_device_us - c.t_device_us) * 1.0e-3, 1) + " ms apart"
                )

        if save.byte_length() > 0:
            if len(bgr) > 0:
                save_png(save + "/color.png", bgr, c.width, c.height, 3, 1)
            var pic = depth_picture(z, info.depth_scale_mm, 6000.0)
            save_png(save + "/depth.png", pic, info.width, info.height, 1, 1)
            var pic_a = depth_picture(za, ainfo.depth_scale_mm, 6000.0)
            save_png(save + "/depth_aligned.png", pic_a, ainfo.width, ainfo.height, 1, 1)
            print("saved color.png, depth.png, depth_aligned.png in " + save)
        cam.stop()
    finally:
        cam.close()
