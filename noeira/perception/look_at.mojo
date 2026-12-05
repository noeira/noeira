"""Where to send a pan and tilt neck so that the head looks at a pixel or along a bearing.

    var lens = LookLens.of_stream(session.streams[0]).scaled(1280, 960)   # the lens, in the mode the frames come in
    var aim = box_head_pixel(x0, y0, x1, y1)                              # the middle of a person box's top fifth
    var where = pixel_bearing(lens, aim[0], aim[1])                       # relative to the head
    if azimuth_gap(where.az, mic_azimuth) < 20.0 * DEG: ...               # is it the person the microphone hears?
    var limits = LookLimits().within_servo(neck.pan_min, neck.pan_max, neck.tilt_min, neck.tilt_max)
    var goal = look_at(session.neck, now.pan_steps, now.tilt_steps, where, limits)
    if goal.move:
        neck.goto(goal.pan_steps, goal.tilt_steps)                        # never refused: the goal is clamped
    var turn = turn_to(session.neck, now.pan_steps, now.tilt_steps, mic_azimuth, limits)   # pan only

Geometry only: no camera, no servo, no clock. The caller reads the neck, decides when to look, and moves it.

A BEARING IS RELATIVE TO THE HEAD: `az` to the LEFT of where the head looks, `el` ABOVE it, in radians, so
(0, 0) is straight ahead whatever the pan and the tilt are. These are `NeckChain`'s signs (pan positive to
the left, tilt positive looking up). A sensor fixed on the head (a camera, a microphone array on the same
bars) measures a bearing; one that counts its azimuth the other way has to be negated by the caller.

⚠ THE CAMERA IS TAKEN TO LOOK WHERE THE HEAD LOOKS, FROM THE HEAD'S CENTRE. Its mount is not used: a camera
47 mm to the left of the pan axis sees a person 1 m ahead 2.7 degrees to the right of where the head has to
turn, and the lens axis of the interim cameras is within about a degree of the head's. A second look after
the head has stopped removes what is left, and the dead zone is wider than both.

⚠ `LookLens.scaled` ASSUMES THE OTHER MODE SHOWS THE SAME FIELD, binned or resized, not cropped. It was not
checked for the interim cameras' 1280 x 960 mode against the 2048 x 1536 they were calibrated in.

⚠ A GOAL IS CLAMPED, NOT REFUSED (`PanTiltNeck.goto` refuses): to the angles of `LookLimits`, then to the
servos' own limits in steps. A target beyond the range sends the head to the edge of it, and `clamped` says
so. With the head already at that edge the goal is inside the dead zone and nothing moves.
"""

from std.math import atan2, cos, pi, sin, sqrt

from noeira.perception.tour_log import NeckChain, TourStream

comptime DEG = 0.017453292519943295
"""One degree, in radians."""


def _wrap(a: Float64) -> Float64:
    var r = a
    while r > pi:
        r -= 2.0 * pi
    while r <= -pi:
        r += 2.0 * pi
    return r


def _clamp(v: Float64, lo: Float64, hi: Float64) -> Float64:
    return lo if v < lo else (hi if v > hi else v)


@fieldwise_init
struct Bearing(Copyable, ImplicitlyCopyable, Movable):
    """A direction relative to the head, in radians."""

    var az: Float64
    """To the LEFT of where the head looks."""
    var el: Float64
    """ABOVE where the head looks."""


def azimuth_gap(a: Float64, b: Float64) -> Float64:
    """How far apart two azimuths are, 0 to pi, whichever way round."""
    return abs(_wrap(a - b))


@fieldwise_init
struct LookLens(Copyable, ImplicitlyCopyable, Movable):
    """A calibrated lens at one image size, OpenCV's pixel coordinates (an integer is a pixel's centre).

    `fisheye`: OpenCV's `cv::fisheye`, four terms k1..k4 in `d0..d3`. Otherwise a pinhole with OpenCV's five
    terms k1, k2, p1, p2, k3 in `d0..d4` (all zero for an ideal one).
    """

    var fisheye: Bool
    var fx: Float64
    var fy: Float64
    var cx: Float64
    var cy: Float64
    var width: Int
    var height: Int
    var d0: Float64
    var d1: Float64
    var d2: Float64
    var d3: Float64
    var d4: Float64

    @staticmethod
    def fisheye_lens(
        fx: Float64, fy: Float64, cx: Float64, cy: Float64, width: Int, height: Int,
        k1: Float64 = 0.0, k2: Float64 = 0.0, k3: Float64 = 0.0, k4: Float64 = 0.0,
    ) -> LookLens:
        return LookLens(True, fx, fy, cx, cy, width, height, k1, k2, k3, k4, 0.0)

    @staticmethod
    def pinhole(
        fx: Float64, fy: Float64, cx: Float64, cy: Float64, width: Int, height: Int,
        k1: Float64 = 0.0, k2: Float64 = 0.0, p1: Float64 = 0.0, p2: Float64 = 0.0, k3: Float64 = 0.0,
    ) -> LookLens:
        return LookLens(False, fx, fy, cx, cy, width, height, k1, k2, p1, p2, k3)

    @staticmethod
    def of_stream(stream: TourStream) raises -> LookLens:
        """The lens a tour's session records for a stream, at the stream's size."""
        if stream.fx <= 0.0 or stream.fy <= 0.0:
            raise Error("look_at: stream '" + stream.name + "' has no lens")
        var n = len(stream.dist)
        if stream.model == "fisheye":
            if n != 4:
                raise Error("look_at: a fisheye lens has 4 terms, stream '" + stream.name + "' has " + String(n))
            return LookLens.fisheye_lens(
                stream.fx, stream.fy, stream.cx, stream.cy, stream.width, stream.height,
                stream.dist[0], stream.dist[1], stream.dist[2], stream.dist[3],
            )
        if stream.model == "pinhole":
            if n != 0 and n != 4 and n != 5:
                raise Error("look_at: a pinhole lens has 0, 4 or 5 terms, stream '" + stream.name + "' has " + String(n))
            return LookLens.pinhole(
                stream.fx, stream.fy, stream.cx, stream.cy, stream.width, stream.height,
                stream.dist[0] if n > 0 else 0.0, stream.dist[1] if n > 0 else 0.0,
                stream.dist[2] if n > 0 else 0.0, stream.dist[3] if n > 0 else 0.0,
                stream.dist[4] if n > 4 else 0.0,
            )
        raise Error("look_at: stream '" + stream.name + "' is model '" + stream.model + "', not fisheye or pinhole")

    def scaled(self, width: Int, height: Int) raises -> LookLens:
        """The same lens in a mode of another size and the same shape (see the header: same field assumed)."""
        if width <= 0 or height <= 0 or self.width <= 0 or self.height <= 0:
            raise Error("look_at: a lens is scaled between two image sizes")
        if width * self.height != height * self.width:
            raise Error(
                "look_at: " + String(width) + "x" + String(height) + " is not the shape of " + String(self.width)
                + "x" + String(self.height)
            )
        var s = Float64(width) / Float64(self.width)
        var out = self
        out.fx = self.fx * s
        out.fy = self.fy * s
        # a pixel's centre is at its index + 0.5 from the image's edge, in both sizes
        out.cx = (self.cx + 0.5) * s - 0.5
        out.cy = (self.cy + 0.5) * s - 0.5
        out.width = width
        out.height = height
        return out


def pixel_bearing(lens: LookLens, u: Float64, v: Float64) -> Bearing:
    """Where pixel (u, v) is, relative to the head. Any pixel answers, also one off the image's edge."""
    var xp = (u - lens.cx) / lens.fx
    var yp = (v - lens.cy) / lens.fy
    # the ray in the camera's frame: x to the right, y down, z ahead
    var x = xp
    var y = yp
    var z = 1.0
    if lens.fisheye:
        var thd = sqrt(xp * xp + yp * yp)
        if thd < 1.0e-12:
            return Bearing(0.0, 0.0)
        # theta_d = theta (1 + k1 theta^2 + ...) solved for theta from theta = theta_d: the lens is near that
        var th = thd
        for _ in range(30):
            var t2 = th * th
            var f = th * (1.0 + t2 * (lens.d0 + t2 * (lens.d1 + t2 * (lens.d2 + t2 * lens.d3)))) - thd
            var df = 1.0 + t2 * (3.0 * lens.d0 + t2 * (5.0 * lens.d1 + t2 * (7.0 * lens.d2 + t2 * 9.0 * lens.d3)))
            var step = f / df
            th -= step
            if abs(step) < 1.0e-14:
                break
        x = sin(th) * xp / thd
        y = sin(th) * yp / thd
        z = cos(th)
    else:
        # OpenCV's undistortPoints: the distortion is taken off a little better at each pass
        for _ in range(20):
            var r2 = x * x + y * y
            var radial = 1.0 + r2 * (lens.d0 + r2 * (lens.d1 + r2 * lens.d4))
            var dx = 2.0 * lens.d2 * x * y + lens.d3 * (r2 + 2.0 * x * x)
            var dy = lens.d2 * (r2 + 2.0 * y * y) + 2.0 * lens.d3 * x * y
            x = (xp - dx) / radial
            y = (yp - dy) / radial
    return Bearing(atan2(-x, z), atan2(-y, sqrt(x * x + z * z)))


def box_head_pixel(x0: Float64, y0: Float64, x1: Float64, y1: Float64, part: Float64 = 0.2) -> Tuple[Float64, Float64]:
    """Where to aim in a person's box (left, top, right, bottom): the middle of its top `part`, the head
    and not the chest."""
    return ((x0 + x1) / 2.0, y0 + (y1 - y0) * part / 2.0)


struct LookLimits(Copyable, ImplicitlyCopyable, Movable):
    """How far the head may be sent, and how small an error is left alone."""

    var pan_lo: Float64
    var pan_hi: Float64
    var tilt_lo: Float64
    var tilt_hi: Float64
    var dead_zone: Float64
    """No goal is given while both axes are within this of where they would be sent."""
    var pan_min_steps: Int
    """The servos' own limits, as `PanTiltNeck` reads them. A goal never leaves them."""
    var pan_max_steps: Int
    var tilt_min_steps: Int
    var tilt_max_steps: Int

    def __init__(
        out self, pan_lo: Float64 = -56.0 * DEG, pan_hi: Float64 = 56.0 * DEG, tilt_lo: Float64 = -20.0 * DEG,
        tilt_hi: Float64 = 0.0, dead_zone: Float64 = 7.0 * DEG,
    ):
        """The range the neck has been driven over (the tour's sweeps), and a dead zone of 7 degrees."""
        self.pan_lo = pan_lo
        self.pan_hi = pan_hi
        self.tilt_lo = tilt_lo
        self.tilt_hi = tilt_hi
        self.dead_zone = dead_zone
        self.pan_min_steps = 0
        self.pan_max_steps = 4095
        self.tilt_min_steps = 0
        self.tilt_max_steps = 4095

    def within_servo(self, pan_min: Int, pan_max: Int, tilt_min: Int, tilt_max: Int) -> LookLimits:
        """The same limits, and the servos' own in steps (`neck.pan_min`, `neck.pan_max`, ...)."""
        var out = self
        out.pan_min_steps = pan_min
        out.pan_max_steps = pan_max
        out.tilt_min_steps = tilt_min
        out.tilt_max_steps = tilt_max
        return out


@fieldwise_init
struct NeckGoal(Copyable, ImplicitlyCopyable, Movable):
    """What to give `PanTiltNeck.goto`, and whether to give it."""

    var move: Bool
    """False inside the dead zone: the steps are then the ones the head is at."""
    var pan_steps: Int
    var tilt_steps: Int
    var pan: Float64
    """The angles the head would be sent to, clamped, whether it moves or not."""
    var tilt: Float64
    var pan_error: Float64
    """Those angles less where the head is: what a move would turn it by."""
    var tilt_error: Float64
    var clamped: Bool
    """The target is outside the limits: the goal is the nearest the head may go."""


def _goal(
    chain: NeckChain, pan_steps: Int, tilt_steps: Int, pan_want: Float64, tilt_want: Float64, limits: LookLimits,
    hold_tilt: Bool,
) -> NeckGoal:
    var pan0 = chain.pan_of(pan_steps)
    var tilt0 = chain.tilt_of(tilt_steps)
    var clamped = False

    var pan = _clamp(pan_want, limits.pan_lo, limits.pan_hi)
    var ps = chain.pan_steps(pan)
    if ps < limits.pan_min_steps or ps > limits.pan_max_steps:
        ps = min(max(ps, limits.pan_min_steps), limits.pan_max_steps)
        pan = chain.pan_of(ps)
    if abs(pan - pan_want) > 1.0e-9:
        clamped = True

    var tilt = tilt0
    var ts = tilt_steps
    if not hold_tilt:
        tilt = _clamp(tilt_want, limits.tilt_lo, limits.tilt_hi)
        ts = chain.tilt_steps(tilt)
        if ts < limits.tilt_min_steps or ts > limits.tilt_max_steps:
            ts = min(max(ts, limits.tilt_min_steps), limits.tilt_max_steps)
            tilt = chain.tilt_of(ts)
        if abs(tilt - tilt_want) > 1.0e-9:
            clamped = True

    var move = abs(pan - pan0) > limits.dead_zone or abs(tilt - tilt0) > limits.dead_zone
    if not move:
        ps = pan_steps
        ts = tilt_steps
    return NeckGoal(move, ps, ts, pan, tilt, pan - pan0, tilt - tilt0, clamped)


def look_at(chain: NeckChain, pan_steps: Int, tilt_steps: Int, target: Bearing, limits: LookLimits = LookLimits()) -> NeckGoal:
    """The goal that brings `target` straight ahead, from the neck's present reading in steps.

    Exact for the two turns, at any pan and tilt: a target seen to the left of a head that looks down is not
    reached by adding the two angles. The few centimetres between the axes and the camera are not counted.
    """
    var pan0 = chain.pan_of(pan_steps)
    var tilt0 = chain.tilt_of(tilt_steps)
    # the target in the head's frame: x ahead, y to the left, z up
    var ce = cos(target.el)
    var hx = ce * cos(target.az)
    var hy = ce * sin(target.az)
    var hz = sin(target.el)
    # undo the tilt (looking up lifts what is ahead); the pan is then a turn about the vertical
    var ct = cos(tilt0)
    var st = sin(tilt0)
    var bx = ct * hx - st * hz
    var bz = st * hx + ct * hz
    var pan_want = _wrap(pan0 + atan2(hy, bx))
    var tilt_want = atan2(bz, sqrt(bx * bx + hy * hy))
    return _goal(chain, pan_steps, tilt_steps, pan_want, tilt_want, limits, False)


def turn_to(chain: NeckChain, pan_steps: Int, tilt_steps: Int, azimuth: Float64, limits: LookLimits = LookLimits()) -> NeckGoal:
    """The goal that turns the head toward an azimuth alone (a microphone array's), the tilt left as it is.

    `tilt_steps` comes back unchanged, also when the head stands outside the tilt limits. The azimuth is
    measured in the head's own plane, which leans with the tilt: that is counted.
    """
    var pan0 = chain.pan_of(pan_steps)
    var tilt0 = chain.tilt_of(tilt_steps)
    var pan_want = _wrap(pan0 + atan2(sin(azimuth), cos(tilt0) * cos(azimuth)))
    return _goal(chain, pan_steps, tilt_steps, pan_want, tilt0, limits, True)
