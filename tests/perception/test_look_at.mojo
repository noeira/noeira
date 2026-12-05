"""Looking at a pixel or along a bearing: the lens against an independent projection, the goal against
numbers worked by hand and against the head's axes written another way, and every clamp and dead zone.

    pixi run mojo run -I . tests/perception/test_look_at.mojo

The neck is the head's own (4096 steps a turn, zeros at 2047, the pan servo counting to the right), so a
step is 0.0879 degree: 30 degrees are 341 steps, 56 are 637, 10 are 114, 20 are 228.
"""

from std.math import asin, atan2, cos, pi, sin, sqrt
from std.testing import TestSuite, assert_equal, assert_false, assert_raises, assert_true

from noeira.perception.look_at import (
    DEG, Bearing, LookLens, LookLimits, azimuth_gap, box_head_pixel, look_at, pixel_bearing, turn_to,
)
from noeira.perception.tour_log import NeckChain, TourStream
from noeira.vision.fisheye import FisheyeLens

comptime ZERO = 2047


def near(a: Float64, b: Float64, tol: Float64 = 1.0e-9) -> Bool:
    return abs(a - b) <= tol


def head_neck() -> NeckChain:
    return NeckChain(0.014, 0.097, 4096, ZERO, ZERO, -1, 1, "test")


def left_lens() -> LookLens:
    """The interim head's left camera at 2048 x 1536."""
    return LookLens.fisheye_lens(
        870.2323402935766, 870.2104406605753, 1082.4024680617954, 740.6878931207978, 2048, 1536,
        0.04549409236176952, -0.03334244871710721, 0.005955585097086564, -0.0013186152593707642,
    )


def camera_ray(b: Bearing) -> Tuple[Float64, Float64]:
    """The ray (a, b, 1) of a camera that looks where the head looks: x to the right, y down."""
    var hx = cos(b.el) * cos(b.az)
    var hy = cos(b.el) * sin(b.az)
    var hz = sin(b.el)
    return (-hy / hx, -hz / hx)


def seen_from(pan: Float64, tilt: Float64, dx: Float64, dy: Float64, dz: Float64) -> Bearing:
    """Where a direction of the room is for a head at (pan, tilt), from the head's three axes."""
    var fx = cos(tilt) * cos(pan)
    var fy = cos(tilt) * sin(pan)
    var fz = sin(tilt)
    var lx = -sin(pan)
    var ly = cos(pan)
    var ux = -sin(tilt) * cos(pan)
    var uy = -sin(tilt) * sin(pan)
    var uz = cos(tilt)
    var ahead = dx * fx + dy * fy + dz * fz
    var left = dx * lx + dy * ly
    var up = dx * ux + dy * uy + dz * uz
    return Bearing(atan2(left, ahead), asin(up))


# ═══════════════════════════════════════════════════════════════════════════
# The lens
# ═══════════════════════════════════════════════════════════════════════════


def test_the_centre_is_straight_ahead() raises:
    var lens = left_lens()
    var b = pixel_bearing(lens, lens.cx, lens.cy)
    assert_true(near(b.az, 0.0) and near(b.el, 0.0))


def test_left_and_up_are_positive() raises:
    var lens = left_lens()
    var b = pixel_bearing(lens, lens.cx - 300.0, lens.cy - 200.0)
    assert_true(b.az > 0.0, "a pixel left of the centre is to the left")
    assert_true(b.el > 0.0, "a pixel above the centre is up")
    # near the axis the lens gives its focal length in pixels per radian
    var c = pixel_bearing(lens, lens.cx + 10.0, lens.cy)
    assert_true(near(c.az, -10.0 / lens.fx, 1.0e-5))


def test_a_fisheye_pixel_against_the_vision_lens() raises:
    var lens = left_lens()
    var oracle = FisheyeLens(lens.fx, lens.fy, lens.cx, lens.cy, lens.d0, lens.d1, lens.d2, lens.d3, 2048, 1536)
    var cases: List[Bearing] = [
        Bearing(40.0 * DEG, 15.0 * DEG), Bearing(-62.0 * DEG, -5.0 * DEG), Bearing(3.0 * DEG, -38.0 * DEG),
        Bearing(-20.0 * DEG, 30.0 * DEG), Bearing(70.0 * DEG, 0.0),
    ]
    for i in range(len(cases)):
        var ray = camera_ray(cases[i])
        var px = oracle.project(ray[0], ray[1])
        var b = pixel_bearing(lens, px[0], px[1])
        assert_true(near(b.az, cases[i].az), "azimuth of case " + String(i))
        assert_true(near(b.el, cases[i].el), "elevation of case " + String(i))
    # 40 degrees to the left and 15 up is left of and above the centre
    var first = camera_ray(cases[0])
    var at = oracle.project(first[0], first[1])
    assert_true(at[0] < lens.cx and at[1] < lens.cy)


def test_a_pinhole_pixel_with_distortion() raises:
    var k1 = 0.05
    var k2 = -0.02
    var p1 = 0.001
    var p2 = -0.0005
    var k3 = 0.003
    var lens = LookLens.pinhole(600.0, 601.0, 640.0, 400.0, 1280, 800, k1, k2, p1, p2, k3)
    var want = Bearing(-25.0 * DEG, -10.0 * DEG)
    var ray = camera_ray(want)
    var x = ray[0]
    var y = ray[1]
    var r2 = x * x + y * y
    var radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
    var xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
    var yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
    var b = pixel_bearing(lens, 600.0 * xd + 640.0, 601.0 * yd + 400.0)
    assert_true(near(b.az, want.az) and near(b.el, want.el))
    # an ideal pinhole: a pixel fx to the right of the centre is 45 degrees to the right
    var ideal = LookLens.pinhole(600.0, 600.0, 640.0, 400.0, 1280, 800)
    assert_true(near(pixel_bearing(ideal, 1240.0, 400.0).az, -45.0 * DEG))
    assert_true(near(pixel_bearing(ideal, 640.0, -200.0).el, 45.0 * DEG))


def test_a_scaled_lens_sees_the_same_bearing() raises:
    var lens = left_lens()
    var small = lens.scaled(1280, 960)
    assert_true(near(small.fx, lens.fx * 0.625) and near(small.fy, lens.fy * 0.625))
    assert_equal(small.width, 1280)
    assert_equal(small.height, 960)
    var u = 311.0
    var v = 1207.0
    var a = pixel_bearing(lens, u, v)
    var b = pixel_bearing(small, (u + 0.5) * 0.625 - 0.5, (v + 0.5) * 0.625 - 0.5)
    assert_true(near(a.az, b.az, 1.0e-12) and near(a.el, b.el, 1.0e-12))
    with assert_raises():
        _ = lens.scaled(1280, 800)
    with assert_raises():
        _ = lens.scaled(0, 0)


def test_the_lens_of_a_stream() raises:
    var st = TourStream("color_left", "color", 2048, 1536, 3)
    st.model = "fisheye"
    st.fx = 870.2323402935766
    st.fy = 870.2104406605753
    st.cx = 1082.4024680617954
    st.cy = 740.6878931207978
    st.dist = [0.04549409236176952, -0.03334244871710721, 0.005955585097086564, -0.0013186152593707642]
    var lens = LookLens.of_stream(st)
    var a = pixel_bearing(lens, 400.0, 300.0)
    var b = pixel_bearing(left_lens(), 400.0, 300.0)
    assert_true(lens.fisheye and near(a.az, b.az, 0.0) and near(a.el, b.el, 0.0))

    var pin = TourStream("color", "color", 1280, 800, 3)
    pin.model = "pinhole"
    pin.fx = 600.0
    pin.fy = 600.0
    pin.cx = 640.0
    pin.cy = 400.0
    var p = LookLens.of_stream(pin)
    assert_false(p.fisheye)
    assert_true(near(pixel_bearing(p, 1240.0, 400.0).az, -45.0 * DEG))

    var none = TourStream("color", "color", 1280, 800, 3)
    with assert_raises():
        _ = LookLens.of_stream(none)
    pin.model = "equirectangular"
    with assert_raises():
        _ = LookLens.of_stream(pin)
    st.dist = [0.1, 0.2]
    with assert_raises():
        _ = LookLens.of_stream(st)


def test_the_aim_in_a_box_is_the_middle_of_its_top_fifth() raises:
    var aim = box_head_pixel(100.0, 200.0, 300.0, 700.0)
    assert_true(near(aim[0], 200.0) and near(aim[1], 250.0))
    var third = box_head_pixel(100.0, 200.0, 300.0, 800.0, 1.0 / 3.0)
    assert_true(near(third[1], 300.0))


def test_the_gap_between_two_azimuths_goes_the_short_way() raises:
    assert_true(near(azimuth_gap(10.0 * DEG, -15.0 * DEG), 25.0 * DEG))
    assert_true(near(azimuth_gap(170.0 * DEG, -170.0 * DEG), 20.0 * DEG))
    assert_true(near(azimuth_gap(-3.0, -3.0 + 2.0 * pi), 0.0))


# ═══════════════════════════════════════════════════════════════════════════
# The goal
# ═══════════════════════════════════════════════════════════════════════════


def test_a_goal_in_steps_by_hand() raises:
    # from straight ahead: 30 degrees to the left and 10 down
    var g = look_at(head_neck(), ZERO, ZERO, Bearing(30.0 * DEG, -10.0 * DEG))
    assert_true(g.move)
    assert_false(g.clamped)
    assert_equal(g.pan_steps, ZERO - 341)     # the pan servo counts to the right
    assert_equal(g.tilt_steps, ZERO - 114)
    assert_true(near(g.pan, 30.0 * DEG) and near(g.tilt, -10.0 * DEG))
    assert_true(near(g.pan_error, 30.0 * DEG) and near(g.tilt_error, -10.0 * DEG))


def test_a_goal_from_where_the_head_is() raises:
    var neck = head_neck()
    # the head 40 degrees to the left: something 40 degrees to its right is straight ahead of the body
    var a = look_at(neck, neck.pan_steps(40.0 * DEG), ZERO, Bearing(-40.0 * DEG, 0.0))
    assert_equal(a.pan_steps, ZERO)
    assert_equal(a.tilt_steps, ZERO)
    # the head looking 20 degrees down: something 20 degrees above its axis is level
    var b = look_at(neck, ZERO, neck.tilt_steps(-20.0 * DEG), Bearing(0.0, 20.0 * DEG))
    assert_true(b.move)
    assert_equal(b.pan_steps, ZERO)
    assert_equal(b.tilt_steps, ZERO)


def test_the_goal_brings_a_point_of_the_room_ahead() raises:
    var neck = head_neck()
    var wide = LookLimits(-pi, pi, -1.5, 1.5, 0.0)
    # (head pan, head tilt, target pan, target tilt) in degrees: where the head is, where the thing is
    var cases: List[List[Float64]] = [
        [20.0, -15.0, 50.0, -3.0], [-35.0, -20.0, 10.0, -12.0], [0.0, -20.0, 55.0, 0.0], [50.0, 0.0, -50.0, -19.0],
        [-10.0, 10.0, 30.0, -40.0],
    ]
    for i in range(len(cases)):
        var ps = neck.pan_steps(cases[i][0] * DEG)
        var ts = neck.tilt_steps(cases[i][1] * DEG)
        var p = cases[i][2] * DEG
        var t = cases[i][3] * DEG
        var dx = cos(t) * cos(p)
        var dy = cos(t) * sin(p)
        var dz = sin(t)
        var seen = seen_from(neck.pan_of(ps), neck.tilt_of(ts), dx, dy, dz)
        var g = look_at(neck, ps, ts, seen, wide)
        assert_true(near(g.pan, p) and near(g.tilt, t), "case " + String(i))
        # and from there it is straight ahead, within the half step the goal is rounded to
        var after = seen_from(neck.pan_of(g.pan_steps), neck.tilt_of(g.tilt_steps), dx, dy, dz)
        assert_true(abs(after.az) < 0.06 * DEG and abs(after.el) < 0.06 * DEG, "case " + String(i) + " after the move")
    # a head looking down that sees something to its left: adding the two angles would be wrong
    var down = neck.tilt_steps(-20.0 * DEG)
    var g = look_at(neck, ZERO, down, Bearing(50.0 * DEG, 0.0), wide)
    assert_true(g.pan > 51.0 * DEG and g.tilt > -14.0 * DEG and g.tilt < -12.0 * DEG)


def test_a_target_outside_the_range_is_clamped() raises:
    var neck = head_neck()
    var g = look_at(neck, ZERO, ZERO, Bearing(80.0 * DEG, 10.0 * DEG))
    assert_true(g.move and g.clamped)
    assert_equal(g.pan_steps, ZERO - 637)     # 56 degrees to the left
    assert_equal(g.tilt_steps, ZERO)          # never above level
    var h = look_at(neck, ZERO, ZERO, Bearing(-80.0 * DEG, -45.0 * DEG))
    assert_true(h.move and h.clamped)
    assert_equal(h.pan_steps, ZERO + 637)
    assert_true(near(h.tilt, -20.0 * DEG))
    assert_equal(h.tilt_steps, ZERO - 228)
    # behind the body, on its left (170 degrees to the right of a head that looks 30 to the right): the
    # left edge is the nearer one, though the head came from the right
    var b = look_at(neck, neck.pan_steps(-30.0 * DEG), ZERO, Bearing(-170.0 * DEG, 0.0))
    assert_equal(b.pan_steps, ZERO - 637)
    var c = look_at(neck, neck.pan_steps(-30.0 * DEG), ZERO, Bearing(-100.0 * DEG, 0.0))
    assert_equal(c.pan_steps, ZERO + 637)


def test_the_servos_limits_come_before_the_angles() raises:
    var neck = head_neck()
    var limits = LookLimits().within_servo(1800, 2600, 1900, 2000)
    var g = look_at(neck, ZERO, 1950, Bearing(50.0 * DEG, -15.0 * DEG), limits)
    assert_true(g.move and g.clamped)
    assert_equal(g.pan_steps, 1800)
    assert_true(near(g.pan, neck.pan_of(1800)))
    assert_true(g.tilt_steps >= 1900 and g.tilt_steps <= 2000)
    var h = look_at(neck, ZERO, 1950, Bearing(-55.0 * DEG, 0.0), limits)
    assert_equal(h.pan_steps, 2600)
    # every goal of a sweep of targets stays inside both
    for az in range(-180, 181, 15):
        for el in range(-80, 81, 20):
            var s = look_at(neck, 2300, 1950, Bearing(Float64(az) * DEG, Float64(el) * DEG), limits)
            assert_true(s.pan_steps >= 1800 and s.pan_steps <= 2600)
            assert_true(s.tilt_steps >= 1900 and s.tilt_steps <= 2000)
            assert_true(s.pan >= -56.0 * DEG - 1.0e-12 and s.pan <= 56.0 * DEG + 1.0e-12)


def test_inside_the_dead_zone_nothing_moves() raises:
    var neck = head_neck()
    var here = neck.pan_steps(12.0 * DEG)
    var low = neck.tilt_steps(-8.0 * DEG)
    var g = look_at(neck, here, low, Bearing(5.0 * DEG, 3.0 * DEG))
    assert_false(g.move)
    assert_equal(g.pan_steps, here)
    assert_equal(g.tilt_steps, low)
    assert_true(abs(g.pan_error) > 4.0 * DEG and abs(g.pan_error) < 6.0 * DEG)
    # past it on one axis, both are sent
    var m = look_at(neck, here, low, Bearing(9.0 * DEG, 3.0 * DEG))
    assert_true(m.move)
    assert_true(m.pan_steps != here and m.tilt_steps != low)
    var t = look_at(neck, here, low, Bearing(0.0, -9.0 * DEG))
    assert_true(t.move)
    # a wider zone, for a second move in one utterance
    var wide = LookLimits()
    wide.dead_zone = 20.0 * DEG
    assert_false(look_at(neck, here, low, Bearing(15.0 * DEG, 0.0), wide).move)
    assert_true(look_at(neck, here, low, Bearing(25.0 * DEG, 0.0), wide).move)


def test_at_the_edge_a_target_beyond_it_moves_nothing() raises:
    var neck = head_neck()
    var edge = neck.pan_steps(56.0 * DEG)
    var g = look_at(neck, edge, ZERO, Bearing(40.0 * DEG, 0.0))
    assert_false(g.move)
    assert_true(g.clamped)
    assert_equal(g.pan_steps, edge)


def test_turning_to_an_azimuth_leaves_the_tilt() raises:
    var neck = head_neck()
    var g = turn_to(neck, ZERO, ZERO, 30.0 * DEG)
    assert_true(g.move)
    assert_equal(g.pan_steps, ZERO - 341)
    assert_equal(g.tilt_steps, ZERO)
    # the tilt comes back as read, also from outside the range
    var up = neck.tilt_steps(12.0 * DEG)
    var h = turn_to(neck, ZERO, up, -30.0 * DEG)
    assert_equal(h.tilt_steps, up)
    assert_true(h.move and h.pan < -30.0 * DEG and h.pan > -31.0 * DEG)
    assert_equal(h.pan_steps, neck.pan_steps(h.pan))
    assert_true(near(h.tilt_error, 0.0))
    # inside the dead zone, and clamped
    assert_false(turn_to(neck, ZERO, ZERO, 6.0 * DEG).move)
    var far = turn_to(neck, ZERO, ZERO, 120.0 * DEG)
    assert_true(far.move and far.clamped)
    assert_equal(far.pan_steps, ZERO - 637)
    # a head looking down: the azimuth is in its leaning plane, the turn about the vertical is a little more
    var down = neck.tilt_steps(-20.0 * DEG)
    var wide = LookLimits(-pi, pi, -1.5, 1.5, 0.0)
    var d = turn_to(neck, ZERO, down, 60.0 * DEG, wide)
    assert_true(near(d.pan, atan2(sin(60.0 * DEG), cos(neck.tilt_of(down)) * cos(60.0 * DEG))))
    assert_true(d.pan > 61.0 * DEG and d.pan < 62.0 * DEG)
    # and it is the pan of `look_at` for something level with the head's axis there
    var same = look_at(neck, ZERO, down, Bearing(60.0 * DEG, 0.0), wide)
    assert_true(near(d.pan, same.pan))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
