"""The tour log: what is written is read back, the camera pose against numbers from an
independent computation, and every way a tour can be unusable named by the checker.

    pixi run mojo run -I . tests/perception/test_tour_log.mojo

The fixture is a small complete tour: four memory stations on a 1 m square, each at two
opposite headings, ten views per placement; one held-out station at its centre, at the two
other headings, eight views each. Two 32 x 24 colour streams 95 mm apart.

Depth (format 2) has its own small tour: a colour stream, the depth as measured and the depth
resampled into colour's image, all three of one device.

Gravity has the first fixture again on a stand that leans differently at each placement, read by an
accelerometer with an offset: the true poses are known, and the servos alone do not give them.
"""

from std.math import atan2, cos, pi, sin, sqrt
from std.os import getenv
from std.testing import TestSuite, assert_equal, assert_raises, assert_true
from std.time import perf_counter_ns

from noeira.io.fileio import read_file_bytes, remove_file
from noeira.io.png import save_png, save_png_grey16
from noeira.perception.pose_memory import PoseMemory, RefPose
from noeira.perception.tour_log import (
    KIND_SWEEP, NeckChain, StreamStamp, Tour, TourFrame, TourLimits, TourPlacement, TourSession, TourStream,
    TourSweep, TourTransform, check_tour, create_tour, read_tour, resume_tour, tour_camera_pose, tour_pose, tour_views,
    void_placement,
)

comptime W = 32
comptime H = 24
comptime G = 9.81


def rad(deg: Float64) -> Float64:
    return deg * pi / 180.0


def close(a: Float64, b: Float64, tol: Float64 = 1.0e-12) -> Bool:
    return abs(a - b) <= tol * max(1.0, max(abs(a), abs(b)))


def fresh_dir(tag: String) -> String:
    return getenv("TMPDIR", "/tmp") + "/noeira_tour_log_" + tag + "_" + String(perf_counter_ns())


def picture(seed: Int) -> List[UInt8]:
    var px = List[UInt8]()
    for i in range(W * H * 3):
        px.append(UInt8((i * 7 + seed * 31 + (i // 5) * seed) % 256))
    return px^


def make_session() -> TourSession:
    var s = TourSession()
    s.date = "2026-12-03"
    s.room = "test room"
    s.operator = "test"
    s.stand = "a box, height from the floor to the neck's base"
    s.room_frame = "origin at a corner; x along the long wall"
    s.clock = "CLOCK_REALTIME"
    for side in range(2):
        var st = TourStream(String("color_left") if side == 0 else String("color_right"), "color", W, H, 3)
        st.rate_hz = 30.0
        st.pixel_format = "MJPG"
        st.device = "test camera " + String(side)
        st.model = "fisheye"
        st.fx = 277.0651676702381
        st.fy = 276.8260365968215
        st.cx = 317.68999154400126
        st.cy = 257.0689880889907
        st.dist = [0.042650588499554026, -0.03657081959694618, 0.02219351211116447, -0.007047267919820604]
        st.mount_x = 0.03985
        st.mount_y = 0.0475 if side == 0 else -0.0475
        st.mount_z = 0.034
        s.streams.append(st^)
    s.neck = NeckChain(0.014, 0.097, 4096, 2048, 2100, 1, -1, "a drawing, revision 3")
    var pans: List[Float64] = [rad(-60.0), rad(-30.0), 0.0, rad(30.0), rad(60.0)]
    var tilts: List[Float64] = [0.0, rad(-20.0)]
    s.sweeps.append(TourSweep("memory", pans^, tilts^))
    var hp: List[Float64] = [rad(-45.0), rad(-15.0), rad(15.0), rad(45.0)]
    var ht: List[Float64] = [0.0, rad(-10.0)]
    s.sweeps.append(TourSweep("held_out", hp^, ht^))
    s.headings_per_station = 2
    s.set("exposure", "fixed, 8 ms")
    s.set("focus", "locked")
    return s^


def steps_of(angle: Float64, zero: Int, sign: Int) -> Int:
    var n = angle * 4096.0 / (2.0 * pi)
    var r = Int(n + 0.5) if n >= 0.0 else -Int(-n + 0.5)
    return zero + sign * r


def write_tour(dir: String, with_acc: Bool = True) raises -> Int:
    """The fixture; returns the number of frames written."""
    var session = make_session()
    var w = create_tour(dir, session)
    var t = 1_700_000_000_000_000_000
    var n = 0
    # (x, y, role, headings in degrees)
    var xs: List[Float64] = [0.5, 1.5, 0.5, 1.5, 1.0]
    var ys: List[Float64] = [0.5, 0.5, 1.5, 1.5, 1.0]
    for st in range(5):
        var held = st == 4
        var role = String("held_out") if held else String("memory")
        var sw = session.sweep_of(role)
        for hd in range(2):
            var yaw = rad(90.0 + 180.0 * Float64(hd)) if held else rad(180.0 * Float64(hd))
            var p = w.add_placement(TourPlacement("s" + String(st), role, "static", xs[st], ys[st], yaw, 1.0))
            for b in range(len(session.sweeps[sw].tilts)):
                for a in range(len(session.sweeps[sw].pans)):
                    t += 1_500_000_000
                    var f = TourFrame(p, KIND_SWEEP, t)
                    f.pan_cmd = session.sweeps[sw].pans[a]
                    f.tilt_cmd = session.sweeps[sw].tilts[b]
                    f.read_neck(session.neck, steps_of(f.pan_cmd, 2048, 1), steps_of(f.tilt_cmd, 2100, -1), t - 2_000_000)
                    f.settled = True
                    if with_acc:
                        f.acc_x = G * sin(f.tilt)
                        f.acc_z = G * cos(f.tilt)
                        f.acc_std = 0.02
                        f.acc_n = 30
                        f.gyro_z = 0.001
                    f.stamps.append(StreamStamp(t, Float64(n) * 33333.0, -1.0, 8000.0, 1.0))
                    f.stamps.append(StreamStamp(t + 5_000_000, Float64(n) * 33333.0 + 5000.0, -1.0, 8000.0, 1.0))
                    w.log_neck(t - 2_000_000, f.pan_steps, f.tilt_steps, f.pan_cmd, f.tilt_cmd)
                    if with_acc:
                        w.log_imu(t - 1_000_000, Float64(n), "acc", f.acc_x, 0.0, f.acc_z, 31.5)
                    w.save_image(w.next_frame, 0, picture(2 * n))
                    w.save_image(w.next_frame, 1, picture(2 * n + 1))
                    assert_equal(w.add_frame(f^), n)
                    n += 1
    return n


def test_camera_pose_matches_an_independent_computation() raises:
    # expected values: rotation matrices in numpy, Rz(yaw + pan) @ (axis + Ry(-tilt) @ mount)
    var neck = NeckChain(0.014, 0.097)
    var left = TourStream("a", "color", W, H, 3)
    left.mount_x = 0.040
    left.mount_y = 0.0475
    left.mount_z = 0.034
    var p1 = tour_camera_pose(TourPlacement("s", "memory", "static", 1.0, 2.0, rad(90.0), 1.0), neck, left, rad(30.0), rad(20.0))
    assert_true(close(p1.x, 0.9388842833410573) and close(p1.y, 2.0108555263942725) and close(p1.z, 1.1426303548397476))
    assert_true(close(p1.yaw, 2.0943951023931953) and close(p1.pitch, 0.3490658503988659))
    var right = TourStream("b", "color", W, H, 3)
    right.mount_x = 0.03985
    right.mount_y = -0.0475
    right.mount_z = 0.034
    var p2 = tour_camera_pose(TourPlacement("s", "memory", "static", -0.5, 3.25, rad(-170.0), 1.1), neck, right, rad(-45.0), rad(-20.0))
    assert_true(close(p2.x, -0.5244234914626454) and close(p2.y, 3.325088305797714) and close(p2.z, 1.2153200463951932))
    # -170 - 45 = -215 degrees, wrapped to +145
    assert_true(close(p2.yaw, 2.530727415391778) and close(p2.pitch, -0.3490658503988659))
    print("  pose: two cases equal to the matrix computation, the heading wrapped")


def test_neck_steps_become_angles_with_the_servos_signs() raises:
    var neck = NeckChain(0.0, 0.0, 4096, 2048, 2100, 1, -1, "")
    assert_true(close(neck.pan_of(2048 + 1024), pi / 2.0))
    assert_true(close(neck.pan_of(2048 - 512), -pi / 4.0))
    # the tilt servo counts DOWN as the head looks up
    assert_true(close(neck.tilt_of(2100 - 1024), pi / 2.0))
    assert_true(close(neck.tilt_of(2100), 0.0))
    # the count to command is the inverse, on every step of both servos' travel
    assert_equal(neck.pan_steps(pi / 2.0), 2048 + 1024)
    assert_equal(neck.tilt_steps(pi / 2.0), 2100 - 1024)
    for st in range(1300, 2800):
        assert_equal(neck.pan_steps(neck.pan_of(st)), st)
        assert_equal(neck.tilt_steps(neck.tilt_of(st)), st)
    # an angle between two steps goes to the nearer one, on both sides of zero
    var one = 2.0 * pi / 4096.0
    assert_equal(neck.pan_steps(0.6 * one), 2049)
    assert_equal(neck.pan_steps(-0.6 * one), 2047)
    assert_equal(neck.pan_steps(0.4 * one), 2048)
    assert_equal(neck.pan_steps(-0.4 * one), 2048)
    # a head whose pan servo counts to the RIGHT and whose tilt servo counts up, zero at 2047
    var head = NeckChain(0.014, 0.097, 4096, 2047, 2047, -1, 1, "")
    assert_equal(head.pan_steps(rad(56.0)), 2047 - 637)
    assert_equal(head.pan_steps(rad(-56.0)), 2047 + 637)
    assert_equal(head.tilt_steps(rad(-20.0)), 2047 - 228)
    assert_true(close(head.pan_of(2047 - 637), rad(56.0), 1.0e-3) and head.pan_of(1500) > 0.0 and head.tilt_of(1500) < 0.0)


def test_what_is_written_is_read_back() raises:
    var dir = fresh_dir("round")
    var n = write_tour(dir)
    assert_equal(n, 96)
    var tour = read_tour(dir)
    var want = make_session()
    assert_equal(tour.session.format, 2)
    assert_equal(tour.session.date, want.date)
    assert_equal(tour.session.stand, want.stand)
    assert_equal(tour.session.room_frame, want.room_frame)
    assert_equal(tour.session.headings_per_station, 2)
    assert_equal(len(tour.session.streams), 2)
    for s in range(2):
        assert_equal(tour.session.streams[s].name, want.streams[s].name)
        assert_true(tour.session.streams[s].model == "fisheye")
        assert_equal(tour.session.streams[s].width, W)
        assert_true(close(tour.session.streams[s].fx, want.streams[s].fx) and close(tour.session.streams[s].cy, want.streams[s].cy))
        assert_equal(len(tour.session.streams[s].dist), 4)
        for j in range(4):
            assert_true(close(tour.session.streams[s].dist[j], want.streams[s].dist[j]))
        assert_true(close(tour.session.streams[s].mount_y, want.streams[s].mount_y))
    assert_equal(tour.session.neck.tilt_zero, 2100)
    assert_equal(tour.session.neck.tilt_sign, -1)
    assert_true(tour.session.neck.source == "a drawing, revision 3")
    assert_true(close(tour.session.neck.tilt_z, 0.097))
    assert_equal(len(tour.session.sweeps), 2)
    assert_equal(len(tour.session.sweeps[0].pans), 5)
    assert_true(close(tour.session.sweeps[1].tilts[1], rad(-10.0)))
    assert_equal(len(tour.session.setting_keys), 2)
    assert_true(tour.session.setting_keys[1] == "focus")
    assert_true(tour.session.setting_values[0] == "fixed, 8 ms")

    assert_equal(len(tour.placements), 10)
    assert_true(tour.placements[9].station == "s4")
    assert_true(tour.placements[9].role == "held_out")
    assert_true(close(tour.placements[9].base_yaw, rad(270.0)) and close(tour.placements[3].x, 1.5))
    assert_equal(len(tour.frames), 96)
    var f = tour.frames[57].copy()
    assert_equal(f.frame, 57)
    assert_equal(f.placement, 5)
    assert_true(f.kind == "sweep")
    assert_true(f.settled)
    assert_true(close(f.pan_cmd, rad(0.0)) and close(f.tilt_cmd, rad(-20.0)))
    assert_equal(f.tilt_steps, 2100 + 228)
    assert_true(close(f.tilt, -228.0 * 2.0 * pi / 4096.0))
    assert_equal(f.acc_n, 30)
    assert_true(close(f.acc_x, G * sin(f.tilt)) and close(f.gyro_z, 0.001))
    assert_equal(f.stamps[1].t_host_ns - f.stamps[0].t_host_ns, 5_000_000)
    assert_true(close(f.stamps[1].t_device, 57.0 * 33333.0 + 5000.0) and f.stamps[0].t_sensor < 0.0 and close(f.stamps[0].exposure, 8000.0))
    for i in [0, 57, 95]:
        for s in range(2):
            var img = tour.load_image(i, s)
            var px = picture(2 * i + s)
            assert_equal(img.width, W)
            assert_equal(img.channels, 3)
            var same = True
            for k in range(len(px)):
                if img.pixels[k] != px[k]:
                    same = False
            assert_true(same)

    # a tour cut short is continued where its rows stop
    var w = resume_tour(dir)
    assert_equal(w.next_frame, 96)
    assert_equal(w.next_placement, 10)
    var late = TourFrame(9, KIND_SWEEP, tour.frames[95].t_host_ns + 1)
    late.stamps.append(StreamStamp(1, -1.0, -1.0, -1.0, -1.0))
    late.stamps.append(StreamStamp(2, -1.0, -1.0, -1.0, -1.0))
    w.save_image(96, 0, picture(1))
    w.save_image(96, 1, picture(2))
    assert_equal(w.add_frame(late^), 96)
    var again = read_tour(dir)
    assert_equal(len(again.frames), 97)
    assert_equal(again.frames[96].acc_n, 0)
    assert_true(again.frames[96].stamps[0].t_device < 0.0)
    print("  round trip: session, 10 placements, 96 frames, 6 images equal; resumed at frame 96")


def test_a_complete_tour_is_usable() raises:
    var dir = fresh_dir("ok")
    _ = write_tour(dir)
    var rep = check_tour(read_tour(dir), TourLimits(decode_every=7))
    print(" ", rep.summary())
    assert_true(rep.ok())
    assert_equal(rep.frames, 96)
    assert_equal(rep.images, 192)
    assert_equal(rep.decoded, 28)
    assert_equal(rep.views_expected, 96)
    assert_equal(rep.views_found, 96)
    assert_equal(rep.memory_stations, 4)
    assert_equal(rep.gravity_checked, 96)
    # a head with no accelerometer: nothing to compare, and that is not a fault
    var bare = fresh_dir("bare")
    _ = write_tour(bare, False)
    var rep2 = check_tour(read_tour(bare))
    assert_true(rep2.ok())
    assert_equal(rep2.gravity_checked, 0)


def expect_only(dir: String, about: String, fault: Int, also: String = "") raises -> Int:
    """Read the tour, break one thing, and require the checker to name it and nothing unrelated."""
    var tour = read_tour(dir)
    if fault == 0:
        tour.frames[3].settled = False
    elif fault == 1:
        tour.frames[5].t_host_ns = tour.frames[4].t_host_ns
    elif fault == 2:
        tour.frames[20].stamps[1].t_host_ns += 300_000_000
    elif fault == 3:
        tour.frames[30].pan_steps += 40
    elif fault == 4:
        tour.frames[31].pan_steps += 34
        tour.frames[31].pan = tour.session.neck.pan_of(tour.frames[31].pan_steps)
    elif fault == 5:
        tour.frames[40].pan_cmd = 0.1
        tour.frames[40].pan = tour.session.neck.pan_of(steps_of(0.1, 2048, 1))
        tour.frames[40].pan_steps = steps_of(0.1, 2048, 1)
    elif fault == 6:
        tour.placements[1].station = "elsewhere"
    elif fault == 7:
        tour.placements[1].base_yaw = rad(90.0)
    elif fault == 8:
        tour.placements[1].x += 0.5
    elif fault == 9:
        tour.placements[8].x = tour.placements[2].x + 0.03          # 3 cm and 3 degrees away: the same pose
        tour.placements[8].y = tour.placements[2].y
        tour.placements[8].base_yaw = tour.placements[2].base_yaw + rad(3.0)
    elif fault == 10:
        tour.frames[50].acc_x = G * sin(tour.frames[50].tilt + rad(3.0))
        tour.frames[50].acc_z = G * cos(tour.frames[50].tilt + rad(3.0))
    elif fault == 11:
        tour.frames[60].placement = 99
    elif fault == 12:
        tour.placements[4].role = "spare"
    elif fault == 13:
        tour.frames[70].stamps[0].t_device = tour.frames[69].stamps[0].t_device - 1.0
    elif fault == 14:
        tour.frames[12].frame = 13
    var rep = check_tour(tour)
    var named = rep.count(about)
    var others = len(rep.problems) - named
    if also.byte_length() > 0:
        others -= rep.count(also)
    if named == 0 or others != 0:
        print("  fault", fault, "expected", about, "->", rep.summary())
    assert_true(named >= 1)
    assert_equal(others, 0)
    return named


def test_each_fault_is_named() raises:
    var dir = fresh_dir("faults")
    _ = write_tour(dir)
    assert_true(check_tour(read_tour(dir)).ok())
    # a frame taken while moving: named, and its view is then missing from the sweep
    assert_equal(expect_only(dir, "settled", 0, "view"), 1)
    assert_equal(expect_only(dir, "time", 1), 1)
    assert_equal(expect_only(dir, "skew", 2), 1)
    assert_equal(expect_only(dir, "neck", 3), 1)
    assert_equal(expect_only(dir, "neck", 4), 1)
    assert_equal(expect_only(dir, "view", 5), 1)
    # a station split in two: each half has one heading
    assert_equal(expect_only(dir, "heading", 6), 2)
    assert_equal(expect_only(dir, "heading", 7), 1)
    assert_equal(expect_only(dir, "station", 8), 1)
    assert_equal(expect_only(dir, "held_out", 9), 1)
    assert_equal(expect_only(dir, "gravity", 10), 1)
    # a frame of no placement: named, and placement 6 then lacks that view
    assert_equal(expect_only(dir, "frame", 11, "view"), 1)
    # a placement of an unknown role: named, and its station is left with one memory heading
    assert_equal(expect_only(dir, "placement", 12, "heading"), 1)
    assert_equal(expect_only(dir, "time", 13), 1)
    assert_equal(expect_only(dir, "frame", 14), 1)

    # the frame taken while moving leaves exactly its own view missing
    var moving = read_tour(dir)
    moving.frames[3].settled = False
    assert_equal(check_tour(moving).count("view"), 1)
    assert_equal(len(tour_views(moving, 0, "memory").poses), 79)
    # a held-out placement 8 cm from a memory one, or turned 10 degrees from it, is another pose
    for k in range(2):
        var near = read_tour(dir)
        near.placements[8].x = near.placements[2].x + (0.08 if k == 0 else 0.0)
        near.placements[8].y = near.placements[2].y
        near.placements[8].base_yaw = near.placements[2].base_yaw + rad(0.0 if k == 0 else 10.0)
        assert_true(check_tour(near).ok())

    # on disk: a missing picture, and a picture of another size
    var tour = read_tour(dir)
    remove_file(tour.image_path(33, 1))
    var small = List[UInt8]()
    small.resize(16 * 12 * 3, 7)
    save_png(tour.image_path(64, 0), small, 16, 12, 3)
    var files = check_tour(tour)
    assert_equal(files.count("image"), 1)
    assert_equal(len(files.problems), 1)
    assert_equal(files.images, 191)
    var pixels = check_tour(tour, TourLimits(decode_every=1))
    assert_equal(pixels.count("image"), 2)
    assert_equal(pixels.decoded, 191)
    print("  faults: 15 in the tables and 2 on disk, each named, none blamed on anything else")


def test_the_writer_refuses_what_would_break_the_log() raises:
    var dir = fresh_dir("refuse")
    var w = create_tour(dir, make_session())
    with assert_raises():
        _ = create_tour(dir, make_session())                       # the folder already holds a tour
    with assert_raises():
        _ = w.add_placement(TourPlacement("s0", "memory", "static", 0.0, 0.0, 0.0, 1.0, 0.01, 0.01, "near the door, left"))
    var p = w.add_placement(TourPlacement("s0", "memory", "static", 0.0, 0.0, 0.0, 1.0))
    var f = TourFrame(p, KIND_SWEEP, 1000)
    f.stamps.append(StreamStamp(1000, -1.0, -1.0, -1.0, -1.0))
    f.stamps.append(StreamStamp(1001, -1.0, -1.0, -1.0, -1.0))
    with assert_raises():
        _ = w.add_frame(f.copy())                                  # no image on disk yet
    var short = List[UInt8]()
    short.resize(10, 0)
    with assert_raises():
        w.save_image(0, 0, short)                                  # not the stream's size
    with assert_raises():
        w.save_image(1, 0, picture(0))                             # not the next frame
    w.save_image(0, 0, picture(0))
    with assert_raises():
        _ = w.add_frame(f.copy())                                  # one stream of two
    w.save_image(0, 1, picture(1))
    var orphan = f.copy()
    orphan.placement = 3
    with assert_raises():
        _ = w.add_frame(orphan^)                                   # a placement that was not added
    var one = f.copy()
    _ = one.stamps.pop()
    with assert_raises():
        _ = w.add_frame(one^)                                      # a stamp per stream
    assert_equal(w.add_frame(f.copy()), 0)
    w.save_image(1, 0, picture(2))
    w.save_image(1, 1, picture(3))
    with assert_raises():
        _ = w.add_frame(f.copy())                                  # not later than the previous frame
    assert_equal(len(read_tour(dir).frames), 1)

    var bad = make_session()
    bad.streams[1].name = "Color Right"
    with assert_raises():
        _ = create_tour(fresh_dir("badname"), bad)
    var twin = make_session()
    twin.streams[1].name = "color_left"
    with assert_raises():
        _ = create_tour(fresh_dir("twin"), twin)
    with assert_raises():
        _ = resume_tour(fresh_dir("nothing"))
    print("  writer: 12 refusals, and the log still reads with its one good frame")


def test_a_placement_given_up_is_kept_and_not_used() raises:
    var dir = fresh_dir("void")
    _ = write_tour(dir)
    # placement 3's sweep was cut short: one frame moved, and say its last views were never usable
    var broken = read_tour(dir)
    broken.frames[33].settled = False
    assert_equal(check_tour(broken).count("settled"), 1)
    with assert_raises():
        void_placement(dir, 10)
    void_placement(dir, 3)
    var tour = read_tour(dir)
    assert_true(tour.placements[3].role == "void")
    assert_true(tour.placements[3].station == "s1" and close(tour.placements[3].base_yaw, rad(180.0)))
    assert_true(tour.placements[2].role == "memory" and tour.placements[4].role == "memory")
    tour.frames[33].settled = False
    tour.frames[34].pan_steps += 60
    tour.frames[34].pan = tour.session.neck.pan_of(tour.frames[34].pan_steps)
    var rep = check_tour(tour)
    # the frames are not blamed; the station is: it is left with one heading
    assert_equal(rep.count("settled") + rep.count("neck") + rep.count("view"), 0)
    assert_equal(rep.count("heading"), 1)
    assert_equal(len(rep.problems), 1)
    assert_equal(len(tour_views(tour, 0, "memory").poses), 70)
    # the same faults in a placement that was NOT given up are still named
    tour.frames[43].settled = False
    assert_equal(check_tour(tour).count("settled"), 1)
    print("  void: placement 3 given up, its 10 frames kept, none used, none blamed")


def test_the_views_fill_a_pose_memory() raises:
    var dir = fresh_dir("views")
    _ = write_tour(dir)
    var tour = read_tour(dir)
    var memory = tour_views(tour, 0, "memory")
    var held = tour_views(tour, 0, "held_out")
    assert_equal(len(memory.poses), 80)
    assert_equal(len(held.poses), 16)
    assert_equal(len(tour_views(tour, 0, "memory", "people").poses), 0)
    # the two streams of one frame are one baseline apart, at one height
    var a = tour.camera_pose(memory.frames[17], 0)
    var b = tour.camera_pose(memory.frames[17], 1)
    assert_true(close(sqrt((a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y)), 0.095, 1.0e-9) and close(a.z, b.z))
    var mem = PoseMemory()
    for i in range(len(memory.poses)):
        _ = mem.add(memory.poses[i])
    mem.build()
    var fewest = 1000
    for q in range(len(held.poses)):
        var got = mem.retrieve(held.poses[q], 1.5, 16, 4)
        assert_equal(len(got.ids), 4)
        fewest = min(fewest, got.in_range)
        for k in range(4):
            assert_true(tour.placements[tour.frames[memory.frames[got.ids[k]]].placement].role == "memory")
    assert_true(fewest >= 4)
    print("  views: 80 memory and 16 held-out poses; every held-out view retrieves 4 references, at least", fewest, "in range")


# ═══════════════════════════════════════════════════════════════════════════
# Pitch and roll from gravity
# ═══════════════════════════════════════════════════════════════════════════


def same_rot(got: List[Float64], want: List[Float64], tol: Float64 = 1.0e-12) -> Bool:
    for k in range(9):
        if abs(got[k] - want[k]) > tol:
            return False
    return len(got) == 9


def test_gravity_undoes_a_lean_and_the_heads_own_pitch() raises:
    # expected values: rotation matrices in numpy; the lean is Rodrigues of (1.5, -4, 0) degrees in the stand's axes
    var neck = NeckChain(0.014, 0.097)
    var cam = TourStream("color", "color", W, H, 3)
    cam.mount_x = 0.04125
    cam.mount_y = 0.02375
    cam.mount_z = 0.034
    var place = TourPlacement("s", "memory", "static", 1.2, -0.7, rad(110.0), 0.9)
    var servo: List[Float64] = [
        0.32139380484326974, -0.9396926207859083, 0.11697777844051101, 0.883022221559489, 0.3420201433256688,
        0.3213938048432696, -0.3420201433256687, 0.0, 0.9396926207859084,
    ]
    var level = tour_pose(place, neck, cam, rad(-40.0), rad(-20.0))
    assert_true(same_rot(level.rot, servo))
    assert_true(close(level.x, 1.1997053211796562) and close(level.y, -0.6313692689010125) and close(level.z, 1.014841218194537))
    # an accelerometer that says level changes nothing, whatever the strength it reads
    var upright: List[Float64] = [9.7 * -0.3420201433256687, 0.0, 9.7 * 0.9396926207859084]
    var calm = tour_pose(place, neck, cam, rad(-40.0), rad(-20.0), upright)
    assert_true(same_rot(calm.rot, servo) and close(calm.x, level.x) and close(calm.z, level.z))

    # the stand leans: position, pitch, roll and HEADING (1.27 degrees here) all come back
    var lean_up: List[Float64] = [9.81 * -0.30666032189766934, 9.81 * 0.06486989348514624, 9.81 * 0.9496058887206016]
    var lean: List[Float64] = [
        0.3056629542440204, -0.9381194909361406, 0.16279428469247348, 0.9014042408245235, 0.3401818890607524,
        0.2678557017847898, -0.30666032189766934, 0.06486989348514624, 0.9496058887206016,
    ]
    var got = tour_pose(place, neck, cam, rad(-40.0), rad(-20.0), lean_up)
    assert_true(same_rot(got.rot, lean))
    assert_true(close(got.x, 1.2053620476515903) and close(got.y, -0.6379793408947726) and close(got.z, 1.0184206729094596))
    var v = got.view()
    assert_true(close(v.yaw, 1.243867989556191) and close(v.pitch, -0.31168230748409526) and close(got.roll(), 0.06820647260414335))

    # the head pitched 1.1 degrees on its servo, the stand level: the rotation comes back, with the heading untouched
    var play_up: List[Float64] = [-0.32391741819814934, 0.0, 0.9460853588275453]
    var play: List[Float64] = [
        0.3235802500245138, -0.9396926207859083, 0.11078628179781166, 0.8890294303238325, 0.3420201433256688,
        0.30438280762482406, -0.32391741819814934, 0.0, 0.9460853588275453,
    ]
    var head = tour_pose(place, neck, cam, rad(-40.0), rad(-20.0), play_up)
    assert_true(same_rot(head.rot, play) and close(head.view().yaw, rad(70.0)))
    var moved = sqrt((head.x - level.x) ** 2 + (head.y - level.y) ** 2 + (head.z - level.z) ** 2)
    assert_true(moved < 0.0035)

    var nothing: List[Float64] = [0.0, 0.0, 0.0]
    with assert_raises():
        _ = tour_pose(place, neck, cam, 0.0, 0.0, nothing)
    var sideways: List[Float64] = [0.0, 9.81, 0.0]          # an IMU whose axes are not the head's
    with assert_raises():
        _ = tour_pose(place, neck, cam, 0.0, 0.0, sideways)
    print("  gravity: a lean and a pitch of the head undone, equal to the matrix computation")


comptime OFF_X = 0.206
comptime OFF_Y = 0.052
comptime OFF_Z = -0.018


def up_over(size: Float64, way: Float64, pan: Float64, tilt: Float64) -> List[Float64]:
    """The vertical in the head's axes, on a stand that leans by `size` with its upright towards `way`: from the
    stand's axes back by the pan, then back by the tilt."""
    var bx = sin(size) * cos(way)
    var by = sin(size) * sin(way)
    var bz = cos(size)
    var px = cos(pan) * bx + sin(pan) * by
    var py = -sin(pan) * bx + cos(pan) * by
    return [cos(tilt) * px + sin(tilt) * bz, py, -sin(tilt) * px + cos(tilt) * bz]


def write_leaning_tour(dir: String, known: Bool) raises -> List[List[Float64]]:
    """The first fixture over stands that lean by 2 to 4 degrees, each its own way. Returns each frame's true up
    in the head's frame. `known`: the session holds the accelerometer's offset."""
    var level = fresh_dir("level")
    _ = write_tour(level)
    var tour = read_tour(level)
    var session = make_session()
    if known:
        session.acc_offset = [OFF_X, OFF_Y, OFF_Z]
        session.acc_offset_source = "made up, for a test"
    var w = create_tour(dir, session)
    for p in range(len(tour.placements)):
        _ = w.add_placement(tour.placements[p].copy())
    var ups = List[List[Float64]]()
    for i in range(len(tour.frames)):
        var f = tour.frames[i].copy()
        var up = up_over(rad(2.0 + 0.2 * Float64(f.placement)), rad(36.0 * Float64(f.placement)), f.pan, f.tilt)
        f.acc_x = G * up[0] + OFF_X
        f.acc_y = G * up[1] + OFF_Y
        f.acc_z = G * up[2] + OFF_Z
        ups.append(up^)
        w.save_image(w.next_frame, 0, picture(2 * i))
        w.save_image(w.next_frame, 1, picture(2 * i + 1))
        _ = w.add_frame(f^)
    return ups^


def test_a_tour_on_a_leaning_stand() raises:
    var dir = fresh_dir("lean")
    var ups = write_leaning_tour(dir, True)
    var tour = read_tour(dir)
    assert_equal(len(tour.session.acc_offset), 3)
    assert_true(tour.session.acc_offset[0] == OFF_X and tour.session.acc_offset[1] == OFF_Y and tour.session.acc_offset[2] == OFF_Z)
    assert_true(tour.session.acc_offset_source == "made up, for a test")
    # the row keeps what the sensor read
    assert_true(close(tour.frames[0].acc_x, G * ups[0][0] + OFF_X))
    var rep = check_tour(tour)
    print(" ", rep.summary())
    assert_true(rep.ok())
    assert_equal(rep.gravity_checked, 96)
    assert_equal(len(rep.leans), 10)
    for p in range(10):
        # the lean's two parts are the angles of the vertical in the stand's axes
        var size = rad(2.0 + 0.2 * Float64(p))
        var way = rad(36.0 * Float64(p))
        assert_equal(rep.leans[p].placement, p)
        assert_true(close(rep.leans[p].nose_up, atan2(sin(size) * cos(way), cos(size)), 1.0e-9))
        assert_true(close(rep.leans[p].left_up, atan2(sin(size) * sin(way), cos(size)), 1.0e-9))
        assert_true(rep.leans[p].spread < 1.0e-9)
    # the pose's third row IS the vertical in the head's axes
    var far = 0.0
    for i in range(96):
        var at = tour.pose(i, 1)
        for k in range(3):
            assert_true(close(at.rot[6 + k], ups[i][k], 1.0e-9))
        var flat = tour_camera_pose(tour.placements[tour.frames[i].placement], tour.session.neck, tour.session.streams[1], tour.frames[i].pan, tour.frames[i].tilt)
        var seen = tour.camera_pose(i, 1)
        assert_true(close(seen.pitch, at.view().pitch) and close(seen.x, at.x))
        far = max(far, abs(seen.pitch - flat.pitch))
    assert_true(far > rad(2.5))
    var views = tour_views(tour, 1, "memory")
    assert_true(close(views.poses[40].pitch, tour.camera_pose(views.frames[40], 1).pitch))
    # a frame without a sample is the servos'
    tour.frames[5].acc_n = 0
    assert_true(close(tour.camera_pose(5, 0).pitch, tour.frames[5].tilt) and len(tour.up(5)) == 0)

    # the same tour whose session does not know the offset: the servos' poses, and the checker refuses them
    var blind = fresh_dir("blind")
    _ = write_leaning_tour(blind, False)
    var old = read_tour(blind)
    assert_equal(len(old.session.acc_offset), 0)
    assert_true(close(old.camera_pose(20, 0).pitch, old.frames[20].tilt))
    var refused = check_tour(old)
    assert_true(refused.count("gravity") > 50 and refused.count("gravity") == len(refused.problems))
    assert_equal(len(refused.leans), 0)


def lean_fault(dir: String, fault: Int) raises -> Int:
    """Break one thing of the leaning tour; only `gravity` may be named. Returns how many times."""
    var tour = read_tour(dir)
    if fault == 0:                                                     # the head slipped 3 degrees for one view
        tour.frames[50].tilt_steps += 34
        tour.frames[50].tilt = tour.session.neck.tilt_of(tour.frames[50].tilt_steps)
        tour.frames[50].tilt_cmd = tour.frames[50].tilt
    elif fault == 1:
        tour.session.acc_offset = [OFF_X, OFF_Y, OFF_Z + 0.1]          # another sensor's offset: the strength alone says it
    elif fault == 2:
        tour.frames[7].acc_n = 0
    elif fault == 3:
        tour.frames[8].acc_std = 0.25
    elif fault == 4:
        for i in range(len(tour.frames)):                              # a stand 12 degrees over
            if tour.frames[i].placement == 2:
                var up = up_over(rad(12.0), rad(90.0), tour.frames[i].pan, tour.frames[i].tilt)
                tour.frames[i].acc_x = G * up[0] + OFF_X
                tour.frames[i].acc_y = G * up[1] + OFF_Y
                tour.frames[i].acc_z = G * up[2] + OFF_Z
    var rep = check_tour(tour)
    var unrelated = len(rep.problems) - rep.count("gravity") - rep.count("view")
    if rep.count("gravity") == 0 or unrelated != 0:
        print("  fault", fault, "->", rep.summary())
    assert_equal(unrelated, 0)
    return rep.count("gravity")


def test_each_gravity_fault_is_named() raises:
    var dir = fresh_dir("leanfaults")
    _ = write_leaning_tour(dir, True)
    assert_equal(lean_fault(dir, 0), 1)
    assert_equal(lean_fault(dir, 1), 96)
    assert_equal(lean_fault(dir, 2), 1)
    assert_equal(lean_fault(dir, 3), 1)
    assert_equal(lean_fault(dir, 4), 1)                                # the placement, not its frames
    # the play of the real neck (11 steps, 1 degree) is not a fault, and is corrected
    var play = read_tour(dir)
    play.frames[50].tilt_steps -= 11
    play.frames[50].tilt = play.session.neck.tilt_of(play.frames[50].tilt_steps)
    var rep = check_tour(play)
    assert_true(rep.ok())
    assert_true(rep.leans[5].spread > rad(0.9))
    # a frame taken while the head moved, or in a placement given up, is not held to any of it
    var loose = read_tour(dir)
    loose.placements[9].role = "void"
    for i in range(len(loose.frames)):
        if loose.frames[i].placement == 9 and i % 2 == 0:
            loose.frames[i].acc_n = 0
        elif loose.frames[i].placement == 9:
            loose.frames[i].acc_x += Float64(i % 5)
    var left = check_tour(loose)
    assert_equal(left.count("gravity"), 0)
    assert_equal(len(left.leans), 9)

    var bad = make_session()
    bad.acc_offset = [0.1, 0.2]
    with assert_raises():
        _ = create_tour(fresh_dir("twonumbers"), bad)
    bad.acc_offset = [0.1, 0.2, 9.8]                                   # gravity itself, taken for an offset
    with assert_raises():
        _ = create_tour(fresh_dir("gravityitself"), bad)
    bad.acc_offset = [0.1, 0.2, 0.0]
    bad.format = 1
    with assert_raises():
        _ = create_tour(fresh_dir("oldformat"), bad)
    print("  gravity: 5 faults named, the neck's play let through, 3 offsets refused")


# ═══════════════════════════════════════════════════════════════════════════
# Depth (format 2), and format 1 still read
# ═══════════════════════════════════════════════════════════════════════════

comptime DW = 16
comptime DH = 12


def depth_values(seed: Int, width: Int, height: Int) -> List[UInt16]:
    """One pixel in eight holds no reading; the others are between 0.5 and 4.5 m, in millimetres."""
    var out = List[UInt16](length=width * height, fill=0)
    for i in range(width * height):
        if i % 8 != seed % 8:
            out[i] = UInt16(500 + (i * 37 + seed * 101) % 4000)
    return out^


def make_depth_session() -> TourSession:
    var s = TourSession()
    s.date = "2026-12-09"
    s.room = "test room"
    s.operator = "test"
    s.stand = "a box"
    s.room_frame = "origin at a corner"
    s.clock = "CLOCK_REALTIME"
    var names = ["color", "depth", "depth_c"]
    var kinds = ["color", "depth", "depth_registered"]
    for i in range(3):
        var raw = i == 1
        var st = TourStream(names[i], kinds[i], DW if raw else W, DH if raw else H, 3 if i == 0 else 1)
        st.rate_hz = 30.0
        st.pixel_format = "YUYV" if i == 0 else "Y16"
        st.device = "one test camera"
        st.model = "pinhole"
        st.fx = 20.0
        st.fy = 20.0
        st.cx = 8.0
        st.cy = 6.0
        st.depth_unit_mm = 0.0 if i == 0 else 1.0
        s.streams.append(st^)
    var rot: List[Float64] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    var t1: List[Float64] = [-0.023709, -0.00007, 0.000371]
    var t2: List[Float64] = [-0.015794, 0.001019, -0.013861]
    s.transforms.append(TourTransform("depth", "color", rot.copy(), t1^, "the camera's own values"))
    s.transforms.append(TourTransform("imu", "color", rot^, t2^, "the camera's own values"))
    s.registration = "a test resampling of depth into color"
    s.neck = NeckChain(0.014, 0.097, 4096, 2048, 2100, 1, -1, "a drawing, revision 3")
    var pans: List[Float64] = [rad(-30.0), 0.0, rad(30.0)]
    var tilts: List[Float64] = [0.0]
    s.sweeps.append(TourSweep("memory", pans^, tilts^))
    s.headings_per_station = 1
    return s^


def write_depth_tour(dir: String) raises -> Int:
    """Two memory stations, three views each; the three streams of a frame are one instant of one device."""
    var session = make_depth_session()
    var w = create_tour(dir, session)
    var t = 1_700_000_000_000_000_000
    var n = 0
    for st in range(2):
        var p = w.add_placement(TourPlacement("d" + String(st), "memory", "static", Float64(st), 0.5, 0.0, 1.0))
        for a in range(3):
            t += 1_500_000_000
            var f = TourFrame(p, KIND_SWEEP, t)
            f.pan_cmd = session.sweeps[0].pans[a]
            f.tilt_cmd = 0.0
            f.read_neck(session.neck, steps_of(f.pan_cmd, 2048, 1), 2100, t - 2_000_000)
            f.settled = True
            f.laser = 6.0
            var td = 100.0 + 1.5 * Float64(n)
            f.stamps.append(StreamStamp(t, td, td - 0.015, 0.03, 70.0))
            f.stamps.append(StreamStamp(t + 2_000_000, td + 0.000018, td - 0.003773, 0.007582, 41.0, 0.875))
            f.stamps.append(StreamStamp(t + 2_000_000, td + 0.000018, td - 0.003773, 0.007582, 41.0, 0.875))
            w.save_image(w.next_frame, 0, picture(n))
            w.save_depth(w.next_frame, 1, depth_values(n, DW, DH))
            w.save_depth(w.next_frame, 2, depth_values(n + 3, W, H))
            assert_equal(w.add_frame(f^), n)
            n += 1
    return n


def test_depth_is_written_and_read_back() raises:
    var dir = fresh_dir("depth")
    assert_equal(write_depth_tour(dir), 6)
    var tour = read_tour(dir)
    assert_equal(tour.session.format, 2)
    assert_true(tour.session.streams[0].depth_unit_mm == 0.0 and tour.session.streams[1].depth_unit_mm == 1.0)
    assert_true(tour.session.streams[2].kind == "depth_registered" and tour.session.streams[2].is_depth())
    assert_true(not tour.session.streams[0].is_depth())
    assert_equal(len(tour.session.transforms), 2)
    assert_equal(tour.session.transform_of("imu", "color"), 1)
    assert_equal(tour.session.transform_of("color", "imu"), -1)
    assert_equal(tour.session.stream_of("depth_c"), 2)
    var x = tour.session.transforms[0].copy()
    assert_true(x.from_frame == "depth" and x.to_frame == "color" and x.source == "the camera's own values")
    assert_equal(len(x.rot), 9)
    assert_true(close(x.rot[4], 1.0) and close(x.rot[1], 0.0) and close(x.trans[0], -0.023709) and close(x.trans[2], 0.000371))
    assert_true(tour.session.registration == "a test resampling of depth into color")
    var f = tour.frames[4].copy()
    assert_true(close(f.laser, 6.0))
    assert_true(f.stamps[0].valid < 0.0 and close(f.stamps[1].valid, 0.875) and close(f.stamps[2].valid, 0.875))
    assert_true(close(f.stamps[1].t_device, 106.000018) and close(f.stamps[0].t_sensor, 105.985) and close(f.stamps[1].exposure, 0.007582))
    for i in [0, 4, 5]:
        var raw = tour.load_depth(i, 1)
        assert_equal(raw.width, DW)
        assert_equal(raw.height, DH)
        var want = depth_values(i, DW, DH)
        var reg = tour.load_depth(i, 2)
        var want_reg = depth_values(i + 3, W, H)
        var same = len(reg.pixels) == W * H
        for k in range(DW * DH):
            if raw.pixels[k] != want[k]:
                same = False
        for k in range(W * H):
            if reg.pixels[k] != want_reg[k]:
                same = False
        assert_true(same)
    with assert_raises():
        _ = tour.load_image(0, 1)                                  # depth is not read as 8-bit
    with assert_raises():
        _ = tour.load_depth(0, 0)
    var rep = check_tour(tour, TourLimits(decode_every=1))
    print(" ", rep.summary())
    assert_true(rep.ok())
    assert_equal(rep.images, 18)
    assert_equal(rep.decoded, 18)
    assert_equal(rep.depth_checked, 12)
    # continued: the next row carries the format's columns too
    var w = resume_tour(dir)
    var late = TourFrame(1, KIND_SWEEP, tour.frames[5].t_host_ns + 1)
    late.laser = 6.0
    late.stamps.append(StreamStamp(1, -1.0, -1.0, -1.0, -1.0))
    late.stamps.append(StreamStamp(2, -1.0, -1.0, -1.0, -1.0, 0.875))
    late.stamps.append(StreamStamp(2, -1.0, -1.0, -1.0, -1.0, 0.875))
    w.save_image(6, 0, picture(1))
    w.save_depth(6, 1, depth_values(1, DW, DH))
    w.save_depth(6, 2, depth_values(1, W, H))
    assert_equal(w.add_frame(late^), 6)
    var again = read_tour(dir)
    assert_equal(len(again.frames), 7)
    assert_true(close(again.frames[6].stamps[2].valid, 0.875) and close(again.frames[6].laser, 6.0))
    print("  depth: 3 streams of one device, 6 frames, 6 depth pictures equal value for value; resumed at frame 6")


def depth_fault(dir: String, fault: Int, about: String) raises -> Int:
    var tour = read_tour(dir)
    if fault == 0:
        tour.frames[2].stamps[1].valid = 0.3                        # half the picture or more without a reading
    elif fault == 1:
        tour.frames[3].laser = 0.0                                  # the projector went off
    elif fault == 2:
        tour.frames[1].stamps[1].t_device += 0.05                   # depth 50 ms from colour and from depth_c
    elif fault == 3:
        tour.frames[4].stamps[2].valid = -1.0                       # a depth picture whose row says nothing
    elif fault == 4:
        tour.frames[5].settled = False                              # not a depth fault: only its own names
    var rep = check_tour(tour)
    var named = rep.count(about)
    if named == 0 or len(rep.problems) != named + (rep.count("view") if fault == 4 else 0):
        print("  depth fault", fault, "expected", about, "->", rep.summary())
    assert_equal(len(rep.problems), named + (rep.count("view") if fault == 4 else 0))
    return named


def test_each_depth_fault_is_named() raises:
    var dir = fresh_dir("depthfaults")
    _ = write_depth_tour(dir)
    assert_true(check_tour(read_tour(dir)).ok())
    assert_equal(depth_fault(dir, 0, "depth"), 1)
    assert_equal(depth_fault(dir, 1, "depth"), 1)
    assert_equal(depth_fault(dir, 2, "skew"), 2)
    assert_equal(depth_fault(dir, 3, "depth"), 1)
    assert_equal(depth_fault(dir, 4, "settled"), 1)
    # the limits are parameters: a room of far walls, cameras that are not synchronised
    var loose = read_tour(dir)
    loose.frames[2].stamps[1].valid = 0.3
    loose.frames[1].stamps[1].t_device += 0.05
    assert_true(check_tour(loose, TourLimits(min_depth_valid=0.25, max_device_skew_s=0.1)).ok())
    # a frame that was not still is not held to its depth
    var moving = read_tour(dir)
    moving.frames[2].settled = False
    moving.frames[2].kind = "moving"
    moving.frames[2].stamps[1].valid = 0.1
    moving.frames[2].laser = 0.0
    assert_equal(check_tour(moving).count("depth"), 0)

    # on disk: a depth picture that is not the one its row describes, and one of another size
    var tour = read_tour(dir)
    var emptier = depth_values(0, DW, DH)
    for k in range(40):
        emptier[k] = 0
    save_png_grey16(tour.image_path(0, 1), emptier, DW, DH)
    var small = List[UInt16](length=8 * 6, fill=900)
    save_png_grey16(tour.image_path(3, 2), small, 8, 6)
    assert_true(check_tour(tour).ok())                              # the files are there: nothing is decoded
    var pixels = check_tour(tour, TourLimits(decode_every=1))
    assert_equal(pixels.count("depth"), 1)
    assert_equal(pixels.count("image"), 1)
    assert_equal(len(pixels.problems), 2)
    print("  depth faults: 4 in the tables and 2 on disk, each named; a moving frame is not held to them")


def test_the_writer_refuses_what_depth_would_break() raises:
    var dir = fresh_dir("depthrefuse")
    var w = create_tour(dir, make_depth_session())
    with assert_raises():
        w.save_image(0, 1, picture(0))                             # depth through the 8-bit door
    with assert_raises():
        w.save_depth(0, 0, depth_values(0, W, H))                  # colour through the depth door
    with assert_raises():
        w.save_depth(0, 1, depth_values(0, W, H))                  # not the stream's size
    with assert_raises():
        w.save_depth(1, 1, depth_values(0, DW, DH))                # not the next frame
    var no_unit = make_depth_session()
    no_unit.streams[1].depth_unit_mm = 0.0
    with assert_raises():
        _ = create_tour(fresh_dir("nounit"), no_unit)
    var three = make_depth_session()
    three.streams[2].channels = 3
    with assert_raises():
        _ = create_tour(fresh_dir("three"), three)
    var unit_on_colour = make_depth_session()
    unit_on_colour.streams[0].depth_unit_mm = 1.0
    with assert_raises():
        _ = create_tour(fresh_dir("colourunit"), unit_on_colour)
    var old = make_depth_session()
    old.format = 1
    with assert_raises():
        _ = create_tour(fresh_dir("olddepth"), old)                # format 1 holds no depth
    var short_rot = make_depth_session()
    _ = short_rot.transforms[0].rot.pop()
    with assert_raises():
        _ = create_tour(fresh_dir("shortrot"), short_rot)
    print("  writer: 9 refusals about depth")


def test_a_format_1_tour_is_still_read_and_continued() raises:
    var dir = fresh_dir("format1")
    var session = make_session()
    session.format = 1
    var w = create_tour(dir, session)
    var p = w.add_placement(TourPlacement("s0", "memory", "static", 0.0, 0.0, 0.0, 1.0))
    var f = TourFrame(p, KIND_SWEEP, 1000)
    f.laser = 6.0                                                   # format 1 has nowhere to put these two
    f.stamps.append(StreamStamp(1000, 3.0, -1.0, 0.008, 2.0, 0.9))
    f.stamps.append(StreamStamp(1001, 4.0, -1.0, 0.008, 2.0))
    w.save_image(0, 0, picture(0))
    w.save_image(0, 1, picture(1))
    assert_equal(w.add_frame(f^), 0)
    var bytes = read_file_bytes(dir + "/frames.csv")
    var text = String("")
    for i in range(len(bytes)):
        text += chr(Int(bytes[i]))
    assert_true("color_right_gain" in text)
    assert_true("laser" not in text and "_valid" not in text)
    var session_bytes = read_file_bytes(dir + "/session.json")
    var session_text = String("")
    for i in range(len(session_bytes)):
        session_text += chr(Int(session_bytes[i]))
    assert_true("transforms" not in session_text and "depth_unit_mm" not in session_text)
    var tour = read_tour(dir)
    assert_equal(tour.session.format, 1)
    assert_equal(len(tour.session.transforms), 0)
    assert_true(tour.frames[0].laser < 0.0 and tour.frames[0].stamps[0].valid < 0.0)
    assert_true(close(tour.frames[0].stamps[1].t_device, 4.0) and close(tour.frames[0].stamps[0].gain, 2.0))
    # continued in the format it was started in
    var again = resume_tour(dir)
    var g = TourFrame(p, KIND_SWEEP, 2000)
    g.stamps.append(StreamStamp(2000, 5.0, -1.0, 0.008, 2.0))
    g.stamps.append(StreamStamp(2001, 6.0, -1.0, 0.008, 2.0))
    again.save_image(1, 0, picture(2))
    again.save_image(1, 1, picture(3))
    assert_equal(again.add_frame(g^), 1)
    var both = read_tour(dir)
    assert_equal(len(both.frames), 2)
    assert_true(close(both.frames[1].stamps[1].t_device, 6.0))
    print("  format 1: written without the depth columns, read, continued")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
