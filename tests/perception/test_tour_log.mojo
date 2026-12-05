"""The tour log: what is written is read back, the camera pose against numbers from an
independent computation, and every way a tour can be unusable named by the checker.

    pixi run mojo run -I . tests/perception/test_tour_log.mojo

The fixture is a small complete tour: four memory stations on a 1 m square, each at two
opposite headings, ten views per placement; one held-out station at its centre, at the two
other headings, eight views each. Two 32 x 24 colour streams 95 mm apart.
"""

from std.math import cos, pi, sin, sqrt
from std.os import getenv
from std.testing import TestSuite, assert_equal, assert_raises, assert_true
from std.time import perf_counter_ns

from noeira.io.fileio import remove_file
from noeira.io.png import save_png
from noeira.perception.pose_memory import PoseMemory, RefPose
from noeira.perception.tour_log import (
    KIND_SWEEP, NeckChain, StreamStamp, Tour, TourFrame, TourLimits, TourPlacement, TourSession, TourStream,
    TourSweep, check_tour, create_tour, read_tour, resume_tour, tour_camera_pose, tour_views, void_placement,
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
    assert_equal(tour.session.format, 1)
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


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
