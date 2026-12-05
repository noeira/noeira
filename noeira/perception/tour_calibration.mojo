"""A head's cameras calibrated from a tour in which a ChArUco board stands still while the head sweeps.

    var board = BoardSpec(5, 7, 0.030, 0.022, 0.030)     # the last: the square along the 7, as printed
    var tour = read_tour(dir)
    var sights = List[List[Sight]]()                     # one list per stream
    for s in range(len(tour.session.streams)):
        var cover = Coverage(width, height)
        sights.append(detect_tour(tour, s, board, 12, cover))
    var cal = calibrate_from_sights(tour, sights, board.square_m, square_y_m=board.square_y_m)
    write_calibration(dir, cal)                          # pair_calibration.json, board_poses.csv

Each placement of the tour holds ONE position of the board: the board does not move during a placement's
sweep, the head does. From the settled frames:

1. **each camera's lens** (fisheye, four terms) at the size recorded, with its error bar under resampling
   (`vision/fisheye_calib.mojo`), judged over the field of a 94 x 68 degree pinhole;
2. **the board's pose in each camera at each frame,** from the corners undistorted by that lens;
3. **every other camera from the first:** at every frame where both see the board, the two poses give the
   pair's relative pose. The median over the frames is kept, and their spread reported;
4. **the neck against the images:** between two frames of one placement the board did not move, so the
   camera's turn is known from the board alone. It is compared with what the servos read. The ANGLE checks
   the lens (an encoder counts a turn in 4096 whatever the lens is); the AXIS says how the camera sits on
   the neck: the tilt the servo calls zero, and the camera's roll.

WHERE THE BOARD STANDS IS NOT AN INPUT. Its distance, height and tilt are solved at every frame; nothing has
to be measured but the printed square. What the fit needs is variety: the board near and far, tilted
different ways, and reaching the edges of both images, which the sweep does by itself.

⚠ THE ANGLE CHECK IS THE ONE NUMBER HERE THAT THE FIT DID NOT PRODUCE. A lens fitted on a small board can
have a small residual and a wrong focal length. If the images turn 2 % more than the neck did, the focal
length is 2 % short, whatever the residual says.

⚠ A BOARD THAT MOVED DURING A SWEEP gives a wrong step 4 for that placement and leaves 1 to 3 intact: each
frame's two cameras still see one board. The per-placement lines of step 4 show it.

⚠ A PRINT THAT IS NOT SQUARE LOOKS LIKE A LENS THAT IS NOT ROUND. A printer that scales the sheet's two
directions half a percent apart gives fy / fx = 0.995 with the board upright and 1.005 with it on its side,
at an unchanged residual, and a pair that disagrees between the two. Sweep the board BOTH ways up: a ratio
that flips with the board is the print (`BoardSpec.square_y_m`), one that stays is the camera.

⚠ THE TILT IT GIVES IS AGAINST THE PAN AXIS, NOT AGAINST GRAVITY.
"""

from std.math import acos, atan2, pi, sqrt

from noeira.io.fileio import write_text_atomic
from noeira.io.json import JsonWriter
from noeira.perception.tour_log import KIND_BURST, KIND_SWEEP, ROLE_VOID, Tour
from noeira.vision.fisheye import FisheyeLens, Pinhole
from noeira.vision.fisheye_calib import CalibViews, calibrate_fisheye, undistort_spread_parts
from noeira.vision.opencv import SOLVEPNP_ITERATIVE, CharucoBoard, imread, rodrigues, solve_pnp

comptime GRID_X = 8
comptime GRID_Y = 6
"""The image is cut in 8 x 6 cells to say where corners were seen."""
comptime MIN_VIEWS = 10
"""Fewer views of the board than this in one camera: no lens is fitted."""
comptime MIN_PAIR_FRAMES = 5
comptime BOARD_MOVED = 3.0 * pi / 180.0
"""A placement whose board says of one step of the sweep something this far from the servo's reading did not
keep its board still (a board held by hand is 6 to 10 degrees off; one put down, a fraction of a degree)."""


@fieldwise_init
struct BoardSpec(Copyable, ImplicitlyCopyable, Movable):
    """The printed board. Its numbers are a contract with the sheet, not settings."""

    var squares_x: Int
    var squares_y: Int
    var square_m: Float64
    """A square's side along the board's first direction (the `squares_x` one)."""
    var marker_m: Float64
    var square_y_m: Float64
    """A square's side along the second direction, AS PRINTED: `square_m` on a sheet that is square."""

    def open(self) raises -> CharucoBoard:
        """The board to search an image for. The search does not need the print's exact shape."""
        return CharucoBoard(self.squares_x, self.squares_y, Float32(self.square_m), Float32(self.marker_m))

    def corner_xyz(self, board: CharucoBoard) raises -> List[Float32]:
        """Where each inner corner is on the sheet as printed (xyz by corner id, metres)."""
        var xyz = List[Float32]()
        _ = board.board_corners(xyz)
        var stretch = Float32(self.square_y_m / self.square_m)
        for i in range(len(xyz) // 3):
            xyz[i * 3 + 1] *= stretch
        return xyz^

    def corners(self) -> Int:
        return (self.squares_x - 1) * (self.squares_y - 1)


def deg(a: Float64) -> Float64:
    return a * 180.0 / pi


def r3(v: Float64) -> String:
    """Three decimals."""
    var s = Float64(Int(abs(v) * 1000.0 + 0.5)) / 1000.0
    return ("-" if v < 0.0 and s > 0.0 else "") + String(s)


def _mul(a: List[Float64], b: List[Float64]) -> List[Float64]:
    var c = List[Float64](length=9, fill=0.0)
    for i in range(3):
        for j in range(3):
            c[i * 3 + j] = a[i * 3] * b[j] + a[i * 3 + 1] * b[3 + j] + a[i * 3 + 2] * b[6 + j]
    return c^


def _tr(a: List[Float64]) -> List[Float64]:
    return [a[0], a[3], a[6], a[1], a[4], a[7], a[2], a[5], a[8]]


def _apply(a: List[Float64], v: List[Float64]) -> List[Float64]:
    return [a[0] * v[0] + a[1] * v[1] + a[2] * v[2], a[3] * v[0] + a[4] * v[1] + a[5] * v[2], a[6] * v[0] + a[7] * v[1] + a[8] * v[2]]


def rotvec(r: List[Float64]) -> List[Float64]:
    """The rotation vector of a rotation matrix (angles under 180 degrees)."""
    var c = max(-1.0, min(1.0, (r[0] + r[4] + r[8] - 1.0) / 2.0))
    var angle = acos(c)
    var x = r[7] - r[5]
    var y = r[2] - r[6]
    var z = r[3] - r[1]
    var n = sqrt(x * x + y * y + z * z)
    if n < 1.0e-12:
        return [0.0, 0.0, 0.0]
    return [x / n * angle, y / n * angle, z / n * angle]


def median(values: List[Float64]) -> Float64:
    var v = values.copy()
    sort(v)
    var n = len(v)
    if n == 0:
        return 0.0
    return v[n // 2] if n % 2 == 1 else 0.5 * (v[n // 2 - 1] + v[n // 2])


def spread(values: List[Float64]) -> Float64:
    """A robust standard deviation: 1.48 times the median distance to the median."""
    var m = median(values)
    var d = List[Float64]()
    for i in range(len(values)):
        d.append(abs(values[i] - m))
    return 1.4826 * median(d)


struct Sight(Copyable, Movable):
    """The board as one camera saw it at one frame."""

    var frame: Int
    var obj: List[Float64]
    """The seen corners on the board, xyz in metres."""
    var img: List[Float64]
    """The same corners in the image, xy in pixels."""
    var r: List[Float64]
    """Board to camera, row-major 3x3; empty until the pose is solved."""
    var t: List[Float64]
    var rms: Float64

    def __init__(out self, frame: Int, var obj: List[Float64], var img: List[Float64]):
        self.frame = frame
        self.obj = obj^
        self.img = img^
        self.r = List[Float64]()
        self.t = List[Float64]()
        self.rms = -1.0

    def corners(self) -> Int:
        return len(self.img) // 2


def sight_of(frame: Int, n: Int, corners: List[Float32], ids: List[Int32], board_xyz: List[Float32]) -> Sight:
    """What `CharucoBoard.detect` returned, paired with the board BY ID."""
    var o = List[Float64]()
    var q = List[Float64]()
    for i in range(n):
        var id = Int(ids[i])
        o.append(Float64(board_xyz[id * 3]))
        o.append(Float64(board_xyz[id * 3 + 1]))
        o.append(Float64(board_xyz[id * 3 + 2]))
        q.append(Float64(corners[i * 2]))
        q.append(Float64(corners[i * 2 + 1]))
    return Sight(frame, o^, q^)


struct Coverage(Copyable, Movable):
    """Where in one camera's image corners have been seen."""

    var width: Int
    var height: Int
    var cells: List[Int]
    var views: Int

    def __init__(out self, width: Int, height: Int):
        self.width = width
        self.height = height
        self.cells = List[Int](length=GRID_X * GRID_Y, fill=0)
        self.views = 0

    def add(mut self, sight: Sight):
        for i in range(sight.corners()):
            var gx = min(GRID_X - 1, max(0, Int(sight.img[i * 2] * Float64(GRID_X) / Float64(self.width))))
            var gy = min(GRID_Y - 1, max(0, Int(sight.img[i * 2 + 1] * Float64(GRID_Y) / Float64(self.height))))
            self.cells[gy * GRID_X + gx] += 1
        self.views += 1

    def filled(self) -> Int:
        var n = 0
        for i in range(len(self.cells)):
            if self.cells[i] > 0:
                n += 1
        return n

    def edge(self) -> Int:
        """Cells with corners among the 24 on the image's border."""
        var n = 0
        for gy in range(GRID_Y):
            for gx in range(GRID_X):
                if self.cells[gy * GRID_X + gx] > 0 and (gx == 0 or gy == 0 or gx == GRID_X - 1 or gy == GRID_Y - 1):
                    n += 1
        return n

    def map(self) -> String:
        """`#` 20 corners or more, `+` some, `.` none."""
        var m = String("")
        for gy in range(GRID_Y):
            m += "    "
            for gx in range(GRID_X):
                var c = self.cells[gy * GRID_X + gx]
                m += "#" if c >= 20 else ("+" if c > 0 else ".")
            m += "\n"
        return m


def frame_counts(tour: Tour, f: Int) -> Bool:
    """A frame the calibration may use: settled, a sweep's or a burst's, of a placement not given up."""
    var p = tour.frames[f].placement
    if p < 0 or p >= len(tour.placements) or tour.placements[p].role == ROLE_VOID or not tour.frames[f].settled:
        return False
    return tour.frames[f].kind == KIND_SWEEP or tour.frames[f].kind == KIND_BURST


def detect_tour(tour: Tour, stream: Int, spec: BoardSpec, min_corners: Int, mut cover: Coverage) raises -> List[Sight]:
    """The board in every usable saved frame of one stream. `cover.views` counts the sights kept."""
    var w = tour.session.streams[stream].width
    var h = tour.session.streams[stream].height
    var board = spec.open()
    var board_xyz = spec.corner_xyz(board)
    var pixels = List[UInt8](length=w * h * 3, fill=0)
    var corners = List[Float32]()
    var ids = List[Int32]()
    var out = List[Sight]()
    for f in range(len(tour.frames)):
        if not frame_counts(tour, f):
            continue
        var whc = imread(tour.image_path(f, stream), pixels)
        if whc[0] != w or whc[1] != h:
            raise Error("tour_calibration: frame " + String(f) + " is " + String(whc[0]) + "x" + String(whc[1]) + ", not the session's size")
        var n = board.detect(pixels, w, h, whc[2], corners, ids)
        if n < min_corners:
            continue
        var s = sight_of(f, n, corners, ids, board_xyz)
        cover.add(s)
        out.append(s^)
    board.close()
    return out^


def usable_frames(tour: Tour) -> Int:
    var n = 0
    for f in range(len(tour.frames)):
        if frame_counts(tour, f):
            n += 1
    return n


def solve_poses(mut sights: List[Sight], lens: FisheyeLens, max_rms: Float64) raises -> Int:
    """The board's pose in the camera at each sight, from its corners undistorted by `lens`."""
    var eye: List[Float64] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    var none = List[Float64]()
    var good = 0
    for i in range(len(sights)):
        sights[i].r = List[Float64]()
        sights[i].t = List[Float64]()
        sights[i].rms = -1.0
        var n = sights[i].corners()
        var norm = List[Float64]()
        var ok = True
        for k in range(n):
            try:
                var ab = lens.unproject(sights[i].img[k * 2], sights[i].img[k * 2 + 1])
                norm.append(ab[0])
                norm.append(ab[1])
            except e:
                ok = False
                break
        if not ok:
            continue
        var rv = List[Float64]()
        var tv = List[Float64]()
        solve_pnp(sights[i].obj, norm, eye, none, rv, tv, SOLVEPNP_ITERATIVE)
        var r = List[Float64](length=9, fill=0.0)
        rodrigues(rv, r)
        if tv[2] <= 0.0:
            continue
        var se = 0.0
        for k in range(n):
            var x = _apply(r, [sights[i].obj[k * 3], sights[i].obj[k * 3 + 1], sights[i].obj[k * 3 + 2]])
            var z = x[2] + tv[2]
            var uv = lens.project((x[0] + tv[0]) / z, (x[1] + tv[1]) / z)
            var du = uv[0] - sights[i].img[k * 2]
            var dv = uv[1] - sights[i].img[k * 2 + 1]
            se += du * du + dv * dv
        var rms = sqrt(se / Float64(n))
        if rms > max_rms:
            continue
        sights[i].r = r^
        sights[i].t = tv^
        sights[i].rms = rms
        good += 1
    return good


def _by_frame(sights: List[Sight], n_frames: Int) -> List[Int]:
    """Frame -> index of its solved sight, or -1."""
    var at = List[Int](length=n_frames, fill=-1)
    for i in range(len(sights)):
        if len(sights[i].r) == 9 and sights[i].frame < n_frames:
            at[sights[i].frame] = i
    return at^


struct Turns(Movable):
    """What the board says of the head's turns about one axis, against the servo."""

    var seen: Float64
    """Sum of the turns measured from the board, radians."""
    var servo: Float64
    """Sum of the same turns as the servo read them."""
    var ax: List[Float64]
    var ay: List[Float64]
    var az: List[Float64]
    """The turn's axis in the camera's frame, one per pair, signed so that the
    servo's positive direction is a positive turn."""
    var tilt: List[Float64]
    """The servo's tilt at each pair."""
    var worst: Float64

    def __init__(out self):
        self.seen = 0.0
        self.servo = 0.0
        self.ax = List[Float64]()
        self.ay = List[Float64]()
        self.az = List[Float64]()
        self.tilt = List[Float64]()
        self.worst = 0.0

    def add(mut self, r_a: List[Float64], r_b: List[Float64], servo: Float64, tilt: Float64):
        """`r_a`, `r_b`: board to camera at the two frames; `servo`: the servo's turn from a to b."""
        var rv = rotvec(_mul(r_b, _tr(r_a)))
        var angle = sqrt(rv[0] * rv[0] + rv[1] * rv[1] + rv[2] * rv[2])
        if angle < 1.0e-6 or abs(servo) < 1.0e-6:
            return
        var sign = 1.0 if servo > 0.0 else -1.0
        self.seen += angle
        self.servo += abs(servo)
        self.ax.append(sign * rv[0] / angle)
        self.ay.append(sign * rv[1] / angle)
        self.az.append(sign * rv[2] / angle)
        self.tilt.append(tilt)
        self.worst = max(self.worst, abs(angle - abs(servo)))


def neck_turns(tour: Tour, sights: List[Sight], mut pans: Turns, mut tilts: Turns, only: Int = -1):
    """Pairs of frames of one placement that differ by ONE axis, nearest neighbours on that axis."""
    var at = _by_frame(sights, len(tour.frames))
    for a in range(len(tour.frames)):
        if at[a] < 0 or (only >= 0 and tour.frames[a].placement != only):
            continue
        var best_p = -1
        var best_t = -1
        for b in range(len(tour.frames)):
            if b == a or at[b] < 0 or tour.frames[b].placement != tour.frames[a].placement:
                continue
            var dp = tour.frames[b].pan - tour.frames[a].pan
            var dt = tour.frames[b].tilt - tour.frames[a].tilt
            if dp > 0.02 and abs(tour.frames[b].tilt_cmd - tour.frames[a].tilt_cmd) < 1.0e-9:
                if best_p < 0 or dp < tour.frames[best_p].pan - tour.frames[a].pan:
                    best_p = b
            if dt > 0.02 and abs(tour.frames[b].pan_cmd - tour.frames[a].pan_cmd) < 1.0e-9:
                if best_t < 0 or dt < tour.frames[best_t].tilt - tour.frames[a].tilt:
                    best_t = b
        if best_p >= 0:
            pans.add(sights[at[a]].r, sights[at[best_p]].r, tour.frames[best_p].pan - tour.frames[a].pan,
                     0.5 * (tour.frames[a].tilt + tour.frames[best_p].tilt))
        if best_t >= 0:
            tilts.add(sights[at[a]].r, sights[at[best_t]].r, tour.frames[best_t].tilt - tour.frames[a].tilt,
                      0.5 * (tour.frames[a].tilt + tour.frames[best_t].tilt))


struct TourCalibration(Movable):
    var lines: List[String]
    """The report, a line each."""
    var json: String
    var poses_csv: String
    var lenses: List[FisheyeLens]
    var rms: List[Float64]
    var baseline_m: Float64
    """The second camera's distance from the first; 0 with one camera."""
    var pan_ratio: Float64
    """Pan turns seen in the images over turns read by the servo; 0 when no pair of frames gives one."""
    var tilt_ratio: Float64
    var moved: List[Int]
    """The placements whose board moved during the sweep: left out of the neck's check, and their frames widen
    the pair's spread (a camera's lens needs nothing of them but a sharp picture)."""

    def __init__(out self):
        self.lines = List[String]()
        self.json = String("")
        self.poses_csv = String("")
        self.lenses = List[FisheyeLens]()
        self.rms = List[Float64]()
        self.baseline_m = 0.0
        self.pan_ratio = 0.0
        self.tilt_ratio = 0.0
        self.moved = List[Int]()

    def say(mut self, line: String):
        self.lines.append(line.copy())


def calibrate_from_sights(
    tour: Tour, mut sights: List[List[Sight]], square_m: Float64, boot: Int = 8, square_y_m: Float64 = 0.0,
) raises -> TourCalibration:
    """Steps 1 to 4 of the header, from the sights of every stream (`sights[s]` for stream s).

    `boot`: resamplings for each lens's error bar; 0 skips it (each costs one more fit).
    """
    var n_streams = len(tour.session.streams)
    if len(sights) != n_streams:
        raise Error("tour_calibration: " + String(len(sights)) + " lists of sights for " + String(n_streams) + " streams")
    var cal = TourCalibration()
    var out = JsonWriter()
    out.begin_object()
    out.member("tour", tour.dir)
    out.member("square_m", square_m)
    if square_y_m > 0.0 and square_y_m != square_m:
        out.member("square_y_m", square_y_m)
    out.key("streams")
    out.begin_array()

    # ── 1 and 2: each camera's lens, then the board's pose at each frame ──
    cal.say("1. the lenses")
    for s in range(n_streams):
        var w = tour.session.streams[s].width
        var h = tour.session.streams[s].height
        var name = tour.session.streams[s].name.copy()
        if len(sights[s]) < MIN_VIEWS:
            raise Error("tour_calibration: stream '" + name + "' sees the board in " + String(len(sights[s])) + " frames: " + String(MIN_VIEWS) + " at least for a lens")
        var views = CalibViews()
        for i in range(len(sights[s])):
            views.add(sights[s][i].obj.copy(), sights[s][i].img.copy())
        var fit = calibrate_fisheye(views, w, h)
        cal.say("  " + name + ": " + String(fit.lens))
        cal.say("    residual " + r3(fit.rms) + " px over " + String(len(fit.used)) + " views, " + String(len(fit.dropped)) + " dropped")
        out.begin_object()
        out.member("name", name)
        out.member("width", w)
        out.member("height", h)
        out.member("model", "fisheye")
        out.key("intrinsics")
        out.begin_array()
        out.number(fit.lens.fx)
        out.number(fit.lens.fy)
        out.number(fit.lens.cx)
        out.number(fit.lens.cy)
        out.end_array()
        out.key("dist")
        out.begin_array()
        out.number(fit.lens.k1)
        out.number(fit.lens.k2)
        out.number(fit.lens.k3)
        out.number(fit.lens.k4)
        out.end_array()
        out.member("rms_px", fit.rms)
        out.member("views", len(fit.used))
        if boot > 0:
            # the error bar: how far the map to a 94 x 68 degree pinhole moves when the views are resampled
            var sp = undistort_spread_parts(views, fit, Pinhole.sim(68.0, 1280, 800), boot)
            cal.say("    under resampling: " + String(sp))
            out.member("spread_focal_pct", sp.scale_pct)
            out.member("spread_shift_deg", sp.shift_deg)
            out.member("spread_shape_px", sp.shape_px)
        var good = solve_poses(sights[s], fit.lens, 3.0)
        cal.say("    the board's pose solved in " + String(good) + " frames")
        out.end_object()
        cal.lenses.append(fit.lens)
        cal.rms.append(fit.rms)
    out.end_array()

    cal.poses_csv = String("frame,stream,rx,ry,rz,tx,ty,tz,rms_px,corners\n")
    for s in range(n_streams):
        for i in range(len(sights[s])):
            if len(sights[s][i].r) != 9:
                continue
            var rv = rotvec(sights[s][i].r)
            cal.poses_csv += String(sights[s][i].frame) + "," + tour.session.streams[s].name + "," + String(rv[0]) + "," + String(rv[1]) + ","
            cal.poses_csv += String(rv[2]) + "," + String(sights[s][i].t[0]) + "," + String(sights[s][i].t[1]) + "," + String(sights[s][i].t[2]) + ","
            cal.poses_csv += String(sights[s][i].rms) + "," + String(sights[s][i].corners()) + "\n"

    # ── 3: every other camera from the first ──
    out.key("pairs")
    out.begin_array()
    if n_streams > 1:
        cal.say("2. the pair")
    var at0 = _by_frame(sights[0], len(tour.frames))
    for s in range(1, n_streams):
        var at1 = _by_frame(sights[s], len(tour.frames))
        var rx = List[Float64]()
        var ry = List[Float64]()
        var rz = List[Float64]()
        var cx = List[Float64]()
        var cy = List[Float64]()
        var cz = List[Float64]()
        var length = List[Float64]()
        for f in range(len(tour.frames)):
            if at0[f] < 0 or at1[f] < 0:
                continue
            # a point of camera 0 in camera s: x_s = R x_0 + t
            var r = _mul(sights[s][at1[f]].r, _tr(sights[0][at0[f]].r))
            var rt = _apply(r, sights[0][at0[f]].t)
            var t: List[Float64] = [sights[s][at1[f]].t[0] - rt[0], sights[s][at1[f]].t[1] - rt[1], sights[s][at1[f]].t[2] - rt[2]]
            var rv = rotvec(r)
            rx.append(rv[0])
            ry.append(rv[1])
            rz.append(rv[2])
            # where camera s stands in camera 0's frame
            var c = _apply(_tr(r), [-t[0], -t[1], -t[2]])
            cx.append(c[0])
            cy.append(c[1])
            cz.append(c[2])
            length.append(sqrt(c[0] * c[0] + c[1] * c[1] + c[2] * c[2]))
        if len(rx) < MIN_PAIR_FRAMES:
            raise Error("tour_calibration: only " + String(len(rx)) + " frames show the board to both cameras")
        cal.say("  " + tour.session.streams[s].name + " from " + tour.session.streams[0].name + ", over " + String(len(rx)) + " frames (median, and spread across frames):")
        cal.say("    stands at x " + r3(median(cx) * 1000.0) + " (" + r3(spread(cx) * 1000.0) + ")  y " + r3(median(cy) * 1000.0) + " (" + r3(spread(cy) * 1000.0)
                + ")  z " + r3(median(cz) * 1000.0) + " (" + r3(spread(cz) * 1000.0) + ") mm in the first camera's frame (x right, y down, z forwards)")
        cal.say("    baseline " + r3(median(length) * 1000.0) + " mm (" + r3(spread(length) * 1000.0) + ")")
        cal.say("    turned by x " + r3(deg(median(rx))) + " (" + r3(deg(spread(rx))) + ")  y " + r3(deg(median(ry))) + " (" + r3(deg(spread(ry)))
                + ")  z " + r3(deg(median(rz))) + " (" + r3(deg(spread(rz))) + ") degrees")
        if s == 1:
            cal.baseline_m = median(length)
        out.begin_object()
        out.member("from", tour.session.streams[0].name)
        out.member("to", tour.session.streams[s].name)
        out.member("frames", len(rx))
        out.key("rotation_vector")
        out.begin_array()
        out.number(median(rx))
        out.number(median(ry))
        out.number(median(rz))
        out.end_array()
        out.key("position_in_from")
        out.begin_array()
        out.number(median(cx))
        out.number(median(cy))
        out.number(median(cz))
        out.end_array()
        out.member("baseline_m", median(length))
        out.member("baseline_spread_m", spread(length))
        out.end_object()
    out.end_array()

    # ── 4: the neck against the images ──
    cal.say("3. the neck against the images (first camera)")
    var pans = Turns()
    var tilts = Turns()
    var checked = 0
    for p in range(len(tour.placements)):
        var pp = Turns()
        var tt = Turns()
        neck_turns(tour, sights[0], pp, tt, p)
        if len(pp.ax) + len(tt.ax) == 0:
            continue
        checked += 1
        var line = "  placement " + String(p) + " (" + tour.placements[p].station + "):"
        if len(pp.ax) > 0:
            line += " pan turns seen / read " + r3(pp.seen / pp.servo) + " over " + String(len(pp.ax)) + " pairs, worst " + r3(deg(pp.worst)) + " deg;"
        if len(tt.ax) > 0:
            line += " tilt " + r3(tt.seen / tt.servo) + " over " + String(len(tt.ax)) + ", worst " + r3(deg(tt.worst)) + " deg"
        cal.say(line)
        if max(pp.worst, tt.worst) > BOARD_MOVED:
            cal.moved.append(p)
            cal.say("    THE BOARD MOVED during this sweep (was it held by hand?): left out of the neck's check below. Its")
            cal.say("    frames still serve the lenses, and they widen the spread of the pair")
        else:
            neck_turns(tour, sights[0], pans, tilts, p)
    if checked > 0 and len(cal.moved) == checked:
        cal.say("  no placement kept its board still: the neck is not checked, and the pair is only as good as its spread")
    out.key("neck")
    out.begin_object()
    if len(cal.moved) > 0:
        out.key("placements_board_moved")
        out.begin_array()
        for i in range(len(cal.moved)):
            out.integer(cal.moved[i])
        out.end_array()
    if len(pans.ax) > 0:
        # a pan to the left turns the camera about the neck's pan axis; in the camera's frame (y down) a level
        # camera sees that axis as (0, 1, 0), and one looking up by e as (0, cos e, -sin e)
        var elev = List[Float64]()
        var roll = List[Float64]()
        for i in range(len(pans.ax)):
            elev.append(atan2(-pans.az[i], pans.ay[i]) - pans.tilt[i])
            roll.append(atan2(pans.ax[i], sqrt(pans.ay[i] * pans.ay[i] + pans.az[i] * pans.az[i])))
        cal.pan_ratio = pans.seen / pans.servo
        cal.say("  placements with a still board: pan turns seen / read = " + r3(cal.pan_ratio) + " over " + String(len(pans.ax)) + " pairs")
        cal.say("    the camera looks " + r3(deg(median(elev))) + " deg (" + r3(deg(spread(elev))) + ") ABOVE where the tilt servo says, measured from the pan axis")
        cal.say("    and is rolled " + r3(deg(median(roll))) + " deg (" + r3(deg(spread(roll))) + ") about its view, same reference")
        out.member("pan_seen_over_read", cal.pan_ratio)
        out.member("pan_pairs", len(pans.ax))
        out.member("camera_elevation_minus_tilt_rad", median(elev))
        out.member("camera_roll_rad", median(roll))
    if len(tilts.ax) > 0:
        # looking up is a turn about the camera's -x when the tilt axis is the camera's x
        var yaw = List[Float64]()
        var skew = List[Float64]()
        for i in range(len(tilts.ax)):
            yaw.append(atan2(tilts.az[i], -tilts.ax[i]))
            skew.append(atan2(tilts.ay[i], -tilts.ax[i]))
        cal.tilt_ratio = tilts.seen / tilts.servo
        cal.say("  placements with a still board: tilt turns seen / read = " + r3(cal.tilt_ratio) + " over " + String(len(tilts.ax)) + " pairs")
        cal.say("    the tilt axis is " + r3(deg(median(skew))) + " deg (" + r3(deg(spread(skew))) + ") out of the camera's horizontal and "
                + r3(deg(median(yaw))) + " deg (" + r3(deg(spread(yaw))) + ") out of its image plane")
        out.member("tilt_seen_over_read", cal.tilt_ratio)
        out.member("tilt_pairs", len(tilts.ax))
        out.member("tilt_axis_skew_rad", median(skew))
        out.member("tilt_axis_yaw_rad", median(yaw))
    out.end_object()
    out.end_object()
    cal.json = out.done() + "\n"
    return cal^


def write_calibration(dir: String, cal: TourCalibration) raises:
    """`pair_calibration.json` and `board_poses.csv` in the tour's folder; nothing else is touched."""
    write_text_atomic(dir + "/board_poses.csv", cal.poses_csv)
    write_text_atomic(dir + "/pair_calibration.json", cal.json)
