"""Shared by `test_localise_depth` and `bench_localise_depth`: a depth camera
(and the 16-ring, as the reference) carried through the public room.

`test_localise`'s setting — `assets/lidar_room.xml`, a standing G1 placed
along an ellipse at 0.5 m/s, 50 Hz control, a frozen prior map from a scripted
tour with TRUE poses — with the scans taken by the G1's `head_camera` (pitched
44 deg down) as a D435-class depth camera.

EVERY IMAGE IS TAKEN ONCE. The robot is carried, so a scan depends on the true
path only, never on the estimate: the scans of the path are stored (`Tape`),
then replayed through any map, matcher setting and odometry (`replay`).
"""

from std.math import abs, cos, sin, sqrt, pi, atan2
from std.python import Python, PythonObject

from noeira.physics3d.fields import DynDims
from noeira.perception import (
    LidarMount,
    LidarSpec,
    DepthCameraSpec,
    load_lidar_spec,
    load_depth_spec,
    lidar_directions,
    lidar_scan_cpu,
    lidar_mount_world,
    depth_directions,
    depth_scan_cpu,
    depth_mount_from_mjcf_camera,
    depth_endpoints_world,
    limit_hit_range,
    VoxelMap,
    scan_endpoints_world,
    OdometrySpec,
    wrap_angle,
    ScanToMapSlam,
)
from mj_reference import DT, Built, quat_axis, qmul, set_pose_and_check_fk

comptime SCENE = "tests/perception/assets/lidar_room.xml"
comptime X0 = -3.2
comptime Y0 = -2.7
comptime X1 = 3.2
comptime Y1 = 2.7
comptime RES = 0.05
comptime Z_LO = 0.05
comptime Z_HI = 1.45
comptime DTC = 0.02        # 50 Hz control
comptime STORE_EVERY = 10  # scans stored at 5 Hz
comptime CX = 0.1
comptime CY = 0.0
comptime RX = 1.5
comptime RY = 0.8
comptime SPEED = 0.5
comptime LAPS = 6          # 90 s, 45 m: long enough for dead reckoning to leave the match window
comptime KEEP = 6000       # hits kept per path scan (in the map's height band, evenly strided)


struct Rig(Movable):
    var b: Built
    var mjm: PythonObject
    var mjd: PythonObject
    var depth: DepthCameraSpec
    var ddirs: List[Float64]
    var lidar: LidarSpec
    var ldirs: List[Float64]
    var lmount: LidarMount
    var cam_mount: LidarMount
    var self_geom: List[Bool]
    var nq: Int
    var frame: Int

    def __init__(out self, depth_path: String) raises:
        var mujoco = Python.import_module("mujoco")
        self.mjm = mujoco.MjModel.from_xml_path(SCENE)
        self.mjd = mujoco.MjData(self.mjm)
        self.b = Built(SCENE)
        self.nq = self.b.dims.get_nq()
        var root = Int(py=self.mjm.jnt_bodyid[0])
        var torso = Int(py=mujoco.mj_name2id(self.mjm, mujoco.mjtObj.mjOBJ_BODY, "robot_torso_link"))
        var cam = Int(py=mujoco.mj_name2id(self.mjm, mujoco.mjtObj.mjOBJ_CAMERA, "robot_head_camera"))
        self.depth = load_depth_spec(depth_path)
        self.ddirs = depth_directions(self.depth)
        self.lidar = load_lidar_spec("noeira/perception/zoo/rings16_100m.lidar")
        self.ldirs = lidar_directions(self.lidar, 0)
        self.lmount = LidarMount.on_body(torso, 0.05, 0.0, 0.47)
        self.cam_mount = depth_mount_from_mjcf_camera(self.b.m, cam)
        var ng = self.b.dims.get_ngeom()
        self.self_geom = List[Bool](length=ng, fill=False)
        for g in range(ng):
            self.self_geom[g] = Int(py=self.mjm.body_rootid[Int(py=self.mjm.geom_bodyid[g])]) == root
        self.frame = 0

    def place(mut self, x: Float64, y: Float64, yaw: Float64) raises:
        var q = List[Float64](length=self.nq, fill=0.0)
        q[0] = x
        q[1] = y
        q[2] = 0.793
        var qy = quat_axis(0, 0, 1, yaw)
        for k in range(4):
            q[3 + k] = qy[k]
        _ = set_pose_and_check_fk(self.b, self.mjm, self.mjd, q)

    def mount(self, level: Bool, pan: Float64) -> LidarMount:
        """The camera's mount: its own (44 deg down) or level, panned by
        `pan` about the mount body's z (vertical while the robot stands)."""
        var m = self.cam_mount
        var q: List[Float64] = [m.qw, m.qx, m.qy, m.qz]
        if level:
            q = [1.0, 0.0, 0.0, 0.0]
        var qp = qmul(quat_axis(0, 0, 1, pan), q)
        return LidarMount(m.body, m.px, m.py, m.pz, qp[0], qp[1], qp[2], qp[3])

    def scan_depth(
        mut self, level: Bool, pans: List[Float64], stride: Int,
        mut ends: List[Float64], mut hits: List[Bool],
    ) raises -> Tuple[Float64, Float64, Float64]:
        """One scan = one image per pan angle, from the current pose: world
        endpoints (all hits) and the sensor origin."""
        ends = List[Float64]()
        hits = List[Bool]()
        var o = (0.0, 0.0, 0.0)
        for pi_ in range(len(pans)):
            var mt = self.mount(level, pans[pi_])
            var pose = lidar_mount_world(self.b.d, mt)
            var z = List[Float64]()
            var g = List[Int]()
            depth_scan_cpu[DT, DynDims, 1](self.b.d, self.b.m, self.depth, mt, self.ddirs, z, g, 0, self.frame, self.frame)
            var e = List[Float64]()
            var h = List[Bool]()
            depth_endpoints_world(pose[0], pose[1], self.ddirs, z, g, self.self_geom, stride, e, h)
            for k in range(len(e)):
                ends.append(e[k])
            for k in range(len(h)):
                hits.append(h[k])
            self.frame += 1
            o = (pose[0].x, pose[0].y, pose[0].z)
        return o

    def scan_lidar(mut self, mut ends: List[Float64], mut hits: List[Bool]) raises -> Tuple[Float64, Float64, Float64]:
        var pose = lidar_mount_world(self.b.d, self.lmount)
        var r = List[Float64]()
        var g = List[Int]()
        lidar_scan_cpu[DT, DynDims, 1](self.b.d, self.b.m, self.lidar, self.lmount, self.ldirs, r, g, 0, self.frame, self.frame)
        scan_endpoints_world(pose[0], pose[1], self.ldirs, r, g, self.self_geom, 8.0, ends, hits)
        self.frame += 1
        return (pose[0].x, pose[0].y, pose[0].z)


def tour(
    mut rig: Rig, use_lidar: Bool, level: Bool, pans: List[Float64], headings: Int,
    stops: Int = 6, hit_range: Float64 = 0.0, noiseless: Bool = False,
) raises -> List[Bool]:
    """The prior map: `test_localise`'s six stops (plus six on the path when
    `stops` = 12), `headings` headings, three scans each, TRUE poses, frozen.

    `hit_range` > 0: `perception.limit_hit_range` on every scan (far returns
    only clear). `noiseless`: the camera's error model off — what its geometry
    alone can map."""
    var vm = VoxelMap(X0, Y0, X1, Y1, Z_LO, Z_HI, RES, RES)
    var wx: List[Float64] = [0.0, -1.4, 1.8, 0.3, 0.2, 2.2, 1.6, 0.85, -0.65, -1.4, -0.65, 0.85]
    var wy: List[Float64] = [0.0, 0.2, 0.6, 1.6, -1.5, -1.4, 0.0, 0.69, 0.69, 0.0, -0.69, -0.69]
    var real = rig.depth.copy()
    if noiseless:
        rig.depth = real.ideal()
    for w in range(stops):
        for h in range(headings):
            rig.place(wx[w], wy[w], Float64(h) * 2.0 * pi / Float64(headings) + 0.3 * Float64(w))
            for _ in range(3):
                var ends = List[Float64]()
                var hits = List[Bool]()
                var o: Tuple[Float64, Float64, Float64]
                if use_lidar:
                    o = rig.scan_lidar(ends, hits)
                else:
                    o = rig.scan_depth(level, pans, 1, ends, hits)
                limit_hit_range(o[0], o[1], o[2], ends, hits, hit_range)
                vm.integrate_scan(o[0], o[1], o[2], ends, hits)
    rig.depth = real^
    return vm.occupied_2d()


def path(t: Float64) -> Tuple[Float64, Float64, Float64, Float64, Float64]:
    """`test_localise._path`: (x, y, yaw, v_forward, yaw_rate) on the ellipse."""
    var omega = SPEED / sqrt(0.5 * (RX * RX + RY * RY))
    var th = omega * t
    var x = CX + RX * cos(th)
    var y = CY + RY * sin(th)
    var dx = -RX * omega * sin(th)
    var dy = RY * omega * cos(th)
    var ddx = -RX * omega * omega * cos(th)
    var ddy = -RY * omega * omega * sin(th)
    var v = sqrt(dx * dx + dy * dy)
    var yaw = atan2(dy, dx)
    var w = (dx * ddy - dy * ddx) / (v * v)
    return (x, y, yaw, v, w)


def steps() -> Int:
    var omega = SPEED / sqrt(0.5 * (RX * RX + RY * RY))
    return Int(Float64(LAPS) * 2.0 * pi / omega / DTC)


struct Tape(Movable):
    """The images of the path, one scan every `STORE_EVERY` steps."""

    var ends: List[List[Float64]]
    var hits: List[List[Bool]]
    var ox: List[Float64]
    var oy: List[Float64]
    var oz: List[Float64]

    def __init__(out self):
        self.ends = List[List[Float64]]()
        self.hits = List[List[Bool]]()
        self.ox = List[Float64]()
        self.oy = List[Float64]()
        self.oz = List[Float64]()


def _thin(
    ends: List[Float64], hits: List[Bool], ox: Float64, oy: Float64, near: Float64,
    mut e2: List[Float64], mut h2: List[Bool],
):
    """The hits in the map's height band (and, with `near` > 0, within that
    horizontal distance of the sensor), at most `KEEP`, evenly strided: all a
    frozen-map match can use of a scan (`base_frame_points` drops the rest),
    so a 90 s tape fits in memory."""
    var keep = List[Int]()
    for b in range(len(hits)):
        if not hits[b] or ends[3 * b + 2] < Z_LO or ends[3 * b + 2] > Z_HI:
            continue
        if near > 0.0 and (ends[3 * b] - ox) ** 2 + (ends[3 * b + 1] - oy) ** 2 > near * near:
            continue
        keep.append(b)
    var step = max(1, (len(keep) + KEEP - 1) // KEEP)
    e2 = List[Float64]()
    h2 = List[Bool]()
    for k in range(0, len(keep), step):
        var b = keep[k]
        e2.append(ends[3 * b])
        e2.append(ends[3 * b + 1])
        e2.append(ends[3 * b + 2])
        h2.append(True)


def record(mut rig: Rig, use_lidar: Bool, level: Bool, pans: List[Float64]) raises -> Tape:
    """The scans of the path, one every `STORE_EVERY` control steps."""
    var tape = Tape()
    var n = steps()
    for k in range(STORE_EVERY, n + 1, STORE_EVERY):
        var tp = path(Float64(k) * DTC)
        rig.place(tp[0], tp[1], tp[2])
        var ends = List[Float64]()
        var hits = List[Bool]()
        var o: Tuple[Float64, Float64, Float64]
        if use_lidar:
            o = rig.scan_lidar(ends, hits)
        else:
            o = rig.scan_depth(level, pans, 1, ends, hits)
        var e2 = List[Float64]()
        var h2 = List[Bool]()
        _thin(ends, hits, o[0], o[1], 0.0, e2, h2)
        tape.ends.append(e2^)
        tape.hits.append(h2^)
        tape.ox.append(o[0])
        tape.oy.append(o[1])
        tape.oz.append(o[2])
    return tape^


def near_tape(tape: Tape, near: Float64) -> Tape:
    """The same scans with only the points within `near` metres of the sensor
    — the gate on the MATCH side, which the bench shows to be harmful."""
    var t = Tape()
    for i in range(len(tape.hits)):
        var e2 = List[Float64]()
        var h2 = List[Bool]()
        _thin(tape.ends[i], tape.hits[i], tape.ox[i], tape.oy[i], near, e2, h2)
        t.ends.append(e2^)
        t.hits.append(h2^)
        t.ox.append(tape.ox[i])
        t.oy.append(tape.oy[i])
        t.oz.append(tape.oz[i])
    return t^


@fieldwise_init
struct Run(Copyable, Movable):
    var rms: Float64
    var worst: Float64
    var worst_yaw: Float64
    var matched: Int
    var scans: Int


def replay(
    tape: Tape, prior: List[Bool], spec: OdometrySpec, seed: Int, every: Int,
    prefer_prior: Float64 = 0.0, max_points: Int = 1500, score_min: Float64 = 0.3,
) raises -> Run:
    """Odometry + matching in the frozen `prior`, a scan every `every` control
    steps (a multiple of `STORE_EVERY`; 0 = dead reckoning only)."""
    var n_steps = steps()
    var s = ScanToMapSlam.frozen(spec, seed, prior, X0, Y0, X1, Y1, Z_LO, Z_HI, RES,
                                 score_min=score_min, max_points=max_points)
    s.prefer_prior = prefer_prior
    var p0 = path(0.0)
    s.start(p0[0], p0[1], p0[2])
    var se = 0.0
    var worst = 0.0
    var worst_yaw = 0.0
    for k in range(1, n_steps + 1):
        var tp = path(Float64(k) * DTC)
        var p = path((Float64(k) - 0.5) * DTC)
        s.predict(p[3], 0.0, p[4], DTC)
        if every > 0 and k % every == 0:
            var i = k // STORE_EVERY - 1
            var ends = tape.ends[i].copy()
            s.observe(ends, tape.hits[i], tape.ox[i], tape.oy[i], tape.oz[i], tp[0], tp[1], tp[2])
        var e = sqrt((s.odo.x - tp[0]) ** 2 + (s.odo.y - tp[1]) ** 2)
        se += e * e
        worst = max(worst, e)
        worst_yaw = max(worst_yaw, abs(wrap_angle(s.odo.yaw - tp[2])))
    return Run(sqrt(se / Float64(n_steps)), worst, worst_yaw * 180.0 / pi, s.matched, s.scans)


def over_seeds(
    tape: Tape, prior: List[Bool], spec: OdometrySpec, every: Int,
    prefer_prior: Float64 = 0.0, max_points: Int = 1500, score_min: Float64 = 0.3,
) raises -> Run:
    """Odometry seeds 100, 101, 102: the mean RMS, the worst error and the
    worst heading error of the three."""
    var out = Run(0.0, 0.0, 0.0, 0, 0)
    for seed in range(3):
        var r = replay(tape, prior, spec, 100 + seed, every, prefer_prior, max_points, score_min)
        out.rms += r.rms / 3.0
        out.worst = max(out.worst, r.worst)
        out.worst_yaw = max(out.worst_yaw, r.worst_yaw)
        out.matched += r.matched
        out.scans += r.scans
    return out^


def cells(occ: List[Bool]) -> Int:
    var n = 0
    for c in range(len(occ)):
        if occ[c]:
            n += 1
    return n
