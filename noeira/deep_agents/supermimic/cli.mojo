"""SuperMimic's entry programs — what they share: arguments, stores, run names.

The programs' cores (`entry_train`, `entry_prompt_train`, `entry_eval`,
`entry_prompt_eval`, `entry_viewer`) are generic over the robot; a program is
a thin `main` that picks a robot and calls one of them. These are the pieces
every core uses: the argument readers, the four ways the programs load a
library from stores (kept apart: their clip limits and messages differ, and a
program's output must not change with the move), and `SMRunNames`, what a
robot's main says about its runs.
"""

from std.builtin.sort import sort
from std.os import listdir
from std.os.path import isdir
from std.sys import argv

from noeira.data.store import TrajectoryStore
from noeira.deep_agents.supermimic.motion_library import SMMotionLibrary
from noeira.deep_agents.supermimic.robot import SMDims, TrackingRobot
from noeira.nn.constants import DT


def sm_args() -> List[String]:
    """`argv[1:]`."""
    var raw = argv()
    var args = List[String]()
    for i in range(1, len(raw)):
        args.append(String(raw[i]))
    return args^


def sm_opt(args: List[String], name: String, fallback: String) -> String:
    for i in range(len(args) - 1):
        if args[i] == name:
            return String(args[i + 1])
    return fallback


def sm_flag(args: List[String], name: String) -> Bool:
    for i in range(len(args)):
        if args[i] == name:
            return True
    return False


def sm_ints_after(args: List[String], name: String) raises -> List[Int]:
    """The integers that follow `name`, up to the next `--` option."""
    var out = List[Int]()
    for i in range(len(args)):
        if args[i] == name:
            var j = i + 1
            while j < len(args) and not args[j].startswith("--"):
                out.append(Int(args[j]))
                j += 1
    return out^


def sm_q0[R: TrackingRobot]() -> List[Float64]:
    """The robot's default joint angles."""
    var q0 = List[Float64](length=R.NDOF, fill=0.0)
    for j in range(R.NDOF):
        q0[j] = R.default_joint_pos(j)
    return q0^


def sm_store_paths(spec: String, require: Bool = False) raises -> List[String]:
    """`--store`: one store, a comma-separated list, or a directory (every
    `*.h5` in it, sorted: an import split in shards / chunks). `require`:
    raise when it names none."""
    var out = List[String]()
    if isdir(spec):
        var names = List[String]()
        for n in listdir(spec):
            if String(n).endswith(".h5"):
                names.append(String(n))
        sort(names)
        for k in range(len(names)):
            out.append(spec + "/" + names[k])
    else:
        for part in spec.split(","):
            out.append(String(part))
    if require and len(out) == 0:
        raise Error("no store in " + spec)
    return out^


def sm_library_sized[R: TrackingRobot](spec: String, max_clips: Int) raises -> SMMotionLibrary[R]:
    """The clips of every store, concatenated (each store's episodes are
    contiguous from row 0); `max_clips` > 0 stops after that many. Two passes:
    the clips' lengths first, so the rows are allocated ONCE at their final
    size (grown store by store, the full SEED's 13.4 GB of rows peaked near
    twice that on the host), then each store's rows into their place. The
    tracker's trainer."""
    comptime S = SMDims[R].S
    var paths = sm_store_paths(spec, require=True)
    var lens = List[Int]()
    var take = List[Int]()          # rows taken from each store
    var total = 0
    for p in range(len(paths)):
        if max_clips > 0 and len(lens) >= max_clips:
            break
        var st = TrajectoryStore(paths[p])
        var n_ep = st.n_episodes()
        if max_clips > 0:
            n_ep = min(n_ep, max_clips - len(lens))
        var rows_n = 0
        for e in range(n_ep):
            var l = Int(st.episodes.ep_len[e])
            lens.append(l)
            rows_n += l
        take.append(rows_n)
        total += rows_n
    var rows = List[Scalar[DT]](length=total * S, fill=0)
    var o = 0
    for p in range(len(take)):
        var st = TrajectoryStore(paths[p])
        var refc = st.load_column[DType.float32](String("ref"))
        for i in range(take[p] * S):
            rows[o + i] = refc[i]
        o += take[p] * S
    var frames = len(rows) // S
    print("  library:", len(lens), "clips,", frames, "frames (", Float64(frames) / 50.0 / 3600.0, "h ) from", len(paths), "store(s)")
    return SMMotionLibrary[R](rows^, lens, sm_q0[R]())


def sm_library_grown[R: TrackingRobot](spec: String, max_clips: Int) raises -> SMMotionLibrary[R]:
    """The clips of every store, grown store by store; `max_clips` > 0 stops
    after that many. The benchmark's."""
    comptime S = SMDims[R].S
    var paths = sm_store_paths(spec)
    var lens = List[Int]()
    var rows = List[Scalar[DT]]()
    for p in range(len(paths)):
        if max_clips > 0 and len(lens) >= max_clips:
            break
        var st = TrajectoryStore(paths[p])
        var refc = st.load_column[DType.float32](String("ref"))
        var n_ep = st.n_episodes()
        if max_clips > 0:
            n_ep = min(n_ep, max_clips - len(lens))
        var rows_n = 0
        for e in range(n_ep):
            var l = Int(st.episodes.ep_len[e])
            lens.append(l)
            rows_n += l
        var o = len(rows)
        rows.resize(o + rows_n * S, 0)
        for i in range(rows_n * S):
            rows[o + i] = refc[i]
    print("  library:", len(lens), "clips,", len(rows) // S, "frames from", len(paths), "store(s)")
    return SMMotionLibrary[R](rows^, lens, sm_q0[R]())


def sm_library_first[R: TrackingRobot](spec: String, max_clips: Int) raises -> SMMotionLibrary[R]:
    """The first `max_clips` clips (0 = all), silently. The prompt interface's
    trainer and benchmark."""
    comptime S = SMDims[R].S
    var paths = sm_store_paths(spec)
    var lens = List[Int]()
    var rows = List[Scalar[DT]]()
    for p in range(len(paths)):
        var st = TrajectoryStore(paths[p])
        var refc = st.load_column[DType.float32](String("ref"))
        var n_ep = st.n_episodes()
        var n_rows = 0
        for e in range(n_ep):
            if max_clips > 0 and len(lens) >= max_clips:
                break
            var l = Int(st.episodes.ep_len[e])
            lens.append(l)
            n_rows += l
        var o = len(rows)
        rows.resize(o + n_rows * S, 0)
        for i in range(n_rows * S):
            rows[o + i] = refc[i]
        if max_clips > 0 and len(lens) >= max_clips:
            break
    return SMMotionLibrary[R](rows^, lens, sm_q0[R]())


def sm_library_upto[R: TrackingRobot](spec: String, upto: Int) raises -> SMMotionLibrary[R]:
    """Clips 0 .. upto of the stores, in order (enough for the chosen ones). The viewer's."""
    comptime S = SMDims[R].S
    var paths = sm_store_paths(spec)
    var lens = List[Int]()
    var rows = List[Scalar[DT]]()
    for p in range(len(paths)):
        if len(lens) > upto:
            break
        var st = TrajectoryStore(paths[p])
        var refc = st.load_column[DType.float32](String("ref"))
        var n_ep = min(st.n_episodes(), upto + 1 - len(lens))
        var rows_n = 0
        for e in range(n_ep):
            var l = Int(st.episodes.ep_len[e])
            lens.append(l)
            rows_n += l
        var o = len(rows)
        rows.resize(o + rows_n * S, 0)
        for i in range(rows_n * S):
            rows[o + i] = refc[i]
    return SMMotionLibrary[R](rows^, lens, sm_q0[R]())


struct SMRunNames(Copyable, Movable):
    """What a robot's main says about the runs a core records: the run's
    project (`projects/<project>/runs/`), its env name for the monitor, the
    driver (the main's path), a suffix to the core's slug, and extra config
    entries, logged where the core logs the robot's own settings."""
    var project: String
    var env: String
    var driver: String
    var slug_suffix: String
    var keys: List[String]
    var values: List[String]

    def __init__(out self, project: String, env: String, driver: String, slug_suffix: String = String("")):
        self.project = project
        self.env = env
        self.driver = driver
        self.slug_suffix = slug_suffix
        self.keys = List[String]()
        self.values = List[String]()

    def add_config(mut self, key: String, value: String):
        self.keys.append(key)
        self.values.append(value)
