"""The G1 box task (`noeira/envs/g1_hoi/`) against NablaPO's own code: the clip
at 50 Hz, what the task derives from it, and for 96 steps every observation,
reward term, ending and derivative.

    <venv>/bin/python tools/nablapo/dump_hoi_reference.py \\
        --nablapo references/NablaPO-e5ff5c1 --engine references/NablaEngine \\
        --menagerie references/mujoco_menagerie-main \\
        --clips ~/omniretarget/robot-object --out /tmp/g1_hoi
    pixi run mojo run -I . tests/envs/test_g1_hoi_task.mojo /tmp/g1_hoi [clip]

`[clip]`: the folder of the unpacked `.npz` (`noeira/envs/g1_hoi/clip.mojo`),
to read it as a user would; without it the clip is the dump's copy.

The reference's derivatives are JAX's, through its own forward: nothing of ours
is in them. Its steps are GIVEN (a state after, drawn at random around the
clip's): robots past the bounds that end an episode, joints past their range,
the box far or tipped, setpoints past theirs, steps that are refused.

Three things separate the reference from us, and set the tolerances:
- it keeps its constants and the clip in float32 (so do we, the clip), and
  its setpoints' range went through its scene's text (1e-6 of it);
- it builds its tables (the bodies of each frame) in float32, we in float64:
  the tables are compared at `TABLE_TOL`, and the steps are then run on ITS
  tables, so that a step's error is the step's;
- a derivative by `qpos` is compared in the dofs' directions, which is what
  the engine is given.

TIES. Where the axis of a shape is inside the box at a point equally near two
faces (`hoi_axis_point`), the normal is one face's or the other's by the last
bit, in the reference as here. Such a pair is not compared: it is checked to BE
a tie (the two faces' depths agree, and the reference's normal is the other
face's), and a row that has one within the distances the policy is told is not
compared for the two derivatives that read the distances.

A refused step (a speed past 1e3) is the environment's to detect: here the
dump says which rows are, and the state before is used as the task then does.
The original's `survival` is not ported (see `task.mojo`): its column of the
dump is not read.
"""

from std.math import abs, sqrt
from std.sys import argv

from noeira.envs.g1_hoi.clip import CLIP_NQ, CLIP_NV, hoi_clip, load_hoi_clip
from noeira.envs.g1_hoi.task import *
from noeira.envs.g1_joystick.task import (
    JOY_NU, JOY_PROPRIO, TAB_KP, TAB_LO, TAB_Q0, TAB_SOFT_LO, TERM_HEIGHT,
    TERM_TILT,
)
from noeira.envs.robots.unitree_g1_mjlab_hoi_xml import G1H_BOX_BODY
from noeira.io.npy import load_npy_f64
from noeira.nn.core.ptr import mptr
from noeira.physics3d.adjoint.integrate import qpos_to_tangent
from noeira.physics3d.fields import DynDims, Model
from noeira.physics3d.parser.expander import expand_mjcf
from noeira.physics3d.parser.full_parser import parse_xml_full
from noeira.physics3d.parser.runtime_load import (
    build_model_runtime, dims_from_flat, read_model_source,
)

comptime SCENE = "noeira/envs/robots/assets/unitree_g1_mjlab_hoi.xml"
comptime F64 = DType.float64
comptime TABLE_TOL: Float64 = 2e-5
# the dump's scalars: the twelve terms, `survival`, then the mixes
comptime S_SURVIVAL: Int = HOI_TERMS
comptime S_ACTOR: Int = HOI_TERMS + 1
comptime S_GOAL: Int = HOI_TERMS + 2
comptime S_CRITIC: Int = HOI_TERMS + 3
comptime S_CTRL: Int = HOI_TERMS + 4
comptime N_SCALARS: Int = HOI_TERMS + 5
comptime NJOINT: Int = JOY_NU + 2


struct Ref(Movable):
    """One array of the reference, a row a step (or a frame)."""

    var x: List[Float64]
    var cols: Int

    def __init__(out self, dir: String, name: String, rows: Int) raises:
        self.x = load_npy_f64(dir + "/" + name + ".npy")
        if len(self.x) % rows != 0:
            raise Error(name + ": not " + String(rows) + " rows")
        self.cols = len(self.x) // rows

    def at(self, row: Int, i: Int) -> Float64:
        return self.x[row * self.cols + i]

    def row[dt: DType](self, row: Int) -> List[Scalar[dt]]:
        var out = List[Scalar[dt]](capacity=self.cols)
        for i in range(self.cols):
            out.append(Scalar[dt](self.at(row, i)))
        return out^


struct Tally(Movable):
    var worst: Dict[String, Float64]
    var order: List[String]
    var fails: Int
    var tol: Float64

    def __init__(out self, tol: Float64):
        self.worst = Dict[String, Float64]()
        self.order = List[String]()
        self.fails = 0
        self.tol = tol

    def note(mut self, name: String, err: Float64, row: Int) raises:
        if name not in self.worst:
            self.order.append(name)
            self.worst[name] = 0
        if not (err <= self.worst[name]):
            self.worst[name] = err
        if not (err <= self.tol):
            self.fails += 1
            if self.fails <= 12:
                print("  FAIL", name, "row", row, "error", err)

    def same[dt: DType](
        mut self, name: String, row: Int, got: List[Scalar[dt]], want: Ref,
        offset: Int = 0, n: Int = -1, floor: Float64 = 1,
    ) raises:
        """The largest difference, as a part of the largest wanted (or of
        `floor`)."""
        var m = len(got) if n < 0 else n
        var big = floor
        var err = 0.0
        for i in range(m):
            big = max(big, abs(want.at(row, offset + i)))
        for i in range(m):
            var e = abs(Float64(got[i]) - want.at(row, offset + i))
            if not (e <= err):
                err = e
        self.note(name, err / big, row)

    def report(self) raises -> Int:
        for n in self.order:
            print("  ", n, self.worst[n])
        print("  failures:", self.fails)
        return self.fails


def _zeros[dt: DType](n: Int) -> List[Scalar[dt]]:
    return List[Scalar[dt]](length=n, fill=0)


def _cast[dt: DType](x: List[Float64]) -> List[Scalar[dt]]:
    var out = List[Scalar[dt]](capacity=len(x))
    for i in range(len(x)):
        out.append(Scalar[dt](x[i]))
    return out^


def check_clip(dir: String, clip: HoiClip, name: String) raises -> Int:
    """The clip at 50 Hz, its velocities, and the float32 they are kept in."""
    print("== the clip,", name)
    var t = Tally(1e-6)
    var want_q = Ref(dir, "ref_qpos", clip.frames)
    var want_v = Ref(dir, "ref_qvel", clip.frames)
    if want_q.cols != CLIP_NQ or want_v.cols != CLIP_NV:
        raise Error(
            "the reference has " + String(len(want_q.x) // CLIP_NQ)
            + " frames, the clip " + String(clip.frames)
        )
    var exact = 0
    for i in range(len(clip.qpos)):
        var e = abs(clip.qpos[i] - want_q.x[i])
        exact += 1 if e == 0 else 0
        t.note("qpos", e, i // CLIP_NQ)
    for i in range(len(clip.qvel)):
        var e = abs(clip.qvel[i] - want_v.x[i])
        exact += 1 if e == 0 else 0
        # a velocity is a difference of two float32 over 0.04 s
        t.note("qvel", e / max(1.0, abs(want_v.x[i])), i // CLIP_NV)
    print(
        "  frames", clip.frames, " numbers the same to the last bit", exact,
        "of", len(clip.qpos) + len(clip.qvel),
    )
    return t.report()


def check_signs(raw: List[Float64], fps: Float64, clip: HoiClip) raises -> Int:
    """A quaternion and its opposite are one rotation: a clip whose file
    changes their signs along the way is the same clip. (This one's file never
    does, so the dump cannot say.)"""
    print("== the clip, with the signs of a hundred frames' quaternions changed")
    var t = Tally(0)
    var other = raw.copy()
    var rows = len(raw) // CLIP_NQ
    if rows < 220:
        raise Error("a clip of 220 frames at least, to change the middle of")
    for i in range(100, 200):
        for k in range(4):
            other[i * CLIP_NQ + k] = -other[i * CLIP_NQ + k]  # the robot's
        for k in range(36, 40):
            if i % 2 == 0:  # the box's, every other frame
                other[i * CLIP_NQ + k] = -other[i * CLIP_NQ + k]
    var same = hoi_clip(other, fps)
    if same.frames != clip.frames:
        raise Error("the clip changed its length")
    for i in range(len(clip.qpos)):
        t.note("qpos", abs(clip.qpos[i] - same.qpos[i]), i // CLIP_NQ)
    for i in range(len(clip.qvel)):
        t.note("qvel", abs(clip.qvel[i] - same.qvel[i]), i // CLIP_NV)
    return t.report()


def check_tables(dir: String, tabs: HoiTables) raises -> Int:
    """The robot, the box, and what the task derives from each frame."""
    print("== the tables, tolerance", TABLE_TOL)
    var t = Tally(TABLE_TOL)
    var n = tabs.n

    def part(x: List[Float64], at: Int, count: Int) -> List[Float64]:
        var out = List[Float64](capacity=count)
        for i in range(count):
            out.append(x[at + i])
        return out^

    t.same("soft range", 0, part(tabs.tab, TAB_SOFT_LO, 2 * JOY_NU), Ref(dir, "const_soft", 1))
    t.same("setpoint range", 0, part(tabs.tab, TAB_LO, 2 * JOY_NU), Ref(dir, "const_ctrl", 1))
    var servo = Ref(dir, "const_servo", 1)  # kp, kd, effort, scale, q0
    t.same("servos", 0, part(tabs.tab, TAB_KP, 4 * JOY_NU), servo)
    t.same("pose of action 0", 0, part(tabs.tab, TAB_Q0, JOY_NU), servo, 4 * JOY_NU)
    t.same("box", 0, part(tabs.tab, H_BOX_HALF, 15), Ref(dir, "const_box", 1))
    var caps = List[Float64]()
    for p in range(HOI_PAIRS):
        caps.append(tabs.tab[H_CAPS + p * 8 + 7])
    for p in range(HOI_PAIRS):
        var o = H_CAPS + p * 8
        var sq = 0.0
        for c in range(3):
            var d = tabs.tab[o + 4 + c] - tabs.tab[o + 1 + c]
            sq += d * d
        caps.append(sqrt(sq) / 2)
    t.same("shapes: radius, half length", 0, caps, Ref(dir, "const_capsules", 1))
    var bodies = List[Float64]()
    for i in range(HOI_BODIES):
        bodies.append(tabs.tab[H_BODY + i] + 1)  # MuJoCo's id
    bodies.append(1.0)
    bodies.append(Float64(G1H_BOX_BODY))
    t.same("bodies", 0, bodies, Ref(dir, "const_bodies", 1))
    t.same("force is told", 0, part(tabs.tab, H_FORCE, HOI_PAIRS), Ref(dir, "const_force_mask", 1))
    t.same("pairs that count", 0, part(tabs.tab, H_PAIR_W, HOI_PAIRS), Ref(dir, "const_pair_weight", 1))
    var req = Ref(dir, "const_required", 1)
    var needed = List[Float64](length=HOI_PAIRS, fill=0)
    for i in range(req.cols):
        needed[Int(req.at(0, i))] = 1
    for p in range(HOI_PAIRS):
        t.note("pairs that a hold needs", abs(needed[p] - tabs.tab[H_REQ + p]), 0)
    var window = Ref(dir, "const_window", 1)  # weight, offsets, bounds, most
    t.note("ending: weight", abs(-HOI_DT * window.at(0, 0) - tabs.tab[H_WEIGHT + R_ENDING]), 0)
    t.note("ending: bounds", abs(window.at(0, 3) - TERM_HEIGHT) + abs(window.at(0, 4) - TERM_TILT), 0)
    t.note("most a step pays", abs(window.at(0, 5) - hoi_max_reward()), 0)

    var names: List[String] = [
        "ref_qpos", "ref_qvel", "ref_body_pos", "ref_body_R", "ref_body_lin",
        "ref_body_ang", "ref_box_R", "ref_pelvis_R", "ref_goal", "ref_labels",
    ]
    var places: List[Int] = [
        F_QPOS, F_QVEL, F_POS, F_ROT, F_LIN, F_ANG, F_BOX_ROT, F_PELVIS_ROT,
        F_GOAL, F_LABEL, F_REC,
    ]
    for k in range(len(names)):
        var want = Ref(dir, names[k], n)
        if want.cols != places[k + 1] - places[k]:
            raise Error(names[k] + " is not as wide as its place in a frame")
        for f in range(n):
            t.same(names[k], f, part(tabs.frames, f * F_REC + places[k], want.cols), want)
    var dmin = Ref(dir, "ref_dmin", n)
    var valid = Ref(dir, "ref_valid", n)
    var clear = 0
    var holds = 0
    for f in range(n):
        t.note("nearest shape", abs(tabs.nearest[f] - dmin.at(f, 0)), f)
        var ok = tabs.clear_start(f)
        clear += 1 if ok else 0
        t.note("clear start", abs((1.0 if ok else 0.0) - valid.at(f, 0)), f)
        for p in range(HOI_PAIRS):
            holds += Int(tabs.frames[f * F_REC + F_LABEL + p])
    print("  frames", n, " clear starts", clear, " pairs in contact, summed over the frames", holds)
    if clear == 0 or holds == 0 or clear == n:
        t.note("the clip has clear frames and held ones", 1, 0)
    return t.report()


def check_steps[dt: DType](
    dir: String, rows: Int, tol: Float64, tabs: HoiTables,
    mut mf: Model[F64, DynDims],
) raises -> Int where dt.is_floating_point():
    print("== the steps,", dt, " tolerance", tol)
    var t = Tally(tol)
    var tab = _cast[dt](tabs.tab)
    var tree = _cast[dt](tabs.tree)
    var n = tabs.n
    # the reference's own tables (float32): a step's error is then the step's
    var theirs = tabs.frames.copy()
    var names: List[String] = [
        "ref_body_pos", "ref_body_R", "ref_body_lin", "ref_body_ang",
        "ref_box_R", "ref_pelvis_R", "ref_goal", "ref_labels",
    ]
    var places: List[Int] = [
        F_POS, F_ROT, F_LIN, F_ANG, F_BOX_ROT, F_PELVIS_ROT, F_GOAL, F_LABEL,
    ]
    for k in range(len(names)):
        var want = Ref(dir, names[k], n)
        for f in range(n):
            for i in range(want.cols):
                theirs[f * F_REC + places[k] + i] = want.at(f, i)
    var frames = _cast[dt](theirs)
    var joints = _cast[dt](mf.joints.data)

    var i_f = Ref(dir, "in_frame", rows)
    var i_f2 = Ref(dir, "in_frame2", rows)
    var i_q0 = Ref(dir, "in_q0", rows)
    var i_q1 = Ref(dir, "in_q1", rows)
    var i_v1 = Ref(dir, "in_v1", rows)
    var i_a = Ref(dir, "in_action", rows)
    var i_prev = Ref(dir, "in_prev", rows)
    var i_force = Ref(dir, "in_force", rows)
    var i_touch = Ref(dir, "in_touch", rows)
    var i_miss = Ref(dir, "in_miss", rows)
    var o_scalars = Ref(dir, "out_scalars", rows)
    var o_hist = Ref(dir, "out_hist", rows)
    var o_goal = Ref(dir, "out_goal", rows)
    var o_critic = Ref(dir, "out_critic", rows)
    var o_actor = Ref(dir, "out_actor", rows)
    var o_ctrl = Ref(dir, "out_ctrl", rows)
    var o_prev = Ref(dir, "out_prev", rows)
    var o_q = Ref(dir, "out_q", rows)
    var o_v = Ref(dir, "out_v", rows)
    var o_dist = Ref(dir, "out_dist", rows)
    var o_normal = Ref(dir, "out_normal", rows)
    var o_contact = Ref(dir, "out_contact", rows)
    var o_errors = Ref(dir, "out_errors", rows)
    var o_hazard = Ref(dir, "out_hazard", rows)
    var o_miss = Ref(dir, "out_miss", rows)
    var o_bad = Ref(dir, "out_bad", rows)
    var o_dead = Ref(dir, "out_dead", rows)
    var o_over = Ref(dir, "out_over", rows)
    var j_q1 = Ref(dir, "jac_q1", rows)
    var j_v1 = Ref(dir, "jac_v1", rows)
    var j_a = Ref(dir, "jac_action", rows)
    var j_prev = Ref(dir, "jac_prev", rows)
    if o_scalars.cols != N_SCALARS or j_q1.cols != N_SCALARS * HOI_NQ:
        raise Error("the dump's scalars are not the ones this test reads")
    var mix_a = Ref(dir, "mix_actor", 1).row[dt](0)
    var mix_g = Ref(dir, "mix_goal", 1).row[dt](0)
    var mix_c = Ref(dir, "mix_critic", 1).row[dt](0)
    var mix_u = Ref(dir, "mix_ctrl", 1).row[dt](0)

    # what the rows met: a branch that none reached was not tested
    var ended = 0
    var refused = 0
    var at_end = 0
    var clipped = 0
    var touching = 0
    var inside = 0
    var near_cut = 0
    var far_cut = 0
    var past = 0
    var at_kink = 0  # joints at a bound of their soft range
    var missing = 0
    var near_ending = 0
    var ties = 0
    var tie_rows = 0
    var inside_compared = 0
    # rows that one bound alone decides: 10 % inside it and alive, 10 % outside
    # it and ended (height, lean, the box from its place, from its upright)
    var kept = List[Int](length=4, fill=0)
    var lost = List[Int](length=4, fill=0)
    # how near two faces' depths are for the last bit to choose between them
    var tie: Float64 = 1e-6 if dt == DType.float64 else 1e-4

    for r in range(rows):
        var f = Int(i_f.at(r, 0))
        var f2 = Int(i_f2.at(r, 0))
        var here = mptr(frames).unsafe_offset(f2 * F_REC)
        var a = i_a.row[dt](r)
        var before = i_prev.row[dt](r)
        var bad = o_bad.at(r, 0) > 0.5
        refused += 1 if bad else 0
        var q = i_q0.row[dt](r) if bad else i_q1.row[dt](r)
        var v = _zeros[dt](HOI_NV) if bad else i_v1.row[dt](r)
        var force = _zeros[dt](HOI_PAIRS) if bad else i_force.row[dt](r)
        var touch = _zeros[dt](2) if bad else i_touch.row[dt](r)
        t.same("state: qpos", r, q, o_q)
        t.same("state: qvel", r, v, o_v)

        # the servos
        var base = _zeros[dt](JOY_NU)
        var u = _zeros[dt](JOY_NU)
        var applied = _zeros[dt](JOY_NU)
        var cut = False
        for j in range(JOY_NU):
            base[j] = hoi_base(mptr(tab), mptr(frames), f, j)
            u[j] = hoi_ctrl(mptr(tab), j, base[j], a[j])
            applied[j] = hoi_applied(mptr(tab), j, base[j], a[j])
            cut = cut or abs(applied[j] - a[j]) > 1e-6
        clipped += 1 if cut else 0
        t.same("setpoints", r, u, o_ctrl)
        t.same("action as applied", r, applied, o_prev)

        var work = _zeros[dt](HOI_WORK)
        hoi_derive(mptr(tab), mptr(tree), mptr(q), mptr(v), mptr(work))
        var dist = _zeros[dt](HOI_PAIRS)
        var normal = _zeros[dt](HOI_PAIRS * 3)
        var contact = _zeros[dt](HOI_PAIRS)
        var some = False
        var tied = False  # a tie that the policy's distances carry
        var deep = False  # an axis inside the box, compared
        for p in range(HOI_PAIRS):
            dist[p] = hoi_dist(mptr(work), p)
            var nw = hoi_normal(mptr(tab), mptr(q), mptr(work), p)
            for c in range(3):
                normal[p * 3 + c] = nw[c]
            contact[p] = 1 if hoi_touches(mptr(work), p) else 0
            some = some or contact[p] > 0
            near_cut += 1 if dist[p] < -0.05 else 0
            far_cut += 1 if dist[p] > 0.3 else 0
            # the shape's axis is inside the box: by how much, a face each
            var x = hoi_axis_point(mptr(tab), mptr(q), mptr(work), p)
            var depth = List[Float64]()
            for c in range(3):
                depth.append(abs(Float64(x[c])) - tabs.tab[H_BOX_HALF + c])
            var top = 0
            for c in range(1, 3):
                if depth[c] > depth[top]:
                    top = c
            var second = (top + 1) % 3
            if depth[(top + 2) % 3] > depth[second]:
                second = (top + 2) % 3
            if depth[top] > 0:
                continue
            inside += 1
            if abs(depth[top] - tabs.tab[H_CAPS + p * 8 + 7] - Float64(dist[p])) > 1e-5:
                t.note("an axis inside the box is as deep as its nearest face", 1, r)
            if depth[top] - depth[second] > tie:
                deep = True
                continue
            ties += 1
            tied = tied or (dist[p] > -0.05 and dist[p] < 0.3)
            # the reference took one of the two faces: in the box's axes its
            # normal is along `top` or along `second`
            var theirs = 0.0
            var ours = 0.0
            for c in range(3):
                theirs += o_normal.at(r, p * 3 + c) * Float64(nw[c])
                ours += Float64(nw[c] * nw[c])
                normal[p * 3 + c] = Scalar[dt](o_normal.at(r, p * 3 + c))
            if abs(ours - 1) > 1e-4 or (abs(theirs) > 1e-4 and abs(theirs - 1) > 1e-4):
                t.note("at a tie, the reference's normal is ours or the other face's", 1, r)
        touching += 1 if some else 0
        tie_rows += 1 if tied else 0
        inside_compared += 1 if deep and not tied else 0
        t.same("distances", r, dist, o_dist, floor=0.1)
        t.same("normals", r, normal, o_normal)
        t.same("in contact", r, contact, o_contact)

        var seen = _zeros[dt](JOY_PROPRIO)
        hoi_proprio(mptr(tab), mptr(q), mptr(v), mptr(work), mptr(applied), mptr(seen))
        t.same("proprio", r, seen, o_hist, (HOI_HIST - 1) * JOY_PROPRIO)
        var miss_in = Scalar[dt](i_miss.at(r, 0))
        var one = _zeros[dt](1)
        one[0] = hoi_miss(mptr(tab), here, mptr(work), miss_in)
        missing += 1 if one[0] > 0 else 0
        t.same("steps without the hold", r, one, o_miss)
        var miss = one[0]
        var act = _zeros[dt](HOI_ACTOR)
        hoi_actor(mptr(tab), mptr(q), mptr(v), mptr(work), mptr(force), mptr(act))
        t.same("actor's blocks", r, act, o_actor)
        var goal = _zeros[dt](HOI_GOAL)
        hoi_goal(mptr(tab), mptr(frames), f2, mptr(work), mptr(goal))
        t.same("goal", r, goal, o_goal)
        var co = _zeros[dt](HOI_CRITIC)
        hoi_critic(
            mptr(tab), mptr(frames), f2, mptr(q), mptr(v), mptr(work),
            mptr(applied), mptr(force), mptr(touch), miss, mptr(co),
        )
        t.same("critic", r, co, o_critic)
        var e = hoi_errors(here, mptr(q))
        var errs: List[Scalar[dt]] = [e[0], e[1], e[2]]
        t.same("box's errors", r, errs, o_errors)
        var dead = bad or hoi_ended(here, mptr(q), mptr(work))
        ended += 1 if dead else 0
        one[0] = 1 if dead else 0
        t.same("ended", r, one, o_dead)
        var over = hoi_over(mptr(tab), f2)
        at_end += 1 if over else 0
        one[0] = 1 if over else 0
        t.same("the clip is over", r, one, o_over)
        for j in range(JOY_NU):
            if (
                q[7 + j] > tab[TAB_SOFT_LO + JOY_NU + j]
                or q[7 + j] < tab[TAB_SOFT_LO + j]
            ):
                past += 1
        var part: List[Float64] = [
            (TERM_HEIGHT - o_hazard.at(r, 0)) / TERM_HEIGHT,
            (TERM_TILT - o_hazard.at(r, 2)) / TERM_TILT,
            Float64(e[0]) / TERM_BOX, Float64(e[2]) / TERM_BOX_TILT,
        ]
        for k in range(4):
            var alone = not bad
            for i in range(4):
                alone = alone and (i == k or part[i] < 0.9)
            if alone and part[k] > 0.9 and part[k] < 1 and not dead:
                kept[k] += 1
            if alone and part[k] > 1 and part[k] < 1.1 and dead:
                lost[k] += 1
        # the margins that the penalty reads are the reference's
        if o_hazard.at(r, 0) < TERM_HEIGHT - 0.08 or o_hazard.at(r, 2) < TERM_TILT - 0.1:
            near_ending += 1

        for s in range(N_SCALARS):
            if s == S_SURVIVAL:
                continue
            var g_q = _zeros[dt](HOI_NQ)
            var g_v = _zeros[dt](HOI_NV)
            var g_a = _zeros[dt](JOY_NU)
            var g_applied = _zeros[dt](JOY_NU)
            var g_u = _zeros[dt](JOY_NU)
            var g_p = _zeros[dt](JOY_NU)
            var name: String
            hoi_clear(mptr(work))
            if s < HOI_TERMS:
                name = hoi_term_name(s)
                var only = tab.copy()
                for i in range(HOI_TERMS):
                    if i != s:
                        only[H_WEIGHT + i] = 0
                var terms = _zeros[dt](HOI_TERMS)
                one[0] = hoi_reward[dt, True](
                    mptr(only), here, mptr(q), mptr(applied), mptr(before),
                    mptr(terms), mptr(work), mptr(g_q), mptr(g_applied),
                    mptr(g_p),
                )
                t.same("value " + name, r, one, o_scalars, s, floor=0.02)
                if s == 0:  # all at once, without the gradient
                    var plain = _zeros[dt](HOI_TERMS)
                    var none = _zeros[dt](1)
                    _ = hoi_reward[dt, False](
                        mptr(tab), here, mptr(q), mptr(applied), mptr(before),
                        mptr(plain), mptr(work), mptr(none), mptr(none),
                        mptr(none),
                    )
                    t.same("all the terms at once", r, plain, o_scalars, floor=0.02)
            elif s == S_ACTOR:
                name = "actor"
                hoi_proprio_vjp(mptr(work), mptr(mix_a), mptr(g_q), mptr(g_v), mptr(g_applied))
                hoi_actor_vjp(
                    mptr(tab), mptr(q), mptr(v), mptr(work),
                    mptr(mix_a).unsafe_offset(JOY_PROPRIO), mptr(g_v),
                )
            elif s == S_GOAL:
                name = "goal"
                hoi_goal_vjp(mptr(tab), mptr(frames), f2, mptr(work), mptr(mix_g))
            elif s == S_CRITIC:
                name = "critic"
                hoi_critic_vjp(
                    mptr(tab), mptr(frames), f2, mptr(q), mptr(v), mptr(work),
                    mptr(mix_c), mptr(g_q), mptr(g_v), mptr(g_applied),
                )
            else:
                name = "setpoints"
                for j in range(JOY_NU):
                    g_u[j] = mix_u[j]
            hoi_pull(mptr(tab), mptr(tree), mptr(q), mptr(v), mptr(work), mptr(g_q), mptr(g_v))
            for j in range(JOY_NU):
                g_a[j] = hoi_ctrl_vjp(mptr(tab), j, base[j], a[j], g_u[j], g_applied[j])
            if tied and (s == S_ACTOR or s == S_CRITIC):
                continue
            if bad:  # the state after it was not kept: nothing goes back to it
                g_q = _zeros[dt](HOI_NQ)
                g_v = _zeros[dt](HOI_NV)

            def by_dof(g: List[Scalar[dt]]) {imm q, imm joints} -> List[Scalar[dt]]:
                var o = List[Scalar[dt]](length=HOI_NV, fill=0)
                var at = q.copy()
                var gg = g.copy()
                var jj = joints.copy()
                qpos_to_tangent(NJOINT, mptr(jj), mptr(at), mptr(gg), mptr(o))
                return o^

            var theirs_q = _zeros[dt](HOI_NQ)
            for i in range(HOI_NQ):
                theirs_q[i] = Scalar[dt](j_q1.at(r, s * HOI_NQ + i))
            var want = by_dof(theirs_q)
            var got = by_dof(g_q)
            if s == R_LIMIT:
                # A joint AT a bound of its soft range (the clip's are cut
                # there) is at the term's kink, where any slope from none to the
                # whole is one: the original's is half, ours none. Within 1e-6,
                # which is how far our bounds are from the original's float32.
                var whole = Float64(tab[H_WEIGHT + R_LIMIT])
                for j in range(JOY_NU):
                    var top = abs(
                        Float64(q[7 + j]) - Float64(tab[TAB_SOFT_LO + JOY_NU + j])
                    ) < 1e-6
                    if not top and abs(
                        Float64(q[7 + j]) - Float64(tab[TAB_SOFT_LO + j])
                    ) >= 1e-6:
                        continue
                    at_kink += 1
                    for slope in [Float64(got[6 + j]), Float64(want[6 + j])]:
                        var share = slope / whole * (1.0 if top else -1.0)
                        if not (share > -1e-6 and share < 1 + 1e-6):
                            t.note("a slope at the soft range's kink", abs(share), r)
                    got[6 + j] = want[6 + j]
            # one scale for the whole gradient of a scalar; weights are in the terms
            var big = 1e-3
            for i in range(HOI_NV):
                big = max(big, abs(Float64(want[i])))
                big = max(big, abs(j_v1.at(r, s * HOI_NV + i)))
            for i in range(JOY_NU):
                big = max(big, abs(j_a.at(r, s * JOY_NU + i)))
                big = max(big, abs(j_prev.at(r, s * JOY_NU + i)))
            var err = 0.0
            for i in range(HOI_NV):
                err = max(err, abs(Float64(got[i]) - Float64(want[i])))
                err = max(err, abs(Float64(g_v[i]) - j_v1.at(r, s * HOI_NV + i)))
            for i in range(JOY_NU):
                err = max(err, abs(Float64(g_a[i]) - j_a.at(r, s * JOY_NU + i)))
                err = max(err, abs(Float64(g_p[i]) - j_prev.at(r, s * JOY_NU + i)))
            t.note("gradient " + name, err / big, r)

    print(
        "  rows", rows, " ended", ended, " refused", refused, " at the clip's end",
        at_end, " with a setpoint at its bound", clipped,
    )
    print(
        "  rows with a pair in contact", touching, " without the hold that the reference has",
        missing, " near the bounds that end", near_ending,
    )
    print(
        "  pairs with the axis inside the box", inside, " nearer than the policy is told",
        near_cut, " farther", far_cut, " joints past their soft range", past,
        " at it to 1e-6", at_kink,
    )
    print(
        "  pairs at a tie of two faces", ties, " rows not compared for it", tie_rows,
        " rows compared with an axis inside the box", inside_compared,
    )
    print(
        "  rows that one bound decides (height, lean, box's place, box's upright): just inside",
        kept[0], kept[1], kept[2], kept[3], " just outside", lost[0], lost[1], lost[2], lost[3],
    )
    for k in range(4):
        if kept[k] < 2 or lost[k] < 2:
            t.note("two rows at least on each side of each bound that ends an episode", 1, k)
    for c in [
        ended - refused, refused, at_end, clipped, touching, missing,
        near_ending, inside_compared, near_cut, far_cut, past, rows - ended,
        at_kink,
    ]:
        if c < 3:
            t.note("three rows at least in every branch", 1, 0)
    return t.report()


def main() raises:
    if len(argv()) < 2:
        raise Error("the folder of dump_hoi_reference.py, please")
    var dir = String(argv()[1])
    var rows = len(load_npy_f64(dir + "/in_frame.npy"))
    var raw = load_npy_f64(dir + "/raw_qpos.npy")
    var fps = load_npy_f64(dir + "/raw_fps.npy")
    var clip = hoi_clip(raw, fps[0])
    var bad = check_clip(dir, clip, "from the dump's copy")
    bad += check_signs(raw, fps[0], clip)
    if len(argv()) > 2:
        bad += check_clip(dir, load_hoi_clip(String(argv()[2])), "from its folder")
    else:
        print("   (no clip folder given: `load_hoi_clip` was not run)")

    var source = read_model_source(String(SCENE))  # (text, folder)
    var fmd = parse_xml_full(expand_mjcf(source[0], source[1]), source[1])
    var dims = dims_from_flat(fmd, max_contacts=80, nmesh_verts=262144)
    var mf = Model[F64, DynDims](dims)
    build_model_runtime[F64](fmd, dims, mf)
    var tabs = hoi_tables(mf, clip)
    bad += check_tables(dir, tabs)
    bad += check_steps[DType.float64](dir, rows, 1e-5, tabs, mf)
    bad += check_steps[DType.float32](dir, rows, 2e-3, tabs, mf)
    if bad > 0:
        raise Error(String(bad) + " failures")
    print("ok:", rows, "steps")
