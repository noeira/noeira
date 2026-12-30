"""The G1 joystick's task (`noeira/envs/g1_joystick/`) against NablaPO's own code:
every reward term, observation, clock and ending, and every derivative.

    <venv>/bin/python tools/nablapo/dump_joystick_reference.py \\
        --nablapo references/NablaPO-e5ff5c1 \\
        --menagerie references/mujoco_menagerie-main --out /tmp/g1_joystick
    pixi run mojo run -I . tests/envs/test_g1_joystick_task.mojo /tmp/g1_joystick

The reference's derivatives are JAX's, through its own forward: nothing of ours
is in them. 96 random steps: feet near the floor in most, arms against the body,
joints past their range, pushes, new commands, falls. The reference holds its
constants in float32, which is all that separates it from ours in float64.
"""

from std.math import abs
from std.sys import argv

from noeira.envs.g1_joystick.task import *
from noeira.io.npy import load_npy_f64
from noeira.nn.core.ptr import mptr
from noeira.physics3d.adjoint.integrate import qpos_to_tangent
from noeira.physics3d.fields import DynDims, Model
from noeira.physics3d.kinematics.tree_fk import FP, fk_table
from noeira.physics3d.parser.expander import expand_mjcf
from noeira.physics3d.parser.full_parser import parse_xml_full
from noeira.physics3d.parser.runtime_load import (
    build_model_runtime, dims_from_flat, read_model_source,
)

comptime G1 = "noeira/envs/robots/assets/unitree_g1_mjlab.xml"
comptime F64 = DType.float64
comptime N_SCALARS = JOY_TERMS + 3  # the terms, then mixes of critic, proprio, setpoints


struct Ref(Movable):
    """One array of the reference, a row a step."""

    var x: List[Float64]
    var cols: Int

    def __init__(out self, dir: String, name: String, rows: Int) raises:
        self.x = load_npy_f64(dir + "/" + name + ".npy")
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


def _zeros[dt: DType](n: Int) -> List[Scalar[dt]]:
    return List[Scalar[dt]](length=n, fill=0)


def _dot[dt: DType](a: List[Scalar[dt]], b: List[Scalar[dt]]) -> Scalar[dt]:
    var s = Scalar[dt](0)
    for i in range(len(a)):
        s += a[i] * b[i]
    return s


def check[dt: DType](dir: String, rows: Int, tol: Float64, mut mf: Model[F64, DynDims]) raises -> Int where dt.is_floating_point():
    print("==", dt, " tolerance", tol)
    var t = Tally(tol)
    var tab = joy_table[dt](mf, arms=1)
    var tree = fk_table[dt](JOY_NB, JOY_NU + 1, mf.bodies.data, mf.joints.data)
    var joints = _zeros[dt](len(mf.joints.data))
    for i in range(len(joints)):
        joints[i] = Scalar[dt](mf.joints.data[i])

    # the robot itself
    for c in [
        (String("const_soft"), TAB_SOFT_LO, 2 * JOY_NU),
        (String("const_ctrl"), TAB_LO, 2 * JOY_NU),
        (String("const_servo"), TAB_KP, 4 * JOY_NU),
        (String("const_mirror"), TAB_PERM, 2 * JOY_NU),
    ]:
        var got = _zeros[dt](c[2])
        for i in range(c[2]):
            got[i] = tab[c[1] + i]
        t.same(c[0], 0, got, Ref(dir, c[0], 1))
    var stand = Ref(dir, "const_stand", 1)
    var z: List[Scalar[dt]] = [tab[TAB_STAND_Z]]
    t.same("const_stand_z", 0, z, stand, 2)
    z[0] = tab[TAB_FOOT_Z]
    t.same("const_foot_z", 0, z, stand, JOY_NQ)

    var i_q0 = Ref(dir, "in_q0", rows)
    var i_q1 = Ref(dir, "in_q1", rows)
    var i_v1 = Ref(dir, "in_v1", rows)
    var i_a = Ref(dir, "in_action", rows)
    var i_prev = Ref(dir, "in_prev", rows)
    var i_phist = Ref(dir, "in_phist", rows)
    var i_noise = Ref(dir, "in_noise", rows)
    var i_push = Ref(dir, "in_push", rows)
    var i_cmd = Ref(dir, "in_new_cmd", rows)
    var i_mult = Ref(dir, "in_new_mult", rows)
    var fields: List[String] = [
        "in_friction", "in_com", "in_delay", "in_kp", "in_enc_bias", "in_cmd",
        "in_mult", "in_phase", "in_since", "in_pcnt",
    ]
    var places: List[Int] = [
        T_FRICTION, T_COM, T_DELAY, T_KP, T_BIAS, T_CMD, T_MULT, T_PHASE,
        T_SINCE, T_COUNT,
    ]
    var refs = List[Ref]()
    for f in fields:
        refs.append(Ref(dir, f, rows))
    var o_hist = Ref(dir, "out_hist", rows)
    var o_v = Ref(dir, "out_v1", rows)
    var o_phase = Ref(dir, "out_phase", rows)
    var o_since = Ref(dir, "out_since", rows)
    var o_count = Ref(dir, "out_pcnt", rows)
    var o_vavg = Ref(dir, "out_vavg", rows)
    var o_goal = Ref(dir, "out_goal", rows)
    var o_critic = Ref(dir, "out_critic", rows)
    var o_ctrl = Ref(dir, "out_ctrl", rows)
    var o_dead = Ref(dir, "out_dead", rows)
    var o_steady = Ref(dir, "out_mirror_weight", rows)
    var o_scalars = Ref(dir, "out_scalars", rows)
    var o_mhist = Ref(dir, "out_mirror_hist", rows)
    var o_mgoal = Ref(dir, "out_mirror_goal", rows)
    var j_q0 = Ref(dir, "jac_q0", rows)
    var j_q1 = Ref(dir, "jac_q1", rows)
    var j_v1 = Ref(dir, "jac_v1", rows)
    var j_a = Ref(dir, "jac_action", rows)
    var j_prev = Ref(dir, "jac_prev", rows)
    var j_phist = Ref(dir, "jac_phist", rows)
    var mix_c = Ref(dir, "mix_critic", 1).row[dt](0)
    var mix_p = Ref(dir, "mix_proprio", 1).row[dt](0)
    var mix_u = Ref(dir, "mix_ctrl", 1).row[dt](0)
    var ended = 0

    for r in range(rows):
        var q0 = i_q0.row[dt](r)
        var q = i_q1.row[dt](r)
        var v_free = i_v1.row[dt](r)  # before the push
        var v = v_free.copy()
        var a = i_a.row[dt](r)
        var prev = i_prev.row[dt](r)
        var task = _zeros[dt](JOY_TASK)
        for k in range(len(refs)):
            for i in range(refs[k].cols):
                task[places[k] + i] = Scalar[dt](refs[k].at(r, i))
        var path = _zeros[dt](2 * JOY_PATH)
        task[T_HEAD] = Scalar[dt](r % JOY_PATH)
        for i in range(JOY_PATH):
            var slot = (r % JOY_PATH - i + JOY_PATH) % JOY_PATH
            path[2 * slot] = Scalar[dt](i_phist.at(r, 2 * i))
            path[2 * slot + 1] = Scalar[dt](i_phist.at(r, 2 * i + 1))

        # the servos, with the action that reaches them
        var late = task[T_DELAY] > 0
        var sent = prev.copy() if late else a.copy()
        var u = _zeros[dt](JOY_NU)
        for j in range(JOY_NU):
            u[j] = setpoint(mptr(tab), j, q0[7 + j], task[T_KP + j], sent[j])
        t.same("setpoint", r, u, o_ctrl)

        var seen = _zeros[dt](JOY_PROPRIO)
        proprio(mptr(tab), mptr(q), mptr(v), mptr(task), mptr(a), mptr(seen))
        var noisy = seen.copy()
        for i in range(JOY_PROPRIO):
            noisy[i] += Scalar[dt](i_noise.at(r, i))
            if abs(noisy[i] - seen[i]) > proprio_noise[dt](i) + Scalar[dt](1e-6):
                t.note("noise within its bound", 1, r)
        t.same("proprio", r, noisy, o_hist, (JOY_HIST - 1) * JOY_PROPRIO)
        var other = _zeros[dt](JOY_PROPRIO)
        mirror_proprio(mptr(tab), mptr(noisy), mptr(other))
        t.same("mirror of proprio", r, other, o_mhist, (JOY_HIST - 1) * JOY_PROPRIO)

        var push = i_push.row[dt](r)
        var cmd = i_cmd.row[dt](r)
        var mult = i_mult.row[dt](r)
        advance(mptr(q), mptr(v), mptr(push), mptr(cmd), mptr(mult), mptr(task), mptr(path))
        t.same("velocity after the push", r, v, o_v)
        var one = _zeros[dt](1)
        one[0] = task[T_PHASE]
        t.same("phase", r, one, o_phase)
        one[0] = task[T_SINCE]
        t.same("since", r, one, o_since)
        one[0] = task[T_COUNT]
        t.same("count", r, one, o_count)
        var two: List[Scalar[dt]] = [task[T_VAVG], task[T_VAVG + 1]]
        t.same("velocity over a stride", r, two, o_vavg)
        one[0] = 1 if is_steady(mptr(task)) else 0
        t.same("steady", r, one, o_steady)
        one[0] = 1 if has_ended(mptr(tab), mptr(q), mptr(v)) else 0
        ended += Int(one[0])
        t.same("ended", r, one, o_dead)
        var g8 = _zeros[dt](JOY_GOAL)
        goal(mptr(task), mptr(g8))
        t.same("goal", r, g8, o_goal)
        var m8 = _zeros[dt](JOY_GOAL)
        mirror_goal(mptr(g8), mptr(m8))
        t.same("mirror of goal", r, m8, o_mgoal)
        var co = _zeros[dt](JOY_CRITIC)
        critic_obs(mptr(tab), mptr(q), mptr(v), mptr(task), mptr(a), mptr(co))
        t.same("critic", r, co, o_critic)

        var work = _zeros[dt](JOY_WORK)
        for s in range(N_SCALARS):
            var g_q0 = _zeros[dt](JOY_NQ)
            var g_q = _zeros[dt](JOY_NQ)
            var g_v = _zeros[dt](JOY_NV)
            var g_a = _zeros[dt](JOY_NU)
            var g_p = _zeros[dt](JOY_NU)
            var g_lag = _zeros[dt](2)
            var name: String
            var floor = 1e-3  # of a gradient: weights are in the terms
            if s < JOY_TERMS:
                name = joy_term_name(s)
                var only = tab.copy()
                for i in range(JOY_TERMS):
                    if i != s:
                        only[TAB_WEIGHT + i] = 0
                var terms = _zeros[dt](JOY_TERMS)
                var plain = _zeros[dt](JOY_TERMS)
                var value = reward[dt, True](
                    mptr(only), mptr(tree), mptr(q), mptr(v), mptr(a),
                    mptr(prev), mptr(task), mptr(terms), mptr(work), mptr(g_q),
                    mptr(g_v), mptr(g_a), mptr(g_p), mptr(g_lag),
                )
                one[0] = value
                t.same("value " + name, r, one, o_scalars, s, floor=0.02)
                if s == 0:  # all at once, without the gradient
                    _ = reward[dt, False](
                        mptr(tab), mptr(tree), mptr(q), mptr(v), mptr(a),
                        mptr(prev), mptr(task), mptr(plain), mptr(work),
                        mptr(g_q), mptr(g_v), mptr(g_a), mptr(g_p), mptr(g_lag),
                    )
                    t.same("all the terms at once", r, plain, o_scalars, floor=0.02)
                push_vjp(mptr(q), mptr(task), mptr(g_q), mptr(g_v))
            elif s == JOY_TERMS:
                name = "critic"
                critic_obs_vjp(
                    mptr(q), mptr(v), mptr(task), mptr(mix_c), mptr(g_q),
                    mptr(g_v), mptr(g_a), mptr(g_lag),
                )
                push_vjp(mptr(q), mptr(task), mptr(g_q), mptr(g_v))
            elif s == JOY_TERMS + 1:
                name = "proprio"
                proprio_vjp(mptr(q), mptr(mix_p), mptr(g_q), mptr(g_v), mptr(g_a))
            else:
                name = "setpoint"
                for j in range(JOY_NU):
                    var b = setpoint_vjp(mptr(tab), j, q0[7 + j], task[T_KP + j], sent[j], mix_u[j])
                    g_q0[7 + j] += b[0]
                    if late:
                        g_p[j] += b[1]
                    else:
                        g_a[j] += b[1]

            def by_dof(g: List[Scalar[dt]]) {imm q, imm q0, imm joints, imm s} -> List[Scalar[dt]]:
                var o = List[Scalar[dt]](length=JOY_NV, fill=0)
                var at = q0.copy() if s == JOY_TERMS + 2 else q.copy()
                var gg = g.copy()
                var jj = joints.copy()
                qpos_to_tangent(JOY_NU + 1, mptr(jj), mptr(at), mptr(gg), mptr(o))
                return o^

            def want_dof(j: Ref) {imm by_dof, imm r, imm s} -> List[Float64]:
                var g = List[Scalar[dt]](length=JOY_NQ, fill=0)
                for i in range(JOY_NQ):
                    g[i] = Scalar[dt](j.at(r, s * JOY_NQ + i))
                var o = by_dof(g)
                var out = List[Float64]()
                for i in range(JOY_NV):
                    out.append(Float64(o[i]))
                return out^

            # one scale for the whole gradient of a scalar
            var w0 = want_dof(j_q0)
            var w1 = want_dof(j_q1)
            var big = floor
            for i in range(JOY_NV):
                big = max(big, abs(w0[i]), abs(w1[i]))
                big = max(big, abs(j_v1.at(r, s * JOY_NV + i)))
            for i in range(JOY_NU):
                big = max(big, abs(j_a.at(r, s * JOY_NU + i)))
                big = max(big, abs(j_prev.at(r, s * JOY_NU + i)))
            var err = 0.0
            var d0 = by_dof(g_q0)
            var d1 = by_dof(g_q)
            for i in range(JOY_NV):
                err = max(err, abs(Float64(d0[i]) - w0[i]))
                err = max(err, abs(Float64(d1[i]) - w1[i]))
                err = max(err, abs(Float64(g_v[i]) - j_v1.at(r, s * JOY_NV + i)))
            for i in range(JOY_NU):
                err = max(err, abs(Float64(g_a[i]) - j_a.at(r, s * JOY_NU + i)))
                err = max(err, abs(Float64(g_p[i]) - j_prev.at(r, s * JOY_NU + i)))
            # the reference's path before the step: one shorter
            var lag = Int(task[T_LAG]) - 1
            for i in range(2 * JOY_PATH):
                var got = Float64(g_lag[i % 2]) if i // 2 == lag else 0.0
                err = max(err, abs(got - j_phist.at(r, s * 2 * JOY_PATH + i)))
            t.note("gradient " + name, err / big, r)

    if ended < 5:
        t.note("five endings among the rows", 1, 0)
    for n in t.order:
        print("  ", n, t.worst[n])
    print("  failures:", t.fails)
    return t.fails


def main() raises:
    if len(argv()) < 2:
        raise Error("the folder of dump_joystick_reference.py, please")
    var dir = String(argv()[1])
    var rows = len(load_npy_f64(dir + "/in_phase.npy"))
    var source = read_model_source(String(G1))  # (text, folder)
    var fmd = parse_xml_full(expand_mjcf(source[0], source[1]), source[1])
    var dims = dims_from_flat(fmd, max_contacts=64, nmesh_verts=262144)
    var mf = Model[F64, DynDims](dims)
    build_model_runtime[F64](fmd, dims, mf)
    var bad = check[DType.float64](dir, rows, 1e-5, mf)
    bad += check[DType.float32](dir, rows, 2e-3, mf)
    if bad > 0:
        raise Error(String(bad) + " failures")
    print("ok:", rows, "steps")
