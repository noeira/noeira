"""`G1JoystickEnv` on the device against the same worlds stepped on the host in
float64, forwards and back.

    pixi run -e nvidia mojo build -I . \\
        tests/envs/test_g1_joystick_env_gpu.mojo -o /tmp/t && /tmp/t

NVIDIA; or Metal, with the one-warp route switched on (`-D WARP_ON_METAL=1`).

Forwards: each world's rewards, observations and endings over a window, from the
state and with the draws (pushes, commands) that the device had. The host steps
them one at a time, in the order that `task.mojo` states.

Back: the objective of a window is the discounted sum of the rewards and of a
random linear function of every observation, the policy's and the critic's. Its
derivative along every action comes from the env, and from central differences of
the host's worlds: nothing of the backward pass is in them.

Eight worlds, a case each: as drawn; pushed; another command half way; a stride
that began in the window, which the mean velocity looks back to; a new episode
half way; actions a step late, and not; started in the air. Two windows: 8 steps
of large actions, every derivative; 44 of small ones, longer than a stride, with
a part of the derivatives.

Two things can keep a world out, and the gate says so and counts them:
  an edge   the two trajectories part, because a contact is made or not by a
            rounding, or the device's solver left something over. Allowed if
            every step up to there is the host's, started from the state the
            device had (`_edge`). Compared up to there; no derivative.
  refused   the device's solver stopped too far from the solution, and the env
            said so (`bad`): zeros at that step and before, and the derivatives
            after it are still compared. None is allowed: this is also how a
            backward pass with another robot than the step's shows.
"""

from std.math import abs, sqrt

from max.gpu.host import DeviceContext

from noeira.deep_agents.training.diff_env import P, PU
from noeira.envs.g1_joystick.env import G1JoystickEnv, JoystickOptions
from noeira.envs.g1_joystick.task import *
from noeira.envs.robots.unitree_g1_mjlab_xml import UnitreeG1MjlabModel
from noeira.nn.constants import DT
from noeira.nn.core.ptr import mptr
from noeira.nn.core.tensor import Tensor, TensorImpl
from noeira.physics3d.adjoint.actuation import pd_torque
from noeira.physics3d.constraints.lane_dr import (
    LANE_DR_FRICTION, LANE_DR_IPOS_X, LANE_DR_STRIDE,
)
from noeira.physics3d.fields import Data, Model
from noeira.physics3d.gpu.constants import (
    MODEL_META_IDX_SOLVER_ITERATIONS, MODEL_META_IDX_SOLVER_TOLERANCE,
)
from noeira.physics3d.integrator.euler import EulerIntegrator
from noeira.physics3d.kinematics.tree_fk import fk_table
from noeira.physics3d.model.model_dims import ModelDims

comptime F = Scalar[DT]
comptime HT = DType.float64
comptime H = Float64
comptime N = 8
comptime AGAIN = 3  # the step after which world 4 starts an episode
comptime FAST = 38  # steps in the shortest stride
comptime OBS = G1JoystickEnv[N, 8].OBS_DIM
comptime SUB = G1JoystickEnv[N, 8].SUB
comptime HIST = JOY_HIST * JOY_PROPRIO
comptime GAMMA: H = 0.97
comptime M = UnitreeG1MjlabModel
comptime MD = ModelDims[M]

comptime PUSHED = 1
comptime TURNED = 2
comptime STRIDE = 3
comptime NEW = 4
comptime LATE = 5
comptime PROMPT = 6
comptime AIR = 7


def _name(w: Int) -> String:
    var names: List[String] = [
        "as drawn", "pushed", "new command", "a stride", "new episode",
        "late actions", "prompt actions", "in the air",
    ]
    return names[w]


def _noise(k: Int) -> H:
    """In [-1, 1], the same on every machine."""
    var x = (k * 7919 + 104729) * 1103515245 % 2147483648
    return H(x) / 1073741824.0 - 1


struct World(Copyable, Movable):
    """What a step reads of a world and changes."""

    var q: List[H]
    var v: List[H]
    var hist: List[H]
    var path: List[H]
    var prev: List[H]
    var task: List[H]

    def __init__(out self):
        self.q = List[H]()
        self.v = List[H]()
        self.hist = List[H]()
        self.path = List[H]()
        self.prev = List[H]()
        self.task = List[H]()


def _row(mut t: Tensor, w: Int, n: Int) -> List[H]:
    var out = List[H](capacity=n)
    for i in range(n):
        out.append(H(t.data[w * n + i]))
    return out^


def _worlds[STEPS: Int](mut env: G1JoystickEnv[N, STEPS], ctx: DeviceContext[]) raises -> List[World]:
    env.win.d.qpos.download(ctx)
    env.win.d.qvel.download(ctx)
    env.hist.download(ctx)
    env.path.download(ctx)
    env.prev.download(ctx)
    env.task.download(ctx)
    var out = List[World]()
    for w in range(N):
        var x = World()
        for i in range(JOY_NQ):
            x.q.append(H(env.win.d.qpos.data[w * JOY_NQ + i]))
        for i in range(JOY_NV):
            x.v.append(H(env.win.d.qvel.data[w * JOY_NV + i]))
        x.hist = _row(env.hist, w, HIST)
        x.path = _row(env.path, w, 2 * JOY_PATH)
        x.prev = _row(env.prev, w, JOY_NU)
        x.task = _row(env.task, w, JOY_TASK)
        out.append(x^)
    return out^


struct Given(Movable):
    """A window's actions, draws and the weights of its objective, by step and
    world."""

    var actions: List[H]  # [STEPS, N, JOY_NU]
    var tasks: List[H]  # [STEPS, N, JOY_TASK], as each step left them
    var of_obs: List[H]  # [STEPS, N, OBS]
    var of_after: List[H]  # [STEPS, N, JOY_CRITIC]

    def __init__(out self):
        self.actions = List[H]()
        self.tasks = List[H]()
        self.of_obs = List[H]()
        self.of_after = List[H]()


struct Seen(Movable):
    """The last rollout's, by step: for the forward comparison."""

    var obs: List[List[H]]
    var state: List[List[H]]
    var after: List[List[H]]
    var reward: List[H]
    var ended: List[Bool]

    def __init__(out self):
        self.obs = List[List[H]]()
        self.state = List[List[H]]()
        self.after = List[List[H]]()
        self.reward = List[H]()
        self.ended = List[Bool]()


struct Host(Movable):
    var m: Model[HT, MD]
    var d: Data[HT, MD, 1]
    var integ: EulerIntegrator[
        HT, MD, M.CONE_TYPE, 1, "newton", MAX_CONDIM=M.MAX_CONDIM, LANE_DR=True
    ]
    var tab: List[H]
    var tree: List[H]
    var work: List[H]
    var terms: List[H]

    def __init__(out self, ctx: DeviceContext[]) raises:
        self.m = Model[HT, MD]()
        M.init_fields[HT](ctx, self.m)
        self.m.meta.data[MODEL_META_IDX_SOLVER_ITERATIONS] = 100
        self.m.meta.data[MODEL_META_IDX_SOLVER_TOLERANCE] = 1e-14
        self.d = Data[HT, MD, 1]()
        self.integ = type_of(self.integ)()
        self.tab = joy_table[HT](self.m, 0)
        self.tree = fk_table[HT](
            JOY_NB, JOY_NU + 1, self.m.bodies.data, self.m.joints.data
        )
        self.work = List[H](length=JOY_WORK, fill=0)
        self.terms = List[H](length=JOY_TERMS, fill=0)

    def run(
        mut self, start: World, w: Int, t0: Int, t1: Int, g: Given,
        mut seen: Seen, moved: Int = -1, by: H = 0, lift: H = 0,
    ) raises -> H:
        """World `w` over steps t0 .. t1 - 1; action number `moved` of the
        window, a world's, is moved `by`, and the pelvis at the start `lift`."""
        var x = start.copy()
        x.q[2] += lift
        var J = 0.0
        var scale = 1.0
        var tab = mptr(self.tab)
        seen = Seen()
        for j in range(JOY_NV):
            self.d.qacc_warmstart.data[j] = 0
        for t in range(t0, t1):
            var a = List[H](capacity=JOY_NU)
            for j in range(JOY_NU):
                var e = by if t * JOY_NU + j == moved else 0.0
                a.append(g.actions[(t * N + w) * JOY_NU + j] + e)
            var task = mptr(x.task)

            var obs = x.hist.copy()
            for _ in range(JOY_GOAL):
                obs.append(0)
            goal(task, mptr(obs).unsafe_offset(HIST))
            var state = List[H](length=JOY_CRITIC, fill=0)
            critic_obs(
                tab, mptr(x.q), mptr(x.v), task, mptr(x.prev), mptr(state)
            )
            for i in range(OBS):
                J += scale * obs[i] * g.of_obs[(t * N + w) * OBS + i]

            # the physics
            for side in range(2):
                self.d.lane_dr.data[
                    foot_body(side) * LANE_DR_STRIDE + LANE_DR_FRICTION
                ] = x.task[T_FRICTION]
            for i in range(3):
                self.d.lane_dr.data[
                    TORSO_BODY * LANE_DR_STRIDE + LANE_DR_IPOS_X + i
                ] = x.task[T_COM + i]
            var late = x.task[T_DELAY] > 0
            var target = List[H](capacity=JOY_NU)
            for j in range(JOY_NU):
                target.append(setpoint(
                    tab, j, x.q[7 + j], x.task[T_KP + j],
                    x.prev[j] if late else a[j],
                ))
            for i in range(JOY_NQ):
                self.d.qpos.data[i] = x.q[i]
            for i in range(JOY_NV):
                self.d.qvel.data[i] = x.v[i]
            for _ in range(SUB):
                for i in range(6):
                    self.d.qfrc.data[i] = 0
                for j in range(JOY_NU):
                    self.d.qfrc.data[6 + j] = pd_torque(
                        self.tab[TAB_KP + j], self.tab[TAB_KD + j],
                        self.tab[TAB_EFFORT + j], target[j],
                        self.d.qpos.data[7 + j], self.d.qvel.data[6 + j],
                    )
                self.integ.step["cpu"](self.d, self.m)
            for i in range(JOY_NQ):
                x.q[i] = self.d.qpos.data[i]
            for i in range(JOY_NV):
                x.v[i] = self.d.qvel.data[i]

            # the newest frame, then the push, the command, the clock, the path
            var hist = List[H](capacity=HIST)
            for i in range(JOY_PROPRIO, HIST):
                hist.append(x.hist[i])
            for _ in range(JOY_PROPRIO):
                hist.append(0)
            x.hist = hist^
            proprio(
                tab, mptr(x.q), mptr(x.v), task, mptr(a),
                mptr(x.hist).unsafe_offset(HIST - JOY_PROPRIO),
            )
            var given = List[H](capacity=JOY_TASK)
            for i in range(JOY_TASK):
                given.append(g.tasks[(t * N + w) * JOY_TASK + i])
            var draws = mptr(given)
            advance(
                mptr(x.q), mptr(x.v), draws.unsafe_offset(T_PUSH),
                draws.unsafe_offset(T_CMD), draws.unsafe_offset(T_MULT), task,
                mptr(x.path),
            )
            var work = mptr(self.work)
            var r = reward[HT, False](
                tab, mptr(self.tree), mptr(x.q), mptr(x.v), mptr(a),
                mptr(x.prev), task, mptr(self.terms), work, work, work, work,
                work, work,
            )
            var after = List[H](length=JOY_CRITIC, fill=0)
            critic_obs(tab, mptr(x.q), mptr(x.v), task, mptr(a), mptr(after))
            J += scale * r
            for i in range(JOY_CRITIC):
                J += scale * after[i] * g.of_after[(t * N + w) * JOY_CRITIC + i]
            scale *= GAMMA
            seen.ended.append(has_ended(tab, mptr(x.q), mptr(x.v)))
            seen.reward.append(r)
            seen.obs.append(obs^)
            seen.state.append(state^)
            seen.after.append(after^)
            x.prev = a^
            _ = given^
        return J


def _upload(mut t: Tensor, x: List[F], ctx: DeviceContext[]) raises:
    t.data = x.copy()
    t.n = len(x)
    t.upload_resident(ctx)


def _list(x: List[F]) -> List[H]:
    var out = List[H](capacity=len(x))
    for e in x:
        out.append(H(e))
    return out^


def _weights(n: Int, seed: Int, size: H) -> List[F]:
    var out = List[F](capacity=n)
    for i in range(n):
        out.append(F(size * _noise(seed + i)))
    return out^


def at(mut t: Tensor, o: Int = 0) -> P:
    return rebind[P](t.dev.value().unsafe_ptr()).unsafe_offset(o)


def _edge[STEPS: Int](
    mut host: Host, mut env: G1JoystickEnv[N, STEPS], start: World, w: Int,
    t0: Int, t1: Int, g: Given, after: List[F], base: Seen, left: H,
) raises -> Int:
    """The step where the device and the host (`base`) part, if roundings did
    it, or t1. They did if each step up to there is the host's own, started from
    the state that the DEVICE had before it or from one up to 2e-6 m higher or
    lower: to 1e-4, and what the device's solver left over (`left`, a part of
    the largest force; 1e-2 of it on a foot is 0.02 m/s in a substep)."""
    comptime SEEN = JOY_CRITIC - 2  # the last two are the stride's
    var part = t1
    for t in range(t0, t1):
        for i in range(SEEN):
            if abs(
                base.after[t - t0][i] - H(after[(t * N + w) * JOY_CRITIC + i])
            ) > 2e-3:
                part = min(part, t)
    if part == t1:
        return t1
    for t in range(t0, part + 1):
        var x = start.copy()
        if t > t0:
            var r = (t - 1) * N + w
            for i in range(JOY_NQ):
                x.q[i] = H(env.q1.data[r * JOY_NQ + i])
            for i in range(JOY_NV):
                x.v[i] = H(env.v1.data[r * JOY_NV + i])
            for j in range(JOY_NU):
                x.prev[j] = g.actions[r * JOY_NU + j]
            for i in range(JOY_TASK):
                x.task[i] = g.tasks[r * JOY_TASK + i]
        var near = 1e30
        for k in range(-4, 5):
            var seen = Seen()
            _ = host.run(x, w, t, t + 1, g, seen, lift=H(k) * 5e-7)
            var off = 0.0
            for i in range(SEEN):
                off = max(off, abs(
                    seen.after[0][i]
                    - H(after[(t * N + w) * JOY_CRITIC + i])
                ))
            near = min(near, off)
        if near > 1e-4 + 3 * left:
            print("  step", t, "is not the host's:", near)
            return t1
    return part


def window[STEPS: Int](
    ctx: DeviceContext[], mut host: Host, size: H, joints: Int, seed: Int,
    most: H, need: Int, mut reached: Bool,
) raises -> Int:
    """`joints`: how many derivatives at each step, of 29. `most`: the error
    allowed of a world's gradient, as a part of it. `reached`: set if world
    `need` is compared to the end. The failures."""
    print("== a window of", STEPS, "steps, actions", seed)
    var env = G1JoystickEnv[N, STEPS](ctx)

    var ended = Tensor.alloc_gpu(ctx, N)
    ended.dev.value().enqueue_fill(1)
    var draw = TensorImpl[DType.uint64].alloc_gpu(ctx, 1)
    draw.dev.value().enqueue_fill(0)
    var pu = rebind[PU](draw.dev.value().unsafe_ptr())
    env.restart(at(ended), pu, 11, 0)
    ctx.synchronize()

    # ── the cases ───────────────────────────────────────────────────────────
    env.task.download(ctx)
    var edited = env.task.data.copy()
    for w in range(N):
        var o = w * JOY_TASK
        edited[o + T_CMD] = 0.6
        edited[o + T_CMD + 1] = 0.2
        edited[o + T_CMD + 2] = -0.3
        edited[o + T_NEXT_CMD] = 200
        edited[o + T_NEXT_PUSH] = 200
    edited[PUSHED * JOY_TASK + T_NEXT_PUSH] = 3
    edited[TURNED * JOY_TASK + T_NEXT_CMD] = 5
    edited[STRIDE * JOY_TASK + T_MULT] = 4  # as fast as it goes: 38 steps
    edited[STRIDE * JOY_TASK + T_SINCE] = 500
    edited[LATE * JOY_TASK + T_DELAY] = 1
    edited[PROMPT * JOY_TASK + T_DELAY] = 0
    _upload(env.task, edited, ctx)
    env.win.d.qpos.download(ctx)
    var q = List[F](capacity=N * JOY_NQ)
    for i in range(N * JOY_NQ):
        q.append(env.win.d.qpos.data[i])
    q[AIR * JOY_NQ + 2] += 0.15
    for i in range(len(q)):
        env.win.d.qpos.data[i] = q[i]
    env.win.d.qpos.upload_resident(ctx)
    ctx.synchronize()
    var first = _worlds(env, ctx)

    # ── forwards, on the device ─────────────────────────────────────────────
    comptime ALL = STEPS * N
    var actions = Tensor.alloc_gpu(ctx, ALL * JOY_NU)
    _upload(actions, _weights(ALL * JOY_NU, 5000 + 100000 * seed, size), ctx)
    var c_obs = Tensor.alloc_gpu(ctx, ALL * OBS)
    _upload(c_obs, _weights(ALL * OBS, 90000, 0.02), ctx)
    var c_after = Tensor.alloc_gpu(ctx, ALL * JOY_CRITIC)
    var of_after = _weights(ALL * JOY_CRITIC, 700000, 0.05)
    # the mean velocity over a stride that began in the window counts, or what
    # it adds to the first actions would be lost in the rest
    for t in range(FAST, STEPS):
        var o = (t * N + STRIDE) * JOY_CRITIC + JOY_CRITIC - 2
        of_after[o] = 20
        of_after[o + 1] = -20
    _upload(c_after, of_after, ctx)
    var obs = Tensor.alloc_gpu(ctx, ALL * OBS)
    var state = Tensor.alloc_gpu(ctx, ALL * JOY_CRITIC)
    var after = Tensor.alloc_gpu(ctx, ALL * JOY_CRITIC)
    var rew = Tensor.alloc_gpu(ctx, ALL)
    var dead = Tensor.alloc_gpu(ctx, ALL)
    var only = List[F](length=N, fill=0)
    only[NEW] = 1
    _upload(ended, only, ctx)
    var second = List[World]()
    for t in range(STEPS):
        env.observe(t, at(obs, t * N * OBS))
        env.observe_state(t, at(state, t * N * JOY_CRITIC))
        env.step(
            t, at(actions, t * N * JOY_NU), at(rew, t * N),
            at(after, t * N * JOY_CRITIC), at(dead, t * N),
        )
        if t == AGAIN:
            env.restart(at(ended), pu, 12, 0)
            second = _worlds(env, ctx)
    obs.download(ctx)
    state.download(ctx)
    after.download(ctx)
    rew.download(ctx)
    dead.download(ctx)
    env.tasks.download(ctx)
    env.q1.download(ctx)
    env.v1.download(ctx)
    var last = _worlds(env, ctx)

    # ── back, on the device ─────────────────────────────────────────────────
    var by = Tensor.alloc_gpu(ctx, N)
    var bad = Tensor.alloc_gpu(ctx, N)
    bad.dev.value().enqueue_fill(0)
    var residual = Tensor.alloc_gpu(ctx, N)
    residual.dev.value().enqueue_fill(0)
    var g_action = Tensor.alloc_gpu(ctx, ALL * JOY_NU)
    env.begin_vjp()
    for t in range(STEPS - 1, -1, -1):
        var scale = List[F](length=N, fill=F(GAMMA) if t < STEPS - 1 else F(0))
        if t == AGAIN:
            scale[NEW] = 0
        _upload(by, scale, ctx)
        env.scale_vjp(at(by))
        env.observe_vjp(t, True, at(c_after, t * N * JOY_CRITIC))
        env.step_vjp(
            t, at(actions, t * N * JOY_NU), at(g_action, t * N * JOY_NU),
            at(bad), at(residual),
        )
        env.observe_vjp(t, False, at(c_obs, t * N * OBS))
        ctx.synchronize()
    env.end_vjp()
    g_action.download(ctx)
    bad.download(ctx)
    residual.download(ctx)
    var still = _worlds(env, ctx)

    # ── the host ────────────────────────────────────────────────────────────
    var g = Given()
    g.actions = _list(actions.data)
    g.tasks = _list(env.tasks.data)
    g.of_obs = _list(c_obs.data)
    g.of_after = _list(c_after.data)
    var fails = 0
    var edges = 0
    var missing = False
    var refused = 0
    var before = 0  # derivatives compared of the episode that ends inside
    for w in range(N):
        var off_r = 0.0
        var off_c = 0.0
        var off_o = 0.0
        var wrong_end = 0
        var off_g = 0.0
        var host2 = 0.0
        var dev2 = 0.0
        var dot = 0.0
        var compared = 0
        var jumps = 0
        var note = String("")
        for part in range(2 if w == NEW else 1):
            var t0 = AGAIN + 1 if part == 1 else 0
            var t1 = AGAIN + 1 if w == NEW and part == 0 else STEPS
            var start = second[w].copy() if part == 1 else first[w].copy()
            var seen = Seen()
            _ = host.run(start, w, t0, t1, g, seen)
            var same = _edge(
                host, env, start, w, t0, t1, g, after.data, seen,
                H(residual.data[w]),
            )
            if same < t1:
                note += " an edge at step " + String(same)
                edges += 1
                if w == need:
                    missing = True
            for t in range(t0, same):
                var r = t * N + w
                off_r = max(off_r, abs(
                    H(rew.data[r]) - seen.reward[t - t0]
                ))
                if (dead.data[r] != 0) != seen.ended[t - t0]:
                    wrong_end += 1
                for i in range(JOY_CRITIC):
                    off_c = max(off_c, abs(
                        H(after.data[r * JOY_CRITIC + i])
                        - seen.after[t - t0][i]
                    ))
                    off_c = max(off_c, abs(
                        H(state.data[r * JOY_CRITIC + i])
                        - seen.state[t - t0][i]
                    ))
                for i in range(OBS):
                    # past the sensor's noise
                    var noise = 0.0
                    if i < HIST:
                        noise = proprio_noise[HT](i % JOY_PROPRIO)
                    off_o = max(off_o, abs(
                        H(obs.data[r * OBS + i]) - seen.obs[t - t0][i]
                    ) - noise)
            if same < t1:
                continue
            # a world that is refused has zeros up to some step, no later ones
            var from_ = t0
            if bad.data[w] != 0:
                for t in range(t0, t1):
                    var any = False
                    for j in range(JOY_NU):
                        any = any or (
                            g_action.data[(t * N + w) * JOY_NU + j] != 0
                        )
                    if not any:
                        from_ = t + 1
                if from_ > t0:
                    refused += 1
                    if w == need:
                        missing = True
                    note += " refused at step " + String(from_ - 1)
            var scale = 1.0
            # each episode by itself: the few steps of a first one, made with
            # another robot, do not show in the error of the two together
            var diff2 = 0.0
            var size2 = 0.0
            # and the steps that a stride began at or after
            var first2 = 0.0
            var first_size2 = 0.0
            for t in range(t0, t1):
                for i in range(joints):
                    if t < from_:
                        break
                    var j = i if joints == JOY_NU else (
                        (t * 7 + i * 11) % JOY_NU
                    )
                    var k = t * JOY_NU + j
                    comptime E = 1e-5
                    var a = host.run(start, w, t0, t1, g, seen, k, E)
                    var b = host.run(start, w, t0, t1, g, seen, k, -E)
                    var want = (a - b) / (2 * E) / scale
                    var got = H(g_action.data[(t * N + w) * JOY_NU + j])
                    if abs(got - want) > 1e-2 * abs(want) + 1e-4:
                        # across a jump the difference grows as its step
                        # shrinks; beside one, the smaller step is the better
                        a = host.run(start, w, t0, t1, g, seen, k, E / 30)
                        b = host.run(start, w, t0, t1, g, seen, k, -E / 30)
                        var finer = (a - b) / (2 * E / 30) / scale
                        if abs(finer - want) > 1e-2 * abs(want) + 1e-4:
                            jumps += 1
                            if abs(finer) > 3 * abs(want):
                                continue  # no derivative there
                        want = finer
                    diff2 += (got - want) ** 2
                    size2 += want ** 2
                    if w == STRIDE and t < STEPS - FAST:
                        first2 += (got - want) ** 2
                        first_size2 += want ** 2
                    dev2 += got ** 2
                    dot += got * want
                    compared += 1
                    if w == NEW and part == 0:
                        before += 1
                scale *= GAMMA
            host2 += size2
            var off_part = sqrt(diff2 / max(size2, 1e-300))
            if w == NEW:
                note += " episode " + String(part) + ": " + String(off_part)
            off_g = max(off_g, off_part)
            if first_size2 > 0:
                var off_first = sqrt(first2 / first_size2)
                note += " first actions: " + String(off_first)
                off_g = max(off_g, off_first)
        var cosine = dot / sqrt(max(host2 * dev2, 1e-300))
        var ok = (
            off_r < 1e-3 and off_c < 2e-2 and off_o < 2e-2 and wrong_end == 0
            and off_g < most and jumps * 20 <= compared
        )
        print(
            "PASS" if ok else "FAIL", _name(w), "| reward", off_r, "critic",
            off_c, "policy", off_o, "endings", wrong_end, "| gradient", off_g,
            "cosine", cosine, "of", compared, "jumps", jumps, "| residual", residual.data[w],
            note,
        )
        if not ok:
            fails += 1

    # ── what each case is there for, and what the backward pass left alone ──
    def check(name: String, ok: Bool) {mut fails}:
        print("PASS" if ok else "FAIL", name)
        if not ok:
            fails += 1

    var pushed = 0
    var turned = 0
    var inside = 0
    for t in range(STEPS):
        ref x = env.tasks.data
        if x[(t * N + PUSHED) * JOY_TASK + T_PUSH] != 0:
            pushed += 1
        if abs(x[(t * N + TURNED) * JOY_TASK + T_CMD] - 0.6) > 1e-3:
            turned += 1
        if Int(x[(t * N + STRIDE) * JOY_TASK + T_LAG]) <= t:
            inside += 1
    check("one push in the window", pushed == 1)
    check("the command changed half way", turned == STEPS - 4)
    reached = reached or not missing
    check("at most two worlds on an edge", edges <= 2)
    check("no world refused", refused == 0)
    if STEPS > 38:
        check("strides that began in the window", inside >= 4)
    check("a new episode", second[NEW].task[T_COUNT] == 0)
    check("and the one before it, compared", before > 0)
    check(
        "other robots",
        first[0].task[T_FRICTION] != first[1].task[T_FRICTION]
        and second[NEW].task[T_FRICTION] != first[NEW].task[T_FRICTION],
    )
    var same = True
    for w in range(N):
        for i in range(JOY_NQ):
            same = same and last[w].q[i] == still[w].q[i]
        for i in range(JOY_NV):
            same = same and last[w].v[i] == still[w].v[i]
        for i in range(JOY_TASK):
            same = same and last[w].task[i] == still[w].task[i]
        for i in range(HIST):
            same = same and last[w].hist[i] == still[w].hist[i]
    check("the worlds are as they were", same)
    return fails


def main() raises:
    var ctx = DeviceContext()
    var host = Host(ctx)
    var fails = 0
    # where the edges fall is the device's: another draw, until the world that
    # each window is for has been compared to its end
    var reached = False
    # 1e-5 as a rule in both; over 44 steps it has been 6e-4. What a push adds
    # is 1e-3 of the gradient, so the short window is where it is seen
    for seed in range(1, 10):
        fails += window[8](ctx, host, 0.6, JOY_NU, seed, 2e-4, PUSHED, reached)
        if reached and seed >= 3:
            break
    if not reached:
        print("FAIL a push was never compared to the end of its window")
        fails += 1
    reached = False
    for seed in range(1, 10):
        fails += window[44](ctx, host, 0.1, 2, seed, 2e-3, STRIDE, reached)
        if reached and seed >= 3:
            break
    if not reached:
        print("FAIL a stride was never compared to the end of its window")
        fails += 1
    if fails > 0:
        raise Error(String(fails) + " failures")
    print("ALL PASS")
