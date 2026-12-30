"""`G1HoiEnv` on the device against the same worlds stepped on the host in
float64, forwards and back.

    unzip -o sub12_largebox_036_original.npz -d /tmp/clip
    pixi run -e nvidia mojo build -I . \\
        tests/envs/test_g1_hoi_env_gpu.mojo -o /tmp/t && /tmp/t /tmp/clip

NVIDIA; or Metal, with the one-warp route switched on (`-D WARP_ON_METAL=1`).
The clip is OmniRetarget's (`noeira/envs/g1_hoi/clip.mojo` says where from).

Forwards: each world's rewards, observations, endings and what touched the box
over a window. The host steps them one at a time, in the order that `env.mojo`
states, and reads the forces on the box from its own contacts, with its own
list of which body is which pair.

Back: the objective of a window is the discounted sum of the rewards and of a
random linear function of every observation, the policy's and the critic's. Its
derivative along every action comes from the env, and from central differences
of the host's worlds: nothing of the backward pass is in them.

Eight worlds, a case each, by where in the clip they start: walking to the box;
kicking it along the floor; the hands meeting it; lifting it; carrying it; the
clip's last frames, then a new episode; the hands meeting it again, the box
put 0.6 m away (which ends the episode at once, and leaves no hold when the
clip asks for one, four frames on) with actions three times as large and two
that the motors' ranges cut; and a world whose first step is refused. In the
short windows that is a joint at 1e5 rad/s, whose step is no physics at all and
which the backward pass of the physics gives up on by itself; in the long one
the box is thrown up at 1,500 m/s, a step that the physics takes soundly and
that ends past the speed that is kept, so that only the env's own rule stands
between it and a derivative.

Two things can keep a world out, and the gate says so and counts them:
  an edge   the two trajectories part, because a contact is made or not by a
            rounding, or the device's solver left something over. Allowed if
            every step up to there is the host's, started from the state the
            device had (`_edge`). Compared up to there; no derivative. (On a
            5090, "lifting" has one at step 20 of the long window: two links of
            the robot that the host has 0.12 um apart, and the device 4 nm into
            each other.)
            An edge can be of the DERIVATIVE alone: a contact within a few
            micrometres of being made, which is how far apart the two
            trajectories are, so that the forces agree and their slopes do
            not. Allowed if the host, from a state that far from its own (the
            pelvis up to 8 um higher or lower), has the device's derivative;
            the steps after the last that is off are compared. (On a 5090, two
            windows have one, and the host has the device's number to 0.1 %
            from 5 um away: an optimised retargeting leaves its hands exactly
            on the box.)
  refused   the device's solver stopped too far from the solution, and the env
            said so (`bad`): zeros at that step and before, and the derivatives
            after it are still compared.

Then states that are kept and gone on from: a world that goes on from a kept
state sees what the world that left it saw, and its next step is that world's.

Then what an evaluation adds: starts moved a little from the clip, each move
inside its bound and some near it; and an episode's tally, against the same
count made here from the steps' own outputs, with a world that fails, one that
reaches the clip's end and is stepped on, and the rest.

Then every frame an episode may start at (`starts.mojo`, the demo's 3 cm): none
may fail at its first step.
"""

from std.math import abs, sqrt
from std.sys import argv

from max.gpu.host import DeviceContext

from noeira.deep_agents.training.diff_env import P, PI, PU
from noeira.envs.g1_hoi.clip import HoiClip, load_hoi_clip
from noeira.envs.g1_hoi.env import (
    G1HoiEnv, HOI_INFO, HOI_SCORES, I_EP, I_FORCE, I_FRAME, I_KEPT, I_MISS,
    I_TOUCH, S_CLOSED, S_FAILED, S_OFF, S_STEPS, S_TURN,
)
from noeira.envs.g1_hoi.starts import hoi_start_frames
from noeira.envs.g1_hoi.task import *
from noeira.envs.g1_joystick.task import (
    JOY_HIST, JOY_NU, JOY_PROPRIO, TAB_EFFORT, TAB_KD, TAB_KP, TAB_SOFT_HI,
    TAB_SOFT_LO, proprio_noise,
)
from noeira.envs.robots.unitree_g1_mjlab_hoi_xml import (
    G1H_BOX_BODY, G1H_BOX_QPOS, G1H_BOX_QVEL, UnitreeG1MjlabHoiModel,
)
from noeira.nn.constants import DT
from noeira.nn.core.ptr import mptr
from noeira.nn.core.tensor import Tensor, TensorImpl
from noeira.physics3d.adjoint.actuation import pd_torque
from noeira.physics3d.fields import Data, Model
from noeira.physics3d.gpu.constants import (
    CONTACT_IDX_BODY_A, CONTACT_IDX_BODY_B, CONTACT_IDX_FORCE_N, CONTACT_SIZE,
    META_IDX_NUM_CONTACTS, MODEL_META_IDX_SOLVER_ITERATIONS,
    MODEL_META_IDX_SOLVER_TOLERANCE,
)
from noeira.physics3d.integrator.euler import EulerIntegrator
from noeira.physics3d.model.model_dims import ModelDims

comptime F = Scalar[DT]
comptime HT = DType.float64
comptime H = Float64
comptime N = 8
comptime AGAIN = 3  # the step after which world NEW starts an episode
comptime OBS = G1HoiEnv[N, 8].OBS_DIM
comptime SUB = G1HoiEnv[N, 8].SUB
comptime STATE = G1HoiEnv[N, 8].STATE_DIM
comptime HIST = HOI_HIST * JOY_PROPRIO
comptime FRAME_PREV = 2 * JOY_NU + 6  # in a frame, the action as applied
comptime TOLD = JOY_PROPRIO + HOI_GOAL + HOI_ACTOR - 1  # in the critic's: the force
comptime GAMMA: H = 0.97
comptime M = UnitreeG1MjlabHoiModel
comptime MD = ModelDims[M]

comptime WALK = 0
comptime KICK = 1
comptime MEET = 2
comptime LIFT = 3
comptime CARRY = 4
comptime NEW = 5
comptime DROP = 6
comptime WILD = 7
comptime NEW_START = 300  # the hands on the box, on the floor


def _name(w: Int) -> String:
    var names: List[String] = [
        "walking", "kicking the box", "the hands meet it", "lifting",
        "carrying", "the clip's end, a new episode", "the box away, large actions",
        "a refused step",
    ]
    return names[w]


def _start(w: Int) -> Int:
    """The clip's frame. The hands touch the box from 259 on; 652 is four
    steps from the last."""
    # KICK: the clip has the right thigh in the box at frames 43 to 49 and nowhere
    # else before the hands (the box moves at other frames with nothing on it)
    # DROP: the clip asks for the hold from frame 259 on
    var frames: List[Int] = [20, 44, 255, 350, 470, 652, 255, 100]
    return frames[w]


def _pair_body(p: Int) -> Int:
    """The body of pair `p`, as MuJoCo numbers the scene's: the hands, the
    wrists, the elbows, the shoulders, the torso (and the head on it), the
    pelvis. Not the task's table: read from the model by name."""
    var bodies: List[Int] = [23, 30, 22, 29, 20, 27, 19, 26, 16, 16, 1]
    return bodies[p]


def _noise(k: Int) -> H:
    """In [-1, 1], the same on every machine."""
    var x = (k * 7919 + 104729) * 1103515245 % 2147483648
    return H(x) / 1073741824.0 - 1


struct World(Copyable, Movable):
    """What a step reads of a world and changes."""

    var q: List[H]
    var v: List[H]
    var hist: List[H]
    var prev: List[H]
    var info: List[H]

    def __init__(out self):
        self.q = List[H]()
        self.v = List[H]()
        self.hist = List[H]()
        self.prev = List[H]()
        self.info = List[H]()


def _row(mut t: Tensor, w: Int, n: Int) -> List[H]:
    var out = List[H](capacity=n)
    for i in range(n):
        out.append(H(t.data[w * n + i]))
    return out^


def _worlds[STEPS: Int](
    mut env: G1HoiEnv[N, STEPS], ctx: DeviceContext[]
) raises -> List[World]:
    env.win.d.qpos.download(ctx)
    env.win.d.qvel.download(ctx)
    env.hist.download(ctx)
    env.prev.download(ctx)
    env.info.download(ctx)
    var out = List[World]()
    for w in range(N):
        var x = World()
        for i in range(HOI_NQ):
            x.q.append(H(env.win.d.qpos.data[w * HOI_NQ + i]))
        for i in range(HOI_NV):
            x.v.append(H(env.win.d.qvel.data[w * HOI_NV + i]))
        x.hist = _row(env.hist, w, HIST)
        x.prev = _row(env.prev, w, JOY_NU)
        x.info = _row(env.info, w, HOI_INFO)
        out.append(x^)
    return out^


struct Given(Movable):
    """A window's actions and the weights of its objective, by step and world."""

    var actions: List[H]  # [STEPS, N, JOY_NU]
    var of_obs: List[H]  # [STEPS, N, OBS]
    var of_after: List[H]  # [STEPS, N, HOI_CRITIC]

    def __init__(out self):
        self.actions = List[H]()
        self.of_obs = List[H]()
        self.of_after = List[H]()


struct Seen(Movable):
    """The last rollout's, by step: for the forward comparison."""

    var obs: List[List[H]]
    var state: List[List[H]]
    var after: List[List[H]]
    var info: List[List[H]]
    var reward: List[H]
    var ended: List[Bool]
    var over: List[Bool]
    var cut: Int  # setpoints that a motor's range stopped

    def __init__(out self):
        self.obs = List[List[H]]()
        self.state = List[List[H]]()
        self.after = List[List[H]]()
        self.info = List[List[H]]()
        self.reward = List[H]()
        self.ended = List[Bool]()
        self.over = List[Bool]()
        self.cut = 0


def _finite(x: H) -> Bool:
    return x == x and abs(x) < 1e30


struct Host(Movable):
    var m: Model[HT, MD]
    var d: Data[HT, MD, 1]
    var integ: EulerIntegrator[
        HT, MD, M.CONE_TYPE, 1, "newton", MAX_CONDIM=M.MAX_CONDIM
    ]
    var tabs: HoiTables
    var work: List[H]
    var terms: List[H]

    def __init__(out self, ctx: DeviceContext[], clip: HoiClip) raises:
        self.m = Model[HT, MD]()
        M.init_fields[HT](ctx, self.m)
        self.m.meta.data[MODEL_META_IDX_SOLVER_ITERATIONS] = 100
        self.m.meta.data[MODEL_META_IDX_SOLVER_TOLERANCE] = 1e-14
        self.d = Data[HT, MD, 1]()
        self.integ = type_of(self.integ)()
        self.tabs = hoi_tables(self.m, clip)
        self.work = List[H](length=HOI_WORK, fill=0)
        self.terms = List[H](length=HOI_TERMS, fill=0)

    def run(
        mut self, start: World, w: Int, t0: Int, t1: Int, g: Given,
        mut seen: Seen, moved: Int = -1, by: H = 0, lift: H = 0,
        joint: Int = 0, turn: H = 0,
    ) raises -> H:
        """World `w` over steps t0 .. t1 - 1; action number `moved` of the
        window, a world's, is moved `by`, and at the start the pelvis `lift`
        and joint number `joint` `turn`."""
        var x = start.copy()
        x.q[2] += lift
        x.q[7 + joint] += turn
        var J = 0.0
        var scale = 1.0
        var tab = mptr(self.tabs.tab)
        var tree = mptr(self.tabs.tree)
        var frames = mptr(self.tabs.frames)
        var work = mptr(self.work)
        seen = Seen()
        for j in range(HOI_NV):
            self.d.qacc_warmstart.data[j] = 0
        for t in range(t0, t1):
            var a = List[H](capacity=JOY_NU)
            for j in range(JOY_NU):
                var e = by if t * JOY_NU + j == moved else 0.0
                a.append(g.actions[(t * N + w) * JOY_NU + j] + e)
            var f = Int(x.info[I_FRAME])

            # what the policy and the critic see of the state as it is
            hoi_derive(tab, tree, mptr(x.q), mptr(x.v), work)
            var obs = x.hist.copy()
            for _ in range(HOI_ACTOR + HOI_GOAL):
                obs.append(0)
            hoi_actor(
                tab, mptr(x.q), mptr(x.v), work,
                mptr(x.info).unsafe_offset(I_FORCE),
                mptr(obs).unsafe_offset(HIST),
            )
            hoi_goal(
                tab, frames, f, work, mptr(obs).unsafe_offset(HIST + HOI_ACTOR)
            )
            var state = List[H](length=HOI_CRITIC, fill=0)
            hoi_critic(
                tab, frames, f, mptr(x.q), mptr(x.v), work, mptr(x.prev),
                mptr(x.info).unsafe_offset(I_FORCE),
                mptr(x.info).unsafe_offset(I_TOUCH), x.info[I_MISS],
                mptr(state),
            )
            for i in range(OBS):
                J += scale * obs[i] * g.of_obs[(t * N + w) * OBS + i]

            # the physics
            var target = List[H](capacity=JOY_NU)
            var applied = List[H](capacity=JOY_NU)
            for j in range(JOY_NU):
                var base = hoi_base(tab, frames, f, j)
                target.append(hoi_ctrl(tab, j, base, a[j]))
                applied.append(hoi_applied(tab, j, base, a[j]))
                # by more than the rounding of there and back
                if abs(applied[j] - a[j]) > 1e-6:
                    seen.cut += 1
            for i in range(HOI_NQ):
                self.d.qpos.data[i] = x.q[i]
            for i in range(HOI_NV):
                self.d.qvel.data[i] = x.v[i]
            for _ in range(SUB):
                for i in range(HOI_NV):
                    self.d.qfrc.data[i] = 0
                for j in range(JOY_NU):
                    self.d.qfrc.data[6 + j] = pd_torque(
                        self.tabs.tab[TAB_KP + j], self.tabs.tab[TAB_KD + j],
                        self.tabs.tab[TAB_EFFORT + j], target[j],
                        self.d.qpos.data[7 + j], self.d.qvel.data[6 + j],
                    )
                self.integ.step["cpu"](self.d, self.m)

            # is it taken, and what touched the box
            var kept = True
            for i in range(HOI_NQ):
                var qi = self.d.qpos.data[i]
                kept = kept and _finite(qi) and abs(qi) <= MAX_REACH
            for i in range(HOI_NV):
                var vi = self.d.qvel.data[i]
                kept = kept and _finite(vi) and abs(vi) <= MAX_SPEED
            for i in range(I_TOUCH, HOI_INFO):
                x.info[i] = 0
            if kept:
                for i in range(HOI_NQ):
                    x.q[i] = self.d.qpos.data[i]
                for i in range(HOI_NV):
                    x.v[i] = self.d.qvel.data[i]
                var n = min(
                    Int(self.d.meta.data[META_IDX_NUM_CONTACTS]),
                    MD.MAX_CONTACTS,
                )
                for c in range(n):
                    var o = c * CONTACT_SIZE
                    var one = Int(self.d.contacts.data[o + CONTACT_IDX_BODY_A])
                    var two = Int(self.d.contacts.data[o + CONTACT_IDX_BODY_B])
                    if one != G1H_BOX_BODY and two != G1H_BOX_BODY:
                        continue
                    var other = two if one == G1H_BOX_BODY else one
                    if other < 0:  # the floor: a plane's body is written -1
                        x.info[I_TOUCH + 1] = 1
                        continue
                    x.info[I_TOUCH] = 1
                    for p in range(HOI_PAIRS):
                        if _pair_body(p) == other:
                            x.info[I_FORCE + p] += self.d.contacts.data[
                                o + CONTACT_IDX_FORCE_N
                            ]
                            break
            else:
                for i in range(HOI_NV):
                    x.v[i] = 0
                    self.d.qacc_warmstart.data[i] = 0
            var f2 = hoi_next(tab, f)
            x.info[I_FRAME] = H(f2)
            x.info[I_EP] += 1
            x.info[I_KEPT] = 1.0 if kept else 0.0

            # the newest frame, the hold, the reward
            hoi_derive(tab, tree, mptr(x.q), mptr(x.v), work)
            var hist = List[H](capacity=HIST)
            for i in range(JOY_PROPRIO, HIST):
                hist.append(x.hist[i])
            for _ in range(JOY_PROPRIO):
                hist.append(0)
            x.hist = hist^
            hoi_proprio(
                tab, mptr(x.q), mptr(x.v), work, mptr(applied),
                mptr(x.hist).unsafe_offset(HIST - JOY_PROPRIO),
            )
            var here = frames.unsafe_offset(f2 * F_REC)
            x.info[I_MISS] = hoi_miss(tab, here, work, x.info[I_MISS])
            var r = hoi_reward[HT, False](
                tab, here, mptr(x.q), mptr(applied), mptr(x.prev),
                mptr(self.terms), work, work, work, work,
            )
            var after = List[H](length=HOI_CRITIC, fill=0)
            hoi_critic(
                tab, frames, f2, mptr(x.q), mptr(x.v), work, mptr(applied),
                mptr(x.info).unsafe_offset(I_FORCE),
                mptr(x.info).unsafe_offset(I_TOUCH), x.info[I_MISS],
                mptr(after),
            )
            J += scale * r
            for i in range(HOI_CRITIC):
                J += scale * after[i] * g.of_after[(t * N + w) * HOI_CRITIC + i]
            scale *= GAMMA
            seen.ended.append(not kept or hoi_ended(here, mptr(x.q), work))
            seen.over.append(hoi_over(tab, f2))
            seen.reward.append(r)
            seen.obs.append(obs^)
            seen.state.append(state^)
            seen.after.append(after^)
            seen.info.append(x.info.copy())
            x.prev = applied^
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


def _apart(theirs: List[H], after: List[F], row: Int) -> H:
    """How far a step's `after` is from the host's: the force on the box, which
    is all of a stiff contact's rounding, as a part of itself."""
    var off = 0.0
    for i in range(HOI_CRITIC):
        var d = abs(theirs[i] - H(after[row * HOI_CRITIC + i]))
        if i == TOLD:
            d = d / (1 + 10 * abs(theirs[i]))
        off = max(off, d)
    return off


def _edge[STEPS: Int](
    mut host: Host, mut env: G1HoiEnv[N, STEPS], start: World, w: Int,
    t0: Int, t1: Int, g: Given, after: List[F], base: Seen, left: H,
) raises -> Int:
    """The step where the device and the host (`base`) part, if roundings did
    it, or t1. They did if each step up to there is the host's own, started from
    the state that the DEVICE had before it or from one up to 2e-6 m higher or
    lower, or with one joint turned by 1e-6 rad (two links of the robot can
    touch, and its height does not move them apart): to 1e-4, and what the
    device's solver left over (`left`, a part of the largest force)."""
    var part = t1
    for t in range(t0, t1):
        if _apart(base.after[t - t0], after, t * N + w) > 2e-3:
            part = min(part, t)
    if part == t1:
        return t1
    for t in range(t0, part + 1):
        var x = start.copy()
        if t > t0:
            var r = (t - 1) * N + w
            for i in range(HOI_NQ):
                x.q[i] = H(env.q1.data[r * HOI_NQ + i])
            for i in range(HOI_NV):
                x.v[i] = H(env.v1.data[r * HOI_NV + i])
            for j in range(JOY_NU):
                x.prev[j] = H(after[r * HOI_CRITIC + FRAME_PREV + j])
            for i in range(HOI_INFO):
                x.info[i] = H(env.infos.data[r * HOI_INFO + i])
        var near = 1e30
        for k in range(-4, 5):
            var seen = Seen()
            _ = host.run(x, w, t, t + 1, g, seen, lift=H(k) * 5e-7)
            near = min(near, _apart(seen.after[0], after, t * N + w))
        for j in range(2 * JOY_NU):
            if near <= 1e-4 + 3 * left:
                break
            var seen = Seen()
            _ = host.run(
                x, w, t, t + 1, g, seen, joint=j // 2,
                turn=1e-6 if j % 2 == 0 else -1e-6,
            )
            near = min(near, _apart(seen.after[0], after, t * N + w))
            if near <= 1e-4 + 3 * left:
                print("  step", t, "is the host's with joint", j // 2, "turned")
        if near > 1e-4 + 3 * left:
            print("  step", t, "is not the host's:", near)
            return t1
    return part


def window[STEPS: Int](
    ctx: DeviceContext[], mut host: Host, clip: HoiClip, size: H, joints: Int,
    seed: Int, most: H, goal: Bool = False,
) raises -> Int:
    """`joints`: how many derivatives at each step, of 29. `most`: the error
    allowed of a world's gradient, as a part of it. The failures.

    `goal`: no reward, and nothing weighed but what the policy is told of the
    clip's next frames. Its derivative is a small part of a whole objective's,
    and the goal of the wrong frame did not show there."""
    print(
        "== a window of", STEPS, "steps, actions", seed,
        "| the clip's goal alone" if goal else "",
    )
    var env = G1HoiEnv[N, STEPS](ctx, clip)
    var weights = List[H]()
    if goal:
        for i in range(HOI_TERMS):
            weights.append(host.tabs.tab[H_WEIGHT + i])
            host.tabs.tab[H_WEIGHT + i] = 0
            env.tab.data[H_WEIGHT + i] = 0
        env.tab.upload_resident(ctx)

    var ended = Tensor.alloc_gpu(ctx, N)
    var draw = TensorImpl[DType.uint64].alloc_gpu(ctx, 1)
    draw.dev.value().enqueue_fill(0)
    var pu = rebind[PU](draw.dev.value().unsafe_ptr())
    for w in range(N):
        var only = List[F](length=N, fill=0)
        only[w] = 1
        _upload(ended, only, ctx)
        env.start_at([_start(w)])
        env.restart(at(ended), pu, 11, 0)
        ctx.synchronize()

    # ── the cases ───────────────────────────────────────────────────────────
    env.win.d.qpos.download(ctx)
    env.win.d.qvel.download(ctx)
    env.win.d.qpos.data[DROP * HOI_NQ + G1H_BOX_QPOS] += 0.6
    if STEPS > 8:
        env.win.d.qvel.data[WILD * HOI_NV + G1H_BOX_QVEL + 2] = 1.5e3
    else:
        env.win.d.qvel.data[WILD * HOI_NV + 6 + 10] = 1e5
    env.win.d.qpos.upload_resident(ctx)
    env.win.d.qvel.upload_resident(ctx)
    # A force left on the root's dofs and on the box's by whatever ran before:
    # a step's only forces are its servos', and those two have none.
    env.win.d.qfrc.download(ctx)
    for w in range(N):
        for i in range(6):
            env.win.d.qfrc.data[w * HOI_NV + i] = 40
            env.win.d.qfrc.data[w * HOI_NV + G1H_BOX_QVEL + i] = 40
    env.win.d.qfrc.upload_resident(ctx)
    ctx.synchronize()
    var first = _worlds(env, ctx)

    # ── forwards, on the device ─────────────────────────────────────────────
    comptime ALL = STEPS * N
    var actions = Tensor.alloc_gpu(ctx, ALL * JOY_NU)
    var given = _weights(ALL * JOY_NU, 5000 + 100000 * seed, size)
    for t in range(STEPS):
        for j in range(JOY_NU):
            given[(t * N + DROP) * JOY_NU + j] *= 3
        # Three times is not past any motor's range: an ankle's, the nearest,
        # stops a setpoint 4.1 actions from the clip. So two of them are asked
        # 5.5 on every other step, one way and then the other.
        if t % 2 == 0:
            var far = F(5.5) if t % 4 == 0 else F(-5.5)
            given[(t * N + DROP) * JOY_NU + 5] = far
            given[(t * N + DROP) * JOY_NU + 11] = -far
    _upload(actions, given, ctx)
    var c_obs = Tensor.alloc_gpu(ctx, ALL * OBS)
    var of_obs = _weights(ALL * OBS, 90000, 0.02)
    var c_after = Tensor.alloc_gpu(ctx, ALL * HOI_CRITIC)
    var of_after = _weights(ALL * HOI_CRITIC, 700000, 0.05)
    # the force has no derivative, and none is asked of it
    for r in range(ALL):
        of_obs[r * OBS + HIST + HOI_ACTOR - 1] = 0
        of_after[r * HOI_CRITIC + TOLD] = 0
        if goal:
            for i in range(HIST + HOI_ACTOR):
                of_obs[r * OBS + i] = 0
            for i in range(HOI_CRITIC):
                of_after[r * HOI_CRITIC + i] = 0
    _upload(c_obs, of_obs, ctx)
    _upload(c_after, of_after, ctx)
    var obs = Tensor.alloc_gpu(ctx, ALL * OBS)
    var state = Tensor.alloc_gpu(ctx, ALL * HOI_CRITIC)
    var after = Tensor.alloc_gpu(ctx, ALL * HOI_CRITIC)
    var rew = Tensor.alloc_gpu(ctx, ALL)
    var dead = Tensor.alloc_gpu(ctx, ALL)
    var over = Tensor.alloc_gpu(ctx, ALL)
    var only = List[F](length=N, fill=0)
    only[NEW] = 1
    _upload(ended, only, ctx)
    env.start_at([NEW_START])
    var second = List[World]()
    for t in range(STEPS):
        env.observe(at(obs, t * N * OBS))
        env.observe_critic(at(state, t * N * HOI_CRITIC))
        env.step(
            t, at(actions, t * N * JOY_NU), at(rew, t * N),
            at(after, t * N * HOI_CRITIC), at(dead, t * N),
        )
        env.closed(t, at(over, t * N))
        if t == AGAIN:
            env.restart(at(ended), pu, 12, 0)
            second = _worlds(env, ctx)
    obs.download(ctx)
    state.download(ctx)
    after.download(ctx)
    rew.download(ctx)
    dead.download(ctx)
    over.download(ctx)
    env.infos.download(ctx)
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
        env.after_vjp(t, at(c_after, t * N * HOI_CRITIC))
        env.step_vjp(
            t, at(actions, t * N * JOY_NU), at(g_action, t * N * JOY_NU),
            at(bad), at(residual),
        )
        env.observe_vjp(t, at(c_obs, t * N * OBS))
        ctx.synchronize()
    env.end_vjp()
    g_action.download(ctx)
    bad.download(ctx)
    residual.download(ctx)
    var still = _worlds(env, ctx)

    # ── the host ────────────────────────────────────────────────────────────
    var g = Given()
    g.actions = _list(actions.data)
    g.of_obs = _list(c_obs.data)
    g.of_after = _list(c_after.data)
    var fails = 0
    var edges = 0
    var refused = 0
    var before = 0  # derivatives compared of the episode that ends inside
    var cut = 0  # setpoints of DROP that a motor's range stopped
    var floor = 0  # steps of WALK with the box on the floor
    var away = 0  # steps of DROP that end the episode,
    var missing = 0  # and without the hold that the clip has
    var kicked = 0  # steps of KICK with the robot on the box
    var held = 0  # steps of CARRY with a force on the box that is told
    var closed = 0  # steps of NEW that the clip was over at
    var not_taken = 0  # steps of WILD that were refused
    var bare = 0  # worlds whose derivative is all zeros, or compared nowhere
    for w in range(N):
        var off_r = 0.0
        var off_c = 0.0
        var off_o = 0.0
        var off_f = 0.0  # the force that is told, as a part of itself
        var off_i = 0.0  # what touched, the hold, the frame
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
            if w == DROP:
                cut += seen.cut
            var same = _edge(
                host, env, start, w, t0, t1, g, after.data, seen,
                H(residual.data[w]),
            )
            if same < t1:
                note += " an edge at step " + String(same)
                edges += 1
            var zero_to = t0  # steps whose derivative is none: refused
            for t in range(t0, same):
                var r = t * N + w
                var k = t - t0
                off_r = max(off_r, abs(H(rew.data[r]) - seen.reward[k]))
                if (dead.data[r] != 0) != seen.ended[k]:
                    wrong_end += 1
                if (over.data[r] != 0) != seen.over[k]:
                    wrong_end += 1
                for i in range(HOI_CRITIC):
                    var da = abs(H(after.data[r * HOI_CRITIC + i]) - seen.after[k][i])
                    var ds = abs(H(state.data[r * HOI_CRITIC + i]) - seen.state[k][i])
                    if i == TOLD:
                        off_f = max(off_f, da / (1 + 10 * abs(seen.after[k][i])))
                        off_f = max(off_f, ds / (1 + 10 * abs(seen.state[k][i])))
                    else:
                        off_c = max(off_c, max(da, ds))
                for i in range(OBS):
                    var d = abs(H(obs.data[r * OBS + i]) - seen.obs[k][i])
                    if i == HIST + HOI_ACTOR - 1:
                        off_f = max(off_f, d / (1 + 10 * abs(seen.obs[k][i])))
                    else:
                        off_o = max(off_o, d)
                for i in range(I_FORCE):
                    off_i = max(off_i, abs(
                        H(env.infos.data[r * HOI_INFO + i]) - seen.info[k][i]
                    ))
                if w == WALK and seen.info[k][I_TOUCH + 1] != 0:
                    floor += 1
                if w == DROP and seen.ended[k]:
                    away += 1
                if w == DROP and seen.info[k][I_MISS] >= 1:
                    missing += 1
                if w == KICK and seen.info[k][I_TOUCH] != 0:
                    kicked += 1
                if w == CARRY and seen.after[k][TOLD] > 0.05:
                    held += 1
                if w == NEW and seen.over[k]:
                    closed += 1
                if seen.info[k][I_KEPT] == 0:
                    zero_to = t + 1
                    if w == WILD:
                        not_taken += 1
            if same < t1:
                continue
            # a world that is refused has zeros up to some step (a later step
            # with none is something else: the last, with nothing weighed
            # after it)
            var from_ = t0
            if bad.data[w] != 0:
                for t in range(t0, t1):
                    var some = False
                    for j in range(JOY_NU):
                        some = some or (
                            g_action.data[(t * N + w) * JOY_NU + j] != 0
                        )
                    if some:
                        break
                    from_ = t + 1
                if from_ > zero_to:
                    refused += 1
                    note += " refused at step " + String(from_ - 1)
            # a step that was not taken gives nothing back, nor do those before
            for t in range(t0, zero_to):
                for j in range(JOY_NU):
                    if g_action.data[(t * N + w) * JOY_NU + j] != 0:
                        note += " a derivative through a step not taken"
                        off_g = 1
            from_ = max(from_, zero_to)
            var scale = 1.0
            var diff2 = 0.0
            var size2 = 0.0
            var where_ = String("")  # each step's error and its host's size
            var far = 0.0  # the derivative that is the most off, of this part
            var far_k = 0
            var far_got = 0.0
            var far_scale = 1.0
            var d_by = List[H]()  # each step's squared error, and size
            var s_by = List[H]()
            for t in range(t0, t1):
                var step_d = 0.0
                var step_s = 0.0
                var worst = 0.0
                var worst_j = 0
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
                    step_d += (got - want) ** 2
                    step_s += want ** 2
                    if abs(got - want) > worst:
                        worst = abs(got - want)
                        worst_j = j
                    if abs(got - want) > far:
                        far = abs(got - want)
                        far_k = k
                        far_got = got
                        far_scale = scale
                    dev2 += got ** 2
                    dot += got * want
                    compared += 1
                    if w == NEW and part == 0:
                        before += 1
                scale *= GAMMA
                d_by.append(step_d)
                s_by.append(step_s)
                where_ += (
                    " [" + String(t) + ": " + String(Float32(sqrt(step_d)))
                    + " of " + String(Float32(sqrt(step_s))) + ", joint "
                    + String(worst_j) + "]"
                )
            host2 += size2
            var off_part = sqrt(diff2 / max(size2, 1e-300))
            if off_part > most / 4:
                # where a gradient that is off, or near it, is off
                note += " by step, the error of the host's size:" + where_
                # The one that is the most off, as the host has it from states
                # as far from its own as the device's is: the pelvis 8 um lower
                # to 8 um higher (what the critic sees of the two differs by
                # 1e-5).
                note += (
                    " | step " + String(far_k // JOY_NU) + " joint "
                    + String(far_k % JOY_NU) + ": the device "
                    + String(Float32(far_got)) + ", the host around it"
                )
                var nearest = 1e300  # how near the host comes to the device
                for lifted in range(-8, 9):
                    comptime E2 = 1e-5
                    var a2 = host.run(
                        start, w, t0, t1, g, seen, far_k, E2, H(lifted) * 1e-6
                    )
                    var b2 = host.run(
                        start, w, t0, t1, g, seen, far_k, -E2, H(lifted) * 1e-6
                    )
                    var there = (a2 - b2) / (2 * E2) / far_scale
                    nearest = min(nearest, abs(there - far_got))
                    note += " " + String(Float32(there))
                # AN EDGE OF THE DERIVATIVE: a contact that is made or not
                # within those few micrometres, and the host from one of those
                # states has the device's derivative, to a tenth of what its
                # own is off by. The steps up to the last that is off have no
                # derivative to compare; the later ones are compared.
                if off_part > most and nearest <= 0.1 * far:
                    var last_off = 0
                    for i in range(len(d_by)):
                        if sqrt(d_by[i]) > 1e-3 * sqrt(s_by[i]) + 1e-12:
                            last_off = i
                    diff2 = 0
                    size2 = 0
                    for i in range(last_off + 1, len(d_by)):
                        diff2 += d_by[i]
                        size2 += s_by[i]
                    off_part = sqrt(diff2 / max(size2, 1e-300))
                    if size2 == 0:
                        off_part = 1  # nothing left to compare
                    edges += 1
                    note += (
                        " | an edge of the derivative, up to step "
                        + String(t0 + last_off)
                    )
            if w == NEW:
                note += " episode " + String(part) + ": " + String(off_part)
            off_g = max(off_g, off_part)
        var cosine = dot / sqrt(max(host2 * dev2, 1e-300))
        var ok = (
            off_r < 1e-3 and off_c < 2e-2 and off_o < 2e-2 and off_f < 2e-2
            and off_i == 0 and wrong_end == 0 and off_g < most
            and jumps * 20 <= compared
        )
        print(
            "PASS" if ok else "FAIL", _name(w), "| reward", off_r, "critic",
            off_c, "policy", off_o, "force", off_f, "given", off_i, "endings",
            wrong_end, "| gradient", off_g, "cosine", cosine, "of", compared,
            "jumps", jumps, "| residual", residual.data[w], note,
        )
        if not ok:
            fails += 1
        if compared == 0 or host2 == 0 or dev2 == 0:
            bare += 1

    # ── what each case is there for, and what the backward pass left alone ──
    def check(name: String, ok: Bool) {mut fails}:
        print("PASS" if ok else "FAIL", name)
        if not ok:
            fails += 1

    check("at most two worlds on an edge", edges <= 2)
    check("no world refused", refused == 0)
    check("a new episode", second[NEW].info[I_EP] == 0
          and Int(second[NEW].info[I_FRAME]) == NEW_START)
    check("and the one before it, compared", before > 0)
    check("the clip was over at the step before it", closed == 1)
    check("a step that was refused", not_taken == 1)
    check("a derivative that is not zero, compared in every world off an edge", bare <= edges)
    if not goal:
        # what the actions of these windows meet; the goal's are others
        check("setpoints that a motor's range stopped", cut >= 3)
        check("the box on the floor", floor >= 2)
        check("the box away: episodes that end", away >= 2)
        check("and steps without the hold", missing >= 2)
        check("the robot on the box that it kicks", kicked >= 2)
        check("a force on the box that the policy is told", held >= 2)
    var same = True
    for w in range(N):
        for i in range(HOI_NQ):
            same = same and last[w].q[i] == still[w].q[i]
        for i in range(HOI_NV):
            same = same and last[w].v[i] == still[w].v[i]
        for i in range(HOI_INFO):
            same = same and last[w].info[i] == still[w].info[i]
        for i in range(HIST):
            same = same and last[w].hist[i] == still[w].hist[i]
    check("the worlds are as they were", same)
    for i in range(len(weights)):
        host.tabs.tab[H_WEIGHT + i] = weights[i]
    return fails


def kept_states(ctx: DeviceContext[], clip: HoiClip) raises -> Int:
    """States that are kept, and worlds that go on from them."""
    print("== states that are kept")
    comptime STEPS = 8
    comptime RING = 32
    comptime ROWS = 2 * STEPS + 1
    var env = G1HoiEnv[N, STEPS](ctx, clip)
    var ended = Tensor.alloc_gpu(ctx, N)
    ended.dev.value().enqueue_fill(1)
    var draw = TensorImpl[DType.uint64].alloc_gpu(ctx, 1)
    draw.dev.value().enqueue_fill(0)
    var pu = rebind[PU](draw.dev.value().unsafe_ptr())
    env.restart(at(ended), pu, 21, 0)
    var states = Tensor.alloc_gpu(ctx, RING * N * STATE)
    states.dev.value().enqueue_fill(0)
    var actions = Tensor.alloc_gpu(ctx, ROWS * N * JOY_NU)
    _upload(actions, _weights(ROWS * N * JOY_NU, 31000, 0.5), ctx)
    var obs = Tensor.alloc_gpu(ctx, ROWS * N * OBS)
    var state = Tensor.alloc_gpu(ctx, ROWS * N * HOI_CRITIC)
    var after = Tensor.alloc_gpu(ctx, ROWS * N * HOI_CRITIC)
    var rew = Tensor.alloc_gpu(ctx, ROWS * N)
    var dead = Tensor.alloc_gpu(ctx, N)
    # row k is the state after k steps; `after` and `rew` of row k are those of
    # the step that leaves it
    for k in range(ROWS):
        env.save_state(at(states, k * N * STATE))
        env.observe(at(obs, k * N * OBS))
        env.observe_critic(at(state, k * N * HOI_CRITIC))
        env.step(
            k % STEPS, at(actions, k * N * JOY_NU), at(rew, k * N),
            at(after, k * N * HOI_CRITIC), at(dead),
        )
    obs.download(ctx)
    state.download(ctx)
    after.download(ctx)
    rew.download(ctx)

    # other worlds: world w goes on from what world N - 1 - w left, at a row of
    # fewer steps than the history has frames for half of them
    env.restart(at(ended), pu, 22, 0)
    var pick = TensorImpl[DType.int32].alloc_gpu(ctx, N)
    var rows = List[Int]()
    var places = List[Int32]()
    for w in range(N):
        rows.append(5 if w % 2 == 0 else 2 * STEPS)
        places.append(Int32(rows[w] * N + N - 1 - w))
    pick.data = places^
    pick.upload_resident(ctx)
    env.load_state[RING, N](
        at(states), rebind[PI](pick.dev.value().unsafe_ptr())
    )
    var obs2 = Tensor.alloc_gpu(ctx, N * OBS)
    var state2 = Tensor.alloc_gpu(ctx, N * HOI_CRITIC)
    var after2 = Tensor.alloc_gpu(ctx, N * HOI_CRITIC)
    var rew2 = Tensor.alloc_gpu(ctx, N)
    var act2 = List[F](capacity=N * JOY_NU)
    for w in range(N):
        for j in range(JOY_NU):
            act2.append(
                actions.data[(rows[w] * N + N - 1 - w) * JOY_NU + j]
            )
    var actions2 = Tensor.alloc_gpu(ctx, N * JOY_NU)
    _upload(actions2, act2, ctx)
    env.observe(at(obs2))
    env.observe_critic(at(state2))
    env.step(0, at(actions2), at(rew2), at(after2), at(dead))
    obs2.download(ctx)
    state2.download(ctx)
    after2.download(ctx)
    rew2.download(ctx)

    var off_o = 0.0
    var off_s = 0.0
    var off_a = 0.0
    var moved = 0.0  # how far the worlds went: a load that does nothing shows
    for w in range(N):
        var from_ = rows[w] * N + N - 1 - w
        for i in range(OBS):
            off_o = max(off_o, abs(
                H(obs2.data[w * OBS + i]) - H(obs.data[from_ * OBS + i])
            ))
            moved = max(moved, abs(
                H(obs.data[from_ * OBS + i]) - H(obs.data[(N - 1 - w) * OBS + i])
            ))
        for i in range(HOI_CRITIC):
            off_s = max(off_s, abs(
                H(state2.data[w * HOI_CRITIC + i])
                - H(state.data[from_ * HOI_CRITIC + i])
            ))
            off_a = max(off_a, abs(
                H(after2.data[w * HOI_CRITIC + i])
                - H(after.data[from_ * HOI_CRITIC + i])
            ))
        off_a = max(off_a, abs(H(rew2.data[w]) - H(rew.data[from_])))
    var ok = off_o == 0 and off_s == 0 and off_a < 1e-5 and moved > 0.1
    print(
        "PASS" if ok else "FAIL", "a world that goes on from a kept state:",
        "what the policy sees", off_o, "the critic", off_s,
        "its next step", off_a, "| the states are", moved, "apart",
    )
    return 0 if ok else 1


def _restart_at[STEPS: Int](
    mut env: G1HoiEnv[N, STEPS], frames: List[Int], key: UInt64,
    ctx: DeviceContext[],
) raises:
    """World w at frames[w] (fewer frames than worlds: the others are left)."""
    var ended = Tensor.alloc_gpu(ctx, N)
    var draw = TensorImpl[DType.uint64].alloc_gpu(ctx, 1)
    draw.dev.value().enqueue_fill(0)
    for w in range(len(frames)):
        var only = List[F](length=N, fill=0)
        only[w] = 1
        _upload(ended, only, ctx)
        env.start_at([frames[w]])
        env.restart(
            at(ended), rebind[PU](draw.dev.value().unsafe_ptr()), key, 0
        )
        ctx.synchronize()


def moved_starts(
    ctx: DeviceContext[], mut host: Host, clip: HoiClip
) raises -> Int:
    """Starts that are moved a little from the clip: each move inside its
    bound, the largest of each kind past a third of it, world 0 not moved."""
    print("== starts that are moved")
    comptime FRAME = 300
    var fails = 0
    var env = G1HoiEnv[N, 8](ctx, clip)
    var ref_q = List[H]()
    var ref_v = List[H]()
    for i in range(HOI_NQ):
        ref_q.append(host.tabs.frames[FRAME * F_REC + F_QPOS + i])
    for i in range(HOI_NV):
        ref_v.append(host.tabs.frames[FRAME * F_REC + F_QVEL + i])
    var all = List[Int](length=N, fill=FRAME)

    def check(name: String, ok: Bool) {mut fails}:
        print("PASS" if ok else "FAIL", name)
        if not ok:
            fails += 1

    # not asked for: the clip's own state, every world
    _restart_at(env, all, 41, ctx)
    var plain = _worlds(env, ctx)
    var exact = True
    var filled = True
    for w in range(N):
        for i in range(HOI_NQ):
            exact = exact and plain[w].q[i] == H(F(ref_q[i]))
        for i in range(HOI_NV):
            exact = exact and plain[w].v[i] == H(F(ref_v[i]))
        var size = 0.0
        for i in range(JOY_PROPRIO):
            size = max(size, abs(plain[w].hist[i]))
        filled = filled and size > 0.5  # gravity, in the robot's axes
        for f in range(1, HOI_HIST):
            for i in range(JOY_PROPRIO):
                filled = filled and (
                    plain[w].hist[f * JOY_PROPRIO + i] == plain[w].hist[i]
                )
    check("not asked for, every world starts on the clip", exact)
    check("each frame of a new episode's history is what it sees at its start", filled)

    env.move_starts(True)
    _restart_at(env, all, 41, ctx)
    var x = _worlds(env, ctx)
    comptime EPS = 2e-6
    var inside = True
    var first = True
    var rest = True  # what is not moved: the height, the box, the joints' speeds
    var most = List[H](length=6, fill=0)  # x y, the turn, a joint, v, w, a reading
    var axis = List[H](length=3, fill=0)  # the largest turn about x, y and z
    var bound: List[H] = [0.02, 0.06557, 0.03, 0.1, 0.1, 0.1]
    var differ = 0.0
    for w in range(N):
        var q = x[w].q.copy()
        var v = x[w].v.copy()
        var dx = max(abs(q[0] - ref_q[0]), abs(q[1] - ref_q[1]))
        var norm = sqrt(q[3] * q[3] + q[4] * q[4] + q[5] * q[5] + q[6] * q[6])
        # the turn from the clip's orientation: twice the arc sine of the
        # vector part of q conj(ref)
        var vx = -q[3] * ref_q[4] + q[4] * ref_q[3] - q[5] * ref_q[6] + q[6] * ref_q[5]
        var vy = -q[3] * ref_q[5] + q[4] * ref_q[6] + q[5] * ref_q[3] - q[6] * ref_q[4]
        var vz = -q[3] * ref_q[6] - q[4] * ref_q[5] + q[5] * ref_q[4] + q[6] * ref_q[3]
        var half = sqrt(vx * vx + vy * vy + vz * vz)
        var turn = 2 * half * (1 + half * half / 6)
        # and about each of the world's axes: 0.03, 0.03 and 0.05 rad
        var about: List[H] = [vx, vy, vz]
        for i in range(3):
            about[i] = abs(about[i]) * 2 * (1 + half * half / 6)
            inside = inside and about[i] <= (0.05 if i == 2 else 0.03) + 1e-5
            if w > 0:
                axis[i] = max(axis[i], about[i])
        var dj = 0.0
        for j in range(JOY_NU):
            dj = max(dj, abs(q[7 + j] - ref_q[7 + j]))
            inside = inside and q[7 + j] >= host.tabs.tab[TAB_SOFT_LO + j] - EPS
            inside = inside and q[7 + j] <= host.tabs.tab[TAB_SOFT_HI + j] + EPS
        var dv = max(abs(v[0] - ref_v[0]), abs(v[1] - ref_v[1]))
        inside = inside and abs(v[2] - ref_v[2]) <= 0.05 + EPS
        var dw = 0.0
        for i in range(3, 6):
            dw = max(dw, abs(v[i] - ref_v[i]))
        # the newest frame of the history against the one before it
        var dh = 0.0
        for i in range(JOY_PROPRIO):
            var d = abs(x[w].hist[HIST - JOY_PROPRIO + i] - x[w].hist[i])
            inside = inside and d <= H(proprio_noise[HT](i)) + EPS
            dh = max(dh, d)
        for f in range(1, HOI_HIST - 1):
            for i in range(JOY_PROPRIO):
                rest = rest and x[w].hist[f * JOY_PROPRIO + i] == x[w].hist[i]
        var moves: List[H] = [dx, turn, dj, dv, dw, dh]
        inside = inside and abs(norm - 1) < 1e-5
        for k in range(6):
            inside = inside and moves[k] <= bound[k] * (1 + 1e-3) + EPS
        rest = rest and q[2] == H(F(ref_q[2]))
        for i in range(G1H_BOX_QPOS, HOI_NQ):
            rest = rest and q[i] == H(F(ref_q[i]))
        for i in range(6, HOI_NV):
            rest = rest and v[i] == H(F(ref_v[i]))
        if w == 0:
            for k in range(6):
                first = first and moves[k] == 0
        else:
            for k in range(6):
                most[k] = max(most[k], moves[k])
            differ = max(differ, abs(q[0] - x[1].q[0]))
    print(
        "     the largest moves: place", most[0], "turn", most[1], "joint", most[2],
        "speed", most[3], "turning", most[4], "reading", most[5],
    )
    check("each move is inside its bound, the joints inside their soft range", inside)
    check("the first world is not moved", first)
    check("the height, the box, the joints' speeds and the older frames are the clip's", rest)
    print("     the largest turns about the world's axes:", axis[0], axis[1], axis[2])
    # about z past what x and y are allowed: the three bounds are not one
    var far = differ > 0 and axis[0] > 0.01 and axis[1] > 0.01 and axis[2] > 0.03
    for k in range(6):
        far = far and most[k] > bound[k] / 3
    check("the largest of each kind is past a third of its bound, and the worlds differ", far)
    return fails


def tally(ctx: DeviceContext[], mut host: Host, clip: HoiClip) raises -> Int:
    """An episode's tally against the same count made here from each step's
    outputs. World 5's box is put 0.6 m away, which fails at once; world 3
    reaches the clip's last frame at its fourth step and is stepped on."""
    print("== the tally of an episode")
    comptime STEPS = 8
    comptime FAILS = 5
    comptime ENDS = 3
    var fails = 0
    var env = G1HoiEnv[N, STEPS](ctx, clip)
    var frames: List[Int] = [0, 100, 300, 652, 470, 470, 20, 44]
    _restart_at(env, frames, 51, ctx)
    env.win.d.qpos.download(ctx)
    env.win.d.qpos.data[FAILS * HOI_NQ + G1H_BOX_QPOS] += 0.6
    env.win.d.qpos.upload_resident(ctx)
    var actions = Tensor.alloc_gpu(ctx, N * JOY_NU)
    _upload(actions, _weights(N * JOY_NU, 52000, 0.3), ctx)
    var rew = Tensor.alloc_gpu(ctx, N)
    var after = Tensor.alloc_gpu(ctx, N * HOI_CRITIC)
    var dead = Tensor.alloc_gpu(ctx, STEPS * N)
    var over = Tensor.alloc_gpu(ctx, STEPS * N)
    for t in range(STEPS):
        env.step(t, at(actions), at(rew), at(after), at(dead, t * N))
        env.closed(t, at(over, t * N))
    dead.download(ctx)
    over.download(ctx)
    env.q1.download(ctx)
    env.infos.download(ctx)
    env.score.download(ctx)

    var off = 0.0
    var whole = 0
    var good = 0
    var failed_at = -1
    var closed_at = -1
    var going = 0
    for w in range(N):
        var want = List[H](length=HOI_SCORES, fill=0)
        for t in range(STEPS):
            var r = t * N + w
            if want[S_FAILED] != 0 or want[S_CLOSED] != 0:
                continue
            if dead.data[r] != 0:
                want[S_FAILED] = 1
                if w == FAILS:
                    failed_at = t
                continue
            var q = List[H](capacity=HOI_NQ)
            for i in range(HOI_NQ):
                q.append(H(env.q1.data[r * HOI_NQ + i]))
            var f = Int(env.infos.data[r * HOI_INFO + I_FRAME])
            var e = hoi_errors(
                mptr(host.tabs.frames).unsafe_offset(f * F_REC), mptr(q)
            )
            want[S_OFF] = max(want[S_OFF], e[0])
            want[S_TURN] = max(want[S_TURN], e[1])
            want[S_STEPS] += 1
            if over.data[r] != 0:
                want[S_CLOSED] = 1
                if w == ENDS:
                    closed_at = t
        for i in range(HOI_SCORES):
            off = max(off, abs(H(env.score.data[w * HOI_SCORES + i]) - want[i]))
        if want[S_FAILED] == 0 and want[S_CLOSED] == 0:
            going += 1
        if want[S_CLOSED] != 0 and want[S_FAILED] == 0:
            whole += 1
            if want[S_OFF] < 0.2 and want[S_TURN] < 0.5235987755982988:
                good += 1

    def check(name: String, ok: Bool) {mut fails}:
        print("PASS" if ok else "FAIL", name)
        if not ok:
            fails += 1

    var said = env.verdict()
    var strict = env.verdict(off=0.0)
    var upright = env.verdict(turn=0.0)
    print(
        "     the tally is off by", off, "| failed at step", failed_at, "closed at step",
        closed_at, "| still going", going, "| verdict: success", said.success, "whole",
        said.whole, "box off", said.off_most, "m, turned", said.turn_most, "rad, steps",
        said.steps,
    )
    check("the tally is the count made here", off < 1e-5)
    check("a world failed at its first step, and its tally stopped there", failed_at == 0)
    check("a world reached the clip's end at its fourth, and was stepped on", closed_at == 3)
    check("the others are still going", going == N - 2)
    check("the verdict's shares are those counted here", (
        abs(said.success - H(good) / H(N)) < 1e-12 and abs(said.whole - H(whole) / H(N)) < 1e-12
        and whole == 1 and good == 1
    ))
    check("no success with no distance allowed", strict.success == 0 and strict.whole == said.whole)
    check("nor with no angle allowed", upright.success == 0 and upright.whole == said.whole)

    # a new episode has a new tally, and the others keep theirs
    var kept = List[H]()
    for i in range(N * HOI_SCORES):
        kept.append(H(env.score.data[i]))
    var again: List[Int] = [5]
    _restart_at(env, again, 52, ctx)
    env.score.download(ctx)
    var fresh = True
    for i in range(N * HOI_SCORES):
        var mine = i < HOI_SCORES
        fresh = fresh and H(env.score.data[i]) == (0.0 if mine else kept[i])
    check("a new episode has a new tally, the others keep theirs", fresh and kept[S_STEPS] == H(STEPS))
    # and no action before it: the others keep the one they applied last
    var now = _worlds(env, ctx)
    var none = True
    var theirs = 0.0
    for j in range(JOY_NU):
        none = none and now[0].prev[j] == 0
        for f in range(HOI_HIST):
            none = none and now[0].hist[(f + 1) * JOY_PROPRIO - JOY_NU + j] == 0
        theirs = max(theirs, abs(now[1].prev[j]))
    check("and no action before it, the others keep theirs", none and theirs > 0.1)
    return fails


def every_start(ctx: DeviceContext[], clip: HoiClip) raises -> Int:
    """Each frame an episode may start at, the robot on the box included: one
    step with no action from it."""
    print("== every start frame")
    var starts = hoi_start_frames(ctx, clip, tol=0.03, max_penetration=0.03)
    var env = G1HoiEnv[N, 8](ctx, clip)
    var actions = Tensor.alloc_gpu(ctx, N * JOY_NU)
    actions.dev.value().enqueue_fill(0)
    var rew = Tensor.alloc_gpu(ctx, N)
    var after = Tensor.alloc_gpu(ctx, N * HOI_CRITIC)
    var dead = Tensor.alloc_gpu(ctx, N)
    var failed = 0
    var refused = 0
    var fastest = 0.0
    var which = String("")
    var n = len(starts.frames)
    for at_ in range(0, n, N):
        var some = List[Int]()
        for k in range(at_, min(at_ + N, n)):
            some.append(starts.frames[k])
        _restart_at(env, some, 61, ctx)
        env.step(0, at(actions), at(rew), at(after), at(dead))
        dead.download(ctx)
        env.infos.download(ctx)
        env.v1.download(ctx)
        for w in range(len(some)):
            if env.infos.data[w * HOI_INFO + I_KEPT] == 0:
                refused += 1
            if dead.data[w] != 0:
                failed += 1
                which += " " + String(some[w])
            for i in range(HOI_NV):
                fastest = max(fastest, abs(H(env.v1.data[w * HOI_NV + i])))
    var ok = failed == 0 and refused == 0 and starts.settled() > 200
    print(
        "PASS" if ok else "FAIL", "no start frame fails at its first step:", n, "frames,",
        starts.settled(), "with the robot on the box | failed", failed, "refused", refused,
        "| the fastest dof after it", fastest, which,
    )
    return 0 if ok else 1


def main() raises:
    if len(argv()) < 2:
        raise Error("the folder of the unpacked clip, please (clip.mojo)")
    var clip = load_hoi_clip(String(argv()[1]))
    var ctx = DeviceContext()
    var host = Host(ctx, clip)
    var fails = 0
    fails += window[8](ctx, host, clip, 0.6, JOY_NU, 1, 2e-3)
    fails += window[24](ctx, host, clip, 0.2, 5, 2, 5e-3)
    fails += window[8](ctx, host, clip, 0.6, JOY_NU, 3, 2e-3, goal=True)
    fails += kept_states(ctx, clip)
    fails += moved_starts(ctx, host, clip)
    fails += tally(ctx, host, clip)
    fails += every_start(ctx, clip)
    if fails > 0:
        raise Error(String(fails) + " failures")
    print("ok")
