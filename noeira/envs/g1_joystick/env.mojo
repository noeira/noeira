"""`G1JoystickEnv`: the G1 and its joystick, on the device, forwards and back.

A `DiffBatchedEnv` whose worlds hold more than a physical state. What else goes
from a step to the next, and so carries a gradient back:

    the history   the policy sees ten frames, each made by an earlier step
    the action    the last one: in the history, in the action-rate term, and in
                  half of the episodes what the motors get, a step late
    the path      where the pelvis was: the velocity over the last stride is
                  what the reward reads once the walk is steady

so a world's cotangent is the engine's (`win.back.g_q`, `g_v`) and `g_hist`,
`g_prev`, `g_path`. The command, the clock and every random draw are given.

`task.mojo` has the rewards and observations and is held against the original's
code; what is here, the order of things in a step and the way back through it,
is held against finite differences by `tests/envs/test_g1_joystick_env_gpu.mojo`.
"""

from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceContext

from noeira.deep_agents.training.diff_env import (
    DiffBatchedEnv, P, PI, PU, finite,
)
from noeira.envs.robots.unitree_g1_mjlab_xml import UnitreeG1MjlabModel
from noeira.nn.constants import DT, TPB
from noeira.nn.core.tensor import Tensor, TensorImpl
from noeira.physics3d.adjoint.actuation import pd_torques_gpu, pd_vjp_gpu
from noeira.physics3d.adjoint.integrate import qpos_to_tangent
from noeira.physics3d.adjoint.window import EulerWindow
from noeira.physics3d.constraints.lane_dr import (
    LANE_DR_FRICTION, LANE_DR_IPOS_X, LANE_DR_STRIDE,
)
from noeira.physics3d.kinematics.tree_fk import FK_REC, fk_table

from .chance import (
    DICE_STEP, Dice, draw_command, draw_hold, draw_push, draw_push_wait,
    draw_start,
)
from .task import *

comptime F = Scalar[DT]
comptime _HIST: Int = JOY_HIST * JOY_PROPRIO
comptime _LAST: Int = _HIST - JOY_PROPRIO  # the newest frame
# the rest of a world's scratch, after the reward's
comptime _W_Q: Int = JOY_WORK  # a cotangent by qpos, then the same by dof
comptime _W_D: Int = _W_Q + JOY_NQ
comptime _W_PREV: Int = _W_D + JOY_NV
comptime _W_LAG: Int = _W_PREV + JOY_NU
comptime _W_TERMS: Int = _W_LAG + 2
comptime _WORK: Int = _W_TERMS + JOY_TERMS


@fieldwise_init
struct JoystickOptions(Copyable, Movable):
    var chance: Bool
    """Pushes, sensor noise, and a robot and a start that are drawn."""
    var arms: Float64
    """The part of the four late arm terms that is on (`joy_weight`)."""
    var seed: Int

    def __init__(out self):
        self.chance = True
        self.arms = 0
        self.seed = 0


# ── kernels: one world a thread ─────────────────────────────────────────────


@always_inline
def _world() -> Int:
    return Int(block_dim.x * block_idx.x + thread_idx.x)


def _enter_k[N: Int](
    tab: P, q: P, action: P, task: P, prev: P, q0: P, prevs: P, target: P,
):
    """Before the physics: the servos' setpoints, from the state as it is."""
    var w = _world()
    if w >= N:
        return
    var late = task[unsafe_offset=w * JOY_TASK + T_DELAY] > 0
    for j in range(JOY_NU):
        var i = w * JOY_NU + j
        var qj = q[unsafe_offset=w * JOY_NQ + 7 + j]
        var old = prev[unsafe_offset=i]
        q0[unsafe_offset=i] = qj
        prevs[unsafe_offset=i] = old
        target[unsafe_offset=i] = setpoint(
            tab, j, qj, task[unsafe_offset=w * JOY_TASK + T_KP + j],
            old if late else action[unsafe_offset=i],
        )


def _finish_k[N: Int](
    tab: P, q_: P, v_: P, action: P, task_: P, hist: P, path: P, prev: P,
    work_: P, q1: P, v1: P, tasks: P, how: Int32, tick: PU, key: UInt64,
):
    """After it, in the order of `task.mojo`."""
    var w = _world()
    if w >= N:
        return
    var q = q_.unsafe_offset(w * JOY_NQ)
    var v = v_.unsafe_offset(w * JOY_NV)
    var a = action.unsafe_offset(w * JOY_NU)
    var task = task_.unsafe_offset(w * JOY_TASK)
    var h = hist.unsafe_offset(w * _HIST)
    var work = work_.unsafe_offset(w * _WORK)
    var chance = how & 1 != 0
    var held = how & 2 != 0
    var ok = True
    for i in range(JOY_NQ):
        ok = ok and finite(q[unsafe_offset=i])
    for i in range(JOY_NV):
        ok = ok and finite(v[unsafe_offset=i])
    for j in range(JOY_NU):
        prev[unsafe_offset=w * JOY_NU + j] = a[unsafe_offset=j]

    var dice = Dice[DT](key, tick[unsafe_offset=0], w)
    var frame = h.unsafe_offset(_LAST)
    for i in range(_LAST):
        h[unsafe_offset=i] = h[unsafe_offset=i + JOY_PROPRIO]
    proprio(tab, q, v, task, a, frame)
    # the scratch is free here: a push, a command and its gait
    var push = work
    var cmd = work.unsafe_offset(3)
    var mult = work.unsafe_offset(6)
    for i in range(3):
        push[unsafe_offset=i] = 0
        cmd[unsafe_offset=i] = task[unsafe_offset=T_CMD + i]
        mult[unsafe_offset=i] = task[unsafe_offset=T_MULT + i]
    if chance:
        for i in range(2 * JOY_NU + 6):
            frame[unsafe_offset=i] += dice.around(proprio_noise[DT](i))
        task[unsafe_offset=T_NEXT_PUSH] -= 1
        if task[unsafe_offset=T_NEXT_PUSH] <= 0:
            draw_push(dice, push)
            task[unsafe_offset=T_NEXT_PUSH] = draw_push_wait(dice)
    if not held:
        task[unsafe_offset=T_NEXT_CMD] -= 1
        if task[unsafe_offset=T_NEXT_CMD] <= 0:
            draw_command(dice, cmd, mult)
            task[unsafe_offset=T_NEXT_CMD] = draw_hold(dice)
    if ok:
        advance(q, v, push, cmd, mult, task, path.unsafe_offset(w * 2 * JOY_PATH))

    for i in range(JOY_NQ):
        q1[unsafe_offset=w * JOY_NQ + i] = q[unsafe_offset=i]
    for i in range(JOY_NV):
        v1[unsafe_offset=w * JOY_NV + i] = v[unsafe_offset=i]
    for i in range(JOY_TASK):
        tasks[unsafe_offset=w * JOY_TASK + i] = task[unsafe_offset=i]


def _reward_k[N: Int](
    tab: P, tree: P, q1: P, v1: P, action: P, prevs: P, tasks: P, work_: P,
    reward_: P, after: P, dead: P,
):
    var w = _world()
    if w >= N:
        return
    var q = q1.unsafe_offset(w * JOY_NQ)
    var v = v1.unsafe_offset(w * JOY_NV)
    var a = action.unsafe_offset(w * JOY_NU)
    var task = tasks.unsafe_offset(w * JOY_TASK)
    var work = work_.unsafe_offset(w * _WORK)
    var obs = after.unsafe_offset(w * JOY_CRITIC)
    var ok = True
    for i in range(JOY_NQ):
        ok = ok and finite(q[unsafe_offset=i])
    for i in range(JOY_NV):
        ok = ok and finite(v[unsafe_offset=i])
    var r = F(0)
    if ok:
        r = reward[DT, False](
            tab, tree, q, v, a, prevs.unsafe_offset(w * JOY_NU), task,
            work.unsafe_offset(_W_TERMS), work, work, work, work, work, work,
        )
        ok = finite(r)
    if ok:
        critic_obs(tab, q, v, task, a, obs)
    else:
        for i in range(JOY_CRITIC):
            obs[unsafe_offset=i] = 0
    reward_[unsafe_offset=w] = r if ok else F(0)
    dead[unsafe_offset=w] = F(0) if ok and not has_ended(tab, q, v) else F(1)


def _observe_k[N: Int](task: P, hist: P, obs: P):
    var w = _world()
    if w >= N:
        return
    comptime OBS = _HIST + JOY_GOAL
    var o = obs.unsafe_offset(w * OBS)
    for i in range(_HIST):
        o[unsafe_offset=i] = hist[unsafe_offset=w * _HIST + i]
    goal(task.unsafe_offset(w * JOY_TASK), o.unsafe_offset(_HIST))


def _observe_critic_k[N: Int](
    tab: P, q: P, v: P, task: P, prev: P, state: P
):
    var w = _world()
    if w >= N:
        return
    critic_obs(
        tab, q.unsafe_offset(w * JOY_NQ), v.unsafe_offset(w * JOY_NV),
        task.unsafe_offset(w * JOY_TASK), prev.unsafe_offset(w * JOY_NU),
        state.unsafe_offset(w * JOY_CRITIC),
    )


def _restart_k[N: Int](
    ended: P, tab: P, q_: P, v_: P, warm: P, task_: P, hist: P, path: P,
    prev: P, fixed: P, how: Int32, draw: PU, key: UInt64, base: Int64,
):
    var w = _world()
    if w >= N or ended[unsafe_offset=w] == 0:
        return
    var q = q_.unsafe_offset(w * JOY_NQ)
    var v = v_.unsafe_offset(w * JOY_NV)
    var task = task_.unsafe_offset(w * JOY_TASK)
    var h = hist.unsafe_offset(w * _HIST)
    var chance = how & 1 != 0
    var dice = Dice[DT](key, draw[unsafe_offset=0] + UInt64(base), w)
    draw_start(dice, tab, chance, q, v, task, path.unsafe_offset(w * 2 * JOY_PATH))
    if how & 2 != 0:
        for i in range(3):
            task[unsafe_offset=T_CMD + i] = fixed[unsafe_offset=w * 3 + i]
            task[unsafe_offset=T_MULT + i] = 1
    for i in range(JOY_NV):
        warm[unsafe_offset=w * JOY_NV + i] = 0
    for j in range(JOY_NU):
        prev[unsafe_offset=w * JOY_NU + j] = 0
    proprio(tab, q, v, task, prev.unsafe_offset(w * JOY_NU), h)
    if chance:
        for i in range(2 * JOY_NU + 6):
            h[unsafe_offset=i] += dice.around(proprio_noise[DT](i))
    for i in range(JOY_PROPRIO, _HIST):
        h[unsafe_offset=i] = h[unsafe_offset=i - JOY_PROPRIO]


def _lane_k[N: Int](task_: P, lane: P):
    """Each world's own friction under the feet and centre of mass, where the
    engine reads them."""
    var w = _world()
    if w >= N:
        return
    var task = task_.unsafe_offset(w * JOY_TASK)
    comptime NB = JOY_NB + 1
    for side in range(2):
        lane[
            unsafe_offset=(w * NB + foot_body(side)) * LANE_DR_STRIDE
            + LANE_DR_FRICTION
        ] = task[unsafe_offset=T_FRICTION]
    for i in range(3):
        lane[
            unsafe_offset=(w * NB + TORSO_BODY) * LANE_DR_STRIDE
            + LANE_DR_IPOS_X + i
        ] = task[unsafe_offset=T_COM + i]


def _scale_k[N: Int, STEPS: Int](
    by: P, g_q: P, g_v: P, g_hist: P, g_prev: P, g_path: P
):
    var w = _world()
    if w >= N:
        return
    var k = by[unsafe_offset=w]

    @always_inline
    def scale(p: P, n: Int) {imm k}:
        for i in range(n):
            # not a product: a cotangent that is not a number is cleared too
            p[unsafe_offset=i] = k * p[unsafe_offset=i] if k != 0 else F(0)

    scale(g_q.unsafe_offset(w * JOY_NV), JOY_NV)
    scale(g_v.unsafe_offset(w * JOY_NV), JOY_NV)
    scale(g_hist.unsafe_offset(w * _HIST), _HIST)
    scale(g_prev.unsafe_offset(w * JOY_NU), JOY_NU)
    scale(g_path.unsafe_offset(w * 2 * STEPS), 2 * STEPS)


@always_inline
def _clear(work: P):
    for i in range(_W_Q, _W_TERMS):
        work[unsafe_offset=i] = 0


@always_inline
def _add_by_dof(joints: P, q: P, work: P, g_q: P):
    """A cotangent by qpos, into the engine's."""
    var d = work.unsafe_offset(_W_D)
    qpos_to_tangent(JOY_NU + 1, joints, q, work.unsafe_offset(_W_Q), d)
    for i in range(JOY_NV):
        g_q[unsafe_offset=i] += d[unsafe_offset=i]


@always_inline
def _add_lag[STEPS: Int](t: Int, task: P, work: P, g_path: P):
    """The cotangent of the position that the stride's velocity is measured
    from. Place i of the path is the state that step i ends in; what came before
    the window does not depend on it."""
    var i = t - Int(task[unsafe_offset=T_LAG])
    if i >= 0:
        g_path[unsafe_offset=2 * i] += work[unsafe_offset=_W_LAG]
        g_path[unsafe_offset=2 * i + 1] += work[unsafe_offset=_W_LAG + 1]


def _after_vjp_k[N: Int, STEPS: Int](
    t: Int32, joints: P, q1: P, v1: P, tasks: P, g_obs: P, work_: P,
    g_q: P, g_v: P, g_prev: P, g_path: P,
):
    var w = _world()
    if w >= N:
        return
    var q = q1.unsafe_offset(w * JOY_NQ)
    var task = tasks.unsafe_offset(w * JOY_TASK)
    var work = work_.unsafe_offset(w * _WORK)
    _clear(work)
    critic_obs_vjp(
        q, v1.unsafe_offset(w * JOY_NV), task,
        g_obs.unsafe_offset(w * JOY_CRITIC), work.unsafe_offset(_W_Q),
        g_v.unsafe_offset(w * JOY_NV), g_prev.unsafe_offset(w * JOY_NU),
        work.unsafe_offset(_W_LAG),
    )
    _add_by_dof(joints, q, work, g_q.unsafe_offset(w * JOY_NV))
    _add_lag[STEPS](Int(t), task, work, g_path.unsafe_offset(w * 2 * STEPS))


def _before_vjp_k[N: Int](g_obs: P, g_hist: P):
    """The policy's observation is the history, and a goal that is given."""
    var w = _world()
    if w >= N:
        return
    comptime OBS = _HIST + JOY_GOAL
    for i in range(_HIST):
        g_hist[unsafe_offset=w * _HIST + i] += g_obs[unsafe_offset=w * OBS + i]


def _reward_vjp_k[N: Int, STEPS: Int](
    t: Int32, tab: P, tree: P, joints: P, q1: P, v1: P, action: P, prevs: P,
    tasks: P, work_: P, g_q: P, g_v: P, g_hist: P, g_prev: P, g_path: P,
    g_action: P, g_target: P,
):
    """From after the step to the end of its physics: the reward, the push, and
    the frame that the step added to the history."""
    var w = _world()
    if w >= N:
        return
    var q = q1.unsafe_offset(w * JOY_NQ)
    var v = v1.unsafe_offset(w * JOY_NV)
    var task = tasks.unsafe_offset(w * JOY_TASK)
    var work = work_.unsafe_offset(w * _WORK)
    var gv = g_v.unsafe_offset(w * JOY_NV)
    var ga = g_action.unsafe_offset(w * JOY_NU)
    var gp = g_prev.unsafe_offset(w * JOY_NU)
    var gh = g_hist.unsafe_offset(w * _HIST)
    var path = g_path.unsafe_offset(w * 2 * STEPS)
    var gq = work.unsafe_offset(_W_Q)
    var before = work.unsafe_offset(_W_PREV)  # of the action before this one
    _clear(work)
    for j in range(JOY_NU):
        # after the step, this action is "the last one"
        ga[unsafe_offset=j] = gp[unsafe_offset=j]
        g_target[unsafe_offset=w * JOY_NU + j] = 0
    _ = reward[DT, True](
        tab, tree, q, v, action.unsafe_offset(w * JOY_NU),
        prevs.unsafe_offset(w * JOY_NU), task, work.unsafe_offset(_W_TERMS),
        work, gq, gv, ga, before, work.unsafe_offset(_W_LAG),
    )
    for j in range(JOY_NU):
        gp[unsafe_offset=j] = before[unsafe_offset=j]
    _add_lag[STEPS](Int(t), task, work, path)
    # later strides that began here
    gq[unsafe_offset=0] += path[unsafe_offset=2 * Int(t)]
    gq[unsafe_offset=1] += path[unsafe_offset=2 * Int(t) + 1]
    # the push turns with the whole of the pelvis: so far, the engine's part too
    push_vjp(q, task, gq, gv)
    # the newest frame was read before the push
    proprio_vjp(q, gh.unsafe_offset(_LAST), gq, gv, ga)
    for i in range(_HIST - 1, JOY_PROPRIO - 1, -1):
        gh[unsafe_offset=i] = gh[unsafe_offset=i - JOY_PROPRIO]
    for i in range(JOY_PROPRIO):
        gh[unsafe_offset=i] = 0
    _add_by_dof(joints, q, work, g_q.unsafe_offset(w * JOY_NV))


def _enter_vjp_k[N: Int, STEPS: Int](
    tab: P, q0: P, action: P, prevs: P, tasks: P, g_target: P, g_q: P, g_v: P,
    g_hist: P, g_prev: P, g_path: P, g_action: P, bad: P,
):
    """From the setpoints to the state, the action and the one before."""
    var w = _world()
    if w >= N:
        return
    var task = tasks.unsafe_offset(w * JOY_TASK)
    var gq = g_q.unsafe_offset(w * JOY_NV)
    var gv = g_v.unsafe_offset(w * JOY_NV)
    var ga = g_action.unsafe_offset(w * JOY_NU)
    var gp = g_prev.unsafe_offset(w * JOY_NU)
    var gh = g_hist.unsafe_offset(w * _HIST)
    var path = g_path.unsafe_offset(w * 2 * STEPS)
    var late = task[unsafe_offset=T_DELAY] > 0
    var fine = bad[unsafe_offset=w] == 0
    for j in range(JOY_NU):
        var i = w * JOY_NU + j
        var back = setpoint_vjp(
            tab, j, q0[unsafe_offset=i], task[unsafe_offset=T_KP + j],
            prevs[unsafe_offset=i] if late else action[unsafe_offset=i],
            g_target[unsafe_offset=i],
        )
        gq[unsafe_offset=6 + j] += back[0]
        if late:
            gp[unsafe_offset=j] += back[1]
        else:
            ga[unsafe_offset=j] += back[1]
        fine = fine and finite(ga[unsafe_offset=j])
        fine = fine and finite(gp[unsafe_offset=j])
    for i in range(JOY_NV):
        fine = fine and finite(gq[unsafe_offset=i])
        fine = fine and finite(gv[unsafe_offset=i])
    for i in range(_HIST):
        fine = fine and finite(gh[unsafe_offset=i])
    if fine:
        return
    bad[unsafe_offset=w] = 1
    for j in range(JOY_NU):
        ga[unsafe_offset=j] = 0
        gp[unsafe_offset=j] = 0
    for i in range(JOY_NV):
        gq[unsafe_offset=i] = 0
        gv[unsafe_offset=i] = 0
    for i in range(_HIST):
        gh[unsafe_offset=i] = 0
    for i in range(2 * STEPS):
        path[unsafe_offset=i] = 0


# ── a state, to go on from later ────────────────────────────────────────────
# Not the history nor the path: they are in the states of the steps before.
comptime _S_Q: Int = 0
comptime _S_V: Int = _S_Q + JOY_NQ
comptime _S_WARM: Int = _S_V + JOY_NV
comptime _S_TASK: Int = _S_WARM + JOY_NV
comptime _S_FRAME: Int = _S_TASK + JOY_TASK  # the history's newest
comptime _STATE: Int = _S_FRAME + JOY_PROPRIO
comptime _FRAME_PREV: Int = 2 * JOY_NU + 6  # in a frame, the last action


def _save_k[N: Int](q: P, v: P, warm: P, task: P, hist: P, state: P):
    var w = _world()
    if w >= N:
        return
    var s = state.unsafe_offset(w * _STATE)
    for i in range(JOY_NQ):
        s[unsafe_offset=_S_Q + i] = q[unsafe_offset=w * JOY_NQ + i]
    for i in range(JOY_NV):
        s[unsafe_offset=_S_V + i] = v[unsafe_offset=w * JOY_NV + i]
        s[unsafe_offset=_S_WARM + i] = warm[unsafe_offset=w * JOY_NV + i]
    for i in range(JOY_TASK):
        s[unsafe_offset=_S_TASK + i] = task[unsafe_offset=w * JOY_TASK + i]
    for i in range(JOY_PROPRIO):
        s[unsafe_offset=_S_FRAME + i] = hist[
            unsafe_offset=w * _HIST + _LAST + i
        ]


def _load_k[N: Int, RING: Int, WORLDS: Int](
    states: P, pick: PI, q: P, v: P, warm: P, task_: P, hist: P, path: P,
    prev: P,
):
    var w = _world()
    if w >= N:
        return
    var place = Int(pick[unsafe_offset=w])
    var row = place // WORLDS
    var world = place % WORLDS

    @always_inline
    def back(k: Int) {imm} -> P:
        """The state of k steps before."""
        return states.unsafe_offset(
            ((row - k + RING) % RING * WORLDS + world) * _STATE
        )

    var s = back(0)
    for i in range(JOY_NQ):
        q[unsafe_offset=w * JOY_NQ + i] = s[unsafe_offset=_S_Q + i]
    for i in range(JOY_NV):
        v[unsafe_offset=w * JOY_NV + i] = s[unsafe_offset=_S_V + i]
        warm[unsafe_offset=w * JOY_NV + i] = s[unsafe_offset=_S_WARM + i]
    var task = task_.unsafe_offset(w * JOY_TASK)
    for i in range(JOY_TASK):
        task[unsafe_offset=i] = s[unsafe_offset=_S_TASK + i]
    for j in range(JOY_NU):
        prev[unsafe_offset=w * JOY_NU + j] = s[
            unsafe_offset=_S_FRAME + _FRAME_PREV + j
        ]
    # an episode begins with its first frame ten times
    var steps = Int(task[unsafe_offset=T_COUNT])
    for f in range(JOY_HIST):
        var then = back(min(JOY_HIST - 1 - f, steps)).unsafe_offset(_S_FRAME)
        for i in range(JOY_PROPRIO):
            hist[unsafe_offset=w * _HIST + f * JOY_PROPRIO + i] = then[
                unsafe_offset=i
            ]
    var head = Int(task[unsafe_offset=T_HEAD])
    for k in range(steps + 1):
        var then = back(k)
        var i = w * JOY_PATH + (head - k + JOY_PATH) % JOY_PATH
        path[unsafe_offset=2 * i] = then[unsafe_offset=_S_Q]
        path[unsafe_offset=2 * i + 1] = then[unsafe_offset=_S_Q + 1]


# ── left and right ──────────────────────────────────────────────────────────


def _mirror_weight_k[N: Int](task: P, weight: P):
    var w = _world()
    if w < N:
        weight[unsafe_offset=w] = F(1) if is_steady(
            task.unsafe_offset(w * JOY_TASK)
        ) else F(0)


def _mirror_obs_k[ROWS: Int](tab: P, obs: P, image: P):
    var r = _world()
    if r >= ROWS:
        return
    comptime OBS = _HIST + JOY_GOAL
    var x = obs.unsafe_offset(r * OBS)
    var y = image.unsafe_offset(r * OBS)
    for f in range(JOY_HIST):
        mirror_proprio(
            tab, x.unsafe_offset(f * JOY_PROPRIO),
            y.unsafe_offset(f * JOY_PROPRIO),
        )
    mirror_goal(x.unsafe_offset(_HIST), y.unsafe_offset(_HIST))


def _mirror_action_k[ROWS: Int](tab: P, action: P, image: P):
    var r = _world()
    if r < ROWS:
        mirror_joints(
            tab, action.unsafe_offset(r * JOY_NU),
            image.unsafe_offset(r * JOY_NU),
        )


def _tick_k(tick: PU, by: UInt64):
    tick[unsafe_offset=0] += by


def _on_device(ctx: DeviceContext[], var x: List[F]) raises -> Tensor:
    var t = Tensor.alloc_gpu(ctx, len(x))
    t.data = x^
    t.upload_resident(ctx)
    return t^


struct G1JoystickEnv[N: Int, STEPS: Int](DiffBatchedEnv):
    comptime SUB: Int = 4  # of 5 ms
    comptime OBS_DIM: Int = _HIST + JOY_GOAL
    comptime CRITIC_DIM: Int = JOY_CRITIC
    comptime PRIVILEGED: Bool = True
    comptime STATE_DIM: Int = _STATE
    comptime STATE_BACK: Int = JOY_PATH - 1
    comptime MIRRORS: Bool = True
    comptime ACT_DIM: Int = JOY_NU
    comptime N_ENVS: Int = Self.N
    comptime HORIZON: Int = Self.STEPS
    comptime MAX_STEPS: Int = 1000
    comptime GRID: Int = (Self.N + TPB - 1) // TPB

    var ctx: DeviceContext[]
    var win: EulerWindow[
        UnitreeG1MjlabModel, Self.N, Self.STEPS * Self.SUB, LANE_DR=True
    ]
    var chance: Bool
    var has_fixed: Bool
    var key: UInt64
    var tick: TensorImpl[DType.uint64]
    var tab: Tensor
    var scale: List[Float64]
    var tree: Tensor
    var fixed: Tensor  # [N, 3] commands, where they are given
    # a world's
    var task: Tensor
    var hist: Tensor
    var path: Tensor
    var prev: Tensor
    var work: Tensor
    var g_hist: Tensor
    var g_prev: Tensor
    var g_path: Tensor  # [N, STEPS, 2]
    var g_target: Tensor
    # a step's, [STEPS, N, ...]
    var q0: Tensor  # the joints before it
    var prevs: Tensor
    var target: Tensor
    var q1: Tensor
    var v1: Tensor
    var tasks: Tensor

    def __init__(
        out self, ctx: DeviceContext[], options: JoystickOptions = JoystickOptions()
    ) raises:
        """`restart` the worlds before the first step."""
        comptime ALL = Self.N * Self.STEPS
        self.ctx = ctx
        self.win = type_of(self.win)(ctx)
        self.chance = options.chance
        self.has_fixed = False
        self.key = UInt64(options.seed) * 0x9E3779B97F4A7C15 + 0x4A4F59
        self.tick = TensorImpl[DType.uint64].alloc_gpu(ctx, 1)
        self.tick.dev.value().enqueue_fill(0)
        var tab = joy_table[DT](self.win.mf, options.arms)
        var scale = List[Float64]()
        for j in range(JOY_NU):
            scale.append(Float64(tab[TAB_SCALE + j]))
        self.scale = scale^
        self.tab = _on_device(ctx, tab^)
        var tree = fk_table[DT](
            JOY_NB, JOY_NU + 1, self.win.mf.bodies.data, self.win.mf.joints.data
        )
        self.tree = _on_device(ctx, tree^)
        self.fixed = Tensor.alloc_gpu(ctx, Self.N * 3)
        self.fixed.dev.value().enqueue_fill(0)
        self.task = Tensor.alloc_gpu(ctx, Self.N * JOY_TASK)
        self.hist = Tensor.alloc_gpu(ctx, Self.N * _HIST)
        self.path = Tensor.alloc_gpu(ctx, Self.N * 2 * JOY_PATH)
        self.prev = Tensor.alloc_gpu(ctx, Self.N * JOY_NU)
        self.work = Tensor.alloc_gpu(ctx, Self.N * _WORK)
        self.g_hist = Tensor.alloc_gpu(ctx, Self.N * _HIST)
        self.g_prev = Tensor.alloc_gpu(ctx, Self.N * JOY_NU)
        self.g_path = Tensor.alloc_gpu(ctx, ALL * 2)
        self.g_target = Tensor.alloc_gpu(ctx, Self.N * JOY_NU)
        self.q0 = Tensor.alloc_gpu(ctx, ALL * JOY_NU)
        self.prevs = Tensor.alloc_gpu(ctx, ALL * JOY_NU)
        self.target = Tensor.alloc_gpu(ctx, ALL * JOY_NU)
        self.q1 = Tensor.alloc_gpu(ctx, ALL * JOY_NQ)
        self.v1 = Tensor.alloc_gpu(ctx, ALL * JOY_NV)
        self.tasks = Tensor.alloc_gpu(ctx, ALL * JOY_TASK)
        ctx.synchronize()

    def hold_commands(mut self, commands: List[F]) raises:
        """World w is given `commands[3 w ..]` (m/s, m/s, rad/s) for whole
        episodes, from its next restart, with the table's gait."""
        if len(commands) != 3 * Self.N:
            raise Error("hold_commands: three numbers a world")
        self.fixed.data = commands.copy()
        self.fixed.upload_resident(self.ctx)
        self.has_fixed = True

    @staticmethod
    def _p(mut t: Tensor, o: Int = 0) -> P:
        return rebind[P](t.dev.value().unsafe_ptr()).unsafe_offset(o)

    def _how(self) -> Int32:
        return Int32((1 if self.chance else 0) + (2 if self.has_fixed else 0))

    def _lanes(mut self, task: P) raises:
        self.ctx.enqueue_function[_lane_k[Self.N]](
            task, Self._p(self.win.d.lane_dr), grid_dim=Self.GRID,
            block_dim=TPB,
        )

    def observe(mut self, obs: P) raises:
        self.ctx.enqueue_function[_observe_k[Self.N]](
            Self._p(self.task), Self._p(self.hist), obs,
            grid_dim=Self.GRID, block_dim=TPB,
        )

    def observe_critic(mut self, obs: P) raises:
        self.ctx.enqueue_function[_observe_critic_k[Self.N]](
            Self._p(self.tab), Self._p(self.win.d.qpos),
            Self._p(self.win.d.qvel), Self._p(self.task), Self._p(self.prev),
            obs, grid_dim=Self.GRID, block_dim=TPB,
        )

    def step(
        mut self, t: Int, action: P, reward: P, after: P, dead: P
    ) raises:
        var c = self.ctx
        var r = t * Self.N
        c.enqueue_function[_enter_k[Self.N]](
            Self._p(self.tab), Self._p(self.win.d.qpos), action,
            Self._p(self.task), Self._p(self.prev),
            Self._p(self.q0, r * JOY_NU), Self._p(self.prevs, r * JOY_NU),
            Self._p(self.target, r * JOY_NU), grid_dim=Self.GRID, block_dim=TPB,
        )
        for k in range(Self.SUB):
            pd_torques_gpu[DT, Self.N, JOY_NQ, JOY_NV, JOY_NU](
                Self._p(self.tab, TAB_KP), Self._p(self.target, r * JOY_NU),
                Self._p(self.win.d.qpos), Self._p(self.win.d.qvel),
                Self._p(self.win.d.qfrc), c,
            )
            self.win.forward(t * Self.SUB + k)
        c.enqueue_function[_finish_k[Self.N]](
            Self._p(self.tab), Self._p(self.win.d.qpos),
            Self._p(self.win.d.qvel), action, Self._p(self.task),
            Self._p(self.hist), Self._p(self.path), Self._p(self.prev),
            Self._p(self.work), Self._p(self.q1, r * JOY_NQ),
            Self._p(self.v1, r * JOY_NV), Self._p(self.tasks, r * JOY_TASK),
            self._how(), rebind[PU](self.tick.dev.value().unsafe_ptr()),
            self.key, grid_dim=Self.GRID, block_dim=TPB,
        )
        c.enqueue_function[_reward_k[Self.N]](
            Self._p(self.tab), Self._p(self.tree),
            Self._p(self.q1, r * JOY_NQ), Self._p(self.v1, r * JOY_NV), action,
            Self._p(self.prevs, r * JOY_NU), Self._p(self.tasks, r * JOY_TASK),
            Self._p(self.work), reward, after, dead,
            grid_dim=Self.GRID, block_dim=TPB,
        )
        c.enqueue_function[_tick_k](
            rebind[PU](self.tick.dev.value().unsafe_ptr()), UInt64(DICE_STEP),
            grid_dim=1, block_dim=1,
        )

    def restart(mut self, ended: P, draw: PU, key: UInt64, base: Int) raises:
        self.ctx.enqueue_function[_restart_k[Self.N]](
            ended, Self._p(self.tab), Self._p(self.win.d.qpos),
            Self._p(self.win.d.qvel), Self._p(self.win.d.qacc_warmstart),
            Self._p(self.task), Self._p(self.hist), Self._p(self.path),
            Self._p(self.prev), Self._p(self.fixed), self._how(), draw, key,
            Int64(base), grid_dim=Self.GRID, block_dim=TPB,
        )
        self._lanes(Self._p(self.task))

    def action_scale(self, j: Int) -> Float64:
        return self.scale[j]

    def save_state(mut self, state: P) raises:
        self.ctx.enqueue_function[_save_k[Self.N]](
            Self._p(self.win.d.qpos), Self._p(self.win.d.qvel),
            Self._p(self.win.d.qacc_warmstart), Self._p(self.task),
            Self._p(self.hist), state, grid_dim=Self.GRID, block_dim=TPB,
        )

    def load_state[
        RING: Int, WORLDS: Int
    ](mut self, states: P, pick: PI) raises:
        self.ctx.enqueue_function[_load_k[Self.N, RING, WORLDS]](
            states, pick, Self._p(self.win.d.qpos), Self._p(self.win.d.qvel),
            Self._p(self.win.d.qacc_warmstart), Self._p(self.task),
            Self._p(self.hist), Self._p(self.path), Self._p(self.prev),
            grid_dim=Self.GRID, block_dim=TPB,
        )
        self._lanes(Self._p(self.task))

    def mirror_weight(mut self, weight: P) raises:
        self.ctx.enqueue_function[_mirror_weight_k[Self.N]](
            Self._p(self.task), weight, grid_dim=Self.GRID, block_dim=TPB
        )

    def mirror_obs[ROWS: Int](mut self, obs: P, image: P) raises:
        self.ctx.enqueue_function[_mirror_obs_k[ROWS]](
            Self._p(self.tab), obs, image,
            grid_dim=(ROWS + TPB - 1) // TPB, block_dim=TPB,
        )

    def mirror_action[ROWS: Int](mut self, action: P, image: P) raises:
        self.ctx.enqueue_function[_mirror_action_k[ROWS]](
            Self._p(self.tab), action, image,
            grid_dim=(ROWS + TPB - 1) // TPB, block_dim=TPB,
        )

    def begin_vjp(mut self) raises:
        self.win.begin_vjp()

    def end_vjp(mut self) raises:
        self.win.end_vjp()
        self._lanes(Self._p(self.task))

    def scale_vjp(mut self, by: P) raises:
        self.ctx.enqueue_function[_scale_k[Self.N, Self.STEPS]](
            by, Self._p(self.win.back.g_q), Self._p(self.win.back.g_v),
            Self._p(self.g_hist), Self._p(self.g_prev), Self._p(self.g_path),
            grid_dim=Self.GRID, block_dim=TPB,
        )

    def after_vjp(mut self, t: Int, g_after: P) raises:
        var r = t * Self.N
        self.ctx.enqueue_function[_after_vjp_k[Self.N, Self.STEPS]](
            Int32(t), Self._p(self.win.mf.joints), Self._p(self.q1, r * JOY_NQ),
            Self._p(self.v1, r * JOY_NV), Self._p(self.tasks, r * JOY_TASK),
            g_after, Self._p(self.work), Self._p(self.win.back.g_q),
            Self._p(self.win.back.g_v), Self._p(self.g_prev),
            Self._p(self.g_path), grid_dim=Self.GRID, block_dim=TPB,
        )

    def step_vjp(
        mut self, t: Int, action: P, g_action: P, bad: P, residual: P
    ) raises:
        var c = self.ctx
        var r = t * Self.N
        c.enqueue_function[_reward_vjp_k[Self.N, Self.STEPS]](
            Int32(t), Self._p(self.tab), Self._p(self.tree),
            Self._p(self.win.mf.joints), Self._p(self.q1, r * JOY_NQ),
            Self._p(self.v1, r * JOY_NV), action,
            Self._p(self.prevs, r * JOY_NU), Self._p(self.tasks, r * JOY_TASK),
            Self._p(self.work), Self._p(self.win.back.g_q),
            Self._p(self.win.back.g_v), Self._p(self.g_hist),
            Self._p(self.g_prev), Self._p(self.g_path), g_action,
            Self._p(self.g_target), grid_dim=Self.GRID, block_dim=TPB,
        )
        # the robot that this step was made with: the world may have changed it
        # since, in a new episode
        self._lanes(Self._p(self.tasks, r * JOY_TASK))
        for k in range(Self.SUB - 1, -1, -1):
            var s = t * Self.SUB + k
            self.win.backward(s, bad, residual)
            pd_vjp_gpu[DT, Self.N, JOY_NQ, JOY_NV, JOY_NU](
                Self._p(self.tab, TAB_KP), Self._p(self.target, r * JOY_NU),
                Self._p(self.win.tape.qpos, s * Self.N * JOY_NQ),
                Self._p(self.win.tape.qvel, s * Self.N * JOY_NV),
                Self._p(self.win.back.g_tau), Self._p(self.g_target),
                Self._p(self.win.back.g_q), Self._p(self.win.back.g_v), c,
            )
        c.enqueue_function[_enter_vjp_k[Self.N, Self.STEPS]](
            Self._p(self.tab), Self._p(self.q0, r * JOY_NU), action,
            Self._p(self.prevs, r * JOY_NU), Self._p(self.tasks, r * JOY_TASK),
            Self._p(self.g_target), Self._p(self.win.back.g_q),
            Self._p(self.win.back.g_v), Self._p(self.g_hist),
            Self._p(self.g_prev), Self._p(self.g_path), g_action, bad,
            grid_dim=Self.GRID, block_dim=TPB,
        )

    def observe_vjp(mut self, t: Int, g_obs: P) raises:
        """Into the history's cotangent, which at this point of the way back is
        that of the frames the policy read before step `t`."""
        self.ctx.enqueue_function[_before_vjp_k[Self.N]](
            g_obs, Self._p(self.g_hist), grid_dim=Self.GRID, block_dim=TPB
        )
