"""`G1HoiEnv`: the G1 and a box along a clip, on the device, forwards and back.

A `DiffBatchedEnv`. What goes from a step to the next beside the physical state,
and so carries a gradient back:

    the history   the policy sees ten frames, each made by an earlier step
    the action    the last one AS APPLIED (a setpoint stops at the motor's
                  range): in the history and in the action-rate term

so a world's cotangent is the engine's (`win.back.g_q`, `g_v`, the box's dofs
among them) and `g_hist`, `g_prev`. What else a world holds is given, and has
no derivative (`info`): the clip's frame, the steps since the start, the forces
of the last step on the box, what touched, the steps without the hold.

The policy is also told where the box is NOW (`hoi_actor`) and what the clip
does next (`hoi_goal`), which read the state: `observe_vjp` goes back to it,
through the state that the step began with.

A REFUSED STEP. A step that ends in a state that is not a number, or in a speed
past `MAX_SPEED`, is not taken: the world keeps the position it had, at rest,
and the episode has failed (`dead`). Nothing goes back through it: its reward
and its `after` have no derivative here. (The original's go to the state before
the step, which the same step has just left.) Ours alone: a step that ends
farther than `MAX_REACH` is refused too. A joint at 1e5 rad/s has left the
device with a robot 1e7 m away and at rest, which the original's rule takes,
and whose reward is -4e15.

AN EPISODE'S TALLY. Each world keeps, since its last `restart`, whether it has
failed, whether it has reached the clip's last frame, and how far the box has
been from its place and its orientation (`HOI_SCORES`): `verdict` reads them as
the original's evaluation does. `move_starts` makes an episode start a little
off the clip, as that evaluation has it; training starts on the clip.

`task.mojo` has the rewards and observations and is held against the original's
code; what is here, the order of things in a step and the way back through it,
is held against finite differences by `tests/envs/test_g1_hoi_env_gpu.mojo`.
"""

from std.math import abs, cos, exp, sin, sqrt

from max.gpu import WARP_SIZE, block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext

from noeira.deep_agents.training.diff_env import (
    DiffBatchedEnv, P, PI, PU, finite,
)
from noeira.envs.g1_joystick.chance import Dice
from noeira.envs.g1_joystick.task import (
    JOY_HIST, JOY_NB, JOY_NU, JOY_PROPRIO, TAB_KP, TAB_SCALE, TAB_SOFT_HI,
    TAB_SOFT_LO, proprio_noise,
)
from noeira.envs.robots.unitree_g1_mjlab_hoi_xml import (
    G1H_BOX_BODY, UnitreeG1MjlabHoiModel,
)
from noeira.nn.constants import DT, TPB
from noeira.nn.core.tensor import Tensor
from noeira.physics3d.adjoint.actuation import pd_torques_gpu, pd_vjp_gpu
from noeira.physics3d.adjoint.integrate import qpos_to_tangent
from noeira.physics3d.adjoint.window import EulerWindow
from noeira.physics3d.dynamics.warp_chol import wsum
from noeira.physics3d.gpu.constants import (
    CONTACT_IDX_BODY_A, CONTACT_IDX_BODY_B, CONTACT_IDX_FORCE_N, CONTACT_SIZE,
    META_IDX_NUM_CONTACTS, METADATA_SIZE,
)

from .clip import HoiClip
from .task import *

comptime F = Scalar[DT]
comptime _HIST: Int = HOI_HIST * JOY_PROPRIO
comptime _LAST: Int = _HIST - JOY_PROPRIO  # the newest frame
comptime _FRAME_PREV: Int = 2 * JOY_NU + 6  # in a frame, the action as applied
comptime _OBS: Int = _HIST + HOI_ACTOR + HOI_GOAL
comptime _NJOINT: Int = JOY_NU + 2  # the pelvis's, the hinges, the box's
comptime _Q0: Int = 7  # the hinges, in qpos and among the dofs
comptime _V0: Int = 6

# What a world holds that is given.
comptime I_FRAME: Int = 0  # of the clip, that the state is held against
comptime I_EP: Int = 1  # steps since the episode began
comptime I_KEPT: Int = 2  # 0: the last step was refused
comptime I_MISS: Int = 3  # steps in a row without the hold (`hoi_miss`)
comptime I_TOUCH: Int = 4  # (2) in the last step: the robot the box, the box the floor
comptime I_FORCE: Int = 6  # (11) of each pair on the box in the last step, N
comptime HOI_INFO: Int = I_FORCE + HOI_PAIRS

# An episode's tally, a world: to its first failure or to the clip's last frame.
comptime S_FAILED: Int = 0  # 1: it failed (`dead`)
comptime S_CLOSED: Int = 1  # 1: it reached the clip's last frame
comptime S_OFF: Int = 2  # the box's largest distance from its place, m
comptime S_TURN: Int = 3  # and its largest angle from its orientation, rad
comptime S_STEPS: Int = 4  # steps that did not fail
comptime HOI_SCORES: Int = 5

# the rest of a world's scratch, after the task's
comptime _W_Q: Int = HOI_WORK  # a cotangent by qpos, then the same by dof
comptime _W_D: Int = _W_Q + HOI_NQ
comptime _W_BEFORE: Int = _W_D + HOI_NV  # of the action applied before this one
comptime _W_APPLIED: Int = _W_BEFORE + JOY_NU  # this step's, as applied
comptime _W_TERMS: Int = _W_APPLIED + JOY_NU
comptime _WORK: Int = _W_TERMS + HOI_TERMS


# ── kernels: one world a thread ─────────────────────────────────────────────


@always_inline
def _world() -> Int:
    return Int(block_dim.x * block_idx.x + thread_idx.x)


def _enter_k[N: Int](
    tab: P, frames: P, action: P, info: P, prev: P, pre: P, prevs: P, target: P
):
    """Before the physics: the servos' setpoints, about the clip's next frame."""
    var w = _world()
    if w >= N:
        return
    for i in range(HOI_INFO):
        pre[unsafe_offset=w * HOI_INFO + i] = info[
            unsafe_offset=w * HOI_INFO + i
        ]
    var f = Int(info[unsafe_offset=w * HOI_INFO + I_FRAME])
    for j in range(JOY_NU):
        var i = w * JOY_NU + j
        prevs[unsafe_offset=i] = prev[unsafe_offset=i]
        target[unsafe_offset=i] = hoi_ctrl(
            tab, j, hoi_base(tab, frames, f, j), action[unsafe_offset=i]
        )


def _finish_k[N: Int, MAXC: Int](
    tab: P, tree: P, frames: P, q_: P, v_: P, warm_: P, contacts: P, meta: P,
    action: P, info_: P, hist: P, prev: P, work_: P, q0: P, q1: P, v1: P,
    infos: P,
):
    """After it: is the step taken, what touched the box, the frame, the action
    as applied, the history, the hold."""
    var w = _world()
    if w >= N:
        return
    var q = q_.unsafe_offset(w * HOI_NQ)
    var v = v_.unsafe_offset(w * HOI_NV)
    var warm = warm_.unsafe_offset(w * HOI_NV)
    var info = info_.unsafe_offset(w * HOI_INFO)
    var work = work_.unsafe_offset(w * _WORK)
    var applied = prev.unsafe_offset(w * JOY_NU)
    var f = Int(info[unsafe_offset=I_FRAME])

    var kept = True
    for i in range(HOI_NQ):
        kept = kept and finite(q[unsafe_offset=i]) and (
            abs(q[unsafe_offset=i]) <= F(MAX_REACH)
        )
    for i in range(HOI_NV):
        kept = kept and finite(v[unsafe_offset=i]) and (
            abs(v[unsafe_offset=i]) <= F(MAX_SPEED)
        )
    for i in range(I_TOUCH, HOI_INFO):
        info[unsafe_offset=i] = 0
    if kept:
        # ⚠ The count is the collision's own: past the budget there are no
        # records.
        var n = min(
            Int(meta[unsafe_offset=w * METADATA_SIZE + META_IDX_NUM_CONTACTS]),
            MAXC,
        )
        for c in range(n):
            var rec = contacts.unsafe_offset((w * MAXC + c) * CONTACT_SIZE)
            var a = Int(rec[unsafe_offset=CONTACT_IDX_BODY_A])
            var b = Int(rec[unsafe_offset=CONTACT_IDX_BODY_B])
            if a != G1H_BOX_BODY and b != G1H_BOX_BODY:
                continue
            var other = a + b - G1H_BOX_BODY
            if other < 1:  # the world, which a record writes as -1: the floor
                info[unsafe_offset=I_TOUCH + 1] = 1
                continue
            info[unsafe_offset=I_TOUCH] = 1
            var force = rec[unsafe_offset=CONTACT_IDX_FORCE_N]
            if not finite(force):
                continue
            # A pair is told by its body: the torso and the head are one, and
            # the head's is counted with the torso's. Neither is told to anyone
            # (`H_FORCE`).
            for p in range(HOI_PAIRS):
                if Int(tab[unsafe_offset=H_CAPS + p * CAP_REC]) + 1 == other:
                    info[unsafe_offset=I_FORCE + p] += force
                    break
        for i in range(HOI_NV):
            if not finite(warm[unsafe_offset=i]):
                warm[unsafe_offset=i] = 0
    else:
        for i in range(HOI_NQ):
            q[unsafe_offset=i] = q0[unsafe_offset=w * HOI_NQ + i]
        for i in range(HOI_NV):
            v[unsafe_offset=i] = 0
            warm[unsafe_offset=i] = 0
    var f2 = hoi_next(tab, f)
    info[unsafe_offset=I_FRAME] = F(f2)
    info[unsafe_offset=I_EP] += 1
    info[unsafe_offset=I_KEPT] = F(1) if kept else F(0)

    hoi_derive(tab, tree, q, v, work)
    for j in range(JOY_NU):
        applied[unsafe_offset=j] = hoi_applied(
            tab, j, hoi_base(tab, frames, f, j),
            action[unsafe_offset=w * JOY_NU + j],
        )
    var h = hist.unsafe_offset(w * _HIST)
    for i in range(_LAST):
        h[unsafe_offset=i] = h[unsafe_offset=i + JOY_PROPRIO]
    hoi_proprio(tab, q, v, work, applied, h.unsafe_offset(_LAST))
    info[unsafe_offset=I_MISS] = hoi_miss(
        tab, frames.unsafe_offset(f2 * F_REC), work, info[unsafe_offset=I_MISS]
    )

    for i in range(HOI_NQ):
        q1[unsafe_offset=w * HOI_NQ + i] = q[unsafe_offset=i]
    for i in range(HOI_NV):
        v1[unsafe_offset=w * HOI_NV + i] = v[unsafe_offset=i]
    for i in range(HOI_INFO):
        infos[unsafe_offset=w * HOI_INFO + i] = info[unsafe_offset=i]


def _reward_k[N: Int](
    tab: P, tree: P, frames: P, q1: P, v1: P, prev: P, prevs: P, infos: P,
    work_: P, reward_: P, after: P, dead: P, over: P, score: P,
):
    var w = _world()
    if w >= N:
        return
    var q = q1.unsafe_offset(w * HOI_NQ)
    var v = v1.unsafe_offset(w * HOI_NV)
    var info = infos.unsafe_offset(w * HOI_INFO)
    var work = work_.unsafe_offset(w * _WORK)
    var obs = after.unsafe_offset(w * HOI_CRITIC)
    var applied = prev.unsafe_offset(w * JOY_NU)
    var f2 = Int(info[unsafe_offset=I_FRAME])
    var here = frames.unsafe_offset(f2 * F_REC)
    hoi_derive(tab, tree, q, v, work)
    var r = hoi_reward[DT, False](
        tab, here, q, applied, prevs.unsafe_offset(w * JOY_NU),
        work.unsafe_offset(_W_TERMS), work, work, work, work,
    )
    hoi_critic(
        tab, frames, f2, q, v, work, applied, info.unsafe_offset(I_FORCE),
        info.unsafe_offset(I_TOUCH), info[unsafe_offset=I_MISS], obs,
    )
    var ok = finite(r)
    for i in range(HOI_CRITIC):
        ok = ok and finite(obs[unsafe_offset=i])
    if not ok:
        r = 0
        for i in range(HOI_CRITIC):
            obs[unsafe_offset=i] = 0
    reward_[unsafe_offset=w] = r
    var failed = (
        not ok or info[unsafe_offset=I_KEPT] == 0 or hoi_ended(here, q, work)
    )
    var closes = hoi_over(tab, f2)
    dead[unsafe_offset=w] = F(1) if failed else F(0)
    over[unsafe_offset=w] = F(1) if closes else F(0)

    var s = score.unsafe_offset(w * HOI_SCORES)
    if s[unsafe_offset=S_FAILED] != 0 or s[unsafe_offset=S_CLOSED] != 0:
        return
    if failed:
        s[unsafe_offset=S_FAILED] = 1
        return
    var e = hoi_errors(here, q)
    s[unsafe_offset=S_OFF] = max(s[unsafe_offset=S_OFF], e[0])
    s[unsafe_offset=S_TURN] = max(s[unsafe_offset=S_TURN], e[1])
    s[unsafe_offset=S_STEPS] += 1
    if closes:
        s[unsafe_offset=S_CLOSED] = 1


def _observe_k[N: Int](
    tab: P, tree: P, frames: P, q: P, v: P, info_: P, hist: P, work_: P, obs: P
):
    var w = _world()
    if w >= N:
        return
    var info = info_.unsafe_offset(w * HOI_INFO)
    var work = work_.unsafe_offset(w * _WORK)
    var o = obs.unsafe_offset(w * _OBS)
    hoi_derive(
        tab, tree, q.unsafe_offset(w * HOI_NQ), v.unsafe_offset(w * HOI_NV), work
    )
    for i in range(_HIST):
        o[unsafe_offset=i] = hist[unsafe_offset=w * _HIST + i]
    hoi_actor(
        tab, q.unsafe_offset(w * HOI_NQ), v.unsafe_offset(w * HOI_NV), work,
        info.unsafe_offset(I_FORCE), o.unsafe_offset(_HIST),
    )
    hoi_goal(
        tab, frames, Int(info[unsafe_offset=I_FRAME]), work,
        o.unsafe_offset(_HIST + HOI_ACTOR),
    )


def _observe_critic_k[N: Int](
    tab: P, tree: P, frames: P, q_: P, v_: P, info_: P, prev: P, work_: P,
    state: P,
):
    var w = _world()
    if w >= N:
        return
    var q = q_.unsafe_offset(w * HOI_NQ)
    var v = v_.unsafe_offset(w * HOI_NV)
    var info = info_.unsafe_offset(w * HOI_INFO)
    var work = work_.unsafe_offset(w * _WORK)
    hoi_derive(tab, tree, q, v, work)
    hoi_critic(
        tab, frames, Int(info[unsafe_offset=I_FRAME]), q, v, work,
        prev.unsafe_offset(w * JOY_NU), info.unsafe_offset(I_FORCE),
        info.unsafe_offset(I_TOUCH), info[unsafe_offset=I_MISS],
        state.unsafe_offset(w * HOI_CRITIC),
    )


@always_inline
def _perturb(tab: P, mut dice: Dice[DT], q: P, v: P):
    """The original's `perturb` (`tasks/hoi/starts.py`), every draw uniform: the
    pelvis 2 cm along x and y; turned 0.03, 0.03 and 0.05 rad about the world's
    x, y and z; each joint 0.03 rad, inside its soft range; the pelvis's
    velocity 0.1 m/s (0.05 upwards) and 0.1 rad/s."""
    q[unsafe_offset=0] += dice.around(F(0.02))
    q[unsafe_offset=1] += dice.around(F(0.02))
    var rx = dice.around(F(0.03))
    var ry = dice.around(F(0.03))
    var rz = dice.around(F(0.05))
    var ang = sqrt(rx * rx + ry * ry + rz * rz)
    var k = sin(ang / 2) / (ang + F(1e-9))
    var w1 = cos(ang / 2)
    var x1 = rx * k
    var y1 = ry * k
    var z1 = rz * k
    var w2 = q[unsafe_offset=3]
    var x2 = q[unsafe_offset=4]
    var y2 = q[unsafe_offset=5]
    var z2 = q[unsafe_offset=6]
    q[unsafe_offset=3] = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    q[unsafe_offset=4] = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    q[unsafe_offset=5] = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    q[unsafe_offset=6] = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    for j in range(JOY_NU):
        q[unsafe_offset=_Q0 + j] = min(
            max(
                q[unsafe_offset=_Q0 + j] + dice.around(F(0.03)),
                tab[unsafe_offset=TAB_SOFT_LO + j],
            ),
            tab[unsafe_offset=TAB_SOFT_HI + j],
        )
    for i in range(6):
        v[unsafe_offset=i] += dice.around(F(0.05) if i == 2 else F(0.1))


@always_inline
def start_by(chance: P, n: Int, u: F) -> Int:
    """The frame that the draw `u` of [0, 1) starts an episode at: the first
    whose `chance`, the share of the starts at it or before, is above `u`. A
    frame that no episode starts at has the share of the one before it, and is
    never the first above anything."""
    var lo = 0
    var hi = n - 1
    while lo < hi:
        var mid = (lo + hi) // 2
        if chance[unsafe_offset=mid] > u:
            hi = mid
        else:
            lo = mid + 1
    # `u` at or above the last share, by a rounding of the sum: the last frame
    # that has any
    while lo > 0 and chance[unsafe_offset=lo] <= chance[unsafe_offset=lo - 1]:
        lo -= 1
    return lo


def _worth_k[ROWS: Int](
    infos: P, worth: P, sums: P, bin: Int32,
):
    """A block a stretch of the clip: the sum of what the window's steps that
    ended in it were worth, and how many they were."""
    var b = Int(block_idx.x)
    var total = F(0)
    var count = F(0)
    for r in range(Int(thread_idx.x), ROWS, WARP_SIZE):
        if Int(infos[unsafe_offset=r * HOI_INFO + I_FRAME]) // Int(bin) == b:
            total += worth[unsafe_offset=r]
            count += 1
    total = wsum(total)
    count = wsum(count)
    if thread_idx.x == 0:
        sums[unsafe_offset=2 * b] = total
        sums[unsafe_offset=2 * b + 1] = count


def _chance_k(
    sums: P, level: P, past: P, held: P, chance: P, bins: Int32,
    n_frames: Int32, bin: Int32, scale: F, rate: F, past_rate: F, sharp: F,
    even: F, low: F, old: F,
):
    """One thread. A stretch's `level`, what a step in it has been worth
    lately, moves towards the window's; the stretches that are worth less get
    more of the restarts; `chance` is the share of the restarts at each frame
    or before it. `held`: how many frames of each stretch an episode may start
    at, then for each frame of the clip whether it is one."""
    if block_dim.x * block_idx.x + thread_idx.x != 0:
        return
    var nb = Int(bins)
    var least = F(1e30)
    var used = F(0)
    for b in range(nb):
        var n = sums[unsafe_offset=2 * b + 1]
        if n > 0:
            level[unsafe_offset=b] = (1 - rate) * level[unsafe_offset=b] + (
                rate * scale * sums[unsafe_offset=2 * b] / n
            )
        if held[unsafe_offset=b] > 0:
            least = min(least, level[unsafe_offset=b])
            used += 1
    # the softmax of minus `sharp` times the level, over the stretches that
    # have a start: kept in `sums`
    var whole = F(0)
    for b in range(nb):
        var e = F(0)
        if held[unsafe_offset=b] > 0:
            e = exp(-sharp * (level[unsafe_offset=b] - least))
        sums[unsafe_offset=2 * b] = e
        whole += e
    var all_past = F(0)
    for b in range(nb):
        sums[unsafe_offset=2 * b] /= whole
        past[unsafe_offset=b] = (1 - past_rate) * past[unsafe_offset=b] + (
            past_rate * sums[unsafe_offset=2 * b]
        )
        all_past += past[unsafe_offset=b]
    var up = F(0)
    for f in range(Int(n_frames)):
        var b = f // Int(bin)
        if held[unsafe_offset=nb + f] != 0:
            up += (
                even / used + low * sums[unsafe_offset=2 * b]
                + old * past[unsafe_offset=b] / all_past
            ) / held[unsafe_offset=b]
        chance[unsafe_offset=f] = up


def _restart_k[N: Int](
    ended: P, tab: P, tree: P, frames: P, starts: P, q_: P, v_: P, warm: P,
    info_: P, hist: P, prev: P, work_: P, score: P, draw: PU, key: UInt64,
    base: Int64, moved: Int32, chance: P, n_frames: Int32,
):
    """At one of the clip's start frames, as the clip has it: each as likely as
    another, or with `n_frames` not 0 by `chance` (`_chance_k`). `moved`: every
    world but the first is moved a little from it, and the newest frame of its
    history has the sensors' noise (the original's evaluation)."""
    var w = _world()
    if w >= N or ended[unsafe_offset=w] == 0:
        return
    var q = q_.unsafe_offset(w * HOI_NQ)
    var v = v_.unsafe_offset(w * HOI_NV)
    var info = info_.unsafe_offset(w * HOI_INFO)
    var work = work_.unsafe_offset(w * _WORK)
    var h = hist.unsafe_offset(w * _HIST)
    var dice = Dice[DT](key, draw[unsafe_offset=0] + UInt64(base), w)
    var f: Int
    if n_frames == 0:
        f = Int(
            starts[
                unsafe_offset=1
                + Int(dice.whole(0, Int(starts[unsafe_offset=0])))
            ]
        )
    else:
        f = start_by(chance, Int(n_frames), dice.unit())
    var rec = frames.unsafe_offset(f * F_REC)
    for i in range(HOI_NQ):
        q[unsafe_offset=i] = rec[unsafe_offset=F_QPOS + i]
    for i in range(HOI_NV):
        v[unsafe_offset=i] = rec[unsafe_offset=F_QVEL + i]
        warm[unsafe_offset=w * HOI_NV + i] = 0
    var shaken = moved != 0 and w > 0
    if shaken:
        _perturb(tab, dice, q, v)
    for i in range(HOI_SCORES):
        score[unsafe_offset=w * HOI_SCORES + i] = 0
    for i in range(HOI_INFO):
        info[unsafe_offset=i] = 0
    info[unsafe_offset=I_FRAME] = F(f)
    info[unsafe_offset=I_KEPT] = 1
    for j in range(JOY_NU):
        prev[unsafe_offset=w * JOY_NU + j] = 0
    hoi_derive(tab, tree, q, v, work)
    hoi_proprio(tab, q, v, work, prev.unsafe_offset(w * JOY_NU), h)
    for i in range(JOY_PROPRIO, _HIST):
        h[unsafe_offset=i] = h[unsafe_offset=i - JOY_PROPRIO]
    if shaken:
        for i in range(JOY_PROPRIO):
            h[unsafe_offset=_LAST + i] += dice.around(proprio_noise[DT](i))


def _copy_k[N: Int](src: P, dst: P):
    var w = _world()
    if w < N:
        dst[unsafe_offset=w] = src[unsafe_offset=w]


# ── the way back ────────────────────────────────────────────────────────────


def _scale_k[N: Int](by: P, g_q: P, g_v: P, g_hist: P, g_prev: P):
    var w = _world()
    if w >= N:
        return
    var k = by[unsafe_offset=w]

    @always_inline
    def scale(p: P, n: Int) {imm k}:
        for i in range(n):
            # not a product: a cotangent that is not a number is cleared too
            p[unsafe_offset=i] = k * p[unsafe_offset=i] if k != 0 else F(0)

    scale(g_q.unsafe_offset(w * HOI_NV), HOI_NV)
    scale(g_v.unsafe_offset(w * HOI_NV), HOI_NV)
    scale(g_hist.unsafe_offset(w * _HIST), _HIST)
    scale(g_prev.unsafe_offset(w * JOY_NU), JOY_NU)


@always_inline
def _clear(work: P):
    for i in range(_W_Q, _W_TERMS):
        work[unsafe_offset=i] = 0
    hoi_clear(work)


@always_inline
def _pull(tab: P, tree: P, joints: P, q: P, v: P, work: P, g_q: P, g_v: P):
    """What the task's `_vjp`s left in the scratch, into the engine's."""
    hoi_pull(tab, tree, q, v, work, work.unsafe_offset(_W_Q), g_v)
    var d = work.unsafe_offset(_W_D)
    qpos_to_tangent(_NJOINT, joints, q, work.unsafe_offset(_W_Q), d)
    for i in range(HOI_NV):
        g_q[unsafe_offset=i] += d[unsafe_offset=i]


def _after_vjp_k[N: Int](
    tab: P, tree: P, frames: P, joints: P, q1: P, v1: P, infos: P, g_obs: P,
    work_: P, g_q: P, g_v: P, g_prev: P,
):
    var w = _world()
    if w >= N:
        return
    var info = infos.unsafe_offset(w * HOI_INFO)
    if info[unsafe_offset=I_KEPT] == 0:
        return
    var q = q1.unsafe_offset(w * HOI_NQ)
    var v = v1.unsafe_offset(w * HOI_NV)
    var work = work_.unsafe_offset(w * _WORK)
    var gv = g_v.unsafe_offset(w * HOI_NV)
    hoi_derive(tab, tree, q, v, work)
    _clear(work)
    hoi_critic_vjp(
        tab, frames, Int(info[unsafe_offset=I_FRAME]), q, v, work,
        g_obs.unsafe_offset(w * HOI_CRITIC), work.unsafe_offset(_W_Q), gv,
        g_prev.unsafe_offset(w * JOY_NU),
    )
    _pull(tab, tree, joints, q, v, work, g_q.unsafe_offset(w * HOI_NV), gv)


def _before_vjp_k[N: Int](
    tab: P, tree: P, frames: P, joints: P, q0: P, v0: P, pre: P, g_obs: P,
    work_: P, g_q: P, g_v: P, g_hist: P,
):
    """The policy's observation: the history, and the box and the clip's next
    frames as the state before the step has them."""
    var w = _world()
    if w >= N:
        return
    var q = q0.unsafe_offset(w * HOI_NQ)
    var v = v0.unsafe_offset(w * HOI_NV)
    var work = work_.unsafe_offset(w * _WORK)
    var g = g_obs.unsafe_offset(w * _OBS)
    var gv = g_v.unsafe_offset(w * HOI_NV)
    for i in range(_HIST):
        g_hist[unsafe_offset=w * _HIST + i] += g[unsafe_offset=i]
    hoi_derive(tab, tree, q, v, work)
    _clear(work)
    hoi_actor_vjp(tab, q, v, work, g.unsafe_offset(_HIST), gv)
    hoi_goal_vjp(
        tab, frames, Int(pre[unsafe_offset=w * HOI_INFO + I_FRAME]), work,
        g.unsafe_offset(_HIST + HOI_ACTOR),
    )
    _pull(tab, tree, joints, q, v, work, g_q.unsafe_offset(w * HOI_NV), gv)


def _reward_vjp_k[N: Int](
    tab: P, tree: P, frames: P, joints: P, q1: P, v1: P, action: P, prevs: P,
    pre: P, infos: P, work_: P, g_q: P, g_v: P, g_hist: P, g_prev: P,
    g_applied: P, g_target: P,
):
    """From after the step to the end of its physics: the reward, and the frame
    that the step added to the history."""
    var w = _world()
    if w >= N:
        return
    var q = q1.unsafe_offset(w * HOI_NQ)
    var v = v1.unsafe_offset(w * HOI_NV)
    var info = infos.unsafe_offset(w * HOI_INFO)
    var work = work_.unsafe_offset(w * _WORK)
    var gq = g_q.unsafe_offset(w * HOI_NV)
    var gv = g_v.unsafe_offset(w * HOI_NV)
    var ga = g_applied.unsafe_offset(w * JOY_NU)
    var gp = g_prev.unsafe_offset(w * JOY_NU)
    var gh = g_hist.unsafe_offset(w * _HIST)
    var before = work.unsafe_offset(_W_BEFORE)
    var applied = work.unsafe_offset(_W_APPLIED)
    for j in range(JOY_NU):
        g_target[unsafe_offset=w * JOY_NU + j] = 0
    if info[unsafe_offset=I_KEPT] == 0:
        # a refused step: the state after it is not the physics's
        for i in range(HOI_NV):
            gq[unsafe_offset=i] = 0
            gv[unsafe_offset=i] = 0
        for i in range(_HIST):
            gh[unsafe_offset=i] = 0
        for j in range(JOY_NU):
            ga[unsafe_offset=j] = 0
            gp[unsafe_offset=j] = 0
        return
    hoi_derive(tab, tree, q, v, work)
    _clear(work)
    var f = Int(pre[unsafe_offset=w * HOI_INFO + I_FRAME])
    for j in range(JOY_NU):
        # after the step, this action as applied is "the last one"
        ga[unsafe_offset=j] = gp[unsafe_offset=j]
        applied[unsafe_offset=j] = hoi_applied(
            tab, j, hoi_base(tab, frames, f, j),
            action[unsafe_offset=w * JOY_NU + j],
        )
    _ = hoi_reward[DT, True](
        tab, frames.unsafe_offset(Int(info[unsafe_offset=I_FRAME]) * F_REC), q,
        applied, prevs.unsafe_offset(w * JOY_NU), work.unsafe_offset(_W_TERMS),
        work, work.unsafe_offset(_W_Q), ga, before,
    )
    for j in range(JOY_NU):
        gp[unsafe_offset=j] = before[unsafe_offset=j]
    hoi_proprio_vjp(
        work, gh.unsafe_offset(_LAST), work.unsafe_offset(_W_Q), gv, ga
    )
    for i in range(_HIST - 1, JOY_PROPRIO - 1, -1):
        gh[unsafe_offset=i] = gh[unsafe_offset=i - JOY_PROPRIO]
    for i in range(JOY_PROPRIO):
        gh[unsafe_offset=i] = 0
    _pull(tab, tree, joints, q, v, work, gq, gv)


def _enter_vjp_k[N: Int](
    tab: P, frames: P, action: P, pre: P, g_target: P, g_applied: P, g_q: P,
    g_v: P, g_hist: P, g_prev: P, g_action: P, bad: P,
):
    """From the setpoints, and from the action as applied, to the action."""
    var w = _world()
    if w >= N:
        return
    var gq = g_q.unsafe_offset(w * HOI_NV)
    var gv = g_v.unsafe_offset(w * HOI_NV)
    var ga = g_action.unsafe_offset(w * JOY_NU)
    var gp = g_prev.unsafe_offset(w * JOY_NU)
    var gh = g_hist.unsafe_offset(w * _HIST)
    var f = Int(pre[unsafe_offset=w * HOI_INFO + I_FRAME])
    var fine = bad[unsafe_offset=w] == 0
    for j in range(JOY_NU):
        var i = w * JOY_NU + j
        ga[unsafe_offset=j] = hoi_ctrl_vjp(
            tab, j, hoi_base(tab, frames, f, j), action[unsafe_offset=i],
            g_target[unsafe_offset=i], g_applied[unsafe_offset=i],
        )
        fine = fine and finite(ga[unsafe_offset=j])
        fine = fine and finite(gp[unsafe_offset=j])
    for i in range(HOI_NV):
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
    for i in range(HOI_NV):
        gq[unsafe_offset=i] = 0
        gv[unsafe_offset=i] = 0
    for i in range(_HIST):
        gh[unsafe_offset=i] = 0


# ── a state, to go on from later ────────────────────────────────────────────
# Not the history: it is in the states of the steps before.
comptime _S_Q: Int = 0
comptime _S_V: Int = _S_Q + HOI_NQ
comptime _S_WARM: Int = _S_V + HOI_NV
comptime _S_INFO: Int = _S_WARM + HOI_NV
comptime _S_FRAME: Int = _S_INFO + HOI_INFO  # the history's newest
comptime _STATE: Int = _S_FRAME + JOY_PROPRIO


def _save_k[N: Int](q: P, v: P, warm: P, info: P, hist: P, state: P):
    var w = _world()
    if w >= N:
        return
    var s = state.unsafe_offset(w * _STATE)
    for i in range(HOI_NQ):
        s[unsafe_offset=_S_Q + i] = q[unsafe_offset=w * HOI_NQ + i]
    for i in range(HOI_NV):
        s[unsafe_offset=_S_V + i] = v[unsafe_offset=w * HOI_NV + i]
        s[unsafe_offset=_S_WARM + i] = warm[unsafe_offset=w * HOI_NV + i]
    for i in range(HOI_INFO):
        s[unsafe_offset=_S_INFO + i] = info[unsafe_offset=w * HOI_INFO + i]
    for i in range(JOY_PROPRIO):
        s[unsafe_offset=_S_FRAME + i] = hist[
            unsafe_offset=w * _HIST + _LAST + i
        ]


def _load_k[N: Int, RING: Int, WORLDS: Int](
    states: P, pick: PI, q: P, v: P, warm: P, info_: P, hist: P, prev: P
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
    for i in range(HOI_NQ):
        q[unsafe_offset=w * HOI_NQ + i] = s[unsafe_offset=_S_Q + i]
    for i in range(HOI_NV):
        v[unsafe_offset=w * HOI_NV + i] = s[unsafe_offset=_S_V + i]
        warm[unsafe_offset=w * HOI_NV + i] = s[unsafe_offset=_S_WARM + i]
    var info = info_.unsafe_offset(w * HOI_INFO)
    for i in range(HOI_INFO):
        info[unsafe_offset=i] = s[unsafe_offset=_S_INFO + i]
    for j in range(JOY_NU):
        prev[unsafe_offset=w * JOY_NU + j] = s[
            unsafe_offset=_S_FRAME + _FRAME_PREV + j
        ]
    # an episode begins with its first frame ten times
    var steps = Int(info[unsafe_offset=I_EP])
    for f in range(HOI_HIST):
        var then = back(min(HOI_HIST - 1 - f, steps)).unsafe_offset(_S_FRAME)
        for i in range(JOY_PROPRIO):
            hist[unsafe_offset=w * _HIST + f * JOY_PROPRIO + i] = then[
                unsafe_offset=i
            ]


struct HoiVerdict(Copyable, Movable):
    """What became of the worlds' episodes (`G1HoiEnv.verdict`)."""

    var worlds: Int
    var success: Float64
    """The share that reached the clip's last frame with nothing failed and
    the box never farther from its place or its orientation than the bounds."""
    var whole: Float64
    """The share that reached the last frame with nothing failed."""
    var off: Float64
    """The box's largest distance from its place before a failure, m: the
    worlds' mean, and the largest (`off_most`)."""
    var off_most: Float64
    var turn: Float64
    """The same of its angle from its orientation, rad."""
    var turn_most: Float64
    var steps: Float64
    """Steps before a failure or the last frame, the worlds' mean."""

    def __init__(out self):
        self.worlds = 0
        self.success = 0
        self.whole = 0
        self.off = 0
        self.off_most = 0
        self.turn = 0
        self.turn_most = 0
        self.steps = 0


def _on_device(ctx: DeviceContext[], x: List[Float64]) raises -> Tensor:
    var t = Tensor.alloc_gpu(ctx, len(x))
    var data = List[F](capacity=len(x))
    for e in x:
        data.append(F(e))
    t.data = data^
    t.upload_resident(ctx)
    return t^


struct G1HoiEnv[N: Int, STEPS: Int, LIMIT: Int = 1000](DiffBatchedEnv):
    """`LIMIT`: the steps of an episode at most. The clip ends one sooner if it
    is shorter; the original trains with 500 and plays the whole clip to
    judge."""

    comptime SUB: Int = 4  # of 5 ms
    comptime M = UnitreeG1MjlabHoiModel
    comptime OBS_DIM: Int = _OBS
    comptime CRITIC_DIM: Int = HOI_CRITIC
    comptime PRIVILEGED: Bool = True
    comptime STATE_DIM: Int = _STATE
    comptime STATE_BACK: Int = HOI_HIST - 1
    comptime CLOSES: Bool = True
    comptime ACT_DIM: Int = JOY_NU
    comptime N_ENVS: Int = Self.N
    comptime HORIZON: Int = Self.STEPS
    comptime MAX_STEPS: Int = Self.LIMIT
    comptime WEIGHS: Bool = True
    comptime GRID: Int = (Self.N + TPB - 1) // TPB

    var ctx: DeviceContext[]
    var win: EulerWindow[
        Self.M, Self.N, Self.STEPS * Self.SUB, BOXES=True
    ]
    var n_frames: Int
    var scale: List[Float64]
    var tab: Tensor
    var tree: Tensor
    var frames: Tensor  # [the clip's, F_REC]
    var starts: Tensor  # how many, then the frames an episode may start at
    var moved: Bool  # `move_starts`
    # restarts that follow the returns (`weigh_starts`)
    var weighed: Bool
    var bin: Int  # frames in a stretch of the clip
    var bins: Int
    var shares: List[Float64]  # even, to the low, to the past
    var sharp: Float64
    var rate: Float64
    var past_rate: Float64
    var level: Tensor  # [bins]: what a step in the stretch has been worth
    var past: Tensor  # [bins]: where the restarts went, slowly
    var held: Tensor  # [bins] start frames in each, then [frames] whether one
    var sums: Tensor  # [2 bins]
    var chance: Tensor  # [frames]: the share of the restarts at it or before
    var followed: Optional[DeviceBuffer[DT]]  # another env's `chance`
    var score: Tensor  # [N, HOI_SCORES]: each world's episode so far
    # a world's
    var info: Tensor
    var hist: Tensor
    var prev: Tensor  # the last action, as applied
    var work: Tensor
    var g_hist: Tensor
    var g_prev: Tensor
    var g_applied: Tensor
    var g_target: Tensor
    # a step's, [STEPS, N, ...]
    var pre: Tensor  # `info` before it
    var prevs: Tensor
    var target: Tensor
    var q1: Tensor
    var v1: Tensor
    var infos: Tensor  # `info` after it
    var over: Tensor

    def __init__(out self, ctx: DeviceContext[], clip: HoiClip) raises:
        """`restart` the worlds before the first step. An episode starts at a
        frame of the clip where nothing touches the box (`start_at` gives
        others)."""
        comptime ALL = Self.N * Self.STEPS
        self.ctx = ctx
        self.win = type_of(self.win)(ctx)
        var tabs = hoi_tables(self.win.mf, clip)
        self.n_frames = tabs.n
        var scale = List[Float64]()
        for j in range(JOY_NU):
            scale.append(tabs.tab[TAB_SCALE + j])
        self.scale = scale^
        var starts = List[Float64]()
        starts.append(0)
        for f in range(tabs.n):
            if tabs.clear_start(f):
                starts.append(Float64(f))
        starts[0] = Float64(len(starts) - 1)
        if len(starts) < 2:
            raise Error("G1HoiEnv: the clip has no frame to start from")
        # room for any choice of them
        for _ in range(tabs.n + 1 - len(starts)):
            starts.append(0)
        self.tab = _on_device(ctx, tabs.tab)
        self.tree = _on_device(ctx, tabs.tree)
        self.frames = _on_device(ctx, tabs.frames)
        self.starts = _on_device(ctx, starts)
        self.moved = False
        self.weighed = False
        self.bin = 1
        self.bins = tabs.n
        self.shares = [1.0, 0.0, 0.0]
        self.sharp = 0
        self.rate = 0
        self.past_rate = 0
        # sized for stretches of one frame: any length of them fits
        self.level = Tensor.alloc_gpu(ctx, tabs.n)
        self.past = Tensor.alloc_gpu(ctx, tabs.n)
        self.held = Tensor.alloc_gpu(ctx, 2 * tabs.n)
        self.sums = Tensor.alloc_gpu(ctx, 2 * tabs.n)
        self.chance = Tensor.alloc_gpu(ctx, tabs.n)
        self.followed = None
        self.score = Tensor.alloc_gpu(ctx, Self.N * HOI_SCORES)
        self.score.dev.value().enqueue_fill(0)
        self.info = Tensor.alloc_gpu(ctx, Self.N * HOI_INFO)
        self.hist = Tensor.alloc_gpu(ctx, Self.N * _HIST)
        self.prev = Tensor.alloc_gpu(ctx, Self.N * JOY_NU)
        self.work = Tensor.alloc_gpu(ctx, Self.N * _WORK)
        self.g_hist = Tensor.alloc_gpu(ctx, Self.N * _HIST)
        self.g_prev = Tensor.alloc_gpu(ctx, Self.N * JOY_NU)
        self.g_applied = Tensor.alloc_gpu(ctx, Self.N * JOY_NU)
        self.g_target = Tensor.alloc_gpu(ctx, Self.N * JOY_NU)
        self.pre = Tensor.alloc_gpu(ctx, ALL * HOI_INFO)
        self.prevs = Tensor.alloc_gpu(ctx, ALL * JOY_NU)
        self.target = Tensor.alloc_gpu(ctx, ALL * JOY_NU)
        self.q1 = Tensor.alloc_gpu(ctx, ALL * HOI_NQ)
        self.v1 = Tensor.alloc_gpu(ctx, ALL * HOI_NV)
        self.infos = Tensor.alloc_gpu(ctx, ALL * HOI_INFO)
        self.over = Tensor.alloc_gpu(ctx, ALL)
        ctx.synchronize()

    def start_at(mut self, frames: List[Int]) raises:
        """The frames that an episode starts at, from the next `restart`: each
        as likely as another."""
        if len(frames) == 0 or len(frames) > self.n_frames:
            raise Error("start_at: one frame at least, each once at most")
        var starts = List[F](length=self.n_frames + 1, fill=0)
        starts[0] = F(len(frames))
        for i in range(len(frames)):
            if frames[i] < 0 or frames[i] >= self.n_frames:
                raise Error("start_at: the clip has no frame " + String(frames[i]))
            starts[1 + i] = F(frames[i])
        self.starts.data = starts^
        self.starts.upload_resident(self.ctx)
        if self.weighed and not self.followed:
            self._lay_chance()

    def weigh_starts(
        mut self,
        seconds: Float64 = 1.0,
        even: Float64 = 0.5,
        low: Float64 = 0.4,
        old: Float64 = 0.1,
        sharp: Float64 = 25.0,
        rate: Float64 = 0.1,
        past_rate: Float64 = 0.005,
    ) raises:
        """From the next `restart`, episodes begin by the returns (the
        original's `return_resets`, `samplers/reset.py`, with its defaults).
        The clip is cut in stretches of `seconds`. A restart goes to a stretch

        - with a share `even`, each as likely as another;
        - with a share `low`, by the softmax of minus `sharp` times the
          stretch's level, what `weigh` says a step in it has been worth
          lately (it moves by `rate` towards a window's);
        - with a share `old`, by where the `low` share has gone before (it
          moves by `past_rate` an update);

        then to one of the stretch's start frames, each as likely as another.
        Until `weigh` is called the stretches are all at one level. After
        `start_at`, or before: the levels start again at either. Before the
        learner's first update: a captured update restarts as it did when it
        was captured. The levels are not in a checkpoint."""
        if abs(even + low + old - 1) > 1e-9 or even < 0 or low < 0 or old < 0:
            raise Error("weigh_starts: three shares of a whole")
        self.bin = max(1, Int(seconds / JOY_DT + 0.5))
        self.bins = (self.n_frames + self.bin - 1) // self.bin
        self.shares = [even, low, old]
        self.sharp = sharp
        self.rate = rate
        self.past_rate = past_rate
        self.weighed = True
        self.followed = None
        self._lay_chance()

    def _lay_chance(mut self) raises:
        """The stretches at one level: what `weigh` goes on from."""
        var n = Int(self.starts.data[0])
        var held = List[F](length=2 * self.n_frames, fill=0)
        for i in range(n):
            var f = Int(self.starts.data[1 + i])
            held[f // self.bin] += 1
            held[self.bins + f] = 1
        var used = 0
        for b in range(self.bins):
            if held[b] > 0:
                used += 1
        var level = List[F](length=self.n_frames, fill=1)
        var past = List[F](length=self.n_frames, fill=0)
        var chance = List[F](length=self.n_frames, fill=0)
        for b in range(self.bins):
            if held[b] > 0:
                past[b] = F(1.0 / Float64(used))
        var up = 0.0
        for f in range(self.n_frames):
            if held[self.bins + f] != 0:
                up += 1.0 / Float64(used) / Float64(held[f // self.bin])
            chance[f] = F(up)
        self.held.data = held^
        self.level.data = level^
        self.past.data = past^
        self.chance.data = chance^
        self.held.upload_resident(self.ctx)
        self.level.upload_resident(self.ctx)
        self.past.upload_resident(self.ctx)
        self.chance.upload_resident(self.ctx)

    def weigh(mut self, worth: P, scale: Scalar[DT]) raises:
        """`worth` [STEPS, N]: what each step of the window just run was worth,
        `scale` times it a part of the most an episode can be."""
        if not self.weighed or self.followed:
            raise Error(
                "weigh: `weigh_starts` first, on the learner's env (or"
                " cfg.most_return = 0, and the restarts stay even)"
            )
        self.ctx.enqueue_function[_worth_k[Self.N * Self.STEPS]](
            Self._p(self.infos), worth, Self._p(self.sums), Int32(self.bin),
            grid_dim=self.bins, block_dim=WARP_SIZE,
        )
        self.ctx.enqueue_function[_chance_k](
            Self._p(self.sums), Self._p(self.level), Self._p(self.past),
            Self._p(self.held), Self._p(self.chance), Int32(self.bins),
            Int32(self.n_frames), Int32(self.bin), scale, F(self.rate),
            F(self.past_rate), F(self.sharp), F(self.shares[0]),
            F(self.shares[1]), F(self.shares[2]), grid_dim=1, block_dim=1,
        )

    def start_chances(mut self) raises -> DeviceBuffer[DT]:
        """Where this env's restarts are drawn from, for an env of the same
        clip to `follow_starts`: the collector's, beside the learner's."""
        if not self.weighed or self.followed:
            raise Error("start_chances: `weigh_starts` first")
        return self.chance.dev.value()

    def follow_starts(mut self, chances: DeviceBuffer[DT]) raises:
        """This env's episodes begin as those of the env whose `start_chances`
        these are, now and as `weigh` moves them. Of the same clip, with the
        same start frames."""
        if len(chances) != self.n_frames:
            raise Error("follow_starts: the chances of another clip")
        self.weighed = True
        self.followed = chances

    def move_starts(mut self, on: Bool):
        """From the next `restart`: an episode starts a little off its frame of
        the clip (`_perturb`), and its first reading of the sensors has their
        noise. Not world 0, which starts as the clip has it. The original
        evaluates so, and trains without."""
        self.moved = on

    def verdict(
        mut self, off: Float64 = 0.2, turn: Float64 = 0.5235987755982988
    ) raises -> HoiVerdict:
        """Of each world's episode since its last `restart`, as far as it has
        got: `off` (m) and `turn` (rad, 30 degrees) are the original's bounds of
        a success. An episode that has neither failed nor reached the clip's
        last frame is not a success yet. Waits for the device."""
        self.score.download(self.ctx)
        var out = HoiVerdict()
        out.worlds = Self.N
        for w in range(Self.N):
            var o = w * HOI_SCORES
            var failed = self.score.data[o + S_FAILED] != 0
            var closed = self.score.data[o + S_CLOSED] != 0
            var far = Float64(self.score.data[o + S_OFF])
            var angle = Float64(self.score.data[o + S_TURN])
            if closed and not failed:
                out.whole += 1
                if far < off and angle < turn:
                    out.success += 1
            out.off += far
            out.turn += angle
            out.off_most = max(out.off_most, far)
            out.turn_most = max(out.turn_most, angle)
            out.steps += Float64(self.score.data[o + S_STEPS])
        out.success /= Float64(Self.N)
        out.whole /= Float64(Self.N)
        out.off /= Float64(Self.N)
        out.turn /= Float64(Self.N)
        out.steps /= Float64(Self.N)
        return out^

    @staticmethod
    def _p(mut t: Tensor, o: Int = 0) -> P:
        return rebind[P](t.dev.value().unsafe_ptr()).unsafe_offset(o)

    def observe(mut self, obs: P) raises:
        self.ctx.enqueue_function[_observe_k[Self.N]](
            Self._p(self.tab), Self._p(self.tree), Self._p(self.frames),
            Self._p(self.win.d.qpos), Self._p(self.win.d.qvel),
            Self._p(self.info), Self._p(self.hist), Self._p(self.work), obs,
            grid_dim=Self.GRID, block_dim=TPB,
        )

    def observe_critic(mut self, obs: P) raises:
        self.ctx.enqueue_function[_observe_critic_k[Self.N]](
            Self._p(self.tab), Self._p(self.tree), Self._p(self.frames),
            Self._p(self.win.d.qpos), Self._p(self.win.d.qvel),
            Self._p(self.info), Self._p(self.prev), Self._p(self.work), obs,
            grid_dim=Self.GRID, block_dim=TPB,
        )

    def step(
        mut self, t: Int, action: P, reward: P, after: P, dead: P
    ) raises:
        comptime MD = type_of(self.win).MD
        var c = self.ctx
        var r = t * Self.N
        c.enqueue_function[_enter_k[Self.N]](
            Self._p(self.tab), Self._p(self.frames), action,
            Self._p(self.info), Self._p(self.prev),
            Self._p(self.pre, r * HOI_INFO), Self._p(self.prevs, r * JOY_NU),
            Self._p(self.target, r * JOY_NU), grid_dim=Self.GRID, block_dim=TPB,
        )
        for k in range(Self.SUB):
            pd_torques_gpu[DT, Self.N, HOI_NQ, HOI_NV, JOY_NU, _Q0, _V0](
                Self._p(self.tab, TAB_KP), Self._p(self.target, r * JOY_NU),
                Self._p(self.win.d.qpos), Self._p(self.win.d.qvel),
                Self._p(self.win.d.qfrc), c,
            )
            self.win.forward(t * Self.SUB + k)
        c.enqueue_function[_finish_k[Self.N, MD.MAX_CONTACTS]](
            Self._p(self.tab), Self._p(self.tree), Self._p(self.frames),
            Self._p(self.win.d.qpos), Self._p(self.win.d.qvel),
            Self._p(self.win.d.qacc_warmstart), Self._p(self.win.d.contacts),
            Self._p(self.win.d.meta), action, Self._p(self.info),
            Self._p(self.hist), Self._p(self.prev), Self._p(self.work),
            Self._p(self.win.tape.qpos, t * Self.SUB * Self.N * HOI_NQ),
            Self._p(self.q1, r * HOI_NQ), Self._p(self.v1, r * HOI_NV),
            Self._p(self.infos, r * HOI_INFO), grid_dim=Self.GRID,
            block_dim=TPB,
        )
        c.enqueue_function[_reward_k[Self.N]](
            Self._p(self.tab), Self._p(self.tree), Self._p(self.frames),
            Self._p(self.q1, r * HOI_NQ), Self._p(self.v1, r * HOI_NV),
            Self._p(self.prev), Self._p(self.prevs, r * JOY_NU),
            Self._p(self.infos, r * HOI_INFO), Self._p(self.work), reward,
            after, dead, Self._p(self.over, r), Self._p(self.score),
            grid_dim=Self.GRID, block_dim=TPB,
        )

    def closed(mut self, t: Int, over: P) raises:
        """The clip has no frame after the one that step `t` ended at."""
        self.ctx.enqueue_function[_copy_k[Self.N]](
            Self._p(self.over, t * Self.N), over, grid_dim=Self.GRID,
            block_dim=TPB,
        )

    def restart(mut self, ended: P, draw: PU, key: UInt64, base: Int) raises:
        var chance = Self._p(self.chance)
        if self.followed:
            chance = rebind[P](self.followed.value().unsafe_ptr())
        self.ctx.enqueue_function[_restart_k[Self.N]](
            ended, Self._p(self.tab), Self._p(self.tree), Self._p(self.frames),
            Self._p(self.starts), Self._p(self.win.d.qpos),
            Self._p(self.win.d.qvel), Self._p(self.win.d.qacc_warmstart),
            Self._p(self.info), Self._p(self.hist), Self._p(self.prev),
            Self._p(self.work), Self._p(self.score), draw, key, Int64(base),
            Int32(1) if self.moved else Int32(0), chance,
            Int32(self.n_frames if self.weighed else 0), grid_dim=Self.GRID,
            block_dim=TPB,
        )

    def action_scale(self, j: Int) -> Float64:
        return self.scale[j]

    def save_state(mut self, state: P) raises:
        self.ctx.enqueue_function[_save_k[Self.N]](
            Self._p(self.win.d.qpos), Self._p(self.win.d.qvel),
            Self._p(self.win.d.qacc_warmstart), Self._p(self.info),
            Self._p(self.hist), state, grid_dim=Self.GRID, block_dim=TPB,
        )

    def load_state[
        RING: Int, WORLDS: Int
    ](mut self, states: P, pick: PI) raises:
        self.ctx.enqueue_function[_load_k[Self.N, RING, WORLDS]](
            states, pick, Self._p(self.win.d.qpos), Self._p(self.win.d.qvel),
            Self._p(self.win.d.qacc_warmstart), Self._p(self.info),
            Self._p(self.hist), Self._p(self.prev), grid_dim=Self.GRID,
            block_dim=TPB,
        )

    def begin_vjp(mut self) raises:
        self.win.begin_vjp()

    def end_vjp(mut self) raises:
        self.win.end_vjp()

    def scale_vjp(mut self, by: P) raises:
        self.ctx.enqueue_function[_scale_k[Self.N]](
            by, Self._p(self.win.back.g_q), Self._p(self.win.back.g_v),
            Self._p(self.g_hist), Self._p(self.g_prev), grid_dim=Self.GRID,
            block_dim=TPB,
        )

    def after_vjp(mut self, t: Int, g_after: P) raises:
        var r = t * Self.N
        self.ctx.enqueue_function[_after_vjp_k[Self.N]](
            Self._p(self.tab), Self._p(self.tree), Self._p(self.frames),
            Self._p(self.win.mf.joints), Self._p(self.q1, r * HOI_NQ),
            Self._p(self.v1, r * HOI_NV), Self._p(self.infos, r * HOI_INFO),
            g_after, Self._p(self.work), Self._p(self.win.back.g_q),
            Self._p(self.win.back.g_v), Self._p(self.g_prev),
            grid_dim=Self.GRID, block_dim=TPB,
        )

    def step_vjp(
        mut self, t: Int, action: P, g_action: P, bad: P, residual: P
    ) raises:
        var c = self.ctx
        var r = t * Self.N
        c.enqueue_function[_reward_vjp_k[Self.N]](
            Self._p(self.tab), Self._p(self.tree), Self._p(self.frames),
            Self._p(self.win.mf.joints), Self._p(self.q1, r * HOI_NQ),
            Self._p(self.v1, r * HOI_NV), action,
            Self._p(self.prevs, r * JOY_NU), Self._p(self.pre, r * HOI_INFO),
            Self._p(self.infos, r * HOI_INFO), Self._p(self.work),
            Self._p(self.win.back.g_q), Self._p(self.win.back.g_v),
            Self._p(self.g_hist), Self._p(self.g_prev),
            Self._p(self.g_applied), Self._p(self.g_target),
            grid_dim=Self.GRID, block_dim=TPB,
        )
        for k in range(Self.SUB - 1, -1, -1):
            var s = t * Self.SUB + k
            self.win.backward(s, bad, residual)
            pd_vjp_gpu[DT, Self.N, HOI_NQ, HOI_NV, JOY_NU, _Q0, _V0](
                Self._p(self.tab, TAB_KP), Self._p(self.target, r * JOY_NU),
                Self._p(self.win.tape.qpos, s * Self.N * HOI_NQ),
                Self._p(self.win.tape.qvel, s * Self.N * HOI_NV),
                Self._p(self.win.back.g_tau), Self._p(self.g_target),
                Self._p(self.win.back.g_q), Self._p(self.win.back.g_v), c,
            )
        c.enqueue_function[_enter_vjp_k[Self.N]](
            Self._p(self.tab), Self._p(self.frames), action,
            Self._p(self.pre, r * HOI_INFO), Self._p(self.g_target),
            Self._p(self.g_applied), Self._p(self.win.back.g_q),
            Self._p(self.win.back.g_v), Self._p(self.g_hist),
            Self._p(self.g_prev), g_action, bad, grid_dim=Self.GRID,
            block_dim=TPB,
        )

    def observe_vjp(mut self, t: Int, g_obs: P) raises:
        """Into the cotangents of the state that step `t` began with, which is
        what they are at this point of the way back."""
        var s = t * Self.SUB * Self.N
        self.ctx.enqueue_function[_before_vjp_k[Self.N]](
            Self._p(self.tab), Self._p(self.tree), Self._p(self.frames),
            Self._p(self.win.mf.joints),
            Self._p(self.win.tape.qpos, s * HOI_NQ),
            Self._p(self.win.tape.qvel, s * HOI_NV),
            Self._p(self.pre, t * Self.N * HOI_INFO), g_obs,
            Self._p(self.work), Self._p(self.win.back.g_q),
            Self._p(self.win.back.g_v), Self._p(self.g_hist),
            grid_dim=Self.GRID, block_dim=TPB,
        )
