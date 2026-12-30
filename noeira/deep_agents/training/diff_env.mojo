"""`DiffBatchedEnv`: a batched environment that can be run backwards.

`BatchedEnv` answers "what happens"; a learner that uses the simulator's own
gradients also asks "what would have changed it". Such an env keeps a window of
HORIZON control steps and carries one thing backwards through it: the cotangent
of each world's state, which it holds itself. The learner sees observations,
actions and rewards, never a state.

Forward, for t = 0 .. HORIZON - 1:

    env.observe(obs)                           # the worlds as they are
    env.step(t, action, reward, after, dead)   # step t of the window
    env.restart(ended, ...)                    # worlds that begin an episode

Backward, between `begin_vjp` and `end_vjp`, for t = HORIZON - 1 .. 0:

    env.scale_vjp(by)                # the discount; 0 cuts the window there
    env.after_vjp(t, g_after)        # what the learner wants of `after`
    env.step_vjp(t, action, g_action, bad, residual)   # adds d(reward)
    env.observe_vjp(t, g_obs)        # what it wants of the observation

The rules, which both sides can count on:

- `step(t, ...)` keeps all that going back through step `t` needs. What reads
  the worlds (`observe`, `observe_critic`, `mirror_weight`) only reads them: as
  often as wanted, or never.
- Only `restart` starts an episode: the learner counts the steps, to MAX_STEPS.
  An env that CLOSES says where an episode is over before that with nothing
  failed (`closed`); the learner ends it there as it does at MAX_STEPS.
- `begin_vjp` to `end_vjp` leaves the worlds as they were. A pass begins with
  `scale_vjp` by 0, the window's end: nothing else clears the cotangent of the
  pass before.
- The buffers are the caller's, on the device, a row a world; `P` points at the
  first.
- Every method is a fixed sequence of launches that never waits for the host, so
  that a learner can capture a whole update. ⚠ A captured launch keeps the
  scalars it was given: what an env changes from a call to the next is on the
  device.
- `restart` draws with the learner's key and counter, which keeps the draws of
  two updates, and of two envs, apart. What an env draws while it steps is its
  own, seeded where it is built.

What not every env has is said by a constant, and the methods that go with it
raise where it is not: a critic that reads more than the policy (PRIVILEGED),
states that can be kept and gone on from (STATE_DIM; `nablapo/starts.mojo`), a
left and a right (MIRRORS), restarts that follow the returns (WEIGHS).

Implemented for a physics3d model and a task of its state alone by
`envs/diff_physics_env.mojo`, and for a task with a memory, chance and a
privileged critic by `envs/g1_joystick/env.mojo`.
"""

from std.math import abs

from max.gpu.host import DeviceContext

from noeira.nn.constants import DT

comptime P = Pointer[Scalar[DT], MutAnyOrigin]
comptime PU = Pointer[UInt64, MutAnyOrigin]
comptime PI = Pointer[Int32, MutAnyOrigin]


@always_inline
def finite(x: Scalar[DT]) -> Bool:
    """Whether a number of a state, a reward or a cotangent still is one: what
    `dead` and `bad` are decided with."""
    return x == x and abs(x) < Scalar[DT](1e30)


trait DiffBatchedEnv(Deinitable, Movable):
    comptime OBS_DIM: Int
    comptime ACT_DIM: Int
    comptime N_ENVS: Int
    comptime HORIZON: Int
    comptime MAX_STEPS: Int
    """Control steps in an episode; the learner cuts it there."""
    comptime CRITIC_DIM: Int = Self.OBS_DIM
    """What the critic reads: the size of `after`."""
    comptime PRIVILEGED: Bool = False
    """The critic reads something else than the policy: `observe_critic`."""
    comptime STATE_DIM: Int = 0
    """Numbers in a state that `save_state` writes; 0: it cannot."""
    comptime STATE_BACK: Int = 0
    """How many earlier states of the same world `load_state` may read."""
    comptime CLOSES: Bool = False
    """Episodes can be over before MAX_STEPS with nothing failed (a clip that
    has no frame left): `closed`."""
    comptime MIRRORS: Bool = False
    """The robot has a left and a right: `mirror_obs`, `mirror_action`,
    `mirror_weight`."""
    comptime WEIGHS: Bool = False
    """Where its episodes begin can follow what they are worth: `weigh`."""

    def action_scale(self, j: Int) -> Float64:
        """What action j's 1 is worth, where the actions are not all of one size
        (radians, for servos): how large a learner's step in it is."""
        return 1

    # ── forward ────────────────────────────────────────────────────────────
    def observe(mut self, obs: P) raises:
        """The policy's observation of the worlds as they are, not normalised."""
        ...

    def observe_critic(mut self, obs: P) raises:
        """The critic's, where the env is PRIVILEGED: CRITIC_DIM numbers, of the
        same kind as `after`. It has no way back: a learner differentiates the
        critic at `after` alone."""
        raise Error("observe_critic: the critic reads the policy's observation")

    def step(
        mut self, t: Int, action: P, reward: P, after: P, dead: P
    ) raises:
        """One control step, number `t` of the window. `after`: the observation
        it ends in, the critic's, before any restart. `dead`: 1 where the state
        is no longer a number (its reward and `after` are 0), or where the task
        says that the episode has failed."""
        ...

    def closed(mut self, t: Int, over: P) raises:
        """1 for the worlds whose episode has step `t` of the window as its last
        with nothing failed, 0 for the others: where the env CLOSES. Not a
        failure: the value of `after` still counts."""
        raise Error("closed: this env's episodes end by failing or at MAX_STEPS")

    def restart(mut self, ended: P, draw: PU, key: UInt64, base: Int) raises:
        """A new episode for the worlds whose `ended` is not 0. World w draws
        from Philox(`key`, `draw[0] + base + w`)."""
        ...

    def weigh(mut self, worth: P, scale: Scalar[DT]) raises:
        """After a window: `worth` [HORIZON, N_ENVS] is what the learner makes
        each of its steps worth, the return from before it; times `scale`, a
        part of the most that an episode can be worth. An env that WEIGHS its
        restarts moves them towards where that is low. It reads no state: the
        worlds may have been restarted since."""
        raise Error("weigh: this env's episodes begin where they begin")

    # ── states that are kept ───────────────────────────────────────────────
    def save_state(mut self, state: P) raises:
        """Each world's state, STATE_DIM numbers, to go on from later. Not what
        it will draw next: that stays the env's that goes on."""
        raise Error("save_state: this env does not say what its state is")

    def load_state[
        RING: Int, WORLDS: Int
    ](mut self, states: P, pick: PI) raises:
        """Each world goes on from a saved state. `states` is [RING, WORLDS,
        STATE_DIM], WORLDS worlds that `save_state` wrote after every step (and
        restart), a row after the other; world w takes place `pick[w]` of
        RING * WORLDS, and may read the STATE_BACK rows before it of the same
        world (a memory that the state itself does not hold)."""
        raise Error("load_state: this env does not say what its state is")

    # ── left and right ─────────────────────────────────────────────────────
    def mirror_weight(mut self, weight: P) raises:
        """1 for the worlds where, as they are, the mirror image of the policy's
        answer should be its answer to the mirror image; 0 for the others."""
        raise Error("mirror_weight: this env has no mirror image")

    def mirror_obs[ROWS: Int](mut self, obs: P, image: P) raises:
        """The policy's observation, not normalised, of the mirrored robot."""
        raise Error("mirror_obs: this env has no mirror image")

    def mirror_action[ROWS: Int](mut self, action: P, image: P) raises:
        """Must be its own inverse, and keep `action_scale`."""
        raise Error("mirror_action: this env has no mirror image")

    # ── backward ───────────────────────────────────────────────────────────
    def begin_vjp(mut self) raises:
        """Before going back through a window. The cotangent is still what the
        pass before left: the first `scale_vjp` is by 0."""
        ...

    def end_vjp(mut self) raises:
        ...

    def scale_vjp(mut self, by: P) raises:
        """The state's cotangent times `by`, one number a world. 0 clears it."""
        ...

    def after_vjp(mut self, t: Int, g_after: P) raises:
        """Adds the cotangent of step `t`'s `after`, CRITIC_DIM numbers a
        world."""
        ...

    def step_vjp(
        mut self, t: Int, action: P, g_action: P, bad: P, residual: P
    ) raises:
        """Back through step `t` and its reward, whose cotangent is 1.
        `g_action` is written. A world whose gradient cannot be trusted gets
        `bad` = 1 and zeros, here and for the steps before; `residual` is raised
        to the worst force left over."""
        ...

    def observe_vjp(mut self, t: Int, g_obs: P) raises:
        """Adds the cotangent of the policy's observation of the worlds as they
        were before step `t`."""
        ...
