"""`DiffBatchedEnv`: a batched environment that can be run backwards.

`BatchedEnv` answers "what happens"; a learner that uses the simulator's own
gradients also asks "what would have changed it". Such an env keeps a window of
HORIZON control steps and carries one thing backwards through it: the cotangent
of each world's state, which it holds itself. The learner sees observations,
actions and rewards, never a state.

Forward, for t = 0 .. HORIZON - 1:

    env.observe(t, obs)                        # and starts recording step t
    env.step(t, action, reward, after, dead)
    env.restart(ended, ...)                    # worlds that begin an episode

Backward, between `begin_vjp` and `end_vjp`, for t = HORIZON - 1 .. 0:

    env.scale_vjp(by)                # the discount; 0 cuts the window there
    env.observe_vjp(t, True, g_obs)  # what the learner wants of `after`
    env.step_vjp(t, action, g_action, bad, residual)   # adds d(reward)
    env.observe_vjp(t, False, g_obs) # what it wants of `obs`

A window can also start anywhere the policy has been: an env with a STATE_DIM
writes its worlds' states out and takes them back, so that a learner can keep
them (`nablapo/starts.mojo`).

The buffers are the caller's, on the device, a row a world; `P` points at the
first. Every method is a fixed sequence of launches that never waits for the
host (so a learner can capture a whole update), `begin_vjp` to `end_vjp` leaves
the worlds as they were, and only `restart` starts an episode: the learner
counts the steps.

Implemented for a physics3d model by `envs/diff_physics_env.mojo`, and for a
task with a memory and a privileged critic by `envs/g1_joystick/env.mojo`.
"""

from max.gpu.host import DeviceContext

from noeira.nn.constants import DT

comptime P = Pointer[Scalar[DT], MutAnyOrigin]
comptime PU = Pointer[UInt64, MutAnyOrigin]
comptime PI = Pointer[Int32, MutAnyOrigin]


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
    """The critic reads something else than the policy: `observe_state`."""
    comptime STATE_DIM: Int = 0
    """Numbers in a state that `save_state` writes; 0: it cannot."""
    comptime STATE_BACK: Int = 0
    """How many earlier states of the same world `load_state` may read."""
    comptime MIRRORS: Bool = False
    """The robot has a left and a right: `mirror_obs`, `mirror_action`,
    `mirror_weight`."""

    def action_scale(self, j: Int) -> Float64:
        """What action j's 1 is worth, where the actions are not all of one size
        (radians, for servos): how large a learner's step in it is."""
        return 1

    def observe(mut self, t: Int, obs: P) raises:
        """The policy's observation before control step `t`, not normalised."""
        ...

    def observe_state(mut self, t: Int, state: P) raises:
        """The critic's, where the env is PRIVILEGED. Its `after` is of the same
        kind."""
        raise Error("observe_state: the critic reads the policy's observation")

    def step(
        mut self, t: Int, action: P, reward: P, after: P, dead: P
    ) raises:
        """One control step. `after`: the observation it ends in, the critic's,
        before any restart. `dead`: 1 where the state is no longer a number (its
        reward and `after` are 0), or where the task says that the episode has
        failed."""
        ...

    def restart(mut self, ended: P, draw: PU, key: UInt64, base: Int) raises:
        """A new episode for the worlds whose `ended` is not 0. World w draws
        from Philox(`key`, `draw[0] + base + w`)."""
        ...

    def save_state(mut self, state: P) raises:
        """Each world's state, STATE_DIM numbers, to go on from later."""
        raise Error("save_state: this env does not say what its state is")

    def load_state[
        RING: Int, WORLDS: Int
    ](mut self, states: P, pick: PI) raises:
        """Each world goes on from a saved state. `states` is [RING, WORLDS,
        STATE_DIM], WORLDS worlds that `save_state` wrote after every step (and
        restart), a row after the other; world w takes place `pick[w]` of
        RING * WORLDS."""
        raise Error("load_state: this env does not say what its state is")

    def mirror_weight(mut self, t: Int, weight: P) raises:
        """1 for the worlds where, before step t, the mirror image of the
        policy's answer should be its answer to the mirror image; 0 for the
        others."""
        raise Error("mirror_weight: this env has no mirror image")

    def mirror_obs[ROWS: Int](mut self, obs: P, image: P) raises:
        """The policy's observation, not normalised, of the mirrored robot."""
        raise Error("mirror_obs: this env has no mirror image")

    def mirror_action[ROWS: Int](mut self, action: P, image: P) raises:
        """Must be its own inverse, and keep `action_scale`."""
        raise Error("mirror_action: this env has no mirror image")

    def begin_vjp(mut self) raises:
        ...

    def end_vjp(mut self) raises:
        ...

    def scale_vjp(mut self, by: P) raises:
        """The state's cotangent times `by`, one number a world. 0 clears it."""
        ...

    def observe_vjp(mut self, t: Int, after: Bool, g_obs: P) raises:
        """Adds the cotangent of the critic's `after` of step `t`, or of the
        policy's observation before it."""
        ...

    def step_vjp(
        mut self, t: Int, action: P, g_action: P, bad: P, residual: P
    ) raises:
        """Back through step `t` and its reward, whose cotangent is 1.
        `g_action` is written. A world whose gradient cannot be trusted gets
        `bad` = 1 and zeros, here and for the steps before; `residual` is raised
        to the worst force left over."""
        ...
