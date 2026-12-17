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

The buffers are the caller's, on the device, a row a world; `P` points at the
first. Every method is a fixed sequence of launches that never waits for the
host (so a learner can capture a whole update), `begin_vjp` to `end_vjp` leaves
the worlds as they were, and only `restart` starts an episode: the learner
counts the steps.

Implemented for a physics3d model by `envs/diff_physics_env.mojo`.
"""

from max.gpu.host import DeviceContext

from noeira.nn.constants import DT

comptime P = Pointer[Scalar[DT], MutAnyOrigin]
comptime PU = Pointer[UInt64, MutAnyOrigin]


trait DiffBatchedEnv(Deinitable, Movable):
    comptime OBS_DIM: Int
    comptime ACT_DIM: Int
    comptime N_ENVS: Int
    comptime HORIZON: Int
    comptime MAX_STEPS: Int
    """Control steps in an episode; the learner cuts it there."""

    def observe(mut self, t: Int, obs: P) raises:
        """The observation before control step `t`, not normalised."""
        ...

    def step(
        mut self, t: Int, action: P, reward: P, after: P, dead: P
    ) raises:
        """One control step. `after`: the observation it ends in, before any
        restart. `dead`: 1 where the state is no longer a number (its reward and
        `after` are 0), or where the task says that the episode has failed."""
        ...

    def restart(mut self, ended: P, draw: PU, key: UInt64, base: Int) raises:
        """A new episode for the worlds whose `ended` is not 0. World w draws
        from Philox(`key`, `draw[0] + base + w`)."""
        ...

    def begin_vjp(mut self) raises:
        ...

    def end_vjp(mut self) raises:
        ...

    def scale_vjp(mut self, by: P) raises:
        """The state's cotangent times `by`, one number a world. 0 clears it."""
        ...

    def observe_vjp(mut self, t: Int, after: Bool, g_obs: P) raises:
        """Adds the cotangent of step `t`'s observation, `after` it or before."""
        ...

    def step_vjp(
        mut self, t: Int, action: P, g_action: P, bad: P, residual: P
    ) raises:
        """Back through step `t` and its reward, whose cotangent is 1.
        `g_action` is written. A world whose gradient cannot be trusted gets
        `bad` = 1 and zeros, here and for the steps before; `residual` is raised
        to the worst force left over."""
        ...
