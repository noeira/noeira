"""What the volume env (`gpu/volume_env.mojo`) observes of the block and
what it rewards: a task, a compile-time parameter of
`SoftBlockBatchedGpuEnv[TASK]`, the way `towel_tasks.mojo` is the towel
env's. The functions are plain arithmetic on float64, called by the
device's observation kernel and by a host reference alike.

A task reads the block through its CENTRE (the mean of its nodes' world
positions: on a regular lattice, the centroid) and the centre's
VELOCITY (the mean of the nodes' velocities), and its centre at the
reset state. The observation is the actuated joints' `qpos` and `qvel`,
then the task's `NOBS` values.

Tasks:

- `LiftBlockTask` (the default): the centre and its velocity observed;
  minus the distance of the centre to `LIFT` above its place at the
  reset. A task to hold the interface, not a tuned one: it gives no
  reach term, so a policy finds the block from the arm's joints and the
  centre alone. The block at rest scores -0.05 (`LIFT`); the scripted
  pick of `tests/physics3d/so101_block_ref.py`, its targets held 10
  physics steps a policy step, scores -0.021 at best and -0.022 at the
  end of its hold (measured on the CPU engine, Dec 2026).
"""

from std.math import sqrt

comptime V3 = Array[Float64, 3]
comptime VOBS_MAX = 8  # values a task may add to the observation


trait VolumeTask:
    """See the module's docstring."""

    comptime NOBS: Int  # the task's values in the observation (at most VOBS_MAX)

    @staticmethod
    def obs(c: V3, v: V3, c0: V3, k: Int) -> Float64:
        """The task's k-th observation value, from the block's centre `c`,
        its velocity `v` and its centre at the reset `c0`."""
        ...

    @staticmethod
    def reward(c: V3, v: V3, c0: V3) -> Float64:
        """The reward from the same."""
        ...


struct LiftBlockTask(VolumeTask):
    """The block lifted `LIFT` above its place at the reset (the module's
    docstring). Observed: the centre (3), then its velocity (3)."""

    comptime NOBS = 6
    comptime LIFT = 0.05  # metres

    @staticmethod
    def obs(c: V3, v: V3, c0: V3, k: Int) -> Float64:
        return c[k] if k < 3 else v[k - 3]

    @staticmethod
    def reward(c: V3, v: V3, c0: V3) -> Float64:
        var dx = c[0] - c0[0]
        var dy = c[1] - c0[1]
        var dz = c[2] - (c0[2] + Self.LIFT)
        return -sqrt(dx * dx + dy * dy + dz * dz)
