"""What the towel env observes of the towel and what it rewards: a task
(G6e), a compile-time parameter of `TowelEnv[NU, TASK]` on the CPU and of
`So101TowelBatchedGpuEnv[TASK]` on the device. Both envs call the same
functions, so a task is written once and is the same on both.

A task is a type with no fields that implements `TowelTask`:

- `NKP` keypoints, towel vertices chosen at rest by `keypoints` (host).
  The observation is the actuated joints' `qpos` and `qvel`, then each
  keypoint's position in the world: 2 NU + 3 NKP values.
- `params`: up to `TP_MAX` numbers the task derives from its keypoints'
  rest positions (a fold line, a target). The device derives them per
  world, from the rest positions at that world's size (`params.rest_pos`),
  so a task's geometry follows the towel's size.
- `terms`: up to `RED_MAX` numbers per vertex, from its rest and current
  positions. The CPU sums them in a loop, the device in a tree, so a
  reward is a function of sums (a mean is a sum and a count).
- `reward`: the reward from the sums, the keypoints' current and rest
  positions, and the parameters.

Rest positions are the towel's at the env's reset state. A pinned vertex
(G6e1) is at its rest place in both.

Tasks:

- `FoldTask` (the default; D0's): the four corners observed; minus D0's
  two fold metrics (`d0_fold_ref.metrics`), the fold line at x = the mean
  of the two x-extreme corners at rest.
- `LiftCornerTask`: the four corners observed; minus the distance of the
  near corner (least x at rest) to `LIFT` above its rest place, minus the
  mean xy drift of the vertices beyond the fold line (lift the corner,
  do not drag the towel). A second task to hold the interface, not a
  tuned one: the towel at rest scores -0.050 (LIFT), and D0's scripted
  fold, whose pinch moves the corner as it lifts it 4 cm, scores about
  -0.096 while it holds it up (measured on the CPU env, Dec 2026).

`FoldTask`'s reward matches `d0_fold_ref.metrics` (numpy) within 3e-17 on
D0's fold; the CPU env's `fold_reward` before tasks took its roots with
`** 0.5` and was 2e-13 off it.
"""

from std.math import sqrt

comptime KP_MAX = 8  # keypoints a task may observe
comptime TP_MAX = 4  # parameters a task may derive from them
comptime RED_MAX = 4  # sums a task's reward may read
comptime KPA = Array[Float64, 3 * KP_MAX]
comptime TPA = Array[Float64, TP_MAX]
comptime REDA = Array[Float64, RED_MAX]
comptime V3 = Array[Float64, 3]


trait TowelTask:
    """See the module's docstring."""

    comptime NKP: Int  # keypoints observed (positions, 3 values each)
    comptime NRED: Int  # sums `terms` adds to (at most RED_MAX)

    @staticmethod
    def keypoints(v0: List[Float64]) -> List[Int]:
        """The NKP keypoints' vertex indices, from the rest positions (3 a
        vertex). Host only."""
        ...

    @staticmethod
    def params(kp0: KPA) -> TPA:
        """The task's parameters from the keypoints' rest positions."""
        ...

    @staticmethod
    def terms(x0: V3, x1: V3, tp: TPA) -> REDA:
        """A vertex's contribution to the sums, from its rest (x0) and
        current (x1) positions."""
        ...

    @staticmethod
    def reward(s: REDA, kp: KPA, kp0: KPA, tp: TPA) -> Float64:
        """The reward from the sums over the vertices, the keypoints'
        current (kp) and rest (kp0) positions, and the parameters."""
        ...


def extreme_corners(v0: List[Float64]) -> List[Int]:
    """The vertices of least and greatest x, then of least and greatest y,
    at rest (the first of equals): for D0's towel, laid on the diagonal,
    its four corners."""
    var n = len(v0) // 3
    var ix0 = 0
    var ix1 = 0
    var iy0 = 0
    var iy1 = 0
    for i in range(n):
        if v0[3 * i] < v0[3 * ix0]:
            ix0 = i
        if v0[3 * i] > v0[3 * ix1]:
            ix1 = i
        if v0[3 * i + 1] < v0[3 * iy0 + 1]:
            iy0 = i
        if v0[3 * i + 1] > v0[3 * iy1 + 1]:
            iy1 = i
    return [ix0, ix1, iy0, iy1]


struct FoldTask(TowelTask):
    """D0's fold (the module's docstring). Parameter 0: the fold line's x.
    Sums: the stay distances and their count, the miss distances and
    their count."""

    comptime NKP = 4
    comptime NRED = 4

    @staticmethod
    def keypoints(v0: List[Float64]) -> List[Int]:
        return extreme_corners(v0)

    @staticmethod
    def params(kp0: KPA) -> TPA:
        var tp = TPA(fill=0.0)
        tp[0] = 0.5 * (kp0[0] + kp0[3])  # corners 0 and 1: least and greatest x
        return tp^

    @staticmethod
    def terms(x0: V3, x1: V3, tp: TPA) -> REDA:
        var s = REDA(fill=0.0)
        var fold_x = tp[0]
        if x0[0] > fold_x + 1e-6:
            s[0] = sqrt((x1[0] - x0[0]) * (x1[0] - x0[0]) + (x1[1] - x0[1]) * (x1[1] - x0[1]))
            s[1] = 1.0
        elif x0[0] < fold_x - 1e-6:
            var xm = 2.0 * fold_x - x0[0]
            s[2] = sqrt((x1[0] - xm) * (x1[0] - xm) + (x1[1] - x0[1]) * (x1[1] - x0[1]))
            s[3] = 1.0
        return s^

    @staticmethod
    def reward(s: REDA, kp: KPA, kp0: KPA, tp: TPA) -> Float64:
        return -(s[0] / max(s[1], 1.0) + s[2] / max(s[3], 1.0))


struct LiftCornerTask(TowelTask):
    """The near corner lifted `LIFT` above its rest place, the far half
    left in place (the module's docstring). Parameters: the fold line's
    x, then the corner's target (x, y, z). Sums: the far half's xy drift
    and its count."""

    comptime NKP = 4
    comptime NRED = 2
    comptime LIFT = 0.05  # metres

    @staticmethod
    def keypoints(v0: List[Float64]) -> List[Int]:
        return extreme_corners(v0)

    @staticmethod
    def params(kp0: KPA) -> TPA:
        var tp = TPA(fill=0.0)
        tp[0] = 0.5 * (kp0[0] + kp0[3])
        tp[1] = kp0[0]
        tp[2] = kp0[1]
        tp[3] = kp0[2] + Self.LIFT
        return tp^

    @staticmethod
    def terms(x0: V3, x1: V3, tp: TPA) -> REDA:
        var s = REDA(fill=0.0)
        if x0[0] > tp[0] + 1e-6:
            s[0] = sqrt((x1[0] - x0[0]) * (x1[0] - x0[0]) + (x1[1] - x0[1]) * (x1[1] - x0[1]))
            s[1] = 1.0
        return s^

    @staticmethod
    def reward(s: REDA, kp: KPA, kp0: KPA, tp: TPA) -> Float64:
        var dx = kp[0] - tp[1]
        var dy = kp[1] - tp[2]
        var dz = kp[2] - tp[3]
        return -(sqrt(dx * dx + dy * dy + dz * dz) + s[0] / max(s[1], 1.0))
