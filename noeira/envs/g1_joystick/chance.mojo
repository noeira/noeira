"""What the joystick draws: commands, gaits, pushes, a robot that is not quite the
model, and how an episode starts.

After NablaPO's `tasks/joystick/env.py` and `tasks/g1/dr.py` (e5ff5c1,
Apache-2.0), with the ranges of its `configs/demos/joystick_early.toml`. Bodies of
kernels, like `task.mojo`.
"""

from std.math import cos, exp, log, sin, sqrt
from std.random.philox import Random as PhiloxRandom

from noeira.physics3d.kinematics.tree_fk import FP

from .task import (
    JOY_NQ, JOY_NU, JOY_NV, JOY_PATH, JOY_TASK, T_BIAS, T_CMD, T_COM, T_COUNT,
    T_DELAY, T_FRICTION, T_HEAD, T_KP, T_LAG, T_MULT, T_NEXT_CMD, T_NEXT_PUSH,
    T_PHASE, T_PUSH, T_SINCE, T_VAVG, TAB_Q0, TAB_SOFT_HI, TAB_SOFT_LO,
    TAB_STAND_Z,
)

comptime DICE_STEP: Int = 64
"""How far the counter moves from a step to the next: no step draws 4 * 64."""


struct Dice[dt: DType](Movable):
    """Uniform numbers, one at a time, from one world's own sequence."""

    var rng: PhiloxRandom[]
    var held: SIMD[DType.float32, 4]
    var left: Int

    @always_inline
    def __init__(out self, key: UInt64, at: UInt64, world: Int):
        self.rng = PhiloxRandom(
            seed=key, subsequence=UInt64(world) + 1, offset=at
        )
        self.held = SIMD[DType.float32, 4](0)
        self.left = 0

    @always_inline
    def unit(mut self) -> Scalar[Self.dt]:
        """In [0, 1)."""
        if self.left == 0:
            self.held = self.rng.step_uniform()
            self.left = 4
        self.left -= 1
        return self.held[self.left].cast[Self.dt]()

    @always_inline
    def between(
        mut self, lo: Scalar[Self.dt], hi: Scalar[Self.dt]
    ) -> Scalar[Self.dt]:
        return lo + (hi - lo) * self.unit()

    @always_inline
    def around(mut self, half: Scalar[Self.dt]) -> Scalar[Self.dt]:
        """In [-half, half)."""
        return self.between(-half, half)

    @always_inline
    def whole(mut self, lo: Int, hi: Int) -> Scalar[Self.dt]:
        """One of lo .. hi - 1."""
        return Scalar[Self.dt](
            min(lo + Int(self.unit() * Scalar[Self.dt](hi - lo)), hi - 1)
        )


@always_inline
def draw_command[dt: DType](mut dice: Dice[dt], cmd: FP[dt], mult: FP[dt]) where dt.is_floating_point():
    """A fifth are rest, two fifths slow, three tenths over the whole range, a
    tenth a nudge along one axis. Three gaits in ten are the table's, the others
    scale its cadence, lift and double support."""
    comptime S = Scalar[dt]
    var kind = dice.unit()
    var slow = kind < S(0.6)
    var x = dice.around(0.3) if slow else dice.between(-0.8, 1.2)
    var y = dice.around(0.2) if slow else dice.around(0.5)
    var z = dice.around(0.4) if slow else dice.around(1.2)
    if dice.unit() < S(0.3):
        x = 0
    if dice.unit() < S(0.3):
        y = 0
    if dice.unit() < S(0.3):
        z = 0
    var axis = Int(dice.whole(0, 3))
    var size = dice.between(0.05, 0.2) if axis == 2 else dice.between(0.03, 0.1)
    if dice.unit() < S(0.5):
        size = -size
    if kind > S(0.9):
        x = size if axis == 0 else S(0)
        y = size if axis == 1 else S(0)
        z = size if axis == 2 else S(0)
    var rest = kind < S(0.2)
    cmd[unsafe_offset=0] = S(0) if rest else x
    cmd[unsafe_offset=1] = S(0) if rest else y
    cmd[unsafe_offset=2] = S(0) if rest else z

    var table = dice.unit() < S(0.3)
    # log-uniform in [0.75, 1.3], [0.6, 1.6], [0.3, 2]
    var a = S(0.75) * exp(dice.unit() * S(0.5500463369192723))
    var b = S(0.6) * exp(dice.unit() * S(0.9808292530117262))
    var c = S(0.3) * exp(dice.unit() * S(1.8971199848858813))
    mult[unsafe_offset=0] = S(1) if table else a
    mult[unsafe_offset=1] = S(1) if table else b
    mult[unsafe_offset=2] = S(1) if table else c


@always_inline
def draw_hold[dt: DType](mut dice: Dice[dt]) -> Scalar[dt]:
    """Steps a command is held: 2 to 6 s."""
    return dice.whole(100, 300)


@always_inline
def draw_push_wait[dt: DType](mut dice: Dice[dt]) -> Scalar[dt]:
    """Steps to the next push: 3 to 8 s."""
    return dice.whole(150, 400)


@always_inline
def draw_push[dt: DType](mut dice: Dice[dt], push: FP[dt]) where dt.is_floating_point():
    """Up to 1 m/s any way across the floor, and 0.6 rad/s about the vertical."""
    var angle = dice.around(3.141592653589793)
    var size = sqrt(dice.unit())
    push[unsafe_offset=0] = size * cos(angle)
    push[unsafe_offset=1] = size * sin(angle)
    push[unsafe_offset=2] = dice.around(0.6)


@always_inline
def draw_start[dt: DType](
    mut dice: Dice[dt], tab: FP[dt], chance: Bool,
    q: FP[dt], v: FP[dt], task: FP[dt], path: FP[dt],
) where dt.is_floating_point():
    """An episode's: standing, and with `chance` not quite, on a robot that is
    not quite the model. The command too; a fixed one is written after."""
    comptime S = Scalar[dt]
    for i in range(JOY_NQ):
        q[unsafe_offset=i] = 0
    for i in range(JOY_NV):
        v[unsafe_offset=i] = 0
    for i in range(JOY_TASK):
        task[unsafe_offset=i] = 0
    q[unsafe_offset=2] = tab[unsafe_offset=TAB_STAND_Z]
    q[unsafe_offset=3] = 1
    for j in range(JOY_NU):
        q[unsafe_offset=7 + j] = tab[unsafe_offset=TAB_Q0 + j]
        task[unsafe_offset=T_KP + j] = 1
    task[unsafe_offset=T_FRICTION] = 1
    if chance:
        q[unsafe_offset=0] = dice.around(0.05)
        q[unsafe_offset=1] = dice.around(0.05)
        q[unsafe_offset=2] += dice.around(0.01)
        # a turn about a random axis: the vector's length is its angle
        var rx = dice.around(0.1)
        var ry = dice.around(0.1)
        var rz = dice.around(0.2)
        var angle = sqrt(rx * rx + ry * ry + rz * rz)
        var k = sin(angle / 2) / (angle + S(1e-9))
        q[unsafe_offset=3] = cos(angle / 2)
        q[unsafe_offset=4] = rx * k
        q[unsafe_offset=5] = ry * k
        q[unsafe_offset=6] = rz * k
        v[unsafe_offset=0] = dice.around(0.5)
        v[unsafe_offset=1] = dice.around(0.5)
        v[unsafe_offset=2] = dice.around(0.2)
        v[unsafe_offset=3] = dice.around(0.52)
        v[unsafe_offset=4] = dice.around(0.52)
        v[unsafe_offset=5] = dice.around(0.78)
        task[unsafe_offset=T_FRICTION] = dice.between(0.3, 1.2)
        task[unsafe_offset=T_COM] = dice.around(0.025)
        task[unsafe_offset=T_COM + 1] = dice.around(0.05)
        task[unsafe_offset=T_COM + 2] = dice.around(0.05)
        task[unsafe_offset=T_DELAY] = 1 if dice.unit() < S(0.5) else 0
        for j in range(JOY_NU):
            var x = q[unsafe_offset=7 + j] + dice.around(0.1)
            q[unsafe_offset=7 + j] = max(
                tab[unsafe_offset=TAB_SOFT_LO + j],
                min(tab[unsafe_offset=TAB_SOFT_HI + j], x),
            )
            task[unsafe_offset=T_BIAS + j] = dice.around(0.01)
            task[unsafe_offset=T_KP + j] = dice.between(0.8, 1.2)
    draw_command(
        dice, task.unsafe_offset(T_CMD), task.unsafe_offset(T_MULT)
    )
    task[unsafe_offset=T_NEXT_CMD] = draw_hold(dice)
    task[unsafe_offset=T_NEXT_PUSH] = draw_push_wait(dice)
    task[unsafe_offset=T_LAG] = 1
    # the path begins here: nothing looks further back than the episode
    path[unsafe_offset=0] = q[unsafe_offset=0]
    path[unsafe_offset=1] = q[unsafe_offset=1]
