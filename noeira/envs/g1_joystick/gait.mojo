"""The joystick's gait clock: what cadence, foot lift and double support a velocity
command asks for, and where each foot is in its stride.

After NablaPO's `tasks/joystick/gait.py` (github.com/sailab-ai/NablaPO at e5ff5c1,
Apache-2.0). The gait speed of a command `(vx, vy, wz)` is `|v_xy| + 0.25 |wz|`;
cadence (steps/s) and double support are read against it from statistics of human
walking, the lift (ankle height above standing, m) from a table. The stride
period is `2 / cadence`, the share of it a foot stands `(1 + double support) / 2`.
The left foot stands for a phase in [0, share), the right half a stride later.

Nothing here has a gradient: the clock and the command are given.
"""

from std.math import abs, exp, floor, sqrt

from noeira.physics3d.kinematics.tree_fk import FP


@fieldwise_init
struct Gait[dt: DType](ImplicitlyCopyable, Movable):
    var cadence: Scalar[Self.dt]  # steps / s
    var lift: Scalar[Self.dt]  # m
    var double: Scalar[Self.dt]  # share of the stride with both feet down

    @always_inline
    def period(self) -> Scalar[Self.dt]:
        """Of a stride, s."""
        return Scalar[Self.dt](2) / self.cadence

    @always_inline
    def stance(self) -> Scalar[Self.dt]:
        """The share of a stride that a foot stands."""
        return (Scalar[Self.dt](1) + self.double) / 2


@always_inline
def _between[dt: DType](
    v: Scalar[dt], x0: Scalar[dt], x1: Scalar[dt], y0: Scalar[dt], y1: Scalar[dt]
) -> Scalar[dt]:
    return y0 + (y1 - y0) * (v - x0) / (x1 - x0)


@always_inline
def _clip[dt: DType](x: Scalar[dt], lo: Scalar[dt], hi: Scalar[dt]) -> Scalar[dt]:
    return max(lo, min(hi, x))


@always_inline
def is_walking[dt: DType](cmd: FP[dt]) -> Bool:
    return abs(cmd[unsafe_offset=0]) + abs(cmd[unsafe_offset=1]) + abs(
        cmd[unsafe_offset=2]
    ) > Scalar[dt](1e-6)


@always_inline
def gait_of[dt: DType](cmd: FP[dt], mult: FP[dt]) -> Gait[dt] where dt.is_floating_point():
    """Of a command (3) and the segment's multipliers of the three (3)."""
    var x = cmd[unsafe_offset=0]
    var y = cmd[unsafe_offset=1]
    var v = sqrt(x * x + y * y) + Scalar[dt](0.25) * abs(cmd[unsafe_offset=2])
    var cad: Scalar[dt]
    if v <= Scalar[dt](0.25):
        cad = 1.95
    elif v <= Scalar[dt](0.35):
        cad = _between[dt](v, 0.25, 0.35, 1.95, 1.8)
    elif v <= Scalar[dt](0.72):
        cad = _between[dt](v, 0.35, 0.72, 1.8, 1.75)
    elif v <= Scalar[dt](1.1):
        cad = _between[dt](v, 0.72, 1.1, 1.75, 2.05)
    else:
        cad = 2.05
    var dbl: Scalar[dt]
    if v <= Scalar[dt](0.1):
        dbl = 0.22
    elif v <= Scalar[dt](0.3):
        dbl = _between[dt](v, 0.1, 0.3, 0.22, 0.18)
    elif v <= Scalar[dt](0.5):
        dbl = _between[dt](v, 0.3, 0.5, 0.18, 0.12)
    elif v <= Scalar[dt](0.8):
        dbl = _between[dt](v, 0.5, 0.8, 0.12, 0.05)
    else:
        dbl = 0.05
    var lift: Scalar[dt]
    if v <= Scalar[dt](0.05):
        lift = 0.025
    elif v <= Scalar[dt](0.15):
        lift = _between[dt](v, 0.05, 0.15, 0.025, 0.03)
    elif v <= Scalar[dt](0.25):
        lift = _between[dt](v, 0.15, 0.25, 0.03, 0.06)
    elif v <= Scalar[dt](0.35):
        lift = _between[dt](v, 0.25, 0.35, 0.06, 0.085)
    elif v <= Scalar[dt](0.5):
        lift = _between[dt](v, 0.35, 0.5, 0.085, 0.10)
    else:
        lift = 0.10
    return Gait[dt](
        _clip[dt](cad * mult[unsafe_offset=0], 1.3, 2.6),
        _clip[dt](lift * mult[unsafe_offset=1], 0.025, 0.15),
        _clip[dt](dbl * mult[unsafe_offset=2], 0.02, 0.4),
    )


@always_inline
def sigmoid[dt: DType](x: Scalar[dt]) -> Scalar[dt] where dt.is_floating_point():
    """Without an infinity on the way, in float32 too."""
    if x >= 0:
        return Scalar[dt](1) / (Scalar[dt](1) + exp(-x))
    var e = exp(x)
    return e / (Scalar[dt](1) + e)


@always_inline
def foot_phase[dt: DType](phase: Scalar[dt], foot: Int) -> Scalar[dt] where dt.is_floating_point():
    """Of the left (0) or the right (1) foot, in [0, 1)."""
    var p = phase + Scalar[dt](0.5) * Scalar[dt](foot)
    return p - floor(p)


@always_inline
def stance_of[dt: DType](p: Scalar[dt], share: Scalar[dt]) -> Scalar[dt] where dt.is_floating_point():
    """1 where the clock wants the foot down, 0 where up, smooth between.
    `p` is `foot_phase`'s."""
    var c = share / 2
    var d = abs(p - c)
    d = min(d, Scalar[dt](1) - d)
    return sigmoid((c - d) / Scalar[dt](0.03))


@always_inline
def swing_of[dt: DType](p: Scalar[dt], share: Scalar[dt]) -> Scalar[dt]:
    """How far the foot is through its swing, 0 to 1; 0 while it stands."""
    return _clip[dt]((p - share) / (Scalar[dt](1) - share), 0, 1)
