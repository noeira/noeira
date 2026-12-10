"""A pan and tilt neck on two Feetech STS servos, driven in the servos' own steps.

    var neck = PanTiltNeck("/dev/ttyACM0")            # reads only: ids, limits, where the head is
    var at = neck.read()
    neck.arm()                                        # slow, low torque limit, no jump
    neck.goto(pan_steps, tilt_steps)                  # refused outside the servos' limits
    if neck.wait_still():
        ...                                           # the head is where it was sent, and has stopped
    var settle = NeckSettle()                         # the same question without waiting:
    if settle.poll(neck): ...                         # ask once per frame of a UI
    neck.release()

Steps, not angles: which way a count turns the head, and where its zero is,
belong to whoever knows the head (`perception.tour_log.NeckChain` for a tour).

⚠ NOTHING HERE MOVES A SERVO UNTIL `arm`. Opening the neck pings, reads the
limits written in each servo and reads the positions. `arm` writes only the
volatile registers (torque limit, acceleration, speed, goal, torque enable):
the zero and the limits in the servos' memory are never written here.

⚠ A GOAL OUTSIDE THE LIMITS IS REFUSED, NOT CLAMPED. The servo would clamp it
by itself and stop short without an error, and a head that stopped 2 degrees
short of its view looks exactly like one that arrived.

⚠ `arm` SETS THE GOAL TO THE PRESENT POSITION FIRST. The goal register keeps
its last value (0 after power-on): enabling the torque without this sends the
head to step 0 at full speed.

The head holds its pose with the torque off (the gear's friction against a
light head), so `release` is safe anywhere and a run that dies with the torque
on leaves a head that only resists being turned: `release` it from a new run.
"""

from std.time import perf_counter_ns, sleep

from noeira.robot.feetech.bus import FeetechBus
from noeira.robot.feetech.control_table import (
    MODE_POSITION, SIZE_1, SIZE_2, STS_ACCELERATION, STS_GOAL_POSITION, STS_GOAL_VELOCITY, STS_MAX_POSITION_LIMIT,
    STS_MIN_POSITION_LIMIT, STS_MODEL_NUMBER, STS_MODEL_STS3215, STS_MOVING, STS_OPERATING_MODE, STS_PRESENT_LOAD,
    STS_PRESENT_POSITION, STS_PRESENT_TEMPERATURE, STS_PRESENT_VOLTAGE, STS_STATUS, STS_TORQUE_ENABLE,
    STS_TORQUE_LIMIT,
)

comptime NECK_SPEED = 341
"""Steps per second: 30 degrees per second, the speed the neck was first moved at."""
comptime NECK_TORQUE = 250
"""Per mille of the stall torque. The head needs a fortieth of it."""
comptime NECK_ACCELERATION = 10
"""In the servo's units of 100 steps/s2."""


@fieldwise_init
struct NeckReading(Copyable, ImplicitlyCopyable, Movable):
    var pan_steps: Int
    var tilt_steps: Int
    var t_ns: Int
    """`perf_counter_ns` when the second servo had answered."""


def goal_refusal(what: String, steps: Int, lo: Int, hi: Int) -> String:
    """Why a goal is refused, or "" when the servo's limits hold it."""
    if lo >= hi:
        return what + " has no usable limits (" + String(lo) + ".." + String(hi) + ")"
    if steps < lo or steps > hi:
        return what + " goal " + String(steps) + " is outside the servo's limits " + String(lo) + ".." + String(hi)
    return String("")


comptime SETTLE_PERIOD_NS = 40_000_000
"""`NeckSettle` reads the servos at most this often."""


struct NeckSettle(Copyable, ImplicitlyCopyable, Movable):
    """Has the head stopped at its goal? Asked by polling, so that a caller with a
    window to draw can ask without waiting (`PanTiltNeck.wait_still` waits on it).

    Stopped means: both servos within `tol` steps of their goals, neither moved by
    more than a step between two readings, neither reports motion, and all of that
    for `still_ms`.
    """

    var tol: Int
    var still_ns: Int
    var started: Bool
    var last_pan: Int
    var last_tilt: Int
    var last_t: Int
    var since: Int
    """When the head was first seen stopped, or -1."""

    def __init__(out self, tol: Int = 6, still_ms: Int = 400):
        self.tol = tol
        self.still_ns = still_ms * 1_000_000
        self.started = False
        self.last_pan = 0
        self.last_tilt = 0
        self.last_t = 0
        self.since = -1

    def poll(mut self, mut neck: PanTiltNeck) raises -> Bool:
        """True once the head has stopped at the neck's goal. Call it as often as
        convenient: it reads the servos every 40 ms at most."""
        var t = Int(perf_counter_ns())
        if self.started and t - self.last_t < SETTLE_PERIOD_NS:
            return False
        var now = neck.read()
        if not self.started:
            self.started = True
            self.last_pan = now.pan_steps
            self.last_tilt = now.tilt_steps
            self.last_t = now.t_ns
            return False
        var arrived = abs(now.pan_steps - neck.goal_pan) <= self.tol and abs(now.tilt_steps - neck.goal_tilt) <= self.tol
        var quiet = abs(now.pan_steps - self.last_pan) <= 1 and abs(now.tilt_steps - self.last_tilt) <= 1
        if arrived and quiet:
            quiet = neck.bus.read_register(neck.pan_id, STS_MOVING, SIZE_1) == 0 and neck.bus.read_register(neck.tilt_id, STS_MOVING, SIZE_1) == 0
        self.last_pan = now.pan_steps
        self.last_tilt = now.tilt_steps
        self.last_t = now.t_ns
        if arrived and quiet:
            if self.since < 0:
                self.since = now.t_ns
            elif now.t_ns - self.since >= self.still_ns:
                return True
        else:
            self.since = -1
        return False


struct PanTiltNeck(Movable):
    var bus: FeetechBus
    var pan_id: UInt8
    var tilt_id: UInt8
    var pan_min: Int
    var pan_max: Int
    var tilt_min: Int
    var tilt_max: Int
    var armed: Bool
    var goal_pan: Int
    var goal_tilt: Int

    def __init__(out self, var port: String, pan_id: Int = 11, tilt_id: Int = 12) raises:
        """Open the bus and read what each servo holds. Writes nothing."""
        self.bus = FeetechBus(port^)
        self.pan_id = UInt8(pan_id)
        self.tilt_id = UInt8(tilt_id)
        self.pan_min = 0
        self.pan_max = 0
        self.tilt_min = 0
        self.tilt_max = 0
        self.armed = False
        self.goal_pan = 0
        self.goal_tilt = 0
        for k in range(2):
            var id = self.pan_id if k == 0 else self.tilt_id
            var name = String("pan") if k == 0 else String("tilt")
            if not self.bus.ping(id):
                raise Error("pan_tilt: the " + name + " servo (id " + String(Int(id)) + ") does not answer")
            var model = self.bus.read_register(id, STS_MODEL_NUMBER, SIZE_2)
            if model != STS_MODEL_STS3215:
                raise Error("pan_tilt: the " + name + " servo is model " + String(model) + ", not an STS3215")
            if self.bus.read_register(id, STS_OPERATING_MODE, SIZE_1) != MODE_POSITION:
                raise Error("pan_tilt: the " + name + " servo is not in position mode")
            var lo = self.bus.read_register(id, STS_MIN_POSITION_LIMIT, SIZE_2)
            var hi = self.bus.read_register(id, STS_MAX_POSITION_LIMIT, SIZE_2)
            if (lo == 0 and hi == 4095) or lo >= hi:
                raise Error(
                    "pan_tilt: the " + name + " servo has no limits written (" + String(lo) + ".." + String(hi)
                    + "): calibrate it first"
                )
            if k == 0:
                self.pan_min = lo
                self.pan_max = hi
            else:
                self.tilt_min = lo
                self.tilt_max = hi

    def read(mut self) raises -> NeckReading:
        var p = self.bus.read_register(self.pan_id, STS_PRESENT_POSITION, SIZE_2)
        var t = self.bus.read_register(self.tilt_id, STS_PRESENT_POSITION, SIZE_2)
        return NeckReading(p, t, Int(perf_counter_ns()))

    def torque_on(mut self) raises -> Bool:
        """What the servos say, not what this object remembers: another run may have left it on."""
        var a = self.bus.read_register(self.pan_id, STS_TORQUE_ENABLE, SIZE_1)
        var b = self.bus.read_register(self.tilt_id, STS_TORQUE_ENABLE, SIZE_1)
        return a != 0 or b != 0

    def refusal(self, pan_steps: Int, tilt_steps: Int) -> String:
        var r = goal_refusal("pan", pan_steps, self.pan_min, self.pan_max)
        if r.byte_length() > 0:
            return r
        return goal_refusal("tilt", tilt_steps, self.tilt_min, self.tilt_max)

    def arm(mut self, speed: Int = NECK_SPEED, torque: Int = NECK_TORQUE, acceleration: Int = NECK_ACCELERATION) raises:
        """Torque on, holding where the head is."""
        var at = self.read()
        for k in range(2):
            var id = self.pan_id if k == 0 else self.tilt_id
            var here = at.pan_steps if k == 0 else at.tilt_steps
            self.bus.write_register(id, STS_TORQUE_LIMIT, torque, SIZE_2)
            self.bus.write_register(id, STS_ACCELERATION, acceleration, SIZE_1)
            self.bus.write_register(id, STS_GOAL_VELOCITY, speed, SIZE_2)
            self.bus.write_register(id, STS_GOAL_POSITION, here, SIZE_2)
            self.bus.write_register(id, STS_TORQUE_ENABLE, 1, SIZE_1)
        self.goal_pan = at.pan_steps
        self.goal_tilt = at.tilt_steps
        self.armed = True

    def goto(mut self, pan_steps: Int, tilt_steps: Int) raises:
        if not self.armed:
            raise Error("pan_tilt: goto before arm")
        var r = self.refusal(pan_steps, tilt_steps)
        if r.byte_length() > 0:
            raise Error("pan_tilt: " + r)
        self.bus.write_register(self.pan_id, STS_GOAL_POSITION, pan_steps, SIZE_2)
        self.bus.write_register(self.tilt_id, STS_GOAL_POSITION, tilt_steps, SIZE_2)
        self.goal_pan = pan_steps
        self.goal_tilt = tilt_steps

    def wait_still(mut self, tol: Int = 6, still_ms: Int = 400, timeout_ms: Int = 10000) raises -> Bool:
        """Wait until the head has stopped at its goal (`NeckSettle`'s rule). False on timeout."""
        var settle = NeckSettle(tol, still_ms)
        var t0 = Int(perf_counter_ns())
        while Int(perf_counter_ns()) - t0 < timeout_ms * 1_000_000:
            if settle.poll(self):
                return True
            sleep(0.005)
        return False

    def release(mut self) raises:
        """Torque off on both servos, each tried even when the other fails."""
        var failed = String("")
        for k in range(2):
            var id = self.pan_id if k == 0 else self.tilt_id
            try:
                self.bus.write_register(id, STS_TORQUE_ENABLE, 0, SIZE_1)
            except e:
                failed += " " + String(Int(id))
        self.armed = False
        if failed.byte_length() > 0:
            raise Error("pan_tilt: the torque could not be turned off on servo" + failed)

    def describe(mut self) raises -> String:
        """One line per servo: position, limits, torque, load, voltage, temperature, error flags."""
        var out = String("")
        for k in range(2):
            var id = self.pan_id if k == 0 else self.tilt_id
            out += ("pan " if k == 0 else "tilt") + " id " + String(Int(id))
            out += "  at " + String(self.bus.read_register(id, STS_PRESENT_POSITION, SIZE_2))
            out += "  limits " + String(self.pan_min if k == 0 else self.tilt_min) + ".." + String(self.pan_max if k == 0 else self.tilt_max)
            out += "  torque " + ("on" if self.bus.read_register(id, STS_TORQUE_ENABLE, SIZE_1) != 0 else "off")
            out += "  load " + String(self.bus.read_register(id, STS_PRESENT_LOAD, SIZE_2))
            out += "  " + String(Float64(self.bus.read_register(id, STS_PRESENT_VOLTAGE, SIZE_1)) / 10.0) + " V"
            out += "  " + String(self.bus.read_register(id, STS_PRESENT_TEMPERATURE, SIZE_1)) + " C"
            out += "  status " + String(self.bus.read_register(id, STS_STATUS, SIZE_1)) + "\n"
        return out
