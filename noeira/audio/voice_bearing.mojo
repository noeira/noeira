# +--------------------------------------------------------------------------+ #
# | Where an utterance came from, relative to the head
# +--------------------------------------------------------------------------+ #
"""`VoiceBearing`: the direction a person spoke from, relative to the head
(degrees, positive to its LEFT, 0 straight ahead), from the reSpeaker
XVF3800's free-running beam around the start of the utterance.

    var vb = VoiceBearing()                      # the head's array: 298° = straight ahead, counted clockwise
    # every ~50 ms, while the robot is silent and the neck still:
    vb.add(t_ns, az[2], en[2])                   # mic.aec_azimuths(), mic.aec_speech_energy(): the free beam
    # the VAD opened an utterance at t_open:
    var b = vb.around(t_open)                    # Optional[VoiceDirection]: median, spread, samples

WHY THE FREE-RUNNING BEAM, AROUND THE START. On the head (guided measurement,
2026-12-04: six positions, 6 s of speech each) the free beam's first 300 ms
of speech already gave the direction within 1-2° of its 6-second median, at
every position. The focused beams and `DOA_VALUE` follow it only once they
have moved: in a first, unguided measurement they stayed at 56° while the
person walked around the head.

THE HEAD'S ARRAY (the guided measurement; positions by eye):

| Where the person stood | Array reading | Head-relative (left +) |
|---|---|---|
| in front, 1.5 m | 298° | 0° |
| left, side | 212° | +86° |
| behind | 110° | +188° (= -172°) |
| right, side | 29° | -91° |
| front-left diagonal | 259° | +39° |
| in front, 2.5 m | 297° | +1° |

So `head = wrap(298 - reading)`: the array counts clockwise seen from above.

`around(t)` keeps the samples with speech energy from `before_s` before the
VAD opened (the VAD opens late: it waits for enough voiced frames) to
`after_s` after it, and needs `min_samples` of them. The direction is that of
the LARGEST GROUP of samples within `group_deg` of one another, with the share
of the samples it holds: a room is rarely quiet around one voice.

WHY A GROUP AND NOT THE SPREAD OF ALL SAMPLES (2026-12-05, a room with
children talking behind a door): four utterances out of six were refused on a
spread of ±30-165°, the robot silent 0.9-16 s before each. Their samples were
two directions, not noise: the children at -135..-157° just before the
person spoke, then the person at +56..+68°; or the person at +30° for five
samples, then a drift to +60..+83°. The largest group gave the person each
time (+30°, +59°, +68°).

⚠ SAMPLE ONLY WHILE THE ROBOT IS SILENT AND THE NECK STILL: the loudspeaker
and the servos are inches from the array. The caller decides; `clear` drops
what was added meanwhile.
"""

from std.math import isnan, pi
from std.collections import Optional

comptime HEAD_ARRAY_ZERO_DEG: Float64 = 298.0
"""The head's XVF3800 reading for a voice straight ahead (guided measurement, 2026-12-04)."""


def wrap_deg(d: Float64) -> Float64:
    """Degrees into (-180, 180]."""
    var x = d
    while x > 180.0:
        x -= 360.0
    while x <= -180.0:
        x += 360.0
    return x


def circular_median_deg(ref v: List[Float64]) -> Float64:
    """The sample whose summed angular distance to the others is least (degrees, as given)."""
    var best = 0.0
    var best_cost = 1e30
    for i in range(len(v)):
        var c = 0.0
        for j in range(len(v)):
            c += abs(wrap_deg(v[j] - v[i]))
        if c < best_cost:
            best_cost = c
            best = v[i]
    return best


@fieldwise_init
struct VoiceDirection(Copyable, ImplicitlyCopyable, Movable):
    var degrees: Float64
    """Relative to the head, positive to its left, in (-180, 180]."""
    var spread: Float64
    """Half-width (degrees) around it holding 80 % of ALL the samples."""
    var samples: Int
    """The samples in the group."""
    var share: Float64
    """The group's samples over all the samples in the window."""


struct VoiceBearing(Movable):
    var zero_deg: Float64
    """The array's reading for straight ahead."""
    var clockwise: Bool
    """The array counts clockwise seen from above (the head's does)."""
    var before_s: Float64
    var after_s: Float64
    var min_samples: Int
    var group_deg: Float64
    """Samples within this of the group's centre sample belong to it."""
    var keep_s: Float64
    """Samples older than this are dropped."""
    var t: List[Int]
    var deg: List[Float64]
    """Head-relative, left +."""

    def __init__(out self, zero_deg: Float64 = HEAD_ARRAY_ZERO_DEG, clockwise: Bool = True, before_s: Float64 = 0.3,
                 after_s: Float64 = 0.3, min_samples: Int = 3, group_deg: Float64 = 10.0):
        self.zero_deg = zero_deg
        self.clockwise = clockwise
        self.before_s = before_s
        self.after_s = after_s
        self.min_samples = min_samples
        self.group_deg = group_deg
        self.keep_s = 3.0
        self.t = List[Int]()
        self.deg = List[Float64]()

    def head_degrees(self, reading_deg: Float64) -> Float64:
        """An array reading (degrees) as a head-relative direction, left +."""
        return wrap_deg(self.zero_deg - reading_deg) if self.clockwise else wrap_deg(reading_deg - self.zero_deg)

    def add(mut self, t_ns: Int, azimuth_rad: Float64, energy: Float64):
        """One reading of the free-running beam; kept only when it holds speech."""
        var cut = t_ns - Int(self.keep_s * 1e9)
        var k = 0
        while k < len(self.t) and self.t[k] < cut:
            k += 1
        if k > 0:
            var t2 = List[Int]()
            var d2 = List[Float64]()
            for i in range(k, len(self.t)):
                t2.append(self.t[i])
                d2.append(self.deg[i])
            self.t = t2^
            self.deg = d2^
        if energy <= 0.0 or isnan(azimuth_rad):
            return
        self.t.append(t_ns)
        self.deg.append(self.head_degrees(azimuth_rad * 180.0 / pi))

    def clear(mut self):
        self.t.clear()
        self.deg.clear()

    def complete(self, t_open_ns: Int, now_ns: Int) -> Bool:
        """The window after `t_open_ns` is over."""
        return now_ns >= t_open_ns + Int(self.after_s * 1e9)

    def around(self, t_open_ns: Int) -> Optional[VoiceDirection]:
        """The direction of the utterance the VAD opened at `t_open_ns`, or None with too few samples."""
        var lo = t_open_ns - Int(self.before_s * 1e9)
        var hi = t_open_ns + Int(self.after_s * 1e9)
        var v = List[Float64]()
        for i in range(len(self.t)):
            if self.t[i] >= lo and self.t[i] <= hi:
                v.append(self.deg[i])
        if len(v) < self.min_samples:
            return None
        # the largest group: the sample with the most others within `group_deg` (ties: the tighter one)
        var centre = 0
        var most = -1
        var tight = 1e30
        for i in range(len(v)):
            var n = 0
            var c = 0.0
            for j in range(len(v)):
                var g = abs(wrap_deg(v[j] - v[i]))
                if g <= self.group_deg:
                    n += 1
                    c += g
            if n > most or (n == most and c < tight):
                most = n
                tight = c
                centre = i
        var group = List[Float64]()
        for x in v:
            if abs(wrap_deg(x - v[centre])) <= self.group_deg:
                group.append(x)
        var m = circular_median_deg(group)
        var d = List[Float64]()
        for x in v:
            d.append(abs(wrap_deg(x - m)))
        sort(d)
        return VoiceDirection(m, d[min(len(d) - 1, Int(0.8 * Float64(len(d))))], len(group),
                              Float64(len(group)) / Float64(len(v)))
