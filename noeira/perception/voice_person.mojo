# +--------------------------------------------------------------------------+ #
# | Which person in the picture is the one the microphone hears
# +--------------------------------------------------------------------------+ #
"""`person_toward`: among a detector's person boxes, the one whose head lies
nearest a voice's azimuth, and where that head is relative to the head of the
robot.

    var found = detector.result()                           # RfDetrService(["person"]): boxes in the picture's pixels
    var pick = person_toward(found, lens, voice_az, 20.0 * DEG)
    if pick.found:
        var goal = look_at(chain, at.pan_steps, at.tilt_steps, pick.bearing, limits)   # pan AND tilt
    else:
        var goal = turn_to(chain, at.pan_steps, at.tilt_steps, voice_az, limits)       # the voice alone

The microphone gives an azimuth good to a few degrees and no elevation; the
camera gives both, for whoever is in the picture. A person counts only within
`max_gap` of the voice: the one speaking, not the one standing nearest the
middle. Among several within it, the nearest to the voice wins.

`voice_az` and the bearing are `noeira.perception.look_at`'s: radians, to the
LEFT of where the head looks. `lens` is the lens at the picture's size
(`LookLens.of_stream(...).scaled(w, h)`); the frame must be taken with the neck
still, at the reading the goal is computed from.
"""

from noeira.perception.detections import Detection
from noeira.perception.look_at import Bearing, LookLens, azimuth_gap, box_head_pixel, pixel_bearing


@fieldwise_init
struct PersonPick(Copyable, ImplicitlyCopyable, Movable):
    var found: Bool
    var bearing: Bearing
    """Where the chosen person's head is, relative to the robot's head (zero when none was chosen)."""
    var gap: Float64
    """Its azimuth less the voice's, radians (whichever way round)."""
    var score: Float32
    var persons: Int
    """How many boxes were looked at."""
    var nearest_gap: Float64
    """The smallest gap over all boxes, also when none was close enough (-1 without a box): why none was chosen."""


def person_toward(ref dets: List[Detection], lens: LookLens, voice_az: Float64, max_gap: Float64) -> PersonPick:
    var best = -1
    var best_gap = 1.0e9
    var best_b = Bearing(0.0, 0.0)
    for i in range(len(dets)):
        ref b = dets[i].box
        if len(b) < 4:
            continue
        var aim = box_head_pixel(Float64(b[0]), Float64(b[1]), Float64(b[2]), Float64(b[3]))
        var where = pixel_bearing(lens, aim[0], aim[1])
        var gap = azimuth_gap(where.az, voice_az)
        if gap < best_gap or (gap == best_gap and best >= 0 and dets[i].score > dets[best].score):
            best = i
            best_gap = gap
            best_b = where
    if best < 0:
        return PersonPick(False, Bearing(0.0, 0.0), 0.0, 0.0, len(dets), -1.0)
    if best_gap > max_gap:
        return PersonPick(False, Bearing(0.0, 0.0), 0.0, 0.0, len(dets), best_gap)
    return PersonPick(True, best_b, best_gap, dets[best].score, len(dets), best_gap)
