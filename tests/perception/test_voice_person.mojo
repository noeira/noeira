"""`person_toward`: the person box nearest a voice's azimuth, within a gap.

    pixi run mojo run -I . tests/perception/test_voice_person.mojo      (CPU, no device, instant)

An ideal pinhole 640 x 480 with f = 320: a pixel's azimuth is atan((cx - u) / f), to the left positive.
"""

from std.math import atan
from std.sys import exit

from noeira.perception.detections import Detection
from noeira.perception.look_at import DEG, LookLens
from noeira.perception.voice_person import person_toward


def check(mut fails: Int, ok: Bool, what: String):
    if ok:
        print("  ok  :", what)
    else:
        print("  FAIL:", what)
        fails += 1


def person(x0: Float32, y0: Float32, x1: Float32, y1: Float32, score: Float32 = 0.9) -> Detection:
    var box: List[Float32] = [x0, y0, x1, y1]
    return Detection(0, score, box^, List[UInt8](), 480, 640)


def main() raises:
    var fails = 0
    var lens = LookLens.pinhole(320.0, 320.0, 319.5, 239.5, 640, 480)

    # one person left of centre (head at u = 159.5: 26.6° left), one right (u = 479.5: 26.6° right)
    var dets = List[Detection]()
    dets.append(person(119.5, 100.0, 199.5, 400.0))
    dets.append(person(439.5, 100.0, 519.5, 400.0, 0.95))
    var want = atan(160.0 / 320.0)

    print("1. the voice on the left picks the left person")
    var p = person_toward(dets, lens, 20.0 * DEG, 20.0 * DEG)
    check(fails, p.found and abs(p.bearing.az - want) < 1e-6, "az " + String(p.bearing.az / DEG))
    check(fails, p.persons == 2 and abs(p.gap - (want - 20.0 * DEG)) < 1e-6, "gap " + String(p.gap / DEG))
    # the head is the middle of the top fifth: v = 100 + 300 * 0.1 = 130, above the centre
    check(fails, p.bearing.el > 0.0, "the head is above the middle: el " + String(p.bearing.el / DEG))

    print("2. the voice on the right picks the right person")
    var q = person_toward(dets, lens, -30.0 * DEG, 20.0 * DEG)
    check(fails, q.found and abs(q.bearing.az + want) < 1e-6, "az " + String(q.bearing.az / DEG))

    print("3. nobody within the gap")
    var r = person_toward(dets, lens, 70.0 * DEG, 20.0 * DEG)
    check(fails, not r.found and abs(r.nearest_gap - (70.0 * DEG - want)) < 1e-6,
          "none; nearest " + String(r.nearest_gap / DEG) + "°")

    print("4. no box")
    var none = List[Detection]()
    var s = person_toward(none, lens, 0.0, 20.0 * DEG)
    check(fails, not s.found and s.persons == 0 and s.nearest_gap < 0.0, "none, no box")

    print("ALL PASS" if fails == 0 else String(fails) + " FAILED")
    if fails != 0:
        exit(1)
