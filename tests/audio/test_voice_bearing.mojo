"""`VoiceBearing`: an array reading as a head-relative direction, and an utterance's median around its start.

    pixi run mojo run -I . tests/audio/test_voice_bearing.mojo      (CPU, no device, instant)
"""

from std.math import nan, pi
from std.sys import exit

from noeira.audio.voice_bearing import VoiceBearing, wrap_deg, circular_median_deg


def check(mut fails: Int, ok: Bool, what: String):
    if ok:
        print("  ok  :", what)
    else:
        print("  FAIL:", what)
        fails += 1


def rad(d: Float64) -> Float64:
    return d * pi / 180.0


def main() raises:
    var fails = 0
    var vb = VoiceBearing()

    print("1. the head's measured positions")
    check(fails, abs(vb.head_degrees(298.0)) < 1e-9, "298 = straight ahead")
    check(fails, abs(vb.head_degrees(212.0) - 86.0) < 1e-9, "212 = 86 to the left")
    check(fails, abs(vb.head_degrees(29.0) + 91.0) < 1e-9, "29 = 91 to the right")
    check(fails, abs(vb.head_degrees(110.0) + 172.0) < 1e-9, "110 = behind (-172)")
    check(fails, abs(vb.head_degrees(259.0) - 39.0) < 1e-9, "259 = 39 to the left")
    check(fails, abs(wrap_deg(540.0) - 180.0) < 1e-9 and abs(wrap_deg(-190.0) - 170.0) < 1e-9, "wrap")

    print("2. the median across 0 / 360")
    var v: List[Float64] = [358.0, 359.0, 1.0, 2.0, 180.0]
    var m = circular_median_deg(v)
    check(fails, m == 359.0 or m == 1.0, "a cluster across north wins over one outlier: " + String(m))

    print("3. an utterance around the VAD's opening")
    var s = 1_000_000_000
    var t_open = 10 * s
    # silence then the person at 212 (left), then the robot itself at 298 long after
    for k in range(40):
        var t = 8 * s + k * 50_000_000          # 8.0 .. 9.95 s: no speech energy
        vb.add(t, rad(298.0), 0.0)
    for k in range(12):
        var t = t_open - 300_000_000 + k * 50_000_000   # 9.7 .. 10.25 s: speech from 212
        vb.add(t, rad(212.0 + Float64(k % 3) - 1.0), 5000.0)
    vb.add(t_open + 100_000_000, nan[DType.float64](), 5000.0)
    for k in range(10):
        vb.add(t_open + 2 * s + k * 50_000_000, rad(40.0), 9000.0)   # later, elsewhere: outside the window
    var d = vb.around(t_open)
    check(fails, Bool(d), "a direction")
    if d:
        check(fails, abs(d.value().degrees - 86.0) <= 1.0 and d.value().spread <= 1.0 and d.value().samples == 12
              and d.value().share == 1.0,
              "86° left, ±" + String(d.value().spread) + ", " + String(d.value().samples) + " samples")
    check(fails, not vb.complete(t_open, t_open + 200_000_000) and vb.complete(t_open, t_open + 300_000_000),
          "complete 0.3 s after the opening")

    print("4. two voices: the largest group (the head's log of 2026-12-05)")
    var mix = VoiceBearing()
    var t1 = 50 * s
    # children behind the door (array 298 + 140 = 78 -> head -140), then the person at +59 (array 239)
    var before: List[Float64] = [433.0, 435.0, 433.0, 433.0, 430.0]
    var after: List[Float64] = [242.0, 242.0, 239.0, 266.0, 235.0, 232.0, 240.0, 241.0, 271.0]
    for k in range(len(before)):
        mix.add(t1 - 370_000_000 + k * 55_000_000, rad(before[k]), 100.0)
    for k in range(len(after)):
        mix.add(t1 - 90_000_000 + k * 55_000_000, rad(after[k]), 100.0)
    var dm = mix.around(t1)
    check(fails, Bool(dm), "a direction")
    if dm:
        var g = dm.value()
        check(fails, abs(g.degrees - 58.0) <= 2.0 and g.samples == 7 and abs(g.share - 7.0 / 11.0) < 1e-9,
              String(g.degrees) + "°, " + String(g.samples) + " of 11 in the window, share " + String(g.share)
              + ", spread of all ±" + String(g.spread))

    print("5. too few samples, and old ones dropped")
    var few = VoiceBearing()
    few.add(t_open, rad(212.0), 1.0)
    few.add(t_open + 50_000_000, rad(212.0), 1.0)
    check(fails, not few.around(t_open), "two samples are not enough")
    few.add(t_open + 10 * s, rad(212.0), 1.0)
    check(fails, len(few.t) == 1, "samples older than 3 s are dropped: " + String(len(few.t)))
    few.clear()
    check(fails, len(few.t) == 0, "clear")

    print("ALL PASS" if fails == 0 else String(fails) + " FAILED")
    if fails != 0:
        exit(1)
