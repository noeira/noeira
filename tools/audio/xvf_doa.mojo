"""Where the voice comes from, as the reSpeaker XVF3800 says: one line per stretch of speech.

    pixi run mojo run -I . tools/audio/xvf_doa.mojo [--seconds 120] [--every-ms 50] [--raw]

The array is read every `--every-ms` (`noeira.audio.xvf3800`): `DOA_VALUE` (the LED ring's direction, with a
"speech" flag), and the four beams' azimuths and speech energies (`AEC_AZIMUTH_VALUES`, `AEC_SPENERGY_VALUES`:
focused 1, focused 2, free-running, auto-selected). A stretch is the samples between two silences of 0.5 s or
more (silence = no beam with speech energy and no speech flag). For each stretch and each of the ring, the
free-running beam and the auto-selected beam it prints the median over the first 300 ms and over all of it
(samples where that beam has speech energy), and how far the samples spread (the half-width holding 80 % of them,
on the circle). `--raw` prints every sample too.

Runs beside the head demo: the array streams its audio to the sound card meanwhile, and no motor is moved.
"""

from std.math import atan2, cos, isnan, pi, sin
from std.sys import argv
from std.time import perf_counter_ns, sleep

from noeira.audio.xvf3800 import Xvf3800


def _flag(name: String, default: String) -> String:
    var a = argv()
    for i in range(len(a) - 1):
        if String(a[i]) == name:
            return String(a[i + 1])
    return default


def _has(name: String) -> Bool:
    for a in argv():
        if String(a) == name:
            return True
    return False


def _wrap(d: Float64) -> Float64:
    """Degrees into (-180, 180]."""
    var x = d
    while x > 180.0:
        x -= 360.0
    while x <= -180.0:
        x += 360.0
    return x


def circ_median(ref v: List[Float64]) -> Float64:
    """The circular median in degrees (0..360): the sample whose summed angular distance to the others is
    least."""
    var best = 0.0
    var best_cost = 1e30
    for i in range(len(v)):
        var c = 0.0
        for j in range(len(v)):
            c += abs(_wrap(v[j] - v[i]))
        if c < best_cost:
            best_cost = c
            best = v[i]
    return best


def spread80(ref v: List[Float64], m: Float64) -> Float64:
    """Half-width (degrees) around `m` that holds 80 % of the samples."""
    var d = List[Float64]()
    for x in v:
        d.append(abs(_wrap(x - m)))
    sort(d)
    if len(d) == 0:
        return 0.0
    return d[min(len(d) - 1, Int(0.8 * Float64(len(d))))]


struct Track(Copyable, Movable):
    var name: String
    var v: List[Float64]
    var t: List[Float64]

    def __init__(out self, var name: String):
        self.name = name^
        self.v = List[Float64]()
        self.t = List[Float64]()

    def add(mut self, v: Float64, t: Float64):
        self.v.append(v)
        self.t.append(t)

    def text(self, t0: Float64) -> String:
        if len(self.v) == 0:
            return self.name + " -"
        var head = List[Float64]()
        for i in range(len(self.v)):
            if self.t[i] - t0 <= 0.3:
                head.append(self.v[i])
        var m = circ_median(self.v)
        return (self.name + " " + (String(Int(circ_median(head))) if len(head) > 0 else String("-")) + "° first 0.3 s, "
                + String(Int(m)) + "° all ±" + String(Int(spread80(self.v, m))) + "° n " + String(len(self.v)))


def _deg(r: Float64) -> Float64:
    var d = r * 180.0 / pi
    while d < 0.0:
        d += 360.0
    while d >= 360.0:
        d -= 360.0
    return d


def main() raises:
    var seconds = Float64(_flag("--seconds", "120"))
    var every = Float64(_flag("--every-ms", "50")) / 1000.0
    var raw = _has("--raw")
    var mic = Xvf3800()
    print("[xvf3800] firmware", mic.version(), "| fixed beams", "ON" if mic.fixed_beams_on() else "off",
          "| reading every", Int(every * 1000), "ms for", Int(seconds), "s")
    var start = perf_counter_ns()
    var ring = Track(String("ring"))
    var free = Track(String("| free"))
    var auto = Track(String("| auto"))
    var in_speech = False
    var t_first = 0.0
    var t_last = 0.0
    var worst_ms = 0.0
    while True:
        var t = Float64(perf_counter_ns() - start) / 1e9
        if t > seconds:
            break
        var q0 = perf_counter_ns()
        var d = mic.doa()
        var az = mic.aec_azimuths()
        var en = mic.aec_speech_energy()
        worst_ms = max(worst_ms, Float64(perf_counter_ns() - q0) / 1e6)
        var heard = d[1] or en[2] > 0.0 or en[3] > 0.0
        if raw:
            print("  ", round(t, 2), "s ring", d[0], "speech" if d[1] else "-", "| az f1", Int(_deg(az[0])), "f2",
                  Int(_deg(az[1])), "free", Int(_deg(az[2])), "auto", Int(_deg(az[3])), "| energy", round(en[0], 3),
                  round(en[1], 3), round(en[2], 3), round(en[3], 3))
        if heard:
            if not in_speech:
                in_speech = True
                t_first = t
                ring = Track(String("ring"))
                free = Track(String("| free"))
                auto = Track(String("| auto"))
            t_last = t
            if d[1]:
                ring.add(Float64(d[0]), t)
            if en[2] > 0.0 and not isnan(az[2]):
                free.add(_deg(az[2]), t)
            if en[3] > 0.0 and not isnan(az[3]):
                auto.add(_deg(az[3]), t)
        elif in_speech and t - t_last >= 0.5:
            in_speech = False
            if t_last - t_first >= 0.2:
                print("[doa]", round(t_first, 1), "s,", round(t_last - t_first, 2), "s:", ring.text(t_first),
                      free.text(t_first), auto.text(t_first))
        sleep(every)
    if in_speech and t_last - t_first >= 0.2:
        print("[doa]", round(t_first, 1), "s,", round(t_last - t_first, 2), "s:", ring.text(t_first),
              free.text(t_first), auto.text(t_first))
    print("[xvf3800] slowest read set:", round(worst_ms, 2), "ms")
