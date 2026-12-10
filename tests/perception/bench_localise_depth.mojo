"""Localisation from a DEPTH CAMERA alone: what breaks it, and what repairs it.

    pixi run mojo run -I . tests/perception/bench_localise_depth.mojo

A bench, not a gate: it prints tables (`test_localise_depth` asserts what it
settled). The setting is `depth_loc_rig`'s: the public room, the robot carried
for 90 s, a frozen prior map, a D435-class camera at the G1's head, 2.5 Hz,
three odometry seeds per row.

WHAT IT VARIES
  the PRIOR MAP   the 16-ring's; the camera's own tour with every return; the
                  same tour without noise; tours whose far returns only clear
                  (`perception.limit_hit_range`), at two ranges, two densities
  the MATCH       `prefer_prior`; only the scan's near points (`near_tape`)
  the SENSOR      three images per scan at -60, 0, +60 deg (a neck that pans)

WHAT IT FOUND (2026-12-02, d435_class_424x240, RMS over the path)
  - with every return in the map the estimate sits ~7 cm off whatever the
    odometry (worst 14-15 cm); without noise in the map 2.2-2.6 cm: the map's
    noise, not its coverage. A denser tour with every return is no better (7.3).
  - returns within `range_for_sigma(0.05)` = 2.6 m only: 3.5-3.7 cm, worst
    8-11 cm, the level of the same scans in the 16-ring's map (3.7-3.9).
    Within 3.7 m: 6.6 cm. Twice the stops within 2.6 m: 4.1-4.3 cm.
  - matching only a scan's near points: 14 cm, worst 78 cm. The far points are
    the walls.
  - `prefer_prior` gains with good odometry and costs with poor in this room
    (see `localise.mojo`); a pan gains a tenth (3.1-3.3 cm) and a fifth of the
    worst case with good odometry.

⚠ THIS ROOM IS OPEN AND SMALL: six stops put every wall within 2.6 m of the
tour, and no view is a single piece of furniture. In a furnished room the
ranking changes: `prefer_prior` is what stops the divergences (`slam.mojo`).
"""

from std.math import pi

from noeira.perception import OdometrySpec, load_odometry_spec
from depth_loc_rig import Rig, Tape, Run, tour, record, near_tape, over_seeds, cells, steps, LAPS


def _cm(x: Float64) -> String:
    var v = Int(x * 1000.0 + 0.5)
    return String(v // 10) + "." + String(v % 10)


def _row(name: String, r: Run):
    print("    ", name, "| RMS", _cm(r.rms), "cm | worst", _cm(r.worst), "cm | yaw", _cm(r.worst_yaw / 100.0),
          "deg | matched", r.matched, "/", r.scans)


def _block(title: String, tape: Tape, prior: List[Bool], specs: List[OdometrySpec], tols: List[Float64]) raises:
    var on: List[String] = ["ideal", "good ", "poor "]
    print("  ", title, "|", cells(prior), "occupied cells")
    for ti in range(len(tols)):
        for oi in range(3):
            _row(String("prefer ") + String(tols[ti]) + " | " + on[oi],
                 over_seeds(tape, prior, specs[oi], 20, tols[ti]))


def main() raises:
    var rig = Rig("noeira/perception/zoo/d435_class_424x240.depth")
    var zr = rig.depth.range_for_sigma(0.05)
    var zr2 = rig.depth.range_for_sigma(0.10)
    print("camera:", rig.depth.name, "| hfov", rig.depth.hfov_deg(), "deg |", LAPS, "laps,", steps() * 2 // 100,
          "s | sigma_z = 5 cm at", zr, "m, 10 cm at", zr2, "m")
    var specs = List[OdometrySpec]()
    specs.append(OdometrySpec())
    specs.append(load_odometry_spec("noeira/perception/zoo/legged_good.odom"))
    specs.append(load_odometry_spec("noeira/perception/zoo/legged_poor.odom"))
    var none: List[Float64] = [0.0]
    var off: List[Float64] = [0.0]
    var both: List[Float64] = [0.0, 0.02]

    var lprior = tour(rig, True, False, none, 4)
    var ltape = record(rig, True, False, none)
    print("dead reckoning (no scans)")
    _row("good", over_seeds(ltape, lprior, specs[1], 0))
    _row("poor", over_seeds(ltape, lprior, specs[2], 0))
    print("16-ring @ head, 2.5 Hz")
    _block("its own map", ltape, lprior, specs, both)

    var tape = record(rig, False, False, none)
    var gated = tour(rig, False, False, none, 8, 6, zr)
    print("depth camera: the G1's head camera (44 deg down), 2.5 Hz; the PRIOR MAP varies")
    _block("the 16-ring's map", tape, lprior, specs, off)
    _block("its own tour, 6 stops x 4 headings, every return", tape, tour(rig, False, False, none, 4), specs, both)
    _block("the same tour by a NOISELESS camera", tape, tour(rig, False, False, none, 4, 6, 0.0, True), specs, off)
    _block("12 stops x 8 headings, every return", tape, tour(rig, False, False, none, 8, 12), specs, off)
    _block("6 stops x 8 headings, returns within 2.6 m (sigma 5 cm)", tape, gated, specs, both)
    _block("12 stops x 8 headings, returns within 2.6 m", tape, tour(rig, False, False, none, 8, 12, zr), specs, off)
    _block("12 stops x 8 headings, returns within 3.7 m (sigma 10 cm)", tape,
           tour(rig, False, False, none, 8, 12, zr2), specs, off)
    print("the same camera, the 2.6 m map; the MATCH takes only the scan's points within 2.6 m")
    _block("near points only", near_tape(tape, zr), gated, specs, off)

    var pan3: List[Float64] = [-60.0 * pi / 180.0, 0.0, 60.0 * pi / 180.0]
    var ptape = record(rig, False, False, pan3)
    print("depth camera with a pan: three images per scan (-60, 0, +60 deg)")
    _block("6 stops x 8 headings, returns within 2.6 m, mapped with the pan", ptape,
           tour(rig, False, False, pan3, 8, 6, zr), specs, both)
