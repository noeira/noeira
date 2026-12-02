"""P2 with a DEPTH CAMERA as the only localisation sensor.

    pixi run mojo run -I . tests/perception/test_localise_depth.mojo

`test_localise`'s gate with the 16-ring replaced by a D435-class camera at the
G1's head (`depth_loc_rig`): the robot carried for 90 s through the public
room, scans at 2.5 Hz, odometry seeds 100-102 of `legged_good` and
`legged_poor`, a frozen prior map from the camera's own tour.

THE RULE UNDER TEST (`slam.mojo`, `occupancy.limit_hit_range`): the prior map
takes the camera's returns within `range_for_sigma(sigma of the likelihood
field)` only; farther returns only clear.

ASSERTED, for both odometry specs, with that map:
  - mean RMS position error < 6 cm, worst < 15 cm, worst heading error < 3 deg
    (measured 2026-12-02: 3.4 / 8.2 / 1.3 and 3.6 / 9.9 / 1.8; the bench, with
    another draw of the camera's noise in the map, 3.6 / 10.8 / 1.6 and
    3.7 / 10.3 / 1.8);
  - dead reckoning alone is at least 2x worse in RMS (9.6 and 56 cm), or the
    test is not exercising the correction.
AND THE RULE MATTERS: the same tour with every return in the map is at least
1.5x worse in RMS (measured ~7 cm) — if it is not, the gate has stopped
telling the two maps apart.

THE MATCHER A DEPTH CAMERA WANTS (`slam.mojo`: `prefer_prior = 0.05`,
`score_min = 0.6`) is asserted on the same scans: it is what a furnished
room needs, and here it must cost little — RMS < 7 cm, worst < 22 cm, heading
< 6.5 deg (measured 2.8 / 8.4 / 2.0 with `legged_good`, 4.9 / 16.4 / 4.7 with
`legged_poor`), and no worse than the default with `legged_good`.

⚠ THE ROBOT IS CARRIED (no gait), the odometry errors are a model, and the
bounds are 2 to 4 times the lidar's (`test_localise`: 5 cm / 15 cm over 30 s
at 10 Hz, measured ~1 cm): a narrow camera localises worse than a 360 deg
lidar, and this gate does not pretend otherwise.
"""

from std.testing import assert_true, TestSuite

from noeira.perception import load_odometry_spec
from depth_loc_rig import Rig, tour, record, over_seeds, cells


def test_localise_with_a_depth_camera_in_its_own_near_range_map() raises:
    var rig = Rig("noeira/perception/zoo/d435_class_424x240.depth")
    var zr = rig.depth.range_for_sigma(0.05)
    var none: List[Float64] = [0.0]
    var tape = record(rig, False, False, none)
    var near = tour(rig, False, False, none, 8, 6, zr)
    var every = tour(rig, False, False, none, 8, 6)
    print("  prior map cells: returns within", zr, "m:", cells(near), "| every return:", cells(every))
    assert_true(cells(near) < cells(every), "the range limit removed nothing from the map")
    var specs: List[String] = ["legged_good", "legged_poor"]
    for si in range(len(specs)):
        var spec = load_odometry_spec("noeira/perception/zoo/" + specs[si] + ".odom")
        var dr = over_seeds(tape, near, spec, 0)
        var lo = over_seeds(tape, near, spec, 20)
        var bad = over_seeds(tape, every, spec, 20)
        print("  ", specs[si], "| dead reckoning RMS", dr.rms, "m | near-range map: RMS", lo.rms, "m, worst", lo.worst,
              "m, yaw", lo.worst_yaw, "deg, matched", lo.matched, "/", lo.scans, "| every-return map: RMS", bad.rms,
              "m, worst", bad.worst, "m")
        assert_true(lo.rms < 0.06 and lo.worst < 0.15 and lo.worst_yaw < 3.0,
                    specs[si] + ": localised RMS " + String(lo.rms) + " worst " + String(lo.worst)
                    + " yaw " + String(lo.worst_yaw))
        assert_true(dr.rms > 2.0 * lo.rms, specs[si] + ": dead reckoning is not 2x worse; the gate is vacuous")
        assert_true(bad.rms > 1.5 * lo.rms,
                    specs[si] + ": the every-return map is not worse; the gate no longer tests the rule")
        var dc = over_seeds(tape, near, spec, 20, 0.05, 1500, 0.6)
        print("     with prefer_prior 0.05, score_min 0.6: RMS", dc.rms, "m, worst", dc.worst, "m, yaw", dc.worst_yaw,
              "deg, matched", dc.matched, "/", dc.scans)
        assert_true(dc.rms < 0.07 and dc.worst < 0.22 and dc.worst_yaw < 6.5,
                    specs[si] + ": the depth camera's matcher: RMS " + String(dc.rms) + " worst " + String(dc.worst)
                    + " yaw " + String(dc.worst_yaw))
        if si == 0:
            assert_true(dc.rms < lo.rms, "legged_good: the depth camera's matcher is worse than the default here")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
