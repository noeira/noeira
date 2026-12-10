"""Calibrate a head's cameras from a recorded tour in which a ChArUco board stands still while the head sweeps.

    tour_calibrate --dir D [--board 5x7] [--square-mm 30] [--square-y-mm S] [--marker-mm 22] [--min-corners 12]
                   [--boot 8]

`--square-y-mm`: a square's side along the board's second direction (the 7 of 5x7) when the print is not square.

Reads the tour's saved frames, prints the report of `noeira/perception/tour_calibration.mojo` (which says what
is solved and what to distrust) and writes `D/pair_calibration.json` and `D/board_poses.csv`. Changes nothing
else. `tools/perception/tour_calibrate_ui.mojo` records such a tour with the board on screen and runs the same
solver from a button.
"""

from std.sys import argv

from noeira.perception.tour_calibration import (
    GRID_X, GRID_Y, BoardSpec, Coverage, Sight, calibrate_from_sights, detect_tour, usable_frames, write_calibration,
)
from noeira.perception.tour_log import read_tour


def opt(args: List[String], name: String, default: String) -> String:
    for i in range(len(args)):
        if args[i] == name and i + 1 < len(args):
            return args[i + 1].copy()
    return default.copy()


def main() raises:
    var raw = argv()
    var args = List[String]()
    for i in range(1, len(raw)):
        args.append(String(raw[i]))
    var dir = opt(args, "--dir", "")
    if dir.byte_length() == 0:
        raise Error("tour_calibrate: --dir is required (see the file's header)")
    var shape = opt(args, "--board", "5x7")
    var parts = shape.split("x")
    var square_mm = opt(args, "--square-mm", "30")
    var spec = BoardSpec(
        Int(String(parts[0])), Int(String(parts[1])), Float64(square_mm) / 1000.0,
        Float64(opt(args, "--marker-mm", "22")) / 1000.0, Float64(opt(args, "--square-y-mm", square_mm)) / 1000.0,
    )
    var min_corners = Int(opt(args, "--min-corners", "12"))
    var boot = Int(opt(args, "--boot", "8"))

    var tour = read_tour(dir)
    print("board " + shape + ", squares " + String(spec.square_m * 1000.0) + " mm (" + String(spec.square_y_m * 1000.0) + " along the second direction), markers " + String(spec.marker_m * 1000.0) + " mm; "
          + String(len(tour.frames)) + " frames in " + String(len(tour.placements)) + " placements")
    var looked = usable_frames(tour)
    var sights = List[List[Sight]]()
    for s in range(len(tour.session.streams)):
        var cover = Coverage(tour.session.streams[s].width, tour.session.streams[s].height)
        var found = detect_tour(tour, s, spec, min_corners, cover)
        print(
            "  " + tour.session.streams[s].name + ": the board in " + String(len(found)) + " of " + String(looked) + " frames; corners in "
            + String(cover.filled()) + " of " + String(GRID_X * GRID_Y) + " cells of the image, " + String(cover.edge()) + " of "
            + String(2 * GRID_X + 2 * GRID_Y - 4) + " at its edge"
        )
        print(cover.map(), end="")
        sights.append(found^)
    var cal = calibrate_from_sights(tour, sights, spec.square_m, boot, spec.square_y_m)
    for i in range(len(cal.lines)):
        print(cal.lines[i])
    write_calibration(dir, cal)
    print("\nwrote " + dir + "/pair_calibration.json and board_poses.csv")
