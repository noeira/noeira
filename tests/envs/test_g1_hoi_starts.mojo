"""The frames that an episode of the box task may start at (`envs/g1_hoi/starts.mojo`).

    pixi run -e apple mojo run -I . tests/envs/test_g1_hoi_starts.mojo <the unpacked clip>

Against the original's counts on the clip `sub12_largebox_036_original`
(NablaPO at e5ff5c1). Two kinds of number:

  * what the reference alone decides, which must be the original's exactly:
    261 clear frames, the last of them 260; 2 more frames no deeper in the box
    than 5 mm, 21 than 1 cm, 374 than 3 cm (its `_d_ref_min`, dumped by
    `tools/nablapo/dump_hoi_reference.py`);
  * what the physics decides, which is each engine's own: of those frames the
    original's settle check takes 2 at 5 mm and 284 at 3 cm (263 and 545 start
    frames, its `docs/hoi.md`). Ours takes 1 of the 2, the other being past the
    depth by a millimetre after the steps, and 263 at 3 cm: a number within a
    tenth of the original's is asked for.

Then that each bound of the check refuses something: a check that takes every
frame it is asked about has shown nothing.
"""

from std.sys import argv

from max.gpu.host import DeviceContext

from noeira.envs.g1_hoi.clip import load_hoi_clip
from noeira.envs.g1_hoi.starts import HoiStarts, hoi_start_frames

comptime CLEAR = 261
comptime LAST_CLEAR = 260
comptime ASKED_5MM = 2
comptime ASKED_1CM = 21
comptime ASKED_3CM = 374
comptime TAKEN_3CM = 284  # the original's, with its engine


def check(what: String, ok: Bool) -> Int:
    print("PASS" if ok else "FAIL", what)
    return 0 if ok else 1


def in_order(s: HoiStarts, frames: Int) -> Bool:
    for i in range(len(s.frames)):
        if s.frames[i] < 0 or s.frames[i] >= frames - 2:
            return False
        if i > 0 and s.frames[i] <= s.frames[i - 1]:
            return False
    return True


def worst(s: HoiStarts, taken: Bool) -> List[Float64]:
    """The largest depth and speed among the frames taken, or among those
    refused."""
    var depth = 0.0
    var speed = 0.0
    for i in range(len(s.asked)):
        if s.taken[i] == taken:
            depth = max(depth, s.depth[i])
            speed = max(speed, s.speed[i])
    return [depth, speed]


def main() raises:
    if len(argv()) < 2:
        raise Error("the folder of the unpacked clip, please (clip.mojo)")
    var clip = load_hoi_clip(String(argv()[1]))
    var ctx = DeviceContext()
    var fails = 0

    var clear = hoi_start_frames(ctx, clip, contact=False)
    print("clear:", len(clear.frames), "frames, the last", clear.frames[len(clear.frames) - 1])
    fails += check("the clear frames are the original's", (
        len(clear.frames) == CLEAR and clear.clear == CLEAR
        and clear.frames[CLEAR - 1] == LAST_CLEAR and len(clear.asked) == 0
    ))

    var fine = hoi_start_frames(ctx, clip)
    print("5 mm: asked", len(fine.asked), "taken", fine.settled())
    for i in range(len(fine.asked)):
        print(
            "      frame", fine.asked[i], "depth", fine.depth[i], "m, speed", fine.speed[i],
            "taken" if fine.taken[i] else "refused",
        )
    fails += check("5 mm: the frames asked about are the original's", len(fine.asked) == ASKED_5MM)
    # The original takes both. Here frame 261, 3.4 mm deep in the clip, is 6.2 mm
    # deep after the four steps towards frame 262 (12.6 mm in the clip), and is
    # refused for it.
    var past = True
    for i in range(len(fine.asked)):
        if not fine.taken[i]:
            past = past and (fine.depth[i] > 0.005 or fine.speed[i] > 2.0)
        else:
            past = past and fine.depth[i] <= 0.005 and fine.speed[i] <= 2.0
    fails += check("5 mm: one is taken at least, and one that is not is past a bound", (
        fine.settled() >= 1 and past
    ))

    var demo = hoi_start_frames(ctx, clip, tol=0.03, max_penetration=0.03)
    var kept = worst(demo, True)
    var lost = worst(demo, False)
    var by_depth = 0
    var by_speed = 0
    var broken = 0
    for i in range(len(demo.asked)):
        if demo.depth[i] < 0:
            broken += 1
        elif not demo.taken[i]:
            if demo.depth[i] > 0.03:
                by_depth += 1
            if demo.speed[i] > 2.0:
                by_speed += 1
    print(
        "3 cm: asked", len(demo.asked), "taken", demo.settled(), "of the original's", TAKEN_3CM,
        "| refused for the depth", by_depth, "for the speed", by_speed, "not a number", broken,
    )
    print(
        "      taken: deepest", kept[0], "m, fastest", kept[1],
        "| refused: deepest", lost[0], "m, fastest", lost[1],
    )
    fails += check("3 cm: the frames asked about are the original's", len(demo.asked) == ASKED_3CM)
    fails += check("3 cm: as many are taken as there, to a tenth", (
        10 * demo.settled() >= 9 * TAKEN_3CM and 10 * demo.settled() <= 11 * TAKEN_3CM
    ))
    fails += check("3 cm: no state that is not a number", broken == 0)
    fails += check("3 cm: some frames are refused, and none taken past a bound", (
        by_depth + by_speed >= 2 and kept[0] <= 0.03 and kept[1] <= 2.0
    ))
    fails += check("the frames are in order, each once, none of the last two", (
        in_order(clear, clip.frames) and in_order(fine, clip.frames) and in_order(demo, clip.frames)
    ))
    fails += check("a frame taken at 5 mm is taken at 3 cm", (
        demo.clear == CLEAR and len(demo.frames) == CLEAR + demo.settled() and demo.settled() >= fine.settled()
    ))

    # each bound by itself
    var shallow = hoi_start_frames(ctx, clip, tol=0.03, max_penetration=0.0)
    var slow = hoi_start_frames(ctx, clip, tol=0.03, max_penetration=0.03, max_speed=0.05)
    var none = hoi_start_frames(ctx, clip, tol=0.01, max_penetration=0.03)
    var once = hoi_start_frames(ctx, clip, tol=0.03, max_penetration=0.03, substeps=1)
    print(
        "no depth allowed:", shallow.settled(), " 0.05 of speed:", slow.settled(), " 1 cm in the clip:",
        len(none.asked), "asked,", none.settled(), "taken  one step:", once.settled(),
    )
    fails += check("with no depth allowed, fewer frames", shallow.settled() < demo.settled())
    fails += check("with 0.05 of speed, fewer frames", slow.settled() < demo.settled())
    fails += check("with 1 cm in the clip, the frames asked about are the original's", (
        len(none.asked) == ASKED_1CM and none.settled() <= demo.settled()
    ))
    if fails > 0:
        raise Error(String(fails) + " failures")
    print("ok")
