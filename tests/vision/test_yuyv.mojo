"""`noeira.vision.yuyv` against OpenCV's `COLOR_YUV2BGR_YUYV`, bit for bit.

The expected hashes and values were printed by `tools/vision/dump_yuyv_reference.py` (cv2 5.0.0), which builds
the same input bytes with the same small generator.

    pixi run mojo run -I . tests/vision/test_yuyv.mojo
"""

from std.testing import assert_equal, assert_true, assert_raises, TestSuite

from noeira.vision.yuyv import yuyv_to_bgr


def lcg_bytes(n: Int, seed: Int) -> List[UInt8]:
    var out = List[UInt8](length=n, fill=0)
    var x = seed
    for i in range(n):
        x = (x * 1103515245 + 12345) & 0x7FFFFFFF
        out[i] = UInt8((x >> 16) & 255)
    return out^


def fnv1a(data: List[UInt8]) -> UInt64:
    var h = UInt64(0xCBF29CE484222325)
    for i in range(len(data)):
        h = (h ^ UInt64(data[i])) * UInt64(0x100000001B3)
    return h


def edge_cases() -> List[UInt8]:
    """7 rows of 256 pixels: every Y against the extreme and the neutral chroma values."""
    var us = [0, 0, 255, 255, 128, 16, 240]
    var vs = [0, 255, 0, 255, 128, 240, 16]
    var out = List[UInt8](length=7 * 256 * 2, fill=0)
    for r in range(7):
        for x in range(256):
            out[(r * 256 + x) * 2] = UInt8(x)
            out[(r * 256 + x) * 2 + 1] = UInt8(us[r]) if x % 2 == 0 else UInt8(vs[r])
    return out^


def test_random_frame_is_opencvs_bgr() raises:
    var src = lcg_bytes(64 * 48 * 2, 20261209)
    var bgr = List[UInt8]()
    yuyv_to_bgr(src, 64, 48, bgr)
    assert_equal(len(bgr), 64 * 48 * 3)
    var first = [185, 0, 11, 255, 67, 117]
    var last = [155, 71, 0, 196, 113, 0]
    for i in range(6):
        assert_equal(Int(bgr[i]), first[i])
        assert_equal(Int(bgr[len(bgr) - 6 + i]), last[i])
    assert_equal(fnv1a(bgr), UInt64(13431721353702403573))


def test_random_frame_is_opencvs_rgb() raises:
    var src = lcg_bytes(64 * 48 * 2, 20261209)
    var rgb = List[UInt8]()
    yuyv_to_bgr(src, 64, 48, rgb, rgb=True)
    assert_equal(fnv1a(rgb), UInt64(2648120261223778697))
    # and it is the BGR picture with the two ends of each pixel exchanged
    var bgr = List[UInt8]()
    yuyv_to_bgr(src, 64, 48, bgr)
    for i in range(64 * 48):
        assert_equal(rgb[3 * i], bgr[3 * i + 2])
        assert_equal(rgb[3 * i + 1], bgr[3 * i + 1])
        assert_equal(rgb[3 * i + 2], bgr[3 * i])


def test_both_clamps_are_opencvs() raises:
    var src = edge_cases()
    var bgr = List[UInt8]()
    yuyv_to_bgr(src, 256, 7, bgr)
    assert_equal(fnv1a(bgr), UInt64(16605220025267051137))
    var zeros = 0
    var full = 0
    for i in range(len(bgr)):
        if bgr[i] == 0:
            zeros += 1
        if bgr[i] == 255:
            full += 1
    assert_equal(zeros, 1563)
    assert_equal(full, 1636)


def test_a_longer_source_and_a_reused_destination() raises:
    var src = lcg_bytes(64 * 48 * 2, 20261209)
    for _ in range(100):
        src.append(UInt8(7))
    var bgr = List[UInt8](length=5, fill=9)
    yuyv_to_bgr(src, 64, 48, bgr)
    assert_equal(fnv1a(bgr), UInt64(13431721353702403573))
    yuyv_to_bgr(src, 64, 48, bgr)
    assert_equal(fnv1a(bgr), UInt64(13431721353702403573))


def test_bad_sizes_are_refused() raises:
    var src = lcg_bytes(64 * 48 * 2, 1)
    var out = List[UInt8]()
    with assert_raises():
        yuyv_to_bgr(src, 63, 48, out)
    with assert_raises():
        yuyv_to_bgr(src, 64, 49, out)
    with assert_raises():
        yuyv_to_bgr(src, 0, 48, out)
    assert_true(len(out) == 0)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
