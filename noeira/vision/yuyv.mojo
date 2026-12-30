"""YUYV (YUY2: 4:2:2, the bytes Y0 U Y1 V for two pixels) to 8-bit BGR or RGB.

    from noeira.vision.yuyv import yuyv_to_bgr
    yuyv_to_bgr(raw, 1280, 800, bgr)            # HWC, 3 bytes a pixel
    yuyv_to_bgr(raw, 1280, 800, rgb, rgb=True)

For a camera whose driver hands over YUYV bytes (the Orbbec SDK does; OpenCV's capture converts by itself).

**The arithmetic is OpenCV's `COLOR_YUV2BGR_YUYV`, bit for bit:** BT.601 with limited range (Y from 16, chroma
around 128), in 20-bit fixed point, the two pixels of a pair sharing one U and one V with no interpolation.
So a frame converted here and the same bytes converted by `cv2.cvtColor` are the same picture, and a model or a
matcher sees no difference between the two paths. Gate: `tests/vision/test_yuyv.mojo`, against
`tools/vision/dump_yuyv_reference.py`.

Whether a given camera's YUYV really is BT.601 limited range is the camera's business; this does what OpenCV
would do with the same bytes.
"""

comptime _CY = 1220542
comptime _CUB = 2116026
comptime _CUG = -409993
comptime _CVG = -852492
comptime _CVR = 1673527
comptime _SHIFT = 20
comptime _HALF = 1 << (_SHIFT - 1)


@always_inline
def _sat(v: Int) -> UInt8:
    if v < 0:
        return UInt8(0)
    if v > 255:
        return UInt8(255)
    return UInt8(v)


def yuyv_to_bgr(src: List[UInt8], width: Int, height: Int, mut dst: List[UInt8], rgb: Bool = False) raises:
    """Converts `width * height * 2` bytes of YUYV into `dst` (resized to `width * height * 3`), row by row,
    as B G R, or as R G B with `rgb`. `src` may be longer than the frame. The width must be even."""
    if width <= 0 or height <= 0 or width % 2 != 0:
        raise Error("yuyv_to_bgr: a size of " + String(width) + "x" + String(height) + " (the width must be even)")
    var pairs = (width // 2) * height
    if len(src) < pairs * 4:
        raise Error("yuyv_to_bgr: " + String(len(src)) + " bytes for " + String(width) + "x" + String(height))
    if len(dst) != pairs * 6:
        dst.resize(pairs * 6, 0)
    var first = 2 if rgb else 0  # where the pixel's blue goes
    var last = 0 if rgb else 2   # and its red
    for i in range(pairs):
        var s = 4 * i
        var d = 6 * i
        var u = Int(src[s + 1]) - 128
        var v = Int(src[s + 3]) - 128
        var ruv = _HALF + _CVR * v
        var guv = _HALF + _CVG * v + _CUG * u
        var buv = _HALF + _CUB * u
        var y0 = Int(src[s]) - 16
        if y0 < 0:
            y0 = 0
        y0 *= _CY
        dst[d + first] = _sat((y0 + buv) >> _SHIFT)
        dst[d + 1] = _sat((y0 + guv) >> _SHIFT)
        dst[d + last] = _sat((y0 + ruv) >> _SHIFT)
        var y1 = Int(src[s + 2]) - 16
        if y1 < 0:
            y1 = 0
        y1 *= _CY
        dst[d + 3 + first] = _sat((y1 + buv) >> _SHIFT)
        dst[d + 4] = _sat((y1 + guv) >> _SHIFT)
        dst[d + 3 + last] = _sat((y1 + ruv) >> _SHIFT)
