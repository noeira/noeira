"""`builtin_cube_faces` against `mjModel.tex_data`, byte for byte.

MuJoCo's cube gradient is by elevation through its own curve, not a ramp over
the rows (see `noeira/render/cube_texture.mojo`). An environment light and a
sky are this texture, so a wrong curve is a wrong ambient colour everywhere.

Cases: three face sizes (odd, even, the 64 of a real scene), two colour pairs
(one whose products with 255 do not land on integers, so truncation shows),
gradient and flat.

Run: pixi run mojo run -I . tests/physics3d/test_builtin_cube_vs_mujoco.mojo
"""

from std.python import Python
from std.testing import assert_true, TestSuite

from noeira.render.cube_texture import (
    CUBE_BUILTIN_FLAT, CUBE_BUILTIN_GRADIENT, TEX_BUILTIN_CHECKER,
    TEX_BUILTIN_FLAT, TEX_BUILTIN_GRADIENT, TEX_MARK_CROSS, TEX_MARK_EDGE,
    builtin_2d_pixels, builtin_cube_faces,
)


def _case(
    builtin: Int, word: String, w: Int,
    r1: Float64, g1: Float64, b1: Float64, r2: Float64, g2: Float64, b2: Float64,
) raises -> Int:
    """Returns the number of bytes compared."""
    var mujoco = Python.import_module("mujoco")
    var xml = (
        String("<mujoco><asset><texture name='t' type='cube' builtin='") + word
        + "' rgb1='" + String(r1) + " " + String(g1) + " " + String(b1)
        + "' rgb2='" + String(r2) + " " + String(g2) + " " + String(b2)
        + "' width='" + String(w) + "' height='" + String(6 * w)
        + "'/></asset><worldbody><geom size='.1'/></worldbody></mujoco>"
    )
    var m = mujoco.MjModel.from_xml_string(xml)
    assert_true(Int(py=m.tex_nchannel[0]) == 3, "the reference cube is RGB")
    var want = m.tex_data.tolist()
    var got = builtin_cube_faces(builtin, w, r1, g1, b1, r2, g2, b2)
    var n = 6 * w * w * 3
    assert_true(len(got) == n and Int(py=m.tex_data.size) == n, word + " " + String(w) + ": sizes")
    var bad = 0
    var worst = 0
    for i in range(n):
        var d = Int(got[i]) - Int(py=want[i])
        if d < 0:
            d = -d
        if d != 0:
            bad += 1
        if d > worst:
            worst = d
    print("   ", word, w, "x", w, "—", n, "bytes,", bad, "differ, worst by", worst)
    assert_true(
        bad == 0,
        word + " " + String(w) + ": " + String(bad) + " of " + String(n)
        + " bytes differ from MuJoCo's, worst by " + String(worst),
    )
    return n


def test_gradient_cube_matches_mujoco() raises:
    var total = 0
    for w in [5, 16, 64]:
        # (a green of 0.21 in both: at 0.2 the byte is 255 * 0.2 = 51 exactly,
        # and the last bit of the sum decides 50 or 51, by the compiler)
        total += _case(CUBE_BUILTIN_GRADIENT, "gradient", w, 1.0, 0.21, 0.1, 0.1, 0.21, 1.0)
        total += _case(CUBE_BUILTIN_GRADIENT, "gradient", w, 0.80, 0.84, 0.92, 0.62, 0.56, 0.50)
    assert_true(total > 50000, "the cases compare tens of thousands of bytes")


def test_gradient_is_not_a_ramp_over_the_rows() raises:
    """⚠ NON-VACUITY for the curve: the top row of a side face is NOT rgb1,
    and the up face's centre is closer to rgb1 than its corner."""
    var w = 64
    var f = builtin_cube_faces(CUBE_BUILTIN_GRADIENT, w, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    var side_top_mid = Int(f[0 * 3 * w * w + 3 * (0 * w + w // 2)])
    var up_centre = Int(f[2 * 3 * w * w + 3 * ((w // 2) * w + w // 2)])
    var up_corner = Int(f[2 * 3 * w * w + 0])
    assert_true(side_top_mid < 250, "a side face's top row is short of pure rgb1")
    assert_true(up_centre > up_corner, "the up face is most rgb1 at its centre")


def test_flat_cube_matches_mujoco() raises:
    _ = _case(CUBE_BUILTIN_FLAT, "flat", 8, 0.5, 0.25, 0.75, 0.1, 0.9, 0.3)


def _case_2d(
    builtin: Int, word: String, w: Int, h: Int, mark: Int, mark_word: String,
) raises -> Int:
    """A 2D builtin against `mjModel.tex_data`; returns the bytes compared."""
    var mujoco = Python.import_module("mujoco")
    var xml = (
        String("<mujoco><asset><texture name='t' type='2d' builtin='") + word
        + "' rgb1='0.2 0.3 0.4' rgb2='0.9 0.55 0.1' mark='" + mark_word
        + "' markrgb='0.7 0.05 0.6' width='" + String(w) + "' height='" + String(h)
        + "'/></asset><worldbody><geom size='.1'/></worldbody></mujoco>"
    )
    var m = mujoco.MjModel.from_xml_string(xml)
    assert_true(Int(py=m.tex_nchannel[0]) == 3, "the reference texture is RGB")
    var want = m.tex_data.tolist()
    var got = builtin_2d_pixels(
        builtin, w, h, 0.2, 0.3, 0.4, 0.9, 0.55, 0.1, mark, 0.7, 0.05, 0.6,
    )
    var n = w * h * 3
    assert_true(len(got) == n and Int(py=m.tex_data.size) == n, word + ": sizes")
    var bad = 0
    for i in range(n):
        if Int(got[i]) != Int(py=want[i]):
            bad += 1
    print("   2d", word, mark_word, w, "x", h, "—", n, "bytes,", bad, "differ")
    assert_true(
        bad == 0,
        "2d " + word + " " + mark_word + " " + String(w) + "x" + String(h) + ": "
        + String(bad) + " of " + String(n) + " bytes differ from MuJoCo's",
    )
    return n


def test_builtin_2d_matches_mujoco() raises:
    """Every builtin with every mark, on an even and an odd, non-square size
    (the checker's and the cross's halves round differently on odd sizes)."""
    var total = 0
    var words = ["gradient", "checker", "flat"]
    var kinds = [TEX_BUILTIN_GRADIENT, TEX_BUILTIN_CHECKER, TEX_BUILTIN_FLAT]
    var mark_words = ["none", "edge", "cross"]
    var marks = [0, TEX_MARK_EDGE, TEX_MARK_CROSS]
    for b in range(3):
        for k in range(3):
            total += _case_2d(kinds[b], words[b], 32, 20, marks[k], mark_words[k])
            total += _case_2d(kinds[b], words[b], 9, 13, marks[k], mark_words[k])
    assert_true(total > 15000, "the cases compare thousands of bytes")


def test_checker_first_colour_is_top_left() raises:
    """⚠ NON-VACUITY for the quadrants: `rgb1` top left and bottom right."""
    var p = builtin_2d_pixels(TEX_BUILTIN_CHECKER, 4, 4, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0)
    assert_true(Int(p[0]) == 255, "top left is rgb1")
    assert_true(Int(p[3 * 3]) == 0, "top right is rgb2")
    assert_true(Int(p[3 * (3 * 4 + 3)]) == 255, "bottom right is rgb1")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
