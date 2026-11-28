"""The sky comes from a `type="skybox"` texture, and from nothing else.

    pixi run mojo run -I . tests/physics3d/test_skybox_is_a_skybox.mojo

`get_skybox_colors` and `get_skybox_mark` took the first skybox OR the first
builtin gradient of any type. A model that declares an environment cube for
an image light before its skybox (or with no skybox at all) got a sky in the
environment's colours, and a 2D gradient did the same. MuJoCo draws a sky for
`type="skybox"` alone.

The rule sits in two functions; both are checked on the same models.
"""

from std.testing import assert_true, TestSuite

from noeira.physics3d.parser.expander import expand_mjcf
from noeira.physics3d.parser.full_parser import parse_xml_full
from noeira.physics3d.parser.model_def_from_xml import RfOnlyModelDef
from noeira.physics3d.parser.render_fields import RenderFields, build_render_fields


def _rf(assets: String) raises -> RenderFields:
    var xml = (
        String("<mujoco><asset>") + assets
        + "</asset><worldbody><geom size='.1'/></worldbody></mujoco>"
    )
    var flat = expand_mjcf(xml, String("."))
    var fmd = parse_xml_full(flat, String("."))
    return build_render_fields(fmd, flat, String("."))


comptime _ENV = "<texture name='env' type='cube' builtin='gradient' rgb1='1 0 0' rgb2='0 1 0' mark='random' markrgb='1 1 0' random='0.02' width='8' height='48'/>"
comptime _G2D = "<texture name='g2d' type='2d' builtin='gradient' rgb1='0.9 0.1 0.9' rgb2='0.1 0.1 0.1' width='8' height='8'/>"
comptime _SKY = "<texture name='sky' type='skybox' builtin='gradient' rgb1='0.2 0.4 0.9' rgb2='0.9 0.8 0.7' mark='random' markrgb='0 0 1' random='0.01' width='8' height='48'/>"


def test_a_gradient_that_is_not_a_skybox_is_not_the_sky() raises:
    var rf = _rf(String(_ENV) + _G2D)
    assert_true(len(RfOnlyModelDef.get_skybox_colors(rf)) == 0, "a cube and a 2D gradient: no sky colours")
    assert_true(len(RfOnlyModelDef.get_skybox_mark(rf)) == 0, "a cube and a 2D gradient: no sky marks")


def test_the_skybox_wins_whatever_comes_first() raises:
    var rf = _rf(String(_ENV) + _G2D + _SKY)
    var c = RfOnlyModelDef.get_skybox_colors(rf)
    assert_true(len(c) == 6, "a skybox declared last is found")
    assert_true(
        abs(c[0] - 0.2) < 1e-9 and abs(c[2] - 0.9) < 1e-9 and abs(c[3] - 0.9) < 1e-9,
        "the sky is the skybox's rgb1/rgb2, not the cube's",
    )
    var mk = RfOnlyModelDef.get_skybox_mark(rf)
    assert_true(len(mk) == 5, "the skybox's mark is found")
    assert_true(
        abs(mk[3] - 1.0) < 1e-9 and abs(mk[4] - 0.01) < 1e-9,
        "the mark is the skybox's (blue, 0.01), not the cube's",
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
