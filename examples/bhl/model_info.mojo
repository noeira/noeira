# +--------------------------------------------------------------------------+ #
# | Berkeley Humanoid Lite — which model file a build reads, and its masses
# +--------------------------------------------------------------------------+ #
"""Print the model file this build's env reads and each body's mass.

    pixi run mojo build -I . [-D BHL_VARIANT=1] examples/bhl/model_info.mojo -o bhl_model_info
    pixi run ./bhl_model_info [--expect-kg 17.89]

`-D BHL_VARIANT=1` makes the env, and every program built with it, read
`noeira/envs/robots/assets/berkeley_humanoid_lite_variant.xml`: a file of your
own with the same bodies, joints and geoms and other masses, which is not in
the repository (`berkeley_humanoid_lite_xml.mojo`). The file is found relative
to the working directory, and nothing else in a training's output says which
masses it ran on: run this first, from the directory the training will run
from, built with the training's flags.

`--expect-kg M` exits 1 unless the total mass is within 5 g of M.
"""

from std.sys import argv, exit

from noeira.deep_agents.supermimic.robot import BhlRobot, TrackingSim
from noeira.envs.robots.berkeley_humanoid_lite_xml import BHL_VARIANT, BHL_XML_PATH
from noeira.physics3d.gpu.constants import BODY_IDX_MASS


def main() raises:
    var av = argv()
    var expect = -1.0
    var i = 1
    while i < len(av):
        if String(av[i]) == "--expect-kg" and i + 1 < len(av):
            expect = Float64(atof(String(av[i + 1])))
            i += 1
        else:
            raise Error("unknown option " + String(av[i]))
        i += 1
    var sim = BhlRobot.SIM.create()
    print("model file:", BHL_XML_PATH, "(the variant)" if BHL_VARIANT else "(Berkeley Humanoid Lite as published)")
    var total = 0.0
    for b in range(1, BhlRobot.NBODY + 1):       # body 0 is the world
        var m = sim.body_field(b, BODY_IDX_MASS)
        total += m
        print("  body", b, "mass", m, "kg")
    print("total mass:", total, "kg over", BhlRobot.NBODY, "bodies")
    if expect > 0.0:
        if abs(total - expect) > 0.005:
            print("NOT the expected", expect, "kg")
            exit(1)
        print("as expected (", expect, "kg )")
