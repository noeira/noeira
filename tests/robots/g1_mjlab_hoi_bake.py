#!/usr/bin/env python3
"""Bake `assets/unitree_g1_mjlab_hoi.xml`: mjlab's G1 and the box of NablaPO's object task.

    pixi run python tests/robots/g1_mjlab_hoi_bake.py            # write the asset
    pixi run python tests/robots/g1_mjlab_hoi_bake.py --check    # fail if the asset is stale

The scene of NablaPO's `tasks/hoi/scene.py` (github.com/sailab-ai/NablaPO at e5ff5c1, Apache-2.0): the G1 walks to a
box, lifts it and carries it along a clip of OmniRetarget. The source is our own baked `assets/unitree_g1_mjlab.xml`
(see `g1_mjlab_bake.py`), edited as TEXT, so every body, joint and actuator of the robot is that file's:

  * one body `box` appended at the END of the worldbody, with a free joint `box_free` and one box geom
    `box_collision`. Appended last, it takes the last body, joint, geom, qpos (36..42) and qvel (35..40) slots, as in
    the original (qpos = robot, box);
  * the `stand` key gets the box's rest pose appended;
  * `<option>`: the source's own, 10 solver iterations and the PYRAMIDAL cone: the cone is what
    `unitree_g1_mjlab_box` (elliptic, condim 4) cannot give the backward pass. The original's task asks 5 iterations of
    ITS solver (`task.solver_iterations`); of ours 5 are too few (ITERATIONS below);
  * the frictions below.

THE BOX is OmniRetarget's `largebox` (OMOMO) as the minimum-volume oriented box of its mesh: the half sizes, the
centre and the axes in the object's frame are the original's `BOX_HALF`, `BOX_CENTER`, `BOX_QUAT`; 2 kg.

THE FRICTIONS. The original writes every contact as an explicit `<pair>`; our pair list on the device does not take
`<pair>`, so the same numbers are reached through MuJoCo's rule for two geoms (the larger friction, the larger
condim; solref and solimp are the defaults on both sides):

    pair                 the original         here
    any geom, floor      1.0, condim 3        max(1.0, floor 0.6)
    box, floor           0.6, condim 3        max(box 0.6, floor 0.6)
    robot geom, box      1.0, condim 3        max(1.0, box 0.6)
    foot, another geom   1.0, condim 3        max(foot 1.0, 1.0)
    two other geoms      1.0, condim 1        max(1.0, 1.0)
    foot, foot           0.6, condim 3        1.0          <- THE ONE THAT DIFFERS

so the floor's friction becomes 0.6, the box's is 0.6, and the feet lose mjlab's `priority 1` and 0.6 for 1.0 (in
mjlab a foot on the floor has 0.6; the original has 1.0 there, and this asset follows the original). A foot against
the other foot is the one pair the rule cannot give: 1.0 here, 0.6 in the original.
`tools/nablapo/dump_hoi_reference.py --model` compares every pair of the original's model with this asset's.
"""

import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(REPO, "noeira/envs/robots/assets/unitree_g1_mjlab.xml")
OUT = os.path.join(REPO, "noeira/envs/robots/assets/unitree_g1_mjlab_hoi.xml")

# NablaPO `tasks/hoi/scene.py`
BOX_HALF = (0.16887, 0.16228, 0.18169)
BOX_CENTER = (0.00055, -0.00205, 0.0086)
BOX_QUAT = (0.09049, 0.51766, 0.85052, -0.02134)  # w x y z
BOX_MASS = 2.0  # `task.object_mass`
BOX_FLOOR_MU = 0.6  # `task.object_floor_mu`
BOX_REST_X = 1.0
# The original's `task.solver_iterations` is 5, of NablaEngine's solver. Of ours, measured on `G1HoiEnv` (eight worlds
# along the clip, 8 control steps, float32 on the device against float64 at 100 iterations on the host,
# `tests/envs/test_g1_hoi_env_gpu.mojo`): at 5 the backward pass refuses six worlds of eight (the forces are left more
# than a hundredth out of balance) and two part from the host by 0.3 in an observation; at 10 none is refused and every
# observation is the host's to 6e-5; at 20 the numbers are those of 10.
ITERATIONS = 10

OPTION_SRC = '<option timestep="0.005" iterations="10" ls_iterations="20"/>'
OPTION_HOI = '<option timestep="0.005" iterations="%d" ls_iterations="20"/>' % ITERATIONS
FOOT_SRC = '<geom type="capsule" size="0.01" condim="3" priority="1" friction="0.6 0.005 0.0001"/>'
FOOT_HOI = '<geom type="capsule" size="0.01" condim="3" friction="1 0.005 0.0001"/>'
FLOOR_SRC = '<geom name="floor" type="plane" size="0 0 0.01"/>'
FLOOR_HOI = '<geom name="floor" type="plane" size="0 0 0.01" friction="%g 0.005 0.0001"/>' % BOX_FLOOR_MU


def _once(text: str, old: str, new: str) -> str:
    assert text.count(old) == 1, "expected once in the source asset: " + old
    return text.replace(old, new)


def bake() -> str:
    out = open(SRC).read()
    body = (
        '    <body name="box" pos="%g 0 %g">\n'
        '      <freejoint name="box_free"/>\n'
        '      <geom name="box_collision" type="box" size="%g %g %g" pos="%g %g %g" quat="%g %g %g %g" mass="%g"\n'
        '            contype="1" conaffinity="1" condim="3" friction="%g 0.005 0.0001" group="2" rgba=".8 .55 .25 1"/>\n'
        '    </body>\n'
    ) % (BOX_REST_X, BOX_HALF[2], *BOX_HALF, *BOX_CENTER, *BOX_QUAT, BOX_MASS, BOX_FLOOR_MU)
    end = "  </worldbody>\n"
    out = _once(out, end, body + end)
    out = _once(out, OPTION_SRC, OPTION_HOI)
    out = _once(out, FOOT_SRC, FOOT_HOI)
    out = _once(out, FLOOR_SRC, FLOOR_HOI)

    key_open = '<key name="stand" qpos="'
    assert out.count(key_open) == 1, "expected one stand key"
    i = out.index(key_open) + len(key_open)
    j = out.index('"', i)
    assert len(out[i:j].split()) == 36, "the stand key is not the robot's 36 qpos"
    out = out[:j] + " %g 0 %g 1 0 0 0" % (BOX_REST_X, BOX_HALF[2]) + out[j:]

    head = "<!-- GENERATED by tests/robots/g1_mjlab_bake.py from mjlab 8bb2bc9 — do not edit. -->\n"
    assert out.startswith(head), "unexpected header in the source asset"
    out = (
        "<!-- GENERATED by tests/robots/g1_mjlab_hoi_bake.py from unitree_g1_mjlab.xml (itself baked from mjlab 8bb2bc9)"
        " — do not edit. -->\n" + out[len(head):]
    )
    return _once(out, '<mujoco model="g1_29dof_rev_1_0">', '<mujoco model="g1_29dof_rev_1_0_hoi">')


def main() -> int:
    text = bake()
    if "--check" in sys.argv:
        if not os.path.exists(OUT) or open(OUT).read() != text:
            print("STALE: %s differs from the bake; run tests/robots/g1_mjlab_hoi_bake.py" % os.path.relpath(OUT, REPO))
            return 1
        print("up to date:", os.path.relpath(OUT, REPO))
        return 0
    open(OUT, "w").write(text)
    import mujoco

    m = mujoco.MjModel.from_xml_path(OUT)
    r = mujoco.MjModel.from_xml_path(SRC)
    assert (m.nbody, m.njnt, m.nq, m.nv, m.ngeom) == (r.nbody + 1, r.njnt + 1, r.nq + 7, r.nv + 6, r.ngeom + 1)
    # the robot's slots are unchanged
    for name in ("body_parentid", "body_pos", "body_mass", "body_inertia", "jnt_qposadr", "jnt_dofadr", "jnt_range",
                 "geom_bodyid", "geom_size", "geom_pos", "geom_quat", "geom_condim", "dof_armature"):
        a, b = getattr(m, name), getattr(r, name)
        assert (a[: len(b)] == b).all(), name
    assert m.opt.cone == mujoco.mjtCone.mjCONE_PYRAMIDAL and int(m.geom_condim.max()) == 3
    assert not m.geom_priority.any(), "a priority would bypass the rule the frictions are set for"
    b = m.nbody - 1
    print("wrote %s: nbody %d njnt %d nq %d nv %d ngeom %d; box = body %d, qpos %d.., mass %g, inertia %s" % (
        os.path.relpath(OUT, REPO), m.nbody, m.njnt, m.nq, m.nv, m.ngeom, b, m.jnt_qposadr[m.njnt - 1], m.body_mass[b],
        [round(float(x), 5) for x in m.body_inertia[b]]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
