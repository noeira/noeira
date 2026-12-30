"""`<option integrator="discrete">` — joint springs and dampers in the metric.

    pixi run mojo run -I . tests/physics3d/test_discrete_integrator_vs_mujoco.mojo

MuJoCo 4's `discrete` integrator solves the constraints and the implicit
velocity update as one problem in the effective metric `M + h*D + h^2*K`
(`integrator/discrete.mojo`). This gate holds the FIRST step of that port:
the per-joint classes, on a model with no constraint row at all.

    hinge   stiffness 40, damping 1.5, springref 0.3
    slide   stiffness 300, damping 4
    ball    stiffness 6, damping 0.2        (isotropic on its three dofs)
    hinge   damping 0.05

Both engines are stepped live from the same state. Nothing here is frozen.

⚠ THE NEGATIVE CONTROL IS HALF OF THE GATE. The same model is also stepped by
Euler on both sides: ours must still match MuJoCo's Euler, and the two
integrators must differ by orders of magnitude more than the bound. Measured
on `qvel` after one step from the gate's state, MuJoCo 4.0.1 and numpy:

    discrete against Euler                          0.96
    the metric's diagonal without the shift         0.15
    no metric at all (explicit, `eulerdamp` off)   43.4
    the formula in `integrator/discrete.mojo`       8.9e-16

THE SERVOS are the reason this integrator is wanted here (stiff position
servos: SO-101, BHL). `test_servos_match_mujoco` steps four of them on a
four-joint arm, MuJoCo 4.0.1 alone giving, at the same controls:

    max |qvel| over 300 steps    discrete 24.2    implicitfast 7,924    Euler 1.0e7

    <position kp=5000 kv=20>                 h^2*kp is 3.3 times the joint's inertia
    <position kp=300 gear=2>                 kp and no kv; the moment is the gear
    <velocity kv=0.5>
    <position kp=2000 kv=5 forcerange=+-3>   saturated on 262 of the 300 steps

The last one is the skip rule: a servo clamped by its `forcerange` contributes
nothing to the metric that step (`mjd_actuatorDerivSkip`), and the gate counts
the steps on each side of the clamp. A numpy replica of the rule along
MuJoCo's own trajectory is within 9.7e-9 of its `qacc` on all 300 steps; with
the clamped servo left IN the metric it is 1.66 off at best on a clamped step.

⚠ THE GEOMS OF THAT FIXTURE DO NOT COLLIDE, ON PURPOSE. Its first version let
the slider's box reach the forearm at step 33: MuJoCo then had four contact
rows and this path, which builds none yet, did not — a 4.2 drift that was the
fixture's and looked like the servo's.

THE CONSTRAINT ROWS are implicit too under `discrete` (backward Euler on each
row, `constraint_data.discrete_row`), and their approximate diagonal follows
the metric. Three fixtures through the Newton solver, the first two with the
pyramidal cone, the third (`test_elliptic_contacts_match_mujoco`) the second
one again with `cone="elliptic" impratio="10"`, torsional friction (condim 4),
a limit and a friction loss on the arm:

  * `test_limits_and_friction_loss_match_mujoco` — a servo pushing a hinge
    into its limit (so the limit row's `diagA` carries the servo's metric
    term), a second limit with `solreflimit="0.004 1"` that the step cannot
    resolve (MuJoCo replaces 266 of its rows by the stiffest row with no
    restitution), a slide limit with a margin, and a friction-loss joint;
  * `test_contacts_match_mujoco` — a tumbling free box dropped on the floor
    (the free body's local solve applies in the air and must NOT once a
    contact row touches it) beside a servo-driven arm pressed into the floor.

The row rule itself was checked against MuJoCo's own `efc_R` / `efc_aref` /
`efc_KBIP` with numpy before the solver was touched: `aref` to 2.3e-13 and
`R` to 4.9e-16 (relative) on the limits fixture, 5.7e-14 and 2.4e-16 on the
contact fixture — including the rule that a pyramid's common `R` comes from
its FIRST edge's weight — and 2.3e-13 and 8.9e-16 on the elliptic one, where
every friction row takes its `R` from the normal row's and keeps its own
factor `1 + h*B` in its reference.

THE REAL ARM closes the file: `test_so_arm101_tower_matches_mujoco` loads the
SO-ARM101 tower scene as shipped (elliptic cone, kp 998, forcerange, friction
loss on every joint, meshes) and drives it to a pose under `discrete` on both
sides.

⚠ WHAT THIS DOES NOT COVER, and the integrator refuses rather than steps:
anything on a spatial tendon, noslip, fluid drag, a servo whose transmission
follows the pose (a site); and any constraint
row (limit, friction loss, equality, tendon) when the step is taken without
the solver (`CONTACTS=False`). `test_unsupported_models_are_refused` and the
studio test hold those refusals, so a later step that lands one has a row to
turn around.

A FREE BODY is covered by its own test: the metric is symmetric and the
gyroscopic derivative is not, so MuJoCo re-solves a standalone free body's six
rows against `Mtilde + h*B` (`mj_discreteGyro`). The tumbling box has damping
on its free joint as well, so the block is the metric's and not the bare mass
matrix's.
"""

from std.math import abs
from std.python import Python
from std.testing import assert_true, TestSuite

from noeira.physics3d.fields import Data, Model, DynDims
from noeira.physics3d.parser.full_parser import parse_xml_full
from noeira.physics3d.parser.xml_parser import parse_xml
from noeira.physics3d.parser.expander import expand_mjcf
from noeira.physics3d.parser.runtime_load import (
    dims_from_flat, build_model_runtime, spec_fields_runtime,
    read_model_source,
)
from noeira.physics3d.integrator.euler import EulerIntegrator
from noeira.physics3d.dynamics.actuation import apply_actions_fields
from noeira.physics3d.dynamics.pose_transmission import (
    apply_pose_transmission,
)
from noeira.physics3d.types import ConeType, IntegratorType
from noeira.physics3d.studio.stepping import (
    studio_integrator_of, studio_integrator_used,
    studio_integrator_warning_used,
)
from noeira.physics3d.gpu.constants import MODEL_META_IDX_SOLVER_TOLERANCE

comptime DT = DType.float64

comptime Disc = EulerIntegrator[
    DT, DynDims, ConeType.PYRAMIDAL, 1, "newton", CRBA_TREEWALK=True,
    DISCRETE=True,
]
comptime DiscEll = EulerIntegrator[
    DT, DynDims, ConeType.ELLIPTIC, 1, "newton", MAX_CONDIM=4,
    CRBA_TREEWALK=True, DISCRETE=True,
]
comptime Eul = EulerIntegrator[
    DT, DynDims, ConeType.PYRAMIDAL, 1, "newton", CRBA_TREEWALK=True,
]

comptime XML = """<mujoco model="discrete joint classes">
  <compiler angle="radian"/>
  <option timestep="0.01" integrator="discrete" gravity="0 0 -9.81"/>
  <worldbody>
    <body name="a" pos="0 0 1">
      <joint name="h1" type="hinge" axis="0 1 0" stiffness="40" damping="1.5" springref="0.3"/>
      <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.03" mass="1"/>
      <body name="b" pos="0.3 0 0">
        <joint name="s1" type="slide" axis="1 0 0" stiffness="300" damping="4"/>
        <geom type="box" size=".05 .04 .03" mass="0.7"/>
        <body name="c" pos="0.1 0 0">
          <joint name="b1" type="ball" stiffness="6" damping="0.2"/>
          <geom type="box" size=".08 .02 .03" pos="0.08 0 0" mass="0.4"/>
          <body name="e" pos="0.16 0 0">
            <joint name="h2" type="hinge" axis="0 0 1" damping="0.05"/>
            <geom type="capsule" fromto="0 0 0 0.15 0.02 0" size="0.02" mass="0.2"/>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""

comptime XML_SERVO = """<mujoco model="discrete servos">
  <compiler angle="radian"/>
  <option timestep="0.01" integrator="discrete" gravity="0 0 -9.81"/>
  <default>
    <geom contype="0" conaffinity="0"/>
  </default>
  <worldbody>
    <body name="u" pos="0 0 1">
      <joint name="j1" type="hinge" axis="0 1 0" damping="0.1"/>
      <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.03" mass="1"/>
      <body name="f" pos="0.3 0 0">
        <joint name="j2" type="hinge" axis="0 1 0"/>
        <geom type="capsule" fromto="0 0 0 0.25 0 0" size="0.025" mass="0.6"/>
        <body name="w" pos="0.25 0 0">
          <joint name="j3" type="hinge" axis="1 0 0" armature="0.001"/>
          <geom type="box" size=".04 .03 .01" pos="0.04 0 0" mass="0.2"/>
          <body name="s" pos="0.08 0 0">
            <joint name="j4" type="slide" axis="1 0 0"/>
            <geom type="box" size=".02 .02 .02" mass="0.1"/>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="a1" joint="j1" kp="5000" kv="20"/>
    <position name="a2" joint="j2" kp="300" gear="2"/>
    <velocity name="a3" joint="j3" kv="0.5"/>
    <position name="a4" joint="j4" kp="2000" kv="5" forcerange="-3 3"/>
  </actuator>
</mujoco>
"""

comptime XML_LIMITS = """<mujoco model="discrete limits">
  <compiler angle="radian"/>
  <option timestep="0.01" integrator="discrete" cone="pyramidal" gravity="0 0 -9.81"/>
  <default>
    <geom contype="0" conaffinity="0"/>
  </default>
  <worldbody>
    <body name="a" pos="0 0 1">
      <joint name="h1" type="hinge" axis="0 1 0" range="-0.4 0.6" limited="true" damping="0.05"/>
      <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.03" mass="1"/>
      <body name="b" pos="0.3 0 0">
        <joint name="h2" type="hinge" axis="0 1 0" range="-0.3 0.3" limited="true" solreflimit="0.004 1" stiffness="2"/>
        <geom type="capsule" fromto="0 0 0 0.25 0 0" size="0.025" mass="0.5"/>
        <body name="c" pos="0.25 0 0">
          <joint name="h3" type="hinge" axis="0 0 1" frictionloss="0.05"/>
          <geom type="box" size=".06 .02 .02" pos="0.06 0 0" mass="0.3"/>
          <body name="e" pos="0.12 0 0">
            <joint name="s1" type="slide" axis="1 0 0" range="-0.02 0.05" limited="true" margin="0.01"/>
            <geom type="box" size=".02 .02 .02" mass="0.1"/>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="p1" joint="h1" kp="400" kv="4"/>
  </actuator>
</mujoco>
"""

comptime XML_CONTACT = """<mujoco model="discrete contacts">
  <compiler angle="radian"/>
  <option timestep="0.005" integrator="discrete" cone="pyramidal" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 .1"/>
    <body name="box" pos="0 0 0.3">
      <joint type="free" damping="0.001"/>
      <geom type="box" size=".08 .05 .03" mass="0.6"/>
    </body>
    <body name="arm" pos="0.5 0 0.25">
      <joint name="sh" type="hinge" axis="0 1 0" damping="0.05"/>
      <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.03" mass="0.8"/>
    </body>
  </worldbody>
  <actuator>
    <position name="p" joint="sh" kp="600" kv="6"/>
  </actuator>
</mujoco>
"""

comptime XML_ELLIPTIC = """<mujoco model="discrete elliptic contacts">
  <compiler angle="radian"/>
  <option timestep="0.005" integrator="discrete" cone="elliptic" impratio="10" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 .1" condim="4" friction="1 0.02 0.001"/>
    <body name="box" pos="0 0 0.3">
      <joint type="free" damping="0.001"/>
      <geom type="box" size=".08 .05 .03" mass="0.6" condim="4" friction="0.8 0.03 0.001"/>
    </body>
    <body name="arm" pos="0.5 0 0.25">
      <joint name="sh" type="hinge" axis="0 1 0" damping="0.05" range="-0.5 1.0" limited="true"/>
      <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.03" mass="0.8"/>
      <body name="tip" pos="0.3 0 0">
        <joint name="wr" type="hinge" axis="0 0 1" frictionloss="0.02"/>
        <geom type="sphere" size="0.035" mass="0.1"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="p" joint="sh" kp="600" kv="6"/>
  </actuator>
</mujoco>
"""

comptime XML_LIMITED = """<mujoco>
  <compiler angle="radian"/>
  <option timestep="0.01" integrator="discrete"/>
  <worldbody>
    <body pos="0 0 1">
      <joint type="hinge" axis="0 1 0" damping="1" range="-1 1" limited="true"/>
      <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.03" mass="1"/>
    </body>
  </worldbody>
</mujoco>
"""

comptime XML_FREE = """<mujoco model="discrete free body">
  <option timestep="0.002" integrator="discrete" gravity="0 0 -9.81"/>
  <worldbody>
    <body pos="0 0 1">
      <joint type="free" damping="0.0005"/>
      <geom type="box" size="0.1 0.05 0.02" mass="1" pos="0.03 0 0.01"/>
    </body>
  </worldbody>
</mujoco>
"""

comptime XML_EQUALITY = """<mujoco>
  <compiler angle="radian"/>
  <option timestep="0.01" integrator="discrete"/>
  <worldbody>
    <body name="a" pos="0 0 1">
      <joint name="ja" type="hinge" axis="0 1 0" damping="1"/>
      <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.03" mass="1"/>
    </body>
    <body name="b" pos="0 0.3 1">
      <joint name="jb" type="hinge" axis="0 1 0" damping="1"/>
      <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.03" mass="1"/>
    </body>
  </worldbody>
  <equality>
    <joint joint1="ja" joint2="jb"/>
  </equality>
</mujoco>
"""

# Every equality kind the row builder has, on one model with no contact:
#   connect  closes a loop between a two-link arm and a slide+hinge body
#   weld     holds a free body to the world (six rows, the last three with
#            the rotational `J̇·v`)
#   joint    couples two hinges by a polynomial, with a solref SHORTER than
#            two steps — Euler clamps it (REFSAFE), `discrete` must not
# `spin` is a second free body no equality names: the free bodies' local
# gyroscopic solve must skip `box` and still take `spin`.
comptime XML_EQ_ROWS = """<mujoco model="discrete equalities">
  <compiler angle="radian"/>
  <option timestep="0.005" integrator="discrete" cone="pyramidal" gravity="0 0 -9.81"/>
  <default>
    <geom contype="0" conaffinity="0"/>
  </default>
  <worldbody>
    <body name="a" pos="0 0 1">
      <joint name="h1" type="hinge" axis="0 1 0" damping="0.05"/>
      <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.03" mass="1"/>
      <body name="b" pos="0.3 0 0">
        <joint name="h2" type="hinge" axis="0 1 0" damping="0.05" stiffness="2"/>
        <geom type="capsule" fromto="0 0 0 0.25 0 0" size="0.025" mass="0.5"/>
      </body>
    </body>
    <body name="c" pos="0.55 0 1.05">
      <joint name="s1" type="slide" axis="0 0 1" damping="0.2"/>
      <joint name="h3" type="hinge" axis="0 1 0"/>
      <geom type="box" size=".04 .04 .04" mass="0.4"/>
    </body>
    <body name="box" pos="0 0.4 1">
      <joint type="free" damping="0.002"/>
      <geom type="box" size=".08 .05 .03" mass="0.6"/>
    </body>
    <body name="g1" pos="0 -0.4 1">
      <joint name="k1" type="hinge" axis="1 0 0" damping="0.02"/>
      <geom type="capsule" fromto="0 0 0 0 0 -0.2" size="0.02" mass="0.3"/>
    </body>
    <body name="g2" pos="0.2 -0.4 1">
      <joint name="k2" type="hinge" axis="1 0 0" damping="0.02"/>
      <geom type="capsule" fromto="0 0 0 0 0 -0.2" size="0.02" mass="0.3"/>
    </body>
    <body name="spin" pos="0 0.9 1.3">
      <joint type="free" damping="0.0005"/>
      <geom type="box" size=".09 .04 .02" mass="0.5"/>
    </body>
  </worldbody>
  <equality>
    <connect body1="b" body2="c" anchor="0.25 0 0"/>
    <weld body1="box" solref="0.01 1"/>
    <joint joint1="k1" joint2="k2" polycoef="0 1 0.2 0 0" solref="0.004 1"/>
  </equality>
  <actuator>
    <position name="p1" joint="h1" kp="300" kv="3"/>
  </actuator>
</mujoco>
"""

# A fixed tendon's rows, and no tendon spring (that is a term of the metric,
# refused):
#   band    limited, with a limit solref SHORTER than two steps — the row takes
#           MuJoCo's "stiffest row without restitution" substitution — and
#           pressed against its lower bound by the slide's weight
#   soft    limited at the default solref (no substitution), across two trees,
#           hit and left
#   couple  held by a tendon equality, also stiffer than the step resolves,
#           which must NOT take the substitution
# Measured on MuJoCo over 300 steps: 280 limit rows with the substitution,
# 288 without, 300 equality rows.
comptime XML_TEN_ROWS = """<mujoco model="discrete tendon rows">
  <compiler angle="radian"/>
  <option timestep="0.005" integrator="discrete" cone="pyramidal" gravity="0 0 -9.81"/>
  <default>
    <geom contype="0" conaffinity="0"/>
  </default>
  <worldbody>
    <body name="a" pos="0 0 1">
      <joint name="h1" type="hinge" axis="0 1 0" damping="0.05"/>
      <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.03" mass="1"/>
      <body name="b" pos="0.3 0 0">
        <joint name="h2" type="hinge" axis="0 1 0" damping="0.05" stiffness="2"/>
        <geom type="capsule" fromto="0 0 0 0.25 0 0" size="0.025" mass="0.5"/>
      </body>
    </body>
    <body name="c" pos="0 0.4 1">
      <joint name="h3" type="hinge" axis="0 1 0" damping="0.02"/>
      <geom type="capsule" fromto="0 0 0 0.2 0 0" size="0.02" mass="0.3"/>
    </body>
    <body name="e" pos="0 0.8 1">
      <joint name="s1" type="slide" axis="0 0 1" damping="0.1" stiffness="40"/>
      <geom type="box" size=".04 .04 .04" mass="0.4"/>
      <body name="f" pos="0.1 0 0">
        <joint name="h4" type="hinge" axis="1 0 0" damping="0.01"/>
        <geom type="capsule" fromto="0 0 0 0 0 -0.2" size="0.02" mass="0.2"/>
      </body>
    </body>
    <body name="g1" pos="0 -0.4 1">
      <joint name="k1" type="hinge" axis="1 0 0" damping="0.02"/>
      <geom type="capsule" fromto="0 0 0 0 0 -0.2" size="0.02" mass="0.3"/>
    </body>
    <body name="g2" pos="0.2 -0.4 1">
      <joint name="k2" type="hinge" axis="1 0 0" damping="0.02"/>
      <geom type="capsule" fromto="0 0 0 0 0 -0.2" size="0.02" mass="0.3"/>
    </body>
  </worldbody>
  <tendon>
    <fixed name="band" limited="true" range="-0.08 0.08" solreflimit="0.004 1">
      <joint joint="s1" coef="2"/>
      <joint joint="h4" coef="0.5"/>
    </fixed>
    <fixed name="soft" limited="true" range="-0.3 0.3">
      <joint joint="h2" coef="1"/>
      <joint joint="h3" coef="-0.7"/>
    </fixed>
    <fixed name="couple">
      <joint joint="k1" coef="1"/>
      <joint joint="k2" coef="-1.5"/>
    </fixed>
  </tendon>
  <equality>
    <tendon tendon1="couple" solref="0.004 1"/>
  </equality>
</mujoco>
"""

# The same rows WITH the tendons' springs and dampers, which are rank-one
# terms of the metric (`(h^2*k + h*b) * J'J`):
#   band    a spring with a deadband (in it on 27 of 300 steps on MuJoCo, out
#           on 273) on the tendon that also has the stiff limit
#   spring  a spring and a damper across two trees
#   couple  a damper on the tendon the equality holds
#   soft    limited, no spring: its row's `diagA` still reads the metric
comptime XML_TEN_SPRING = """<mujoco model="discrete tendon springs">
  <compiler angle="radian"/>
  <option timestep="0.005" integrator="discrete" cone="pyramidal" gravity="0 0 -9.81"/>
  <default>
    <geom contype="0" conaffinity="0"/>
  </default>
  <worldbody>
    <body name="a" pos="0 0 1">
      <joint name="h1" type="hinge" axis="0 1 0" damping="0.05"/>
      <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.03" mass="1"/>
      <body name="b" pos="0.3 0 0">
        <joint name="h2" type="hinge" axis="0 1 0" damping="0.05" stiffness="2"/>
        <geom type="capsule" fromto="0 0 0 0.25 0 0" size="0.025" mass="0.5"/>
      </body>
    </body>
    <body name="c" pos="0 0.4 1">
      <joint name="h3" type="hinge" axis="0 1 0" damping="0.02"/>
      <geom type="capsule" fromto="0 0 0 0.2 0 0" size="0.02" mass="0.3"/>
    </body>
    <body name="e" pos="0 0.8 1">
      <joint name="s1" type="slide" axis="0 0 1" damping="0.1" stiffness="40"/>
      <geom type="box" size=".04 .04 .04" mass="0.4"/>
      <body name="f" pos="0.1 0 0">
        <joint name="h4" type="hinge" axis="1 0 0" damping="0.01"/>
        <geom type="capsule" fromto="0 0 0 0 0 -0.2" size="0.02" mass="0.2"/>
      </body>
    </body>
    <body name="g1" pos="0 -0.4 1">
      <joint name="k1" type="hinge" axis="1 0 0" damping="0.02"/>
      <geom type="capsule" fromto="0 0 0 0 0 -0.2" size="0.02" mass="0.3"/>
    </body>
    <body name="g2" pos="0.2 -0.4 1">
      <joint name="k2" type="hinge" axis="1 0 0" damping="0.02"/>
      <geom type="capsule" fromto="0 0 0 0 0 -0.2" size="0.02" mass="0.3"/>
    </body>
  </worldbody>
  <tendon>
    <fixed name="band" stiffness="60" springlength="-0.05 0.05" limited="true" range="-0.08 0.08" solreflimit="0.004 1">
      <joint joint="s1" coef="2"/>
      <joint joint="h4" coef="0.5"/>
    </fixed>
    <fixed name="soft" limited="true" range="-0.3 0.3">
      <joint joint="h2" coef="1"/>
      <joint joint="h3" coef="-0.7"/>
    </fixed>
    <fixed name="spring" stiffness="400" damping="3" springlength="0.05">
      <joint joint="h1" coef="0.5"/>
      <joint joint="h3" coef="1"/>
    </fixed>
    <fixed name="couple" damping="0.5">
      <joint joint="k1" coef="1"/>
      <joint joint="k2" coef="-1.5"/>
    </fixed>
  </tendon>
  <equality>
    <tendon tendon1="couple" solref="0.004 1"/>
  </equality>
</mujoco>
"""

# Servos on fixed tendons — a rank-one term of the metric over the tendon's
# dofs (`constraints/metric_rows.mojo`):
#   pg   a position servo across two trees, clamped by its forcerange on 26
#        of 300 steps on MuJoCo (it leaves the metric on those steps)
#   vp   a velocity servo with a gear, on a slide and a hinge
#   p1   a position servo on one joint, on the diagonal as before
# ⚠ `pull` IS LIMITED SO THAT A CONSTRAINT ROW SITS ON A LIVE SERVO'S DOFS: its
# limit row is active on 150 of 300 steps on MuJoCo, and the velocity servo
# (never saturated) changes that row's `diagA` ratio by up to 0.77. `grip`'s
# own limit does not do that job — it is active on 13 steps, every one of
# them with its servo clamped and so out of the metric — and the first
# version of this fixture, which had only that limit, passed with the
# servos' share of the weights removed.
comptime XML_TEN_SERVO = """<mujoco model="discrete tendon servos">
  <compiler angle="radian"/>
  <option timestep="0.005" integrator="discrete" cone="pyramidal" gravity="0 0 -9.81"/>
  <default>
    <geom contype="0" conaffinity="0"/>
  </default>
  <worldbody>
    <body name="a" pos="0 0 1">
      <joint name="h1" type="hinge" axis="0 1 0" damping="0.05"/>
      <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.03" mass="1"/>
      <body name="b" pos="0.3 0 0">
        <joint name="h2" type="hinge" axis="0 1 0" damping="0.05" stiffness="2"/>
        <geom type="capsule" fromto="0 0 0 0.25 0 0" size="0.025" mass="0.5"/>
      </body>
    </body>
    <body name="c" pos="0 0.4 1">
      <joint name="h3" type="hinge" axis="0 1 0" damping="0.02"/>
      <geom type="capsule" fromto="0 0 0 0.2 0 0" size="0.02" mass="0.3"/>
    </body>
    <body name="e" pos="0 0.8 1">
      <joint name="s1" type="slide" axis="0 0 1" damping="0.1" stiffness="40"/>
      <geom type="box" size=".04 .04 .04" mass="0.4"/>
      <body name="f" pos="0.1 0 0">
        <joint name="h4" type="hinge" axis="1 0 0" damping="0.01"/>
        <geom type="capsule" fromto="0 0 0 0 0 -0.2" size="0.02" mass="0.2"/>
      </body>
    </body>
  </worldbody>
  <tendon>
    <fixed name="grip" limited="true" range="-0.6 0.6">
      <joint joint="h2" coef="1"/>
      <joint joint="h3" coef="-0.7"/>
    </fixed>
    <fixed name="pull" limited="true" range="-0.5 0.5">
      <joint joint="s1" coef="2"/>
      <joint joint="h4" coef="0.5"/>
    </fixed>
  </tendon>
  <actuator>
    <position name="p1" joint="h1" kp="300" kv="3"/>
    <position name="pg" tendon="grip" kp="200" kv="4" forcerange="-3 3"/>
    <velocity name="vp" tendon="pull" kv="5" gear="1.5"/>
  </actuator>
</mujoco>
"""

comptime XML_SITE_SERVO = """<mujoco>
  <compiler angle="radian"/>
  <option timestep="0.01" integrator="discrete"/>
  <worldbody>
    <body name="a" pos="0 0 1">
      <joint name="ja" type="hinge" axis="0 1 0" damping="1"/>
      <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.03" mass="1"/>
      <site name="tip" pos="0.3 0 0"/>
    </body>
  </worldbody>
  <actuator>
    <position name="ps" site="tip" kp="20" kv="1" gear="0 0 1 0 0 0"/>
  </actuator>
</mujoco>
"""

comptime XML_SPATIAL = """<mujoco>
  <compiler angle="radian"/>
  <option timestep="0.01" integrator="discrete"/>
  <worldbody>
    <site name="top" pos="0 0 1.3"/>
    <body name="a" pos="0 0 1">
      <joint name="ja" type="hinge" axis="0 1 0" damping="1"/>
      <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.03" mass="1"/>
      <site name="tip" pos="0.3 0 0"/>
    </body>
  </worldbody>
  <tendon>
    <spatial name="rope" limited="true" range="0 0.5">
      <site site="top"/>
      <site site="tip"/>
    </spatial>
  </tendon>
</mujoco>
"""

comptime XML_TENDON = """<mujoco>
  <compiler angle="radian"/>
  <option timestep="0.01" integrator="discrete"/>
  <worldbody>
    <body name="a" pos="0 0 1">
      <joint name="ja" type="hinge" axis="0 1 0" damping="1"/>
      <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.03" mass="1"/>
    </body>
    <body name="b" pos="0 0.3 1">
      <joint name="jb" type="hinge" axis="0 1 0" damping="1"/>
      <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.03" mass="1"/>
    </body>
  </worldbody>
  <tendon>
    <fixed name="t" stiffness="5">
      <joint joint="ja" coef="1"/>
      <joint joint="jb" coef="-1"/>
    </fixed>
  </tendon>
</mujoco>
"""

# ── transmissions that follow the pose ───────────────────────────────────
# A spatial tendon `spr` with a spring, a damper and a range, routed round a
# sphere; a position servo with a gear and a forcerange on a second spatial
# tendon; a velocity servo and a position servo on sites. Read with numpy
# against MuJoCo 4.0.1's own arrays before any of the code was written:
#   * `(M + diag + sum s J'J + sum s m'm)^-1 (qfrc_smooth + shifts)` is its
#     `qacc_smooth` to 1.1e-15, with `ten_J` and `actuator_moment` of the step;
#   * `spr` wraps on all 400 steps, its spring is inside its deadband on 20
#     and outside on 380, its limit row exists on 378 (always substituted);
#   * the tendon servo is at its forcerange on 89 steps and free on 311;
#   * the position servo on a site has its `kp` in the metric on all 400,
#     though a site transmission's length is 0.
comptime XML_POSE = """<mujoco model="discrete pose transmissions">
  <compiler angle="radian"/>
  <option timestep="0.005" integrator="discrete" cone="pyramidal" gravity="0 0 -9.81" tolerance="1e-14"/>
  <default>
    <geom contype="0" conaffinity="0"/>
  </default>
  <worldbody>
    <site name="w0" pos="0 0 1.3"/>
    <site name="w1" pos="0.5 0.4 1.2"/>
    <body name="a" pos="0 0 1">
      <joint name="h1" type="hinge" axis="0 1 0" damping="0.05"/>
      <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.03" mass="1"/>
      <geom name="wrap" type="sphere" pos="0.15 0 0.2" size="0.05" mass="0.01"/>
      <body name="b" pos="0.3 0 0">
        <joint name="h2" type="hinge" axis="0 1 0" damping="0.05" stiffness="2"/>
        <geom type="capsule" fromto="0 0 0 0.25 0 0" size="0.025" mass="0.5"/>
        <site name="sb" pos="0.2 0 0.04"/>
        <site name="tip" pos="0.25 0 0" euler="0.2 0.3 0.1"/>
      </body>
    </body>
    <body name="c" pos="0 0.4 1">
      <joint name="h3" type="hinge" axis="0 1 0" damping="0.02"/>
      <geom type="capsule" fromto="0 0 0 0.2 0 0" size="0.02" mass="0.3"/>
      <site name="sc" pos="0.2 0 0.03"/>
      <body name="e" pos="0.2 0 0">
        <joint name="s4" type="slide" axis="0 0 1" damping="0.1" stiffness="40"/>
        <geom type="box" size=".03 .03 .03" mass="0.2"/>
        <site name="se" pos="0 0 0.03" euler="0.1 0 0.4"/>
      </body>
    </body>
  </worldbody>
  <tendon>
    <spatial name="spr" stiffness="300" damping="2" springlength="0.50 0.60" limited="true" range="0.2 0.61">
      <site site="w0"/>
      <geom geom="wrap"/>
      <site site="sb"/>
    </spatial>
    <spatial name="drv">
      <site site="w1"/>
      <site site="sc"/>
    </spatial>
  </tendon>
  <actuator>
    <position name="pd" tendon="drv" kp="200" kv="4" gear="1.3" forcerange="-3 3"/>
    <velocity name="vs" site="tip" kv="3" gear="0 0 1 0 0.05 0"/>
    <position name="ps" site="se" kp="20" kv="1" gear="1 0 0.5 0 0 0"/>
    <position name="p1" joint="h1" kp="100" kv="2"/>
  </actuator>
</mujoco>
"""

# A spatial tendon tied to a standalone free body, and a servo on a site of
# one: refused, see `discrete_refusal`.
comptime XML_SPATIAL_FREE = """<mujoco>
  <compiler angle="radian"/>
  <option timestep="0.01" integrator="discrete"/>
  <worldbody>
    <site name="top" pos="0 0 1.3"/>
    <body name="ball" pos="0 0 1">
      <freejoint/>
      <geom type="sphere" size="0.05" mass="1"/>
      <site name="hook" pos="0 0 0.05"/>
    </body>
  </worldbody>
  <tendon>
    <spatial name="rope" limited="true" range="0 0.5">
      <site site="top"/>
      <site site="hook"/>
    </spatial>
  </tendon>
</mujoco>
"""

comptime XML_SITE_SERVO_FREE = """<mujoco>
  <compiler angle="radian"/>
  <option timestep="0.01" integrator="discrete"/>
  <worldbody>
    <body name="ball" pos="0 0 1">
      <freejoint/>
      <geom type="sphere" size="0.05" mass="1"/>
      <site name="tip" pos="0.05 0 0"/>
    </body>
  </worldbody>
  <actuator>
    <position name="ps" site="tip" kp="20" kv="1" gear="0 0 1 0 0 0"/>
  </actuator>
</mujoco>
"""

comptime PM = parse_xml(XML)

# The arm this integrator was wanted for, as the tree ships it: six position
# servos at kp 998 with forcerange +-3.35, friction loss on every joint,
# `cone="elliptic" impratio="10"`, fourteen meshes. Its file asks for Euler;
# both sides are switched to `discrete` here.
comptime SO101 = String("noeira/envs/robots/assets/so_arm101_tower.xml")

comptime NSTEPS = 200


def _q0() -> List[Float64]:
    # hinge, slide, ball (w x y z, unit), hinge
    return [0.5, 0.02, 0.9695359714832658, 0.1, 0.2, 0.1, -0.4]


def _v0() -> List[Float64]:
    return [1.2, -0.3, 0.7, -0.5, 0.9, 2.0]


@fieldwise_init
struct Gap(Copyable, Movable):
    var v1: Float64  # worst |d qvel| after the first step
    var v: Float64  # worst |d qvel| over the run
    var q: Float64  # worst |d qpos| over the run
    var moved: Float64  # how far MuJoCo's qvel went from the start state


def _side_by_side[DISCRETE: Bool](nsteps: Int) raises -> Gap:
    """Step both engines from the same state; `DISCRETE` picks the pair."""
    var warnings = Python.import_module("warnings")
    _ = warnings.filterwarnings("ignore")
    var mujoco = Python.import_module("mujoco")
    var builtins = Python.import_module("builtins")
    var mm = mujoco.MjModel.from_xml_string(XML)
    comptime if DISCRETE:
        assert_true(
            Int(py=mm.opt.integrator) == IntegratorType.DISCRETE,
            "fixture: MuJoCo must read the file as discrete (4); it reads "
            + String(Int(py=mm.opt.integrator)),
        )
    else:
        _ = builtins.setattr(mm.opt, "integrator", IntegratorType.EULER)
    var md = mujoco.MjData(mm)

    var fmd = parse_xml_full(expand_mjcf(XML, String("")), String(""))
    var dims = dims_from_flat(fmd, max_contacts=8, nmesh_verts=64)
    var m = Model[DT, DynDims](dims)
    build_model_runtime[DT](fmd, dims, m)
    var _sf = spec_fields_runtime[DT](fmd, dims, m)
    var d = Data[DT, DynDims, 1](dims)
    var nq = dims.get_nq()
    var nv = dims.get_nv()
    var q0 = _q0()
    var v0 = _v0()
    assert_true(
        nq == len(q0) and nv == len(v0),
        "fixture: nq/nv " + String(nq) + "/" + String(nv),
    )
    for i in range(nq):
        d.qpos.data[i] = Scalar[DT](q0[i])
        md.qpos[i] = q0[i]
    for i in range(nv):
        d.qvel.data[i] = Scalar[DT](v0[i])
        md.qvel[i] = v0[i]
        d.qfrc.data[i] = Scalar[DT](0)

    var disc = Disc(dims)
    var eul = Eul(dims)
    var g = Gap(0.0, 0.0, 0.0, 0.0)
    for step in range(nsteps):
        mujoco.mj_step(mm, md)
        comptime if DISCRETE:
            disc.step["cpu", CONTACTS=False](d, m)
        else:
            eul.step["cpu", CONTACTS=False](d, m)
        var wv = 0.0
        for i in range(nv):
            var e = abs(Float64(d.qvel.data[i]) - Float64(py=md.qvel[i]))
            if e > wv:
                wv = e
            if step == 0:
                var mv = abs(Float64(py=md.qvel[i]) - v0[i])
                if mv > g.moved:
                    g.moved = mv
        var wq = 0.0
        for i in range(nq):
            var e = abs(Float64(d.qpos.data[i]) - Float64(py=md.qpos[i]))
            if e > wq:
                wq = e
        if step == 0:
            g.v1 = wv
        if wv > g.v:
            g.v = wv
        if wq > g.q:
            g.q = wq
    return g.copy()


def _mj_first_step_qvel(integrator: Int) raises -> List[Float64]:
    var mujoco = Python.import_module("mujoco")
    var builtins = Python.import_module("builtins")
    var mm = mujoco.MjModel.from_xml_string(XML)
    _ = builtins.setattr(mm.opt, "integrator", integrator)
    var md = mujoco.MjData(mm)
    var q0 = _q0()
    var v0 = _v0()
    for i in range(len(q0)):
        md.qpos[i] = q0[i]
    for i in range(len(v0)):
        md.qvel[i] = v0[i]
    mujoco.mj_step(mm, md)
    var out = List[Float64]()
    for i in range(len(v0)):
        out.append(Float64(py=md.qvel[i]))
    return out^


def test_the_option_reaches_both_parsers() raises:
    """Parsed is not honoured, but unparsed is certainly not."""
    print("=== <option integrator='discrete'> is read ===")
    var fmd = parse_xml_full(expand_mjcf(XML, String("")), String(""))
    print("  runtime parser", fmd.integrator, "  comptime parser", PM.INTEGRATOR)
    assert_true(
        fmd.integrator == IntegratorType.DISCRETE,
        "the runtime parser reads integrator='discrete' as "
        + String(fmd.integrator) + "; until 29 Nov 2026 it fell through to"
        " Euler with nothing said.",
    )
    assert_true(
        PM.INTEGRATOR == IntegratorType.DISCRETE,
        "the comptime parser reads integrator='discrete' as "
        + String(PM.INTEGRATOR),
    )
    print("  PASS")


def test_the_fixture_tells_the_integrators_apart() raises:
    """MuJoCo alone: discrete and Euler must disagree on this model."""
    print("=== MuJoCo, first step: discrete vs Euler ===")
    var vd = _mj_first_step_qvel(IntegratorType.DISCRETE)
    var ve = _mj_first_step_qvel(IntegratorType.EULER)
    var gap = 0.0
    for i in range(len(vd)):
        var e = abs(vd[i] - ve[i])
        if e > gap:
            gap = e
    print("  worst |qvel(discrete) - qvel(Euler)| =", gap)
    assert_true(
        gap > 1e-2,
        "MuJoCo's discrete and Euler steps differ by only " + String(gap)
        + " on this fixture; the gate below could then be passed by an"
        " integrator that never built the metric.",
    )
    print("  PASS")


def test_discrete_matches_mujoco_step_for_step() raises:
    """The metric's joint classes, against MuJoCo 4's own answer."""
    print("=== discrete: hinge / slide / ball springs and dampers ===")
    var g = _side_by_side[True](NSTEPS)
    print("  after 1 step: |d qvel| =", g.v1, "  (MuJoCo moved qvel by", g.moved, ")")
    print("  over", NSTEPS, "steps: worst |d qvel| =", g.v, " worst |d qpos| =", g.q)
    assert_true(
        g.moved > 1.0,
        "the first step barely moved qvel (" + String(g.moved)
        + "); the comparison would be of the start state with itself",
    )
    assert_true(
        g.v1 < 1e-11,
        "one discrete step is " + String(g.v1) + " from MuJoCo 4.0.1. On this"
        " fixture 43.4 is the metric missing entirely (an explicit step),"
        " 0.96 is Euler's own answer, and 0.15 is the diagonal without the"
        " shift `-h*K*qvel`.",
    )
    assert_true(
        g.v < 1e-9 and g.q < 1e-9,
        String(NSTEPS) + " discrete steps drift " + String(g.v) + " / "
        + String(g.q) + " from MuJoCo 4.0.1",
    )
    print("  PASS")


def test_euler_is_still_euler() raises:
    """The control: the same model on Euler, both sides."""
    print("=== Euler on the same model (the control) ===")
    var g = _side_by_side[False](NSTEPS)
    print("  after 1 step: |d qvel| =", g.v1)
    print("  over", NSTEPS, "steps: worst |d qvel| =", g.v, " worst |d qpos| =", g.q)
    assert_true(
        g.v1 < 1e-11 and g.v < 1e-9 and g.q < 1e-9,
        "our Euler no longer reproduces MuJoCo's Euler on this model ("
        + String(g.v1) + " / " + String(g.v) + " / " + String(g.q)
        + "); the discrete wiring must leave Euler exactly as it was.",
    )
    print("  PASS")


def test_tumbling_free_body_matches_mujoco() raises:
    """`mj_discreteGyro`: the local, unsymmetric six-row solve."""
    print("=== discrete: a tumbling, damped free box ===")
    var warnings = Python.import_module("warnings")
    _ = warnings.filterwarnings("ignore")
    var mujoco = Python.import_module("mujoco")
    var mm = mujoco.MjModel.from_xml_string(XML_FREE)
    assert_true(
        Int(py=mm.opt.integrator) == IntegratorType.DISCRETE,
        "fixture: MuJoCo must read the file as discrete",
    )
    var md = mujoco.MjData(mm)
    var fmd = parse_xml_full(expand_mjcf(XML_FREE, String("")), String(""))
    var dims = dims_from_flat(fmd, max_contacts=8, nmesh_verts=64)
    var m = Model[DT, DynDims](dims)
    build_model_runtime[DT](fmd, dims, m)
    var sf = spec_fields_runtime[DT](fmd, dims, m)
    var d = Data[DT, DynDims, 1](dims)
    for i in range(dims.get_nq()):
        d.qpos.data[i] = sf.qpos0.data[i]
    var v0: List[Float64] = [0.3, -0.2, 0.5, 1.0, 5.0, 2.0]
    for i in range(6):
        d.qvel.data[i] = Scalar[DT](v0[i])
        md.qvel[i] = v0[i]
        d.qfrc.data[i] = Scalar[DT](0)
    var disc = Disc(dims)
    var v1 = 0.0
    var wv = 0.0
    var wq = 0.0
    comptime FREE_STEPS = 500
    for step in range(FREE_STEPS):
        mujoco.mj_step(mm, md)
        disc.step["cpu", CONTACTS=False](d, m)
        var ev = 0.0
        for i in range(6):
            var e = abs(Float64(d.qvel.data[i]) - Float64(py=md.qvel[i]))
            if e > ev:
                ev = e
        for i in range(7):
            var e = abs(Float64(d.qpos.data[i]) - Float64(py=md.qpos[i]))
            if e > wq:
                wq = e
        if step == 0:
            v1 = ev
        if ev > wv:
            wv = ev
    var spin = 0.0
    for i in range(3, 6):
        var w = abs(Float64(py=md.qvel[i]))
        if w > spin:
            spin = w
    print("  after 1 step: |d qvel| =", v1)
    print("  over", FREE_STEPS, "steps: worst |d qvel| =", wv,
          " worst |d qpos| =", wq, "  (still spinning at", spin, ")")
    assert_true(
        spin > 2.0,
        "the box stopped tumbling (" + String(spin) + "); the gyroscopic"
        " term would be exercised by nothing",
    )
    assert_true(
        v1 < 1e-11,
        "one discrete step of a tumbling free body is " + String(v1)
        + " from MuJoCo 4.0.1; without the local `Mtilde + h*B` solve the"
        " symmetric metric alone leaves the gyroscopic term explicit.",
    )
    assert_true(
        wv < 1e-8 and wq < 1e-8,
        String(FREE_STEPS) + " steps drift " + String(wv) + " / "
        + String(wq) + " from MuJoCo 4.0.1",
    )
    print("  PASS")


def test_servos_match_mujoco() raises:
    """`mj_effActuation` on one-dof transmissions, clamped and not."""
    print("=== discrete: position and velocity servos in the metric ===")
    var warnings = Python.import_module("warnings")
    _ = warnings.filterwarnings("ignore")
    var mujoco = Python.import_module("mujoco")
    var mm = mujoco.MjModel.from_xml_string(XML_SERVO)
    assert_true(
        Int(py=mm.opt.integrator) == IntegratorType.DISCRETE,
        "fixture: MuJoCo must read the file as discrete",
    )
    var md = mujoco.MjData(mm)
    var fmd = parse_xml_full(expand_mjcf(XML_SERVO, String("")), String(""))
    var dims = dims_from_flat(fmd, max_contacts=8, nmesh_verts=64)
    var m = Model[DT, DynDims](dims)
    build_model_runtime[DT](fmd, dims, m)
    var sf = spec_fields_runtime[DT](fmd, dims, m)
    var d = Data[DT, DynDims, 1](dims)
    var nq = dims.get_nq()
    var nv = dims.get_nv()
    var nact = dims.get_nact()
    assert_true(
        nact == 4 and nv == 4,
        "fixture: 4 actuators on 4 dofs; got " + String(nact) + " / "
        + String(nv),
    )
    for i in range(nq):
        d.qpos.data[i] = sf.qpos0.data[i]
    var ctrl: List[Float64] = [0.4, -0.3, 1.5, 0.05]
    for i in range(nact):
        md.ctrl[i] = ctrl[i]
    var act = List[Scalar[DT]](length=nact, fill=Scalar[DT](0))
    var disc = Disc(dims)
    comptime SERVO_STEPS = 300
    var v1 = 0.0
    var wv = 0.0
    var wq = 0.0
    var vmax = 0.0
    var n_sat = 0
    var n_free = 0
    for step in range(SERVO_STEPS):
        mujoco.mj_step(mm, md)
        apply_actions_fields[DT](sf, d, ctrl, act, fmd.timestep)
        disc.step["cpu", CONTACTS=False](d, m)
        # MuJoCo's own clamp state of the fourth servo, for the coverage count
        var f4 = abs(Float64(py=md.actuator_force[3]))
        if f4 >= 3.0:
            n_sat += 1
        else:
            n_free += 1
        var ev = 0.0
        for i in range(nv):
            var mv = Float64(py=md.qvel[i])
            var e = abs(Float64(d.qvel.data[i]) - mv)
            if e > ev:
                ev = e
            if abs(mv) > vmax:
                vmax = abs(mv)
        for i in range(nq):
            var e = abs(Float64(d.qpos.data[i]) - Float64(py=md.qpos[i]))
            if e > wq:
                wq = e
        if step == 0:
            v1 = ev
        if ev > wv:
            wv = ev
    print("  after 1 step: |d qvel| =", v1)
    print("  over", SERVO_STEPS, "steps: worst |d qvel| =", wv,
          " worst |d qpos| =", wq)
    print("  MuJoCo's max |qvel|", vmax, "  fourth servo clamped on", n_sat,
          "steps, free on", n_free)
    assert_true(
        n_sat > 20 and n_free > 20,
        "the fourth servo must spend steps on BOTH sides of its forcerange"
        " (clamped " + String(n_sat) + ", free " + String(n_free)
        + "), or the skip rule is exercised one way only",
    )
    assert_true(
        vmax < 100.0,
        "MuJoCo's own discrete step ran away (" + String(vmax)
        + "); the fixture no longer shows a stable stiff servo",
    )
    assert_true(
        v1 < 1e-10,
        "one discrete step with servos is " + String(v1) + " from MuJoCo"
        " 4.0.1. On this fixture implicitfast's first step is 227 away and"
        " Euler's 990: a value of that size is `kp` missing from the metric.",
    )
    assert_true(
        wv < 1e-7 and wq < 1e-8,
        String(SERVO_STEPS) + " steps drift " + String(wv) + " / "
        + String(wq) + " from MuJoCo 4.0.1",
    )
    print("  PASS")


@fieldwise_init
struct SolveRun(Copyable, Movable):
    var v1: Float64  # worst |d qvel| after the first step
    var v: Float64  # worst |d qvel| over the run
    var q: Float64  # worst |d qpos| over the run
    var row_steps: Int  # steps on which MuJoCo had constraint rows
    var few_steps: Int  # steps on which it had at most two contacts
    var many_steps: Int  # steps on which it had three or more
    var max_rows: Int


def _solver_run[ELLIPTIC: Bool = False, POSE: Bool = False](
    xml: String, v0: List[Float64], ctrl: List[Float64], nsteps: Int,
    tol: Float64 = 0.0,
) raises -> SolveRun:
    """Both engines through their Newton solve, from the same state.

    `POSE` adds the pose pass after the actuation routine, as an environment
    does: the forces of actuators on sites and spatial tendons and of spatial
    tendons' springs, and their servos' "live this step" flags.

    `tol > 0` sets `opt.tolerance` on BOTH sides. ⚠ At the default 1e-8
    MuJoCo's Newton stops a step early often enough that its own trajectory
    moves when the tolerance is tightened — by 1.0e-5 on `qvel` over the
    elliptic fixture's 240 steps, measured on MuJoCo alone (1e-8 against
    1e-14). So a comparison at the default measures two solvers' stopping
    points as much as the integrator, and the converged pass is the sharp one:
    8.5e-14 on `qvel` over the pyramidal fixture's 240 steps and 1.3e-12 over
    the elliptic one's, against 5.9e-11 and 1.4e-8 at the default.
    """
    var warnings = Python.import_module("warnings")
    _ = warnings.filterwarnings("ignore")
    var mujoco = Python.import_module("mujoco")
    var builtins = Python.import_module("builtins")
    var mm = mujoco.MjModel.from_xml_string(xml)
    if tol > 0.0:
        _ = builtins.setattr(mm.opt, "tolerance", tol)
    assert_true(
        Int(py=mm.opt.integrator) == IntegratorType.DISCRETE,
        "fixture: MuJoCo must read the file as discrete",
    )
    var md = mujoco.MjData(mm)
    var fmd = parse_xml_full(expand_mjcf(xml, String("")), String(""))
    var dims = dims_from_flat(fmd, max_contacts=16, nmesh_verts=64)
    var m = Model[DT, DynDims](dims)
    build_model_runtime[DT](fmd, dims, m)
    var sf = spec_fields_runtime[DT](fmd, dims, m)
    if tol > 0.0:
        m.meta.data[MODEL_META_IDX_SOLVER_TOLERANCE] = Scalar[DT](tol)
    var d = Data[DT, DynDims, 1](dims)
    var nq = dims.get_nq()
    var nv = dims.get_nv()
    var nact = dims.get_nact()
    assert_true(
        nv == len(v0) and nact == len(ctrl),
        "fixture: nv/nact " + String(nv) + "/" + String(nact),
    )
    for i in range(nq):
        d.qpos.data[i] = sf.qpos0.data[i]
    for i in range(nv):
        d.qvel.data[i] = Scalar[DT](v0[i])
        md.qvel[i] = v0[i]
        d.qfrc.data[i] = Scalar[DT](0)
    for i in range(nact):
        md.ctrl[i] = ctrl[i]
    var act = List[Scalar[DT]](length=nact if nact > 0 else 1, fill=Scalar[DT](0))
    var disc = Disc(dims)
    var disc_e = DiscEll(dims)
    var r = SolveRun(0.0, 0.0, 0.0, 0, 0, 0, 0)
    for step in range(nsteps):
        mujoco.mj_step(mm, md)
        var rows = Int(py=md.nefc)
        if rows > 0:
            r.row_steps += 1
        if Int(py=md.ncon) <= 2:
            r.few_steps += 1
        else:
            r.many_steps += 1
        if rows > r.max_rows:
            r.max_rows = rows
        apply_actions_fields[DT](sf, d, ctrl, act, fmd.timestep)
        comptime if ELLIPTIC:
            comptime if POSE:
                apply_pose_transmission[DT](
                    sf, m, d, disc_e.scratch, ctrl, act, fmd.timestep
                )
            disc_e.step["cpu"](d, m)
        else:
            comptime if POSE:
                apply_pose_transmission[DT](
                    sf, m, d, disc.scratch, ctrl, act, fmd.timestep
                )
            disc.step["cpu"](d, m)
        var ev = 0.0
        for i in range(nv):
            var e = abs(Float64(d.qvel.data[i]) - Float64(py=md.qvel[i]))
            if e > ev:
                ev = e
        for i in range(nq):
            var e = abs(Float64(d.qpos.data[i]) - Float64(py=md.qpos[i]))
            if e > r.q:
                r.q = e
        if step == 0:
            r.v1 = ev
        if ev > r.v:
            r.v = ev
    return r.copy()


def test_limits_and_friction_loss_match_mujoco() raises:
    """Limit and friction-loss rows, implicit, with a servo in the metric."""
    print("=== discrete: joint limits and friction loss through Newton ===")
    var v0: List[Float64] = [0.0, 3.0, 2.0, 0.5]
    var ctrl: List[Float64] = [1.2]
    var r = _solver_run(XML_LIMITS, v0, ctrl, 300)
    print("  after 1 step: |d qvel| =", r.v1)
    print("  over 300 steps: worst |d qvel| =", r.v, " worst |d qpos| =", r.q)
    print("  MuJoCo had rows on", r.row_steps, "steps, at most", r.max_rows)
    assert_true(
        r.row_steps == 300 and r.max_rows >= 3,
        "the fixture must keep its friction-loss row every step and reach"
        " three or more rows at once; MuJoCo had rows on "
        + String(r.row_steps) + " steps, at most " + String(r.max_rows),
    )
    assert_true(
        r.v1 < 1e-9,
        "one step with implicit limit and friction rows is " + String(r.v1)
        + " from MuJoCo 4.0.1",
    )
    assert_true(
        r.v < 1e-6 and r.q < 1e-7,
        "300 steps drift " + String(r.v) + " / " + String(r.q)
        + " from MuJoCo 4.0.1",
    )
    print("  PASS")


def _mj_integrator_gap(
    xml: String, v0: List[Float64], ctrl: List[Float64], nsteps: Int
) raises -> Float64:
    """Worst |d qvel| between MuJoCo's own `discrete` and Euler on `xml`."""
    var mujoco = Python.import_module("mujoco")
    var builtins = Python.import_module("builtins")
    var ma = mujoco.MjModel.from_xml_string(xml)
    var mb = mujoco.MjModel.from_xml_string(xml)
    _ = builtins.setattr(mb.opt, "integrator", IntegratorType.EULER)
    var da = mujoco.MjData(ma)
    var db = mujoco.MjData(mb)
    for i in range(len(v0)):
        da.qvel[i] = v0[i]
        db.qvel[i] = v0[i]
    for i in range(len(ctrl)):
        da.ctrl[i] = ctrl[i]
        db.ctrl[i] = ctrl[i]
    var gap = 0.0
    for _ in range(nsteps):
        mujoco.mj_step(ma, da)
        mujoco.mj_step(mb, db)
        for i in range(len(v0)):
            var e = abs(Float64(py=da.qvel[i]) - Float64(py=db.qvel[i]))
            if e > gap:
                gap = e
    return gap


def test_equalities_match_mujoco() raises:
    """Connect, weld and joint equality rows, implicit, on both solver legs.

    Measured, both solvers converged: 1.4e-14 on `qvel` after one step and
    1.4e-11 over 200, on either leg. MuJoCo's own `discrete` and Euler are
    apart on every group of dofs of this fixture — 169 rad/s on the closed
    loop (its undamped hinge rings under Euler), 0.7 on the welded box, 0.2
    on the coupled hinges, 0.07 on the free body.

    ⚠ MUTATED ONCE EACH, 29 Nov 2026, and every one is seen after ONE step:
      the builder not told about `discrete` (pyramidal leg)   0.73
      the gyro pass not looking at the equalities             0.92
      `J̇·v` not divided by the row factor                     2.0e-2
      no metric factor on the rows' `diagA` (elliptic leg)    1.5e-3
    """
    print("=== discrete: equality rows through Newton ===")
    # h1 h2 | s1 h3 | box (6) | k1 k2 | spin (6)
    var v0: List[Float64] = [
        1.0, 0.0, 0.0, 0.0, 0.3, 0.1, -0.2, 1.0, 2.0, 0.5, 3.0, 0.0,
        0.2, -0.1, 0.3, 4.0, -3.0, 2.0,
    ]
    var ctrl: List[Float64] = [0.5]
    var gap = _mj_integrator_gap(String(XML_EQ_ROWS), v0, ctrl, 200)
    print("  MuJoCo discrete vs MuJoCo Euler over 200 steps: |d qvel| =", gap)
    assert_true(
        gap > 1e-3,
        "the fixture does not tell the integrators apart (" + String(gap)
        + "); the bounds below would hold for an Euler step",
    )
    var r = _solver_run(String(XML_EQ_ROWS), v0, ctrl, 200, 1e-14)
    print("  pyramidal leg, after 1 step: |d qvel| =", r.v1)
    print("  pyramidal leg, 200 steps: worst |d qvel| =", r.v,
          " worst |d qpos| =", r.q, "; MuJoCo rows:", r.max_rows)
    assert_true(
        r.row_steps == 200 and r.max_rows == 10,
        "the fixture has 3 + 6 + 1 equality rows on every step; MuJoCo had"
        " rows on " + String(r.row_steps) + " steps, at most "
        + String(r.max_rows),
    )
    assert_true(
        r.v1 < 1e-10,
        "one step with implicit equality rows is " + String(r.v1)
        + " from MuJoCo 4.0.1 (pyramidal leg)",
    )
    assert_true(
        r.v < 1e-9 and r.q < 1e-10,
        "200 steps with equality rows drift " + String(r.v) + " / "
        + String(r.q) + " from MuJoCo 4.0.1 (pyramidal leg, both solvers"
        " converged); MuJoCo's own discrete and Euler are " + String(gap)
        + " apart",
    )
    var xe = String(XML_EQ_ROWS).replace(
        "cone=\"pyramidal\"", "cone=\"elliptic\""
    )
    var re = _solver_run[ELLIPTIC=True](xe, v0, ctrl, 200, 1e-14)
    print("  elliptic leg, after 1 step: |d qvel| =", re.v1)
    print("  elliptic leg, 200 steps: worst |d qvel| =", re.v,
          " worst |d qpos| =", re.q)
    assert_true(
        re.row_steps == 200 and re.max_rows == 10,
        "elliptic leg: MuJoCo had rows on " + String(re.row_steps)
        + " steps, at most " + String(re.max_rows),
    )
    assert_true(
        re.v1 < 1e-10 and re.v < 1e-9 and re.q < 1e-10,
        "elliptic leg: " + String(re.v1) + " after one step, "
        + String(re.v) + " / " + String(re.q) + " over 200, from MuJoCo"
        " 4.0.1",
    )
    print("  PASS")


def test_tendon_rows_match_mujoco() raises:
    """A fixed tendon's limit and equality rows, implicit, on both legs.

    Measured, both solvers converged: 4.0e-15 on `qvel` after one step and
    2.8e-14 over 300, on either leg; MuJoCo's own discrete and Euler are 4.3
    apart on this fixture.

    ⚠ MUTATED ONCE EACH, 29 Nov 2026:
      the limit row without the substitution          0.73 over the run
          (the first step is unchanged: no limit is active yet)
      the equality builder not told (pyramidal leg)   0.22 after one step
      the limit builder not told (elliptic leg)       2.7 over the run
    """
    print("=== discrete: fixed-tendon limit and equality rows ===")
    # h1 h2 | h3 | s1 h4 | k1 k2
    var v0: List[Float64] = [1.0, -2.0, 3.0, 1.5, 6.0, 3.0, 0.0]
    var ctrl = List[Float64]()
    var gap = _mj_integrator_gap(String(XML_TEN_ROWS), v0, ctrl, 300)
    print("  MuJoCo discrete vs MuJoCo Euler over 300 steps: |d qvel| =", gap)
    assert_true(
        gap > 1e-3,
        "the fixture does not tell the integrators apart (" + String(gap)
        + ")",
    )
    var r = _solver_run(String(XML_TEN_ROWS), v0, ctrl, 300, 1e-14)
    print("  pyramidal leg, after 1 step: |d qvel| =", r.v1)
    print("  pyramidal leg, 300 steps: worst |d qvel| =", r.v,
          " worst |d qpos| =", r.q, "; MuJoCo rows at most:", r.max_rows)
    assert_true(
        r.row_steps == 300 and r.max_rows == 3,
        "the fixture has its equality row on every step and both limits at"
        " once on some; MuJoCo had rows on " + String(r.row_steps)
        + " steps, at most " + String(r.max_rows),
    )
    assert_true(
        r.v1 < 1e-10 and r.v < 1e-9 and r.q < 1e-10,
        "pyramidal leg: " + String(r.v1) + " after one step, " + String(r.v)
        + " / " + String(r.q) + " over 300, from MuJoCo 4.0.1 (both solvers"
        " converged); MuJoCo's own discrete and Euler are " + String(gap)
        + " apart",
    )
    var xe = String(XML_TEN_ROWS).replace(
        "cone=\"pyramidal\"", "cone=\"elliptic\""
    )
    var re = _solver_run[ELLIPTIC=True](xe, v0, ctrl, 300, 1e-14)
    print("  elliptic leg, after 1 step: |d qvel| =", re.v1)
    print("  elliptic leg, 300 steps: worst |d qvel| =", re.v,
          " worst |d qpos| =", re.q)
    assert_true(
        re.row_steps == 300 and re.max_rows == 3,
        "elliptic leg: MuJoCo had rows on " + String(re.row_steps)
        + " steps, at most " + String(re.max_rows),
    )
    assert_true(
        re.v1 < 1e-10 and re.v < 1e-9 and re.q < 1e-10,
        "elliptic leg: " + String(re.v1) + " after one step, "
        + String(re.v) + " / " + String(re.q) + " over 300, from MuJoCo"
        " 4.0.1",
    )
    print("  PASS")


def test_tendon_springs_match_mujoco() raises:
    """A fixed tendon's spring and damper in the metric, on both legs.

    The term is `(h^2*k + h*b) * J'J` in MuJoCo's metric and ONE always-active
    quadratic row per tendon in this solve (`build_tendon_metric_rows` says
    why it is not added to `M`). Measured, both solvers converged: 8.0e-15 on
    `qvel` after one step, 3.6e-14 over 300, on either leg.

    ⚠ MUTATED ONCE EACH, 29 Nov 2026, every one seen after ONE step:
      the metric rows given the `diagA` factor (pyramidal)   1.5
      the same on the elliptic leg                           1.5
      the row without its shift (bias zero)                  1.2
      the spring's deadband ignored                          1.3
      the weights without the tendons' diagonal              5.8e-3
    """
    print("=== discrete: fixed-tendon springs and dampers in the metric ===")
    # h1 h2 | h3 | s1 h4 | k1 k2
    var v0: List[Float64] = [1.0, -2.0, 3.0, 1.5, 6.0, 3.0, 0.0]
    var ctrl = List[Float64]()
    var gap = _mj_integrator_gap(String(XML_TEN_SPRING), v0, ctrl, 300)
    print("  MuJoCo discrete vs MuJoCo Euler over 300 steps: |d qvel| =", gap)
    assert_true(
        gap > 1e-3,
        "the fixture does not tell the integrators apart (" + String(gap)
        + ")",
    )
    var r = _solver_run(String(XML_TEN_SPRING), v0, ctrl, 300, 1e-14)
    print("  pyramidal leg, after 1 step: |d qvel| =", r.v1)
    print("  pyramidal leg, 300 steps: worst |d qvel| =", r.v,
          " worst |d qpos| =", r.q, "; MuJoCo rows at most:", r.max_rows)
    assert_true(
        r.row_steps == 300 and r.max_rows >= 2,
        "the fixture has its equality row on every step and a limit on"
        " some; MuJoCo had rows on " + String(r.row_steps) + " steps, at most "
        + String(r.max_rows),
    )
    assert_true(
        r.v1 < 1e-10 and r.v < 1e-9 and r.q < 1e-10,
        "pyramidal leg: " + String(r.v1) + " after one step, " + String(r.v)
        + " / " + String(r.q) + " over 300, from MuJoCo 4.0.1 (both solvers"
        " converged); MuJoCo's own discrete and Euler are " + String(gap)
        + " apart",
    )
    var xe = String(XML_TEN_SPRING).replace(
        "cone=\"pyramidal\"", "cone=\"elliptic\""
    )
    var re = _solver_run[ELLIPTIC=True](xe, v0, ctrl, 300, 1e-14)
    print("  elliptic leg, after 1 step: |d qvel| =", re.v1)
    print("  elliptic leg, 300 steps: worst |d qvel| =", re.v,
          " worst |d qpos| =", re.q)
    assert_true(
        re.v1 < 1e-10 and re.v < 1e-9 and re.q < 1e-10,
        "elliptic leg: " + String(re.v1) + " after one step, "
        + String(re.v) + " / " + String(re.q) + " over 300, from MuJoCo"
        " 4.0.1",
    )
    print("  PASS")


def _mj_clamped_steps(
    xml: String, v0: List[Float64], ctrl: List[Float64], nsteps: Int, act: Int
) raises -> Tuple[Int, Int]:
    """(steps with actuator `act` at its forcerange, steps without), MuJoCo."""
    var mujoco = Python.import_module("mujoco")
    var mm = mujoco.MjModel.from_xml_string(xml)
    var md = mujoco.MjData(mm)
    for i in range(len(v0)):
        md.qvel[i] = v0[i]
    for i in range(len(ctrl)):
        md.ctrl[i] = ctrl[i]
    var lo = Float64(py=mm.actuator_forcerange[act][0])
    var hi = Float64(py=mm.actuator_forcerange[act][1])
    var clamped = 0
    var free = 0
    for _ in range(nsteps):
        mujoco.mj_step(mm, md)
        var f = Float64(py=md.actuator_force[act])
        if f <= lo or f >= hi:
            clamped += 1
        else:
            free += 1
    return (clamped, free)


def test_tendon_servos_match_mujoco() raises:
    """Servos on fixed tendons in the metric, saturation included, both legs.

    Measured, both solvers converged: 1.4e-14 on `qvel` after one step,
    1.6e-14 (pyramidal) and 2.0e-14 (elliptic) over 300; 2.1e-14 with
    `dampratio` in place of `kv`.

    ⚠ MUTATED ONCE EACH, 29 Nov 2026:
      the saturation flag not read (row always live)      12.7 after one step
      the moment without the gear                         9.1 after one step
      no servo rows on the elliptic leg                   54 after one step
      the row without its shift (bias zero)               2.8 over the run
      the weights without the servos' diagonal            0.23 over the run
      no refresh of the gains after `dampratio`           3.6 (that variant)
    ⚠ THE FIFTH ONE PASSED ON THE FIRST VERSION OF THE FIXTURE, whose only
    constraint row sat on a servo that was clamped whenever the row was
    active. See the note on `XML_TEN_SERVO`.
    """
    print("=== discrete: servos over several dofs (fixed-tendon transmissions) ===")
    # h1 h2 | h3 | s1 h4
    var v0: List[Float64] = [1.0, -2.0, 3.0, 1.5, 6.0]
    var ctrl: List[Float64] = [0.5, 0.4, -1.0]
    var gap = _mj_integrator_gap(String(XML_TEN_SERVO), v0, ctrl, 300)
    var cl = _mj_clamped_steps(String(XML_TEN_SERVO), v0, ctrl, 300, 1)
    print("  MuJoCo discrete vs MuJoCo Euler over 300 steps: |d qvel| =", gap)
    print("  the tendon position servo is at its forcerange on", cl[0],
          "steps, free on", cl[1])
    assert_true(
        gap > 1e-3,
        "the fixture does not tell the integrators apart (" + String(gap)
        + ")",
    )
    assert_true(
        cl[0] > 10 and cl[1] > 100,
        "the tendon servo must be clamped on some steps and free on most, or"
        " the rule that takes a saturated servo out of the metric runs one"
        " way only; got " + String(cl[0]) + " / " + String(cl[1]),
    )
    var r = _solver_run(String(XML_TEN_SERVO), v0, ctrl, 300, 1e-14)
    print("  pyramidal leg, after 1 step: |d qvel| =", r.v1)
    print("  pyramidal leg, 300 steps: worst |d qvel| =", r.v,
          " worst |d qpos| =", r.q, "; MuJoCo rows on", r.row_steps, "steps")
    assert_true(
        r.row_steps > 100,
        "the tendon under the velocity servo must be at its limit on many"
        " steps, or no constraint row reads the servos' share of the metric;"
        " MuJoCo had rows on " + String(r.row_steps),
    )
    assert_true(
        r.v1 < 1e-10 and r.v < 1e-9 and r.q < 1e-10,
        "pyramidal leg: " + String(r.v1) + " after one step, " + String(r.v)
        + " / " + String(r.q) + " over 300, from MuJoCo 4.0.1 (both solvers"
        " converged); MuJoCo's own discrete and Euler are " + String(gap)
        + " apart",
    )
    var xe = String(XML_TEN_SERVO).replace(
        "cone=\"pyramidal\"", "cone=\"elliptic\""
    )
    var re = _solver_run[ELLIPTIC=True](xe, v0, ctrl, 300, 1e-14)
    print("  elliptic leg, after 1 step: |d qvel| =", re.v1)
    print("  elliptic leg, 300 steps: worst |d qvel| =", re.v,
          " worst |d qpos| =", re.q)
    assert_true(
        re.v1 < 1e-10 and re.v < 1e-9 and re.q < 1e-10,
        "elliptic leg: " + String(re.v1) + " after one step, "
        + String(re.v) + " / " + String(re.q) + " over 300, from MuJoCo"
        " 4.0.1",
    )
    # ── the same servo with `dampratio` in place of `kv` ─────────────────
    # The runtime loader turns `dampratio` into a `kv` AFTER the model is
    # built, and the record the row reads (`Model.act_efm`) is filled at
    # model build: without the refresh in `build_actuator_damping` the row
    # would carry `gv = 0`.
    var xd = String(XML_TEN_SERVO).replace(
        "tendon=\"grip\" kp=\"200\" kv=\"4\"",
        "tendon=\"grip\" kp=\"200\" dampratio=\"0.8\"",
    )
    assert_true(
        "dampratio" in xd, "fixture: the dampratio variant was not made"
    )
    var rd = _solver_run(xd, v0, ctrl, 300, 1e-14)
    print("  dampratio variant, after 1 step: |d qvel| =", rd.v1)
    print("  dampratio variant, 300 steps: worst |d qvel| =", rd.v,
          " worst |d qpos| =", rd.q)
    assert_true(
        rd.v1 < 1e-10 and rd.v < 1e-9 and rd.q < 1e-10,
        "dampratio variant: " + String(rd.v1) + " after one step, "
        + String(rd.v) + " / " + String(rd.q) + " over 300, from MuJoCo"
        " 4.0.1",
    )
    print("  PASS")


def test_pose_transmissions_match_mujoco() raises:
    """Spatial tendons and servos on sites and spatial tendons, both legs.

    Their terms of the metric are rows of the solve whose Jacobian is this
    step's `ten_J` / `actuator_moment`, rebuilt from the kinematics.

    Measured, both solvers converged: 8.9e-16 on `qvel` after one step,
    2.2e-14 (pyramidal) and 2.0e-14 (elliptic) over 400.

    ⚠ MUTATED ONCE EACH, 30 Nov 2026 (`|d qvel|` over the run, pyramidal):
      the tendon servo's moment without its gear            0.068
      a site servo's `kp` left out of the metric            0.036
      the pose pass not publishing the tendon servo's flag  0.17
      the pose pass not publishing the site servos' flags   2.9
      a clamped servo left live                             0.23
      no metric row for a spatial tendon's spring           2.7
      the weights without the servos' diagonal              3.1e-3
      the servos' rows without their shift                  0.23
    """
    print("=== discrete: transmissions that follow the pose ===")
    # h1 h2 | h3 s4
    var v0: List[Float64] = [1.0, -2.0, 3.0, 1.5]
    var ctrl: List[Float64] = [0.45, 0.6, 0.3, 0.4]
    var gap = _mj_integrator_gap(String(XML_POSE), v0, ctrl, 400)
    var cl = _mj_clamped_steps(String(XML_POSE), v0, ctrl, 400, 0)
    print("  MuJoCo discrete vs MuJoCo Euler over 400 steps: |d qvel| =", gap)
    print("  the tendon position servo is at its forcerange on", cl[0],
          "steps, free on", cl[1])
    assert_true(
        gap > 1e-3,
        "the fixture does not tell the integrators apart (" + String(gap)
        + ")",
    )
    assert_true(
        cl[0] > 10 and cl[1] > 100,
        "the tendon servo must be clamped on some steps and free on most;"
        " got " + String(cl[0]) + " / " + String(cl[1]),
    )
    var r = _solver_run[POSE=True](String(XML_POSE), v0, ctrl, 400, 1e-14)
    print("  pyramidal leg, after 1 step: |d qvel| =", r.v1)
    print("  pyramidal leg, 400 steps: worst |d qvel| =", r.v,
          " worst |d qpos| =", r.q, "; MuJoCo rows on", r.row_steps, "steps")
    assert_true(
        r.row_steps > 100 and r.row_steps < 400,
        "the spatial tendon must be at its limit on many steps and off it on"
        " some; MuJoCo had rows on " + String(r.row_steps) + " of 400",
    )
    assert_true(
        r.v1 < 1e-10 and r.v < 1e-9 and r.q < 1e-10,
        "pyramidal leg: " + String(r.v1) + " after one step, " + String(r.v)
        + " / " + String(r.q) + " over 400, from MuJoCo 4.0.1 (both solvers"
        " converged); MuJoCo's own discrete and Euler are " + String(gap)
        + " apart",
    )
    var xe = String(XML_POSE).replace(
        "cone=\"pyramidal\"", "cone=\"elliptic\""
    )
    var re = _solver_run[ELLIPTIC=True, POSE=True](xe, v0, ctrl, 400, 1e-14)
    print("  elliptic leg, after 1 step: |d qvel| =", re.v1)
    print("  elliptic leg, 400 steps: worst |d qvel| =", re.v,
          " worst |d qpos| =", re.q)
    assert_true(
        re.v1 < 1e-10 and re.v < 1e-9 and re.q < 1e-10,
        "elliptic leg: " + String(re.v1) + " after one step, "
        + String(re.v) + " / " + String(re.q) + " over 400, from MuJoCo"
        " 4.0.1",
    )
    print("  PASS")


def _raises_after_actuation(xml: String) raises -> String:
    """What `Disc.step` raises on `xml` AFTER the actuation routine ran."""
    var fmd = parse_xml_full(expand_mjcf(xml, String("")), String(""))
    var dims = dims_from_flat(fmd, max_contacts=8, nmesh_verts=64)
    var m = Model[DT, DynDims](dims)
    build_model_runtime[DT](fmd, dims, m)
    var sf = spec_fields_runtime[DT](fmd, dims, m)
    var d = Data[DT, DynDims, 1](dims)
    for i in range(dims.get_nq()):
        d.qpos.data[i] = sf.qpos0.data[i]
    var nact = dims.get_nact()
    var ctrl = List[Float64]()
    for _ in range(nact):
        ctrl.append(0.0)
    var act = List[Scalar[DT]](length=nact if nact > 0 else 1, fill=Scalar[DT](0))
    apply_actions_fields[DT](sf, d, ctrl, act, fmd.timestep)
    var disc = Disc(dims)
    var msg = String("")
    try:
        disc.step["cpu"](d, m)
    except e:
        msg = String(e)
    return msg


def test_contacts_match_mujoco() raises:
    """Pyramidal contact rows, implicit; a free body in and out of contact."""
    print("=== discrete: contacts through Newton (pyramidal) ===")
    var v0: List[Float64] = [0.2, 0.0, 0.0, 2.0, 3.0, 1.0, 0.0]
    var ctrl: List[Float64] = [1.3]
    var r = _solver_run(XML_CONTACT, v0, ctrl, 240)
    print("  after 1 step: |d qvel| =", r.v1)
    print("  over 240 steps: worst |d qvel| =", r.v, " worst |d qpos| =", r.q)
    print("  MuJoCo had rows on", r.row_steps, "steps; at most two contacts on",
          r.few_steps, "steps, three or more on", r.many_steps,
          "; at most", r.max_rows, "rows")
    # ⚠ THE BOX IS IN THE AIR WHILE ONLY THE ARM TOUCHES (one or two capsule
    # contacts) and on the floor once there are three or more (measured on
    # MuJoCo: 42 steps in the air, 198 on the ground). Both must occur: the
    # free body's local solve applies in the first regime and must not in
    # the second.
    assert_true(
        r.few_steps > 20 and r.many_steps > 50 and r.max_rows >= 8,
        "the fixture must have the free box both in the air and on the"
        " floor; got " + String(r.few_steps) + " / " + String(r.many_steps)
        + " steps, at most " + String(r.max_rows) + " rows",
    )
    assert_true(
        r.v1 < 1e-9,
        "one step is " + String(r.v1) + " from MuJoCo 4.0.1",
    )
    assert_true(
        r.v < 1e-8 and r.q < 1e-10,
        "240 steps with contacts drift " + String(r.v) + " / "
        + String(r.q) + " from MuJoCo 4.0.1 at the default tolerance"
        " (measured 5.9e-11 / 4.3e-13, which is exactly how far MuJoCo's own"
        " trajectory is from its converged one)",
    )
    var rc = _solver_run(XML_CONTACT, v0, ctrl, 240, 1e-14)
    print("  both solvers converged (tolerance 1e-14): worst |d qvel| =", rc.v,
          " worst |d qpos| =", rc.q)
    # Measured 8.5e-14 / 1.9e-15.
    assert_true(
        rc.v < 1e-11 and rc.q < 2e-13,
        "with both solvers converged, 240 steps drift " + String(rc.v)
        + " / " + String(rc.q) + " from MuJoCo 4.0.1",
    )
    print("  PASS")


def test_elliptic_contacts_match_mujoco() raises:
    """The elliptic cone, `impratio` 10, torsional friction; a limit, a friction loss."""
    print("=== discrete: contacts through Newton (elliptic, condim 4) ===")
    var v0: List[Float64] = [0.2, 0.0, 0.0, 2.0, 3.0, 1.0, 0.0, 4.0]
    var ctrl: List[Float64] = [1.3]
    var r = _solver_run[True](XML_ELLIPTIC, v0, ctrl, 240)
    print("  after 1 step: |d qvel| =", r.v1)
    print("  over 240 steps: worst |d qvel| =", r.v, " worst |d qpos| =", r.q)
    print("  MuJoCo had rows on", r.row_steps, "steps; at most two contacts on",
          r.few_steps, "steps, three or more on", r.many_steps,
          "; at most", r.max_rows, "rows")
    # Measured on MuJoCo alone: 1,210 elliptic rows, 236 limit rows and 240
    # friction-loss rows over the run, at most 26 at once.
    assert_true(
        r.few_steps > 20 and r.many_steps > 50 and r.max_rows >= 20,
        "the fixture must have the free box both in the air and on the"
        " floor, with the arm's limit and friction loss active; got "
        + String(r.few_steps) + " / " + String(r.many_steps)
        + " steps, at most " + String(r.max_rows) + " rows",
    )
    assert_true(
        r.v1 < 1e-9,
        "one step is " + String(r.v1) + " from MuJoCo 4.0.1",
    )
    assert_true(
        r.v < 1e-5 and r.q < 1e-7,
        "240 steps with elliptic contacts drift " + String(r.v) + " / "
        + String(r.q) + " from MuJoCo 4.0.1 at the default tolerance"
        " (measured 1.4e-8 / 1.2e-10; MuJoCo's own trajectory moves by"
        " 1.0e-5 / 8.2e-8 between tolerance 1e-8 and 1e-14)",
    )
    var rc = _solver_run[True](XML_ELLIPTIC, v0, ctrl, 240, 1e-14)
    print("  both solvers converged (tolerance 1e-14): worst |d qvel| =", rc.v,
          " worst |d qpos| =", rc.q)
    # Measured 1.3e-12 / 1.1e-14.
    assert_true(
        rc.v < 1e-10 and rc.q < 1e-12,
        "with both solvers converged, 240 elliptic steps drift "
        + String(rc.v) + " / " + String(rc.q) + " from MuJoCo 4.0.1",
    )
    print("  PASS")


def test_stiff_elliptic_contacts_match_mujoco41() raises:
    """An elliptic contact the step cannot resolve keeps its friction's weight.

    The fixture above with `solref="0.004 1"` on the floor and the box, at a step
    of 0.005: `h^2*K*imp > 1`, so the normal row is replaced by the stiffest one
    with no restitution. Since 4.1 (`25cb03d1e`) the friction rows take their `R`
    from the normal row as it was BEFORE that (`discrete_friction_scale`), and
    `mu` differs a contact. Under 4.0 this is another problem, and not compared.
    """
    print("=== discrete: elliptic contacts the step cannot resolve ===")
    var mujoco = Python.import_module("mujoco")
    var parts = mujoco.__version__.split(".")
    var ver = 100 * atol(String(parts[0])) + atol(String(parts[1]))
    var xml = String(XML_ELLIPTIC).replace(
        'condim="4"', 'condim="4" solref="0.004 1"'
    )
    var v0: List[Float64] = [0.2, 0.0, 0.0, 2.0, 3.0, 1.0, 0.0, 4.0]
    var ctrl: List[Float64] = [1.3]

    # MuJoCo alone: how many normal rows were replaced (`h^2*K*imp` is then 1)?
    var mm = mujoco.MjModel.from_xml_string(xml)
    var md = mujoco.MjData(mm)
    for i in range(len(v0)):
        md.qvel[i] = v0[i]
    md.ctrl[0] = ctrl[0]
    var h = Float64(py=mm.opt.timestep)
    var replaced = 0
    var kept = 0
    for _ in range(240):
        mujoco.mj_step(mm, md)
        for c in range(Int(py=md.ncon)):
            var adr = Int(py=md.contact.efc_address[c])
            if adr < 0:
                continue
            var kbip = md.efc_KBIP[adr]
            var excess = h * h * Float64(py=kbip[0]) * Float64(py=kbip[2])
            if abs(excess - 1.0) < 1e-9:
                replaced += 1
            else:
                kept += 1
    print("  MuJoCo replaced", replaced, "normal rows and kept", kept)
    assert_true(
        replaced > 200 and kept > 50,
        "the fixture must have contacts on both sides of the clamp; got "
        + String(replaced) + " / " + String(kept),
    )
    if ver < 401:
        print("  NOT COMPARED: before 4.1 the friction softened with the normal")
        return
    var rc = _solver_run[True](xml, v0, ctrl, 240, 1e-14)
    print("  after 1 step: |d qvel| =", rc.v1)
    print("  both solvers converged (tolerance 1e-14): worst |d qvel| =", rc.v,
          " worst |d qpos| =", rc.q)
    assert_true(
        rc.v < 1e-9 and rc.q < 1e-11,
        "240 steps with stiff elliptic contacts drift " + String(rc.v)
        + " / " + String(rc.q) + " from MuJoCo",
    )
    print("  PASS")


def test_so_arm101_tower_matches_mujoco() raises:
    """The real model: SO-ARM101 driven to a pose, both engines on `discrete`.

    Measured on MuJoCo 4.0.1 alone, same controls, 400 steps: `discrete` ends
    0.026 rad from Euler on `qpos`, a servo is clamped by its forcerange on
    205 of the steps, six friction-loss rows are active throughout, and the
    solver tolerance moves nothing (2e-16 between 1e-8 and 1e-14).
    """
    print("=== discrete: SO-ARM101 (tower scene), six stiff servos ===")
    var warnings = Python.import_module("warnings")
    _ = warnings.filterwarnings("ignore")
    var mujoco = Python.import_module("mujoco")
    var builtins = Python.import_module("builtins")
    var mm = mujoco.MjModel.from_xml_path(SO101)
    _ = builtins.setattr(mm.opt, "integrator", IntegratorType.DISCRETE)
    var md = mujoco.MjData(mm)

    var src = read_model_source(SO101)
    var fmd = parse_xml_full(expand_mjcf(src[0], src[1]), src[1])
    var verts = 32768
    var dims = dims_from_flat(fmd, max_contacts=64, nmesh_verts=verts)
    var m = Model[DT, DynDims](dims)
    var tries = 0
    while True:
        try:
            build_model_runtime[DT](fmd, dims, m)
            break
        except e:
            if "mesh vertex capacity" not in String(e) or tries > 24:
                raise e
            tries += 1
            verts = verts * 2
            dims = dims_from_flat(fmd, max_contacts=64, nmesh_verts=verts)
            m = Model[DT, DynDims](dims)
    var sf = spec_fields_runtime[DT](fmd, dims, m)
    var d = Data[DT, DynDims, 1](dims)
    var nq = dims.get_nq()
    var nv = dims.get_nv()
    var nact = dims.get_nact()
    assert_true(
        nq == 6 and nv == 6 and nact == 6 and Int(py=mm.nv) == 6,
        "fixture: the arm has six hinges and six servos; got nq/nv/nact "
        + String(nq) + "/" + String(nv) + "/" + String(nact),
    )
    for i in range(nq):
        d.qpos.data[i] = sf.qpos0.data[i]
        md.qpos[i] = Float64(sf.qpos0.data[i])
    # Inside every ctrlrange, so neither side clamps the control.
    var ctrl: List[Float64] = [0.6, -1.2, 1.0, 0.9, -0.8, 0.5]
    for i in range(nact):
        md.ctrl[i] = ctrl[i]
    var act = List[Scalar[DT]](length=nact, fill=Scalar[DT](0))
    var disc_e = DiscEll(dims)
    comptime SO_STEPS = 400
    var v1 = 0.0
    var wv = 0.0
    var wq = 0.0
    var n_sat = 0
    var n_free = 0
    var min_rows = 1000
    for step in range(SO_STEPS):
        mujoco.mj_step(mm, md)
        apply_actions_fields[DT](sf, d, ctrl, act, fmd.timestep)
        disc_e.step["cpu"](d, m)
        var any_sat = False
        for a in range(nact):
            if abs(Float64(py=md.actuator_force[a])) >= 3.35:
                any_sat = True
        if any_sat:
            n_sat += 1
        else:
            n_free += 1
        var rows = Int(py=md.nefc)
        if rows < min_rows:
            min_rows = rows
        var ev = 0.0
        for i in range(nv):
            var e = abs(Float64(d.qvel.data[i]) - Float64(py=md.qvel[i]))
            if e > ev:
                ev = e
        for i in range(nq):
            var e = abs(Float64(d.qpos.data[i]) - Float64(py=md.qpos[i]))
            if e > wq:
                wq = e
        if step == 0:
            v1 = ev
        if ev > wv:
            wv = ev
    var reached = abs(Float64(py=md.qpos[1]) + 1.2)
    print("  after 1 step: |d qvel| =", v1)
    print("  over", SO_STEPS, "steps: worst |d qvel| =", wv, " worst |d qpos| =", wq)
    print("  MuJoCo: a servo clamped on", n_sat, "steps, none on", n_free,
          "; at least", min_rows, "rows; joint 2 ends", reached, "from its target")
    assert_true(
        n_sat > 50 and n_free > 50 and min_rows >= 6,
        "the rollout must cross the servos' forcerange both ways with the six"
        " friction-loss rows active; got clamped " + String(n_sat) + ", free "
        + String(n_free) + ", at least " + String(min_rows) + " rows",
    )
    assert_true(
        reached < 0.01,
        "MuJoCo's own arm did not reach its target (" + String(reached)
        + " rad off); the fixture is not the rollout it was measured as",
    )
    assert_true(
        v1 < 1e-11,
        "one discrete step of the SO-ARM101 is " + String(v1)
        + " from MuJoCo 4.0.1",
    )
    assert_true(
        wv < 1e-8 and wq < 1e-10,
        String(SO_STEPS) + " steps of the SO-ARM101 drift " + String(wv)
        + " / " + String(wq) + " from MuJoCo 4.0.1 (Euler ends 2.6e-2 away"
        " on `qpos`, so a value of that size is the metric missing)",
    )
    print("  PASS")


def _studio_view(xml: String) raises -> Tuple[Int, Int, String]:
    """What the file selects, what the studio would step, and what it says."""
    var fmd = parse_xml_full(expand_mjcf(xml, String("")), String(""))
    var dims = dims_from_flat(fmd, max_contacts=8, nmesh_verts=64)
    var m = Model[DT, DynDims](dims)
    build_model_runtime[DT](fmd, dims, m)
    var sf = spec_fields_runtime[DT](fmd, dims, m)
    return (
        studio_integrator_of(fmd),
        studio_integrator_used(fmd, m, sf),
        studio_integrator_warning_used(fmd, m, sf),
    )


def test_studio_steps_discrete_or_says_why_not() raises:
    """The tool that opens any file: `discrete` when covered, Euler out loud."""
    print("=== the studio's dispatch for <option integrator='discrete'> ===")
    var ok = _studio_view(XML_SERVO)
    var eq = _studio_view(XML_EQUALITY)
    var tn = _studio_view(XML_TENDON)
    var tr = _studio_view(XML_TEN_ROWS)
    var sp = _studio_view(XML_SPATIAL)
    var sv = _studio_view(XML_TEN_SERVO)
    var ss = _studio_view(XML_SITE_SERVO)
    var eu = _studio_view(String(XML_SERVO).replace("discrete", "Euler"))
    print("  servo arm     : file", ok[0], " stepped", ok[1], " note '", ok[2], "'")
    print("  with equality : file", eq[0], " stepped", eq[1], " note '", eq[2], "'")
    print("  tendon spring : file", tn[0], " stepped", tn[1], " note '", tn[2], "'")
    print("  tendon rows   : file", tr[0], " stepped", tr[1], " note '", tr[2], "'")
    print("  spatial tendon: file", sp[0], " stepped", sp[1], " note '", sp[2], "'")
    print("  tendon servo  : file", sv[0], " stepped", sv[1], " note '", sv[2], "'")
    print("  site servo    : file", ss[0], " stepped", ss[1], " note '", ss[2], "'")
    print("  same, Euler   : file", eu[0], " stepped", eu[1], " note '", eu[2], "'")
    assert_true(
        ok[0] == IntegratorType.DISCRETE and ok[1] == IntegratorType.DISCRETE
        and ok[2].byte_length() == 0,
        "a covered model that asks for discrete must be stepped with it and"
        " without a warning; got " + String(ok[1]) + " / '" + ok[2] + "'",
    )
    assert_true(
        eq[0] == IntegratorType.DISCRETE and eq[1] == IntegratorType.DISCRETE
        and eq[2].byte_length() == 0,
        "a model with an equality is covered: stepped with discrete, no"
        " warning; got " + String(eq[1]) + " / '" + eq[2] + "'",
    )
    assert_true(
        tn[0] == IntegratorType.DISCRETE and tn[1] == IntegratorType.DISCRETE
        and tn[2].byte_length() == 0,
        "a fixed tendon with a spring is covered: stepped with discrete, no"
        " warning; got " + String(tn[1]) + " / '" + tn[2] + "'",
    )
    assert_true(
        tr[0] == IntegratorType.DISCRETE and tr[1] == IntegratorType.DISCRETE
        and tr[2].byte_length() == 0,
        "fixed tendons with limit and equality rows and no spring are"
        " covered: stepped with discrete, no warning; got " + String(tr[1])
        + " / '" + tr[2] + "'",
    )
    assert_true(
        sv[0] == IntegratorType.DISCRETE and sv[1] == IntegratorType.DISCRETE
        and sv[2].byte_length() == 0,
        "servos on fixed tendons are covered: stepped with discrete, no"
        " warning; got " + String(sv[1]) + " / '" + sv[2] + "'",
    )
    assert_true(
        ss[0] == IntegratorType.DISCRETE and ss[1] == IntegratorType.DISCRETE
        and ss[2].byte_length() == 0,
        "a servo on a site of a jointed body is covered: stepped with"
        " discrete, no warning; got " + String(ss[1]) + " / '" + ss[2] + "'",
    )
    assert_true(
        sp[0] == IntegratorType.DISCRETE and sp[1] == IntegratorType.DISCRETE
        and sp[2].byte_length() == 0,
        "a spatial tendon on jointed bodies is covered: stepped with"
        " discrete, no warning; got " + String(sp[1]) + " / '" + sp[2] + "'",
    )
    # What is still NOT covered: either of them on a standalone free body.
    var spf = _studio_view(XML_SPATIAL_FREE)
    var ssf = _studio_view(XML_SITE_SERVO_FREE)
    print("  spatial tendon on a free body: stepped", spf[1], " note '",
          spf[2], "'")
    print("  site servo on a free body    : stepped", ssf[1], " note '",
          ssf[2], "'")
    assert_true(
        spf[0] == IntegratorType.DISCRETE and spf[1] == IntegratorType.EULER
        and "standalone free body" in spf[2],
        "a spatial tendon tied to a standalone free body is stepped with"
        " Euler and named; got " + String(spf[1]) + " / '" + spf[2] + "'",
    )
    assert_true(
        ssf[0] == IntegratorType.DISCRETE and ssf[1] == IntegratorType.EULER
        and "standalone free body" in ssf[2],
        "a servo on a site of a standalone free body is stepped with Euler"
        " and named; got " + String(ssf[1]) + " / '" + ssf[2] + "'",
    )
    assert_true(
        eu[0] == IntegratorType.EULER and eu[1] == IntegratorType.EULER
        and eu[2].byte_length() == 0,
        "the negative control: the same model asking for Euler is stepped"
        " with Euler and says nothing; got " + String(eu[1]) + " / '"
        + eu[2] + "'",
    )
    print("  PASS")


def _refuses(xml: String) raises -> String:
    """The message `Disc.step` raises on `xml`, or "" when it steps."""
    var fmd = parse_xml_full(expand_mjcf(xml, String("")), String(""))
    var dims = dims_from_flat(fmd, max_contacts=8, nmesh_verts=64)
    var m = Model[DT, DynDims](dims)
    build_model_runtime[DT](fmd, dims, m)
    var _sf = spec_fields_runtime[DT](fmd, dims, m)
    var d = Data[DT, DynDims, 1](dims)
    for i in range(dims.get_nq()):
        d.qpos.data[i] = _sf.qpos0.data[i]
    var disc = Disc(dims)
    var msg = String("")
    try:
        disc.step["cpu", CONTACTS=False](d, m)
    except e:
        msg = String(e)
    return msg


def test_unsupported_models_are_refused() raises:
    """A term the metric does not hold yet is a raise, not an Euler step."""
    print("=== discrete refuses what it cannot step ===")
    var lim = _refuses(XML_LIMITED)
    var eq = _refuses(XML_EQUALITY)
    var tn = _refuses(XML_TENDON)
    var ts = _raises_after_actuation(XML_TENDON)
    var tk = _raises_after_actuation(XML_TEN_ROWS)
    var ok = _refuses(XML)
    print("  limited joint ->", lim)
    print("  equality      ->", eq)
    print("  tendon        ->", tn)
    print("  tendon spring, with the solver ->",
          ts if ts.byte_length() > 0 else String("(steps)"))
    print("  tendon rows, with the solver   ->",
          tk if tk.byte_length() > 0 else String("(steps)"))
    print("  the fixture   ->", ok if ok.byte_length() > 0 else String("(steps)"))
    assert_true(
        "limit" in lim,
        "a limited joint must be refused by name until the limit rows are"
        " taken implicitly; got '" + lim + "'",
    )
    assert_true(
        "equality" in eq,
        "an equality must be refused by name when the step runs without the"
        " solver that takes its rows implicitly; got '" + eq + "'",
    )
    assert_true(
        "tendon" in tn,
        "a tendon must be refused by name when the step runs without the"
        " solver; got '" + tn + "'",
    )
    # With the solver on, a fixed tendon steps — with a spring or without.
    assert_true(
        ts.byte_length() == 0,
        "a fixed tendon with a spring was refused: " + ts,
    )
    assert_true(
        tk.byte_length() == 0,
        "fixed tendons with rows and no spring were refused: " + tk,
    )
    assert_true(
        ok.byte_length() == 0,
        "the gate's own fixture was refused: " + ok,
    )
    print("  PASS")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
