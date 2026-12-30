"""Two scenes with boxes, for the backward pass's gates: the host's against
MuJoCo (`test_adjoint_euler_vs_mujoco`) and the device's against the host's
(`test_adjoint_warp_gpu`). One copy, so that the two test the same contacts.
"""

from noeira.physics3d.parser import ModelDefFromXML, parse_xml
from noeira.physics3d.types import ConeType

# A table that is free on the floor, and what lies on it; and a soft pad of the
# world, with a ball sunk in it. Planes take boxes and round geoms, boxes take
# round geoms, and no box takes a box (not differentiated).
comptime TABLE = String(
    """<mujoco>
<compiler angle="radian"/>
<option timestep="0.004" gravity="0 0 -9.81" integrator="Euler" cone="pyramidal"/>
<default><geom friction=".7" solimp=".8 .95 .01" contype="4" conaffinity="7"/>
 <default class="box"><geom type="box" contype="2" conaffinity="1"/></default>
 <default class="none"><geom contype="0" conaffinity="0"/></default></default>
<worldbody>
 <geom type="plane" size="5 5 1" contype="1" conaffinity="0"/>
 <body pos=".02 .01 .08"><freejoint/><geom class="box" size=".3 .25 .1" pos="-.02 -.01 .02" mass="5"/></body>
 <body pos="-.15 .15 .27"><freejoint/><geom type="sphere" size=".07" mass=".3"/></body>
 <body pos="0 0 .24" euler="1.5708 0 0"><freejoint/><geom type="capsule" size=".04 .1" mass=".4"/>
  <geom class="none" type="sphere" size=".02" pos="0 0 .05" mass=".3"/></body>
 <body pos=".22 .18 .24" euler="0 1.5708 0"><freejoint/><geom type="capsule" size=".04 .15" mass=".3" condim="1" priority="1"/>
  <geom class="none" type="sphere" size=".02" pos="0 0 -.15" mass="1"/></body>
 <body pos="-.22 -.18 .24" euler="0 1.5708 0"><freejoint/><geom type="capsule" size=".04 .15" mass=".4"/></body>
 <body pos=".529 -.479 .229"><joint type="hinge" axis="1 1 0"/>
  <geom class="none" type="capsule" size=".01" fromto="0 0 0 -.2 .2 0" mass=".1"/>
  <geom type="sphere" size=".05" pos="-.2 .2 0" mass=".3"/></body>
 <body pos=".535 -.05 .235"><joint type="hinge" axis="0 1 0"/>
  <geom class="none" type="capsule" size=".01" fromto="0 0 0 -.2 0 0" mass=".1"/>
  <geom type="sphere" size=".05" pos="-.2 0 0" mass=".3" condim="1" priority="1"/></body>
 <body pos="-.4587 .1259 .2173"><joint type="hinge" axis="-1 1 0"/>
  <geom type="capsule" size=".03" fromto="0 0 0 .2828 .2828 0" mass=".3"/></body>
 <geom class="box" size=".2 .2 .1" pos="-1 0 .1" euler="0 0 .4" solref=".15 1" solimp=".5 .5 .01"/>
 <body pos="-1 .02 .22"><freejoint/><geom type="sphere" size=".02" mass="2" solref=".15 1" solimp=".5 .5 .01"/></body>
</worldbody></mujoco>"""
)

# Boxes that move: under a rod, on rails (square to them, and askew), on three
# balls, under a ball, and one that tumbles. Two are turned in their bodies.
comptime CRATES = String(
    """<mujoco>
<compiler angle="radian"/>
<option timestep="0.004" gravity="0 0 -9.81" integrator="Euler" cone="pyramidal"/>
<default><geom friction=".7" solimp=".8 .95 .01" contype="4" conaffinity="7"/>
 <default class="box"><geom type="box" contype="2" conaffinity="1"/></default>
 <default class="none"><geom contype="0" conaffinity="0"/></default></default>
<worldbody>
 <geom type="plane" size="8 5 1" contype="1" conaffinity="0"/>
 <body pos="1 0 .1"><freejoint/><geom class="box" size=".15 .12 .1" mass="1"/></body>
 <body pos="1.3977 0 .1548"><joint type="hinge" axis="0 1 0"/>
  <geom type="capsule" size=".03" fromto="0 0 0 -.4777 0 .1478" mass=".2"/></body>
 <geom type="capsule" size=".05" fromto="1.9 -.6 .05 1.9 .6 .05"/>
 <geom type="capsule" size=".05" fromto="2.1 -.6 .05 2.1 .6 .05"/>
 <body pos="2 0 .18"><freejoint/><geom class="box" size=".2 .15 .08" mass="1"/>
  <geom class="none" type="sphere" size=".02" pos=".03 .08 0" mass=".5"/></body>
 <geom type="capsule" size=".05" fromto="2.9 -.6 .05 2.9 .6 .05"/>
 <geom type="capsule" size=".05" fromto="3.1 -.6 .05 3.1 .6 .05"/>
 <body pos="3 0 .18" euler="0 0 .6"><freejoint/><geom class="box" size=".2 .15 .08" mass="1" condim="1" priority="1"/>
  <geom class="none" type="sphere" size=".02" pos=".05 -.04 0" mass=".5"/></body>
 <geom type="sphere" size=".05" pos="3.92 -.07 .05"/>
 <geom type="sphere" size=".05" pos="4.09 -.05 .05"/>
 <geom type="sphere" size=".05" pos="4 .09 .05"/>
 <body pos="4 0 .15"><freejoint/><geom class="box" size=".15 .15 .05" pos=".01 -.01 0" euler="0 0 .3" mass="1"/></body>
 <body pos="4.02 .01 .27"><freejoint/><geom type="sphere" size=".07" mass=".3"/></body>
 <body pos="5 0 .25" euler=".4 .3 .1"><freejoint/><geom class="box" size=".1 .1 .1" pos=".01 0 .02" euler=".2 .1 .3" mass=".5" condim="1" priority="1"/></body>
</worldbody></mujoco>"""
)

# A box at the end of a jointed arm, and what rests on it at the end of two
# others: a moment on either body then moves the joints above it, which one on
# a free body does not.
comptime PADDLE = String(
    """<mujoco>
<compiler angle="radian"/>
<option timestep="0.004" gravity="0 0 -9.81" integrator="Euler" cone="elliptic" impratio="3"/>
<default><geom friction=".7 .03 .0001" condim="4" solimp=".8 .95 .01" contype="4" conaffinity="7"/>
 <default class="none"><geom contype="0" conaffinity="0"/></default></default>
<worldbody>
 <body pos="0 0 .5"><joint type="hinge" axis="0 1 0" stiffness="60" damping=".5"/>
  <geom class="none" type="capsule" size=".02" fromto="0 0 0 .3 0 0" mass=".3"/>
  <body pos=".3 0 0"><joint type="hinge" axis="1 0 .3" stiffness="20" damping=".2"/>
   <joint type="hinge" axis="0 .2 1" stiffness="3" damping=".02"/>
   <geom type="box" size=".17 .14 .02" pos=".12 0 0" mass=".5" contype="2" conaffinity="1"/></body></body>
 <body pos=".8 -.07 .58"><joint type="hinge" axis="0 1 .2" damping=".02"/>
  <geom class="none" type="capsule" size=".01" fromto="0 0 0 -.3 0 0" mass=".1"/>
  <body pos="-.3 0 0"><joint type="hinge" axis=".2 0 1" damping=".005"/>
   <geom type="sphere" size=".05" pos="-.04 .01 0" mass=".5"/></body></body>
 <body pos=".8 .07 .6"><joint type="hinge" axis="0 1 -.2" damping=".02"/>
  <geom class="none" type="capsule" size=".01" fromto="0 0 0 -.3 0 0" mass=".1"/>
  <body pos="-.3 0 0"><joint type="hinge" axis="0 .1 1" damping=".005"/>
   <geom type="capsule" size=".03" fromto=".02 0 0 -.1 .02 -.05" mass=".5"/></body></body>
</worldbody></mujoco>"""
)


# Capsules whose axis is in a box: a rod through one, a short one within one, a
# rod stuck in one, and one across a corner. Soft contacts, and springs that
# hold them there. MuJoCo collides these so since 4.1.
comptime SKEWERS = String(
    """<mujoco>
<compiler angle="radian"/>
<option timestep="0.004" gravity="0 0 -9.81" integrator="Euler" cone="pyramidal"/>
<default><geom friction=".7" solref=".1 1" solimp=".8 .95 .01" contype="4" conaffinity="1"/>
 <joint stiffness="300" damping="3"/>
 <default class="box"><geom type="box" contype="1" conaffinity="4" size=".1 .08 .05" mass="1"/></default>
 <default class="turn"><joint type="hinge" stiffness="8" damping=".08"/></default></default>
<worldbody>
 <body pos="0 0 1"><joint type="slide" axis="0 0 1"/><joint class="turn" axis="1 .2 0"/><joint class="turn" axis="0 .3 1"/>
  <geom class="box" pos=".01 0 .01" euler=".1 .2 .3"/></body>
 <body pos=".01 .02 1.02" euler=".3 1.3 .2"><joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><joint class="turn" axis="1 0 0"/><joint class="turn" axis="0 1 0"/>
  <geom type="capsule" size=".02 .2" pos="0 0 .03" mass=".4"/></body>
 <body pos="1 0 1"><joint type="slide" axis="0 0 1"/><joint class="turn" axis="1 .2 0"/><joint class="turn" axis="0 .3 1"/>
  <geom class="box" pos="0 .01 0" euler=".2 -.1 .4"/></body>
 <body pos="1.02 .02 1.02" euler="1.2 .3 .2"><joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 0 1"/><joint class="turn" axis="1 0 0"/><joint class="turn" axis="0 1 0"/>
  <geom type="capsule" size=".02 .03" pos=".01 0 0" mass=".4"/></body>
 <body pos="2 0 1"><joint type="slide" axis="0 0 1"/><joint class="turn" axis="1 .2 0"/><joint class="turn" axis="0 .3 1"/>
  <geom class="box" pos="0 .01 0" euler=".1 -.1 .2"/></body>
 <body pos="2.02 .01 1.15" euler=".3 -.2 .1"><joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 0 1"/><joint class="turn" axis="1 0 0"/><joint class="turn" axis="0 1 0"/>
  <geom type="capsule" size=".02 .13" mass=".4"/></body>
 <body pos="3 0 1"><joint type="slide" axis="0 0 1"/><joint class="turn" axis="1 .2 0"/><joint class="turn" axis="0 .3 1"/>
  <geom class="box" pos="0 .01 0" euler=".1 .1 -.2" condim="1" priority="1"/></body>
 <body pos="3.08 .06 1.03" euler=".9 .8 .1"><joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 0 1"/><joint class="turn" axis="1 0 0"/><joint class="turn" axis="0 1 0"/>
  <geom type="capsule" size=".02 .15" mass=".4"/></body>
</worldbody></mujoco>"""
)


def _swap(text: String, old: String, new: String) raises -> String:
    if text.count(old) != 1:
        raise Error("adjoint_box_scenes: not there once: " + old)
    return text.replace(old, new)


def elliptic(scene: String, condim: Int) raises -> String:
    """The same scene on the elliptic cone, `impratio` 3 as the G1's crate has
    it; at `condim` 4 what has no condim of its own spins with friction."""
    var out = _swap(
        scene, 'cone="pyramidal"', 'cone="elliptic" impratio="3"'
    )
    if condim == 4:
        out = _swap(
            out, '<default><geom friction=".7"',
            '<default><geom friction=".7 .03 .0001" condim="4"',
        )
    return out


def _made(scene: String, condim: Int) -> String:
    """`elliptic` at compile time, where nothing can raise: an empty scene has
    no body, and does not build."""
    try:
        return elliptic(scene, condim)
    except:
        return ""


def held_crate() -> List[Float64]:
    """`qpos` of the mjlab G1 with its crate (`unitree_g1_mjlab_box`), standing,
    the crate between its forearms, wrists and hands, 2 to 12 mm in each."""
    var q = List[Float64](length=43, fill=0)
    q[2] = 0.785
    q[3] = 1
    for side in range(2):  # shoulder pitch, roll, yaw, elbow
        var arm = 22 + 7 * side
        q[arm] = -0.3
        q[arm + 1] = 0.25 if side == 0 else -0.25
        q[arm + 3] = 0.6
    q[36] = 0.3263
    q[38] = 0.8486
    q[39] = 1
    return q^


# The scenes, with their sizes, for the device.
comptime _tpm = parse_xml(TABLE)
comptime TableModel = ModelDefFromXML[
    xml=TABLE,
    nbody=_tpm.NBODY, njoint=_tpm.NJOINT, nq=_tpm.NQ, nv=_tpm.NV,
    ngeom=_tpm.NGEOM, nact=_tpm.NACT, ntex=_tpm.NTEX, nmat=_tpm.NMAT,
    nlight=_tpm.NLIGHT, ncam=_tpm.NCAM, nsite=_tpm.NSITE, neq=_tpm.NEQ,
    nexclude=_tpm.NEXCLUDE, npair=_tpm.NPAIR, max_tendon=_tpm.NTENDON,
    max_condim=3, max_contacts=64, obs_dim_override=1, obs_qpos_skip=0,
    timestep=_tpm.TIMESTEP, noslip_iter=_tpm.NOSLIP_ITER,
]
comptime TABLE_CONE: String = _made(TABLE, 4)
comptime _tcpm = parse_xml(TABLE_CONE)
comptime TableConeModel = ModelDefFromXML[
    xml=TABLE_CONE,
    nbody=_tcpm.NBODY, njoint=_tcpm.NJOINT, nq=_tcpm.NQ, nv=_tcpm.NV,
    ngeom=_tcpm.NGEOM, nact=_tcpm.NACT, ntex=_tcpm.NTEX, nmat=_tcpm.NMAT,
    nlight=_tcpm.NLIGHT, ncam=_tcpm.NCAM, nsite=_tcpm.NSITE, neq=_tcpm.NEQ,
    nexclude=_tcpm.NEXCLUDE, npair=_tcpm.NPAIR, max_tendon=_tcpm.NTENDON,
    cone_type=ConeType.ELLIPTIC, max_condim=4, max_contacts=64,
    obs_dim_override=1, obs_qpos_skip=0, timestep=_tcpm.TIMESTEP,
    noslip_iter=_tcpm.NOSLIP_ITER,
]
comptime CRATES_CONE: String = _made(CRATES, 3)
comptime _ccpm = parse_xml(CRATES_CONE)
comptime CratesConeModel = ModelDefFromXML[
    xml=CRATES_CONE,
    nbody=_ccpm.NBODY, njoint=_ccpm.NJOINT, nq=_ccpm.NQ, nv=_ccpm.NV,
    ngeom=_ccpm.NGEOM, nact=_ccpm.NACT, ntex=_ccpm.NTEX, nmat=_ccpm.NMAT,
    nlight=_ccpm.NLIGHT, ncam=_ccpm.NCAM, nsite=_ccpm.NSITE, neq=_ccpm.NEQ,
    nexclude=_ccpm.NEXCLUDE, npair=_ccpm.NPAIR, max_tendon=_ccpm.NTENDON,
    cone_type=ConeType.ELLIPTIC, max_condim=3, max_contacts=64,
    obs_dim_override=1, obs_qpos_skip=0, timestep=_ccpm.TIMESTEP,
    noslip_iter=_ccpm.NOSLIP_ITER,
]
comptime _cpm = parse_xml(CRATES)
comptime CratesModel = ModelDefFromXML[
    xml=CRATES,
    nbody=_cpm.NBODY, njoint=_cpm.NJOINT, nq=_cpm.NQ, nv=_cpm.NV,
    ngeom=_cpm.NGEOM, nact=_cpm.NACT, ntex=_cpm.NTEX, nmat=_cpm.NMAT,
    nlight=_cpm.NLIGHT, ncam=_cpm.NCAM, nsite=_cpm.NSITE, neq=_cpm.NEQ,
    nexclude=_cpm.NEXCLUDE, npair=_cpm.NPAIR, max_tendon=_cpm.NTENDON,
    max_condim=3, max_contacts=64, obs_dim_override=1, obs_qpos_skip=0,
    timestep=_cpm.TIMESTEP, noslip_iter=_cpm.NOSLIP_ITER,
]
