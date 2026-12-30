"""Unitree G1 (mjlab's) and the box of NablaPO's object task — model definition.

The asset is `assets/unitree_g1_mjlab_hoi.xml`, baked by
`tests/robots/g1_mjlab_hoi_bake.py` from `assets/unitree_g1_mjlab.xml`: the
same robot and one body `box` appended at the END of the worldbody (free
joint, one box geom, 2 kg). The bake script says what the scene is after and
which frictions it sets.

    nbody 32   njnt 31 (2 free + 29 hinge)   nq 43   nv 41   nu 29
    ngeom 70 (the robot's 69 + the box)

THE BOX TAKES THE LAST SLOTS: body 31, joint 30, geom 69, qpos 36..42
(position, quaternion WXYZ), qvel 35..40 (linear in the world, angular in the
box's frame). ITS GEOM IS NOT ON ITS BODY'S FRAME: the box is the oriented
bounding box of a scanned mesh, so the geom has a centre and axes of its own
in the body (`G1H_BOX_*` below, the bake's numbers).

HOW IT DIFFERS FROM `unitree_g1_mjlab_box` (the room demo's crate): the cone
is PYRAMIDAL with `condim 3` everywhere a contact has friction, which is what
the backward pass of the engine takes (`physics3d/adjoint`); that one is
elliptic with torsional friction on the box. The feet have friction 1 against
the floor here (0.6 there, as in mjlab). The solver stops at 10 iterations, as
on the robot alone: the original asks 5 of its own, which are too few of ours
(the bake says what was measured).
"""

from noeira.physics3d.parser import ModelDefFromXML
from noeira.physics3d.types import ConeType
from noeira.envs.robots.unitree_g1_mjlab_hoi_dims import UNITREE_G1_MJLAB_HOI_DIMS
from noeira.envs.robots.unitree_g1_mjlab_xml import UNITREE_G1_MJLAB_ACTION_DIM, UNITREE_G1_MJLAB_OBS_DIM


comptime _pm = UNITREE_G1_MJLAB_HOI_DIMS

comptime G1H_BOX_QPOS: Int = 36          # the box's 7 qpos start here
comptime G1H_BOX_QVEL: Int = 35          # its 6 qvel
comptime G1H_BOX_BODY: Int = 31
comptime G1H_BOX_GEOM: Int = 69

comptime UnitreeG1MjlabHoiModel = ModelDefFromXML[
    xml_path="noeira/envs/robots/assets/unitree_g1_mjlab_hoi.xml",
    nbody=_pm.NBODY,
    njoint=_pm.NJOINT,
    nq=_pm.NQ,
    nv=_pm.NV,
    ngeom=_pm.NGEOM,
    nact=_pm.NACT,
    ntex=_pm.NTEX,
    nmat=_pm.NMAT,
    nlight=_pm.NLIGHT,
    ncam=_pm.NCAM,
    nsite=_pm.NSITE,
    nsensor=_pm.NSENSOR, nsensordata=_pm.NSENSORDATA,
    neq=_pm.NEQ,
    nexclude=_pm.NEXCLUDE,
    npair=_pm.NPAIR,
    timestep=_pm.TIMESTEP,
    cone_type=ConeType.PYRAMIDAL,
    max_condim=3,
    # the robot's 64 (see `unitree_g1_mjlab_xml`) plus the box on the floor
    # (4 corners) and held (hands, wrists, forearms and the torso, two points
    # a capsule)
    max_contacts=80,
    obs_dim_override=UNITREE_G1_MJLAB_OBS_DIM,
    action_dim_override=UNITREE_G1_MJLAB_ACTION_DIM,
    nkey=1,
]
