"""`so101_icil` — the tower rig with a POOL of props, as a COMPILE UNIT.

    families/so101_icil.family       the slot table (authored)
    scenes/so101_icil.xml            composed from it (GENERATED)
    so101_icil_dims.mojo             read off MuJoCo (GENERATED, CI-checked)
    placement/so101_icil.mojo        the device placement table (GENERATED)
    THIS FILE                        the comptime model def

`so101_tower_xml.mojo`'s shape; read its header first. The scene is the same
rig — base asset, stand, desk — with SEVEN free slots instead of two (the
tower's bowl and brick first, at the tower's qpos addresses, then a 20 mm
cube, a bar, a tall block, a plate and a wide block) and a third camera
(`sidecam_side_cam`, a choice, not the rig's). It is the scene of the
in-context imitation track's pseudo-demonstration generator
(step P1c of `noeira/experimental/icil/README.md`).

⚠ STEPPED ON THE HOST, RENDERED ON THE DEVICE. nv = 6 + 42 = 48; the tower
stops at nv 18 because nv 24 broke the batched physics on Metal. Nothing here
is meant for a batched physics kernel.

⚠ TO CHANGE THE SLOT TABLE: edit the `.family`, then

    pixi run gen-family-scenes && pixi run gen-dims && pixi run gen-placement-tables
"""

from noeira.physics3d.parser import ModelDefFromXML
from noeira.physics3d.types import ConeType
from noeira.tasks.so101_icil_dims import SO101_ICIL_DIMS
from noeira.tasks.so101_tower_xml import SO101_TOWER_NMESH_VERTS
from noeira.tasks.task_hooks import TASK_GOAL_WORDS


comptime _pm = SO101_ICIL_DIMS

# Two or three props are on the desk at a time and the rest are held parked,
# so the contact load is the tower's plus one prop; the budget is doubled
# rather than measured. `fields_build` raises if a step overflows it.
comptime SO101_ICIL_MAX_CONTACTS: Int = 96

# The collidable meshes are the stock arm's, as on the tower: every added
# prop is a box and the camera mount collides with nothing.
comptime SO101_ICIL_NMESH_VERTS: Int = SO101_TOWER_NMESH_VERTS

comptime SO101_ICIL_N_FREE_SLOTS: Int = 7
comptime SO101_ICIL_OBS_DIM: Int = (
    _pm.NQ + _pm.NV + SO101_ICIL_N_FREE_SLOTS + TASK_GOAL_WORDS
)

comptime So101IcilModel = ModelDefFromXML[
    xml_path="noeira/tasks/scenes/so101_icil.xml",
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
    cone_type=ConeType.ELLIPTIC,
    max_contacts=SO101_ICIL_MAX_CONTACTS,
    obs_dim_override=SO101_ICIL_OBS_DIM,
    action_dim_override=6,
]
