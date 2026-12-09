"""The towel chain's build switches.

- The dtype of its arithmetic: float32 by default; `-D NOEIRA_TOWEL_F64`
  builds the whole chain in float64 (the gate's precision reference). The
  state (`qpos`, `qvel`) and the shell's positions are float64 in both
  builds.
- Newton's start: by default the warm start when there is one, without
  the smooth solve (a factor of Mtilde every step; 10 to 30 % of the
  step's time on D0's fold). `-D NOEIRA_TOWEL_MUJOCO_START` takes MuJoCo's
  start at every step instead: the cheaper of qacc_smooth and the warm
  start. Both converge to the same minimum to the solver's tolerance.
- The solve's size compiled in: Newton is built twice, for any towel (its
  size an argument) and for the padded dof count `TOWEL_NP` (704 by
  default: D0's 15x15 towel); a scene of that size runs the second, 4 to
  8 % faster (the factor's index arithmetic folded). `-D
  NOEIRA_TOWEL_NP=<np>` names another (nv rounded up to 32; 0 builds the
  general one only).
- A profile of the physics step: `-D NOEIRA_TOWEL_PROFILE` synchronizes
  after each kernel and adds its wall time to
  `So101TowelBatchedGpuEnv.profile` (for benches only: the syncs cost).
- The robot (G6d): the arm's sizes are compile-time, because the chain
  runs the engine's own per-env routines on them with a static `Dims`
  (`arm_rows.armk`) and the rigid detection with its own (`chain.rigk`).
  The SO-101's are the defaults; another robot is built with
  `-D NOEIRA_TOWEL_NB=<bodies before the first vertex's, the world
  included> -D NOEIRA_TOWEL_NA=<the arm's dofs> -D NOEIRA_TOWEL_NU=<its
  servos> -D NOEIRA_TOWEL_RNG=<geoms up to the last that can collide>`.
  `tables.build_towel_tables` measures them on the scene and names the
  values to pass when they differ. The Panda of
  `tests/physics3d/panda_fold_ref.py`: NB 17, NA 9, NU 9, RNG 12.
"""

from std.sys import is_defined, get_defined_int

comptime TOWEL_F64 = is_defined["NOEIRA_TOWEL_F64"]()
comptime TOWEL_GDT = DType.float64 if TOWEL_F64 else DType.float32
comptime TOWEL_MUJOCO_START = is_defined["NOEIRA_TOWEL_MUJOCO_START"]()
comptime TOWEL_NP = get_defined_int["NOEIRA_TOWEL_NP", 704]()
comptime TOWEL_PROFILE = is_defined["NOEIRA_TOWEL_PROFILE"]()
comptime TOWEL_NB = get_defined_int["NOEIRA_TOWEL_NB", 8]()
comptime TOWEL_NA = get_defined_int["NOEIRA_TOWEL_NA", 6]()
comptime TOWEL_NU = get_defined_int["NOEIRA_TOWEL_NU", 6]()
comptime TOWEL_RNG = get_defined_int["NOEIRA_TOWEL_RNG", 42]()
# the solve's Hessian order (`tables.dof_positions`): 1 the free vertices in
# reverse Cuthill-McKee order of Mtilde's pattern, 0 the model's
comptime TOWEL_ORDER = get_defined_int["NOEIRA_TOWEL_ORDER", 1]()
# several shells: the order rebuilt world by world from the contacts
# (`order.ordk`) every TOWEL_DYN_ORDER physics steps, and at a reset of
# every world; 0 never. 10: an order 9 steps old fills about as little
# (D0's fold in MuJoCo: up to 25), and the kernel's cost is a tenth
# (RTX 5090, D0 with a 9x9 towel on it at rest: 13 -> 1.3 ms a step at
# 1024 worlds, Newton 23.5 -> 15 ms)
comptime TOWEL_DYN_ORDER = get_defined_int["NOEIRA_TOWEL_DYN_ORDER", 10]()
# the flex (G6e4): 0 a shell (the towel), 1 a trilinear volume, 2 a
# quadratic one (`<flexcomp dof=...>`). It sizes a contact's flex side (a
# triangle's 3 vertex bodies, or a cell's NPE node bodies), its rows'
# support and the solve's (an arm body's chain, NA dofs at most, against a
# side: the shell's 18 also covers a self contact, two triangles)
comptime TOWEL_VOLUME = get_defined_int["NOEIRA_TOWEL_VOLUME", 0]()
comptime TOWEL_SIDE = 3 if TOWEL_VOLUME == 0 else (TOWEL_VOLUME + 1) * (TOWEL_VOLUME + 1) * (TOWEL_VOLUME + 1)
comptime TOWEL_CSS = 2 + 2 * TOWEL_SIDE  # a contact's side table: the two counts, then each side's bodies
comptime TOWEL_CWS = 2 * TOWEL_SIDE  # its weights
comptime TOWEL_NSUP = 24 if TOWEL_VOLUME == 0 else 3 * TOWEL_SIDE + TOWEL_NA  # `rowk`'s support
comptime TOWEL_SUP = 18 if TOWEL_VOLUME == 0 else 3 * TOWEL_SIDE + TOWEL_NA  # the solve's
comptime TOWEL_OBS = 2 * TOWEL_NU + 12  # the fold's (`FoldTask`): qpos and qvel, the four corners
