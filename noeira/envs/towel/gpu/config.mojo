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
"""

from std.sys import is_defined, get_defined_int

comptime TOWEL_F64 = is_defined["NOEIRA_TOWEL_F64"]()
comptime TOWEL_GDT = DType.float64 if TOWEL_F64 else DType.float32
comptime TOWEL_MUJOCO_START = is_defined["NOEIRA_TOWEL_MUJOCO_START"]()
comptime TOWEL_NP = get_defined_int["NOEIRA_TOWEL_NP", 704]()
