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
"""

from std.sys import is_defined

comptime TOWEL_F64 = is_defined["NOEIRA_TOWEL_F64"]()
comptime TOWEL_GDT = DType.float64 if TOWEL_F64 else DType.float32
comptime TOWEL_MUJOCO_START = is_defined["NOEIRA_TOWEL_MUJOCO_START"]()
