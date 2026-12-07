"""The towel chain's one build switch: the dtype of its arithmetic.

float32 by default; `-D NOEIRA_TOWEL_F64` builds the whole chain in float64
(the gate's precision reference). The state (`qpos`, `qvel`) and the
shell's positions are float64 in both builds.
"""

from std.sys import is_defined

comptime TOWEL_F64 = is_defined["NOEIRA_TOWEL_F64"]()
comptime TOWEL_GDT = DType.float64 if TOWEL_F64 else DType.float32
