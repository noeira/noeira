"""Cloth environments: a robot and a towel (`so101_towel_env.mojo`:
`TowelEnv[NU, TASK]`, the SO-101's `So101TowelEnv`), and the tasks that say
what it observes of the towel and what it rewards (`towel_tasks.mojo`)."""

from .so101_towel_env import TowelEnv, So101TowelEnv, TOWEL_OBS_DIM, TOWEL_ACT_DIM
from .towel_tasks import TowelTask, FoldTask, LiftCornerTask
