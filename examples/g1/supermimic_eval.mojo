# +--------------------------------------------------------------------------+ #
# | SuperMimic on our G1 — the Appendix F benchmark of a checkpoint
# +--------------------------------------------------------------------------+ #
"""Score a SuperMimic checkpoint on every clip of a library (the paper's
Appendix F protocol, `deep_agents/supermimic/eval.mojo`), on the device env
(NVIDIA: the batched G1).

    pixi run -e nvidia mojo build -I . -D SM_PAPER=1 examples/g1/supermimic_eval.mojo -o sm_eval
    pixi run ./sm_eval --ckpt runs/<id>/checkpoints/last.ckpt --store /workspace/seed/stores

The run is a `RunContext` of its own (project g1, slug `supermimic-eval`):
its `run.kv` names the checkpoint, the per-clip CSV is in its `eval/`
directory, and the monitor gets `eval_return` (the mean normalised return),
`eval_return_step_weighted`, `eval_success_rate` (1 − failures / clips) and
the per-term means. ⚠ SEED is confidential: run it on private compute only.

Options
-------
--ckpt PATH      a `SuperMimicTrainer.save_state` checkpoint (the config's widths;
                 `-D SM_FAST=1` beside SM_PAPER for the fast recipe's). A
                 comma-separated list, oldest first, scores the mean of their
                 policies (the kept checkpoints of one run, `--ckpt-keep`)
--save PATH      write the checkpoint that was scored (the mean one, with a list)
--store PATH     a store, a comma-separated list or a directory of stores
--max-clips N    the first N clips only (0 = all)

THE PROGRAM IS `noeira/deep_agents/supermimic/entry_eval.mojo`'s `sm_eval_main`, generic over the robot;
this main picks the robot.
"""

from std.sys import get_defined_int

from noeira.deep_agents.supermimic.cli import SMRunNames
from noeira.deep_agents.supermimic.entry_eval import SMEvalC, sm_eval_main
from noeira.deep_agents.supermimic.robot import BhlBatchedSim, BhlRobot, G1BatchedSim, G1MjlabBatchedSim, G1MjlabRobot, G1Robot
from noeira.envs.robots.berkeley_humanoid_lite_config import BHL_EFFORT_PCT, BHL_SPEED_PCT


# The robot: mjlab's G1 (the reproduction's body) by default; `-D SM_BFM_G1=1`
# selects BFM-Zero's G1 (checkpoints trained before 2026-11-05 are on it),
# `-D SM_BHL=1` Berkeley Humanoid Lite (with `-D BHL_EFFORT_PCT=` / `-D
# BHL_SPEED_PCT=` to benchmark a checkpoint under other actuator limits).
comptime BFM_G1 = get_defined_int["SM_BFM_G1", 0]() != 0
comptime BHL = get_defined_int["SM_BHL", 0]() != 0
comptime Robot = BhlRobot if BHL else (G1Robot if BFM_G1 else G1MjlabRobot)
comptime RBatched[N: Int] = BhlBatchedSim[N] if BHL else (G1BatchedSim[N] if BFM_G1 else G1MjlabBatchedSim[N])
comptime C = SMEvalC[Robot]


def main() raises:
    var names = SMRunNames(
        project=String("bhl") if BHL else String("g1"),
        env=String("noeira:bhl/supermimic_tracking") if BHL else String("noeira:g1/supermimic_tracking"),
        driver=String("examples/g1/supermimic_eval.mojo"),
        slug_suffix=String("-e") + String(BHL_EFFORT_PCT) + String("-s") + String(BHL_SPEED_PCT) if BHL else String(""),
    )
    comptime if BHL:
        names.add_config("bhl_effort_pct", String(BHL_EFFORT_PCT))
        names.add_config("bhl_speed_pct", String(BHL_SPEED_PCT))
    sm_eval_main[C, RBatched[C.LANES]](names)
