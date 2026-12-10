# +--------------------------------------------------------------------------+ #
# | SuperMimic on our G1 — watch a checkpoint track clips (CPU, a window)
# +--------------------------------------------------------------------------+ #
"""Watch a SuperMimic checkpoint track library clips: the benchmark's
protocol (Appendix F: from each clip's first frame to its end, no noise, no
domain randomisation, no episode cap), one lane of the CPU env, drawn.

    pixi run mojo build -I . -Xlinker -ld_classic -D SM_PAPER=1 examples/g1/supermimic_viewer.mojo -o /tmp/smview
    pixi run /tmp/smview --ckpt <last.ckpt> --store <store or dir> --clips 0 17 42 --fps 50 [--record demo.mp4]

A paper-width checkpoint trained on the GPU loads into the CPU trainer
bit for bit (`test_supermimic_gpu` [6]). Each clip prints its normalised
return (Σ r / (0.1 · steps), 1 = perfect) and whether it failed, as the
benchmark scores it, so the picture and the number come together. SPACE
pauses; closing the window ends the run. `--record PATH` writes every
drawn frame to PATH (mp4 or gif, needs `ffmpeg`) at the playback rate; V
toggles a recording into the working directory as usual.

⚠ CPU PHYSICS. The env is the float64 single-lane path; the checkpoint
trained against the float32 batched one. The two agree to 1e-7 over a step
(`test_supermimic_env_gpu` [2]), but long clips diverge: judge the motion,
and take the benchmark's numbers from `supermimic_eval.mojo`.
⚠ The robot is drawn; the reference is not (no ghost model yet).
⚠ SEED is confidential: run on a private machine, never publish the frames.

THE PROGRAM IS `noeira/deep_agents/supermimic/entry_viewer.mojo`'s `sm_viewer_main`, generic over the robot;
this main picks the robot.
"""

from std.sys import get_defined_int

from noeira.deep_agents.supermimic.entry_viewer import SMViewerC, sm_viewer_main
from noeira.deep_agents.supermimic.robot import BhlRobot, G1MjlabRobot, G1Robot


# The robot: mjlab's G1 (the reproduction's body) by default; `-D SM_BFM_G1=1`
# selects BFM-Zero's G1 (checkpoints trained before 2026-11-05 are on it),
# `-D SM_BHL=1` Berkeley Humanoid Lite (drawn as its collision boxes: its
# asset ships no mesh).
comptime BFM_G1 = get_defined_int["SM_BFM_G1", 0]() != 0
comptime BHL = get_defined_int["SM_BHL", 0]() != 0
comptime Robot = BhlRobot if BHL else (G1Robot if BFM_G1 else G1MjlabRobot)


def main() raises:
    sm_viewer_main[SMViewerC[Robot]]()
