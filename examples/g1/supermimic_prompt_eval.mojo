# +--------------------------------------------------------------------------+ #
# | SuperMimic's prompt interface: the suite, the step test, the honesty probe
# +--------------------------------------------------------------------------+ #
"""Score a trained prompt interface (`deep_agents/supermimic/prompt_eval.mojo`
says what each number means, `noeira-docs/SUPERMIMIC_BFM_HYBRID_PLAN.md` §0
what it gates).

    # on the device: NVIDIA only
    pixi run -e nvidia mojo build -I . -D SM_GPU=2 -D SM_PAPER=1 examples/g1/supermimic_prompt_eval.mojo -o smp_eval
    ./smp_eval --tracker final.ckpt --prompt prompt.ckpt --store stores/ [--suite] [--step-test]

    # the logic on the Mac: CPU env, few lanes
    pixi run mojo run -I . examples/g1/supermimic_prompt_eval.mojo

`-D SM_PROMPT_VEL=1` scores the velocity control, which can only be asked
velocities. The store must be the one the interface trained on: z is not
portable across pools.

`-D SM_BHL=1 -D SM_LIGHT=1` (and the tracker's `-D BHL_EFFORT_PCT=`), as
`supermimic_prompt_train.mojo`: Berkeley Humanoid Lite on the light tracker.
The suite is the G1's (its heights and widths are metres on that body), so on
BHL only the step test runs, on BHL's own ranges; it also prints what the
robot did per commanded direction, which a median over 672 commands hides.

⚠ A SEED store is confidential: private compute only.

THE PROGRAM IS `noeira/deep_agents/supermimic/entry_prompt_eval.mojo`'s `sm_prompt_eval_main`, generic over the robot;
this main picks the robot.
"""

from std.sys import get_defined_int

from noeira.deep_agents.supermimic.entry_prompt_eval import SMPromptEvalC, sm_prompt_eval_main
from noeira.deep_agents.supermimic.robot import BhlBatchedSim, BhlRobot, G1MjlabBatchedSim, G1MjlabRobot
from noeira.envs.robots.berkeley_humanoid_lite_config import BHL_EFFORT_PCT, BHL_SPEED_PCT


comptime BHL = get_defined_int["SM_BHL", 0]() != 0
comptime Robot = BhlRobot if BHL else G1MjlabRobot
comptime C = SMPromptEvalC[Robot]
comptime Sim = BhlBatchedSim[C.LANES] if BHL else G1MjlabBatchedSim[C.LANES]


def main() raises:
    # the suite is the G1's: on BHL only the step test, on BHL's own ranges
    sm_prompt_eval_main[C, Sim](
        BHL,
        String("Berkeley Humanoid Lite: effort ") + String(BHL_EFFORT_PCT) + String(" % of BHL's, speed ") + String(BHL_SPEED_PCT)
        + String(" % (the tracker must have trained at these)"),
        String("the suite is the G1's (its commands are metres on that body): on BHL only --step-test"),
    )
