# +--------------------------------------------------------------------------+ #
# | SuperMimic's prompt interface on a frozen tracker
# +--------------------------------------------------------------------------+ #
"""Train an encoder into a tracker's decoder through the world model (the paper's
Appendix B and G; `noeira-docs/SUPERMIMIC_BFM_HYBRID_PLAN.md` §0). The tracker's
motion encoder and decoder do not move: tracking through them cannot change.

Two interfaces, the same code, different data (`prompt_bank.mojo`):

    default                     a reward-derived z, 32-D, from the tracker's latent
    -D SM_PROMPT_VEL=1          the paper's velocity command: the positive control

Three scales:

    # the loop's logic, on the Mac (CPU env, small networks, a synthetic library)
    pixi run mojo run -I . examples/g1/supermimic_prompt_train.mojo --iters 40

    # paper widths on the CPU env, a real tracker on a few lanes (a wiring run)
    pixi run mojo build -I . -Xlinker -ld_classic -D SM_PAPER=1 -D SM_LANES=8 -D SM_WM_BATCH=32 -D SM_PI_BATCH=16 examples/g1/supermimic_prompt_train.mojo -o smp
    pixi run ./smp --tracker final.ckpt --store seed_d_0024.h5 --max-clips 300 --bank 256 --pool 20000 --iters 120

    # everything on the device: NVIDIA only (the batched G1)
    pixi run -e nvidia mojo build -I . -D SM_GPU=2 -D SM_PAPER=1 examples/g1/supermimic_prompt_train.mojo -o smp_dev
    ./smp_dev --tracker final.ckpt --store stores/ --iters 100000 --out prompt.ckpt

Another robot, another tracker size: `-D SM_BHL=1` is Berkeley Humanoid Lite
(`-D BHL_EFFORT_PCT=` / `-D BHL_SPEED_PCT=` as the tracker was built), `-D
SM_LIGHT=1` the light tracker's widths (`supermimic_train.mojo`). The build
must be the tracker's: a checkpoint loads only into its own widths, and a
tracker trained at 9 N·m is not the policy of a 6 N·m robot. The interface's
lengths and speeds follow the robot (`prompt.mojo`'s `SMPromptScale`).

    pixi run -e nvidia mojo build -I . -D SM_GPU=2 -D SM_BHL=1 -D SM_LIGHT=1 -D BHL_EFFORT_PCT=150 \\
        examples/g1/supermimic_prompt_train.mojo -o smp_bhl

Options
-------
--tracker PATH  the tracker's checkpoint (required with -D SM_PAPER=1 or -D SM_LIGHT=1)
--store PATH    a library store, a comma-separated list or a directory; none: synthetic
--max-clips N   the first N clips (0 = all)
--bank K        command-bank rows (default 4096 with a trained tracker, 64 at smoke scale)
--pool P        frames of the pool z is computed over (default 131072)
--z-beta B      z retrieves with r^B, the reward stays r (default 1); the eval must match
--z-ess N       each reward sharpens as far as an effective sample size of N (default off)
--no-hold-out   train on the held-out rewards too: G3's comparator, never a result
--split S       lanes below S keep tracking (default half)
--align-warm U  updates at 100× the alignment's weight (default 2000 with a trained tracker)
--resume PATH   go on from this run's checkpoint, up to --iters in all
--iters N --log N --seed S --ckpt-every N --out PATH --no-noise

⚠ A SEED store is confidential: private compute only, and the pool and bank are
SEED-derived.

THE PROGRAM IS `noeira/deep_agents/supermimic/entry_prompt_train.mojo`'s `sm_prompt_train_main`, generic over the robot;
this main picks the robot.
"""

from std.math import sin
from std.sys import get_defined_int

from noeira.core.cont_action import ContAction
from noeira.deep_agents.supermimic.cli import sm_q0
from noeira.deep_agents.supermimic.entry_prompt_train import SMPromptTrainC, sm_prompt_train_main
from noeira.deep_agents.supermimic.motion_library import SMMotionLibrary
from noeira.deep_agents.supermimic.robot import BhlBatchedSim, BhlRobot, G1MjlabBatchedSim, G1MjlabRobot, SMDims, TrackingSim
from noeira.envs.robots.berkeley_humanoid_lite_config import BHL_EFFORT_PCT, BHL_SPEED_PCT
from noeira.envs.robots.unitree_g1_mjlab import UnitreeG1Mjlab
from noeira.envs.robots.unitree_g1_pd import G1_N_DOF
from noeira.nn.constants import DT


comptime BHL = get_defined_int["SM_BHL", 0]() != 0
comptime Robot = BhlRobot if BHL else G1MjlabRobot
comptime RBatched[N: Int] = BhlBatchedSim[N] if BHL else G1MjlabBatchedSim[N]
comptime C = SMPromptTrainC[Robot]


def _synthetic_bhl() raises -> SMMotionLibrary[Robot]:
    """BHL at its stand, then two clips swaying its arms (joints 0..9) while it
    drifts forward at its own speeds: smoke only, as `_synthetic_g1`."""
    comptime S = SMDims[Robot].S
    comptime QD = Robot.NQ + 6
    var sim = Robot.SIM.create()
    var lens: List[Int] = [300, 200]
    var rows = List[Scalar[DT]](length=500 * S, fill=0)
    for f in range(500):
        var t = Float64(f) * 0.02
        for k in range(Robot.NQ):
            rows[f * S + k] = Scalar[DT](sim.qpos(k))
        rows[f * S] += Scalar[DT](0.15 * t)
        rows[f * S + Robot.NQ] = Scalar[DT](0.15 + 0.1 * sin(t))
        for j in range(10):
            var w = 1.5 + 0.1 * Float64(j)
            rows[f * S + 7 + j] += Scalar[DT](0.3 * sin(w * t))
            rows[f * S + QD + j] = Scalar[DT](0.3 * w * sin(w * t + 1.5707963267948966))
    return SMMotionLibrary[Robot](rows^, lens, sm_q0[Robot]())


def _synthetic_g1() raises -> SMMotionLibrary[Robot]:
    """The G1 settled 0.2 s (mjlab's soft servos drop it by ~1.2 s under zero
    action), then two clips swaying arms and waist while it drifts forward:
    smoke only, but a library whose frames have some velocity."""
    var env = UnitreeG1Mjlab[DType.float64]()
    _ = env.reset()
    var a = ContAction[G1_N_DOF]()
    for _ in range(10):
        _ = env.step(a)
    var lens: List[Int] = [300, 200]
    var rows = List[Scalar[DT]](length=500 * 71, fill=0)
    for f in range(500):
        var t = Float64(f) * 0.02
        for k in range(36):
            rows[f * 71 + k] = Scalar[DT](env.d.qpos.data[k])
        rows[f * 71] += Scalar[DT](0.3 * t)
        rows[f * 71 + 36] = Scalar[DT](0.3 + 0.2 * sin(t))
        for j in range(15, 29):
            var w = 1.5 + 0.1 * Float64(j)
            rows[f * 71 + 7 + j] += Scalar[DT](0.3 * sin(w * t))
            rows[f * 71 + 42 + j] = Scalar[DT](0.3 * w * sin(w * t + 1.5707963267948966))
    return SMMotionLibrary[Robot](rows^, lens, sm_q0[Robot]())


def _synthetic() raises -> SMMotionLibrary[Robot]:
    comptime if BHL:
        return _synthetic_bhl()
    else:
        return _synthetic_g1()


def main() raises:
    var banner = String("")
    comptime if BHL:
        banner = (String("Berkeley Humanoid Lite: effort ") + String(BHL_EFFORT_PCT) + String(" % of BHL's, speed ")
                  + String(BHL_SPEED_PCT) + String(" % (the tracker must have trained at these)"))
    sm_prompt_train_main[C, RBatched[C.LANES], _synthetic](banner)
