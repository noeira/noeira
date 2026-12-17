# +--------------------------------------------------------------------------+ #
# | SuperMimic on our G1 — the training loop, smoke scale
# +--------------------------------------------------------------------------+ #
"""Algorithm A.1 end to end: collect, fit the world model, improve the policy.

Smoke scale by default (`SMSmokeG1`'s widths). The env and
replay run on the CPU; the networks and the four update blocks run on the
CPU, or on the GPU when built with `-D SM_GPU=1`. `-D SM_GPU=2` puts the env
and the replay on the device too (`SuperMimicAgentGpu` over the batched G1:
NVIDIA only); `-D SM_PAPER=1` the paper's widths and 4096 lanes; `-D
SM_LIGHT=1` half-width networks and 1024 lanes; `-D SM_BHL=1` Berkeley
Humanoid Lite instead of the G1 (its stores: `examples/bhl/retarget_import.mojo`;
`-D BHL_EFFORT_PCT=` / `-D BHL_SPEED_PCT=` scale its torque and speed limits);
`-D SM_FAST=1` with `-D SM_PAPER=1` the public recipes' sizes (a 1024³ world
model, 2048 imagined starts), to run with `--fast`:

    pixi run -e apple mojo build -I . -D SM_GPU=1 examples/g1/supermimic_train.mojo -o sm_train_gpu
    pixi run -e nvidia mojo build -I . -D SM_GPU=2 -D SM_PAPER=1 examples/g1/supermimic_train.mojo -o sm_train_dev

    # a SuperMimic library store (examples/g1/seed_import.mojo's output):
    pixi run mojo run -I . examples/g1/supermimic_train.mojo --store seed_g1_50hz.h5 --iters 400

    # no data: a synthetic library (a settled pose, swaying)
    pixi run mojo run -I . examples/g1/supermimic_train.mojo --iters 200

THIS IS A WIRING RUN, NOT THE PAPER'S. Everything is the paper's recipe
except the scale: 8 lanes instead of 4096, networks of 128 / 64 units
instead of 2048, world-model batches of 64 windows and policy batches of 16
starts instead of 2048 / 4096, all on the CPU. It shows the pieces turn
together (losses fall, nothing diverges), not what the method reaches.
⚠ A SEED store is confidential: run it on private compute only.

Options
-------
--store PATH   a SuperMimic library store (`ref` column, one episode per clip),
               a comma-separated list, or a directory of stores
--max-clips N  use the first N clips of the store (0 = all)
--iters N      env steps (default 200)
--log N        log every N steps (default 25)
--seed S
--no-noise     no observation / action / reset noise, no DR (debugging)
--ckpt-every N checkpoint every N steps (default 0: only at the end)
--ckpt-keep    each of them also stays as `last_it<N>.ckpt` (they can be averaged:
               `supermimic_eval --ckpt a,b,c`)
--bench-every N  SM_GPU=2: the Appendix F benchmark on a fixed clip set every N
               steps and at the end (`SMInRunBench`; default 0 = off), logged
               as `bench_norm_return` / `bench_failed`: the unbiased learning
               curve (`avg_reward` averages episodes the reset sampler chose)
--bench-clips K  that set: K clips evenly spaced over the library (default
               the benchmark's lane count, 512 at paper scale: one clip per lane)
--bench-list FILE  that set: the clips whose library indices FILE lists, one per
               line (e.g. a benchmark's failures and hardest clips)
--resume PATH  go on from a checkpoint (`last`, or a run's `final.ckpt`): its
               networks and counters; `--iters` stays the run's TOTAL. The
               replay and Adam start empty, the sampler's estimates fresh
--lr-restart R   with --resume, realmimic's warm restart: the lr restarts at
               R x lr (default 0.3) and decays by a second cosine to 0.03 x lr
               over --lr-restart-decay N iterations (default: to --iters);
               0 = go on with the first schedule
--sampler S    the reset sampler's bin estimate: `ema` (the reproduction's,
               default) or `count` (realmimic's: pessimistic for unvisited
               bins, a running mean, clip ends continued)
--sampler-seed CSV  with `count`: start the estimate from a benchmark of the
               resumed policy (`supermimic_eval`'s benchmark.csv on the same
               library): failed clips' bins at 0, the others at G_MAX x their
               return, one visit each; skips the coverage phase of a fine-tune
--lr X         the base learning rate (default the config's 2e-4; 4e-4 with --fast)
--sched-iters T  the learning rate's cosine runs over T steps (default: --iters). A
               short run that should see the lr of a long one stops early on
               the long one's schedule (320000 = the 320k run's)
--lr-floor R   the cosine's last value, R x lr (default 0.03)
--lr-end N     the iteration it is reached at (default: 250 / 320 of --sched-iters).
               A step planned for a short run: --lr-floor 0.3 --lr-end 0.95 x --iters
--bench-live   with --pi-ema and --bench-every: the benchmark also scores the LIVE
               policy (`bench_live_norm_return`), what a run without the average
               would deploy; every benchmark logs `bench_train_s` and
               `bench_updates`, the training seconds and updates so far
--fast         the public recipes' loop (`docs/SUPERMIMIC_FAST_TRAINING_PLAN.md`,
               `supermimic/fast.mojo`): BlinkMimic's values for the six knobs below
               and lr 4e-4. Each knob can also be set alone:
--pi-ema D       deploy a running average of the policy, decay D per update
                 (0.995): checkpoints and the benchmark use it; 0 = off
--wm-batches N   world-model batches per update (5; default the config's 10)
--pi-lr-mult M   the policy's lr = lr x M (4) until the training return reaches
--lr-decay-ret R   R (0.75), at update --lr-decay-by U (1400) at the latest,
--lr-decay-len L   then back to x 1 over L updates (300)
--action-noise S collection's action noise std (default 0.1 with noise)
--ref-skip       action = decoder output + the action that commands the target
                 pose (--no-ref-skip turns the preset's off); kept in the checkpoint
--analytic-term  imagination terminates on the real thresholds through a sigmoid,
                 not on the learned head (--learned-term turns the preset's off)
--v-max V        cap V at V in the bootstrap and the critic's targets (10 is this
                 reward's ceiling 0.1 / (1 - 0.99); default 0 = no cap; not in --fast)
--muon           Muon on the hidden weight matrices of the world model's dynamics and
                 of the policy's encoder and decoder, Adam on everything else
                 (--no-muon turns the preset's off); --muon-wd W its weight decay
                 (default 0, BlinkMimic's; the official code uses 0.1)
--wm-mirror S    replace the share S of every world-model batch by its left-right
                 mirror image (0.5 in --fast; 0 = none). mjlab's G1 only so far
--act-clip K     in the imagined rollout's reverse pass, scale each lane's action
                 gradient down to at most K x the batch's median, at every step
                 (NablaPO's per-sample clip, its K is 3; default 0 = off)
A BUILD constant, not a flag: `-D SM_WM_DRIFT_MILLI=625` makes the world model
advance poses with 0.625 of the new velocity and 0.375 of the old one (default
1000: the new velocity only). Checkpoints carry it and refuse the other build.

`-D SM_EXACT=1` (with SM_GPU=2 and --analytic-term) replaces the world model by
the simulator and its own gradient (`supermimic/sim_dynamics.mojo`; NVIDIA,
mjlab's G1); `-D SM_HORIZON=N` sets the imagined steps (32).

THE PROGRAM IS `noeira/deep_agents/supermimic/entry_train.mojo`'s `sm_train_main`,
generic over the robot; this main picks the robot and names its runs.

THE RUN IS AN OBJECT ON DISK: `runs/<id>/` holds `run.kv`, `metrics.csv` (the
`SMMetrics` bundle every `--log` steps) and the checkpoint `last` (world
model + policy + critic, one v3 file); the monitor gets the same metrics
under the same id when `.env` names it (`NOEIRA_CLOUD_URL`).
"""


from noeira.deep_agents.supermimic.cli import SMRunNames
from noeira.deep_agents.supermimic.entry_train import SM_TRAIN_BENCH_LANES, SMTrainC, sm_train_main
from noeira.deep_agents.supermimic.robot import (
    BhlBatchedSim, BhlRobot, G1BatchedSim, G1MjlabBatchedSim, G1MjlabRobot, G1Robot,
)
from noeira.envs.robots.berkeley_humanoid_lite_config import BHL_EFFORT_PCT, BHL_SPEED_PCT
from std.sys import get_defined_int


# The robot: mjlab's G1 (the reproduction's body) by default; `-D SM_BFM_G1=1`
# selects BFM-Zero's G1 (checkpoints trained before 2026-11-05 are on it),
# `-D SM_BHL=1` Berkeley Humanoid Lite.
comptime BFM_G1 = get_defined_int["SM_BFM_G1", 0]() != 0
comptime BHL = get_defined_int["SM_BHL", 0]() != 0
comptime Robot = BhlRobot if BHL else (G1Robot if BFM_G1 else G1MjlabRobot)
comptime RBatched[N: Int] = BhlBatchedSim[N] if BHL else (G1BatchedSim[N] if BFM_G1 else G1MjlabBatchedSim[N])
comptime C = SMTrainC[Robot]


def main() raises:
    var names = SMRunNames(
        project=String("bhl") if BHL else String("g1"),
        env=String("noeira:bhl/supermimic_tracking") if BHL else String("noeira:g1/supermimic_tracking"),
        driver=String("examples/g1/supermimic_train.mojo"),
        slug_suffix=String("-e") + String(BHL_EFFORT_PCT) + String("-s") + String(BHL_SPEED_PCT) if BHL else String(""),
    )
    comptime if BHL:
        # the two actuator knobs of the go/no-go sweep, in percent of BHL's own limits
        names.add_config("bhl_effort_pct", String(BHL_EFFORT_PCT))
        names.add_config("bhl_speed_pct", String(BHL_SPEED_PCT))
    # the synthetic library sways these joints: the G1's waist and arms, BHL's arms
    sm_train_main[C, RBatched[C.LANES], RBatched[SM_TRAIN_BENCH_LANES]](names, 0 if BHL else 15, 10 if BHL else 29)
