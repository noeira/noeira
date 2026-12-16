"""Watch a SuperMimic checkpoint track library clips, generic over the robot:
the core of `examples/g1/supermimic_viewer.mojo` (its docstring lists the
options and what the picture is). A robot's program is a thin main.

    def main() raises:
        sm_viewer_main[SMViewerC[MyRobot]]()

The build flags read here: `-D SM_PAPER=1`, `-D SM_LIGHT=1` (the training
example's widths: a checkpoint loads only into its own config).
"""

from std.sys import get_defined_int

from noeira.deep_agents.supermimic.cli import sm_args, sm_ints_after, sm_library_upto, sm_opt
from noeira.deep_agents.supermimic.config import SMConfig, SMConfigT
from noeira.deep_agents.supermimic.env import SMReplayOf, SMTrackingEnv
from noeira.deep_agents.supermimic.robot import SMDims, TrackingRobot, TrackingSim
from noeira.deep_agents.supermimic.trainer import SuperMimicTrainer
from noeira.nn.constants import DT
from noeira.nn.core.tensor import TensorImpl


comptime P = get_defined_int["SM_PAPER", 0]() != 0
comptime LIGHT = get_defined_int["SM_LIGHT", 0]() != 0 and not P
# the training example's widths (a checkpoint loads only into its own), one lane
comptime SMViewerC[R: TrackingRobot] = SMConfig[
    "cpu", R,
    2048 if P else (1024 if LIGHT else 128), 64,
    2048 if P else (1024 if LIGHT else 128), 1024 if P else (512 if LIGHT else 64),
    512 if P else (256 if LIGHT else 64), 256 if P else (128 if LIGHT else 32),
    2048 if P else (1024 if LIGHT else 128), 1024 if P else (512 if LIGHT else 64),
    512 if P else (256 if LIGHT else 64), 256 if P else (128 if LIGHT else 32),
    256 if P else (128 if LIGHT else 64), 128 if P else (64 if LIGHT else 32),
    1, 64, 16, 32,
]


def sm_viewer_main[C: SMConfigT]() raises:
    """The viewer on `C.ROBOT`, one lane of its CPU env."""
    comptime Robot = C.ROBOT
    comptime D = SMDims[Robot]
    var args = sm_args()
    var ckpt = sm_opt(args, String("--ckpt"), String(""))
    var store = sm_opt(args, String("--store"), String(""))
    var fps = Int(sm_opt(args, String("--fps"), String("50")))
    var clips = sm_ints_after(args, String("--clips"))
    var record = sm_opt(args, String("--record"), String(""))
    if ckpt == "" or store == "":
        raise Error("give --ckpt PATH and --store PATH")
    if len(clips) == 0:
        clips.append(0)
    var upto = 0
    for k in range(len(clips)):
        upto = max(upto, clips[k])
    var trainer = SuperMimicTrainer[C].for_robot(Robot.SIM.create())
    var ctr = trainer.load_state(ckpt)
    print("checkpoint at iteration", ctr[0], "(", ctr[1], "updates )")
    var env = SMTrackingEnv[Robot](
        1, sm_library_upto[Robot](store, upto), dr=False, obs_noise=False, reset_noise=False, action_noise=0.0, max_episode_steps=0,
    )
    var rb = SMReplayOf[Robot](1, 64)
    var first: List[Int] = [env.lib.clip_start[clips[0]]]
    env.restart(first)
    env.next_frame[0] = env.lib.clip_start[clips[1]] if len(clips) > 1 else env.lib.clip_start[clips[0]]
    if not env.lanes[0].sim.init_renderer():
        raise Error("no window (the renderer did not open)")
    if record.byte_length() > 0:
        env.lanes[0].sim.start_recording(record, fps)
        print("recording to", record)
    var delay = max(1000 // max(fps, 1), 1)
    var hist = TensorImpl[DT].alloc(D.HIST * D.OBS)
    var goals = TensorImpl[DT].alloc(D.GOAL)
    var k = 0
    var ret = 0.0
    var steps = 0
    print("clip", clips[0], ":", env.lib.clip_len[clips[0]], "frames")
    while k < len(clips):
        if env.lanes[0].sim.check_renderer_quit():
            break
        if env.lanes[0].sim.renderer_paused():
            env.lanes[0].sim.render_frame()
            env.lanes[0].sim.renderer_delay(delay)
            continue
        env.policy_inputs(hist, goals)
        var a = trainer.act[1](hist, goals, ori=env.ori_p())
        _ = env.step(a.data, rb)
        ret += env.last_reward[0]
        steps += 1
        env.lanes[0].sim.render_frame()
        env.lanes[0].sim.renderer_delay(delay)
        if env.lanes[0].ep_len == 0:            # the clip ended (the lane was reset to the next)
            var failed = env.last_terminated[0]
            print("  normalised return", ret / (0.1 * Float64(max(steps, 1))), "|", steps, "steps |", "FAILED" if failed else "completed")
            k += 1
            ret = 0.0
            steps = 0
            if k < len(clips):
                print("clip", clips[k], ":", env.lib.clip_len[clips[k]], "frames")
                env.next_frame[0] = env.lib.clip_start[clips[k + 1]] if k + 1 < len(clips) else env.lib.clip_start[clips[k]]
    if record.byte_length() > 0:
        env.lanes[0].sim.stop_recording()
    env.lanes[0].sim.close_renderer()
