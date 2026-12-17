# +--------------------------------------------------------------------------+ #
# | SuperMimic on the G1 — the Appendix F benchmark IN STOCK MUJOCO
# +--------------------------------------------------------------------------+ #
"""Score a SuperMimic checkpoint on every clip of a library with MuJoCo itself
(the Python package) as the simulator: does the policy still track outside the
simulator it was trained in?

    pixi run -e nvidia mojo build -I . -D SM_PAPER=1 -D SM_FAST=1 -D SM_WM_DRIFT_MILLI=625 examples/g1/supermimic_eval_mujoco.mojo -o sm_eval_mj
    SM_MJ=model pixi run -e nvidia ./sm_eval_mj --ckpt PATH --store PATH --csv out.csv

The protocol is `eval.mojo`'s (every clip once from its first frame, no noise,
no randomisation, foot friction 1, a clip fails when the training termination
fires), on the CPU tracking env (`env.mojo`): the observations, the goals, the
reward and the termination are the training code's, and MuJoCo replaces the
simulator alone: `mj_step` on the same XML with MuJoCo's native position
servos. The policy runs on the GPU for all lanes at once.

`SM_MJ` chooses MuJoCo's settings and `SM_MJ_FRICTION` the feet's friction:
`tools/supermimic/mujoco_lanes.py`, whose own test checks the servo.

`-D EVAL_OWN_SIM=1` builds the CONTROL: the same program with noeira's CPU
simulator (float64). Its score against `supermimic_eval`'s (the device env,
float32) says what this program itself changes, before MuJoCo is read.

Options
-------
--ckpt PATH      a checkpoint, or a comma-separated list (the mean policy)
--store PATH     a store, a comma-separated list or a directory of stores
--max-clips N    the first N clips only (0 = all)
--csv PATH       per-clip results: clip,frames,steps,norm_return,failed

⚠ SEED is confidential: run it on private compute only.
"""

from std.os import abort
from std.python import Python, PythonObject
from std.sys import get_defined_int
from std.time import perf_counter_ns

from max.gpu.host import DeviceContext

from noeira.deep_agents.supermimic.cli import sm_args, sm_library_sized, sm_opt
from noeira.deep_agents.supermimic.entry_eval import SMEvalC
from noeira.deep_agents.supermimic.env import SMReplayOf, SMTrackingEnv
from noeira.deep_agents.supermimic.eval import SM_MAX_STEP_REWARD, SMClipResult, sm_summarize
from noeira.deep_agents.supermimic.heads import SM_N_TERMS
from noeira.deep_agents.supermimic.robot import G1MjlabRobot, G1MjlabSim, SMDims, TrackingRobot, TrackingSim
from noeira.deep_agents.supermimic.trainer import SuperMimicTrainer
from noeira.envs.robots.unitree_g1_mjlab_pd import g1m_action_scale, g1m_default_pos, g1m_effort, g1m_kd, g1m_kp
from noeira.io.fileio import write_text_atomic
from noeira.nn.constants import DT
from noeira.nn.core.tensor import TensorImpl
from noeira.physics3d.gpu.constants import GEOM_IDX_FRICTION


comptime OWN_SIM = get_defined_int["EVAL_OWN_SIM", 0]() != 0
comptime N = get_defined_int["EVAL_LANES", 64]()
comptime F64P = Pointer[Float64, MutUntrackedOrigin]      # numpy owns it; the lane keeps it alive


def clip_queues(lens: List[Int], n_clips: Int) -> List[List[Int]]:
    """Each lane's clips: the longest first, each to the lane with the fewest
    frames so far, so that the lanes end together (every lane steps until the
    last one is done)."""
    var order = List[Int]()
    for c in range(n_clips):
        order.append(c)
    for i in range(n_clips):
        var top = i
        for j in range(i + 1, n_clips):
            if lens[order[j]] > lens[order[top]]:
                top = j
        var t = order[i]
        order[i] = order[top]
        order[top] = t
    var queues = List[List[Int]]()
    var load = List[Int](length=N, fill=0)
    for _ in range(N):
        queues.append(List[Int]())
    for i in range(n_clips):
        var lane = 0
        for l in range(1, N):
            if load[l] < load[lane]:
                lane = l
        queues[lane].append(order[i])
        load[lane] += lens[order[i]]
    return queues^


def mujoco_module() raises -> PythonObject:
    _ = Python.evaluate("__import__('sys').path.insert(0, 'tools/supermimic')")
    return Python.import_module("mujoco_lanes")


def mujoco_setup() raises -> String:
    """Build the shared `mjModel` with the servo's gains; its description."""
    var kp = Python.evaluate("[]")
    var kd = Python.evaluate("[]")
    var effort = Python.evaluate("[]")
    for j in range(G1MjlabRobot.NDOF):
        _ = kp.append(g1m_kp(j))
        _ = kd.append(g1m_kd(j))
        _ = effort.append(g1m_effort(j))
    return String(mujoco_module().setup(kp, kd, effort))


struct G1MujocoSim(TrackingSim):
    """One lane of stock MuJoCo. `rec` is noeira's own simulator, never
    stepped: the env reads the model's records (joint limits, body tree, foot
    geoms) from it. The state lives in the lane's `mjData`."""
    var rec: G1MjlabSim
    var mod: PythonObject
    var lane: PythonObject
    var q: F64P
    var v: F64P
    var ctrl: F64P

    def __init__(out self, var rec: G1MjlabSim, var mod: PythonObject, var lane: PythonObject, q: F64P, v: F64P, ctrl: F64P):
        self.rec = rec^
        self.mod = mod^
        self.lane = lane^
        self.q = q
        self.v = v
        self.ctrl = ctrl

    def __init__(out self, *, deinit move: Self):
        self.rec = move.rec^
        self.mod = move.mod^
        self.lane = move.lane^
        self.q = move.q
        self.v = move.v
        self.ctrl = move.ctrl

    @staticmethod
    def create() raises -> Self:
        _ = mujoco_setup()
        var mod = mujoco_module()
        var lane = mod.Lane()
        var at = lane.addresses()
        return Self(
            G1MjlabSim.create(), mod^, lane^,
            F64P(unsafe_from_address=Int(py=at[0])), F64P(unsafe_from_address=Int(py=at[1])), F64P(unsafe_from_address=Int(py=at[2])),
        )

    def set_state(mut self, qpos: List[Float64], qvel: List[Float64]):
        try:
            _ = self.lane.clear()
            for k in range(G1MjlabRobot.NQ):
                self.q[unsafe_offset=k] = qpos[k]
            for k in range(G1MjlabRobot.NV):
                self.v[unsafe_offset=k] = qvel[k]
            _ = self.lane.forward()
        except e:
            abort(String("G1MujocoSim.set_state: ") + String(e))

    def control_step(mut self, a: List[Float64], bias: List[Float64]):
        for j in range(G1MjlabRobot.NDOF):
            self.ctrl[unsafe_offset=j] = g1m_default_pos(j) + g1m_action_scale(j) * a[j] - bias[j]
        try:
            _ = self.lane.step()
        except e:
            abort(String("G1MujocoSim.control_step: ") + String(e))

    def qpos(self, i: Int) -> Float64:
        return self.q[unsafe_offset=i]

    def qvel(self, i: Int) -> Float64:
        return self.v[unsafe_offset=i]

    def body_field(self, b: Int, k: Int) -> Float64:
        return self.rec.body_field(b, k)

    def set_body_field(mut self, b: Int, k: Int, v: Float64):
        abort("G1MujocoSim.set_body_field: the evaluation changes no body")

    def joint_field(self, j: Int, k: Int) -> Float64:
        return self.rec.joint_field(j, k)

    def geom_field(self, g: Int, k: Int) -> Float64:
        return self.rec.geom_field(g, k)

    def set_geom_field(mut self, g: Int, k: Int, v: Float64):
        """The env writes the feet alone: their priority (1 in the XML
        already) and their sliding friction, the same for every lane here."""
        self.rec.set_geom_field(g, k, v)
        if k == GEOM_IDX_FRICTION:
            try:
                _ = self.mod.set_foot_friction(v)
            except e:
                abort(String("G1MujocoSim.set_geom_field: ") + String(e))

    def num_geoms(self) -> Int:
        return self.rec.num_geoms()

    # no window
    def init_renderer(mut self) raises -> Bool:
        return False

    def render_frame(mut self) raises:
        pass

    def renderer_delay(self, ms: Int):
        pass

    def check_renderer_quit(mut self) -> Bool:
        return False

    def renderer_paused(self) -> Bool:
        return False

    def start_recording(mut self, path: String, fps: Int) raises:
        raise Error("G1MujocoSim: no renderer")

    def stop_recording(mut self) raises:
        pass

    def close_renderer(mut self) raises:
        pass


struct G1MujocoRobot(TrackingRobot):
    """`G1MjlabRobot` with MuJoCo as its CPU simulator."""
    comptime B = G1MjlabRobot
    comptime NQ = Self.B.NQ
    comptime NV = Self.B.NV
    comptime NDOF = Self.B.NDOF
    comptime NBODY = Self.B.NBODY
    comptime NJOINT = Self.B.NJOINT
    comptime N_TRACKED = Self.B.N_TRACKED
    comptime SIM = G1MujocoSim
    comptime PROMPT_LEN: Float64 = Self.B.PROMPT_LEN
    comptime PROMPT_SPEED: Float64 = Self.B.PROMPT_SPEED

    @staticmethod
    def mjcf_path() -> String:
        return G1MjlabRobot.mjcf_path()

    @staticmethod
    def tracked_bodies() -> List[String]:
        return G1MjlabRobot.tracked_bodies()

    @staticmethod
    def anchor_body() -> String:
        return G1MjlabRobot.anchor_body()

    @staticmethod
    def root_body() -> String:
        return G1MjlabRobot.root_body()

    @staticmethod
    def foot_bodies() -> List[String]:
        return G1MjlabRobot.foot_bodies()

    @staticmethod
    def com_body() -> String:
        return G1MjlabRobot.com_body()

    @staticmethod
    def hand_bodies() -> List[String]:
        return G1MjlabRobot.hand_bodies()

    @staticmethod
    def default_joint_pos(j: Int) -> Float64:
        return G1MjlabRobot.default_joint_pos(j)

    @staticmethod
    def action_scale(j: Int) -> Float64:
        return G1MjlabRobot.action_scale(j)

    @staticmethod
    def joint_name(j: Int) -> String:
        return G1MjlabRobot.joint_name(j)

    @staticmethod
    def soft_limit_factor() -> Float64:
        return G1MjlabRobot.soft_limit_factor()


comptime Robot = G1MjlabRobot if OWN_SIM else G1MujocoRobot
comptime C = SMEvalC[G1MjlabRobot]          # the trainer's robot: the networks are the same


def main() raises:
    comptime D = SMDims[Robot]
    var args = sm_args()
    var ckpt = sm_opt(args, String("--ckpt"), String(""))
    var store = sm_opt(args, String("--store"), String(""))
    var csv_path = sm_opt(args, String("--csv"), String(""))
    var max_clips = Int(sm_opt(args, String("--max-clips"), String("0")))
    if ckpt == "" or store == "":
        raise Error("give --ckpt PATH and --store PATH")
    print("simulator:", String("noeira, CPU, float64") if OWN_SIM else mujoco_setup())
    var ctx = DeviceContext()
    var trainer = SuperMimicTrainer[C].for_robot(G1MjlabSim.create(), Optional(ctx))
    var paths = List[String]()
    for p in ckpt.split(","):
        paths.append(String(p.strip()))
    var ctr = trainer.load_average(paths)
    print("checkpoint:", ckpt, "| iteration", ctr[0], "| updates", ctr[1])

    var lib = sm_library_sized[Robot](store, max_clips)
    var n_clips = lib.num_clips if max_clips <= 0 else min(max_clips, lib.num_clips)
    var env = SMTrackingEnv[Robot](
        N, lib^, dr=False, obs_noise=False, reset_noise=False, action_noise=0.0, max_episode_steps=0,
    )
    comptime if not OWN_SIM:
        print("foot geoms", len(env.tables.feet), "| foot friction", String(mujoco_module().foot_friction()))
    var rb = SMReplayOf[Robot](N, 4)           # the env writes rows; nobody samples them
    var hist = TensorImpl[DT].alloc(N * D.HIST * D.OBS)
    var goals = TensorImpl[DT].alloc(N * D.GOAL)

    var queues = clip_queues(env.lib.clip_len, n_clips)
    var at = List[Int](length=N, fill=0)            # the place in its queue of the clip a lane plays
    var frames0 = List[Int](length=N, fill=0)
    for l in range(N):
        frames0[l] = env.lib.clip_start[queues[l][0] if len(queues[l]) > 0 else 0]
    env.restart(frames0)
    for l in range(N):
        env.next_frame[l] = env.lib.clip_start[queues[l][1] if len(queues[l]) > 1 else 0]
    var ret = List[Float64](length=N, fill=0.0)
    var steps = List[Int](length=N, fill=0)
    var results = List[SMClipResult]()
    var t0 = perf_counter_ns()
    var total = 0
    while len(results) < n_clips:
        env.policy_inputs(hist, goals)
        var a = trainer.act[N](hist, goals, ori=env.ori_p())
        _ = env.step(a.data, rb)
        for l in range(N):
            if at[l] >= len(queues[l]):
                continue
            ret[l] += env.last_reward[l]
            steps[l] += 1
            total += 1
            if env.lanes[l].ep_len != 0:
                continue
            var c = queues[l][at[l]]
            results.append(SMClipResult(
                c, env.lib.clip_len[c], steps[l], ret[l] / (SM_MAX_STEP_REWARD * Float64(steps[l])),
                env.last_terminated[l], List[Float64](length=SM_N_TERMS, fill=0.0),
            ))
            # the lane was just reset to its queued clip: advance the queue
            at[l] += 1
            env.next_frame[l] = env.lib.clip_start[queues[l][at[l] + 1] if at[l] + 1 < len(queues[l]) else 0]
            ret[l] = 0.0
            steps[l] = 0
            if len(results) % 200 == 0:
                print("  evaluated", len(results), "/", n_clips, "|", total, "steps |", Float64(perf_counter_ns() - t0) * 1e-9, "s")
    var s = sm_summarize(results)
    print(
        s.clips, "clips | failed", s.failed, "| mean norm return", s.mean_norm_return, "| step-weighted",
        s.step_weighted_norm_return, "|", total, "steps |", Float64(perf_counter_ns() - t0) * 1e-9, "s",
    )
    if csv_path != "":
        var csv = String("clip,frames,steps,norm_return,failed\n")
        for i in range(len(results)):
            ref r = results[i]
            csv += String(r.clip) + "," + String(r.frames) + "," + String(r.steps) + "," + String(r.norm_return) + "," + ("1" if r.failed else "0") + "\n"
        write_text_atomic(csv_path, csv)
        print("per-clip results:", csv_path)
