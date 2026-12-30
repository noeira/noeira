# +--------------------------------------------------------------------------+ #
# | SuperMimic: the robot interface — what the method needs from a body
# +--------------------------------------------------------------------------+ #
"""Everything SuperMimic knows about a robot goes through two traits, so a new
humanoid is one conformer of each: the G1 twice (BFM-Zero's body, mjlab's)
and Berkeley Humanoid Lite (`BhlRobot`).

`TrackingRobot` (comptime, never instantiated): the dimensions, the BODIES BY
NAME (tracked set, anchor, root, feet, the body whose CoM is randomised), the
default pose and the soft-limit factor, and `SIM`, its simulator lane.
Requirements on the model: a single tree with a FREE root and HINGE joints
otherwise (MuJoCo order: qpos = root pos, root quat, hinges).

`TrackingSim`: one simulator lane. It owns the action semantics: a control
step applies `target = q0 + scale·a − bias` (mjlab's joint-position action
with the encoder bias), whatever the underlying env's own action convention.
It exposes the model's body / joint / geom records for the tables SuperMimic
builds once (FK tree, foot geoms, limits) and for per-episode randomisation.

`TrackingBatchedSim`: N lanes of the same robot on the device (the GPU env,
`env_gpu.mojo`), with the same action law. Its model records are SHARED by
the lanes (one model per batch); a sim with `LANE_DR` also takes per-lane
overrides of contact friction and CoM by body (`lane_dr_ptr`,
`physics3d/constraints/lane_dr.mojo`), which is how the env randomises them
per lane. Per-lane state (qpos, qvel) is device memory.

Every width the method uses follows from the robot (`SMDims[R]`):

    state     S  = nq + nv                      71 on the G1 (29 DoF)
    delta     D  = 3 + 3 + n + 3 + 3 + n        70
    obs       O  = 3n + 6                       93
    context   X  = 1 + n + 3 (friction, bias, CoM offset)   33
    goal / f  G  = 2n + 10                      68
    ref row   R  = 13·n_tracked + 7             189
"""

from std.math import ceildiv
from std.sys import get_defined_int

from max.gpu import global_idx
from max.gpu.host import DeviceBuffer, DeviceContext

from noeira.core.cont_action import ContAction
from noeira.envs.robots import UnitreeG1
from noeira.envs.robots.unitree_g1 import UnitreeG1BatchedDR
from noeira.envs.phyics3d_batched_env import Phyics3dBatchedEnv
from noeira.envs.robots.unitree_g1_mjlab import UnitreeG1Mjlab
from noeira.envs.robots.unitree_g1_mjlab_box import UnitreeG1MjlabBox
from noeira.envs.robots.unitree_g1_mjlab_box_xml import G1M_BOX_QPOS, G1M_BOX_QVEL, UnitreeG1MjlabBoxModel
from noeira.envs.robots.unitree_g1_mjlab_config import UnitreeG1MjlabConfig
from noeira.envs.robots.unitree_g1_mjlab_xml import ROOT_QVEL_SIZE as G1M_ROOT_QVEL, UnitreeG1MjlabModel
from noeira.envs.phyics3d_env import Phyics3dEnv
from noeira.envs.robots.unitree_g1_mjlab_pd import G1M_N_DOF, g1m_action_scale, g1m_default_pos, g1m_dof_name
from noeira.envs.robots.berkeley_humanoid_lite import BerkeleyHumanoidLite, BerkeleyHumanoidLiteBatchedDR
from noeira.envs.robots.berkeley_humanoid_lite_config import bhl_effort_limit
from noeira.envs.robots.berkeley_humanoid_lite_pd import (
    BHL_ACTION_SCALE, BHL_N_DOF, BHL_SOFT_LIMIT_FACTOR, bhl_default_pos, bhl_kd, bhl_kp,
)
from noeira.envs.robots.berkeley_humanoid_lite_xml import BHL_XML_PATH
from noeira.nn.constants import DT
from noeira.nn.core.ptr import mptr
from noeira.nn.core.tensor import TensorImpl
from noeira.envs.robots.unitree_g1_pd import G1_N_DOF, g1_default_pos, g1_effort, g1_kp
from noeira.physics3d.gpu.constants import (
    BODY_IDX_INV_IXX, BODY_IDX_INV_MASS, BODY_IDX_IXX, BODY_IDX_MASS, MODEL_BODY_SIZE, MODEL_GEOM_SIZE, MODEL_JOINT_SIZE,
    MODEL_META_IDX_GRAVITY_Z, MODEL_META_IDX_MEANINERTIA,
)
from noeira.physics3d.model.model_def import ModelDefLike
from noeira.physics3d.parser.runtime_load import parse_model_runtime


# Build defines of the mjlab G1's simulators. Off by default: the types are then the ones they were.
# `-D SM_XFRC=1`: the CPU box simulator takes an external wrench (`physics3d/dynamics/xfrc.mojo`), which
# `set_box_load` and `set_body_force_at` write.
comptime SM_XFRC: Bool = get_defined_int["SM_XFRC", 0]() != 0
# `-D SM_LANE_MASS=1`: the simulators hold a per-lane mass for free bodies (`physics3d/dynamics/lane_mass.mojo`):
# `set_box_lane_mass` on the CPU box simulator, `lane_mass_ptr` / `sync_lane_mass` on the batched ones (the
# object env draws each lane's mass at its reset, `object_env_gpu.SMObjTrackingEnvGpu`).
comptime SM_LANE_MASS: Bool = get_defined_int["SM_LANE_MASS", 0]() != 0
# `-D SM_POLICY_ORI=1`: the tracker's decoder also sees the reference root's orientation relative to the robot's
# own (6 numbers, `lanes.sm_rel_ori_lane`), as BlinkMimic 2's and NablaPO's do. Without it nothing in the
# policy's inputs says which way the reference faces: the goal is written in the reference's own heading. It
# widens the decoder's input, so it is a build's property: a checkpoint loads only in a build with the same
# setting. The prompt and object interfaces refuse it.
comptime SM_POLICY_ORI: Bool = get_defined_int["SM_POLICY_ORI", 0]() != 0
# `-D SM_POLICY_SYM=1`: the tracker's policy is left-right symmetric by construction, as MimicNow's:
# a(x) = (f(x) + M_a f(M_x x)) / 2, f the encoder and decoder, M the robot's mirror (`tables.sm_mirror_table`).
# The networks keep their shapes and run on two rows per lane. A checkpoint records it and loads only in a build
# with the same setting. The prompt and object interfaces refuse it.
comptime SM_POLICY_SYM: Bool = get_defined_int["SM_POLICY_SYM", 0]() != 0
comptime SM_POLICY_ROWS: Int = 2 if SM_POLICY_SYM else 1      # the policy networks' rows per lane


trait TrackingSim(Movable & Deinitable):
    """One simulator lane."""

    @staticmethod
    def create() raises -> Self:
        ...

    def set_state(mut self, qpos: List[Float64], qvel: List[Float64]):
        """Write (qpos, qvel) and refresh kinematics."""
        ...

    def control_step(mut self, a: List[Float64], bias: List[Float64]):
        """One control step (all substeps) with the PD target
        `q0 + scale·a − bias` per joint."""
        ...

    def qpos(self, i: Int) -> Float64:
        ...

    def qvel(self, i: Int) -> Float64:
        ...

    def body_field(self, b: Int, k: Int) -> Float64:
        """Model body record `b`, field `k` (`BODY_IDX_*`)."""
        ...

    def set_body_field(mut self, b: Int, k: Int, v: Float64):
        ...

    def joint_field(self, j: Int, k: Int) -> Float64:
        ...

    def geom_field(self, g: Int, k: Int) -> Float64:
        ...

    def set_geom_field(mut self, g: Int, k: Int, v: Float64):
        ...

    def num_geoms(self) -> Int:
        ...

    # A free object beside the robot (`G1MjlabBoxSim`). A simulator without one
    # keeps these defaults, which REFUSE: a driver that asks for the object of
    # a robot-only simulator is a wiring mistake, not a zero.
    def set_box(mut self, q: List[Float64], v: List[Float64]) raises:
        """The object's pose [pos 3, quat WXYZ] and velocity [linear 3
        (world), angular 3 (its own frame)]; the robot's state is kept."""
        raise Error("TrackingSim.set_box: this simulator holds no object")

    def box_qpos(self, k: Int) raises -> Float64:
        raise Error("TrackingSim.box_qpos: this simulator holds no object")

    def box_qvel(self, k: Int) raises -> Float64:
        raise Error("TrackingSim.box_qvel: this simulator holds no object")

    def set_box_load(mut self, kg: Float64) raises:
        """A constant vertical force on the object, the weight of `kg` more
        kilograms (negative: lighter), until it is set again. Weight only:
        the object's inertia stays the model's. Needs a simulator built with
        an external wrench (`-D SM_XFRC=1`)."""
        raise Error("TrackingSim.set_box_load: this simulator takes no load on an object")

    def joint_torque(self, j: Int) raises -> Float64:
        """The torque the last substep applied at actuated joint j, N·m
        (after the actuator's clip)."""
        raise Error("TrackingSim.joint_torque: this simulator does not report torques")

    def body_point(self, body: Int, lx: Float64, ly: Float64, lz: Float64) raises -> List[Float64]:
        """The world position of the point (lx, ly, lz) of body `body`'s own
        frame (model body id, world = 0), from the simulator's kinematics: of
        the state last set, or, after a control step, of its last substep."""
        raise Error("TrackingSim.body_point: this simulator does not report body poses")

    def set_body_force_at(
        mut self, body: Int, lx: Float64, ly: Float64, lz: Float64, fx: Float64, fy: Float64, fz: Float64,
    ) raises:
        """The WORLD force (fx, fy, fz) on body `body`, acting at the point
        (lx, ly, lz) of its own frame, in place of whatever wrench the body
        held. Written from the current kinematics as MuJoCo's record (the
        force at the body's centre of mass and the torque of its lever), so it
        is the caller's to write again as the body moves: once a control step.
        Zero clears it. Needs a simulator built with an external wrench
        (`-D SM_XFRC=1`)."""
        raise Error("TrackingSim.set_body_force_at: this simulator takes no external force")

    def scale_box_mass(mut self, s: Float64, weights: Bool) raises:
        """The object's mass times `s` (> 0), in THIS simulator's model: its
        mass and inertia and their inverses, and with `weights` the three
        model-time quantities a build derives from them: the solver's weights
        of the object and of its dofs (over `s`), its dofs' `dof_M0`, and the
        model's mean inertia. Together that is the model built with that mass. Multiplies what the
        model holds now: twice by 2 is 4. A CPU lane owns its model; a device
        batch shares one, and takes a per-lane mass another way."""
        raise Error("TrackingSim.scale_box_mass: this simulator holds no object")

    def set_box_lane_mass(mut self, s: Float64) raises:
        """The object's mass times `s` through the simulator's per-lane mass
        (`physics3d/dynamics/lane_mass.mojo`), the path a device batch uses:
        the model stays as it is. Needs `-D SM_LANE_MASS=1`."""
        raise Error("TrackingSim.set_box_lane_mass: this simulator takes no per-lane mass")

    # The window, for `supermimic_viewer` (forwards to the env's renderer).
    def init_renderer(mut self) raises -> Bool:
        ...

    def render_frame(mut self) raises:
        ...

    def renderer_delay(self, ms: Int):
        ...

    def check_renderer_quit(mut self) -> Bool:
        ...

    def renderer_paused(self) -> Bool:
        ...

    def start_recording(mut self, path: String, fps: Int) raises:
        ...

    def stop_recording(mut self) raises:
        ...

    def close_renderer(mut self) raises:
        ...


trait TrackingBatchedSim(Movable & Deinitable):
    """N simulator lanes on the device. Pointers are device pointers into
    float32 buffers; lane l's slice starts at l·width."""
    comptime N: Int
    comptime LANE_DR: Bool       # takes per-lane friction / CoM overrides
    comptime LANE_MASS: Bool = False   # takes a per-lane mass for free bodies (`lane_mass_ptr`, `sync_lane_mass`)
    # The SIMULATOR's per-lane strides. They are the robot's (R.NQ, R.NV,
    # R.NBODY + 1) unless the simulator holds more bodies than the robot, which
    # then come AFTER it in every array (the carry-box family): the robot's
    # entries are the first ones of a lane either way.
    comptime SIM_NQ: Int
    comptime SIM_NV: Int
    comptime SIM_NBODY: Int      # world included

    @staticmethod
    def create(ctx: DeviceContext[]) raises -> Self:
        ...

    def lane_dr_ptr(mut self) -> Pointer[Scalar[DT], MutAnyOrigin]:
        """[N · SIM_NBODY · LANE_DR_STRIDE] on the device (world body
        included); read by the physics only when `LANE_DR`."""
        ...

    def qpos_ptr(mut self) -> Pointer[Scalar[DT], MutAnyOrigin]:
        """[N · SIM_NQ] (MuJoCo layout; the robot's nq first)."""
        ...

    def qvel_ptr(mut self) -> Pointer[Scalar[DT], MutAnyOrigin]:
        """[N · SIM_NV] (the robot's nv first); the free joint's angular
        velocity in the body frame."""
        ...

    def control_step(
        mut self, ctx: DeviceContext[], a: Pointer[Scalar[DT], MutAnyOrigin],
        bias: Pointer[Scalar[DT], MutAnyOrigin], bias_stride: Int, seed: UInt64,
    ) raises:
        """One control step for every lane, PD target `q0 + scale·a − bias`:
        a [N · n], lane l's bias at bias[l · bias_stride : + n]."""
        ...

    def reset_lanes(mut self, ctx: DeviceContext[], mask: Pointer[Scalar[DT], MutAnyOrigin], seed: UInt64) raises:
        """Clear the lanes with mask[l] > 0.5 (solver carries, activations) to
        a fresh-episode state; the caller then writes their qpos / qvel and
        calls `refresh`."""
        ...

    def refresh(mut self, ctx: DeviceContext[]) raises:
        """Kinematics from the current qpos / qvel (after writing them)."""
        ...

    def body_field(self, b: Int, k: Int) -> Float64:
        """Model body record b, field k (the host copy of the shared model)."""
        ...

    def set_body_field_all(mut self, ctx: DeviceContext[], b: Int, k: Int, v: Float64) raises:
        """Model body record b, field k, for every lane (shared model)."""
        ...

    def set_geom_field_all(mut self, ctx: DeviceContext[], g: Int, k: Int, v: Float64) raises:
        ...

    # A per-lane mass for free bodies (`physics3d/dynamics/lane_mass.mojo`). A
    # simulator without one keeps these defaults, which REFUSE.
    def lane_mass_ptr(mut self) raises -> Pointer[Scalar[DT], MutAnyOrigin]:
        """[N · SIM_NBODY] on the device: each lane's scale on each body's
        mass (0 = the model's), for free bodies without a child. After
        writing it, call `sync_lane_mass`."""
        raise Error("TrackingBatchedSim.lane_mass_ptr: this simulator holds no per-lane mass")

    def sync_lane_mass(mut self, ctx: DeviceContext[]) raises:
        """The lanes' solver weights from the scales now on the device."""
        raise Error("TrackingBatchedSim.sync_lane_mass: this simulator holds no per-lane mass")


trait TrackingRobot:
    comptime NQ: Int
    comptime NV: Int
    comptime NDOF: Int
    comptime NBODY: Int          # bodies EXCLUDING the world
    comptime NJOINT: Int
    comptime N_TRACKED: Int
    comptime SIM: TrackingSim
    # The prompt interface's scale (`prompt.mojo`'s `SMPromptScale`), in the
    # G1's units: its lengths (the root's height at the stand over the G1's
    # 0.78 m) and its speeds (the fastest walking the robot has data for over
    # the G1's 2 m/s). 1 and 1 leave every number of the G1's interface as it is.
    comptime PROMPT_LEN: Float64
    comptime PROMPT_SPEED: Float64
    # True when `pd_kp`, `pd_kd` and `pd_effort` below are the simulator's own
    # servo law, `tau = clip(kp·(q0 + scale·a − q) − kd·q̇, ± effort)`. The
    # rewards' torque cost (`heads.SM_TORQUE_COST_MILLI`) is computed from it
    # and refuses to build on a robot that has not declared it.
    comptime PD_DECLARED: Bool = False

    @staticmethod
    def mjcf_path() -> String:
        ...

    @staticmethod
    def tracked_bodies() -> List[String]:
        """The reward's tracked bodies, in the reference's order."""
        ...

    @staticmethod
    def anchor_body() -> String:
        """Re-anchoring frame of the reward (must be tracked)."""
        ...

    @staticmethod
    def root_body() -> String:
        ...

    @staticmethod
    def foot_bodies() -> List[String]:
        """Collision geoms on these bodies or their descendants are the feet."""
        ...

    @staticmethod
    def com_body() -> String:
        """The body whose CoM offset is randomised (ξ's last 3)."""
        ...

    @staticmethod
    def hand_bodies() -> List[String]:
        """Left, then right: the bodies the prompt reward places (`prompt.mojo`)."""
        ...

    @staticmethod
    def default_joint_pos(j: Int) -> Float64:
        ...

    @staticmethod
    def action_scale(j: Int) -> Float64:
        """Radians of PD target per unit of action on joint j (`target = q0 +
        scale·a − bias`). The reference skip (`SuperMimicTrainer.set_ref_skip`)
        needs it; 0 = not declared for this robot, and the skip refuses."""
        return 0.0

    @staticmethod
    def pd_kp(j: Int) -> Float64:
        """Joint j's proportional gain, N·m/rad (`PD_DECLARED`)."""
        return 0.0

    @staticmethod
    def pd_kd(j: Int) -> Float64:
        """Joint j's derivative gain, N·m·s/rad (`PD_DECLARED`)."""
        return 0.0

    @staticmethod
    def pd_effort(j: Int) -> Float64:
        """Joint j's torque limit in force, N·m (`PD_DECLARED`)."""
        return 0.0

    @staticmethod
    def joint_name(j: Int) -> String:
        """Actuated joint j's name. The left-right mirror of the world-model
        batches (`SuperMimicTrainer.set_mirror`) pairs `left_` with `right_`
        joints and flips `_roll_` and `_yaw_` ones by it; "" = not declared
        for this robot, and the mirror refuses."""
        return String("")

    @staticmethod
    def soft_limit_factor() -> Float64:
        ...


struct SMDims[R: TrackingRobot]:
    """The method's widths for robot R."""
    comptime NDOF = Self.R.NDOF
    comptime NQ = Self.R.NQ
    comptime NV = Self.R.NV
    comptime NB = Self.R.NBODY
    comptime S = Self.R.NQ + Self.R.NV
    comptime DELTA = 12 + 2 * Self.R.NDOF
    comptime OBS = 3 * Self.R.NDOF + 6
    comptime X = 1 + Self.R.NDOF + 3
    comptime GOAL_FRAME = 2 * Self.R.NDOF + 10
    comptime N_TRACKED = Self.R.N_TRACKED
    comptime REF_BODY = 13
    comptime REF = 13 * Self.R.N_TRACKED + 7
    comptime FK_BLOCK = 13 * Self.R.NBODY
    comptime GOAL_K = 10                                    # future frames in the goal
    comptime GOAL = Self.GOAL_K * (2 * Self.R.NDOF + 10)
    comptime HIST = 10                                      # observation history
    comptime HIST_FLAT = Self.HIST * (3 * Self.R.NDOF + 6)
    comptime LATENT = 32
    comptime ORI = 6 if SM_POLICY_ORI else 0                # the orientation input, last in the decoder's row
    comptime DEC_IN = Self.LATENT + Self.HIST_FLAT + Self.ORI
    comptime EROOT = 4
    comptime CRITIC_IN = Self.R.NQ + Self.R.NV + Self.GOAL + 1 + Self.R.NDOF + 3 + Self.EROOT
    comptime WM_IN = Self.R.NQ + Self.R.NV + Self.R.NDOF + 1 + Self.R.NDOF + 3   # [canonical S | a n | ξ X]


def sm_body_ids[R: TrackingRobot](names: List[String]) raises -> List[Int]:
    """Model body ids of `names` (world = 0), resolved from the robot's MJCF."""
    var fmd = parse_model_runtime(R.mjcf_path())
    var out = List[Int]()
    for k in range(len(names)):
        var hit = -1
        for b in range(len(fmd.body_names)):
            if fmd.body_names[b] == names[k]:
                hit = b
                break
        if hit < 0:
            raise Error("sm_body_ids: no body '" + names[k] + "' in " + R.mjcf_path())
        out.append(hit)
    if len(fmd.body_names) != R.NBODY + 1:
        raise Error(
            "sm_body_ids: the MJCF has " + String(len(fmd.body_names) - 1) + " bodies, the robot declares "
            + String(R.NBODY)
        )
    return out^


# ── the G1 (BFM-Zero's body, noeira's `UnitreeG1`) ──────────────────────────
struct G1Sim(TrackingSim):
    """`UnitreeG1` on the CPU. Its env action is BFM-Zero's
    (`clip(5a, ±5)·0.25·effort/kp + q0`), so the SuperMimic action a with
    bias b is handed over as `a/5 − b·kp/(1.25·effort)`: the target is then
    `q0 + 0.25·effort/kp·a − b`, mjlab's law (the clip binds at |a| > 5)."""
    var env: UnitreeG1[DType.float64]

    def __init__(out self, var env: UnitreeG1[DType.float64]):
        self.env = env^

    def __init__(out self, *, deinit move: Self):
        self.env = move.env^

    @staticmethod
    def create() raises -> Self:
        var e = UnitreeG1[DType.float64]()
        _ = e.reset()
        return Self(e^)

    def set_state(mut self, qpos: List[Float64], qvel: List[Float64]):
        self.env.set_state(qpos, qvel)

    def control_step(mut self, a: List[Float64], bias: List[Float64]):
        var act = ContAction[G1_N_DOF]()
        for j in range(G1_N_DOF):
            act.data[j] = a[j] / 5.0 - bias[j] * g1_kp(j) / (1.25 * g1_effort(j))
        _ = self.env.step(act)

    def qpos(self, i: Int) -> Float64:
        return Float64(self.env.d.qpos.data[i])

    def qvel(self, i: Int) -> Float64:
        return Float64(self.env.d.qvel.data[i])

    def body_field(self, b: Int, k: Int) -> Float64:
        return Float64(self.env.mf.bodies.data[b * MODEL_BODY_SIZE + k])

    def set_body_field(mut self, b: Int, k: Int, v: Float64):
        self.env.mf.bodies.data[b * MODEL_BODY_SIZE + k] = v

    def joint_field(self, j: Int, k: Int) -> Float64:
        return Float64(self.env.mf.joints.data[j * MODEL_JOINT_SIZE + k])

    def geom_field(self, g: Int, k: Int) -> Float64:
        return Float64(self.env.mf.geoms.data[g * MODEL_GEOM_SIZE + k])

    def set_geom_field(mut self, g: Int, k: Int, v: Float64):
        self.env.mf.geoms.data[g * MODEL_GEOM_SIZE + k] = v

    def num_geoms(self) -> Int:
        return UnitreeG1[DType.float64].NGEOM

    def init_renderer(mut self) raises -> Bool:
        return self.env.init_renderer()

    def render_frame(mut self) raises:
        self.env.render_frame()

    def renderer_delay(self, ms: Int):
        self.env.renderer_delay(ms)

    def check_renderer_quit(mut self) -> Bool:
        return self.env.check_renderer_quit()

    def renderer_paused(self) -> Bool:
        return self.env.renderer_paused()

    def start_recording(mut self, path: String, fps: Int) raises:
        self.env.start_recording(path, fps)

    def stop_recording(mut self) raises:
        self.env.stop_recording()

    def close_renderer(mut self) raises:
        self.env.close_renderer()


def _k_g1_action(
    n_lanes: Int64, a: Pointer[Scalar[DT], MutAnyOrigin], bias: Pointer[Scalar[DT], MutAnyOrigin], bias_stride: Int64,
    k: Pointer[Scalar[DT], MutAnyOrigin], dst: Pointer[Scalar[DT], MutAnyOrigin],
):
    """BFM-Zero's env action for the SuperMimic action a and bias b:
    `a/5 − b · kp/(1.25·effort)` (k holds kp/(1.25·effort) per joint)."""
    var i = Int(global_idx.x)
    if i >= Int(n_lanes) * G1_N_DOF:
        return
    var l = i // G1_N_DOF
    var j = i % G1_N_DOF
    dst[unsafe_offset=i] = a[unsafe_offset=i] / 5 - bias[unsafe_offset=l * Int(bias_stride) + j] * k[unsafe_offset=j]


def _k_copy_mask(n: Int64, src: Pointer[Scalar[DT], MutAnyOrigin], dst: Pointer[Scalar[DT], MutAnyOrigin]):
    var i = Int(global_idx.x)
    if i < Int(n):
        dst[unsafe_offset=i] = src[unsafe_offset=i]


struct G1BatchedSim[N_: Int](TrackingBatchedSim):
    """`UnitreeG1BatchedDR[N]` (float32, NVIDIA only: the G1's nv overflows
    Metal's per-thread stack), with per-lane friction / CoM overrides. The same action law as `G1Sim`, as a kernel
    writing the env's action buffer; resets go through the env's own
    `selective_reset_batch` (it clears what `mj_resetData` clears)."""
    comptime N = Self.N_
    comptime LANE_DR = True
    comptime SIM_NQ = UnitreeG1BatchedDR[Self.N_].NQ
    comptime SIM_NV = UnitreeG1BatchedDR[Self.N_].NV
    comptime SIM_NBODY = UnitreeG1BatchedDR[Self.N_].NBODY
    var env: UnitreeG1BatchedDR[Self.N_]
    var kgain: DeviceBuffer[DT]

    def __init__(out self, var env: UnitreeG1BatchedDR[Self.N_], var kgain: DeviceBuffer[DT]):
        self.env = env^
        self.kgain = kgain^

    def __init__(out self, *, deinit move: Self):
        self.env = move.env^
        self.kgain = move.kgain^

    @staticmethod
    def create(ctx: DeviceContext[]) raises -> Self:
        var env = UnitreeG1BatchedDR[Self.N_](ctx)
        env.reset_batch[Self.N_](Optional(ctx), 0)
        var k = ctx.enqueue_create_buffer[DT](G1_N_DOF)
        var hk = ctx.enqueue_create_host_buffer[DT](G1_N_DOF)
        ctx.synchronize()
        for j in range(G1_N_DOF):
            hk[j] = Scalar[DT](g1_kp(j) / (1.25 * g1_effort(j)))
        ctx.enqueue_copy(k, hk)
        ctx.synchronize()
        return Self(env^, k^)

    def lane_dr_ptr(mut self) -> Pointer[Scalar[DT], MutAnyOrigin]:
        return self.env.lane_dr_ptr()

    def qpos_ptr(mut self) -> Pointer[Scalar[DT], MutAnyOrigin]:
        return mptr(self.env.d.qpos.dev.value().unsafe_ptr())

    def qvel_ptr(mut self) -> Pointer[Scalar[DT], MutAnyOrigin]:
        return mptr(self.env.d.qvel.dev.value().unsafe_ptr())

    def control_step(
        mut self, ctx: DeviceContext[], a: Pointer[Scalar[DT], MutAnyOrigin],
        bias: Pointer[Scalar[DT], MutAnyOrigin], bias_stride: Int, seed: UInt64,
    ) raises:
        comptime NA = Self.N_ * G1_N_DOF
        ctx.enqueue_function[_k_g1_action](
            Int64(Self.N_), a, bias, Int64(bias_stride), mptr(self.kgain.unsafe_ptr()), self.env.action_ptr(),
            grid_dim=ceildiv(NA, 128), block_dim=128,
        )
        self.env.step_batch[Self.N_](Optional(ctx), seed)

    def reset_lanes(mut self, ctx: DeviceContext[], mask: Pointer[Scalar[DT], MutAnyOrigin], seed: UInt64) raises:
        ctx.enqueue_function[_k_copy_mask](
            Int64(Self.N_), mask, mptr(self.env._done.unsafe_ptr()), grid_dim=ceildiv(Self.N_, 128), block_dim=128
        )
        self.env.selective_reset_batch[Self.N_](Optional(ctx), seed)

    def refresh(mut self, ctx: DeviceContext[]) raises:
        self.env._run_fields_fk(ctx)
        self.env._run_fields_vel(ctx)

    def body_field(self, b: Int, k: Int) -> Float64:
        return Float64(self.env.mf.bodies.data[b * MODEL_BODY_SIZE + k])

    def set_body_field_all(mut self, ctx: DeviceContext[], b: Int, k: Int, v: Float64) raises:
        self.env.mf.bodies.data[b * MODEL_BODY_SIZE + k] = Scalar[DT](v)
        self.env.mf.bodies.upload_resident(ctx)

    def set_geom_field_all(mut self, ctx: DeviceContext[], g: Int, k: Int, v: Float64) raises:
        self.env.mf.geoms.data[g * MODEL_GEOM_SIZE + k] = Scalar[DT](v)
        self.env.mf.geoms.upload_resident(ctx)


struct G1Robot(TrackingRobot):
    """`noeira`'s BFM-Zero G1: 29 DoF, 41 bodies (8 massless foot frames and 2
    fixed rubber hands among them), the reproduction's 14 tracked bodies."""
    comptime NQ = 36
    comptime NV = 35
    comptime NDOF = G1_N_DOF
    comptime NBODY = UnitreeG1[DType.float64].NBODY - 1
    comptime NJOINT = UnitreeG1[DType.float64].NJOINT
    comptime N_TRACKED = 14
    comptime SIM = G1Sim
    comptime PROMPT_LEN: Float64 = 1.0
    comptime PROMPT_SPEED: Float64 = 1.0

    @staticmethod
    def mjcf_path() -> String:
        return "noeira/envs/robots/assets/unitree_g1.xml"

    @staticmethod
    def tracked_bodies() -> List[String]:
        return [
            "pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link",
            "right_hip_roll_link", "right_knee_link", "right_ankle_roll_link", "torso_link",
            "left_shoulder_roll_link", "left_elbow_link", "left_wrist_yaw_link",
            "right_shoulder_roll_link", "right_elbow_link", "right_wrist_yaw_link",
        ]

    @staticmethod
    def anchor_body() -> String:
        return "torso_link"

    @staticmethod
    def root_body() -> String:
        return "pelvis"

    @staticmethod
    def foot_bodies() -> List[String]:
        return ["left_ankle_roll_link", "right_ankle_roll_link"]

    @staticmethod
    def com_body() -> String:
        return "torso_link"

    @staticmethod
    def hand_bodies() -> List[String]:
        return ["left_wrist_yaw_link", "right_wrist_yaw_link"]

    @staticmethod
    def default_joint_pos(j: Int) -> Float64:
        return g1_default_pos(j)

    @staticmethod
    def soft_limit_factor() -> Float64:
        return 0.9       # mjlab's G1 `soft_joint_pos_limit_factor`


# ── the G1 as mjlab models it (the reproduction's body, `UnitreeG1Mjlab`) ────
struct G1MjlabSim(TrackingSim):
    """`UnitreeG1Mjlab` on the CPU. Its env action is mjlab's own (`q0 +
    scale·a`, unclipped), so the SuperMimic action a with bias b is handed
    over as `a − b/scale`: the target is `q0 + scale·a − b`."""
    var env: UnitreeG1Mjlab[DType.float64]

    def __init__(out self, var env: UnitreeG1Mjlab[DType.float64]):
        self.env = env^

    def __init__(out self, *, deinit move: Self):
        self.env = move.env^

    @staticmethod
    def create() raises -> Self:
        var e = UnitreeG1Mjlab[DType.float64]()
        _ = e.reset()
        return Self(e^)

    def set_state(mut self, qpos: List[Float64], qvel: List[Float64]):
        self.env.set_state(qpos, qvel)

    def control_step(mut self, a: List[Float64], bias: List[Float64]):
        var act = ContAction[G1M_N_DOF]()
        for j in range(G1M_N_DOF):
            act.data[j] = a[j] - bias[j] / g1m_action_scale(j)
        _ = self.env.step(act)

    def qpos(self, i: Int) -> Float64:
        return Float64(self.env.d.qpos.data[i])

    def qvel(self, i: Int) -> Float64:
        return Float64(self.env.d.qvel.data[i])

    def body_field(self, b: Int, k: Int) -> Float64:
        return Float64(self.env.mf.bodies.data[b * MODEL_BODY_SIZE + k])

    def set_body_field(mut self, b: Int, k: Int, v: Float64):
        self.env.mf.bodies.data[b * MODEL_BODY_SIZE + k] = v

    def joint_field(self, j: Int, k: Int) -> Float64:
        return Float64(self.env.mf.joints.data[j * MODEL_JOINT_SIZE + k])

    def geom_field(self, g: Int, k: Int) -> Float64:
        return Float64(self.env.mf.geoms.data[g * MODEL_GEOM_SIZE + k])

    def set_geom_field(mut self, g: Int, k: Int, v: Float64):
        self.env.mf.geoms.data[g * MODEL_GEOM_SIZE + k] = v

    def num_geoms(self) -> Int:
        return UnitreeG1Mjlab[DType.float64].NGEOM

    def init_renderer(mut self) raises -> Bool:
        return self.env.init_renderer()

    def render_frame(mut self) raises:
        self.env.render_frame()

    def renderer_delay(self, ms: Int):
        self.env.renderer_delay(ms)

    def check_renderer_quit(mut self) -> Bool:
        return self.env.check_renderer_quit()

    def renderer_paused(self) -> Bool:
        return self.env.renderer_paused()

    def start_recording(mut self, path: String, fps: Int) raises:
        self.env.start_recording(path, fps)

    def stop_recording(mut self) raises:
        self.env.stop_recording()

    def close_renderer(mut self) raises:
        self.env.close_renderer()


def _k_g1m_action(
    n_lanes: Int64, a: Pointer[Scalar[DT], MutAnyOrigin], bias: Pointer[Scalar[DT], MutAnyOrigin], bias_stride: Int64,
    k: Pointer[Scalar[DT], MutAnyOrigin], dst: Pointer[Scalar[DT], MutAnyOrigin],
):
    """mjlab's env action for the SuperMimic action a and bias b: `a − b·k`,
    k = 1/scale per joint."""
    var i = Int(global_idx.x)
    if i >= Int(n_lanes) * G1M_N_DOF:
        return
    var l = i // G1M_N_DOF
    var j = i % G1M_N_DOF
    dst[unsafe_offset=i] = a[unsafe_offset=i] - bias[unsafe_offset=l * Int(bias_stride) + j] * k[unsafe_offset=j]


comptime _G1MjlabBatchedEnv[M: ModelDefLike, N: Int] = Phyics3dBatchedEnv[
    M, UnitreeG1MjlabConfig, N, TERMINATE_ON_UNHEALTHY=False, LANE_DR=True, LANE_MASS=SM_LANE_MASS
]


def _drop_host[dt: DType](mut t: TensorImpl[dt]):
    """Free a device tensor's host copy and staging buffer."""
    t.data = List[Scalar[dt]]()
    t.hbuf = None
    t.hcap = 0


def drop_collision_host[M: ModelDefLike, N: Int](mut env: _G1MjlabBatchedEnv[M, N]):
    """Free the host copies of the collision scratch, 1.5 MB a world (6 GB at
    4,096), twice with the staging buffer. Only the environment's constructor
    uploads them; the kernels write before they read."""
    _drop_host(env.d.ccd_ws)
    _drop_host(env.d.coll_stage)


struct G1MjlabBatchedSimOf[M: ModelDefLike, N_: Int](TrackingBatchedSim):
    """N lanes (float32) of mjlab's G1 in model `M`, per-lane friction / CoM
    overrides, `G1MjlabSim`'s action law as a kernel. `M` is the G1's own
    model (`G1MjlabBatchedSim`) or the one that also holds the free box
    (`G1MjlabBoxBatchedSim`): the robot, its PD and its config are the same,
    and the box, when there is one, sits after the robot in every array."""
    comptime N = Self.N_
    comptime LANE_DR = True
    comptime LANE_MASS = SM_LANE_MASS
    comptime SIM_NQ = Self.M.NQ
    comptime SIM_NV = Self.M.NV
    comptime SIM_NBODY = Self.M.NBODY
    var env: _G1MjlabBatchedEnv[Self.M, Self.N_]
    var kgain: DeviceBuffer[DT]

    def __init__(out self, var env: _G1MjlabBatchedEnv[Self.M, Self.N_], var kgain: DeviceBuffer[DT]):
        self.env = env^
        self.kgain = kgain^

    def __init__(out self, *, deinit move: Self):
        self.env = move.env^
        self.kgain = move.kgain^

    @staticmethod
    def create(ctx: DeviceContext[]) raises -> Self:
        var env = _G1MjlabBatchedEnv[Self.M, Self.N_](ctx)
        drop_collision_host(env)
        env.reset_batch[Self.N_](Optional(ctx), 0)
        var k = ctx.enqueue_create_buffer[DT](G1M_N_DOF)
        var hk = ctx.enqueue_create_host_buffer[DT](G1M_N_DOF)
        ctx.synchronize()
        for j in range(G1M_N_DOF):
            hk[j] = Scalar[DT](1.0 / g1m_action_scale(j))
        ctx.enqueue_copy(k, hk)
        ctx.synchronize()
        return Self(env^, k^)

    def lane_dr_ptr(mut self) -> Pointer[Scalar[DT], MutAnyOrigin]:
        return self.env.lane_dr_ptr()

    def qpos_ptr(mut self) -> Pointer[Scalar[DT], MutAnyOrigin]:
        return mptr(self.env.d.qpos.dev.value().unsafe_ptr())

    def qvel_ptr(mut self) -> Pointer[Scalar[DT], MutAnyOrigin]:
        return mptr(self.env.d.qvel.dev.value().unsafe_ptr())

    def control_step(
        mut self, ctx: DeviceContext[], a: Pointer[Scalar[DT], MutAnyOrigin],
        bias: Pointer[Scalar[DT], MutAnyOrigin], bias_stride: Int, seed: UInt64,
    ) raises:
        comptime NA = Self.N_ * G1M_N_DOF
        ctx.enqueue_function[_k_g1m_action](
            Int64(Self.N_), a, bias, Int64(bias_stride), mptr(self.kgain.unsafe_ptr()), self.env.action_ptr(),
            grid_dim=ceildiv(NA, 128), block_dim=128,
        )
        self.env.step_batch[Self.N_](Optional(ctx), seed)

    def reset_lanes(mut self, ctx: DeviceContext[], mask: Pointer[Scalar[DT], MutAnyOrigin], seed: UInt64) raises:
        ctx.enqueue_function[_k_copy_mask](
            Int64(Self.N_), mask, mptr(self.env._done.unsafe_ptr()), grid_dim=ceildiv(Self.N_, 128), block_dim=128
        )
        self.env.selective_reset_batch[Self.N_](Optional(ctx), seed)

    def refresh(mut self, ctx: DeviceContext[]) raises:
        self.env._run_fields_fk(ctx)
        self.env._run_fields_vel(ctx)

    def body_field(self, b: Int, k: Int) -> Float64:
        return Float64(self.env.mf.bodies.data[b * MODEL_BODY_SIZE + k])

    def set_body_field_all(mut self, ctx: DeviceContext[], b: Int, k: Int, v: Float64) raises:
        self.env.mf.bodies.data[b * MODEL_BODY_SIZE + k] = Scalar[DT](v)
        self.env.mf.bodies.upload_resident(ctx)

    def set_geom_field_all(mut self, ctx: DeviceContext[], g: Int, k: Int, v: Float64) raises:
        self.env.mf.geoms.data[g * MODEL_GEOM_SIZE + k] = Scalar[DT](v)
        self.env.mf.geoms.upload_resident(ctx)

    def lane_mass_ptr(mut self) raises -> Pointer[Scalar[DT], MutAnyOrigin]:
        comptime if SM_LANE_MASS:
            return self.env.lane_mass_ptr()
        else:
            raise Error("G1MjlabBatchedSimOf.lane_mass_ptr: build with -D SM_LANE_MASS=1")

    def sync_lane_mass(mut self, ctx: DeviceContext[]) raises:
        comptime if SM_LANE_MASS:
            self.env.sync_lane_mass(ctx)
        else:
            raise Error("G1MjlabBatchedSimOf.sync_lane_mass: build with -D SM_LANE_MASS=1")


comptime G1MjlabBatchedSim[N: Int] = G1MjlabBatchedSimOf[UnitreeG1MjlabModel, N]
"""`UnitreeG1MjlabBatchedDR[N]`: mjlab's G1 alone."""

comptime G1MjlabBoxBatchedSim[N: Int] = G1MjlabBatchedSimOf[UnitreeG1MjlabBoxModel, N]
"""`UnitreeG1MjlabBoxBatchedDR[N]`: the same robot with the free box in the
last state slots (qpos `G1M_BOX_QPOS`.., qvel `G1M_BOX_QVEL`.., the last body).
`SIM_NQ` / `SIM_NV` / `SIM_NBODY` are the simulator's, wider than
`G1MjlabBoxRobot`'s, and the env strides its lanes by them."""


struct G1MjlabRobot(TrackingRobot):
    """The G1 as mjlab models it (`UnitreeG1Mjlab`): 29 DoF, 30 bodies, the
    reproduction's 14 tracked bodies, mjlab's knees-bent default pose. The
    joint order is `G1Robot`'s, so the same library rows drive it."""
    comptime NQ = 36
    comptime NV = 35
    comptime NDOF = G1M_N_DOF
    comptime NBODY = UnitreeG1Mjlab[DType.float64].NBODY - 1
    comptime NJOINT = UnitreeG1Mjlab[DType.float64].NJOINT
    comptime N_TRACKED = 14
    comptime SIM = G1MjlabSim
    comptime PROMPT_LEN: Float64 = 1.0
    comptime PROMPT_SPEED: Float64 = 1.0

    @staticmethod
    def mjcf_path() -> String:
        return "noeira/envs/robots/assets/unitree_g1_mjlab.xml"

    @staticmethod
    def tracked_bodies() -> List[String]:
        return G1Robot.tracked_bodies()

    @staticmethod
    def anchor_body() -> String:
        return "torso_link"

    @staticmethod
    def root_body() -> String:
        return "pelvis"

    @staticmethod
    def foot_bodies() -> List[String]:
        return ["left_ankle_roll_link", "right_ankle_roll_link"]

    @staticmethod
    def com_body() -> String:
        return "torso_link"

    @staticmethod
    def hand_bodies() -> List[String]:
        return ["left_wrist_yaw_link", "right_wrist_yaw_link"]

    @staticmethod
    def default_joint_pos(j: Int) -> Float64:
        return g1m_default_pos(j)

    @staticmethod
    def action_scale(j: Int) -> Float64:
        return g1m_action_scale(j)

    @staticmethod
    def joint_name(j: Int) -> String:
        return String(g1m_dof_name(j))

    @staticmethod
    def soft_limit_factor() -> Float64:
        return 0.9


# ── the same G1 with a free box to carry (`UnitreeG1MjlabBox`) ──────────────
comptime _G1MjlabBoxCpuEnv = Phyics3dEnv[
    UnitreeG1MjlabBoxModel, UnitreeG1MjlabConfig, DType.float64, False, XFRC=SM_XFRC, LANE_MASS=SM_LANE_MASS
]


struct G1MjlabBoxSim(TrackingSim):
    """`UnitreeG1MjlabBox` on the CPU: `G1MjlabSim`'s robot and action law, plus
    one free box in the simulator's last state slots. `set_state`, `qpos` and
    `qvel` address the ROBOT (the trait's contract: a state row is the
    robot's); the box has its own accessors below, and `set_state` leaves it
    where it is."""
    var env: _G1MjlabBoxCpuEnv

    def __init__(out self, var env: _G1MjlabBoxCpuEnv):
        self.env = env^

    def __init__(out self, *, deinit move: Self):
        self.env = move.env^

    @staticmethod
    def create() raises -> Self:
        var e = _G1MjlabBoxCpuEnv()
        _ = e.reset()
        return Self(e^)

    def set_state(mut self, qpos: List[Float64], qvel: List[Float64]):
        self.env.set_state(qpos, qvel)

    def control_step(mut self, a: List[Float64], bias: List[Float64]):
        var act = ContAction[G1M_N_DOF]()
        for j in range(G1M_N_DOF):
            act.data[j] = a[j] - bias[j] / g1m_action_scale(j)
        _ = self.env.step(act)

    def set_box(mut self, q: List[Float64], v: List[Float64]) raises:
        """The box's pose [pos 3, quat WXYZ] and velocity [linear 3 (world),
        angular 3 (its own frame)]; the robot's state is kept."""
        if len(q) != 7 or len(v) != 6:
            raise Error("G1MjlabBoxSim.set_box: a pose of 7 and a velocity of 6, got " + String(len(q)) + " and " + String(len(v)))
        var qpos = List[Float64]()
        var qvel = List[Float64]()
        for i in range(UnitreeG1MjlabBox[DType.float64].NQ):
            qpos.append(Float64(self.env.d.qpos.data[i]))
        for i in range(UnitreeG1MjlabBox[DType.float64].NV):
            qvel.append(Float64(self.env.d.qvel.data[i]))
        for k in range(7):
            qpos[G1M_BOX_QPOS + k] = q[k]
        for k in range(6):
            qvel[G1M_BOX_QVEL + k] = v[k]
        self.env.set_state(qpos, qvel)

    def box_qpos(self, k: Int) raises -> Float64:
        return Float64(self.env.d.qpos.data[G1M_BOX_QPOS + k])

    def box_qvel(self, k: Int) raises -> Float64:
        return Float64(self.env.d.qvel.data[G1M_BOX_QVEL + k])

    def set_box_load(mut self, kg: Float64) raises:
        comptime if SM_XFRC:
            # the box is the simulator's last body; the model's own gravity
            self.env.set_xfrc(
                _G1MjlabBoxCpuEnv.NBODY - 1, 0.0, 0.0, kg * Float64(self.env.mf.meta.data[MODEL_META_IDX_GRAVITY_Z]), 0.0, 0.0, 0.0
            )
        else:
            raise Error("G1MjlabBoxSim.set_box_load: build with -D SM_XFRC=1")

    def joint_torque(self, j: Int) raises -> Float64:
        return Float64(self.env.d.qfrc.data[G1M_ROOT_QVEL + j])

    def body_point(self, body: Int, lx: Float64, ly: Float64, lz: Float64) raises -> List[Float64]:
        if body < 0 or body >= _G1MjlabBoxCpuEnv.NBODY:
            raise Error("G1MjlabBoxSim.body_point: body " + String(body) + " of " + String(_G1MjlabBoxCpuEnv.NBODY))
        # `xquat` is stored (x, y, z, w), as the body records are
        var x = Float64(self.env.d.xquat.data[body * 4])
        var y = Float64(self.env.d.xquat.data[body * 4 + 1])
        var z = Float64(self.env.d.xquat.data[body * 4 + 2])
        var w = Float64(self.env.d.xquat.data[body * 4 + 3])
        # v' = v + 2 w (u x v) + 2 u x (u x v), u = (x, y, z)
        var cx = y * lz - z * ly
        var cy = z * lx - x * lz
        var cz = x * ly - y * lx
        var dx = y * cz - z * cy
        var dy = z * cx - x * cz
        var dz = x * cy - y * cx
        return [
            Float64(self.env.d.xpos.data[body * 3]) + lx + 2.0 * (w * cx + dx),
            Float64(self.env.d.xpos.data[body * 3 + 1]) + ly + 2.0 * (w * cy + dy),
            Float64(self.env.d.xpos.data[body * 3 + 2]) + lz + 2.0 * (w * cz + dz),
        ]

    def set_body_force_at(
        mut self, body: Int, lx: Float64, ly: Float64, lz: Float64, fx: Float64, fy: Float64, fz: Float64,
    ) raises:
        comptime if SM_XFRC:
            var p = self.body_point(body, lx, ly, lz)
            self.env.set_xfrc_at_point(body, fx, fy, fz, p[0], p[1], p[2])
        else:
            raise Error("G1MjlabBoxSim.set_body_force_at: build with -D SM_XFRC=1")

    def set_box_lane_mass(mut self, s: Float64) raises:
        comptime if SM_LANE_MASS:
            self.env.set_mass_scale(_G1MjlabBoxCpuEnv.NBODY - 1, s)
        else:
            raise Error("G1MjlabBoxSim.set_box_lane_mass: build with -D SM_LANE_MASS=1")

    def scale_box_mass(mut self, s: Float64, weights: Bool) raises:
        if not s > 0.0:
            raise Error("G1MjlabBoxSim.scale_box_mass: a scale above 0, got " + String(s))
        var o = (_G1MjlabBoxCpuEnv.NBODY - 1) * MODEL_BODY_SIZE      # the box is the last body
        self.env.mf.bodies.data[o + BODY_IDX_MASS] = self.env.mf.bodies.data[o + BODY_IDX_MASS] * s
        self.env.mf.bodies.data[o + BODY_IDX_INV_MASS] = self.env.mf.bodies.data[o + BODY_IDX_INV_MASS] / s
        for k in range(3):
            self.env.mf.bodies.data[o + BODY_IDX_IXX + k] = self.env.mf.bodies.data[o + BODY_IDX_IXX + k] * s
            self.env.mf.bodies.data[o + BODY_IDX_INV_IXX + k] = self.env.mf.bodies.data[o + BODY_IDX_INV_IXX + k] / s
        if weights:
            var b2 = (_G1MjlabBoxCpuEnv.NBODY - 1) * 2
            self.env.mf.body_invweight0.data[b2] = self.env.mf.body_invweight0.data[b2] / s
            self.env.mf.body_invweight0.data[b2 + 1] = self.env.mf.body_invweight0.data[b2 + 1] / s
            for k in range(6):
                self.env.mf.dof_invweight0.data[G1M_BOX_QVEL + k] = self.env.mf.dof_invweight0.data[G1M_BOX_QVEL + k] / s
                self.env.mf.dof_M0.data[G1M_BOX_QVEL + k] = self.env.mf.dof_M0.data[G1M_BOX_QVEL + k] * s
            # `stat.meaninertia`, the mean of the mass matrix's diagonal at qpos0 (the Newton's and the
            # noslip's convergence scale), summed as the model build sums it
            var nv = _G1MjlabBoxCpuEnv.NV
            var sum = 0.0
            for i in range(nv):
                sum += Float64(self.env.mf.dof_M0.data[i])
            self.env.mf.meta.data[MODEL_META_IDX_MEANINERTIA] = sum / Float64(nv)

    def qpos(self, i: Int) -> Float64:
        return Float64(self.env.d.qpos.data[i])

    def qvel(self, i: Int) -> Float64:
        return Float64(self.env.d.qvel.data[i])

    def body_field(self, b: Int, k: Int) -> Float64:
        return Float64(self.env.mf.bodies.data[b * MODEL_BODY_SIZE + k])

    def set_body_field(mut self, b: Int, k: Int, v: Float64):
        self.env.mf.bodies.data[b * MODEL_BODY_SIZE + k] = v

    def joint_field(self, j: Int, k: Int) -> Float64:
        return Float64(self.env.mf.joints.data[j * MODEL_JOINT_SIZE + k])

    def geom_field(self, g: Int, k: Int) -> Float64:
        return Float64(self.env.mf.geoms.data[g * MODEL_GEOM_SIZE + k])

    def set_geom_field(mut self, g: Int, k: Int, v: Float64):
        self.env.mf.geoms.data[g * MODEL_GEOM_SIZE + k] = v

    def num_geoms(self) -> Int:
        return UnitreeG1MjlabBox[DType.float64].NGEOM

    def init_renderer(mut self) raises -> Bool:
        return self.env.init_renderer()

    def render_frame(mut self) raises:
        self.env.render_frame()

    def renderer_delay(self, ms: Int):
        self.env.renderer_delay(ms)

    def check_renderer_quit(mut self) -> Bool:
        return self.env.check_renderer_quit()

    def renderer_paused(self) -> Bool:
        return self.env.renderer_paused()

    def start_recording(mut self, path: String, fps: Int) raises:
        self.env.start_recording(path, fps)

    def stop_recording(mut self) raises:
        self.env.stop_recording()

    def close_renderer(mut self) raises:
        self.env.close_renderer()


struct G1MjlabBoxRobot(TrackingRobot):
    """`G1MjlabRobot` in a simulator that also holds a free box
    (`UnitreeG1MjlabBox`). The ROBOT is the same in every respect the method
    reads: its dimensions, bodies and MJCF are `G1MjlabRobot`'s (the box is
    the simulator's last body, joint and geom, outside all of them), so a
    library, a set of tables or a checkpoint of `G1MjlabRobot` is this
    robot's. Its device lanes are `G1MjlabBoxBatchedSim`
    (`docs/OBJECT_INTERACTION_PLAN.md` O1.2)."""
    comptime NQ = 36
    comptime NV = 35
    comptime NDOF = G1M_N_DOF
    comptime NBODY = UnitreeG1Mjlab[DType.float64].NBODY - 1
    comptime NJOINT = UnitreeG1Mjlab[DType.float64].NJOINT
    comptime N_TRACKED = 14
    comptime SIM = G1MjlabBoxSim
    comptime PROMPT_LEN: Float64 = 1.0
    comptime PROMPT_SPEED: Float64 = 1.0

    @staticmethod
    def mjcf_path() -> String:
        return "noeira/envs/robots/assets/unitree_g1_mjlab.xml"

    @staticmethod
    def tracked_bodies() -> List[String]:
        return G1Robot.tracked_bodies()

    @staticmethod
    def anchor_body() -> String:
        return "torso_link"

    @staticmethod
    def root_body() -> String:
        return "pelvis"

    @staticmethod
    def foot_bodies() -> List[String]:
        return ["left_ankle_roll_link", "right_ankle_roll_link"]

    @staticmethod
    def com_body() -> String:
        return "torso_link"

    @staticmethod
    def hand_bodies() -> List[String]:
        return ["left_wrist_yaw_link", "right_wrist_yaw_link"]

    @staticmethod
    def default_joint_pos(j: Int) -> Float64:
        return g1m_default_pos(j)

    @staticmethod
    def action_scale(j: Int) -> Float64:
        return g1m_action_scale(j)

    @staticmethod
    def joint_name(j: Int) -> String:
        return String(g1m_dof_name(j))

    @staticmethod
    def soft_limit_factor() -> Float64:
        return 0.9


# ── Berkeley Humanoid Lite (`BerkeleyHumanoidLite`) ─────────────────────────
struct BhlSim(TrackingSim):
    """`BerkeleyHumanoidLite` on the CPU. Its env action is BHL's own (`q0 +
    0.25·a`, unclipped), so the SuperMimic action a with bias b is handed
    over as `a − b/0.25`: the target is `q0 + 0.25·a − b`."""
    var env: BerkeleyHumanoidLite[DType.float64]

    def __init__(out self, var env: BerkeleyHumanoidLite[DType.float64]):
        self.env = env^

    def __init__(out self, *, deinit move: Self):
        self.env = move.env^

    @staticmethod
    def create() raises -> Self:
        var e = BerkeleyHumanoidLite[DType.float64]()
        _ = e.reset()
        return Self(e^)

    def set_state(mut self, qpos: List[Float64], qvel: List[Float64]):
        self.env.set_state(qpos, qvel)

    def control_step(mut self, a: List[Float64], bias: List[Float64]):
        var act = ContAction[BHL_N_DOF]()
        for j in range(BHL_N_DOF):
            act.data[j] = a[j] - bias[j] / BHL_ACTION_SCALE
        _ = self.env.step(act)

    def qpos(self, i: Int) -> Float64:
        return Float64(self.env.d.qpos.data[i])

    def qvel(self, i: Int) -> Float64:
        return Float64(self.env.d.qvel.data[i])

    def body_field(self, b: Int, k: Int) -> Float64:
        return Float64(self.env.mf.bodies.data[b * MODEL_BODY_SIZE + k])

    def set_body_field(mut self, b: Int, k: Int, v: Float64):
        self.env.mf.bodies.data[b * MODEL_BODY_SIZE + k] = v

    def joint_field(self, j: Int, k: Int) -> Float64:
        return Float64(self.env.mf.joints.data[j * MODEL_JOINT_SIZE + k])

    def geom_field(self, g: Int, k: Int) -> Float64:
        return Float64(self.env.mf.geoms.data[g * MODEL_GEOM_SIZE + k])

    def set_geom_field(mut self, g: Int, k: Int, v: Float64):
        self.env.mf.geoms.data[g * MODEL_GEOM_SIZE + k] = v

    def num_geoms(self) -> Int:
        return BerkeleyHumanoidLite[DType.float64].NGEOM

    def init_renderer(mut self) raises -> Bool:
        return self.env.init_renderer()

    def render_frame(mut self) raises:
        self.env.render_frame()

    def renderer_delay(self, ms: Int):
        self.env.renderer_delay(ms)

    def check_renderer_quit(mut self) -> Bool:
        return self.env.check_renderer_quit()

    def renderer_paused(self) -> Bool:
        return self.env.renderer_paused()

    def start_recording(mut self, path: String, fps: Int) raises:
        self.env.start_recording(path, fps)

    def stop_recording(mut self) raises:
        self.env.stop_recording()

    def close_renderer(mut self) raises:
        self.env.close_renderer()


def _k_bhl_action(
    n_lanes: Int64, a: Pointer[Scalar[DT], MutAnyOrigin], bias: Pointer[Scalar[DT], MutAnyOrigin], bias_stride: Int64,
    k: Pointer[Scalar[DT], MutAnyOrigin], dst: Pointer[Scalar[DT], MutAnyOrigin],
):
    """BHL's env action for the SuperMimic action a and bias b: `a − b·k`,
    k = 1/scale per joint."""
    var i = Int(global_idx.x)
    if i >= Int(n_lanes) * BHL_N_DOF:
        return
    var l = i // BHL_N_DOF
    var j = i % BHL_N_DOF
    dst[unsafe_offset=i] = a[unsafe_offset=i] - bias[unsafe_offset=l * Int(bias_stride) + j] * k[unsafe_offset=j]


struct BhlBatchedSim[N_: Int](TrackingBatchedSim):
    """`BerkeleyHumanoidLiteBatchedDR[N]` (float32), per-lane friction / CoM
    overrides, `BhlSim`'s action law as a kernel."""
    comptime N = Self.N_
    comptime LANE_DR = True
    comptime SIM_NQ = BerkeleyHumanoidLiteBatchedDR[Self.N_].NQ
    comptime SIM_NV = BerkeleyHumanoidLiteBatchedDR[Self.N_].NV
    comptime SIM_NBODY = BerkeleyHumanoidLiteBatchedDR[Self.N_].NBODY
    var env: BerkeleyHumanoidLiteBatchedDR[Self.N_]
    var kgain: DeviceBuffer[DT]

    def __init__(out self, var env: BerkeleyHumanoidLiteBatchedDR[Self.N_], var kgain: DeviceBuffer[DT]):
        self.env = env^
        self.kgain = kgain^

    def __init__(out self, *, deinit move: Self):
        self.env = move.env^
        self.kgain = move.kgain^

    @staticmethod
    def create(ctx: DeviceContext[]) raises -> Self:
        var env = BerkeleyHumanoidLiteBatchedDR[Self.N_](ctx)
        env.reset_batch[Self.N_](Optional(ctx), 0)
        var k = ctx.enqueue_create_buffer[DT](BHL_N_DOF)
        var hk = ctx.enqueue_create_host_buffer[DT](BHL_N_DOF)
        ctx.synchronize()
        for j in range(BHL_N_DOF):
            hk[j] = Scalar[DT](1.0 / BHL_ACTION_SCALE)
        ctx.enqueue_copy(k, hk)
        ctx.synchronize()
        return Self(env^, k^)

    def lane_dr_ptr(mut self) -> Pointer[Scalar[DT], MutAnyOrigin]:
        return self.env.lane_dr_ptr()

    def qpos_ptr(mut self) -> Pointer[Scalar[DT], MutAnyOrigin]:
        return mptr(self.env.d.qpos.dev.value().unsafe_ptr())

    def qvel_ptr(mut self) -> Pointer[Scalar[DT], MutAnyOrigin]:
        return mptr(self.env.d.qvel.dev.value().unsafe_ptr())

    def control_step(
        mut self, ctx: DeviceContext[], a: Pointer[Scalar[DT], MutAnyOrigin],
        bias: Pointer[Scalar[DT], MutAnyOrigin], bias_stride: Int, seed: UInt64,
    ) raises:
        comptime NA = Self.N_ * BHL_N_DOF
        ctx.enqueue_function[_k_bhl_action](
            Int64(Self.N_), a, bias, Int64(bias_stride), mptr(self.kgain.unsafe_ptr()), self.env.action_ptr(),
            grid_dim=ceildiv(NA, 128), block_dim=128,
        )
        self.env.step_batch[Self.N_](Optional(ctx), seed)

    def reset_lanes(mut self, ctx: DeviceContext[], mask: Pointer[Scalar[DT], MutAnyOrigin], seed: UInt64) raises:
        ctx.enqueue_function[_k_copy_mask](
            Int64(Self.N_), mask, mptr(self.env._done.unsafe_ptr()), grid_dim=ceildiv(Self.N_, 128), block_dim=128
        )
        self.env.selective_reset_batch[Self.N_](Optional(ctx), seed)

    def refresh(mut self, ctx: DeviceContext[]) raises:
        self.env._run_fields_fk(ctx)
        self.env._run_fields_vel(ctx)

    def body_field(self, b: Int, k: Int) -> Float64:
        return Float64(self.env.mf.bodies.data[b * MODEL_BODY_SIZE + k])

    def set_body_field_all(mut self, ctx: DeviceContext[], b: Int, k: Int, v: Float64) raises:
        self.env.mf.bodies.data[b * MODEL_BODY_SIZE + k] = Scalar[DT](v)
        self.env.mf.bodies.upload_resident(ctx)

    def set_geom_field_all(mut self, ctx: DeviceContext[], g: Int, k: Int, v: Float64) raises:
        self.env.mf.geoms.data[g * MODEL_GEOM_SIZE + k] = Scalar[DT](v)
        self.env.mf.geoms.upload_resident(ctx)


struct BhlRobot(TrackingRobot):
    """Berkeley Humanoid Lite: 22 DoF (5 per arm, 6 per leg, no waist), 26
    bodies. 13 tracked bodies, the G1 set's counterparts: the base, and per
    side the thigh, the shank, the foot, the upper arm, the forearm and the
    hand. There is no torso apart from the base, so the base is root, anchor
    and the body whose CoM is randomised.

    ⚠ The root is the pelvis point, not BHL's floor-level `base` frame
    (`berkeley_humanoid_lite_xml`): a reference's root height is about 0.50 m
    when the robot stands, and a trajectory exported for BHL's own URDF has
    to be moved there (`BHL_ROOT_IN_CAD_BASE_*`) before it is imported."""
    comptime NQ = 29
    comptime NV = 28
    comptime NDOF = BHL_N_DOF
    comptime NBODY = BerkeleyHumanoidLite[DType.float64].NBODY - 1
    comptime NJOINT = BerkeleyHumanoidLite[DType.float64].NJOINT
    comptime N_TRACKED = 13
    comptime SIM = BhlSim
    # the root stands at 0.50 m (the G1's at 0.78); the retargeted clips walk
    # at about half the G1's speeds (2,000 SEED clips: 99 % of them under 1.05 m/s)
    comptime PROMPT_LEN: Float64 = 0.64
    comptime PROMPT_SPEED: Float64 = 0.5
    comptime PD_DECLARED: Bool = True       # `berkeley_humanoid_lite_config.bhl_pd_torque`

    @staticmethod
    def mjcf_path() -> String:
        return String(BHL_XML_PATH)        # the env's own file (`-D BHL_VARIANT=1`: its variant)

    @staticmethod
    def tracked_bodies() -> List[String]:
        return [
            "base", "leg_left_hip_pitch", "leg_left_knee_pitch", "leg_left_ankle_roll",
            "leg_right_hip_pitch", "leg_right_knee_pitch", "leg_right_ankle_roll",
            "arm_left_shoulder_yaw", "arm_left_elbow_pitch", "arm_left_hand_link",
            "arm_right_shoulder_yaw", "arm_right_elbow_pitch", "arm_right_hand_link",
        ]

    @staticmethod
    def anchor_body() -> String:
        return "base"

    @staticmethod
    def root_body() -> String:
        return "base"

    @staticmethod
    def foot_bodies() -> List[String]:
        return ["leg_left_ankle_roll", "leg_right_ankle_roll"]

    @staticmethod
    def com_body() -> String:
        return "base"

    @staticmethod
    def hand_bodies() -> List[String]:
        return ["arm_left_hand_link", "arm_right_hand_link"]

    @staticmethod
    def default_joint_pos(j: Int) -> Float64:
        return bhl_default_pos(j)

    @staticmethod
    def action_scale(j: Int) -> Float64:
        return BHL_ACTION_SCALE

    @staticmethod
    def pd_kp(j: Int) -> Float64:
        return bhl_kp(j)

    @staticmethod
    def pd_kd(j: Int) -> Float64:
        return bhl_kd(j)

    @staticmethod
    def pd_effort(j: Int) -> Float64:
        return bhl_effort_limit(j)         # BHL's, scaled by `-D BHL_EFFORT_PCT`

    @staticmethod
    def soft_limit_factor() -> Float64:
        return BHL_SOFT_LIMIT_FACTOR       # BHL's `soft_joint_pos_limit_factor`
