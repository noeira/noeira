"""A robot and a towel on the desk, as a continuous-action environment:
`TowelEnv[NU]`, NU the robot's servos; `So101TowelEnv` is the SO-101's
(`TowelEnv[6]`), the one it was built and gated on. Another robot (G6d: the
Panda of `tests/physics3d/panda_fold_ref.py`, `TowelEnv[9]`) is any scene
whose NU position servos each drive one joint, the joints first in `qpos`.

The SO-101's scene is any MJCF with the arm's six position actuators (five arm
joints, then the jaw, first in `qpos`) and one 2D flex (`<flexcomp
dim="2">`) lying flat: D0's scene (`tests/physics3d/d0_fold_ref.py`'s
`scene_xml`) is the one it was built and gated on. Further 2D flexes (G6e3:
`scene_xml(second=)`, a towel on the towel) are stepped with it; the task
observes and rewards the first only. It steps on the CPU
cloth path that D0 holds against MuJoCo 4.0.1 (`EulerIntegrator` with
`DISCRETE=True`, Newton, elliptic cones, `FlexWorld`).

One `step` is one policy step: the action is held for `frame_skip` physics
steps (action decimation). A batched env that steps its environments in
parallel (`BatchedCpuParallelEnv`) then synchronises once per policy step,
not once per physics step; D4 Step 25 measured that barrier at 10 to 25 %
of the throughput when it comes every physics step.

- Action: NU values in [-1, 1], one per actuator, mapped linearly onto
  the actuator's `ctrlrange` (a joint target; -1 is the range's low end).
  Values outside [-1, 1] are clamped.
- Observation (2 NU + 3 NKP): the NU actuated joints' `qpos` and `qvel`
  (the first NU coordinates), then the task's NKP keypoints in the world
  (x, y, z each). The task is `TASK` (`towel_tasks.mojo`, G6e), D0's fold
  (`FoldTask`) by default: its keypoints are the towel's four corners
  (the vertices of least and greatest x and y at rest, which for D0's
  towel, laid on the diagonal, are its four corners), 24 values for the
  SO-101.
- Reward: the task's (`task_reward`). The fold's is minus D0's two fold
  metrics (`d0_fold_ref.metrics`), in metres: the fold line is x = the
  towel's centre at rest; the vertices beyond it should stay where they
  were (the mean of their xy displacement), the vertices before it should
  land on their mirror image across it (the mean of their xy distance to
  it). 0 is a perfect fold; the towel at rest scores minus the mean
  distance of the near half to its mirror.
- Episode: `max_steps` policy steps, then `done` (truncation:
  `was_terminated` stays False). A physics step that raises ends the
  episode too (`done`, and `failed()` says so), as the `Env` trait's
  methods cannot raise.

`reset` builds a fresh `Data` (so no warm start, activation or contact
state survives an episode) and puts the arm at `arm_q0`, every other
coordinate at the model's `qpos0`, every velocity at 0.

⚠ THREADS. An instance owns everything it steps (its model, data,
integrator and flex world), and the engine's only process-wide state, the
scratch pool, is one per thread (`physics3d/fields/scratch_pool.mojo`), so
separate instances may step on separate threads. One instance must not.
"""

from std.os import abort

from noeira.core.env_traits import BoxContinuousActionEnv
from noeira.core.obs_state import ObsState
from noeira.core.cont_action import ContAction
from noeira.physics3d.fields import Model, Data, DynDims
from noeira.physics3d.fields.spec_fields import SpecFields
from noeira.physics3d.types import ConeType
from noeira.physics3d.parser.full_parser import parse_xml_full
from noeira.physics3d.parser.expander import expand_mjcf, flexcomps_of_mjcf
from noeira.physics3d.parser.runtime_load import (
    dims_from_flat,
    build_model_runtime,
    spec_fields_runtime,
)
from noeira.physics3d.integrator.euler import EulerIntegrator
from noeira.physics3d.dynamics.actuation import apply_actions_fields
from noeira.physics3d.gpu.constants import (
    MODEL_ACTUATOR_SIZE,
    ACT_IDX_CTRL_MIN,
    ACT_IDX_CTRL_MAX,
    ACT_IDX_CTRL_LIMITED,
)
from noeira.physics3d.flex import FlexWorld, add_flexes
from .towel_tasks import TowelTask, FoldTask, KP_MAX, RED_MAX, KPA, TPA, REDA, V3

comptime _DT = DType.float64
comptime _S = Scalar[_DT]
comptime TowelIntegrator = EulerIntegrator[
    _DT, DynDims, ConeType.ELLIPTIC, 1, "newton", MAX_CONDIM=3, NOSLIP_ITER=0,
    CRBA_TREEWALK=True, FLEX=FlexWorld[_DT], DISCRETE=True,
]

comptime TOWEL_ACT_DIM = 6  # the SO-101's (`So101TowelEnv`)
comptime TOWEL_OBS_DIM = 2 * TOWEL_ACT_DIM + 12  # with the fold's four corners

comptime So101TowelEnv = TowelEnv[TOWEL_ACT_DIM]


struct TowelEnv[NU: Int, TASK: TowelTask = FoldTask](BoxContinuousActionEnv, Movable):
    """See the module's docstring. NU: the robot's servos; TASK: what it
    observes of the towel and what it rewards."""

    comptime dtype = _DT
    comptime StateType = ObsState[2 * Self.NU + 3 * Self.TASK.NKP]
    comptime ActionType = ContAction[Self.NU]
    comptime OBS_DIM = 2 * Self.NU + 3 * Self.TASK.NKP
    comptime ACT_DIM = Self.NU

    var dims: DynDims
    var m: Model[_DT, DynDims]
    var d: Data[_DT, DynDims, 1]
    var integ: TowelIntegrator
    var sf: SpecFields[_DT, DynDims]
    var act: List[_S]
    var h: Float64
    var nq: Int
    var nv: Int
    var arm_q0: List[Float64]
    var ctrl_lo: List[Float64]
    var ctrl_hi: List[Float64]
    var ctrl: List[Float64]
    var frame_skip: Int
    var max_steps: Int
    var steps: Int
    var _failed: Bool
    # the towel at rest: its vertices, the task's keypoints and parameters
    var v0: List[_S]
    var kp: List[Int]
    var kp0: KPA
    var tp: TPA
    # the vertices' positions and velocities, rewritten by every read
    var _x: List[_S]
    var _v: List[_S]

    def __init__(
        out self,
        scene: String,
        arm_q0: List[Float64],
        frame_skip: Int,
        max_steps: Int,
        asset_dir: String = String("."),
    ) raises:
        comptime assert Self.TASK.NKP <= KP_MAX and Self.TASK.NRED <= RED_MAX, "a task's sizes"
        if frame_skip < 1 or max_steps < 1:
            raise Error("TowelEnv: frame_skip and max_steps must be at least 1")
        if len(arm_q0) != Self.NU:
            raise Error("TowelEnv: arm_q0 needs one value per actuated joint")
        var flat = expand_mjcf(scene, asset_dir)
        var fmd = parse_xml_full(flat, asset_dir)
        var dims = dims_from_flat(fmd, max_contacts=2048, nmesh_verts=20000)
        self.m = Model[_DT, DynDims](dims)
        build_model_runtime[_DT](fmd, dims, self.m)
        self.sf = spec_fields_runtime[_DT](fmd, dims, self.m)
        self.d = Data[_DT, DynDims, 1](dims)
        self.integ = TowelIntegrator(dims)
        var specs = flexcomps_of_mjcf(scene, asset_dir)
        add_flexes[_DT, DynDims](self.integ.flex, specs, fmd, self.m, dims)
        self.dims = dims^
        self.h = fmd.timestep
        self.nq = self.dims.get_nq()
        self.nv = self.dims.get_nv()
        if self.dims.get_nact() != Self.NU:
            raise Error(String("TowelEnv: the scene must have ", Self.NU, " actuators"))
        if len(self.integ.flex.shells) < 1:
            raise Error("TowelEnv: the scene must have a 2D flex (the task reads the first)")
        self.arm_q0 = arm_q0.copy()
        self.ctrl_lo = List[Float64]()
        self.ctrl_hi = List[Float64]()
        for i in range(Self.NU):
            var o = i * MODEL_ACTUATOR_SIZE
            if Float64(self.sf.actuators.data[o + ACT_IDX_CTRL_LIMITED]) == 0.0:
                raise Error("TowelEnv: actuator " + String(i) + " has no ctrlrange")
            self.ctrl_lo.append(Float64(self.sf.actuators.data[o + ACT_IDX_CTRL_MIN]))
            self.ctrl_hi.append(Float64(self.sf.actuators.data[o + ACT_IDX_CTRL_MAX]))
        self.ctrl = List[Float64](length=Self.NU, fill=0.0)
        self.act = List[_S](length=Self.NU, fill=_S(0))
        self.frame_skip = frame_skip
        self.max_steps = max_steps
        self.steps = 0
        self._failed = False
        self._x = List[_S]()
        self._v = List[_S]()
        self.v0 = List[_S]()
        self.kp = List[Int]()
        self.kp0 = KPA(fill=0.0)
        self.tp = TPA(fill=0.0)
        self._reset_state()
        # the towel at rest, read from the reset state; the task's keypoints
        # and parameters from it
        self.integ.flex.shells[0].state(self.d, self._x, self._v)
        self.v0 = self._x.copy()
        var v0f = List[Float64](capacity=len(self.v0))
        for i in range(len(self.v0)):
            v0f.append(Float64(self.v0[i]))
        self.kp = Self.TASK.keypoints(v0f)
        if len(self.kp) != Self.TASK.NKP:
            raise Error("TowelEnv: the task's keypoints are not NKP")
        for c in range(Self.TASK.NKP):
            if self.kp[c] < 0 or 3 * self.kp[c] >= len(self.v0):
                raise Error("TowelEnv: a keypoint is not a vertex")
            for r in range(3):
                self.kp0[3 * c + r] = Float64(self.v0[3 * self.kp[c] + r])
        self.tp = Self.TASK.params(self.kp0)

    def _reset_state(mut self):
        """A fresh `Data` at the episode's first pose."""
        try:
            self.d = Data[_DT, DynDims, 1](self.dims)
        except e:
            # the `Env` trait's reset cannot raise; the same build succeeded
            # in `__init__`, so this is an allocation failure
            abort(String("TowelEnv: a fresh Data could not be built: ", e))
        for i in range(self.nq):
            self.d.qpos.data[i] = self.sf.qpos0.data[i]
        for i in range(Self.NU):
            self.d.qpos.data[i] = _S(self.arm_q0[i])
        for i in range(self.nv):
            self.d.qvel.data[i] = _S(0)
        for i in range(len(self.act)):
            self.act[i] = _S(0)
        self.steps = 0
        self._failed = False

    def _physics_step(mut self) raises:
        """One physics step at the held `ctrl`, as D0 steps."""
        for i in range(self.nv):
            self.d.qfrc.data[i] = _S(0)
        apply_actions_fields[_DT](self.sf, self.d, self.ctrl, self.act, self.h)
        self.integ.flex.apply_passive[DynDims, 1](self.d)
        self.integ.step["cpu"](self.d, self.m)

    def failed(self) -> Bool:
        """True iff a physics step of this episode raised."""
        return self._failed

    def set_action(mut self, action: List[Float64]):
        """The joint targets of `action` (normalised, clamped to [-1, 1])."""
        for i in range(Self.NU):
            var a = min(1.0, max(-1.0, action[i]))
            self.ctrl[i] = self.ctrl_lo[i] + 0.5 * (a + 1.0) * (self.ctrl_hi[i] - self.ctrl_lo[i])

    def _advance(mut self) -> Tuple[Float64, Bool]:
        """`frame_skip` physics steps at the held targets; the reward and
        `done` after them."""
        if not self._failed:
            try:
                for _ in range(self.frame_skip):
                    self._physics_step()
            except:
                self._failed = True
        self.steps += 1
        var done = self._failed or self.steps >= self.max_steps
        return (self.task_reward(), done)

    def _keypoint(self, c: Int, r: Int) -> _S:
        """Keypoint c's coordinate r in the world now (a pinned vertex at
        its rest place)."""
        ref sh = self.integ.flex.shells[0]
        var i = self.kp[c]
        if sh.qadr[i] < 0:
            return sh.vert0[3 * i + r]
        return sh.vert0[3 * i + r] + self.d.qpos.data[sh.qadr[i] + r]

    def task_reward(mut self) -> Float64:
        """The task's reward: its terms summed over the vertices, then its
        `reward` (`towel_tasks.mojo`)."""
        self.integ.flex.shells[0].state(self.d, self._x, self._v)
        var n = len(self.v0) // 3
        var s = REDA(fill=0.0)
        for i in range(n):
            var x0 = V3(fill=0.0)
            var x1 = V3(fill=0.0)
            for r in range(3):
                x0[r] = Float64(self.v0[3 * i + r])
                x1[r] = Float64(self._x[3 * i + r])
            var t = Self.TASK.terms(x0, x1, self.tp)
            comptime for k in range(Self.TASK.NRED):
                s[k] += t[k]
        var kp = KPA(fill=0.0)
        for c in range(Self.TASK.NKP):
            for r in range(3):
                kp[3 * c + r] = Float64(self._keypoint(c, r))
        return Self.TASK.reward(s, kp, self.kp0, self.tp)

    # ── Env ──────────────────────────────────────────────────────────────

    def step(
        mut self, action: Self.ActionType, verbose: Bool = False
    ) -> Tuple[Self.StateType, Scalar[Self.dtype], Bool]:
        var a = List[Float64]()
        for i in range(Self.NU):
            a.append(action.data[i])
        self.set_action(a)
        var rd = self._advance()
        return (self.get_state(), Scalar[Self.dtype](rd[0]), rd[1])

    def reset(mut self) -> Self.StateType:
        self._reset_state()
        return self.get_state()

    def get_state(mut self) -> Self.StateType:
        var s = ObsState[Self.OBS_DIM]()
        var o = self.get_obs_list()
        for i in range(Self.OBS_DIM):
            s.data[i] = Float64(o[i])
        return s^

    def close(mut self):
        pass

    def was_terminated(self) -> Bool:
        return False

    # ── ContinuousStateEnv ───────────────────────────────────────────────

    def get_obs_list(self) -> List[Scalar[Self.dtype]]:
        var o = List[Scalar[Self.dtype]](capacity=Self.OBS_DIM)
        for i in range(Self.NU):
            o.append(self.d.qpos.data[i])
        for i in range(Self.NU):
            o.append(self.d.qvel.data[i])
        for c in range(Self.TASK.NKP):
            for r in range(3):
                o.append(self._keypoint(c, r))
        return o^

    def reset_obs_list(mut self) -> List[Scalar[Self.dtype]]:
        self._reset_state()
        return self.get_obs_list()

    def obs_dim(self) -> Int:
        return Self.OBS_DIM

    # ── ContinuousActionEnv ──────────────────────────────────────────────

    def action_dim(self) -> Int:
        return Self.NU

    def action_low(self) -> Scalar[Self.dtype]:
        return Scalar[Self.dtype](-1.0)

    def action_high(self) -> Scalar[Self.dtype]:
        return Scalar[Self.dtype](1.0)

    # ── BoxContinuousActionEnv ───────────────────────────────────────────

    def step_continuous[
        DTYPE: DType
    ](mut self, action: Scalar[DTYPE]) -> Tuple[
        List[Scalar[DTYPE]], Scalar[DTYPE], Bool
    ]:
        """Every actuator at the same normalised value."""
        var a = List[Scalar[DTYPE]](length=Self.NU, fill=action)
        return self.step_continuous_vec[DTYPE](a)

    def step_continuous_vec[
        DTYPE: DType
    ](mut self, action: List[Scalar[DTYPE]], verbose: Bool = False) -> Tuple[
        List[Scalar[DTYPE]], Scalar[DTYPE], Bool
    ]:
        var a = List[Float64]()
        for i in range(Self.NU):
            a.append(Float64(action[i]))
        self.set_action(a)
        var rd = self._advance()
        var o = self.get_obs_list()
        var out = List[Scalar[DTYPE]](capacity=Self.OBS_DIM)
        for i in range(Self.OBS_DIM):
            out.append(Scalar[DTYPE](o[i]))
        return (out^, Scalar[DTYPE](rd[0]), rd[1])
