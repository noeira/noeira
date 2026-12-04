"""The SO-101 and a towel on the desk, as a continuous-action environment.

The scene is any MJCF with the arm's six position actuators (five arm
joints, then the jaw, first in `qpos`) and one 2D flex (`<flexcomp
dim="2">`) lying flat: D0's scene (`tests/physics3d/d0_fold_ref.py`'s
`scene_xml`) is the one it was built and gated on. It steps on the CPU
cloth path that D0 holds against MuJoCo 4.0.1 (`EulerIntegrator` with
`DISCRETE=True`, Newton, elliptic cones, `FlexWorld`).

One `step` is one policy step: the action is held for `frame_skip` physics
steps (action decimation). A batched env that steps its environments in
parallel (`BatchedCpuParallelEnv`) then synchronises once per policy step,
not once per physics step; D4 Step 25 measured that barrier at 10 to 25 %
of the throughput when it comes every physics step.

- Action: six values in [-1, 1], one per actuator, mapped linearly onto
  the actuator's `ctrlrange` (a joint target; -1 is the range's low end).
  Values outside [-1, 1] are clamped.
- Observation (24): the six actuated joints' `qpos` and `qvel`, then the
  towel's four corners in the world (x, y, z each). The corners are the
  vertices of least and greatest x and y at rest, which for D0's towel,
  laid on the diagonal, are its four corners.
- Reward: minus D0's two fold metrics (`d0_fold_ref.metrics`), in metres:
  the fold line is x = the towel's centre at rest; the vertices beyond it
  should stay where they were (the mean of their xy displacement), the
  vertices before it should land on their mirror image across it (the mean
  of their xy distance to it). 0 is a perfect fold; the towel at rest
  scores minus the mean distance of the near half to its mirror.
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

comptime _DT = DType.float64
comptime _S = Scalar[_DT]
comptime TowelIntegrator = EulerIntegrator[
    _DT, DynDims, ConeType.ELLIPTIC, 1, "newton", MAX_CONDIM=3, NOSLIP_ITER=0,
    CRBA_TREEWALK=True, FLEX=FlexWorld[_DT], DISCRETE=True,
]

comptime TOWEL_ACT_DIM = 6
comptime TOWEL_OBS_DIM = 2 * TOWEL_ACT_DIM + 12


struct So101TowelEnv(BoxContinuousActionEnv, Movable):
    """See the module's docstring."""

    comptime dtype = _DT
    comptime StateType = ObsState[TOWEL_OBS_DIM]
    comptime ActionType = ContAction[TOWEL_ACT_DIM]
    comptime OBS_DIM = TOWEL_OBS_DIM
    comptime ACT_DIM = TOWEL_ACT_DIM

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
    # the towel at rest: its vertices, its corners, its fold line
    var v0: List[_S]
    var corners: List[Int]
    var fold_x: Float64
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
        if frame_skip < 1 or max_steps < 1:
            raise Error("So101TowelEnv: frame_skip and max_steps must be at least 1")
        if len(arm_q0) != TOWEL_ACT_DIM:
            raise Error("So101TowelEnv: arm_q0 needs one value per actuated joint")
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
        if self.dims.get_nact() != TOWEL_ACT_DIM:
            raise Error("So101TowelEnv: the scene must have six actuators")
        if len(self.integ.flex.shells) != 1:
            raise Error("So101TowelEnv: the scene must have one 2D flex")
        self.arm_q0 = arm_q0.copy()
        self.ctrl_lo = List[Float64]()
        self.ctrl_hi = List[Float64]()
        for i in range(TOWEL_ACT_DIM):
            var o = i * MODEL_ACTUATOR_SIZE
            if Float64(self.sf.actuators.data[o + ACT_IDX_CTRL_LIMITED]) == 0.0:
                raise Error("So101TowelEnv: actuator " + String(i) + " has no ctrlrange")
            self.ctrl_lo.append(Float64(self.sf.actuators.data[o + ACT_IDX_CTRL_MIN]))
            self.ctrl_hi.append(Float64(self.sf.actuators.data[o + ACT_IDX_CTRL_MAX]))
        self.ctrl = List[Float64](length=TOWEL_ACT_DIM, fill=0.0)
        self.act = List[_S](length=TOWEL_ACT_DIM, fill=_S(0))
        self.frame_skip = frame_skip
        self.max_steps = max_steps
        self.steps = 0
        self._failed = False
        self._x = List[_S]()
        self._v = List[_S]()
        self.v0 = List[_S]()
        self.corners = List[Int]()
        self.fold_x = 0.0
        self._reset_state()
        # the towel at rest, read from the reset state
        self.integ.flex.shells[0].state(self.d, self._x, self._v)
        self.v0 = self._x.copy()
        var n = len(self.v0) // 3
        var ix0 = 0
        var ix1 = 0
        var iy0 = 0
        var iy1 = 0
        for i in range(n):
            if self.v0[3 * i] < self.v0[3 * ix0]:
                ix0 = i
            if self.v0[3 * i] > self.v0[3 * ix1]:
                ix1 = i
            if self.v0[3 * i + 1] < self.v0[3 * iy0 + 1]:
                iy0 = i
            if self.v0[3 * i + 1] > self.v0[3 * iy1 + 1]:
                iy1 = i
        self.corners = [ix0, ix1, iy0, iy1]
        self.fold_x = 0.5 * (Float64(self.v0[3 * ix0]) + Float64(self.v0[3 * ix1]))

    def _reset_state(mut self):
        """A fresh `Data` at the episode's first pose."""
        try:
            self.d = Data[_DT, DynDims, 1](self.dims)
        except e:
            # the `Env` trait's reset cannot raise; the same build succeeded
            # in `__init__`, so this is an allocation failure
            abort(String("So101TowelEnv: a fresh Data could not be built: ", e))
        for i in range(self.nq):
            self.d.qpos.data[i] = self.sf.qpos0.data[i]
        for i in range(TOWEL_ACT_DIM):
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
        for i in range(TOWEL_ACT_DIM):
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
        return (self.fold_reward(), done)

    def fold_reward(mut self) -> Float64:
        """Minus D0's stay and miss metrics (the module's docstring)."""
        self.integ.flex.shells[0].state(self.d, self._x, self._v)
        var n = len(self.v0) // 3
        var stay = 0.0
        var nstay = 0
        var miss = 0.0
        var nmiss = 0
        for i in range(n):
            var x0 = Float64(self.v0[3 * i])
            var y0 = Float64(self.v0[3 * i + 1])
            var x1 = Float64(self._x[3 * i])
            var y1 = Float64(self._x[3 * i + 1])
            if x0 > self.fold_x + 1e-6:
                stay += ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
                nstay += 1
            elif x0 < self.fold_x - 1e-6:
                var xm = 2.0 * self.fold_x - x0
                miss += ((x1 - xm) ** 2 + (y1 - y0) ** 2) ** 0.5
                nmiss += 1
        return -(stay / Float64(max(nstay, 1)) + miss / Float64(max(nmiss, 1)))

    # ── Env ──────────────────────────────────────────────────────────────

    def step(
        mut self, action: Self.ActionType, verbose: Bool = False
    ) -> Tuple[Self.StateType, Scalar[Self.dtype], Bool]:
        var a = List[Float64]()
        for i in range(TOWEL_ACT_DIM):
            a.append(action.data[i])
        self.set_action(a)
        var rd = self._advance()
        return (self.get_state(), Scalar[Self.dtype](rd[0]), rd[1])

    def reset(mut self) -> Self.StateType:
        self._reset_state()
        return self.get_state()

    def get_state(mut self) -> Self.StateType:
        var s = ObsState[TOWEL_OBS_DIM]()
        var o = self.get_obs_list()
        for i in range(TOWEL_OBS_DIM):
            s.data[i] = Float64(o[i])
        return s^

    def close(mut self):
        pass

    def was_terminated(self) -> Bool:
        return False

    # ── ContinuousStateEnv ───────────────────────────────────────────────

    def get_obs_list(self) -> List[Scalar[Self.dtype]]:
        var o = List[Scalar[Self.dtype]](capacity=TOWEL_OBS_DIM)
        for i in range(TOWEL_ACT_DIM):
            o.append(self.d.qpos.data[i])
        for i in range(TOWEL_ACT_DIM):
            o.append(self.d.qvel.data[i])
        ref sh = self.integ.flex.shells[0]
        for c in range(4):
            var i = self.corners[c]
            for r in range(3):
                if sh.qadr[i] < 0:
                    o.append(sh.vert0[3 * i + r])
                else:
                    o.append(sh.vert0[3 * i + r] + self.d.qpos.data[sh.qadr[i] + r])
        return o^

    def reset_obs_list(mut self) -> List[Scalar[Self.dtype]]:
        self._reset_state()
        return self.get_obs_list()

    def obs_dim(self) -> Int:
        return TOWEL_OBS_DIM

    # ── ContinuousActionEnv ──────────────────────────────────────────────

    def action_dim(self) -> Int:
        return TOWEL_ACT_DIM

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
        var a = List[Scalar[DTYPE]](length=TOWEL_ACT_DIM, fill=action)
        return self.step_continuous_vec[DTYPE](a)

    def step_continuous_vec[
        DTYPE: DType
    ](mut self, action: List[Scalar[DTYPE]], verbose: Bool = False) -> Tuple[
        List[Scalar[DTYPE]], Scalar[DTYPE], Bool
    ]:
        var a = List[Float64]()
        for i in range(TOWEL_ACT_DIM):
            a.append(Float64(action[i]))
        self.set_action(a)
        var rd = self._advance()
        var o = self.get_obs_list()
        var out = List[Scalar[DTYPE]](capacity=TOWEL_OBS_DIM)
        for i in range(TOWEL_OBS_DIM):
            out.append(Scalar[DTYPE](o[i]))
        return (out^, Scalar[DTYPE](rd[0]), rd[1])
