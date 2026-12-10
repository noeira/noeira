"""The prop pool: the `so101_icil` scene's env, its props, its scenes and the
executor that steps it. Step P1c of `noeira/experimental/icil/README.md`.

    var env = PoolEnv(ctx)
    var prig = make_pool_rig(env, arm_lo, arm_hi)
    var props = pool_props()
    var q0 = sample_scene(rng, [BRICK, BOWL, TALL])    # a full qpos
    prig.reset_to(env, q0, [BRICK, BOWL, TALL])        # the rest held parked
    prig.step(env)

The scene is the tower rig (`tasks/families/so101_icil.family`) with seven
free props and a third camera. An episode shows two or three of them; the
others are HELD AT THEIR PARK POSE every control step, because a parked free
body falls and over a ten-second rollout it would land on the floor and fill
the contact budget.

⚠ THE PROP TABLE RESTATES THE ASSETS. `pool_props` carries each prop's box
sizes, which the family's `slot_geom=` lines and the assets under
`tasks/assets/props/` also carry. Change one and change the others;
`examples/so101/icil_pairs_check.mojo` refuses to start when a prop does not
come to rest at the height this table says.

⚠ TWO ENVS, ONE ARM. The arm's FK and IK are the scripted expert's
(`tasks/so101_tower_expert_plan.mojo`), which are written against the TOWER
env. The arm, its pose on the stand and its joint order are the same in both
scenes, so the generator solves kinematics on a tower env and steps physics
on this one. `tower_kin.Rig` is the first, `PoolRig` the second.
"""

from std.math import sqrt, cos, sin, pi

from noeira.core.cont_action import ContAction
from noeira.deep_agents.demos.ctrl_range import CtrlRange
from noeira.envs.phyics3d_env import Phyics3dEnv
from noeira.experimental.icil.tower_kin import quat_to_mat
from noeira.physics3d.gpu.constants import MODEL_CURRICULUM_SIZE
from noeira.physics3d.parser.runtime_load import parse_model_runtime
from noeira.tasks.eval import region_sites, region_rects, region_half_heights
from noeira.tasks.family import scene_path
from noeira.tasks.family_config import So101FamilyConfig
from noeira.tasks.gpu_eval import region_table_words
from noeira.tasks.placement.so101_icil import So101IcilPlacement
from noeira.tasks.posed_reset import task_meta_words
from noeira.tasks.so101_icil_xml import So101IcilModel, SO101_ICIL_NMESH_VERTS
from noeira.tasks.so101_tower_expert_plan import ACT, N_ARM, TIP_REACH
from noeira.tasks.spec import load_family

comptime POOL_FAMILY = "so101_icil"
comptime POOL_FAMILY_PATH = "noeira/tasks/families/so101_icil.family"
comptime POOL_TASK = "so101_icil_pool"
comptime P = So101IcilPlacement

comptime PoolCfg = So101FamilyConfig[
    So101IcilPlacement, 1200, 16, SO101_ICIL_NMESH_VERTS, 0.0226, 0.5, 0.25
]
"""The tower's teleop config over this family's table: the same hooks, the
same 1200-step horizon, the same 16 substeps of 2 ms."""
comptime PoolEnv = Phyics3dEnv[So101IcilModel, PoolCfg, DType.float64, False]
comptime PE = PoolEnv
comptime PNQ = So101IcilModel.NQ
comptime PNV = So101IcilModel.NV
comptime GS = PoolCfg.GRIPPER_SITE
comptime GRIPPER_BODY = PoolCfg.GRIPPER_BODY

comptime N_POOL = 7
comptime BOWL = 0
comptime BRICK = 1
comptime CUBE20 = 2
comptime BAR = 3
comptime TALL = 4
comptime PLATE = 5
comptime BLOCK = 6

comptime DESK_TOP_Z: Float64 = 0.002
"""The desk's top face in the world (`props/desk_mat.xml`)."""
comptime SETTLED_VEL: Float64 = 0.15
comptime JAW_MAX_M: Float64 = 0.032
"""The widest thing the jaw is trusted to close on: the family's own notes
hold 20, 25 and 30 mm cubes."""


def prop_qadr(k: Int) -> Int:
    return 6 + 7 * k


def prop_vadr(k: Int) -> Int:
    return 6 + 6 * k


@fieldwise_init
struct Prop(Copyable, Movable):
    var name: String
    """The slot's name: the prop's body is `<name>_...` in the scene."""
    var hx: Float64
    var hy: Float64
    """The footprint's half extents along the prop's own x and y (m)."""
    var rest_h: Float64
    """The origin's height above the desk when the prop rests on it."""
    var top_h: Float64
    """The top's height above the origin."""
    var h_radius: Float64
    """The footprint's bounding radius."""
    var sym: Float64
    """The yaw that maps the prop onto itself (rad); 0 for a round prop,
    whose frame is then taken as the world's axes."""
    var land_z: Float64
    """Where the BOTTOM of something put on (or in) this prop rests, above
    this prop's origin."""
    var land_r: Float64
    """How far off its centre something may be put on it (m)."""
    var drop_lo: Float64
    var drop_hi: Float64
    """The height a thing is released from above its resting place there."""

    def pinch_x(self) -> Bool:
        """The jaw can close along the prop's x."""
        return self.sym > 0.0 and 2.0 * self.hx <= JAW_MAX_M

    def pinch_y(self) -> Bool:
        return self.sym > 0.0 and 2.0 * self.hy <= JAW_MAX_M

    def graspable(self) -> Bool:
        """From the desk, by its sides: narrow enough one way, and tall enough
        for the finger pads (they reach 17 mm below the fingertip point)."""
        return (self.pinch_x() or self.pinch_y()) and self.rest_h + self.top_h >= 0.018


def pool_props() -> List[Prop]:
    """The pool, in the family's free-slot order."""
    var out = List[Prop]()
    # the bowl: things fall in from 1-3 cm; a brick rests 5.5 mm above its origin
    out.append(Prop(String("bowl"), 0.0606, 0.0606, 0.0, 0.045, 0.060614, 0.0, 0.0055, 0.015, 0.012, 0.030))
    out.append(Prop(String("brick"), 0.0125, 0.0125, 0.0125, 0.0125, 0.0176777, pi / 2.0, 0.0125, 0.003, 0.002, 0.006))
    out.append(Prop(String("cube20"), 0.010, 0.010, 0.010, 0.010, 0.0141421, pi / 2.0, 0.010, 0.002, 0.002, 0.006))
    out.append(Prop(String("bar"), 0.025, 0.010, 0.010, 0.010, 0.0269258, pi, 0.010, 0.003, 0.002, 0.006))
    out.append(Prop(String("tall"), 0.011, 0.011, 0.020, 0.020, 0.0155563, pi / 2.0, 0.020, 0.002, 0.002, 0.006))
    out.append(Prop(String("plate"), 0.035, 0.035, 0.003, 0.003, 0.0494975, pi / 2.0, 0.003, 0.018, 0.002, 0.008))
    out.append(Prop(String("block"), 0.025, 0.025, 0.0125, 0.0125, 0.0353553, pi / 2.0, 0.0125, 0.010, 0.002, 0.008))
    return out^


struct Rng(Copyable, Movable):
    """`splitmix64`, as `physics3d/raytrace/randomize.mojo`'s: a stream of its
    own, so drawing tasks or scenes never moves another sampler."""

    var s: UInt64

    def __init__(out self, seed: UInt64):
        self.s = seed ^ UInt64(0x1C11_5EED_0001)
        _ = self.next()

    def next(mut self) -> UInt64:
        self.s += UInt64(0x9E3779B97F4A7C15)
        var z = self.s
        z = (z ^ (z >> 30)) * UInt64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> 27)) * UInt64(0x94D049BB133111EB)
        return z ^ (z >> 31)

    def u(mut self) -> Float64:
        return Float64(Int(self.next() >> 11)) * (1.0 / 9007199254740992.0)

    def uniform(mut self, lo: Float64, hi: Float64) -> Float64:
        return lo + (hi - lo) * self.u()

    def below(mut self, n: Int) -> Int:
        var k = Int(self.u() * Float64(n))
        return k if k < n else n - 1


def park_pose(k: Int) -> List[Float64]:
    """Free prop `k`'s park pose, as its seven qpos words."""
    return [
        Float64(P.free_park_x[DType.float64](k)), Float64(P.free_park_y[DType.float64](k)),
        Float64(P.free_park_z[DType.float64](k)), 1.0, 0.0, 0.0, 0.0,
    ]


def sample_scene(mut rng: Rng, ref active: List[Int]) raises -> List[Float64]:
    """A full `qpos`: the arm at the family's rest pose with its jitter, the
    `active` props resting on the desk at drawn places and yaws, the others
    parked.

    Places: world x 0.14..0.34, y -0.20..0.20, 15 to 36 cm from the base (the
    band where the pair check found most rollouts true in physics), no two
    props closer than their bounding radii plus 3 cm."""
    var props = pool_props()
    var q = List[Float64](length=PNQ, fill=0.0)
    for i in range(P.N_BASE_QPOS):
        q[i] = Float64(P.base_qpos[DType.float64](i)) + Float64(
            P.base_qpos_jitter[DType.float64](i)
        ) * rng.uniform(-1.0, 1.0)
    for k in range(N_POOL):
        var pp = park_pose(k)
        for j in range(7):
            q[prop_qadr(k) + j] = pp[j]
    var xs = List[Float64]()
    var ys = List[Float64]()
    for ai in range(len(active)):
        var k = active[ai]
        var placed = False
        for _try in range(400):
            var x = rng.uniform(0.14, 0.34)
            var y = rng.uniform(-0.20, 0.20)
            var r = sqrt(x * x + y * y)
            if r < 0.15 or r > 0.36:
                continue
            var clear = True
            for bi in range(ai):
                var d = sqrt((x - xs[bi]) ** 2 + (y - ys[bi]) ** 2)
                if d < props[k].h_radius + props[active[bi]].h_radius + 0.03:
                    clear = False
            if not clear:
                continue
            var yaw = rng.uniform(-pi, pi)
            var a = prop_qadr(k)
            q[a] = x
            q[a + 1] = y
            q[a + 2] = DESK_TOP_Z + props[k].rest_h + 0.002
            q[a + 3] = cos(yaw / 2.0)
            q[a + 4] = 0.0
            q[a + 5] = 0.0
            q[a + 6] = sin(yaw / 2.0)
            xs.append(x)
            ys.append(y)
            placed = True
            break
        if not placed:
            raise Error("sample_scene: no room for prop " + props[k].name)
    return q^


struct PoolRig(Movable):
    """The pool env's executor: joint targets in, control steps out, with the
    props an episode does not use held at their park pose."""

    var ctrl: CtrlRange
    var q_cmd: List[Float64]
    var parked: List[Int]
    var steps: Int
    var mw_idx: List[Int]
    var mw_val: List[Float64]

    def __init__(out self, var lo: List[Float64], var hi: List[Float64]) raises:
        self.ctrl = CtrlRange(lo^, hi^)
        self.q_cmd = List[Float64](length=ACT, fill=0.0)
        self.parked = List[Int]()
        self.steps = 0
        self.mw_idx = List[Int]()
        self.mw_val = List[Float64]()

    def _pin_parked(self, mut env: PE):
        for pi_ in range(len(self.parked)):
            var k = self.parked[pi_]
            var pp = park_pose(k)
            for j in range(7):
                env.d.qpos.data[prop_qadr(k) + j] = Scalar[DType.float64](pp[j])
            for j in range(6):
                env.d.qvel.data[prop_vadr(k) + j] = Scalar[DType.float64](0.0)

    def reset_to(mut self, mut env: PE, ref q0: List[Float64], ref active: List[Int]):
        """The env at `q0`, at rest, then five settle steps holding the arm
        where it is. Every prop not in `active` is held parked from here on."""
        self.parked = List[Int]()
        for k in range(N_POOL):
            var on = False
            for a in active:
                if a == k:
                    on = True
            if not on:
                self.parked.append(k)
        _ = env.reset()
        for k in range(len(self.mw_idx)):
            env.d.meta.data[self.mw_idx[k]] = Scalar[DType.float64](self.mw_val[k])
        var v0 = List[Float64](length=PNV, fill=0.0)
        _ = env.obs_at(q0.copy(), v0)
        for i in range(ACT):
            self.q_cmd[i] = Float64(env.d.qpos.data[i])
        self.steps = 0
        for _settle in range(5):
            self.step(env)

    def qpos(self, mut env: PE) -> List[Float64]:
        var q = List[Float64]()
        for i in range(PNQ):
            q.append(Float64(env.d.qpos.data[i]))
        return q^

    def step(mut self, mut env: PE):
        """One control step at `q_cmd`."""
        self._pin_parked(env)
        var action = ContAction[ACT]()
        for i in range(ACT):
            action.data[i] = self.ctrl.normalize(i, self.q_cmd[i])
        _ = env.step(action)
        self._pin_parked(env)
        self.steps += 1

    def settled(self, mut env: PE) -> Bool:
        for i in range(ACT):
            if abs(Float64(env.d.qvel.data[i])) > SETTLED_VEL:
                return False
        return True

    def live_pose(self, mut env: PE) -> List[Float64]:
        """The tool pose the env is IN: fingertip point, finger axis, pinch
        axis (see `tower_kin.POSE`)."""
        var o = GRIPPER_BODY * 4
        var m = quat_to_mat(
            Float64(env.d.xquat.data[o + 3]), Float64(env.d.xquat.data[o]),
            Float64(env.d.xquat.data[o + 1]), Float64(env.d.xquat.data[o + 2]),
        )
        var out = List[Float64]()
        for k in range(3):
            out.append(Float64(env.d.site_xpos.data[GS * 3 + k]) - TIP_REACH * m[k * 3 + 2])
        for k in range(3):
            out.append(-m[k * 3 + 2])
        for k in range(3):
            out.append(m[k * 3])
        return out^


def make_pool_rig(
    mut env: PE, ref lo: List[Float64], ref hi: List[Float64],
) raises -> PoolRig:
    """The pool rig on `env`. `lo` / `hi`: the six actuators' control ranges
    (the arm's are the tower's: `Rig.planner.arm.lo` / `.hi`)."""
    var f = load_family(String(POOL_FAMILY_PATH))
    var fmd = parse_model_runtime(scene_path(f))
    var rsites = region_sites(f, fmd.site_names)
    var rects = region_rects(f)
    var rheights = region_half_heights(f)
    var cw = region_table_words(
        rsites[0], rects[0][0], rects[0][1], rects[0][2], rects[0][3],
        rheights[0],
    )
    for k in range(MODEL_CURRICULUM_SIZE):
        env.mf.curriculum.data[k] = Scalar[DType.float64](cw[k])
    var mw = task_meta_words(
        String(POOL_TASK), String(POOL_FAMILY), PoolCfg.SHAPE_W_GOAL,
        PoolCfg.SHAPE_W_REACH, PoolCfg.GOAL_MARGIN, PoolCfg.REACH_MARGIN,
    )
    var rig = PoolRig(lo.copy(), hi.copy())
    rig.mw_idx = mw[0].copy()
    rig.mw_val = mw[1].copy()
    return rig^
