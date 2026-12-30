"""The simulator as the object interface's imagined dynamics
(`object_sim_dynamics.mojo`): the G1 with its crate, forward and backward.

THE REFERENCE IS NOT THE BACKWARD PASS'S OWN HOST VERSION. It is the CPU
simulator (`G1MjlabBoxSim`, float64, its solver converged) with each world's
frictions, torso offset, encoder bias and crate written into ITS model
(`scale_box_mass`: a model whose crate has that mass), differentiated by
central differences. The start states: a crate held between the pressing arms,
the same with motors at their limit, and a crate sliding on the floor.

  [1] forward: H control steps are the training simulator's
      (`G1MjlabBoxBatchedSim`) to the bit, and near the CPU simulator
  [2] the gradient of a random linear function of the last state, of robot and
      crate, against differences through 1 and through H control steps: along the
      actions, along the robot's first state, along the crate's. A direction on
      which the differences at two step sizes do not agree crosses a contact's
      edge and is left out; at most a quarter may be
  [3] another crate (its mass, its friction) given to the backward pass than to
      the forward one: refused, none silently differentiated
  [4] the whole objective (`sm_imagine_obj_dyn`): ∂J/∂a_0 against differences of
      J, through the encoder, the object's reward and the critic; float32

Built with `-D SM_LANE_MASS=1` every world's crate has its own mass, 0.5 to 3 kg.
Without, the model's; and [3] asks that a crate of another mass be refused.

NVIDIA; or Metal, with the one-warp route switched on (`-D WARP_ON_METAL=1`).
`-D PART=1` builds [1] to [3], `-D PART=2` builds [4].

Run: pixi run -e nvidia mojo build -I . -D SM_LANE_MASS=1 tests/deep_agents/supermimic/test_supermimic_obj_sim_dynamics.mojo -o /tmp/t && /tmp/t
"""

from std.math import sqrt
from std.random import random_float64, seed
from std.sys import get_defined_int

from max.gpu.host import DeviceContext

from noeira.deep_agents.supermimic import SMConfig, SuperMimicTrainer
from noeira.deep_agents.supermimic.agent import sm_schedule
from noeira.deep_agents.supermimic.lanes import tp
from noeira.deep_agents.supermimic.lanes import SM_HEIGHT_THR
from noeira.deep_agents.supermimic.motion_library import SMMotionLibrary
from noeira.deep_agents.supermimic.object_agent_gpu import SMObjAgentGpu
from noeira.deep_agents.supermimic.object_env_gpu import sm_object_track
from noeira.deep_agents.supermimic.object_imagination import sm_imagine_obj_dyn
from noeira.deep_agents.supermimic.object_policy import SMObjConfig
from noeira.deep_agents.supermimic.object_sim_dynamics import SMG1ObjSimDynamics
from noeira.deep_agents.supermimic.object_spec import SM_OBJ, SM_OBJ_CTX
from noeira.deep_agents.supermimic.object_task import sm_object_ref_rows
from noeira.deep_agents.supermimic.object_trainer import SMObjTrainer
from noeira.deep_agents.supermimic.robot import G1MjlabBoxBatchedSim, G1MjlabBoxRobot, G1MjlabBoxSim, SM_LANE_MASS, SMDims
from noeira.deep_agents.supermimic.tables import SMTables, sm_tables
from noeira.envs.robots.unitree_g1_mjlab_box_xml import G1M_BOX_REST_Z
from noeira.envs.robots.unitree_g1_mjlab_pd import g1m_action_scale, g1m_default_pos, g1m_effort, g1m_kp
from noeira.nn.constants import DT
from noeira.nn.core.param import ParamVisitor
from noeira.nn.core.tensor import Tensor, TensorImpl
from noeira.physics3d.adjoint.euler_warp import VJP_PAIRS, VJP_RESIDUAL, VJP_STATS
from noeira.physics3d.gpu.constants import (
    BODY_IDX_IPOS_X, GEOM_IDX_FRICTION, GEOM_IDX_PRIORITY, MODEL_META_IDX_SOLVER_ITERATIONS, MODEL_META_IDX_SOLVER_TOLERANCE,
)
from noeira.physics3d.solver.newton_solve import newton_warp_live
from tests.physics3d.adjoint_box_scenes import held_crate


comptime R = G1MjlabBoxRobot
comptime D = SMDims[R]
comptime n = R.NDOF
comptime N = 16
comptime H = 4
comptime PART: Int = get_defined_int["PART", 0]()
comptime Dyn = SMG1ObjSimDynamics[N, H]

# Measured on an Apple GPU, 26 Dec 2026: 4.3e-5; 2.3e-3 the worst, cosine 1 - 1e-8.
comptime BAR = 1e-2               # [2], relative, the worst world
comptime BAR_COS = 0.999999       # [2], over the worlds
comptime BAR_CPU = 1e-3           # [1], m, rad and per second
comptime BAR_OBJECTIVE = 0.999    # [4], a cosine
comptime EDGE_FLOOR = 5e-6         # [4], what float32 leaves in a difference of J
comptime V = List[Float64]


struct Tally:
    var ok: Int
    var total: Int

    def __init__(out self):
        self.ok = 0
        self.total = 0

    def check(mut self, cond: Bool, msg: String):
        self.total += 1
        if cond:
            self.ok += 1
            print("  ok:", msg)
        else:
            print("  FAIL:", msg)


def _unit(mut s: V, o: Int):
    var m = 0.0
    for k in range(4):
        m += s[o + k] * s[o + k]
    for k in range(4):
        s[o + k] /= sqrt(m)


def _hold(press: Float64) -> V:
    """The action that holds `held_crate`'s joints, the two shoulder rolls
    pressing the crate with `press` N m."""
    var q = held_crate()
    var a = V()
    for j in range(n):
        a.append((q[7 + j] - g1m_default_pos(j)) / g1m_action_scale(j))
    a[16] -= press / (g1m_kp(16) * g1m_action_scale(16))
    a[23] += press / (g1m_kp(23) * g1m_action_scale(23))
    return a^


struct Host(Movable):
    """The CPU simulator as a function (robot, crate, actions) -> (robot, crate),
    for one world's draws."""
    var sim: G1MjlabBoxSim
    var feet: List[Int]
    var com: Int
    var ipos: V
    var scale: Float64

    def __init__(out self, tb: SMTables[DT]) raises:
        self.sim = G1MjlabBoxSim.create()
        self.feet = tb.feet.copy()
        self.com = tb.com_body
        self.ipos = V()
        self.scale = 1.0
        for c in range(3):
            self.ipos.append(self.sim.body_field(self.com, BODY_IDX_IPOS_X + c))
        # a difference divides the solver's error by its step
        self.sim.env.mf.meta.data[MODEL_META_IDX_SOLVER_ITERATIONS] = 100
        self.sim.env.mf.meta.data[MODEL_META_IDX_SOLVER_TOLERANCE] = 1e-12

    def run(mut self, w: Worlds, world: Int, s0: V, o0: V, steps: Int, da: List[V], eps: Float64) raises -> V:
        """Returns [robot state, crate state]."""
        ref x = w.xi[world]
        for g in self.feet:
            self.sim.set_geom_field(g, GEOM_IDX_PRIORITY, 1.0)
            self.sim.set_geom_field(g, GEOM_IDX_FRICTION, x[0])
        self.sim.set_geom_field(self.sim.num_geoms() - 1, GEOM_IDX_FRICTION, w.octx[world][1])
        for c in range(3):
            self.sim.set_body_field(self.com, BODY_IDX_IPOS_X + c, self.ipos[c] + x[1 + n + c])
        if w.octx[world][0] != self.scale:              # the model's crate is 1 kg
            self.sim.scale_box_mass(w.octx[world][0] / self.scale, True)
            comptime if SM_LANE_MASS:
                # that build reads the world's own contact weights: made again from the model's
                self.sim.set_box_lane_mass(1.0)
            self.scale = w.octx[world][0]
        var q = V()
        var v = V()
        for i in range(R.NQ):
            q.append(s0[i])
        for i in range(R.NV):
            v.append(s0[R.NQ + i])
        for i in range(self.sim.env.d.qacc.n):
            self.sim.env.d.qacc_warmstart.data[i] = 0
            self.sim.env.d.qacc.data[i] = 0
        self.sim.set_state(q, v)
        var bq = V()
        var bv = V()
        for k in range(7):
            bq.append(o0[k])
        for k in range(6):
            bv.append(o0[7 + k])
        self.sim.set_box(bq, bv)
        var bias = V()
        for j in range(n):
            bias.append(x[1 + j])
        for t in range(steps):
            var a = V()
            for j in range(n):
                a.append(w.a[t * N + world][j] + (eps * da[t][j] if len(da) > 0 else 0.0))
            self.sim.control_step(a, bias)
        return self.state()

    def state(self) raises -> V:
        var out = V()
        for i in range(R.NQ):
            out.append(self.sim.qpos(i))
        for i in range(R.NV):
            out.append(self.sim.qvel(i))
        for k in range(7):
            out.append(self.sim.box_qpos(k))
        for k in range(6):
            out.append(self.sim.box_qvel(k))
        return out^


struct Worlds(Movable):
    """N start states of robot and crate, their draws, H actions each."""
    var s: List[V]
    var o: List[V]
    var a: List[V]        # [t * N + w]
    var xi: List[V]
    var octx: List[V]

    def __init__(out self, tb: SMTables[DT]) raises:
        self.s = List[V]()
        self.o = List[V]()
        self.a = List[V]()
        self.xi = List[V]()
        self.octx = List[V]()
        # the crate settled between the arms, from the CPU simulator
        var sim = G1MjlabBoxSim.create()
        var q = held_crate()
        var rq = V()
        var bq = V()
        for i in range(R.NQ):
            rq.append(q[i])
        for k in range(7):
            bq.append(q[R.NQ + k])
        sim.set_state(rq, V(length=R.NV, fill=0.0))
        sim.set_box(bq, V(length=6, fill=0.0))
        var hold = _hold(15.0)
        for _ in range(4):
            sim.control_step(hold, V(length=n, fill=0.0))
        for w in range(N):
            var s = V()
            for i in range(R.NQ):
                s.append(sim.qpos(i))
            for i in range(R.NV):
                s.append(sim.qvel(i) + random_float64(-0.05, 0.05))
            for j in range(n):
                s[7 + j] += random_float64(-0.002, 0.002)
            var o = V()
            for k in range(7):
                o.append(sim.box_qpos(k))
            for k in range(6):
                o.append(sim.box_qvel(k) + random_float64(-0.05, 0.05))
            if w % 4 == 2:      # on the floor, ahead of the feet, sliding and turning
                o = [0.7, 0.1 * random_float64(-1.0, 1.0), G1M_BOX_REST_Z - 1e-4, 1.0, 0.0, 0.0, random_float64(-0.5, 0.5),
                     random_float64(0.2, 0.6), random_float64(-0.3, 0.3), 0.0, 0.0, 0.0, random_float64(-1.0, 1.0)]
                _unit(o, 3)
            self.s.append(s^)
            self.o.append(o^)
            var x = V()
            x.append(random_float64(0.3, 1.2))
            for _ in range(n):
                x.append(random_float64(-0.01, 0.01))
            x.append(random_float64(-0.025, 0.025))
            x.append(random_float64(-0.05, 0.05))
            x.append(random_float64(-0.05, 0.05))
            self.xi.append(x^)
            var c = V()
            c.append(Float64(0.5 + 0.5 * Float64((w // 2) % 6)) if SM_LANE_MASS else 1.0)
            c.append(random_float64(0.5, 1.3))
            self.octx.append(c^)
        for _ in range(H):
            for w in range(N):
                var a = hold.copy()
                for j in range(n):
                    # a target of 4 action units is the motor's limit at rest
                    a[j] += random_float64(-1.0, 1.0) * (6.0 if w % 4 == 3 and j < 15 else 0.1)
                self.a.append(a^)


def _upload(ctx: DeviceContext[], rows: List[V]) raises -> TensorImpl[DT]:
    var t = TensorImpl[DT].alloc(len(rows) * len(rows[0]))
    for r in range(len(rows)):
        for i in range(len(rows[r])):
            t.data[r * len(rows[r]) + i] = Scalar[DT](rows[r][i])
    t.upload(ctx)
    return t^


def _random_rows(rows: Int, width: Int) -> List[V]:
    var out = List[V]()
    for _ in range(rows):
        var r = V()
        for _ in range(width):
            r.append(random_float64(-1.0, 1.0))
        out.append(r^)
    return out^


struct Batch(Movable):
    """The worlds on the device, and the rollout's rows."""
    var st: TensorImpl[DT]
    var ob: TensorImpl[DT]
    var a: TensorImpl[DT]
    var xi: TensorImpl[DT]
    var octx: TensorImpl[DT]

    def __init__(out self, ctx: DeviceContext[], w: Worlds) raises:
        var rows = w.s.copy()
        var orows = w.o.copy()
        for _ in range(H * N):
            rows.append(V(length=D.S, fill=0.0))
            orows.append(V(length=SM_OBJ, fill=0.0))
        self.st = _upload(ctx, rows)
        self.ob = _upload(ctx, orows)
        self.a = _upload(ctx, w.a)
        self.xi = _upload(ctx, w.xi)
        self.octx = _upload(ctx, w.octx)

    def forward(mut self, ctx: DeviceContext[], mut dyn: Dyn, steps: Int) raises:
        dyn.begin(ctx, N, steps, tp["gpu"](self.st), tp["gpu"](self.xi), tp["gpu"](self.ob), tp["gpu"](self.octx))
        for t in range(steps):
            dyn.forward(
                ctx, t, tp["gpu"](self.a).unsafe_offset(t * N * n), tp["gpu"](self.xi),
                tp["gpu"](self.st).unsafe_offset((t + 1) * N * D.S), tp["gpu"](self.ob).unsafe_offset((t + 1) * N * SM_OBJ),
            )


def test_forward(ctx: DeviceContext[], tb: SMTables[DT], w: Worlds, mut host: Host, mut dyn: Dyn, mut tl: Tally) raises:
    print("[1] the forward step is the training simulator's")
    var b = Batch(ctx, w)
    b.forward(ctx, dyn, H)
    b.st.download(ctx)
    b.ob.download(ctx)
    var sim = G1MjlabBoxBatchedSim[N].create(ctx)
    for g in tb.feet:
        sim.set_geom_field_all(ctx, g, GEOM_IDX_PRIORITY, 1.0)
    for k in [MODEL_META_IDX_SOLVER_ITERATIONS, MODEL_META_IDX_SOLVER_TOLERANCE]:
        sim.env.mf.meta.data[k] = dyn.sim.env.mf.meta.data[k]
    sim.env.mf.meta.upload_resident(ctx)
    dyn.sim.env.d.lane_dr.download(ctx)
    for i in range(dyn.sim.env.d.lane_dr.n):
        sim.env.d.lane_dr.data[i] = dyn.sim.env.d.lane_dr.data[i]
    sim.env.d.lane_dr.upload(ctx)
    comptime if SM_LANE_MASS:
        for l in range(N):
            sim.env.d.lane_mass.data[l * sim.SIM_NBODY + sim.SIM_NBODY - 1] = Scalar[DT](w.octx[l][0])
        sim.env.d.lane_mass.upload(ctx)
        sim.sync_lane_mass(ctx)
    for l in range(N):
        for i in range(R.NQ):
            sim.env.d.qpos.data[l * sim.SIM_NQ + i] = Scalar[DT](w.s[l][i])
        for k in range(7):
            sim.env.d.qpos.data[l * sim.SIM_NQ + R.NQ + k] = Scalar[DT](w.o[l][k])
        for i in range(R.NV):
            sim.env.d.qvel.data[l * sim.SIM_NV + i] = Scalar[DT](w.s[l][R.NQ + i])
        for k in range(6):
            sim.env.d.qvel.data[l * sim.SIM_NV + R.NV + k] = Scalar[DT](w.o[l][7 + k])
    sim.env.d.qpos.upload(ctx)
    sim.env.d.qvel.upload(ctx)
    sim.refresh(ctx)
    var far = 0.0
    for t in range(H):
        sim.control_step(ctx, tp["gpu"](b.a).unsafe_offset(t * N * n), tp["gpu"](b.xi).unsafe_offset(1), D.X, 0)
        sim.env.d.qpos.download(ctx)
        sim.env.d.qvel.download(ctx)
        for l in range(N):
            for i in range(D.S + SM_OBJ):
                var x: Float64
                var y: Float64
                if i < D.S:
                    x = Float64(b.st.data[((t + 1) * N + l) * D.S + i])
                    y = Float64(sim.env.d.qpos.data[l * sim.SIM_NQ + i]) if i < R.NQ else Float64(sim.env.d.qvel.data[l * sim.SIM_NV + i - R.NQ])
                else:
                    var k = i - D.S
                    x = Float64(b.ob.data[((t + 1) * N + l) * SM_OBJ + k])
                    y = Float64(sim.env.d.qpos.data[l * sim.SIM_NQ + R.NQ + k]) if k < 7 else Float64(sim.env.d.qvel.data[l * sim.SIM_NV + R.NV + k - 7])
                var e = abs(x - y)
                far = max(far, e if e == e else 1e30)
    tl.check(far == 0.0, "same solver settings: largest difference over " + String(H) + " steps " + String(far))
    var none = List[V]()
    var off = 0.0
    var fell = 0
    var each = String("")
    for l in range(N):
        var truth = host.run(w, l, w.s[l], w.o[l], H, none, 0.0)
        var here = 0.0
        var at = 0
        for i in range(D.S + SM_OBJ):
            var x = Float64(b.st.data[(H * N + l) * D.S + i]) if i < D.S else Float64(b.ob.data[(H * N + l) * SM_OBJ + i - D.S])
            var e = abs(x - truth[i])
            off = max(off, e if e == e else 1e30)
            if e > here:
                here = e
                at = i
        each += " " + String(l) + " (" + String(w.octx[l][0]) + " kg): " + String(here) + " at " + String(at) + ";"
        fell += Int(truth[D.S + 2] < w.o[l][2] - 0.05)
    tl.check(off < BAR_CPU, "against the converged CPU simulator: largest " + String(off) + "; by world, and the state's number:" + each)
    # heavy, or little friction: these slip out of the arms, the others must not
    tl.check(fell <= N // 4, String(fell) + " of " + String(N) + " crates are over 5 cm lower at the end")


def test_gradient(ctx: DeviceContext[], w: Worlds, mut host: Host, mut dyn: Dyn, steps: Int, mut tl: Tally) raises:
    print("[2] the gradient through", steps, "control step(s), against differences of the CPU simulator")
    var b = Batch(ctx, w)
    var cot = _random_rows(N, D.S)
    var cot_o = _random_rows(N, SM_OBJ)
    var gs = _upload(ctx, cot)
    var go = _upload(ctx, cot_o)
    b.forward(ctx, dyn, steps)
    dyn.sim.tape.qfrc.download(ctx)
    var limited = 0
    for i in range(steps * dyn.sim.SUB * N):
        for j in range(n):
            limited += Int(abs(Float64(dyn.sim.tape.qfrc.data[i * dyn.sim.NV + 6 + j])) >= g1m_effort(j) * 0.999999)
    var ga = List[TensorImpl[DT]]()
    for _ in range(steps):
        ga.append(TensorImpl[DT].alloc_gpu(ctx, N * n))
    var held = 0
    for t in range(steps - 1, -1, -1):
        dyn.back(ctx, t, tp["gpu"](gs), tp["gpu"](go), tp["gpu"](ga[t]))
        dyn.sim.vjp.stats.download(ctx)
        for l in range(N):
            held += Int(dyn.sim.vjp.stats.data[l * VJP_STATS + VJP_PAIRS] >= 2)
    gs.download(ctx)
    go.download(ctx)
    for t in range(steps):
        ga[t].download(ctx)
    var bad = dyn.refused(ctx)
    tl.check(bad[0] == 0 and bad[1] == 0, "no world refused (" + String(bad[0]) + ", diverged " + String(bad[1]) + ")")
    tl.check(
        held >= steps * N // 2 and limited > 0,
        "the crate is held in " + String(held) + " of " + String(steps * N) + " worlds and steps, motors are at their limit ("
        + String(limited) + ")",
    )
    var none = List[V]()
    for what in range(3):
        var worst = 0.0
        var kinks = 0
        var dot = 0.0
        var aa = 0.0
        var bb = 0.0
        for l in range(N):
            var da = _random_rows(steps, n)
            var ds = _random_rows(1, D.S)[0].copy()
            var do = _random_rows(1, SM_OBJ)[0].copy()
            var predicted = 0.0
            if what == 0:
                for t in range(steps):
                    for j in range(n):
                        predicted += da[t][j] * Float64(ga[t].data[l * n + j])
            else:
                # along the unit quaternion there is no state: the part of the direction across it
                var along = 0.0
                var along_o = 0.0
                for k in range(4):
                    along += ds[3 + k] * w.s[l][3 + k]
                    along_o += do[3 + k] * w.o[l][3 + k]
                for k in range(4):
                    ds[3 + k] -= along * w.s[l][3 + k]
                    do[3 + k] -= along_o * w.o[l][3 + k]
                if what == 1:
                    for i in range(D.S):
                        predicted += ds[i] * Float64(gs.data[l * D.S + i])
                else:
                    for i in range(SM_OBJ):
                        predicted += do[i] * Float64(go.data[l * SM_OBJ + i])
            var fd = V()
            var eps = 1e-6
            for _ in range(2):
                var f = V()
                for sign in range(2):
                    var e = eps if sign == 0 else -eps
                    var s0 = w.s[l].copy()
                    var o0 = w.o[l].copy()
                    if what == 1:
                        for i in range(D.S):
                            s0[i] += e * ds[i]
                        _unit(s0, 3)
                    elif what == 2:
                        for i in range(SM_OBJ):
                            o0[i] += e * do[i]
                        _unit(o0, 3)
                    var s1 = host.run(w, l, s0, o0, steps, da if what == 0 else none, e)
                    var x = 0.0
                    for i in range(D.S):
                        x += cot[l][i] * s1[i]
                    for i in range(SM_OBJ):
                        x += cot_o[l][i] * s1[D.S + i]
                    f.append(x)
                fd.append((f[0] - f[1]) / (2.0 * eps))
                eps /= 10.0
            var size = max(abs(fd[0]), abs(fd[1]))
            if abs(fd[0] - fd[1]) > 1e-3 * size:
                kinks += 1
                continue
            worst = max(worst, abs(predicted - fd[0]) / size)
            dot += predicted * fd[0]
            aa += predicted * predicted
            bb += fd[0] * fd[0]
        var name = String("along the actions") if what == 0 else (
            String("along the robot's first state") if what == 1 else String("along the crate's first state")
        )
        var cos = dot / sqrt(max(aa * bb, 1e-300))
        tl.check(
            worst <= BAR and cos >= BAR_COS,
            name + ": worst relative difference " + String(worst) + ", cosine over the worlds " + String(cos),
        )
        tl.check(kinks * 4 <= N, name + ": " + String(kinks) + " of " + String(N) + " worlds at a contact's edge, left out")


def test_another_crate(ctx: DeviceContext[], w: Worlds, mut dyn: Dyn, mut tl: Tally) raises:
    print("[3] a backward pass given another crate")
    for what in range(2):
        var b = Batch(ctx, w)
        b.forward(ctx, dyn, 1)
        var other = w.octx.copy()
        for l in range(N):
            if what == 0:
                other[l][0] *= 4
            else:
                other[l][1] *= 1.5
        var oo = _upload(ctx, other)
        dyn.begin(ctx, N, 1, tp["gpu"](b.st), tp["gpu"](b.xi), tp["gpu"](b.ob), tp["gpu"](oo))      # the new draw; the tape is kept
        var gs = _upload(ctx, _random_rows(N, D.S))
        var go = _upload(ctx, _random_rows(N, SM_OBJ))
        var ga = TensorImpl[DT].alloc_gpu(ctx, N * n)
        dyn.back(ctx, 0, tp["gpu"](gs), tp["gpu"](go), tp["gpu"](ga))
        var bad = dyn.refused(ctx)
        gs.download(ctx)
        go.download(ctx)
        ga.download(ctx)
        dyn.sim.vjp.stats.download(ctx)
        dyn.sim.bad.download(ctx)
        var left = 0
        var kept = String("")
        var arms = 0            # refused, of the worlds with the crate in the arms
        for l in range(N):
            arms += Int(dyn.sim.bad.data[l] != 0 and l % 4 != 2)
            if dyn.sim.bad.data[l] == 0:
                kept += " " + String(l) + " (" + String(dyn.sim.vjp.stats.data[l * VJP_STATS + VJP_RESIDUAL]) + ")"
            var zero = True
            for i in range(D.S):
                zero = zero and gs.data[l * D.S + i] == 0
            for i in range(SM_OBJ):
                zero = zero and go.data[l * SM_OBJ + i] == 0
            for j in range(n):
                zero = zero and ga.data[l * n + j] == 0
            left += Int(not zero)
        var name = String("mass") if what == 0 else String("friction")
        # a crate alone on the floor moves the same whatever it weighs: its mass, its inertia and its contacts'
        # stiffness go together. A crate whose contacts all stick has no row that reads the friction
        var right = bad[0] >= N // 4
        if what == 0:
            # and the build without a mass per world refuses any that is not the model's
            right = arms == N * 3 // 4 and bad[0] == (arms if SM_LANE_MASS else N)
        tl.check(right, name + ": " + String(bad[0]) + " of " + String(N) + " worlds refused; not, with the last residual:" + kept)
        tl.check(left == N - bad[0], "a refused world leaves no gradient (" + String(left) + " worlds have one)")


# ── [4] ─────────────────────────────────────────────────────────────────────
comptime TC = SMConfig["gpu", R, 64, 32, 64, 48, 32, 24, 64, 48, 32, 24, 32, 16, N, 32, N, H]
comptime OC = SMObjConfig[TC, 48, 32, 24, 32, 16]


struct FillZeros(ParamVisitor):
    """Small numbers into every parameter that is all zero: past the encoder's
    zero start, where nothing of the object reaches the action."""
    var filled: Int

    def __init__(out self):
        self.filled = 0

    def visit[target: StaticString, N_: Int](
        mut self, name: String, mut param: Tensor, mut grad: Tensor,
        mut m: Tensor, mut v: Tensor, apply_decay: Bool, ctx: Optional[DeviceContext[]],
    ) raises:
        param.download(ctx.value())
        for i in range(N_):
            if param.data[i] != 0:
                return
        for i in range(N_):
            param.data[i] = Scalar[DT](random_float64(-0.1, 0.1))
        param.upload(ctx.value())
        self.filled += 1


def test_objective(ctx: DeviceContext[], mut tl: Tally) raises:
    print("[4] the whole objective, along the first action")
    seed(3)
    # a library of the held crate, standing still
    var q = held_crate()
    var lens: List[Int] = [40, 60]
    var rows = List[Scalar[DT]](length=100 * D.S, fill=0)
    var poses = V()
    for f in range(100):
        for k in range(R.NQ):
            rows[f * D.S + k] = Scalar[DT](q[k])
        for k in range(7):
            poses.append(q[R.NQ + k])
    var track = sm_object_track(poses, lens)
    var q0 = V(length=n, fill=0.0)
    for j in range(n):
        q0[j] = R.default_joint_pos(j)
    var base = SuperMimicTrainer[TC].for_robot(R.SIM.create(), Optional(ctx))
    var orefs = sm_object_ref_rows[R](base.tables, rows, track)
    var tr = SMObjTrainer[OC](base^)
    comptime BS = G1MjlabBoxBatchedSim[N]
    var sched = sm_schedule[TC](200, True, 5, 0.5, 200, 2e-4, 64)
    var agent = SMObjAgentGpu[OC, BS](
        ctx, SMMotionLibrary[R](rows^, lens, q0), track, orefs, BS.create(ctx), tr^, sched^,
        mass_lo=0.5 if SM_LANE_MASS else 1.0, mass_hi=3.0 if SM_LANE_MASS else 1.0,
    )
    for _ in range(14):
        _ = agent.iterate()
    agent._start_batch()
    var fill = FillZeros()
    agent.trainer.enc.for_each_param["gpu"](fill, Optional(ctx))
    # every other world's reference is almost a termination away from its robot: near
    # its reference the termination's gradient is nothing, and would not be tested
    agent.ib.base.refs.download(ctx)
    agent.ib.base.state.download(ctx)
    for t in range(H + 1):
        for l in range(0, N, 2):
            agent.ib.base.refs.data[(t * N + l) * D.REF + D.REF_BODY * R.N_TRACKED + 2] = (
                agent.ib.base.state.data[l * D.S + 2] + Scalar[DT](0.95 * SM_HEIGHT_THR)
            )
    agent.ib.base.refs.upload(ctx)
    ref tb = agent.trainer.base.tables
    var dyn = Dyn(ctx, tb.feet, tb.com_body)
    var hold = _hold(25.0)
    var base_a = List[V]()
    for _ in range(N):
        var a = hold.copy()
        for j in range(n):
            a[j] += random_float64(-0.1, 0.1)
        base_a.append(a^)
    var g_a0 = TensorImpl[DT].alloc_gpu(ctx, N * n)
    var j_lane = TensorImpl[DT].alloc_gpu(ctx, N)

    def objective(a: List[V], grad: Bool) raises {mut agent, mut dyn, mut g_a0, mut j_lane, imm ctx} -> V:
        var ad = _upload(ctx, a)
        agent.trainer.enc.zero_grad["gpu"](Optional(ctx))
        _ = sm_imagine_obj_dyn[OC, N, "gpu"](
            agent.trainer.base.wm, agent.trainer.base.pol, agent.trainer.om, agent.trainer.enc, agent.trainer.critic,
            agent.trainer.base.tables, agent.ib, dyn, 0.98, 1.0, grad, 0, Optional(ctx), analytic_term=True,
            a0=tp["gpu"](ad), g_a0=tp["gpu"](g_a0), j_lane=tp["gpu"](j_lane),
        )
        j_lane.download(ctx)
        var out = V()
        for l in range(N):
            out.append(Float64(j_lane.data[l]))
        return out^

    _ = objective(base_a, True)
    var bad = dyn.refused(ctx)
    tl.check(fill.filled > 0 and bad[0] == 0 and bad[1] == 0, "no world refused (" + String(bad[0]) + ", diverged " + String(bad[1]) + ")")
    g_a0.download(ctx)
    dyn.sim.vjp.stats.download(ctx)
    var held = 0
    for l in range(N):
        held += Int(dyn.sim.vjp.stats.data[l * VJP_STATS + VJP_PAIRS] >= 1)
    tl.check(held * 4 >= N, "the crate is touched in " + String(held) + " of " + String(N) + " worlds")
    agent.ib.octx.download(ctx)
    var lo = 1e30
    var hi = 0.0
    for l in range(N):
        lo = min(lo, Float64(agent.ib.octx.data[l * SM_OBJ_CTX]))
        hi = max(hi, Float64(agent.ib.octx.data[l * SM_OBJ_CTX]))
    tl.check((lo >= 0.5 and hi <= 3.0 and hi > 1.5 * lo) if SM_LANE_MASS else (lo == 1.0 and hi == 1.0),
        "crates of " + String(lo) + " to " + String(hi) + " kg")
    # The objective jumps where a contact comes or goes, and a difference across a
    # jump is not a derivative. Left out: a world whose OWN two differences, of
    # steps 2e-3 and 1e-3, disagree. The gradient has no part in that choice, and
    # the worlds left out are counted.
    var dot = 0.0
    var aa = 0.0
    var bb = 0.0
    var out = 0
    comptime ROUNDS = 4
    for _ in range(ROUNDS):
        var da = _random_rows(N, n)
        var fds = List[V]()
        for eps in [2e-3, 1e-3]:
            var up = base_a.copy()
            var down = base_a.copy()
            for l in range(N):
                for j in range(n):
                    up[l][j] += eps * da[l][j]
                    down[l][j] -= eps * da[l][j]
            var ju = objective(up, False)
            var jd = objective(down, False)
            var row = V()
            for l in range(N):
                # g_a0 is the gradient of -J / (H N)
                row.append(-(ju[l] - jd[l]) / (2.0 * eps) / Float64(H * N))
            fds.append(row^)
        for l in range(N):
            var fd = fds[1][l]
            if abs(fds[0][l] - fd) > 0.03 * abs(fd) + EDGE_FLOOR:
                out += 1
                continue
            var p = 0.0
            for j in range(n):
                p += da[l][j] * Float64(g_a0.data[l * n + j])
            dot += fd * p
            aa += fd * fd
            bb += p * p
    var cos = dot / sqrt(max(aa * bb, 1e-300))
    var ratio = sqrt(bb / max(aa, 1e-300))
    tl.check(out * 4 <= N * ROUNDS, String(out) + " of " + String(N * ROUNDS) + " differences at a jump, left out")
    tl.check(cos >= BAR_OBJECTIVE and abs(ratio - 1.0) < 0.01, "cosine " + String(cos) + ", size ratio " + String(ratio))


def main() raises:
    if not newton_warp_live():
        print("SKIP test_supermimic_obj_sim_dynamics: the one-warp backward pass is NVIDIA's (Metal: -D WARP_ON_METAL=1)")
        return
    var ctx = DeviceContext()
    var tl = Tally()
    print("the crate's mass:", "each world's own" if SM_LANE_MASS else "the model's")
    comptime if PART != 2:
        seed(7)
        var sim = R.SIM.create()
        var q0 = V()
        for j in range(n):
            q0.append(R.default_joint_pos(j))
        var tb = sm_tables[DT, R](sim, q0)
        var w = Worlds(tb)
        var host = Host(tb)
        var dyn = Dyn(ctx, tb.feet, tb.com_body)
        test_forward(ctx, tb, w, host, dyn, tl)
        test_gradient(ctx, w, host, dyn, 1, tl)
        test_gradient(ctx, w, host, dyn, H, tl)
        test_another_crate(ctx, w, dyn, tl)
    comptime if PART != 1:
        test_objective(ctx, tl)
    print(tl.ok, "/", tl.total)
    if tl.ok != tl.total:
        raise Error("test_supermimic_obj_sim_dynamics: " + String(tl.total - tl.ok) + " checks failed")
