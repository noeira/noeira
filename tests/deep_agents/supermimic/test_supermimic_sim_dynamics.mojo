"""The simulator as SuperMimic's imagined dynamics (`sim_dynamics.mojo`): the
forward step, and the gradient it returns.

THE REFERENCE IS NOT THE BACKWARD PASS'S OWN HOST VERSION. It is the CPU
tracking simulator (`G1MjlabSim`, float64) with each world's friction, torso
offset and encoder bias written into ITS model and ITS action, differentiated by
central differences.

  [1] forward: H control steps are the training simulator's
      (`G1MjlabBatchedSim`), to the bit at the same solver settings, each world
      with its own draws; near it at the settings it trains with; and near the
      CPU simulator in float64 with a converged solver
  [2] the gradient of a random linear function of the last state, against
      differences through 1 and through H control steps: along the actions, and
      along the first state. Feet on the ground and sliding, some motors at
      their limit. A direction on which the differences at two step sizes do not
      agree crosses a contact's edge and has no derivative to compare with: it
      is left out, and at most a quarter may be
  [3] another friction and offset given to the backward pass than to the forward
      one: every world is refused, none silently differentiated
  [5] one substep's record spoiled in the middle of the window, for some worlds:
      these lose the gradient of that control step and of the ones before it,
      keep that of the ones after to the bit, and are counted once, with the
      reason and whether the robot had fallen; the others do not change
  [4] the whole objective (`sm_imagine_dyn`): ∂J/∂a_0 against differences of J,
      float32, so with a wider bar

NVIDIA only.

Run: pixi run -e nvidia mojo run -I . tests/deep_agents/supermimic/test_supermimic_sim_dynamics.mojo
"""

from std.math import sqrt
from std.random import random_float64, seed

from max.gpu.host import DeviceContext

from noeira.deep_agents.supermimic.agent import sm_agent
from noeira.deep_agents.supermimic.config import SMConfig
from noeira.deep_agents.supermimic.imagination import sm_imagine_dyn
from noeira.deep_agents.supermimic.lanes import tp
from noeira.deep_agents.supermimic.prompt_eval import sm_stand_library
from noeira.deep_agents.supermimic.robot import G1MjlabBatchedSim, G1MjlabRobot, G1MjlabSim, SMDims
from noeira.deep_agents.supermimic.sim_dynamics import (
    SM_SIM_DEAD, SM_SIM_OK, SM_SIM_RESIDUAL, SM_SIM_TALLY, SMG1SimDynamics, sm_g1_sim_dynamics,
)
from noeira.deep_agents.supermimic.tables import SMTables, sm_tables
from noeira.deep_agents.supermimic.trainer import SuperMimicTrainer
from noeira.envs.robots.unitree_g1_mjlab_pd import g1m_effort
from noeira.nn.constants import DT
from noeira.nn.core.tensor import TensorImpl
from noeira.physics3d.gpu.constants import (
    BODY_IDX_IPOS_X, GEOM_IDX_FRICTION, GEOM_IDX_PRIORITY, MODEL_META_IDX_SOLVER_ITERATIONS, MODEL_META_IDX_SOLVER_TOLERANCE,
)


comptime R = G1MjlabRobot
comptime D = SMDims[R]
comptime n = R.NDOF
comptime N = 16
comptime H = 4
comptime NI = 8          # worlds of [4]
comptime TC = SMConfig["cpu", R, 32, 16, 32, 32, 32, 32, 32, 32, 32, 32, 32, 16, 8, 8, NI, H]
comptime TG = SMConfig["gpu", R, 32, 16, 32, 32, 32, 32, 32, 32, 32, 32, 32, 16, 8, 8, NI, H]

comptime BAR = 5e-3              # [2], relative
comptime BAR_OWN = 0.05           # [1], m, rad and per second: what the looser solver of the training simulator may do
comptime BAR_OBJECTIVE = 0.99    # [4], a cosine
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


struct Worlds(Movable):
    """N start states, their draws, H actions each."""
    var s: List[V]
    var a: List[V]        # [t * N + w]
    var xi: List[V]

    def __init__(out self) raises:
        var sim = G1MjlabSim.create()
        var zero = V(length=n, fill=0.0)
        for _ in range(100):
            sim.control_step(zero, zero)
        self.s = List[V]()
        self.a = List[V]()
        self.xi = List[V]()
        for w in range(N):
            var s = V()
            for i in range(R.NQ):
                s.append(sim.qpos(i))
            for i in range(R.NV):
                s.append(sim.qvel(i))
            # turned, so that a world-frame and a body-frame quantity differ
            var q = V()
            for k in range(4):
                q.append(s[3 + k] + random_float64(-0.05, 0.05))
            q[3] += random_float64(-1.0, 1.0)
            for k in range(4):
                s[3 + k] = q[k]
            _unit(s)
            for j in range(n):
                s[7 + j] += random_float64(-0.08, 0.08)
                s[R.NQ + 6 + j] = random_float64(-1.0, 1.0)
            for k in range(6):
                s[R.NQ + k] = random_float64(-0.5, 0.5)
            self.s.append(s^)
            var x = V()
            x.append(random_float64(0.3, 1.2))
            for _ in range(n):
                x.append(random_float64(-0.03, 0.03))
            x.append(random_float64(-0.025, 0.025))
            x.append(random_float64(-0.05, 0.05))
            x.append(random_float64(-0.05, 0.05))
            self.xi.append(x^)
        for _ in range(H):
            for w in range(N):
                var a = V()
                for _ in range(n):
                    # a target of 4 action units is the motor's limit at rest
                    a.append(random_float64(-1.0, 1.0) * (6.0 if w % 4 == 3 else 1.0))
                self.a.append(a^)

    def __init__(out self, other: Self):
        self.s = other.s.copy()
        self.a = other.a.copy()
        self.xi = other.xi.copy()


def _unit(mut s: V):
    var m = sqrt(s[3] * s[3] + s[4] * s[4] + s[5] * s[5] + s[6] * s[6])
    for k in range(4):
        s[3 + k] /= m


struct Host(Movable):
    """The CPU simulator as a function (state, actions) -> state, for one
    world's draws."""
    var sim: G1MjlabSim
    var feet: List[Int]
    var com: Int
    var ipos: V

    def __init__(out self, tb: SMTables[DT]) raises:
        self.sim = G1MjlabSim.create()
        self.feet = tb.feet.copy()
        self.com = tb.com_body
        self.ipos = V()
        for c in range(3):
            self.ipos.append(self.sim.body_field(self.com, BODY_IDX_IPOS_X + c))
        # a difference divides the solver's error by its step
        self.sim.env.mf.meta.data[MODEL_META_IDX_SOLVER_ITERATIONS] = 100
        self.sim.env.mf.meta.data[MODEL_META_IDX_SOLVER_TOLERANCE] = 1e-12

    def run(mut self, w: Worlds, world: Int, s0: V, steps: Int, da: List[V], eps: Float64) raises -> V:
        ref x = w.xi[world]
        for g in self.feet:
            self.sim.set_geom_field(g, GEOM_IDX_PRIORITY, 1.0)
            self.sim.set_geom_field(g, GEOM_IDX_FRICTION, x[0])
        for c in range(3):
            self.sim.set_body_field(self.com, BODY_IDX_IPOS_X + c, self.ipos[c] + x[1 + n + c])
        var q = V()
        var v = V()
        for i in range(R.NQ):
            q.append(s0[i])
        for i in range(R.NV):
            v.append(s0[R.NQ + i])
            self.sim.env.d.qacc_warmstart.data[i] = 0
            self.sim.env.d.qacc.data[i] = 0
        self.sim.set_state(q, v)
        var bias = V()
        for j in range(n):
            bias.append(x[1 + j])
        for t in range(steps):
            var a = V()
            for j in range(n):
                a.append(w.a[t * N + world][j] + (eps * da[t][j] if len(da) > 0 else 0.0))
            self.sim.control_step(a, bias)
        var out = V()
        for i in range(R.NQ):
            out.append(self.sim.qpos(i))
        for i in range(R.NV):
            out.append(self.sim.qvel(i))
        return out^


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


def _forward(
    ctx: DeviceContext[], mut dyn: SMG1SimDynamics[N, H], mut st: TensorImpl[DT], mut a: TensorImpl[DT],
    mut xi: TensorImpl[DT], steps: Int,
) raises:
    dyn.begin(ctx, N, steps, tp["gpu"](st), tp["gpu"](xi))
    for t in range(steps):
        dyn.forward(
            ctx, t, tp["gpu"](a).unsafe_offset(t * N * n), tp["gpu"](xi), tp["gpu"](st).unsafe_offset(t * N * D.S),
            tp["gpu"](st).unsafe_offset((t + 1) * N * D.S),
        )


def test_forward(
    ctx: DeviceContext[], tb: SMTables[DT], w: Worlds, mut host: Host, mut dyn: SMG1SimDynamics[N, H], mut tl: Tally
) raises:
    print("[1] the forward step is the training simulator's")
    var rows = w.s.copy()
    for _ in range(H * N):
        rows.append(V(length=D.S, fill=0.0))
    var st = _upload(ctx, rows)
    var a = _upload(ctx, w.a)
    var xi = _upload(ctx, w.xi)
    _forward(ctx, dyn, st, a, xi, H)
    st.download(ctx)

    # the CPU simulator, float64, its solver converged
    var none = List[V]()
    var truth = List[V]()
    for l in range(N):
        truth.append(host.run(w, l, w.s[l], H, none, 0.0))
    var off = V(length=2, fill=0.0)         # the rollouts' last state from it, the training simulator's: largest
    var off_mean = V(length=2, fill=0.0)
    var moved = 0.0
    for own in range(2):        # the rollouts' solver settings, then the training environment's own
        var sim = G1MjlabBatchedSim[N].create(ctx)
        for g in tb.feet:
            sim.set_geom_field_all(ctx, g, GEOM_IDX_PRIORITY, 1.0)
        dyn.env.d.lane_dr.download(ctx)
        for i in range(dyn.env.d.lane_dr.n):
            sim.env.d.lane_dr.data[i] = dyn.env.d.lane_dr.data[i]
        sim.env.d.lane_dr.upload(ctx)
        if own == 0:
            for k in [MODEL_META_IDX_SOLVER_ITERATIONS, MODEL_META_IDX_SOLVER_TOLERANCE]:
                sim.env.mf.meta.data[k] = dyn.env.mf.meta.data[k]
            sim.env.mf.meta.upload_resident(ctx)
        for l in range(N):
            for i in range(R.NQ):
                sim.env.d.qpos.data[l * R.NQ + i] = Scalar[DT](w.s[l][i])
            for i in range(R.NV):
                sim.env.d.qvel.data[l * R.NV + i] = Scalar[DT](w.s[l][R.NQ + i])
        sim.env.d.qpos.upload(ctx)
        sim.env.d.qvel.upload(ctx)
        sim.refresh(ctx)
        var far = 0.0
        for t in range(H):
            sim.control_step(ctx, tp["gpu"](a).unsafe_offset(t * N * n), tp["gpu"](xi).unsafe_offset(1), D.X, 0)
            sim.env.d.qpos.download(ctx)
            sim.env.d.qvel.download(ctx)
            for l in range(N):
                for i in range(D.S):
                    var x = Float64(st.data[((t + 1) * N + l) * D.S + i])
                    var y = Float64(sim.env.d.qpos.data[l * R.NQ + i]) if i < R.NQ else Float64(sim.env.d.qvel.data[l * R.NV + i - R.NQ])
                    var e = abs(x - y)
                    far = max(far, e if e == e else 1e30)
                    moved = max(moved, abs(x - w.s[l][i]))
                    if t == H - 1:
                        var g = abs((x if own == 0 else y) - truth[l][i])
                        off[own] = max(off[own], g)
                        off_mean[own] += g / Float64(N * D.S)
        if own == 0:
            tl.check(far == 0.0, "same solver settings: largest difference over " + String(H) + " steps " + String(far))
        else:
            tl.check(far < BAR_OWN, "its own solver settings: largest difference " + String(far))
    tl.check(
        off[0] < BAR_OWN,
        "against the converged CPU simulator: largest " + String(off[0]) + ", mean " + String(off_mean[0])
        + " (the training simulator's: " + String(off[1]) + ", " + String(off_mean[1]) + ")",
    )
    tl.check(moved > 0.1, "the states moved, by up to " + String(moved))


def test_gradient(
    ctx: DeviceContext[], w: Worlds, mut host: Host, mut dyn: SMG1SimDynamics[N, H], steps: Int, mut tl: Tally
) raises:
    print("[2] the gradient through", steps, "control step(s), against differences of the CPU simulator")
    var rows = w.s.copy()
    for _ in range(H * N):
        rows.append(V(length=D.S, fill=0.0))
    var st = _upload(ctx, rows)
    var a = _upload(ctx, w.a)
    var xi = _upload(ctx, w.xi)
    var cot = _random_rows(N, D.S)
    var gs = _upload(ctx, cot)
    _forward(ctx, dyn, st, a, xi, steps)
    dyn.tape.qfrc.download(ctx)
    var limited = 0
    for i in range(steps * dyn.SUB * N):
        for j in range(n):
            limited += Int(abs(Float64(dyn.tape.qfrc.data[i * R.NV + 6 + j])) >= g1m_effort(j) * 0.999999)
    var ga = List[TensorImpl[DT]]()
    for _ in range(steps):
        ga.append(TensorImpl[DT].alloc_gpu(ctx, N * n))
    var pushes = 0
    for t in range(steps - 1, -1, -1):
        dyn.back(
            ctx, t, tp["gpu"](st).unsafe_offset(t * N * D.S), tp["gpu"](st).unsafe_offset((t + 1) * N * D.S),
            tp["gpu"](gs), tp["gpu"](ga[t]),
        )
        dyn.vjp.stats.download(ctx)
        for l in range(N):
            pushes += Int(dyn.vjp.stats.data[l * 6 + 1])
    gs.download(ctx)
    for t in range(steps):
        ga[t].download(ctx)
    var bad = dyn.refused(ctx)
    tl.check(bad[0] == 0 and bad[1] == 0, "no world refused (" + String(bad[0]) + ", diverged " + String(bad[1]) + ")")
    tl.check(pushes > N and limited > 0, "contacts push (" + String(pushes) + ") and motors are at their limit (" + String(limited) + ")")

    # the friction enters a step only where a foot slides: worlds whose last state moves with it
    var none = List[V]()
    var slide = 0
    var other = Worlds(w)
    for l in range(N):
        other.xi[l][0] *= 1.1
        var x = host.run(w, l, w.s[l], steps, none, 0.0)
        var y = host.run(other, l, w.s[l], steps, none, 0.0)
        var far = 0.0
        for i in range(D.S):
            far = max(far, abs(x[i] - y[i]))
        slide += Int(far > 1e-4)
    tl.check(slide * 2 >= N, "a foot slides in " + String(slide) + " of " + String(N) + " worlds")

    for what in range(2):
        var worst = 0.0
        var kinks = 0
        var dot = 0.0
        var aa = 0.0
        var bb = 0.0
        for l in range(N):
            var da = _random_rows(steps, n)
            var ds = _random_rows(1, D.S)[0].copy()
            var predicted = 0.0
            if what == 0:
                for t in range(steps):
                    for j in range(n):
                        predicted += da[t][j] * Float64(ga[t].data[l * n + j])
            else:
                # along the unit quaternion there is no state: the part of the direction across it
                var along = 0.0
                for k in range(4):
                    along += ds[3 + k] * w.s[l][3 + k]
                for k in range(4):
                    ds[3 + k] -= along * w.s[l][3 + k]
                for i in range(D.S):
                    predicted += ds[i] * Float64(gs.data[l * D.S + i])
            var fd = V()
            var eps = 1e-5
            for _ in range(2):
                var f = V()
                for sign in range(2):
                    var e = eps if sign == 0 else -eps
                    var s0 = w.s[l].copy()
                    if what == 1:
                        for i in range(D.S):
                            s0[i] += e * ds[i]
                        _unit(s0)
                    var s1 = host.run(w, l, s0, steps, da if what == 0 else none, e)
                    var x = 0.0
                    for i in range(D.S):
                        x += cot[l][i] * s1[i]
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
        var name = String("along the actions") if what == 0 else String("along the first state")
        tl.check(
            worst <= BAR, name + ": worst relative difference " + String(worst) + ", cosine over the worlds "
            + String(dot / sqrt(max(aa * bb, 1e-300))),
        )
        tl.check(kinks * 4 <= N, name + ": " + String(kinks) + " of " + String(N) + " worlds at a contact's edge, left out")


def test_wrong_draw(ctx: DeviceContext[], w: Worlds, mut dyn: SMG1SimDynamics[N, H], mut tl: Tally) raises:
    print("[3] a backward pass given another draw")
    var rows = w.s.copy()
    for _ in range(H * N):
        rows.append(V(length=D.S, fill=0.0))
    var st = _upload(ctx, rows)
    var a = _upload(ctx, w.a)
    var xi = _upload(ctx, w.xi)
    for what in range(2):
        var other = w.xi.copy()
        for l in range(N):
            if what == 0:
                other[l][0] = 1.5 - other[l][0]
            else:
                for c in range(3):
                    other[l][1 + n + c] += 0.04
        var xo = _upload(ctx, other)
        _forward(ctx, dyn, st, a, xi, 1)
        dyn.begin(ctx, N, 1, tp["gpu"](st), tp["gpu"](xo))       # the new draw; the tape is kept
        var gs = _upload(ctx, _random_rows(N, D.S))
        var ga = TensorImpl[DT].alloc_gpu(ctx, N * n)
        dyn.back(ctx, 0, tp["gpu"](st), tp["gpu"](st).unsafe_offset(N * D.S), tp["gpu"](gs), tp["gpu"](ga))
        var bad = dyn.refused(ctx)
        gs.download(ctx)
        ga.download(ctx)
        var left = 0
        for l in range(N):
            var zero = True
            for i in range(D.S):
                zero = zero and gs.data[l * D.S + i] == 0
            for j in range(n):
                zero = zero and ga.data[l * n + j] == 0
            left += Int(not zero)
        var name = String("friction") if what == 0 else String("torso offset")
        # a world whose contacts all stick, or that is in the air, has no row that reads the friction
        tl.check(bad[0] >= (N // 2 if what == 0 else N), name + ": " + String(bad[0]) + " of " + String(N) + " worlds refused")
        tl.check(left == N - bad[0], "a refused world leaves no gradient (" + String(left) + " worlds have one)")


def test_refused_midway(ctx: DeviceContext[], w: Worlds, mut dyn: SMG1SimDynamics[N, H], mut tl: Tally) raises:
    print("[5] a substep that cannot be trusted in the middle of the window")
    comptime AT = H // 2
    var rows = w.s.copy()
    for _ in range(H * N):
        rows.append(V(length=D.S, fill=0.0))
    var st = _upload(ctx, rows)
    var a = _upload(ctx, w.a)
    var xi = _upload(ctx, w.xi)
    var cot = _random_rows(N, D.S)
    # fallen at step AT: the worlds 1, 9 of the spoiled 1, 5, 9, 13
    var alive = List[V]()
    for _ in range(H + 1):
        var r = V()
        for l in range(N):
            r.append(0.0 if l % 8 == 1 else 1.0)
        alive.append(r^)
    var survival = _upload(ctx, alive)
    _forward(ctx, dyn, st, a, xi, H)
    _ = dyn.report(ctx, False)                  # the counts from here on
    var ga = List[TensorImpl[DT]]()             # [pass * H + t]
    var gs = List[TensorImpl[DT]]()
    for p in range(2):
        if p == 1:
            dyn.tape.qfrc.download(ctx)
            for l in range(1, N, 4):
                dyn.tape.qfrc.data[((AT * dyn.SUB + 1) * N + l) * R.NV + 6] += 100
            dyn.tape.qfrc.upload_resident(ctx)
        dyn.begin(ctx, N, H, tp["gpu"](st), tp["gpu"](xi))       # the tape is kept
        gs.append(_upload(ctx, cot))
        for _ in range(H):
            ga.append(TensorImpl[DT].alloc_gpu(ctx, N * n))
        for t in range(H - 1, -1, -1):
            dyn.back(
                ctx, t, tp["gpu"](st).unsafe_offset(t * N * D.S), tp["gpu"](st).unsafe_offset((t + 1) * N * D.S),
                tp["gpu"](gs[p]), tp["gpu"](ga[p * H + t]),
            )
        dyn.end(ctx, tp["gpu"](survival))
        gs[p].download(ctx)
        for t in range(H):
            ga[p * H + t].download(ctx)
    dyn.bad.download(ctx)
    dyn.when.download(ctx)
    dyn.tally.download(ctx)
    var marked = 0
    var others = 0          # numbers of the untouched worlds that moved
    var after = 0           # of the spoiled worlds, past the step
    var before = 0          # not 0, at the step or before it
    var alive_before = 0    # numbers the clean pass had there
    var counts = V(length=SM_SIM_TALLY, fill=0.0)
    for l in range(N):
        for k in range(SM_SIM_TALLY):
            counts[k] += Float64(dyn.tally.data[l * SM_SIM_TALLY + k])
        var hit = l % 4 == 1
        marked += Int(hit and dyn.bad.data[l] == SM_SIM_RESIDUAL and dyn.when.data[l] == AT)
        marked += Int(not hit and dyn.bad.data[l] == SM_SIM_OK)
        for i in range(D.S):
            if hit:
                before += Int(gs[1].data[l * D.S + i] != 0)
            else:
                others += Int(gs[1].data[l * D.S + i] != gs[0].data[l * D.S + i])
        for t in range(H):
            for j in range(n):
                var clean = ga[t].data[l * n + j]
                var now = ga[H + t].data[l * n + j]
                if not hit:
                    others += Int(now != clean)
                elif t > AT:
                    after += Int(now != clean)
                else:
                    before += Int(now != 0)
                    alive_before += Int(clean != 0)
    tl.check(marked == N, "the spoiled worlds are refused at their step, and only these (" + String(marked) + " of " + String(N) + " right)")
    tl.check(after == 0, "the steps after it keep their gradient, to the bit (" + String(after) + " numbers differ)")
    tl.check(
        before == 0 and alive_before > 0,
        "the step and those before it have none (" + String(before) + " not 0, the clean pass has " + String(alive_before) + ")",
    )
    tl.check(others == 0, "the other worlds do not change (" + String(others) + " numbers differ)")
    tl.check(
        counts[0] == 2 * N - 4 and counts[2] == 4 and counts[SM_SIM_DEAD] == 2,
        "counted: " + String(counts[0]) + " windows good, " + String(counts[2]) + " for the residual, "
        + String(counts[SM_SIM_DEAD]) + " after a fall",
    )


def test_objective(ctx: DeviceContext[], mut tl: Tally) raises:
    print("[4] the whole objective, along the first action")
    seed(3)
    var sim0 = R.SIM.create()
    var agent = sm_agent[TC](sm_stand_library[R](2, 200, 0.05, sim0.qpos(2)), 2000, False, 0, utd=1.0, warmup=14)
    agent.train(24, 0)
    var ib = agent.start_batch()
    ib.to_device(ctx)
    var tg = SuperMimicTrainer[TG].for_robot(R.SIM.create(), ctx)
    var dyn = sm_g1_sim_dynamics[NI, H](ctx, tg.tables)
    var base = _random_rows(NI, n)
    for l in range(NI):
        for j in range(n):
            base[l][j] *= 0.3
    var a0 = _upload(ctx, base)
    var g_a0 = TensorImpl[DT].alloc_gpu(ctx, NI * n)
    var j_lane = TensorImpl[DT].alloc_gpu(ctx, NI)

    def objective(mut a: TensorImpl[DT], grad: Bool) raises {mut tg, mut ib, mut dyn, mut g_a0, mut j_lane, imm ctx} -> V:
        tg.pol.zero_grad["gpu"](ctx)
        _ = sm_imagine_dyn[TG, NI, "gpu"](
            tg.wm, tg.pol, tg.critic, tg.fnet, False, tg.tables, ib, dyn, 0.98, grad, 0, ctx,
            a0=tp["gpu"](a), g_a0=tp["gpu"](g_a0), j_lane=tp["gpu"](j_lane),
        )
        j_lane.download(ctx)
        var out = V()
        for l in range(NI):
            out.append(Float64(j_lane.data[l]))
        return out^

    _ = objective(a0, True)
    var bad = dyn.refused(ctx)
    tl.check(bad[0] == 0 and bad[1] == 0, "no world refused (" + String(bad[0]) + ", diverged " + String(bad[1]) + ")")
    g_a0.download(ctx)
    var dot = 0.0
    var aa = 0.0
    var bb = 0.0
    var eps = 0.02
    for _ in range(4):
        var da = _random_rows(NI, n)
        var up = base.copy()
        var down = base.copy()
        for l in range(NI):
            for j in range(n):
                up[l][j] += eps * da[l][j]
                down[l][j] -= eps * da[l][j]
        var au = _upload(ctx, up)
        var ad = _upload(ctx, down)
        var ju = objective(au, False)
        var jd = objective(ad, False)
        for l in range(NI):
            # g_a0 is the gradient of -J / (H N)
            var fd = -(ju[l] - jd[l]) / (2.0 * eps) / Float64(H * NI)
            var p = 0.0
            for j in range(n):
                p += da[l][j] * Float64(g_a0.data[l * n + j])
            dot += fd * p
            aa += fd * fd
            bb += p * p
    var cos = dot / sqrt(max(aa * bb, 1e-300))
    var ratio = sqrt(bb / max(aa, 1e-300))
    tl.check(cos >= BAR_OBJECTIVE and abs(ratio - 1.0) < 0.05, "cosine " + String(cos) + ", size ratio " + String(ratio))


def main() raises:
    var ctx = DeviceContext()
    if ctx.api() != "cuda":
        print("SKIP test_supermimic_sim_dynamics: the one-warp backward pass is NVIDIA's")
        return
    var tl = Tally()
    seed(7)
    var sim = R.SIM.create()
    var q0 = V()
    for j in range(n):
        q0.append(R.default_joint_pos(j))
    var tb = sm_tables[DT, R](sim, q0)
    var w = Worlds()
    var host = Host(tb)
    var dyn = sm_g1_sim_dynamics[N, H](ctx, tb)
    test_forward(ctx, tb, w, host, dyn, tl)
    test_gradient(ctx, w, host, dyn, 1, tl)
    test_gradient(ctx, w, host, dyn, H, tl)
    test_wrong_draw(ctx, w, dyn, tl)
    test_refused_midway(ctx, w, dyn, tl)
    test_objective(ctx, tl)
    print(tl.ok, "/", tl.total)
    if tl.ok != tl.total:
        raise Error("test_supermimic_sim_dynamics: " + String(tl.total - tl.ok) + " checks failed")
