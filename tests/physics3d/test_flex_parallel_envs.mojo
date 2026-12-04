"""Several cloth environments stepped on several threads give, bit for bit,
what the same environments give stepped one after the other.

Each environment is D0's scene (the SO-101 and a 15x15 towel on the desk,
`d0_fold_ref.py`), with its own `Model`, `Data`, integrator and `FlexWorld`,
driven by D0's script with a small offset per environment so that no two
trajectories are the same. The serial leg steps them in a loop on the main
thread; the parallel leg steps each of them as one task of a `parallelize`
per step, as a batched env does. Nothing is shared between environments
but the engine's code, so the two legs must agree in every bit of every
environment's final `qpos` and `qvel`, and in its Newton iterations.

What it holds: the engine has no state shared between threads on this path.
The scratch pool (`fields/scratch_pool.mojo`) was one free list per process
until it became one per thread; with one per process the parallel leg
corrupts it.

The leg is not vacuous: the tasks must have run on more than one thread
(their `pthread_self` values), and the environments' final states must
differ from one another.

Run: pixi run mojo run -I . tests/physics3d/test_flex_parallel_envs.mojo
"""

from std.ffi import external_call
from std.python import Python
from std.testing import assert_true, TestSuite
from max.algorithm import parallelize

from noeira.physics3d.fields import Model, Data, DynDims
from noeira.physics3d.fields.spec_fields import SpecFields
from noeira.physics3d.types import ConeType
from noeira.physics3d.parser.full_parser import parse_xml_full
from noeira.physics3d.parser.expander import expand_mjcf, flexcomps_of_mjcf
from noeira.physics3d.parser.runtime_load import dims_from_flat, build_model_runtime, spec_fields_runtime
from noeira.physics3d.integrator.euler import EulerIntegrator
from noeira.physics3d.dynamics.actuation import apply_actions_fields
from noeira.physics3d.gpu.constants import META_IDX_SOLVER_ACC_ITER
from noeira.physics3d.flex import FlexWorld, add_flexes

comptime DT = DType.float64
comptime S = Scalar[DT]
comptime NENV = 8
comptime STEPS = 300
comptime Integ = EulerIntegrator[
    DT, DynDims, ConeType.ELLIPTIC, 1, "newton", MAX_CONDIM=3, NOSLIP_ITER=0,
    CRBA_TREEWALK=True, FLEX=FlexWorld[DT], DISCRETE=True,
]


struct D0Env(Movable):
    """One environment: its own model, data, integrator and flex world."""

    var m: Model[DT, DynDims]
    var d: Data[DT, DynDims, 1]
    var integ: Integ
    var sf: SpecFields[DT, DynDims]
    var act: List[S]
    var h: Float64
    var nq: Int
    var nv: Int
    var iters: Int
    var err: Bool

    def __init__(out self, scene: String, q0: List[Float64], nv: Int) raises:
        var flat = expand_mjcf(scene, String("."))
        var fmd = parse_xml_full(flat, String("."))
        var dims = dims_from_flat(fmd, max_contacts=2048, nmesh_verts=20000)
        self.m = Model[DT, DynDims](dims)
        build_model_runtime[DT](fmd, dims, self.m)
        self.sf = spec_fields_runtime[DT](fmd, dims, self.m)
        self.d = Data[DT, DynDims, 1](dims)
        self.integ = Integ(dims)
        var specs = flexcomps_of_mjcf(scene, String("."))
        add_flexes[DT, DynDims](self.integ.flex, specs, fmd, self.m, dims)
        self.act = List[S](length=6, fill=S(0))
        self.h = fmd.timestep
        self.nq = len(q0)
        self.nv = nv
        self.iters = 0
        self.err = False
        for i in range(self.nq):
            self.d.qpos.data[i] = S(q0[i])
        for i in range(self.nv):
            self.d.qvel.data[i] = S(0)

    def step(mut self, ctrl: List[Float64]) raises:
        for i in range(self.nv):
            self.d.qfrc.data[i] = S(0)
        apply_actions_fields[DT](self.sf, self.d, ctrl, self.act, self.h)
        self.integ.flex.apply_passive[DynDims, 1](self.d)
        var it0 = Int(Float64(self.d.meta.data[META_IDX_SOLVER_ACC_ITER]))
        self.integ.step["cpu"](self.d, self.m)
        self.iters += Int(Float64(self.d.meta.data[META_IDX_SOLVER_ACC_ITER])) - it0

    def state(self) -> List[Float64]:
        var out = List[Float64]()
        for i in range(self.nq):
            out.append(Float64(self.d.qpos.data[i]))
        for i in range(self.nv):
            out.append(Float64(self.d.qvel.data[i]))
        return out^


struct Setup(Movable):
    """D0's scene, its initial pose and each environment's controls
    (`ctrls[k][s]`, six joint targets), computed once on the main thread."""

    var scene: String
    var q0: List[Float64]
    var nv: Int
    var ctrls: List[List[List[Float64]]]

    def __init__(out self) raises:
        var sys = Python.import_module("sys")
        sys.path.insert(0, "tests/physics3d")
        var d0r = Python.import_module("d0_fold_ref")
        var mujoco = Python.import_module("mujoco")
        self.scene = String(py=d0r.scene_xml(1e-6, 100))
        var mm = mujoco.MjModel.from_xml_string(self.scene)
        var md = mujoco.MjData(mm)
        var tq = d0r.targets(mm)
        var ts = tq[0]
        var qs = tq[1]
        for j in range(6):
            md.qpos[j] = qs[0][j]
        mujoco.mj_forward(mm, md)
        self.q0 = List[Float64]()
        var ql = md.qpos.tolist()
        for i in range(Int(py=mm.nq)):
            self.q0.append(Float64(py=ql[i]))
        self.nv = Int(py=mm.nv)
        var h = Float64(py=mm.opt.timestep)
        var base = List[List[Float64]]()
        for s in range(STEPS):
            var c = d0r.ctrl(Float64(s) * h, ts, qs)
            var row = List[Float64]()
            for j in range(6):
                row.append(Float64(py=c[j]))
            base.append(row^)
        # environment k: every arm joint's target offset by 3 mrad * k
        self.ctrls = List[List[List[Float64]]]()
        for k in range(NENV):
            var ck = List[List[Float64]]()
            for s in range(STEPS):
                var row = base[s].copy()
                for j in range(5):
                    row[j] += 0.003 * Float64(k)
                ck.append(row^)
            self.ctrls.append(ck^)


def _build(setup: Setup) raises -> List[D0Env]:
    var envs = List[D0Env]()
    for _ in range(NENV):
        envs.append(D0Env(setup.scene, setup.q0, setup.nv))
    return envs^


def _run_serial(setup: Setup) raises -> List[D0Env]:
    var envs = _build(setup)
    for s in range(STEPS):
        for k in range(NENV):
            envs[k].step(setup.ctrls[k][s])
    return envs^


def _run_parallel(setup: Setup, mut threads: List[UInt64]) raises -> List[D0Env]:
    """One `parallelize` per step, one task per environment; each task
    records the thread it ran on."""
    var envs = _build(setup)
    var ep = envs.unsafe_ptr()
    var cp = setup.ctrls.unsafe_ptr()
    threads = List[UInt64](length=NENV * STEPS, fill=UInt64(0))
    var tp = threads.unsafe_ptr()
    for s in range(STEPS):

        def one(k: Int) {imm}:
            tp[unsafe_offset=k * STEPS + s] = external_call["pthread_self", UInt64]()
            try:
                ep[unsafe_offset=k].step(cp[unsafe_offset=k][s])
            except:
                ep[unsafe_offset=k].err = True

        parallelize(one, NENV)
    for k in range(NENV):
        if envs[k].err:
            raise Error("environment " + String(k) + " raised in the parallel leg")
    return envs^


def _same_bits(a: List[Float64], b: List[Float64]) -> Bool:
    if len(a) != len(b):
        return False
    for i in range(len(a)):
        # bit for bit: a NaN or a signed zero would slip through `==`
        if a[i].to_bits() != b[i].to_bits():
            return False
    return True


def test_parallel_envs_equal_serial_envs() raises:
    var setup = Setup()
    var ser = _run_serial(setup)
    var distinct = 0
    for k in range(1, NENV):
        if not _same_bits(ser[k].state(), ser[0].state()):
            distinct += 1
    print("serial: environments whose final state differs from env 0:", distinct, "of", NENV - 1)
    assert_true(distinct == NENV - 1, "the environments must not repeat one another")
    for rnd in range(2):
        var threads = List[UInt64]()
        var par = _run_parallel(setup, threads)
        var nthr = List[UInt64]()
        for t in threads:
            var seen = False
            for u in nthr:
                if u == t:
                    seen = True
            if not seen:
                nthr.append(t)
        var nsame = 0
        for k in range(NENV):
            var ok = _same_bits(par[k].state(), ser[k].state()) and par[k].iters == ser[k].iters
            if ok:
                nsame += 1
            else:
                print("  env", k, "differs: iterations", par[k].iters, "vs", ser[k].iters)
        print("round", rnd, ": threads used", len(nthr), "| environments bit-equal to serial", nsame, "of", NENV)
        assert_true(len(nthr) > 1, "the parallel leg ran on one thread only")
        assert_true(nsame == NENV, "a parallel environment differs from its serial twin")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
