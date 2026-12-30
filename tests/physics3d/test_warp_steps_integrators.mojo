"""Whole steps of the Euler and RK4 integrators on the one-warp route, against
the same integrator on the CPU, in whatever forms the build asks for
(`noeira/physics3d/gpu/warp_steps.mojo`).

The kernels have their own gates. This one holds the WIRING of the packed
mass matrix: who writes it, who is told, and the damped solve at the end of an
Euler step (`eulerdamp_warp`), which no other file launches from `step`.

  - Walker2D (Euler here, every joint damped or not), the G1 of mjlab as it is
    (no damping: the step ends without a second solve) and with a damping on
    every third joint, the G1 and its box on the elliptic cone, the Ant (RK4).

Four worlds each, with contacts, six steps. Compared: `qpos` and `qvel`, each
world over its largest value (at least 1). The CPU runs in float32 too: both
round, and a contact amplifies it, which is what the bar allows.

Checked on every run, so that the comparison is of what it says:
  - THE ROUTE: `scratch.L` keeps the 777 put there before the steps;
  - THE FORM OF `M`: its last word is NaN when the build packs it
    (`WARP_MPACK`), and a number when it does not;
  - every world has a contact, and moves by more than 20 times the bar;
  - the damping matters: without it the G1's answer is another.

NVIDIA; or Metal, with the route switched on there (`-D WARP_ON_METAL=1`).

Run: pixi run -e nvidia mojo build -I . [-D WARP_MPACK=0 ...] \\
         tests/physics3d/test_warp_steps_integrators.mojo -o /tmp/t && /tmp/t
"""

from std.math import abs, sqrt
from std.sys import get_defined_int
from max.gpu.host import DeviceContext

from noeira.physics3d.fields import Data, Model
from noeira.physics3d.types import ConeType
from noeira.physics3d.joint_types import JNT_HINGE, JNT_SLIDE, JNT_FREE
from noeira.physics3d.model.model_def import ModelDefLike
from noeira.physics3d.model.model_dims import ModelDims
from noeira.physics3d.integrator.euler import EulerIntegrator
from noeira.physics3d.integrator.rk4 import RK4Integrator
from noeira.physics3d.solver.newton_solve import newton_warp_live, newton_warp_takes
from noeira.physics3d.gpu.warp_steps import (
    WARP_CRBA, WARP_MPACK, WARP_CHOL_BCAST, WARP_CON_ROWS, WARP_HESS_SCHED,
    WARP_SOLVE_BCAST,
    WARP_LS_REGS,
)
from noeira.physics3d.gpu.constants import (
    METADATA_SIZE,
    META_IDX_NUM_CONTACTS,
    MODEL_JOINT_SIZE,
    JOINT_IDX_TYPE,
    JOINT_IDX_QPOS_ADR,
    JOINT_IDX_DAMPING,
    JOINT_IDX_RANGE_MIN,
    JOINT_IDX_RANGE_MAX,
)
from noeira.envs.walker2d.walker2d_xml import Walker2dModel
from noeira.envs.ant.ant_xml import AntModel
from noeira.envs.robots.unitree_g1_mjlab_box_xml import UnitreeG1MjlabBoxModel
from noeira.envs.robots.unitree_g1_mjlab_xml import UnitreeG1MjlabModel
from noeira.envs.robots.unitree_g1_mjlab_config import UnitreeG1MjlabConfig

comptime DT = DType.float32
comptime B = 4
comptime STEPS = 6
# Measured on an Apple GPU (2026-12-16), switches on and off: 7e-7 on `qpos`,
# 5.6e-6 on `qvel` (Walker2D).
comptime BAR = 5e-5
comptime ONE_CASE: Int = get_defined_int["CASE", -1]()


def _case[
    MODEL: ModelDefLike, NMV: Int, NHF: Int, NMT: Int, CONE: Int, CONDIM: Int,
    RK4: Bool,
](
    ctx: DeviceContext[], name: String, root_z: Float64, amp: Float64,
    damping: Float64, box_z: Float64 = 0.0,
) raises -> List[Float64]:
    """Returns the device's `qvel`."""
    comptime MD = ModelDims[
        MODEL, nmesh_verts=NMV, nhfield_data=NHF, nmesh_tri=NMT
    ]
    comptime NV = MD.NV
    comptime NQ = MD.NQ
    comptime E = EulerIntegrator[
        DT, MD, CONE, B, "newton", True, True, MAX_CONDIM=CONDIM
    ]
    comptime R = RK4Integrator[
        DT, MD, CONE, B, "newton", True, True, MAX_CONDIM=CONDIM
    ]
    var mf = Model[DT, MD]()
    MODEL.init_fields[DT](ctx, mf)
    if damping >= 0:
        for j in range(MD.NJOINT):
            mf.joints.data[j * MODEL_JOINT_SIZE + JOINT_IDX_DAMPING] = Scalar[
                DT
            ](damping if j % 3 == 1 else 0.0)
        mf.joints.upload(ctx)
    if not newton_warp_takes(mf):
        raise Error(name + ": the model is not on the one-warp route")
    var free_root = Int(mf.joints.data[JOINT_IDX_TYPE]) == JNT_FREE
    var g = Data[DT, MD, B]()
    var h = Data[DT, MD, B]()
    for w in range(B):
        for i in range(NQ):
            g.qpos.data[w * NQ + i] = 0
        for j in range(MD.NJOINT):
            var jo = j * MODEL_JOINT_SIZE
            var t = Int(mf.joints.data[jo + JOINT_IDX_TYPE])
            var o = w * NQ + Int(mf.joints.data[jo + JOINT_IDX_QPOS_ADR])
            if t == JNT_FREE:
                var x = 0.04 * Float64(w)
                var y = -0.03 * Float64(w)
                var n = sqrt(1.0 + x * x + y * y)
                g.qpos.data[o] = 0.25 if j > 0 else 0.0
                g.qpos.data[o + 2] = Scalar[DT](box_z if j > 0 else root_z)
                g.qpos.data[o + 3] = Scalar[DT](1.0 / n)
                g.qpos.data[o + 4] = Scalar[DT](x / n) if j == 0 else 0
                g.qpos.data[o + 5] = Scalar[DT](y / n) if j == 0 else 0
                g.qpos.data[o + 6] = 0 if j == 0 else Scalar[DT](x / n)
                if j > 0:
                    g.qpos.data[o + 3] = Scalar[DT](1.0 / sqrt(1.0 + x * x))
                    g.qpos.data[o + 6] = Scalar[DT](x / sqrt(1.0 + x * x))
            elif t == JNT_HINGE or t == JNT_SLIDE:
                if not free_root and j < 3:
                    if j == 1:
                        g.qpos.data[o] = Scalar[DT](root_z)
                    continue
                var q = amp * Float64(w + 1) / 4.0 * Float64((w * 7 + j * 5) % 11 - 5) / 5.0
                var lo = Float64(mf.joints.data[jo + JOINT_IDX_RANGE_MIN])
                var hi = Float64(mf.joints.data[jo + JOINT_IDX_RANGE_MAX])
                if lo >= -1e9 and hi <= 1e9:
                    q = max(min(q, hi - 0.02), lo + 0.02)
                g.qpos.data[o] = Scalar[DT](q)
        for i in range(NV):
            g.qvel.data[w * NV + i] = Scalar[DT](Float64((w * 7 + i * 5) % 7 - 3) / 5.0)
            g.qfrc.data[w * NV + i] = Scalar[DT](Float64((w * 13 + i * 9) % 9 - 4) / 2.0)
            g.qacc_warmstart.data[w * NV + i] = 0
    for i in range(B * NQ):
        h.qpos.data[i] = g.qpos.data[i]
    for i in range(B * NV):
        h.qvel.data[i] = g.qvel.data[i]
        h.qfrc.data[i] = g.qfrc.data[i]
        h.qacc_warmstart.data[i] = 0
    var q0 = List[Float64]()
    for i in range(B * NQ):
        q0.append(Float64(g.qpos.data[i]))
    g.upload_all(ctx)

    var routed = True
    var last: Scalar[DT]
    var contacts = List[Int]()
    for _ in range(B):
        contacts.append(0)

    comptime if RK4:
        var gi = R()
        for i in range(gi.scratch.L.n):
            gi.scratch.L.data[i] = 777
        gi.prepare_gpu(ctx)
        var ci = R()
        for _ in range(STEPS):
            gi.step["gpu"](g, mf, ctx)
            ci.step["cpu"](h, mf)
            for w in range(B):
                contacts[w] += Int(h.meta.data[w * METADATA_SIZE + META_IDX_NUM_CONTACTS])
        gi.scratch.L.download(ctx)
        gi.scratch.M.download(ctx)
        for i in range(gi.scratch.L.n):
            routed = routed and gi.scratch.L.data[i] == 777
        last = gi.scratch.M.data[NV * NV - 1]
    else:
        var gi = E()
        for i in range(gi.scratch.L.n):
            gi.scratch.L.data[i] = 777
        gi.prepare_gpu(ctx)
        var ci = E()
        for _ in range(STEPS):
            gi.step["gpu"](g, mf, ctx)
            ci.step["cpu"](h, mf)
            for w in range(B):
                contacts[w] += Int(h.meta.data[w * METADATA_SIZE + META_IDX_NUM_CONTACTS])
        gi.scratch.L.download(ctx)
        gi.scratch.M.download(ctx)
        for i in range(gi.scratch.L.n):
            routed = routed and gi.scratch.L.data[i] == 777
        last = gi.scratch.M.data[NV * NV - 1]
    if not routed:
        raise Error(name + ": the step formed the factor of `M`: not the one-warp route")
    if (last != last) != WARP_MPACK:
        raise Error(name + ": `M`'s last word is " + String(last) + " and WARP_MPACK is " + String(WARP_MPACK))
    g.qpos.download(ctx)
    g.qvel.download(ctx)
    var out = List[Float64]()
    var ep = Float64(0)
    var ev = Float64(0)
    var least = Float64(1e30)
    for w in range(B):
        if contacts[w] == 0:
            raise Error(name + ": world " + String(w) + " never touches anything")
        var bq = Float64(1)
        var bv = Float64(1)
        var dq = Float64(0)
        var dv = Float64(0)
        var mv = Float64(0)
        for i in range(w * NQ, (w + 1) * NQ):
            var r = Float64(h.qpos.data[i])
            bq = max(bq, abs(r))
            mv = max(mv, abs(r - q0[i]))
            var e = abs(Float64(g.qpos.data[i]) - r)
            dq = max(dq, e if e == e else 1e30)
        for i in range(w * NV, (w + 1) * NV):
            var r = Float64(h.qvel.data[i])
            bv = max(bv, abs(r))
            var e = abs(Float64(g.qvel.data[i]) - r)
            dv = max(dv, e if e == e else 1e30)
            out.append(Float64(g.qvel.data[i]))
        ep = max(ep, dq / bq)
        ev = max(ev, dv / bv)
        least = min(least, mv)
    print("  ", name, "nv", NV, " qpos", ep, " qvel", ev, " (bar", BAR, "; contacts", contacts[0],
        contacts[1], contacts[2], contacts[3], "in", STEPS, "steps, least motion", least, ")")
    if least < 20 * BAR:
        raise Error(name + ": a world hardly moves")
    if ep > BAR or ev > BAR:
        raise Error(name + ": the device's steps are not the CPU's")
    return out^


def main() raises:
    if not newton_warp_live():
        print("SKIP test_warp_steps_integrators: the one-warp route is off here (Metal: -D WARP_ON_METAL=1)")
        return
    print("forms: CRBA", WARP_CRBA, "MPACK", WARP_MPACK, "CHOL_BCAST", WARP_CHOL_BCAST,
        "SOLVE_BCAST", WARP_SOLVE_BCAST, "CON_ROWS",
        WARP_CON_ROWS, "HESS_SCHED", WARP_HESS_SCHED, "LS_REGS", WARP_LS_REGS)
    var ctx = DeviceContext()
    comptime PYR = ConeType.PYRAMIDAL
    comptime G = UnitreeG1MjlabConfig
    comptime if ONE_CASE < 0 or ONE_CASE == 0:
        _ = _case[Walker2dModel, 0, 0, 0, PYR, 3, False](ctx, "Walker2D", 1.10, 0.25, -1.0)
        _ = _case[AntModel, 0, 0, 0, PYR, 3, True](ctx, "Ant, RK4", 0.30, 0.3, -1.0)
    comptime if ONE_CASE < 0 or ONE_CASE == 1:
        var a = _case[
            UnitreeG1MjlabModel, G.NMESH_VERTS, G.NHFIELD_DATA, G.NMESH_TRI, PYR, 3, False
        ](ctx, "G1", 0.76, 0.5, 0.0)
        var b = _case[
            UnitreeG1MjlabModel, G.NMESH_VERTS, G.NHFIELD_DATA, G.NMESH_TRI, PYR, 3, False
        ](ctx, "G1, damped joints", 0.76, 0.5, 2.0)
        var apart = Float64(0)
        for i in range(len(a)):
            apart = max(apart, abs(a[i] - b[i]))
        print("  the damping moves a velocity by", apart)
        if apart < 0.05:
            raise Error("the damping does not matter: the second solve is not tested")
    comptime if ONE_CASE < 0 or ONE_CASE == 2:
        _ = _case[
            UnitreeG1MjlabBoxModel, G.NMESH_VERTS, G.NHFIELD_DATA, G.NMESH_TRI,
            ConeType.ELLIPTIC, 4, False,
        ](ctx, "G1 and box", 0.76, 0.5, 2.0, box_z=0.1795)
    print("test_warp_steps_integrators: ALL PASS")
