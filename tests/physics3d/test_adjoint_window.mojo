"""Several Euler steps of OUR engine, backward, against central differences of
those same steps (float64, host). No reference engine.

    pixi run mojo run -I . tests/physics3d/test_adjoint_window.mojo

`test_adjoint_euler_vs_mujoco` checks one step against MuJoCo, with the
accelerations MuJoCo found. Here the real integrator steps (collision and the
Newton solver included), `EulerVJP` gets the
`Data.qacc_warmstart` it leaves, and the cotangents are carried through WINDOW steps
under one control each: what a training loop does. The loss is a random
direction on the last state.

Twice each: falling from 3 or 4 m, nothing touching; and on the ground, after
some steps to land. The G1 once more in the air, bent so that its parts touch. MEASURED (16 Dec 2026), worst of qpos, qvel and control:

    HalfCheetah, in the air   4.9e-9     on the ground   3.8e-8
    G1, in the air            5.7e-8     on the ground   7.4e-7
    G1, touching itself       7.1e-8

and capsules whose axis is in a box, on their way out of it (28 Dec 2026), from
the start, 10 and 30 steps on: 7.3e-11 and 2.3e-9 at the worst. Seven errors
planted in the terms of that move each give 7e-4 to 0.18.

A component is left out, and counted, when a window moved along it does not
have the same pushing rows at every step: no derivative there. One that is off
by more than 1e-7 is measured again with a step ten times smaller: MuJoCo's
impedance curve has a jump in its second derivative half way, which spoils a
difference taken across it (the G1 lands with a contact 1e-7 m from it, and
the differences reach our value as their step goes to 0).
"""

from std.math import abs
from std.testing import assert_true, TestSuite

from noeira.nn.core.ptr import mptr
from noeira.physics3d.adjoint.actuation import actuation_vjp
from noeira.physics3d.adjoint.euler import EulerVJP
from noeira.physics3d.adjoint.integrate import qpos_to_tangent, tangent_to_qpos
from noeira.physics3d.dynamics.actuation import apply_actions_fields
from noeira.physics3d.fields import Data, Model, DynDims, SpecFields
from noeira.physics3d.gpu.constants import (
    META_IDX_NUM_CONTACTS, MODEL_META_IDX_SOLVER_ITERATIONS,
    MODEL_META_IDX_SOLVER_TOLERANCE,
)
from noeira.physics3d.parser.expander import expand_mjcf
from noeira.physics3d.parser.full_parser import parse_xml_full
from noeira.physics3d.parser.runtime_load import (
    dims_from_flat, build_model_runtime, spec_fields_runtime,
    read_model_source,
)
from noeira.physics3d.studio.stepping import StudioIntegPyr
from tests.physics3d.adjoint_box_scenes import SKEWERS

comptime DT = DType.float64
comptime S = Scalar[DT]
comptime WINDOW = 8
comptime EPS = 1e-6


def _noise(k: Int) -> S:
    """In [-1, 1], the same on every machine."""
    var x = (k * 7919 + 104729) * 1103515245 % 2147483648
    return S(x) / S(1073741824) - 1


struct Sim(Movable):
    var dims: DynDims
    var m: Model[DT, DynDims]
    var d: Data[DT, DynDims, 1]
    var sf: SpecFields[DT, DynDims]
    var step: StudioIntegPyr
    var h: Float64
    var contacts: Int

    def __init__(out self, path: String, xml: String) raises:
        var src = (xml, String("")) if xml else read_model_source(path)
        var fmd = parse_xml_full(expand_mjcf(src[0], src[1]), src[1])
        self.dims = dims_from_flat(fmd, max_contacts=64, nmesh_verts=262144)
        self.m = Model[DT, DynDims](self.dims)
        build_model_runtime[DT](fmd, self.dims, self.m)
        # converged: the G1's file asks for 10 iterations, and what they leave
        # is noise in the differences
        self.m.meta.data[MODEL_META_IDX_SOLVER_ITERATIONS] = 100
        self.m.meta.data[MODEL_META_IDX_SOLVER_TOLERANCE] = 1e-14
        self.sf = spec_fields_runtime[DT](fmd, self.dims, self.m)
        self.d = Data[DT, DynDims, 1](self.dims)
        self.step = StudioIntegPyr(self.dims)
        self.h = fmd.timestep
        self.contacts = 0

    def forward(
        mut self, mut q: List[S], mut v: List[S], u: List[S],
    ) raises -> List[S]:
        """One step in place; the accelerations its solver found."""
        self.load(q, v, u)
        self.step.step["cpu"](self.d, self.m)
        self.contacts += Int(self.d.meta.data[META_IDX_NUM_CONTACTS])
        var acc = List[S]()
        for i in range(len(v)):
            v[i] = self.d.qvel.data[i]
            acc.append(self.d.qacc_warmstart.data[i])
        for i in range(len(q)):
            q[i] = self.d.qpos.data[i]
        return acc^

    def load(mut self, q: List[S], v: List[S], u: List[S]) raises:
        for i in range(len(q)):
            self.d.qpos.data[i] = q[i]
        for i in range(len(v)):
            self.d.qvel.data[i] = v[i]
        var act = List[S](length=1, fill=0)
        var c = List[Float64]()
        for x in u:
            c.append(Float64(x))
        apply_actions_fields[DT](self.sf, self.d, c, act, self.h)


def _moved(mut s: Sim, q: List[S], i: Int, e: S) raises -> List[S]:
    """`q` moved by `e` along dof `i`, to second order: enough for central
    differences, where the second order cancels."""
    var t = List[S](length=s.dims.get_nv(), fill=0)
    t[i] = e
    var dq = List[S](length=len(q), fill=0)
    var qq = q.copy()
    # for a unit quaternion `tangent_to_qpos` is 4 times the velocity's map
    tangent_to_qpos[DT](
        s.dims.get_njoint(), mptr(s.m.joints.data.unsafe_ptr()),
        mptr(qq.unsafe_ptr()), mptr(t.unsafe_ptr()), mptr(dq.unsafe_ptr()),
    )
    _ = t^
    var base = s.dims.get_nq() != s.dims.get_nv()  # a free root: rotations at 3
    for k in range(len(q)):
        qq[k] += dq[k] / 4 if (base and k >= 3 and k < 7) else dq[k]
    return qq^


def _at(p: Int, e: S) -> S:
    """Where a fourth-order central difference looks, and `_weight` what each
    value counts for."""
    return e * S(1 if p == 0 else (-1 if p == 1 else (2 if p == 2 else -2)))


def _weight(p: Int, e: S) -> S:
    return S(8 if p == 0 else (-8 if p == 1 else (-1 if p == 2 else 1))) / (
        12 * e
    )


def _rows(back: EulerVJP[DT, DynDims], mut sig: UInt64):
    """Adds to `sig` which rows pushed in the step `back` last saw."""
    sig = sig * 1000003 + UInt64(back.n_limits)
    for l in back.limits:
        sig = sig * 1000003 + UInt64(2 * l.dof + (1 if l.sign > 0 else 0))
    for c in back.contacts:
        sig = sig * 1000003 + UInt64(16 * (256 * c.a + c.b) + c.active)


def _loss(
    mut s: Sim, mut back: EulerVJP[DT, DynDims], rows: UInt64,
    mut kink: Bool, q0: List[S], v0: List[S], u: List[List[S]], gq: List[S],
    gv: List[S],
) raises -> S:
    var q = q0.copy()
    var v = v0.copy()
    var sig = UInt64(0)
    for t in range(WINDOW):
        var qb = q.copy()
        var vb = v.copy()
        var acc = s.forward(q, v, u[t])
        s.load(qb, vb, u[t])
        back.vjp(s.d, s.m, acc, gv, gv)
        _rows(back, sig)
    if sig != rows:
        kink = True
    var l = S(0)
    for i in range(len(q)):
        l += gq[i] * q[i]
    for i in range(len(v)):
        l += gv[i] * v[i]
    return l


def _fd(
    mut s: Sim, mut back: EulerVJP[DT, DynDims], rows: UInt64,
    q0: List[S], mut v0: List[S], mut u: List[List[S]], gq: List[S],
    gv: List[S], what: Int, i: Int, ours: S, mut kinks: Int, mut again: Int,
) raises -> S:
    """The loss's derivative in dof `i`'s position (`what` -2) or velocity
    (-1), or in control `i` of step `what`. At a kink, `ours`, counted."""
    var out = S(0)
    for e in [S(EPS), S(EPS / 10)]:
        out = 0
        var kink = False
        for p in range(4):
            var x = _at(p, e)
            var l: S
            if what == -2:
                l = _loss(
                    s, back, rows, kink, _moved(s, q0, i, x), v0, u, gq, gv
                )
            elif what == -1:
                var k = v0[i]
                v0[i] = k + x
                l = _loss(s, back, rows, kink, q0, v0, u, gq, gv)
                v0[i] = k
            else:
                var k = u[what][i]
                u[what][i] = k + x
                l = _loss(s, back, rows, kink, q0, v0, u, gq, gv)
                u[what][i] = k
            out += _weight(p, e) * l
        if kink:
            kinks += 1
            return ours
        if abs(out - ours) < S(1e-7) * (abs(ours) + 1):
            return out
        if e == S(EPS):
            again += 1
    return out


def _off(a: List[S], b: List[S]) -> Float64:
    var w = Float64(0)
    var m = Float64(1e-12)
    for i in range(len(b)):
        w = max(w, Float64(abs(a[i] - b[i])))
        m = max(m, Float64(abs(b[i])))
    return w / m


def _run(
    path: String, up: Float64, height: Int, u_scale: Float64, band: Float64,
    land: Int = 0,  # steps taken first, then something must push
    bend: Float64 = 0,  # the joints moved at random: parts touch, in the air
    xml: String = "",  # the model, `path` being then its name
    exits: Bool = False,  # capsules whose axis is in a box must push
) raises:
    var s = Sim(path, xml)
    var back = EulerVJP[DT, DynDims](s.dims)
    var nq = s.dims.get_nq()
    var nv = s.dims.get_nv()
    var nu = s.dims.get_nact()
    var q0 = List[S]()
    var v0 = List[S]()
    var gq = List[S]()
    var gv = List[S]()
    var u = List[List[S]]()
    for i in range(nq):
        q0.append(s.sf.qpos0.data[i])
        gq.append(_noise(1000 + i))
    q0[height] += S(up)
    if bend > 0:
        for i in range(7, nq):
            q0[i] += S(bend) * _noise(500 + i)
    for i in range(nv):
        v0.append(S(0.5) * _noise(i))
        gv.append(_noise(2000 + i))
    for t in range(WINDOW):
        var r = List[S]()
        for i in range(nu):
            r.append(S(u_scale) * _noise(3000 + t * nu + i))
        u.append(r^)

    var still = List[S](length=nu, fill=0)
    for _ in range(land):
        _ = s.forward(q0, v0, still)
    s.contacts = 0

    # forward, keeping what the backward pass needs
    var qs = List[List[S]]()
    var vs = List[List[S]]()
    var accs = List[List[S]]()
    var q = q0.copy()
    var v = v0.copy()
    for t in range(WINDOW):
        qs.append(q.copy())
        vs.append(v.copy())
        accs.append(s.forward(q, v, u[t]))
    assert_true((s.contacts > 0) == (land > 0), "touching, or not touching")

    var rows = UInt64(0)
    for t in range(WINDOW):
        s.load(qs[t], vs[t], u[t])
        back.vjp(s.d, s.m, accs[t], gv, gv)
        _rows(back, rows)
    var kinks = 0
    var again = 0

    # backward
    var b_q = List[S](length=nv, fill=0)
    qpos_to_tangent[DT](
        s.dims.get_njoint(), mptr(s.m.joints.data.unsafe_ptr()),
        mptr(q.unsafe_ptr()), mptr(gq.unsafe_ptr()), mptr(b_q.unsafe_ptr()),
    )
    var b_v = gv.copy()
    var g_u = List[S]()
    var fd_u = List[S]()
    var pushed = 0
    var pairs = 0
    var out = [0, 0]
    var limits = 0
    var residual = S(0)
    for t in range(WINDOW - 1, -1, -1):
        s.load(qs[t], vs[t], u[t])
        back.vjp(s.d, s.m, accs[t], b_q, b_v)
        pushed += back.n_contacts
        for c in back.contacts:
            pairs += Int(c.b > 0)
        limits += back.n_limits
        for i in range(2):
            out[i] += back.exits[i]
        residual = max(residual, back.residual)
        b_q = back.g_q.copy()
        b_v = back.g_v.copy()
        var g = List[S](length=nu, fill=0)
        actuation_vjp[DT](
            s.sf, mptr(qs[t].unsafe_ptr()), mptr(vs[t].unsafe_ptr()),
            mptr(u[t].unsafe_ptr()), mptr(back.g_tau.unsafe_ptr()),
            mptr(b_q.unsafe_ptr()), mptr(b_v.unsafe_ptr()),
            mptr(g.unsafe_ptr()),
        )
        # the first and the last control: the longest way and the shortest
        if t == 0 or t == WINDOW - 1:
            for i in range(nu):
                g_u.append(g[i])
                fd_u.append(
                    _fd(
                        s, back, rows, q0, v0, u, gq, gv, t, i, g[i], kinks,
                        again,
                    )
                )
    var fd_q = List[S]()
    var fd_v = List[S]()
    for i in range(nv):
        fd_q.append(
            _fd(
                s, back, rows, q0, v0, u, gq, gv, -2, i, b_q[i], kinks, again
            )
        )
        fd_v.append(
            _fd(
                s, back, rows, q0, v0, u, gq, gv, -1, i, b_v[i], kinks, again
            )
        )
    var w_q = _off(b_q, fd_q)
    var w_v = _off(b_v, fd_v)
    var w_u = _off(g_u, fd_u)
    print(
        "  ", path, WINDOW, "steps: qpos", w_q, " qvel", w_v, " ctrl", w_u,
        "; pushing:", pushed, "contacts (", pairs, "between two bodies)", limits, "limits; residual", residual,
        "; left out at a kink:", kinks, "measured again:", again, "of",
        2 * nv + 2 * nu,
    )
    if exits:
        print("     axis in the box: out by a face", out[0],
              " across an edge", out[1])
        assert_true(out[0] > 0 and out[1] > 0, "one of the ways out not met")
    assert_true(kinks * 10 <= 2 * nv + 2 * nu, "too many left out")
    assert_true((pushed > 0) == (land > 0), "pushing, or not pushing")
    assert_true(bend == 0 or pairs > 0, "no two bodies touched")
    assert_true(
        w_q < band and w_v < band and w_u < band,
        "the backward pass and the engine's own differences disagree",
    )


def test_half_cheetah() raises:
    _run("noeira/envs/half_cheetah/assets/half_cheetah.xml", 4.0, 1, 0.9, 1e-7)


def test_g1() raises:
    _run(
        "noeira/envs/robots/assets/unitree_g1_mjlab.xml", 3.0, 2, 2.0, 1e-7
    )


def test_half_cheetah_on_the_ground() raises:
    _run(
        "noeira/envs/half_cheetah/assets/half_cheetah.xml", 0.0, 1, 0.9, 1e-6,
        land=40,
    )


def test_g1_on_the_ground() raises:
    _run(
        "noeira/envs/robots/assets/unitree_g1_mjlab.xml", -0.01, 2, 2.0, 5e-6,
        land=20,
    )


def test_g1_touching_itself_in_the_air() raises:
    _run(
        "noeira/envs/robots/assets/unitree_g1_mjlab.xml", 3.0, 2, 2.0, 5e-6,
        land=1, bend=0.6,
    )


def test_capsules_in_boxes() raises:
    """`SKEWERS`, whatever MuJoCo is installed (it has these from 4.1 on)."""
    for land in [1, 10, 30]:
        _run(
            "skewers", 0.0, 0, 0.0, 1e-6, land=land, xml=SKEWERS, exits=True,
        )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
