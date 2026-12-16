"""Several Euler steps of OUR engine, backward, against central differences of
those same steps (float64, host). No reference engine.

    pixi run mojo run -I . tests/physics3d/test_adjoint_window.mojo

`test_adjoint_smooth_vs_mujoco` checks one step against MuJoCo, with the
accelerations MuJoCo found. Here the real integrator steps (collision and the
Newton solver included, with nothing for them to do), `EulerVJP` gets the
`Data.qacc` it leaves, and the cotangents are carried through WINDOW steps
under one control each: what a training loop does. The loss is a random
direction on the last state.

The G1 falls from 3 m and HalfCheetah from 4 m, near their reference pose, so
no foot and no joint limit pushes; a step where one did would raise.
"""

from std.math import abs
from std.testing import assert_true, TestSuite

from noeira.nn.core.ptr import mptr
from noeira.physics3d.adjoint.actuation import actuation_vjp
from noeira.physics3d.adjoint.euler import EulerVJP
from noeira.physics3d.adjoint.integrate import qpos_to_tangent, tangent_to_qpos
from noeira.physics3d.dynamics.actuation import apply_actions_fields
from noeira.physics3d.fields import Data, Model, DynDims, SpecFields
from noeira.physics3d.gpu.constants import META_IDX_NUM_CONTACTS
from noeira.physics3d.parser.expander import expand_mjcf
from noeira.physics3d.parser.full_parser import parse_xml_full
from noeira.physics3d.parser.runtime_load import (
    dims_from_flat, build_model_runtime, spec_fields_runtime,
    read_model_source,
)
from noeira.physics3d.studio.stepping import StudioIntegPyr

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

    def __init__(out self, path: String) raises:
        var src = read_model_source(path)
        var fmd = parse_xml_full(expand_mjcf(src[0], src[1]), src[1])
        self.dims = dims_from_flat(fmd, max_contacts=64, nmesh_verts=262144)
        self.m = Model[DT, DynDims](self.dims)
        build_model_runtime[DT](fmd, self.dims, self.m)
        self.sf = spec_fields_runtime[DT](fmd, self.dims, self.m)
        self.d = Data[DT, DynDims, 1](self.dims)
        self.step = StudioIntegPyr(self.dims)
        self.h = fmd.timestep
        self.contacts = 0

    def forward(
        mut self, mut q: List[S], mut v: List[S], u: List[S],
    ) raises -> List[S]:
        """One step in place; the accelerations it applied."""
        self.load(q, v, u)
        self.step.step["cpu"](self.d, self.m)
        self.contacts += Int(self.d.meta.data[META_IDX_NUM_CONTACTS])
        var acc = List[S]()
        for i in range(len(v)):
            v[i] = self.d.qvel.data[i]
            acc.append(self.d.qacc.data[i])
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


def _loss(
    mut s: Sim, q0: List[S], v0: List[S], u: List[List[S]], gq: List[S],
    gv: List[S],
) raises -> S:
    var q = q0.copy()
    var v = v0.copy()
    for t in range(WINDOW):
        _ = s.forward(q, v, u[t])
    var l = S(0)
    for i in range(len(q)):
        l += gq[i] * q[i]
    for i in range(len(v)):
        l += gv[i] * v[i]
    return l


def _off(a: List[S], b: List[S]) -> Float64:
    var w = Float64(0)
    var m = Float64(1e-12)
    for i in range(len(b)):
        w = max(w, Float64(abs(a[i] - b[i])))
        m = max(m, Float64(abs(b[i])))
    return w / m


def _run(
    path: String, up: Float64, height: Int, u_scale: Float64, band: Float64
) raises:
    var s = Sim(path)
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
    for i in range(nv):
        v0.append(S(0.5) * _noise(i))
        gv.append(_noise(2000 + i))
    for t in range(WINDOW):
        var r = List[S]()
        for i in range(nu):
            r.append(S(u_scale) * _noise(3000 + t * nu + i))
        u.append(r^)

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
    assert_true(s.contacts == 0, "the robot touched something")

    # backward
    var b_q = List[S](length=nv, fill=0)
    qpos_to_tangent[DT](
        s.dims.get_njoint(), mptr(s.m.joints.data.unsafe_ptr()),
        mptr(q.unsafe_ptr()), mptr(gq.unsafe_ptr()), mptr(b_q.unsafe_ptr()),
    )
    var b_v = gv.copy()
    var g_u = List[S]()
    var fd_u = List[S]()
    for t in range(WINDOW - 1, -1, -1):
        s.load(qs[t], vs[t], u[t])
        back.vjp(s.d, s.m, accs[t], b_q, b_v)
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
                var k = u[t][i]
                u[t][i] = k + EPS
                var a = _loss(s, q0, v0, u, gq, gv)
                u[t][i] = k - EPS
                var b = _loss(s, q0, v0, u, gq, gv)
                u[t][i] = k
                fd_u.append((a - b) / (2 * EPS))
    var fd_q = List[S]()
    var fd_v = List[S]()
    for i in range(nv):
        var a = _loss(s, _moved(s, q0, i, EPS), v0, u, gq, gv)
        var b = _loss(s, _moved(s, q0, i, -EPS), v0, u, gq, gv)
        fd_q.append((a - b) / (2 * EPS))
        var k = v0[i]
        v0[i] = k + EPS
        a = _loss(s, q0, v0, u, gq, gv)
        v0[i] = k - EPS
        b = _loss(s, q0, v0, u, gq, gv)
        v0[i] = k
        fd_v.append((a - b) / (2 * EPS))
    var w_q = _off(b_q, fd_q)
    var w_v = _off(b_v, fd_v)
    var w_u = _off(g_u, fd_u)
    print(
        "  ", path, WINDOW, "steps: qpos", w_q, " qvel", w_v, " ctrl", w_u
    )
    assert_true(s.contacts == 0, "the robot touched something")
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


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
