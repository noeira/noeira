"""D0's towel fold with the SO-101, as a reference for `test_d0_fold_vs_mujoco`.

The scene is the rig's arm (`so_arm101_tower.xml`, box jaws) with a 14 cm
towel (`<flexcomp dim="2">`, 15 x 15 vertices, laid on the diagonal) on the
desk; the script pinches the near corner, lifts it, carries it over the fold
line and lays it on the far corner, then opens and retreats. The arm follows
joint targets interpolated between IK solutions of task-space waypoints
(damped least squares on the five arm joints, seeded by the previous
solution), computed here with MuJoCo once; the test feeds the same targets
to MuJoCo and to this engine every step.

`scene_xml(tolerance, iterations)` returns the MJCF; `targets(m)` the
waypoint times and joint targets (6 columns: 5 arm joints, then the jaw);
`ctrl(t, ts, qs)` the interpolated targets at time t.

Other towels (G6a's cases): `scene_xml(..., n=, side=, m=)` lays a square
towel of that side as an n x m grid (m = n by default; the spacings
side / (n - 1) and side / (m - 1)), and `targets(model, side=side)` folds
it. A finer, coarser or uneven grid of D0's 14 cm towel replays D0's fold.
`radius=` is the flex's (D0's 2 mm by default). Two triangles that share no
vertex are as close as about 0.7 spacing on a flat grid, so past 2 radii
apart (spacing under about 5.7 mm at 2 mm: a 14 cm towel from 26x26) the
flat towel touches itself everywhere; G6c's 32x32 and 40x40 take 1.2 mm.
`pin="i0 j0 i1 j1"` pins the grid's vertices in that range to the world
(`<pin gridrange>`, G6e): `PIN_FAR` is the four at the far corner (grid
(14, 0) at 15x15, the vertex of greatest x), which never touch the desk.
`factors=(young, thickness, damping, mass, friction[, size])` scales the
towel's Young's modulus, thickness, damping, mass, slide friction and
size (G6b's `TowelParams`; size scales the grid's spacings as the scene
writes them (`%g`: 0.14 / 9 is 0.0155556), so the towel's
side is `side * size` about the same centre, and `targets(side=side *
size)` folds it): each value is D0's (`YOUNG`, ...) times its factor, written
as its shortest round-trip digits in scientific notation (`_sci`). (The
engine's `_parse_float` used to count a fraction's leading zeros among
its 17 digits, so `repr`'s 0.00037499999999999995 parsed 2.7e-13 off; it
returns the nearest double since 77ffb80b0.)
`second="n2 side2"` lays a second towel on the first (G6e3: several
shells): n2 x n2 vertices, side2 metres, on the same centre and diagonal,
`SECOND_DZ` above the first (a fall of 0.5 mm onto it), of the same
material (its mass D0's times its area's ratio). `second="n2 side2 b"`
gives it another material (`SECOND_MATERIALS["b"]`: its friction, solref,
solimp, radius, damping, Young's modulus, thickness and mass all D0's
others), 0.5 mm above the first at the two radii; "c" is "b" at contact
priority 1 (its friction, not the larger, against the desk, the jaws and
the first towel). With `factors` both towels take them (each its own
values times the factors, its spacing times the size, about its centre).
"""
import os
import numpy as np
import mujoco

_HERE = os.path.dirname(os.path.abspath(__file__))
_ASSETS = os.path.normpath(os.path.join(_HERE, "..", "..", "noeira", "envs", "robots", "assets"))

# the demo's settings (D0, `demo_fold.py`)
SIDE, N, CX = 0.14, 15, 0.24
T_CLOSE, T_LIFT, T_HOLD, T_ARC, T_DOWN, T_OPEN, T_WAIT, T_END = 2.2, 3.0, 5.0, 8.0, 8.6, 9.1, 9.6, 10.6
PINCH = np.array([-0.0311, 0.0, -0.0363])   # pinch point in the gripper frame, from grasp_center
ARM_NQ = 5
# the towel's physical values (D0's)
YOUNG, THICKNESS, DAMPING, MASS, FRICTION = 1e6, 3e-4, 0.01, 0.0075, 0.3
PIN_FAR = "13 0 14 1"
SECOND_DZ = 0.0045  # the second towel's height above the first (two radii + 0.5 mm at D0's radius)
# the second towel's other materials (`second="n2 side2 b"`): each value a
# multiple of D0's by a power of two or a small one, so its products with
# `factors` are D0's kind
SECOND_MATERIALS = {
    "b": dict(friction=0.6, solref="0.02 1", solimp=".9 .95 .001", radius=0.0015, damping=0.02, young=5e5,
              thickness=4e-4, mass=2.0, priority=0),
    "c": dict(friction=0.6, solref="0.02 1", solimp=".9 .95 .001", radius=0.0015, damping=0.02, young=5e5,
              thickness=4e-4, mass=2.0, priority=1),
}


def _sci(x):
    """x's shortest round-trip digits, as d.ddde-NN (no leading zeros)."""
    return np.format_float_scientific(x, unique=True, trim='-')


def scene_xml(tolerance=1e-6, iterations=100, timestep=0.002, n=N, side=SIDE, m=None, radius=0.002, factors=None,
              pin=None, second=None):
    s = open(os.path.join(_ASSETS, "so_arm101_tower.xml")).read()
    for g in ("fixed_finger_tip", "fixed_finger_base", "moving_jaw_tip", "moving_jaw_mid"):
        old = 'name="%s"' % g
        assert s.count(old) == 1
        s = s.replace(old, old + ' friction="1"')
    s = s.replace('meshdir="so_arm101"', 'meshdir="%s"' % os.path.join(_ASSETS, "so_arm101"))
    old = '<option cone="elliptic" impratio="10"/>'
    assert s.count(old) == 1
    s = s.replace(old, '<option cone="elliptic" impratio="10" integrator="discrete" solver="Newton" timestep="%g" '
                       'tolerance="%g" iterations="%d"/>\n  <size memory="200M"/>' % (timestep, tolerance, iterations))
    # written as D0's `scene.py` writes them (`%g`): the towel D0 measured
    m = n if m is None else m
    sx, sy = side / (n - 1), side / (m - 1)
    flex = '''
    <geom name="desk" type="plane" size="1 1 0.05" pos="0 0 0" friction="0.5"/>
    <flexcomp name="towel" type="grid" dim="2" count="%d %d 1" spacing="%g %g %g"
              pos="%g 0 0.004" radius="%g" mass="0.0075" euler="0 0 %g">
      <contact condim="3" friction="0.3" solref="0.01 1" solimp=".95 .99 .0001" selfcollide="auto"/>
      <edge equality="false"/>
      <elasticity young="1e6" poisson="0.3" thickness="3e-4" elastic2d="both" damping="0.01"/>
    </flexcomp>
''' % (n, m, sx, sy, sx, CX, radius, np.pi / 4)
    fs, fy, ft, fd, fm, ff = 1.0, 1.0, 1.0, 1.0, 1.0, 1.0
    if factors is not None:
        fs = float(factors[5]) if len(factors) > 5 else 1.0
        fy, ft, fd, fm, ff = (float(x) for x in factors[:5])
        if fs != 1.0:
            # the spacing as the scene writes it (`%g`), times the size: the
            # engine scales the parsed one (0.14 / 9 is written 0.0155556)
            old = 'spacing="%g %g %g"' % (sx, sy, sx)
            assert flex.count(old) == 1, old
            sxg, syg = float('%g' % sx), float('%g' % sy)
            flex = flex.replace(old, 'spacing="%s %s %s"' % (_sci(sxg * fs), _sci(syg * fs), _sci(sxg * fs)))
        for old, new in (('mass="0.0075"', 'mass="%s"' % _sci(MASS * fm)),
                         ('friction="0.3"', 'friction="%s"' % _sci(FRICTION * ff)),
                         ('young="1e6"', 'young="%s"' % _sci(YOUNG * fy)),
                         ('thickness="3e-4"', 'thickness="%s"' % _sci(THICKNESS * ft)),
                         ('damping="0.01"', 'damping="%s"' % _sci(DAMPING * fd))):
            assert flex.count(old) == 1, old
            flex = flex.replace(old, new)
    if pin:  # None or "": no pin
        old = '    </flexcomp>'
        assert flex.count(old) == 1
        flex = flex.replace(old, '      <pin gridrange="%s"/>\n' % pin + old)
    if second:  # None or "": one towel
        sw = second.split()
        n2, side2 = int(sw[0]), float(sw[1])
        sp2 = side2 / (n2 - 1)
        mass2 = MASS * (side2 / side) ** 2
        if len(sw) == 2:
            flex2 = '''    <flexcomp name="towel2" type="grid" dim="2" count="%d %d 1" spacing="%g %g %g"
              pos="%g 0 %g" radius="%g" mass="%s" euler="0 0 %g">
      <contact condim="3" friction="0.3" solref="0.01 1" solimp=".95 .99 .0001" selfcollide="auto"/>
      <edge equality="false"/>
      <elasticity young="1e6" poisson="0.3" thickness="3e-4" elastic2d="both" damping="0.01"/>
    </flexcomp>
''' % (n2, n2, sp2, sp2, sp2, CX, 0.004 + SECOND_DZ, radius, _sci(mass2), np.pi / 4)
            if factors is not None:
                if fs != 1.0:
                    old = 'spacing="%g %g %g"' % (sp2, sp2, sp2)
                    assert flex2.count(old) == 1, old
                    flex2 = flex2.replace(old, 'spacing="%s %s %s"' % ((_sci(float('%g' % sp2) * fs),) * 3))
                for old, new in (('mass="%s"' % _sci(mass2), 'mass="%s"' % _sci(mass2 * fm)),
                                 ('friction="0.3"', 'friction="%s"' % _sci(FRICTION * ff)),
                                 ('young="1e6"', 'young="%s"' % _sci(YOUNG * fy)),
                                 ('thickness="3e-4"', 'thickness="%s"' % _sci(THICKNESS * ft)),
                                 ('damping="0.01"', 'damping="%s"' % _sci(DAMPING * fd))):
                    assert flex2.count(old) == 1, old
                    flex2 = flex2.replace(old, new)
        else:
            mt = SECOND_MATERIALS[sw[2]]
            r2 = mt["radius"]
            flex2 = '''    <flexcomp name="towel2" type="grid" dim="2" count="%d %d 1" spacing="%s %s %s"
              pos="%g 0 %g" radius="%g" mass="%s" euler="0 0 %g">
      <contact condim="3" friction="%s" solref="%s" solimp="%s" priority="%d" selfcollide="auto"/>
      <edge equality="false"/>
      <elasticity young="%s" poisson="0.3" thickness="%s" elastic2d="both" damping="%s"/>
    </flexcomp>
''' % (n2, n2, _sci(sp2 * fs), _sci(sp2 * fs), _sci(sp2 * fs), CX, 0.004 + radius + r2 + 0.0005, r2,
       _sci(mass2 * mt["mass"] * fm), np.pi / 4, _sci(mt["friction"] * ff), mt["solref"], mt["solimp"],
       mt["priority"], _sci(mt["young"] * fy), _sci(mt["thickness"] * ft), _sci(mt["damping"] * fd))
        flex += flex2
    old = '    <body name="target" mocap="true"'
    assert s.count(old) == 1
    return s.replace(old, flex + old)


def _rot_target(approach, closing):
    z = -np.asarray(approach, float); z /= np.linalg.norm(z)
    x = np.asarray(closing, float); x = x - z * (x @ z); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z], axis=1)


def _ik(m, dk, pos, R, q0, iters=200, w_rot=0.05, damp=1e-3):
    sid = m.site("grasp_center").id
    bid = m.site_bodyid[sid]
    q = np.array(q0, float)
    jp = np.zeros((3, m.nv)); jr = np.zeros((3, m.nv))
    lo = m.jnt_range[:ARM_NQ, 0]; hi = m.jnt_range[:ARM_NQ, 1]
    for _ in range(iters):
        dk.qpos[:ARM_NQ] = q
        mujoco.mj_kinematics(m, dk); mujoco.mj_comPos(m, dk)
        mujoco.mj_jacSite(m, dk, jp, jr, sid)
        ep = pos - dk.site_xpos[sid]
        Re = R @ dk.xmat[bid].reshape(3, 3).T
        qe = np.zeros(4); mujoco.mju_mat2Quat(qe, Re.flatten())
        er = np.zeros(3); mujoco.mju_quat2Vel(er, qe, 1.0)
        e = np.concatenate([ep, w_rot * er])
        J = np.concatenate([jp[:, :ARM_NQ], w_rot * jr[:, :ARM_NQ]])
        q = np.clip(q + J.T @ np.linalg.solve(J @ J.T + damp * np.eye(6), e), lo, hi)
        if np.linalg.norm(ep) < 1e-5 and np.linalg.norm(er) < 1e-3:
            break
    return q


def _pose(P, tilt_deg):
    a = np.deg2rad(tilt_deg)
    ex = np.array([np.cos(a), 0, np.sin(a)])
    ez = np.array([-np.sin(a), 0, np.cos(a)])
    gc = np.asarray(P, float) - (PINCH[0] * ex + PINCH[2] * ez)
    return gc, -ez, ex


def targets(m, clear=0.001, outside=0.025, lift=0.04, jaw_open=0.9, jaw_closed=-0.17, arc_k=0.8,
            tilt_end=20, end_z=0.012, side=SIDE):
    """The waypoints of D0's second script (`foldtask2.fold`, corner pinched
    and folded away from the base), as joint targets."""
    half = side / np.sqrt(2)
    near = CX - half
    P0 = np.array([near - outside, 0, clear])
    wp = []

    def add(t, P, tilt, jaw):
        gc, ap, c = _pose(P, tilt)
        wp.append((t, gc, ap, c, jaw))
    add(0.0, P0 + (0, 0, 0.04), 0, jaw_open)
    add(0.4, P0 + (0, 0, 0.04), 0, jaw_open)
    add(1.2, P0, 0, jaw_open)
    add(1.4, P0, 0, jaw_open)
    add(T_CLOSE, P0, 0, jaw_closed)
    add(T_CLOSE + 0.2, P0, 0, jaw_closed)
    add(T_LIFT, P0 + (0, 0, lift), 0, jaw_closed)
    add(T_HOLD, P0 + (0, 0, lift), 0, jaw_closed)
    r = half + outside
    phi0 = np.arcsin(min(1.0, lift / (arc_k * r)))
    for i in range(1, 7):
        phi = phi0 + (np.pi - phi0) * i / 6
        P = np.array([CX - r * np.cos(phi), 0, max(arc_k * r * np.sin(phi), end_z + clear)])
        add(T_HOLD + (T_ARC - T_HOLD) * i / 6, P, tilt_end * i / 6, jaw_closed)
    Pe = np.array([CX + r, 0, end_z + clear])
    add(T_DOWN, Pe, tilt_end, jaw_closed)
    add(T_OPEN, Pe, tilt_end, jaw_open)
    add(T_WAIT, Pe, tilt_end, jaw_open)
    add(T_WAIT + 0.4, Pe, tilt_end, jaw_open)
    add(T_END - 0.2, Pe + (0, 0, 0.05), tilt_end, jaw_open)
    add(T_END, Pe + (0, 0, 0.05), tilt_end, jaw_open)
    dk = mujoco.MjData(m)
    q = np.array([0, -1.2, 1.2, 0.8, 0.0])
    qs = []
    for (t, p, a, c, jaw) in wp:
        q = _ik(m, dk, p, _rot_target(a, c), q)
        qs.append(np.concatenate([q, [jaw]]))
    return np.array([w[0] for w in wp]), np.array(qs)


def ctrl(t, ts, qs):
    return [float(np.interp(t, ts, qs[:, j])) for j in range(6)]


def metrics(m, v0, v1):
    """D0's fold metrics: the far half stays, the near half lands on its
    mirror image about the fold line x = CX (means, in metres)."""
    moved = v0[:, 0] < CX - 1e-6; kept = v0[:, 0] > CX + 1e-6
    stay = np.linalg.norm((v1 - v0)[kept, :2], axis=1)
    mirror = v0[moved, :2].copy(); mirror[:, 0] = 2 * CX - mirror[:, 0]
    miss = np.linalg.norm(v1[moved, :2] - mirror, axis=1)
    return float(stay.mean()), float(miss.mean())


def held(x):
    """D0's grasp measure: the towel's vertices above 15 mm."""
    return int((np.asarray(x)[:, 2] > 0.015).sum())


def top(x):
    return float(np.asarray(x)[:, 2].max())


def niter(d):
    """MuJoCo's Newton iterations of the step, summed over its islands."""
    return int(d.solver_niter[:max(1, d.nisland)].sum())


def copies(m, steps, n=16):
    """MuJoCo's whole fold `n` times, each from velocities 1e-15 off (random
    signs; the first as they are): rows of (held at the end of the hold, the
    two `metrics`, `top` at the end). The fold has several ends and round-off
    picks one: three copies do not show them all."""
    from concurrent.futures import ThreadPoolExecutor

    ts, qs = targets(m)[:2]
    h = m.opt.timestep

    def one(seed):
        d = mujoco.MjData(m)
        d.qpos[:6] = qs[0][:6]
        d.ctrl[:6] = qs[0][:6]
        mujoco.mj_forward(m, d)
        v0 = d.flexvert_xpos.copy()
        if seed:
            d.qvel[:] += np.random.default_rng(seed).choice([-1e-15, 1e-15], m.nv)
        at_hold = -1
        for s in range(steps):
            d.ctrl[:6] = ctrl(s * h, ts, qs)
            mujoco.mj_step(m, d)
            if abs(s * h - (T_HOLD - 0.01)) < h / 2:
                at_hold = held(d.flexvert_xpos)
        return (at_hold, *metrics(m, v0, d.flexvert_xpos), top(d.flexvert_xpos))

    with ThreadPoolExecutor(4) as pool:  # (`mj_step` runs outside the GIL)
        return list(pool.map(one, range(n)))


def nearest(ours, rows, vertices=5, metres=0.005):
    """(index of the row nearest to `ours`, its distance in units of the
    allowance: 5 vertices, 5 mm; at most 1 is the same end)."""
    r = np.abs(np.asarray(rows, float) - np.asarray(ours, float)) / np.array([vertices, metres, metres, metres])
    w = r.max(axis=1)
    return int(w.argmin()), float(w.min())
