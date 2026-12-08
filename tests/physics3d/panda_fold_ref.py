"""G6d's second robot: the Panda folds D0's towel, as a reference scene and
script (MuJoCo) for the towel env on a robot other than the SO-101.

The scene is robosuite's Panda (`panda_robosuite_nomount.xml`, base at the
origin) with its visual geoms and meshes removed (the collision meshes of
links 0-7 and the hand stay; the fingers collide through their pads only,
see `_strip_visuals`) and its seven torque motors
replaced by position servos, so a script of joint targets drives it as
it drives the SO-101. The towel is D0's (`d0_fold_ref`'s flexcomp: 15 x 15,
14 cm, radius 2 mm, laid on the diagonal) at x = `CX`, on a desk plane.

The script (`targets`) pinches the near corner, lifts it, carries it over
the fold line and lays it on the far corner, then opens and retreats, on
D0's timeline (`d0_fold_ref.T_*`). The Panda's fingers are symmetric, so
it cannot pinch the corner against a fixed jaw as the SO-101 does: the
fingers close along the diagonal as D0's jaws do: the outer pad stands just
beyond the corner's tip on the desk, the hand tilted a few degrees so the
inner pad, 8.7 cm in, clears the towel; closing, the outer pad pushes the
tip in and the corner buckles up between the pads. (Straddling the tip and
closing across it squeezes the corner out toward its base.) Joint targets are IK solutions of the waypoints (damped
least squares on the seven arm joints, at `grip_site`).

`scene_xml(tolerance, iterations, n=, side=, m=, radius=)` returns the
MJCF; `targets(model, side=)` the waypoint times and the joint targets (9
columns: 7 arm joints, then the two fingers); `ctrl(t, ts, qs)` the
interpolated targets at time t (`d0_fold_ref.ctrl`, 9 columns).
"""
import os
import re
import numpy as np
import mujoco

import d0_fold_ref as d0

_HERE = os.path.dirname(os.path.abspath(__file__))
_ASSETS = os.path.normpath(os.path.join(_HERE, "..", "..", "noeira", "envs", "robots", "assets"))

CX = 0.5
ARM_NQ = 7
Q_HOME = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785])
# the servos: kp per joint (stiff enough that gravity sags the arm by
# about a milliradian), kv for about critical damping with the armature
KP = [20000, 20000, 15000, 15000, 6000, 4000, 2000]
KV = [700, 500, 350, 300, 160, 120, 80]
FINGER_OPEN, FINGER_CLOSED = 0.04, 0.0


def _n(x):
    return np.format_float_positional(x, trim='-')


def _strip_visuals(s):
    """The model without its visual geoms (contype and conaffinity 0) and
    without the fingers' collision meshes (`finger1_collision`,
    `finger2_collision`: contype 0, conaffinity 1), and the mesh assets
    only they used. The fingers touch the towel through their pads alone:
    with the meshes in, the meshes meet the desk and each other before the
    pads close on the towel, and the corner is not pinched (measured: 0
    vertices held at any pinch height or tilt that clears the desk). The
    meshes are also condim 4, which the device chain does not build."""
    for g in re.findall(r'<geom [^>]*/>', s):
        vis = 'contype="0"' in g and 'conaffinity="0"' in g
        if vis or 'name="finger1_collision"' in g or 'name="finger2_collision"' in g:
            s = s.replace(g, '', 1)
    used = set(re.findall(r'<geom [^>]*mesh="([^"]+)"', s))
    for name in set(re.findall(r'<mesh name="([^"]+)"', s)) - used:
        s = re.sub(r'\s*<mesh name="%s" [^>]*/>' % re.escape(name), '', s)
    return s


def scene_xml(tolerance=1e-6, iterations=100, timestep=0.002, n=d0.N, side=d0.SIDE, m=None, radius=0.002,
              grip_kp=1000.0, pin=None):
    """`grip_kp`: the fingers' servo gain (robosuite's 1000 pinches with
    under a newton once the pads have closed on a towel 4 mm thick: the
    corner slips out on the carry). Their force limit stays 20 N."""
    s = open(os.path.join(_ASSETS, "panda_robosuite_nomount.xml")).read()
    s = s.replace('file="panda_robosuite/', 'file="%s/panda_robosuite/' % _ASSETS)
    s = _strip_visuals(s)
    old = re.search(r'<option [^>]*/>', s).group(0)
    s = s.replace(old, '<option cone="elliptic" impratio="10" integrator="discrete" solver="Newton" timestep="%g" '
                       'tolerance="%g" iterations="%d"/>\n  <size memory="400M"/>' % (timestep, tolerance, iterations))
    for j in range(ARM_NQ):
        old = re.search(r'<motor [^>]*joint="joint%d"[^>]*/>' % (j + 1), s).group(0)
        lo, hi = re.search(r'joint name="joint%d" [^>]*range="([^ ]+) ([^"]+)"' % (j + 1), s).groups()
        s = s.replace(old, '<position joint="joint%d" name="servo_j%d" kp="%d" kv="%d" ctrlrange="%s %s"/>'
                      % (j + 1, j + 1, KP[j], KV[j], lo, hi))
    if grip_kp != 1000.0:
        for f in (1, 2):
            g = re.search(r'<position [^>]*name="gripper_finger_joint%d"[^>]*/>' % f, s).group(0)
            assert g.count('kp="1000"') == 1, g
            s = s.replace(g, g.replace('kp="1000"', 'kp="%s"' % _n(grip_kp)))
    m_ = n if m is None else m
    sx, sy = side / (n - 1), side / (m_ - 1)
    flex = '''
    <geom name="desk" type="plane" size="1 1 0.05" pos="0 0 0" friction="0.5"/>
    <flexcomp name="towel" type="grid" dim="2" count="%d %d 1" spacing="%g %g %g"
              pos="%g 0 0.004" radius="%g" mass="0.0075" euler="0 0 %g">
      <contact condim="3" friction="0.3" solref="0.01 1" solimp=".95 .99 .0001" selfcollide="auto"/>
      <edge equality="false"/>
      <elasticity young="1e6" poisson="0.3" thickness="3e-4" elastic2d="both" damping="0.01"/>
    </flexcomp>
''' % (n, m_, sx, sy, sx, CX, radius, np.pi / 4)
    if pin:  # None or "": no pin  # `d0_fold_ref.scene_xml(pin=)`'s
        old = '    </flexcomp>'
        assert flex.count(old) == 1
        flex = flex.replace(old, '      <pin gridrange="%s"/>\n' % pin + old)
    assert s.count('  </worldbody>') == 1
    return s.replace('  </worldbody>', flex + '  </worldbody>')


def _ik(m, dk, pos, R, q0, iters=300, w_rot=0.3, damp=1e-3):
    sid = m.site("grip_site").id
    q = np.array(q0, float)
    jp = np.zeros((3, m.nv)); jr = np.zeros((3, m.nv))
    lo = m.jnt_range[:ARM_NQ, 0]; hi = m.jnt_range[:ARM_NQ, 1]
    for _ in range(iters):
        dk.qpos[:ARM_NQ] = q
        mujoco.mj_kinematics(m, dk); mujoco.mj_comPos(m, dk)
        mujoco.mj_jacSite(m, dk, jp, jr, sid)
        ep = pos - dk.site_xpos[sid]
        Re = R @ dk.site_xmat[sid].reshape(3, 3).T
        qe = np.zeros(4); mujoco.mju_mat2Quat(qe, Re.flatten())
        er = np.zeros(3); mujoco.mju_quat2Vel(er, qe, 1.0)
        e = np.concatenate([ep, w_rot * er])
        J = np.concatenate([jp[:, :ARM_NQ], w_rot * jr[:, :ARM_NQ]])
        # a pull toward home keeps the redundant seventh dof near it
        dq = J.T @ np.linalg.solve(J @ J.T + damp * np.eye(6), e)
        N = np.eye(ARM_NQ) - np.linalg.pinv(J) @ J
        q = np.clip(q + dq + 0.05 * N @ (Q_HOME - q), lo, hi)
        if np.linalg.norm(ep) < 1e-5 and np.linalg.norm(er) < 1e-4:
            break
    return q


def _rot(tilt_deg):
    """The site's frame: x (the fingers' closing axis, finger 2 on +x)
    along world x, z (the approach) down, both tilted by tilt about world
    y so that finger 2 (+x, over the towel) is the higher."""
    a = np.deg2rad(tilt_deg)
    z = np.array([np.sin(a), 0.0, -np.cos(a)])
    x = np.array([np.cos(a), 0.0, np.sin(a)])
    y = np.cross(z, x)
    return np.stack([x, y, z], axis=1)


def targets(m, clear=0.0095, outside=0.01, tilt0=3.5, lift=0.04, arc_k=0.8, tilt_end=0, end_z=0.012, side=d0.SIDE):
    """The waypoints (D0's timeline) as joint targets. At the pinch the
    outer pad stands `outside` beyond the corner's tip, the hand tilted by
    `tilt0` degrees so the inner pad (8.7 cm in, open) clears the towel;
    `clear` is the grip site's height there (the pads' centres are 3.6 mm
    above it, their bottoms 4.4 mm under)."""
    half = side / np.sqrt(2)
    near = CX - half
    P0 = np.array([near - outside + 0.0435, 0, clear])
    wp = []

    def add(t, P, tilt, fing):
        wp.append((t, np.asarray(P, float), tilt, fing))
    add(0.0, P0 + (0, 0, 0.08), tilt0, FINGER_OPEN)
    add(0.4, P0 + (0, 0, 0.08), tilt0, FINGER_OPEN)
    add(1.2, P0, tilt0, FINGER_OPEN)
    add(1.4, P0, tilt0, FINGER_OPEN)
    add(d0.T_CLOSE, P0, tilt0, FINGER_CLOSED)
    add(d0.T_CLOSE + 0.2, P0, tilt0, FINGER_CLOSED)
    add(d0.T_LIFT, P0 + (0, 0, lift), tilt0, FINGER_CLOSED)
    add(d0.T_HOLD, P0 + (0, 0, lift), tilt0, FINGER_CLOSED)
    r = CX - P0[0]
    phi0 = np.arcsin(min(1.0, lift / (arc_k * r)))
    for i in range(1, 7):
        phi = phi0 + (np.pi - phi0) * i / 6
        P = np.array([CX - r * np.cos(phi), 0, max(arc_k * r * np.sin(phi), end_z + clear)])
        add(d0.T_HOLD + (d0.T_ARC - d0.T_HOLD) * i / 6, P, tilt0 + (tilt_end - tilt0) * i / 6, FINGER_CLOSED)
    Pe = np.array([CX + r, 0, end_z + clear])
    add(d0.T_DOWN, Pe, tilt_end, FINGER_CLOSED)
    add(d0.T_OPEN, Pe, tilt_end, FINGER_OPEN)
    add(d0.T_WAIT, Pe, tilt_end, FINGER_OPEN)
    add(d0.T_WAIT + 0.4, Pe, tilt_end, FINGER_OPEN)
    add(d0.T_END - 0.2, Pe + (0, 0, 0.05), tilt_end, FINGER_OPEN)
    add(d0.T_END, Pe + (0, 0, 0.05), tilt_end, FINGER_OPEN)
    dk = mujoco.MjData(m)
    q = Q_HOME.copy()
    qs = []
    for (t, P, tilt, f) in wp:
        q = _ik(m, dk, P, _rot(tilt), q)
        qs.append(np.concatenate([q, [f, -f]]))
    return np.array([w[0] for w in wp]), np.array(qs)


def ctrl(t, ts, qs):
    return [float(np.interp(t, ts, qs[:, j])) for j in range(qs.shape[1])]


def metrics(m, v0, v1):
    """D0's fold metrics about the fold line x = CX."""
    moved = v0[:, 0] < CX - 1e-6; kept = v0[:, 0] > CX + 1e-6
    stay = np.linalg.norm((v1 - v0)[kept, :2], axis=1)
    mirror = v0[moved, :2].copy(); mirror[:, 0] = 2 * CX - mirror[:, 0]
    miss = np.linalg.norm(v1[moved, :2] - mirror, axis=1)
    return float(stay.mean()), float(miss.mean())
