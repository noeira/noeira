"""MuJoCo's capsule/box contacts as of 4.1, whatever the release installed.

Until 4.0.1 a capsule whose AXIS is in the box got the distance of the nearest
point of the axis to the box's surface, not of the deepest one: contacts too
shallow, and none at all when both ends stick out. 4.1 (`026907613`) moves the
capsule out the short way until its axis is a radius off the box, collides it
there, and puts the contacts back.

`contacts` returns what the release gives when it is 4.1 or later. On an older
one, for a pose with the axis in the box, it does that move here and has the
installed MuJoCo collide the capsule where it was moved to. The gates give the
same numbers either way, which is the check on this file: run them under both.
"""

import mujoco
import numpy as np

NATIVE = tuple(int(x) for x in mujoco.__version__.split(".")[:2]) >= (4, 1)


def way_out(pos, u, half, size):
    """Depth of a segment in a box, and the unit way out, by separating axes."""
    best, out = np.inf, None
    for c in list(np.eye(3)) + [np.cross(e, u) for e in np.eye(3)]:
        norm = np.linalg.norm(c)
        if norm < 1e-15:
            continue
        c = c / norm
        depth = np.abs(size * c).sum() + half * abs(c @ u) - abs(c @ pos)
        if depth < best:
            best, out = depth, c * (-1.0 if c @ pos < 0 else 1.0)
    return best, out


def axis_in_a_box(m, d):
    """Whether, at `d`'s poses, a contact is between a box and a capsule whose
    axis is in it: where MuJoCo 4.0 and 4.1 have different contacts."""
    for c in d.contact[: d.ncon]:
        cap, box = sorted((int(c.geom1), int(c.geom2)), key=lambda g: m.geom_type[g])
        if (m.geom_type[cap] != mujoco.mjtGeom.mjGEOM_CAPSULE
                or m.geom_type[box] != mujoco.mjtGeom.mjGEOM_BOX):
            continue
        R = d.geom_xmat[box].reshape(3, 3)
        pos = R.T @ (d.geom_xpos[cap] - d.geom_xpos[box])
        u = R.T @ d.geom_xmat[cap].reshape(3, 3)[:, 2]
        if way_out(pos, u, m.geom_size[cap][1], m.geom_size[box])[0] > 0:
            return True
    return False


def _read(d):
    return [(float(c.dist), np.array(c.pos), np.array(c.frame[:3]),
             int(c.geom1), int(c.geom2)) for c in d.contact[: d.ncon]]


def contacts(m, d, box, cap):
    """`(dist, pos, normal, geom1, geom2)` of each contact at `d.qpos`, for a
    model whose only two geoms are `box` and `cap`, the capsule on a free joint
    at `qpos[0:3]` with its geom at the body's origin."""
    mujoco.mj_kinematics(m, d)
    mujoco.mj_comPos(m, d)
    mujoco.mj_collision(m, d)
    if NATIVE:
        return _read(d)
    R = d.geom_xmat[box].reshape(3, 3)
    pos = R.T @ (d.geom_xpos[cap] - d.geom_xpos[box])
    u = R.T @ d.geom_xmat[cap].reshape(3, 3)[:, 2]
    depth, out = way_out(pos, u, m.geom_size[cap][1], m.geom_size[box])
    if depth <= 0:
        return _read(d)
    shift = depth + m.geom_size[cap][0]
    out = R @ out
    q, margin = d.qpos.copy(), m.geom_margin[cap]
    d.qpos[:3] += out * shift
    m.geom_margin[cap] = margin + shift
    mujoco.mj_kinematics(m, d)
    # the broad phase has its own copy of the margin
    m.body_margin[m.geom_bodyid[cap]] += shift
    mujoco.mj_comPos(m, d)
    mujoco.mj_collision(m, d)
    got = _read(d)
    m.body_margin[m.geom_bodyid[cap]] -= shift
    m.geom_margin[cap] = margin
    d.qpos[:] = q
    mujoco.mj_kinematics(m, d)
    return [(dist - shift, p - out * (shift / 2), n, a, b)
            for dist, p, n, a, b in got]


XML = """<mujoco><worldbody><geom name="b" type="box" size=".1 .06 .04"/>
<body><freejoint/><geom type="capsule" size=".02 .08" margin="%r"/></body>
</worldbody></mujoco>"""


def sweep(count, margin, spread=0.12):
    """`count` random poses of a capsule about a box. Per pose, flat: position,
    quaternion (w first), 1 if its axis is in the box, the number of contacts,
    and two contacts' distance, position and normal (box to capsule)."""
    m = mujoco.MjModel.from_xml_string(XML % margin)
    d = mujoco.MjData(m)
    r = np.random.default_rng(1)
    rows = np.zeros((count, 23))
    for row in rows:
        d.qpos[:3] = r.uniform(-spread, spread, 3)
        q = r.normal(size=4)
        d.qpos[3:] = q / np.linalg.norm(q)
        got = contacts(m, d, 0, 1)
        row[:7] = d.qpos
        u = d.geom_xmat[1].reshape(3, 3)[:, 2]
        row[7] = way_out(d.geom_xpos[1], u, 0.08, m.geom_size[0])[0] > 0
        row[8] = len(got)
        for k, (dist, p, n, g1, _) in enumerate(got):
            row[9 + 7 * k] = dist
            row[10 + 7 * k: 13 + 7 * k] = p
            row[13 + 7 * k: 16 + 7 * k] = n if g1 == 0 else -n
    return rows.reshape(-1).tolist()
