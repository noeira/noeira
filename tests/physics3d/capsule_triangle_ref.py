"""MuJoCo 4.1.0's contacts of a capsule with a patch of 2D flex triangles.

    PYTHONPATH=~/.cache/noeira/mujoco-4.1.0 python capsule_triangle_ref.py

writes `tests/fixtures/physics3d/capsule_triangle_4.1.0.npz`. 4.1 is the first release
whose capsule collides with a cloth between its vertices (`630212fbb`); 4.2
also drops the second copy of a contact on an edge two triangles share. So the
gate compares with 4.1.0's numbers, from the file, under any other release.

The patch is four triangles about one in the middle, whose three edges are thus
shared or not as `keep` says, folded at random; the capsule is drawn about it,
through it, flat on it, or along one of its edges; in the last 200, sunk in it
with an end just past its border, where the way out is by the normal although
the border is up to 5 % nearer.
"""

import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FILE = os.path.join(HERE, "..", "fixtures", "physics3d", "capsule_triangle_4.1.0.npz")
N = 1400
RT, R, HALF, MARGIN = 0.002, 0.008, 0.03, 0.001
# the middle triangle, and one across each of its edges
TRI = [(0, 1, 2), (2, 1, 3), (0, 2, 4), (1, 0, 5)]
FLAT = np.array([[-.02, -.02, 0], [.02, -.02, 0], [0, .015, 0],
                 [.03, .02, 0], [-.03, .02, 0], [0, -.05, 0]])


def case(k):
    """Which triangles there are, the vertices, and the capsule's place and
    axis (unit)."""
    r = np.random.default_rng(7000 + k)
    tris = [0] + [i for i in (1, 2, 3) if r.random() < 0.5]
    kind = k % 6 if k < 1200 else 6
    x = FLAT + r.normal(size=FLAT.shape) * (0 if kind == 5 else 0.004)
    a, b, c = x[:3]
    n = np.cross(b - a, c - a)
    n /= np.linalg.norm(n)
    w = r.dirichlet([1, 1, 1])
    over = w @ x[:3]
    u = r.normal(size=3)
    if kind == 0:  # anywhere
        pos = over + r.normal(size=3) * 0.012
    elif kind == 1:  # its middle in the triangle
        pos = over + u / np.linalg.norm(u) * r.uniform(-.025, .025)
    elif kind == 2:  # lying on it, or a little in
        u -= n * (u @ n) * r.uniform(.8, 1)
        pos = over + n * r.uniform(-.012, .012)
    elif kind == 3:  # along an edge, by it
        i = r.integers(3)
        p, q = x[i], x[(i + 1) % 3]
        u = q - p + r.normal(size=3) * 0.003
        pos = (p + q) / 2 + r.normal(size=3) * 0.004
    elif kind == 4:  # across an edge
        i = r.integers(3)
        p, q = x[i], x[(i + 1) % 3]
        u = np.cross(q - p, n) + r.normal(size=3) * 0.004
        pos = p + (q - p) * r.uniform(.1, .9) + n * r.uniform(-.009, .009)
    elif kind == 6:  # sunk, an end just past a border
        i = r.integers(3)
        tris = [t for t in tris if t != (3, 1, 2)[i]]
        p, q = x[i], x[(i + 1) % 3]
        m = np.cross(n, q - p)
        m /= np.linalg.norm(m)
        tilt = np.radians(r.uniform(1, 7)) * r.choice([-1, 1])
        u = m * np.cos(tilt) + n * np.sin(tilt)
        far = r.uniform(.004, .01)  # from the border to where the axis pierces
        pos = p + (q - p) * r.uniform(.35, .65) + m * far
        pos = pos + u * (HALF - far * r.uniform(.98, 1.1))
    else:  # the triangle flat at z = 0, the capsule level: every tie there is
        # 197 is a little off level: level, its two ends are as deep, and MuJoCo
        # takes one on ARM and the other on x86
        u = np.array([np.cos(k), np.sin(k), 1e-3 if k == 197 else 0])
        pos = np.array([w[0] * .03, w[1] * .02, [0, .004, .008, .0099][k // 6 % 4]])
    return tris, x, pos, u / np.linalg.norm(u)


def model(tris, x):
    used = sorted({v for t in tris for v in TRI[t]})
    at = {v: i for i, v in enumerate(used)}
    bodies = "".join(
        '<body name="v%d" pos="%r %r %r"><freejoint/><inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/></body>'
        % ((i,) + tuple(float(c) for c in x[v])) for i, v in enumerate(used))
    return """<mujoco><worldbody>%s<body name="c"><freejoint/>
<geom type="capsule" size="%r %r" margin="%r"/></body></worldbody>
<deformable><flex name="f" dim="2" radius="%r" body="%s" vertex="%s" element="%s">
<contact selfcollide="none"/></flex></deformable></mujoco>""" % (
        bodies, R, HALF, MARGIN, RT, " ".join("v%d" % i for i in range(len(used))),
        " ".join("0 0 0" for _ in used),
        " ".join(str(at[v]) for t in tris for v in TRI[t]))


def measure():
    """Per case, 32 contacts of triangle (as in `TRI`), distance, position and
    normal (from the capsule), and their number."""
    import mujoco
    mujoco.set_mju_user_warning(lambda text: None)  # "not rigid": it is not stepped
    out = np.zeros((N, 32, 8))
    num = np.zeros(N, int)
    for k in range(N):
        tris, x, pos, u = case(k)
        m = mujoco.MjModel.from_xml_string(model(tris, x))
        d = mujoco.MjData(m)
        d.qpos[-7:-4] = pos
        mujoco.mju_quatZ2Vec(d.qpos[-4:], u)
        mujoco.mj_forward(m, d)
        num[k] = d.ncon
        for i in range(d.ncon):
            c = d.contact[i]
            s = 1.0 if c.geom[0] >= 0 else -1.0
            e = max(c.elem)
            out[k, i] = [tris[e], c.dist, *c.pos, *(s * c.frame[:3])]
    return num, out


def reference():
    """Flat, per case: which triangles (4), vertices (18), place (3), axis (3),
    number of contacts, then those contacts, 8 numbers each."""
    import mujoco
    if mujoco.__version__ == "4.1.0":
        num, con = measure()
    else:
        f = np.load(FILE)
        num, con = f["num"], np.zeros((N, 32, 8))
        con[np.arange(32) < num[:, None]] = f["con"]
    rows = []
    for k in range(N):
        tris, x, pos, u = case(k)
        # the axis as MuJoCo has it, back from the quaternion
        q = np.zeros(4)
        R9 = np.zeros(9)
        mujoco.mju_quatZ2Vec(q, u)
        mujoco.mju_quat2Mat(R9, q)
        rows += [float(t in tris) for t in range(4)] + x.ravel().tolist()
        rows += pos.tolist() + R9[[2, 5, 8]].tolist() + [float(num[k])]
        rows += con[k, : num[k]].ravel().tolist()
    return rows


if __name__ == "__main__":
    import mujoco
    assert mujoco.__version__ == "4.1.0", mujoco.__version__
    num, con = measure()
    np.savez_compressed(FILE, num=num, con=con[np.arange(32) < num[:, None]])
    print(N, "cases,", num.sum(), "contacts, at most", num.max(), "; none in",
          (num == 0).sum(), os.path.getsize(FILE), "bytes")
