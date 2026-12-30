"""MuJoCo 4.2.0's own answers from the colliders of `engine_collision_flex.c`.

    PYTHONPATH=~/.cache/noeira/mujoco-4.2.0 python flex_colliders_ref.py [CHECKOUT]

writes `tests/fixtures/physics3d/flex_colliders_4.2.0.npz`; the gates read the
file, whatever release is installed. CHECKOUT is a git checkout of MuJoCo with
its tags (`references/mujoco`).

These colliders are `static` functions, and since 4.2 a collision pass drops
the contacts that neighbouring elements share, so `mj_forward` no longer shows
what one element gives. The script compiles the release's own source file with
a few exported wrappers around them (`WRAP`) and calls those: clang or gcc, and
the release's library for the rest.

Every case is one call: its numbers in, and the contacts (distance, position,
normal) out, in MuJoCo's order. See `cases_*` for how they are drawn.
"""

import ctypes
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FILE = os.path.join(HERE, "..", "fixtures", "physics3d", "flex_colliders_4.2.0.npz")
RELEASE = "4.2.0"
RT, MARGIN = 0.002, 0.001

WRAP = r"""
#include "src/engine/engine_collision_flex.c"
static int put(const mjPreContact* c, int n, double* r) {
  for (int i = 0; i < n; i++) {
    r[7*i] = c[i].dist;
    for (int k = 0; k < 3; k++) { r[7*i+1+k] = c[i].pos[k]; r[7*i+4+k] = c[i].normal[k]; }
  }
  return n;
}
// x: position, rotation (rows), size, triangle, three neighbours' vertices, has x 3
int w_box(double mg, double rt, const double* x, double* r) {
  mjPreContact c[mjMAXCONPAIR]; const mjtNum* nbr[3];
  for (int k = 0; k < 3; k++) nbr[k] = x[33+k] > 0.5 ? x + 24 + 3*k : NULL;
  return put(c, boxTriangle(c, mg, x, x+3, x+12, x+15, x+18, x+21, rt, nbr), r);
}
// the same, with active x 3 and own x 3 after
int w_capsule(double mg, double rt, const double* x, double* r) {
  mjPreContact c[mjMAXCONPAIR]; const mjtNum* nbr[3]; int own = 0, act = 0;
  for (int k = 0; k < 3; k++) {
    nbr[k] = x[33+k] > 0.5 ? x + 24 + 3*k : NULL;
    act |= (x[36+k] > 0.5) << k;
    own |= (x[39+k] > 0.5) << k;
  }
  return put(c, capsuleTriangle(c, mg, x, x+3, x+12, x+15, x+18, x+21, rt, nbr, own, act), r);
}
// x: triangle, triangle, their radii, the margin; -1 is "the convex routine has to answer"
int w_triangle(double mg, double rt, const double* x, double* r) {
  mjPreContact c[mjMAXCONPAIR];
  return put(c, triangleTriangle(c, x[20], x, x+3, x+6, x[18], x+9, x+12, x+15, x[19]), r);
}
// x: position, rotation, half sizes, four vertices
int w_tet(double mg, double rt, const double* x, double* r) {
  const mjtNum* v[4] = {x+15, x+18, x+21, x+24};
  mjPreContact c[mjMAXCONPAIR];
  return put(c, boxTetrahedron(c, mg, x, x+3, x+12, v, rt), r);
}
"""
# not in the file, and never reached through the wrappers
STUB = "int mjc_ConvexElem(void) { return -99; }\nint mjc_SubConvexElem(void) { return -99; }\n"
CCD = "typedef double ccd_real_t; typedef struct { ccd_real_t v[3]; } ccd_vec3_t; typedef struct _ccd ccd_t;\n"


def library(checkout, where):
    """The wrappers, compiled in the folder `where`."""
    import mujoco
    assert mujoco.__version__ == RELEASE, mujoco.__version__
    tar = subprocess.run(["git", "-C", checkout, "archive", RELEASE, "src", "include"],
                         check=True, capture_output=True).stdout
    subprocess.run(["tar", "-x", "-C", where], input=tar, check=True)
    os.makedirs(os.path.join(where, "ccd"))
    for name, text in (("wrap.c", WRAP), ("stub.c", STUB), ("ccd/vec3.h", CCD), ("ccd/ccd.h", "")):
        with open(os.path.join(where, name), "w") as f:
            f.write(text)
    folder = os.path.dirname(mujoco.__file__)
    mac = sys.platform == "darwin"
    lib = next(os.path.join(folder, n) for n in sorted(os.listdir(folder))
               if n.startswith("libmujoco") and (".dylib" if mac else ".so") in n)
    ctypes.CDLL(lib, mode=ctypes.RTLD_GLOBAL)
    out = os.path.join(where, "flex_colliders.so")
    src = ["wrap.c", "stub.c"] + ["src/engine/" + n for n in (
        "engine_util_misc.c", "engine_collision_box.c", "engine_collision_primitive.c")]
    subprocess.run(["cc", "-O2", "-std=gnu11", "-shared", "-fPIC", "-I.", "-Isrc", "-Iinclude", "-o", out]
                   + src + (["-undefined", "dynamic_lookup"] if mac else ["-lm"]), cwd=where, check=True)
    return ctypes.CDLL(out)


def rotation(r):
    q = r.normal(size=4)
    return matrix(q / np.linalg.norm(q))


def matrix(q):
    w, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
                     [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
                     [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])


def frame(z, r):
    """A rotation whose third column is `z`, about it at random."""
    a = np.cross(z, r.normal(size=3))
    a /= np.linalg.norm(a)
    return np.stack([a, np.cross(z, a), z], axis=1)


def patch(r, flat):
    """A triangle and the vertex across each of its edges ((1 2), (2 0),
    (0 1)), of 15 to 40 mm a side, folded unless `flat`; and which there are."""
    x = np.array([[-.02, -.02, 0], [.02, -.02, 0], [0, .015, 0],
                  [.03, .02, 0], [-.03, .02, 0], [0, -.05, 0]])
    if not flat:
        x = x + r.normal(size=x.shape) * 0.004
    n = np.cross(x[1] - x[0], x[2] - x[0])
    return x, r.random(3) < 0.5, n / np.linalg.norm(n)


def cases_box(count):
    out = []
    for k in range(count):
        r = np.random.default_rng(9000 + k)
        kind = k % 8
        x, has, n = patch(r, kind == 7)
        size = r.uniform(.004, .03, 3)
        R = rotation(r)
        over = r.dirichlet([1, 1, 1]) @ x[:3]
        a = r.integers(3)
        e = x[(a + 1) % 3] - x[a]
        on = x[a] + e * r.uniform(.1, .9)
        if kind == 0:  # anywhere near
            pos = over + r.normal(size=3) * 0.02
        elif kind == 1:  # its middle by the triangle
            pos = over + r.normal(size=3) * 0.004
        elif kind == 2:  # a face on it, a little tilted
            tilt = n + r.normal(size=3) * r.choice([1e-3, 0.03])
            R = frame(tilt / np.linalg.norm(tilt), r)
            pos = over + n * (size[2] + r.uniform(-.004, .003)) * r.choice([-1, 1])
        elif kind == 3:  # a corner in it
            pos = over - R @ (size * r.choice([-1, 1], 3)) + r.normal(size=3) * 0.002
        elif kind == 4:  # an edge across one of its edges
            i = r.integers(3)
            p = size * r.choice([-1, 1], 3)
            p[i] *= r.uniform(-.9, .9)
            pos = on - R @ p + r.normal(size=3) * 0.001
        elif kind == 5:  # a vertex in a face, or by it
            i = r.integers(3)
            p = size * r.uniform(-1, 1, 3)
            p[i] = size[i] * r.choice([-1, 1])
            pos = x[a] - R @ p + r.normal(size=3) * 0.002
        elif kind == 6:  # small, or thin, through it
            size = np.array([.003, .003, r.choice([.003, .05])])
            pos = over + r.normal(size=3) * 0.003
        else:  # the triangle flat at z = 0, the box level and turned
            t = r.uniform(0, np.pi)
            R = matrix([np.cos(t / 2), 0, 0, np.sin(t / 2)])
            pos = np.array([over[0], over[1], size[2] + r.choice([-.003, -1e-4, .001, .0029])])
        out.append(np.concatenate([pos, R.ravel(), size, x.ravel(), has]))
    return np.array(out)


def cases_capsule(count):
    out = []
    for k in range(count):
        r = np.random.default_rng(29000 + k)
        kind = k % 8
        x, has, n = patch(r, kind == 7)
        R, half = r.uniform(.003, .012), r.uniform(.005, .04)
        over = r.dirichlet([1, 1, 1]) @ x[:3]
        a = r.integers(3)
        p, q = x[a], x[(a + 1) % 3]
        u = r.normal(size=3)
        if kind == 0:  # anywhere near
            pos = over + r.normal(size=3) * 0.012
        elif kind == 1:  # its middle in the triangle
            pos = over + r.normal(size=3) * 0.004
        elif kind == 2:  # lying on it
            u -= n * (u @ n) * r.uniform(.8, 1)
            pos = over + n * r.uniform(-.012, .012)
        elif kind == 3:  # along an edge, by it
            u = q - p + r.normal(size=3) * 0.003
            pos = (p + q) / 2 + r.normal(size=3) * 0.004
        elif kind in (4, 6):  # across an edge, over it, or through a neighbour
            u = np.cross(q - p, n) + r.normal(size=3) * (0.004 if kind == 4 else 0.02)
            pos = p + (q - p) * r.uniform(.1, .9) + n * r.uniform(-.009, .009)
        elif kind == 5:  # sunk, an end just past a border
            m = np.cross(n, q - p)
            m /= np.linalg.norm(m)
            tilt = np.radians(r.uniform(1, 7)) * r.choice([-1, 1])
            u = m * np.cos(tilt) + n * np.sin(tilt)
            far = r.uniform(.2, .5) * half
            pos = p + (q - p) * r.uniform(.35, .65) + m * far + u * (half - far * r.uniform(.98, 1.1))
        else:  # the triangle flat at z = 0, the capsule level over it
            t = r.uniform(0, np.pi)
            u = np.array([np.cos(t), np.sin(t), 0])
            pos = np.array([over[0], over[1], r.choice([.002, .006, R + .0025])])
        u = u / np.linalg.norm(u)
        active = r.random(3) < 0.9
        own = active & (r.random(3) < 0.5)
        out.append(np.concatenate([pos, frame(u, r).ravel(), [R, half, 0], x.ravel(), has, active, own]))
    return np.array(out)


def cases_triangle(count):
    out = []
    for k in range(count):
        r = np.random.default_rng(49000 + k)
        kind = k % 8
        a = r.normal(size=(3, 3)) * 0.02
        b = r.normal(size=(3, 3)) * 0.02
        n = np.cross(a[1] - a[0], a[2] - a[0])
        n /= np.linalg.norm(n)
        over = r.dirichlet([1, 1, 1]) @ a
        r1, r2 = r.choice([.0015, .002, .004], 2)
        margin = r.choice([0, 0, .001])
        if kind == 0:  # anywhere near
            b += over + r.normal(size=3) * 0.01
        elif kind == 1:  # through each other
            b += over - r.dirichlet([1, 1, 1]) @ b
        elif kind in (2, 3):  # one lying on the other, nearly or exactly; or beside it
            b -= np.outer(b @ n, n)
            far = r.uniform(-1, 1) * (r1 + r2 + margin)
            shift = np.zeros(3)
            if kind == 3:
                e = (a[1] - a[0]) / np.linalg.norm(a[1] - a[0])
                m = np.cross(e, n) * (1 if np.cross(e, n) @ (a[0] - a[2]) > 0 else -1)
                shift = m * (a[0] @ m - (b @ m).min() + abs(far)) + e * r.normal() * .01
                far = r.choice([0, 1e-4])
                b += n * (a[0] @ n) + shift + n * far
            else:
                b += over + n * far + r.normal(size=(3, 3)) * r.choice([0, 1e-5, 1e-3])
        elif kind == 4:  # an edge over an edge
            p, q = a[0] + (a[1] - a[0]) * r.uniform(.1, .9), b[0] + (b[1] - b[0]) * r.uniform(.1, .9)
            m = np.cross(a[1] - a[0], b[1] - b[0])
            b += p - q + m / np.linalg.norm(m) * r.uniform(-1, 1) * (r1 + r2)
        elif kind == 5:  # two of the same grid, one above the other
            h = .015
            grid = lambda i, j, up: np.array([[i, j, 0], [i + 1, j, 0], [i + 1, j + 1, 0]] if up else
                                             [[i, j, 0], [i + 1, j + 1, 0], [i, j + 1, 0]], float) * h
            i, j = r.integers(-1, 2, 2)
            a = grid(0, 0, True)
            b = grid(i, j, bool(r.integers(2)))
            b[:, 2] += r.choice([0, 1e-4, r1, r1 + r2 - 1e-4])
            if r.random() < .5:
                R = rotation(r)
                a, b = a @ R.T, b @ R.T
        elif kind == 6:  # a needle
            b = np.stack([b[0], b[1], (b[0] + b[1]) / 2 + r.normal(size=3) * 10. ** r.uniform(-11, -4)])
            b += over - r.dirichlet([1, 1, 1]) @ b + r.normal(size=3) * .003
        else:  # very small or very large
            s = 10. ** r.uniform(-7, -2.5) if r.random() < .5 else 10. ** r.uniform(6, 9)
            b += over - r.dirichlet([1, 1, 1]) @ b + r.normal(size=3) * .005
            a, b, r1, r2, margin = a * s, b * s, r1 * s, r2 * s, margin * s
        if k % 5 == 0 and kind < 4:  # far from the origin
            b, a = b + 3.7, a + 3.7
        out.append(np.concatenate([a.ravel(), b.ravel(), [r1, r2, margin]]))
    return np.array(out)


def cases_tet(count):
    out = []
    for k in range(count):
        r = np.random.default_rng(83000 + k)
        kind = k % 8
        size = r.uniform(.005, .03, 3)
        R = rotation(r) if kind != 7 else np.eye(3)
        pos = r.normal(size=3) * .1
        v = r.normal(size=(4, 3)) * .015  # in the box's frame until the end
        face = r.integers(3)
        s = r.choice([-1, 1])
        off = r.uniform(-1, 1) * .003
        if kind == 0:  # about the box
            v += r.normal(size=3) * size * 1.5
        elif kind == 1:  # a vertex at a face
            v += -v[0]
            v[1:, face] = s * np.abs(v[1:, face])
            v[:, face] += s * (size[face] + off)
            o = [c for c in range(3) if c != face]
            v[:, o] += r.uniform(-1.1, 1.1, 2) * size[o]
        elif kind in (2, 7):  # an edge, a face or a point level with a face
            v -= v[0]
            n = r.integers(1, 4)
            v[:, face] = s * (np.abs(v[:, face]) + .002)
            v[:n, face] = 0
            v[:, face] += s * (size[face] + off)
            o = [c for c in range(3) if c != face]
            v[:, o] += r.uniform(-1.1, 1.1, 2) * size[o]
            if kind == 7:
                v = np.round(v, 3)
                size = np.round(size, 3)
        elif kind in (3, 6):  # a corner or an edge of the box at a face
            corner = r.choice([-1, 1], 3) * size
            n = corner / size
            if kind == 6:
                n[face] = 0
                corner[face] *= r.uniform(-1, 1)
                if r.random() < .5:
                    n[(face + 1) % 3] = 0
            n = n / np.linalg.norm(n) if kind == 6 else n * r.uniform(.3, 1, 3)
            n /= np.linalg.norm(n)
            t = v[:3] - np.outer(v[:3] @ n, n)
            t += corner + n * off - r.dirichlet([1, 1, 1]) @ t
            v = np.vstack([t, t.mean(0) + n * r.uniform(.005, .02) + r.normal(size=3) * .003])
        elif kind == 4:  # an edge across an edge of the box
            e = r.choice([-1, 1], 3) * size
            e[face] *= r.uniform(-1, 1)
            n = np.sign(e)
            n[face] = 0
            n /= np.linalg.norm(n)
            d = r.normal(size=3)
            d -= d @ n * n
            v[0] = e + n * off + d * .01
            v[1] = e + n * off - d * .008
            v[2:] = e + n * r.uniform(.008, .02, (2, 1)) + r.normal(size=(2, 3)) * .006
        elif kind == 5:  # nearly flat
            v[3] = r.dirichlet([1, 1, 1]) @ v[:3] + r.normal(size=3) * 10. ** r.uniform(-9, -4)
            v += r.uniform(-1, 1, 3) * size
        v = v[r.permutation(4)] @ R.T + pos
        out.append(np.concatenate([pos, R.ravel(), size, v.ravel()]))
    return np.array(out)


CASES = {"tet": (cases_tet, 2400), "box": (cases_box, 1600), "capsule": (cases_capsule, 1600), "triangle": (cases_triangle, 3200)}


def call(f, x):
    f.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_void_p, ctypes.c_void_p]
    r = np.zeros(50 * 7)
    x = np.ascontiguousarray(x, dtype=float)
    n = f(MARGIN, RT, x.ctypes.data, r.ctypes.data)
    return n, r[: 7 * max(n, 0)].reshape(-1, 7).copy()


def measure(lib, name):
    """Inputs; the number of contacts of each; the contacts; and which cases
    MuJoCo itself answers otherwise for a pose 1e-15 away (`loose`): a tie."""
    draw, count = CASES[name]
    x = draw(count)
    f = getattr(lib, "w_" + name)
    num, con, loose = [], [], []
    r = np.random.default_rng(1)
    for row in x:
        n, c = call(f, row)
        away = False
        for _ in range(6):
            y = row.copy()
            if name == "tet":  # what lies along what is decided to 1e-12
                y += r.normal(size=len(y)) * 1e-15
            else:
                y[:3] += r.normal(size=3) * (1e-15 if name != "triangle" else 1e-14 * np.abs(row[:18]).max())
            m, d = call(f, y)
            away = away or m != n or (n > 0 and np.abs(c - d).max() > 1e-9 * max(1, np.abs(row).max()))
        num.append(n)
        con.append(c)
        loose.append(away)
    return x, np.array(num), np.concatenate(con), np.array(loose)


def reference(name):
    """Flat, per case: loose, the inputs, the number of contacts, then those
    contacts, 7 numbers each. The first number is that of inputs."""
    f = np.load(FILE)
    x, num, con, loose = (f[name + "_" + k] for k in ("x", "num", "con", "loose"))
    rows, at = [float(x.shape[1])], 0
    for i in range(len(x)):
        n = max(int(num[i]), 0)
        rows += [float(loose[i])] + x[i].tolist() + [float(num[i])] + con[at: at + n].ravel().tolist()
        at += n
    return rows


if __name__ == "__main__":
    checkout = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "../../references/mujoco")
    out = {}
    with tempfile.TemporaryDirectory() as where:
        lib = library(os.path.abspath(checkout), where)
        for name in CASES:
            x, num, con, loose = measure(lib, name)
            for k, v in (("x", x), ("num", num), ("con", con), ("loose", loose)):
                out[name + "_" + k] = v
            print(name, len(x), "cases,", len(con), "contacts, at most", num.max(), "; none in",
                  (num == 0).sum(), "; ties", loose.sum(), "by kind",
                  [int(num[k::8].sum()) for k in range(8)], [int(loose[k::8].sum()) for k in range(8)])
    np.savez_compressed(FILE, **out)
    print(os.path.getsize(FILE), "bytes")
