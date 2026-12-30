"""MuJoCo's side of test_scene_contacts_vs_mujoco42.mojo.

States along a rollout under random controls, MuJoCo's contacts there, and the
comparison. A contact that is not MuJoCo's to 1e-6 is compared again with its
answers at 24 poses moved by 1e-13 to 1e-9: it is `loose` if it is within twice
the way MuJoCo's own contact goes there (a flat disc on a flat face has no one
answer for its points), and `off` if not."""

import collections

import mujoco as mj
import numpy as np


def _dif(x, y):
    """Position, normal, distance. Which body a normal leaves from is a
    convention, and each engine has its own."""
    s = 1.0 if np.dot(x[4:7], y[4:7]) > 0 else -1.0
    return np.array([np.abs(x[:3] - y[:3]).max(), np.abs(x[4:7] - s * y[4:7]).max(), abs(x[3] - y[3])])


class Scene:
    def __init__(self, path, nstate=16, every=25):
        self.m = m = mj.MjModel.from_xml_path(path)
        # The engine has MuJoCo's native collider only, and dm_control's
        # manipulation files ask for libccd.
        m.opt.disableflags &= ~int(mj.mjtDisableBit.mjDSBL_NATIVECCD)
        self.d = d = mj.MjData(m)
        rng = np.random.default_rng(0)
        lo, hi = m.actuator_ctrlrange.T.copy()
        free = ~m.actuator_ctrllimited.astype(bool)
        lo[free], hi[free] = -0.3, 0.3
        self.q = []
        # The first state is after `every` steps: a file's own pose has exact
        # ties (a cylinder parallel to the floor), broken by the last bit.
        for _ in range(nstate):
            d.ctrl[:] = np.clip(0.3 * rng.uniform(-1, 1, m.nu) * (hi - lo) / 2, lo, hi)
            mj.mj_step(m, d, every)
            self.q.append(d.qpos.copy())
        self.contacts = self.loose = self.off = self.other_set = 0
        self.worst = 0.0

    def at(self, q):
        m, d = self.m, self.d
        mocap = d.mocap_pos.copy(), d.mocap_quat.copy()
        mj.mj_resetData(m, d)
        d.mocap_pos[:], d.mocap_quat[:] = mocap
        d.qpos[:] = q
        mj.mj_forward(m, d)
        return [
            (tuple(sorted((int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])))),
             np.array([*c.pos, c.dist, *c.frame[:3]]), (int(c.geom1), int(c.geom2)))
            for c in (d.contact[i] for i in range(d.ncon)) if c.dist < c.includemargin
        ]

    def qpos(self, k):
        return [float(x) for x in self.q[k]]

    def compare(self, k, flat):
        """`flat`: nine numbers a contact, body a, body b, position, distance,
        normal; -1 or 0 is the world."""
        ours = np.array(list(flat), float).reshape(-1, 9)
        ours = [(tuple(sorted((max(int(r[0]), 0), max(int(r[1]), 0)))), r[2:]) for r in ours]
        ref = self.at(self.q[k])
        self.contacts += len(ref)
        if collections.Counter(c[0] for c in ref) != collections.Counter(c[0] for c in ours):
            self.other_set += 1
            print("   state", k, "another contact set: ours", len(ours), "MuJoCo", len(ref))
            return
        moved = None
        for c in ref:
            q, j = min(((_dif(c[1], e[1]), j) for j, e in enumerate(ours) if e[0] == c[0]), key=lambda t: t[0][0] + t[0][2])
            e = ours.pop(j)
            if q.max() <= 1e-6:
                continue
            if moved is None:
                rng = np.random.default_rng(k)
                moved = [self.at(self.q[k] + 10.0 ** -(9 + i % 5) * rng.uniform(-1, 1, self.m.nq)) for i in range(24)]
            own, near = np.zeros(3), q
            for z in moved:
                same = [x[1] for x in z if x[2] == c[2]]
                if same:
                    own = np.maximum(own, min((_dif(c[1], x) for x in same), key=lambda t: t[0] + t[2]))
                    near = min([near] + [_dif(e[1], x) for x in same], key=lambda t: t.max())
            if near.max() <= 1e-6 or (q <= 2 * own + 1e-6).all():
                self.loose += 1
            else:
                self.off += 1
                self.worst = max(self.worst, float(q.max()))
                print("   state", k, "geoms", c[2], "position, normal, distance off by", q, "MuJoCo's own", own)
