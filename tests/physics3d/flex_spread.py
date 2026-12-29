"""How far MuJoCo's own step moves when its state moves by round-off, and a
comparison of contacts by place: what the shell gates judge a step against.

MuJoCo 4.2 merges the contacts of a cloth that fall on one place
(`dedupFlexPreContacts`): of the copies its triangles made it keeps the one with
the smallest distance. The copies of a shared vertex or edge have the same
distance up to the last bits, so round-off chooses the triangle, and with it the
weights and the normal: on a towel over a box, velocities 1e-15 apart end
1e-5 to 1e-3 apart after ONE step, the number of contacts unchanged. No other
build can follow such a step to round-off. `Spread` measures it, step by step:
a few kicked copies on every step, and `MORE` on a step where the engine under
test is not MuJoCo's (`recheck`). A few are not enough there: MuJoCo's bits
favour one side of some ties, and one that turns for 31 kicks of 200 is missed by
four copies every other time.
"""

import mujoco
import numpy as np


MORE = 200


def counts(d):
    """(contacts, contacts of a flex with itself, of two flexes)."""
    n = d.ncon
    if n == 0:
        return 0, 0, 0
    f = d.contact.flex[:n]
    both = (f[:, 0] >= 0) & (f[:, 1] >= 0)
    same = f[:, 0] == f[:, 1]
    return n, int((both & same).sum()), int((both & ~same).sum())


def own_counts(m, qpos, n=60):
    """MuJoCo's numbers of contacts at `qpos` moved by 1e-16 (0 and the two signs)."""
    rng = np.random.default_rng(0)
    d = mujoco.MjData(m)
    out = set()
    q = np.array(qpos)
    for _ in range(n):
        d.qpos[:] = q + rng.choice([-1e-16, 0, 1e-16], m.nq)
        mujoco.mj_forward(m, d)
        out.add(int(d.ncon))
    return sorted(out)


def list_off(d, pos, tol):
    """How many of `pos` (this engine's contacts, in its order) are not, at
    their index, a contact of the pair MuJoCo lists there: the pairs' order is
    held, not the order of one pair's contacts."""
    p = np.array(pos).reshape(-1, 3)
    q = np.array(d.contact.pos).reshape(-1, 3)
    pair = np.c_[d.contact.geom, d.contact.flex]
    free = np.ones(len(q), bool)
    off = 0
    for i in range(len(p)):
        like = free & (pair == pair[i]).all(1) & (np.abs(q - p[i]).max(1) <= tol)
        if like.any():
            free[np.flatnonzero(like)[0]] = False
        else:
            off += 1
    return off


class Spread:
    """Steps copies of MuJoCo's state, kicked by round-off, one step."""

    def __init__(self, m, kicks=4):
        self.m, self.kicks = m, kicks
        self.a, self.b = mujoco.MjData(m), mujoco.MjData(m)
        self.rng = np.random.default_rng(0)
        self.start = mujoco.MjData(m)

    def recheck(self, after, ours_v, tol, same_it=True):
        """After MuJoCo's step to `after`: the last `step`'s answer again, from
        `MORE` copies if the velocities `ours_v` are farther from MuJoCo's than
        `tol` and ten times the spread found, or if the solver's iterations
        differ (`same_it` False) where the copies' did not."""
        off = float(np.abs(np.asarray(ours_v, float) - after.qvel).max())
        dq, dv, _, its = self.last
        if off <= max(tol, 10 * max(dq, dv)) and (same_it or not its):
            return self.last
        return self._kick(self.start, MORE, self.last)

    def step(self, d):
        mujoco.mj_copyData(self.start, self.m, d)
        self.last = self._kick(d, self.kicks, (0.0, 0.0, True, True))
        return self.last

    def _kick(self, d, kicks, last):
        """`d` is left alone. (largest |d qpos|, largest |d qvel|, whether the
        counts of contacts hold, whether the solver's iterations do)."""
        m = self.m
        mujoco.mj_copyData(self.a, m, d)
        mujoco.mj_step(m, self.a)
        ref = counts(self.a)
        it = int(self.a.solver_niter[0])
        dq, dv, same_n, same_it = last
        for _ in range(kicks):
            b = self.b
            mujoco.mj_copyData(b, m, d)
            b.qpos += 1e-16 * self.rng.integers(-5, 6, m.nq)
            b.qvel += 1e-15 * self.rng.integers(-2, 3, m.nv)
            mujoco.mj_step(m, b)
            dq = max(dq, float(np.abs(b.qpos - self.a.qpos).max()))
            dv = max(dv, float(np.abs(b.qvel - self.a.qvel).max()))
            same_n = same_n and counts(b) == ref
            same_it = same_it and int(b.solver_niter[0]) == it
        return dq, dv, same_n, same_it


def match(ours, theirs):
    """Contacts paired one to one by place, whatever their order and their
    elements. Rows of (dist, pos, normal), the normal up to its sign. Returns
    (worst of |d dist| and |d pos|, worst |d normal|)."""
    ours = np.asarray(ours, float).reshape(-1, 7)
    theirs = np.asarray(theirs, float).reshape(-1, 7)
    if len(ours) != len(theirs):
        return np.inf, np.inf
    left = np.ones(len(ours), bool)
    worst = worst_n = 0.0
    for t in theirs:
        i = np.flatnonzero(left)
        g = np.abs(ours[i, :4] - t[:4]).max(axis=1)
        n = np.minimum(np.abs(ours[i, 4:] - t[4:]).max(axis=1), np.abs(ours[i, 4:] + t[4:]).max(axis=1))
        # among those at the place, the nearest normal
        k = int(np.lexsort((n, np.maximum(g, 1e-9)))[0])
        worst, worst_n = max(worst, float(g[k])), max(worst_n, float(n[k]))
        left[i[k]] = False
    return worst, worst_n


def rows(d, only_self=None):
    """MuJoCo's contacts as `match` takes them: all, or (True) a flex's with
    itself, or (False) the others."""
    n = d.ncon
    if n == 0:
        return np.zeros((0, 7))
    c = d.contact
    r = np.concatenate([c.dist[:n, None], c.pos[:n], c.frame[:n, :3]], axis=1)
    if only_self is None:
        return r
    f = c.flex[:n]
    s = (f[:, 0] >= 0) & (f[:, 0] == f[:, 1])
    return r[s if only_self else ~s]
