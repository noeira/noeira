"""Short Hops' graph (github.com/TalOved1/Short_Hops_WM, `short_hops/solver.py`) over saved latents.

Same construction and settings: a node every block, successor edges cost 1,
the 8 nearest neighbours within 2 d1 cost max(d / d1, 2), Dijkstra from the 8
nodes nearest the current latent to the 8 nearest the goal (+ d / d1).

One difference is a switch. The published code builds the matrix with
`csr_matrix((w, (rows, cols)))`, which SUMS duplicates: a successor that is
also a near neighbour then costs 1 + 2 = 3, not the paper's 1. `dup="sum"` is
the published code, `dup="min"` the paper's text.

One search per goal, backwards from it, replaces one per replan: every node
gets its distance to the goal and its next node on the way.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
from scipy.sparse.csgraph import dijkstra

OUT = Path.home() / ".cache/noeira/lewm_pusht/hops"
KNN, EDGE_CAP, PHI, BLOCK, HOP, MARGIN = 8, 2.0, 2.0, 5, 5, 2.0


def load(name: str, kind="z"):
    """(latents, ep, step, state, is_eval) of every extracted frame, in dataset order."""
    x, e, s, st, ev = [], [], [], [], []
    for f in sorted(OUT.glob("block_????.npz")):
        d = np.load(f)
        x.append(d[f"{name}_{kind}"].astype(np.float32))
        e.append(d["ep"]); s.append(d["step"]); st.append(d["state"]); ev.append(d["eval"])
    return tuple(np.concatenate(v) for v in (x, e, s, st, ev))


class Graph:
    def __init__(self, x, ep, step, is_eval, device, n_eps=4000, dup="sum", seed=0):
        eps = np.unique(ep[~is_eval])
        assert not set(eps) & set(ep[is_eval].tolist())
        eps = np.random.default_rng(seed).choice(eps, min(n_eps, len(eps)), replace=False)
        self.sel = np.nonzero(np.isin(ep, eps) & ~is_eval & (step % BLOCK == 0))[0]
        X, e, s = x[self.sel], ep[self.sel], step[self.sel]
        self.X = torch.from_numpy(X).to(device)
        succ = np.nonzero((e[1:] == e[:-1]) & (s[1:] == s[:-1] + BLOCK))[0]
        self.d1 = float(np.median(np.linalg.norm(X[succ + 1] - X[succ], axis=1)))
        rows, cols, w = [], [], []
        for c in torch.arange(len(X)).split(512):
            d, j = self.dist(self.X[c[0]:c[-1] + 1]).topk(KNN + 1, largest=False)
            d, j = d[:, 1:].cpu().numpy(), j[:, 1:].cpu().numpy()
            keep = d <= EDGE_CAP * self.d1
            rows.append(np.repeat(c.numpy(), KNN)[keep.ravel()]); cols.append(j[keep])
            w.append(np.maximum(d[keep] / self.d1, PHI))
        r, c, v = np.concatenate(rows), np.concatenate(cols), np.concatenate(w).astype(np.float64)
        n = len(X)
        key, skey = r.astype(np.int64) * n + c, succ.astype(np.int64) * n + succ + 1
        both = np.isin(key, skey)
        self.succ_also_knn = float(both.sum() / len(succ))
        if dup == "min":
            r, c, v = r[~both], c[~both], v[~both]
        # reversed (edge u->v stored at [v, u]) with one spare row for the goal
        self.r, self.c = np.concatenate([succ + 1, c]), np.concatenate([succ, r])
        self.v = np.concatenate([np.ones(len(succ)), v])
        self.ep = e
        self.n, self.edges = n, len(self.v)
        self.rev = sp.csr_matrix((self.v, (self.r, self.c)), shape=(n, n + 1))

    def dist(self, q):
        """Euclidean distances (one query: exact; many: through the matrix product, ~1e-4 on d^2 of ~45)."""
        if len(q) == 1:
            return (self.X - q).square().sum(-1).sqrt()[None]
        d = q.square().sum(-1)[:, None] + self.X.square().sum(-1)[None] - 2 * q @ self.X.T
        return d.clamp_min(0).sqrt()

    def near(self, z, drop=None):
        d = self.dist(z[None])[0]
        if drop is not None:
            d = d.masked_fill(torch.from_numpy(drop).to(d.device), float("inf"))
        d, j = d.topk(KNN, largest=False)
        return d.cpu().numpy().astype(np.float64), j.cpu().numpy()

    def to_goal(self, zg, drop=None):
        """(distance to the goal in blocks, next node) for every node; `drop` masks nodes out of the graph."""
        rev = self.rev
        if drop is not None:
            k = ~(drop[self.r] | drop[self.c])
            rev = sp.csr_matrix((self.v[k], (self.r[k], self.c[k])), shape=(self.n, self.n + 1))
        d, j = self.near(zg, drop)
        goal = sp.csr_matrix((np.maximum(d / self.d1, 1e-9), (np.zeros(KNN, int), j)), shape=(1, self.n + 1))
        dist, pred = dijkstra(sp.vstack([rev, goal], format="csr"), directed=True, indices=self.n,
                              return_predecessors=True)
        return dist, pred

    def waypoint(self, z, field, drop=None):
        """(node HOP steps along the shortest path or None if the goal is near, path cost in blocks)."""
        dist, nxt = field
        _, j = self.near(z, drop)
        a = int(j[np.argmin(dist[j])])
        total = float(dist[a])
        if not np.isfinite(total) or total <= HOP + MARGIN:
            return None, total
        for _ in range(HOP):
            if nxt[a] == self.n:
                break
            a = int(nxt[a])
        return a, total
