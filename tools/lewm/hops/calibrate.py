"""What each published encoder gives a graph, without any planning (the SADL half of the probe).

    python tools/lewm/hops/calibrate.py

Per checkpoint, on the same frames:
    one block / random pair   latent length of 5 env steps over that of a random pair
                              (Short Hops' saturation: LeWM PushT 0.25; near 1, distances say nothing)
    rho(latent)               Spearman of latent distance vs true block gap, held-out demo pairs
                              (starts and their own future 5 / 10 / 15 blocks later)
    rho(state)                Spearman of latent distance vs the simulator's own state distance on random pairs
    knn state                 state distance of the 8 nearest latents over that of random pairs (lower: truer neighbours)
    graph blocks at 5/10/15   median path cost for those held-out pairs, and the share it calls far (> 7);
                              *_new: without the replays of the pair's own source demonstration
    H shared, H rank, Z rank  SADL's target: share of H's energy in its mean direction, and the
                              effective rank (exp of the spectrum's entropy) of centred H and Z
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import graph as G  # noqa: E402
import torch  # noqa: E402

NAMES = ("lewm", "sadl_lewm", "intact", "intact_hf", "sadl_intact")


def feat(s):
    """Agent xy, block xy, and the block's angle as an arc on a 60 px arm (all in pixels)."""
    return np.concatenate([s[:, :4], 60 * np.cos(s[:, 4:5]), 60 * np.sin(s[:, 4:5])], 1)


def rank(x):
    x = x - x.mean(0)
    p = np.linalg.eigvalsh(x.T @ x / len(x)).clip(0)
    p = p[p > 0] / p.sum()
    return float(np.exp(-(p * np.log(p)).sum()))


def main():
    rng = np.random.default_rng(0)
    out = {}
    for name in NAMES:
        x, ep, step, state, ev = G.load(name)
        h = G.load(name, "h")[0].astype(np.float64)
        g = G.Graph(x, ep, step, ev, "mps")
        X, S = x[g.sel], feat(state[g.sel])
        a, b = rng.integers(0, len(X), (2, 20000))
        dl, ds = np.linalg.norm(X[a] - X[b], axis=1), np.linalg.norm(S[a] - S[b], axis=1)
        q = rng.choice(len(X), 512, replace=False)
        j = g.dist(g.X[q]).topk(60, largest=False).indices.cpu().numpy()
        near = [np.linalg.norm(S[k[ok][:8]] - S[i], axis=1).mean()          # neighbours from OTHER episodes
                for i, k in zip(q, j) if (ok := ep[g.sel][k] != ep[g.sel][i]).sum() >= 8]
        i0 = np.nonzero(ev)[0].reshape(-1, 4)
        assert (step[i0] - step[i0[:, :1]] == [0, 25, 50, 75]).all()
        lat = np.stack([np.linalg.norm(x[i0[:, k]] - x[i0[:, 0]], axis=1) for k in (1, 2, 3)], 1)
        src = np.load(G.OUT / "sources.npz")["source"]
        path = {"": np.zeros((len(i0), 3)), "_new": np.zeros((len(i0), 3))}
        for r, row in enumerate(i0):
            z0 = torch.from_numpy(x[row[0]]).to("mps")
            for tag, drop in (("", None), ("_new", src[g.ep] == src[ep[row[0]]])):
                for k in (1, 2, 3):
                    path[tag][r, k - 1] = g.waypoint(z0, g.to_goal(torch.from_numpy(x[row[k]]).to("mps"), drop), drop)[1]
        gap = np.tile([5, 10, 15], len(i0))
        fin = {k: np.where(np.isfinite(v), v, 1e6) for k, v in path.items()}
        hh = h[~ev]
        out[name] = r = {
            "nodes": g.n, "d1": g.d1, "block_over_random": g.d1 / float(np.median(dl)),
            "rho_latent_gap": float(spearmanr(lat.ravel(), gap)[0]), 
            "rho_latent_state": float(spearmanr(dl, ds)[0]), "knn_state": float(np.mean(near) / ds.mean()),
            **{f"rho_graph_gap{t}": float(spearmanr(v.ravel(), gap)[0]) for t, v in fin.items()},
            **{f"graph_blocks{t}": np.median(v, 0).tolist() for t, v in fin.items()},
            **{f"far{t}": (v > G.HOP + G.MARGIN).mean(0).tolist() for t, v in fin.items()},
            **{f"no_path{t}": float((v == 1e6).mean()) for t, v in fin.items()}, "succ_also_knn": g.succ_also_knn,
            "H_shared": float((hh.mean(0) ** 2).sum() / (hh ** 2).sum(1).mean()), "H_rank": rank(hh),
            "Z_rank": rank(x[~ev].astype(np.float64))}
        print(name, json.dumps({k: np.round(v, 3).tolist() for k, v in r.items()}), flush=True)
    (G.OUT / "calibration.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
