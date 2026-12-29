"""PushT from the same 200 starts at 25 / 50 / 75 steps: does a graph of the training data help Direct?

    python tools/lewm/hops/evaluate.py --model intact_hf --arms hold direct hops hops_min oracle
    python tools/lewm/hops/evaluate.py --model intact_hf --arms cem hops_cem --n 100

    hold      no action (what the success test gives for free)
    direct    INTACT's plan straight at the goal
    hops      Short Hops around it, as published (a waypoint when the goal is > 7 blocks away
              by the graph, unless the straight plan is predicted to end within one block)
    hops_min  the same with the paper's successor cost (see graph.py)
    hops_new  hops, with every replay of the test episode's own source demonstration out of the
              graph (sources.py: the dataset replays few demonstrations many times)
    hops_ctl  hops_new's control: the replays of ANOTHER demonstration are taken out
    oracle    waypoints from the demonstration itself (+25, +50, goal): the ceiling for hops
    cem, hops_cem, hops_new_cem   the same with LeWM's CEM (300 samples, 30 iterations, 30 elites)

The benchmark's protocol (stable-worldmodel 0.0.6, its own PushT): budget = twice
the goal distance, 5 blocks per plan, success latched over the budget. The first
frame is the dataset's, the others are rendered. One JSON per (model, arm).
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import graph as G  # noqa: E402
from models import CKPT, Model  # noqa: E402


def _pusht():
    """swm's PushT, unmodified, without the package `__init__`s (they import its whole training stack)."""
    root = Path(importlib.util.find_spec("stable_worldmodel").submodule_search_locations[0])
    for name, path in (("stable_worldmodel", root), ("stable_worldmodel.envs", root / "envs"),
                       ("stable_worldmodel.envs.pusht", root / "envs/pusht")):
        m = types.ModuleType(name)
        m.__path__ = [str(path)]
        sys.modules[name] = m
    importlib.import_module("stable_worldmodel.utils")
    return importlib.import_module("stable_worldmodel.envs.pusht.env").PushT


PushT = _pusht()

OUT = G.OUT
STATS = json.loads((CKPT / "sadl_intact/action_stats.json").read_text())
MEAN, STD = np.array(STATS["mean"]), np.array(STATS["std"])


def pairs():
    s = np.load(OUT / "split.npz")
    start, hist = {}, {}
    for f in sorted(OUT.glob("block_????.npz")):
        d = np.load(f)
        for k in d.files:
            if k.startswith("start_"):
                start[int(k[6:])] = d[k]
            elif k.startswith("hist_"):
                hist[int(k[5:])] = d[k]
    ok = [i for i, e in enumerate(s["eval_ep"]) if int(e) in start]
    return s["eval_ep"][ok], s["eval_start"][ok], start, hist


def make_env(state, goal):
    env = PushT()
    env.reset(seed=0)
    env._set_state(state.astype(np.float64))
    env._set_goal_state(goal.astype(np.float64))
    return env


def run(model, arm, dist, P, graphs, seed):
    zs, st, hist = P["z"], P["state"], P["hist"]
    n, g = len(zs), dist // 25
    dev = model.device
    goal = torch.from_numpy(zs[:, g]).to(dev)
    envs = [make_env(st[i, 0], st[i, g]) for i in range(n)]
    z = torch.from_numpy(zs[:, 0]).to(dev)
    prev = torch.from_numpy(((hist - MEAN) / STD).reshape(n, 10).astype(np.float32)).to(dev)
    done, when = np.zeros(n, bool), np.full(n, -1)
    log = {"far": 0, "veto": 0, "waypoint": 0, "plans": 0, "first_d": [None] * n}
    gr = graphs.get("min" if arm == "hops_min" else "sum") if "hops" in arm else None
    other = 0 if "new" in arm else 92      # the control masks some other demonstration (185 in all)
    drop = [gr.source == (P["source"][i] + other) % 185 for i in range(n)] if gr and ("new" in arm or "ctl" in arm) else [None] * n
    fields = [gr.to_goal(goal[i], drop[i]) for i in range(n)] if gr else None
    gen = torch.Generator().manual_seed(seed)

    def plan(idx, target):
        if "cem" in arm:
            r = [model.cem(z[i], t, gen) for i, t in zip(idx, target)]
            return torch.stack([a for a, _ in r]), np.array([c for _, c in r])
        p, end = model.direct(z[idx], target, prev[idx])
        return p.clone(), (end - target).square().sum(-1).cpu().numpy()

    for k in range(2 * dist // 25):
        live = np.nonzero(~done)[0]
        if not len(live):
            break
        log["plans"] += len(live)
        if arm == "hold":
            acts = np.zeros((len(live), 25, 2))
        else:
            target = goal[live]
            if arm == "oracle":
                target = torch.from_numpy(zs[live, min(k + 1, g)]).to(dev)
            p, cost = plan(live, target)
            if gr:
                far, way = [], []
                for a, i in enumerate(live):
                    node, d = gr.waypoint(z[i], fields[i], drop[i])
                    if k == 0:
                        log["first_d"][i] = d if np.isfinite(d) else None
                    if node is None:
                        continue
                    log["far"] += 1
                    if cost[a] <= gr.d1 ** 2:
                        log["veto"] += 1
                        continue
                    far.append(a); way.append(node)
                if far:
                    log["waypoint"] += len(far)
                    p[far] = plan(live[far], gr.X[way])[0]
            prev[live] = p[:, -1]
            acts = p.cpu().numpy().reshape(len(live), 25, 2) * STD + MEAN
        frames = []
        for a, i in enumerate(live):
            for t in range(25):
                if envs[i].step(acts[a, t])[2]:
                    done[i], when[i] = True, 25 * k + t + 1
                    break
            frames.append(envs[i].render())
        z[live] = model.encode(torch.from_numpy(np.stack(frames)))[1]
    return done, when, log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--dists", nargs="+", type=int, default=[25, 50, 75])
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--n-eps", type=int, default=4000)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    x, ep, step, state, is_eval = G.load(a.model)
    eps, starts, frame, hist = pairs()
    pick = np.sort(np.random.default_rng(1).permutation(len(eps))[:a.n])
    eps, starts = eps[pick], starts[pick]
    row = {(int(e), int(s)): i for i, (e, s) in enumerate(zip(ep, step)) if is_eval[i]}
    at = np.array([[row[int(e), int(s) + o] for o in (0, 25, 50, 75)] for e, s in zip(eps, starts)])
    P = {"z": x[at], "state": state[at], "hist": np.stack([hist[int(e)] for e in eps]),
         "source": np.load(OUT / "sources.npz")["source"][eps]}
    model = Model(a.model, a.device)

    # the simulator must draw the dataset's own picture, and the encoder give the saved latent
    px = [np.abs(make_env(P["state"][i, 0], P["state"][i, 1]).render().astype(int) - frame[int(eps[i])]).mean() for i in range(min(8, len(eps)))]
    u = torch.from_numpy(np.stack([frame[int(e)] for e in eps[:8]]))
    dz = np.abs(model.encode(u)[1].cpu().numpy() - P["z"][:8, 0]).max()
    print(f"{a.model}: {len(eps)} starts; render vs dataset mean |d| {np.mean(px):.3f} / 255; re-encoded latent max |d| {dz:.4f}", flush=True)
    assert np.mean(px) < 1.0 and dz < 0.02

    graphs = {}
    for dup, arms in (("sum", {"hops", "hops_cem", "hops_new", "hops_new_cem", "hops_ctl"}), ("min", {"hops_min"})):
        if arms & set(a.arms):
            t = time.time()
            graphs[dup] = q = G.Graph(x, ep, step, is_eval, a.device, a.n_eps, dup)
            q.source = np.load(OUT / "sources.npz")["source"][q.ep]
            print(f"  replays of the test demo in the graph: median "
                  f"{np.median([len(set(q.ep[q.source == k])) for k in P['source']]):.0f} episodes", flush=True)
            print(f"  graph[{dup}] {q.n} nodes, {q.edges} edges, d1 {q.d1:.3f}, successor is also a neighbour "
                  f"{q.succ_also_knn:.1%}, {time.time() - t:.0f} s", flush=True)
    for arm in a.arms:
        f = OUT / f"result_{a.model}_{arm}{a.tag}.json"
        res = {"model": a.model, "arm": arm, "eps": eps.tolist(), "starts": starts.tolist(), "n_eps": a.n_eps, "dist": {}}
        for dist in a.dists:
            t = time.time()
            done, when, log = run(model, arm, dist, P, graphs, 42)
            res["dist"][dist] = {"success": done.astype(int).tolist(), "when": when.tolist(), **log}
            f.write_text(json.dumps(res))
            print(f"  {arm:9s} {dist:3d} steps: {done.mean():6.1%}  ({done.sum()}/{len(done)})  waypoints on "
                  f"{log['waypoint']}/{log['plans']} plans, vetoed {log['veto']}  {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    main()
