"""Stream PushT episodes over HTTP, encode them with every checkpoint, keep only latents.

    python tools/lewm/hops/extract.py [--blocks 46]

`pusht_expert_train.h5` (46 GB, plain HDF5, 100-frame Blosc chunks) is read by
range requests: nothing but latents touches the disk. 4,000 random episodes are
the graph's (one node every 5 steps, as in Short Hops) and 200 others the
evaluation (one start each, goals 25 / 50 / 75 steps later from the SAME
start). Resumable: one .npz per 100 episodes.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import hdf5plugin  # noqa: F401  (registers Blosc)
import h5py
import numpy as np
import torch
from numcodecs import blosc

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import NAMES, Model  # noqa: E402
from remote import OUT, Remote, fetch, span  # noqa: E402

OFFSETS = (25, 50, 75)


def column(d, lo, hi):
    """Rows [lo, hi) of an uncompressed column."""
    n = d.chunks[0]
    assert not d.id.get_create_plist().get_nfilters()
    parts = [np.frombuffer(fetch(o, o + z), d.dtype).reshape((n,) + d.shape[1:])
             for o, z in (span(d, r) for r in range(lo // n * n, hi, n))]
    return np.concatenate(parts)[lo - lo // n * n:][:hi - lo]


def leave_if_short():
    """The laptop is shared: give everything back (exit 75, resumable) when disk or memory is short."""
    out = subprocess.run(["/usr/bin/memory_pressure", "-Q"], capture_output=True, text=True).stdout
    free = int(out.rsplit(":", 1)[1].strip().rstrip("%"))
    disk = shutil.disk_usage(OUT).free / 1e9
    if free < 15 or disk < 3.0:
        print(f"leaving: memory {free} % free, disk {disk:.1f} GB", flush=True)
        sys.exit(75)


def split(ep_len, n_graph, n_eval, seed=42):
    """Random episodes, in dataset order; the evaluation draw is uniform over valid START ROWS, like swm's."""
    rng = np.random.default_rng(seed)
    w = np.maximum(ep_len.astype(int) - max(OFFSETS), 0)
    ev = np.sort(rng.choice(len(ep_len), n_eval, replace=False, p=w / w.sum()))
    start = np.array([rng.integers(0, ep_len[e] - max(OFFSETS)) for e in ev])
    gr = rng.choice(np.setdiff1d(np.arange(len(ep_len)), ev), n_graph, replace=False)
    return np.sort(np.concatenate([ev, gr])), ev, start


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", type=int, default=4000)
    ap.add_argument("--eval", type=int, default=200)
    ap.add_argument("--device", default="mps")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    h = h5py.File(Remote(), "r")
    c = {k: h[k][:] for k in ("ep_len", "ep_offset")}
    assert np.array_equal(c["ep_offset"], np.concatenate([[0], np.cumsum(c["ep_len"])[:-1]]))
    eps, ev, start = split(c["ep_len"], a.graph, a.eval)
    np.savez(OUT / "split.npz", eps=eps, eval_ep=ev, eval_start=start)
    blocks = [eps[i:i + 100] for i in range(0, len(eps), 100)]
    e2s = dict(zip(ev.tolist(), start.tolist()))
    models = [Model(n, a.device) for n in NAMES]
    pix = h["pixels"]
    pool = ThreadPoolExecutor(8)

    def get(s):
        return np.frombuffer(blosc.decompress(fetch(s[0], s[0] + s[1])), np.uint8).reshape(100, 224, 224, 3)
    e0 = int(eps[0])
    r0 = int(c["ep_offset"][e0])
    assert np.array_equal(get(span(pix, r0)), pix[r0 // 100 * 100:r0 // 100 * 100 + 100])
    for k in ("action", "state"):
        assert np.array_equal(column(h[k], r0, r0 + 50), h[k][r0:r0 + 50], equal_nan=True)
    ends = [h["episode_idx"][r0], h["step_idx"][r0], h["step_idx"][r0 + int(c["ep_len"][e0]) - 1]]
    assert ends == [e0, 0, c["ep_len"][e0] - 1], ends
    print("direct reads == h5py; episode rows as expected", flush=True)
    for bi, b in enumerate(blocks):
        f = OUT / f"block_{bi:04d}.npz"
        if f.exists():
            continue
        leave_if_short()
        t0 = time.time()
        rows, ep, step, kind = [], [], [], []
        for e in b.tolist():
            off = int(c["ep_offset"][e])
            pick = range(0, int(c["ep_len"][e]), 5) if e not in e2s else [e2s[e] + k for k in (0, *OFFSETS)]
            for s in pick:
                rows.append(off + s); ep.append(e); step.append(s); kind.append(e in e2s)
        rows = np.array(rows)
        chunks = np.unique(rows // 100)
        lat = {f"{n}_{x}": np.zeros((len(rows), 192), np.float16) for n in NAMES for x in "hz"}

        spans = [span(pix, int(i) * 100) for i in chunks]  # h5py: main thread only
        keep = {}
        for g in range(0, len(chunks), 8):  # 8 chunks in flight: ~120 MB of frames
            for i, x in zip(chunks[g:g + 8], pool.map(get, spans[g:g + 8])):
                at = np.nonzero(rows // 100 == i)[0]
                u = torch.from_numpy(x[rows[at] % 100].copy())
                for m in models:
                    H, Z = m.encode(u)
                    lat[m.name + "_h"][at], lat[m.name + "_z"][at] = H.cpu().numpy(), Z.cpu().numpy()
                for j in at:
                    if kind[j] and step[j] == e2s[ep[j]]:
                        keep[f"start_{ep[j]}"] = x[rows[j] % 100].copy()
        # the small columns, one episode at a time (its rows span at most two 8 KB / 56 KB chunks)
        sp = {e: (int(c["ep_offset"][e]), int(c["ep_offset"][e] + c["ep_len"][e])) for e in b.tolist()}
        st = dict(zip(sp, pool.map(lambda q: column(h["state"], *q), sp.values())))
        lat["state"] = np.stack([st[e][k] for e, k in zip(ep, step)])
        for e in set(b.tolist()) & set(e2s):  # the 5 actions before the start, zero-padded
            w = column(h["action"], sp[e][0], sp[e][0] + e2s[e] + 1)[max(0, e2s[e] - 5):e2s[e]]
            keep[f"hist_{e}"] = np.concatenate([np.zeros((5 - len(w), 2), w.dtype), w])
        np.savez(f.with_suffix(".tmp.npz"), row=rows, ep=np.array(ep), step=np.array(step), eval=np.array(kind), **lat, **keep)
        f.with_suffix(".tmp.npz").rename(f)
        print(f"block {bi + 1}/{len(blocks)}  {len(rows)} frames, {len(chunks)} chunks, {time.time() - t0:.1f} s", flush=True)
    print("EXTRACT DONE", flush=True)


if __name__ == "__main__":
    main()
