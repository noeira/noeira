"""Which source demonstration each `pusht_expert_train` episode replays (episodes that share a start state).

    python tools/lewm/hops/sources.py        -> ~/.cache/noeira/lewm_pusht/hops/sources.npz
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import hdf5plugin  # noqa: F401
import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from remote import OUT, Remote, fetch, span  # noqa: E402

h = h5py.File(Remote(), "r")
L, O = h["ep_len"][:], h["ep_offset"][:].astype(np.int64)
d = h["state"]
width = d.dtype.itemsize * d.shape[1]
spans = {int(c): span(d, int(c) * d.chunks[0]) for c in np.unique(O // d.chunks[0])}


def first(o):  # one 56-byte row per episode
    a, _ = spans[int(o // d.chunks[0])]
    a += int(o % d.chunks[0]) * width
    return np.frombuffer(fetch(a, a + width), d.dtype)


with ThreadPoolExecutor(32) as pool:
    S = np.stack(list(pool.map(first, O)))
assert np.array_equal(S[0], d[0]) and np.array_equal(S[777], d[int(O[777])])
_, src = np.unique(np.round(S[:, :5], 3), axis=0, return_inverse=True)
src = src.ravel()
n = np.bincount(src)
np.savez(OUT / "sources.npz", start=S, source=src, ep_len=L, ep_offset=O)
print(f"{len(L)} episodes, {len(n)} distinct start states; episodes per start: "
      f"min {n.min()}, median {np.median(n):.0f}, max {n.max()}; starts seen once {np.sum(n == 1)}")
print("runs of consecutive episodes with one source:", 1 + int((np.diff(src) != 0).sum()))
for k in (1000, 2000, 4000):
    r = np.random.default_rng(0)
    g, t = r.permutation(len(L))[:k], r.permutation(len(L))[:2000]
    c = np.array([(src[np.setdiff1d(g, [e])] == src[e]).sum() for e in t[:500]])
    print(f"  random graph of {k}: siblings of a test episode in it: median {np.median(c):.0f}, none for {(c == 0).mean():.1%}")
