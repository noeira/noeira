"""Range reads of the published PushT dataset (46 GB, plain HDF5): nothing is downloaded whole."""

from __future__ import annotations

import time
import urllib.request
from pathlib import Path

import urllib3

URL = "https://huggingface.co/DavidSunok/SADL/resolve/main/datasets/pusht_expert_train.h5"
OUT = Path.home() / ".cache/noeira/lewm_pusht/hops"


_cdn = {"url": None}
_pool = urllib3.PoolManager(maxsize=32)


def cdn(refresh=False) -> str:
    """The file's CDN address. The hub's resolver allows 3000 calls per 5 minutes: resolve once, read many."""
    if refresh or _cdn["url"] is None:
        r = urllib.request.Request(URL, headers={"Range": "bytes=0-0"})
        with urllib.request.urlopen(r, timeout=60) as f:
            _cdn["url"] = f.geturl()
    return _cdn["url"]


def fetch(a: int, b: int) -> bytes:
    for k in range(6):
        try:
            r = _pool.request("GET", cdn(), headers={"Range": f"bytes={a}-{b - 1}"}, timeout=60, retries=False)
            if r.status == 206 and len(r.data) == b - a:
                return r.data
            err = RuntimeError(f"HTTP {r.status}, {len(r.data)} bytes for {b - a}")
            if r.status in (401, 403):  # the signed address expired
                cdn(refresh=True)
                continue
        except Exception as e:  # noqa: BLE001  (network: retry, then fail loudly)
            err = e
        time.sleep(1.5 ** k)
    raise RuntimeError(f"range {a}-{b} failed") from err


class Remote:
    """A read-only seekable file over range requests, for h5py's metadata reads."""

    def __init__(self, block=1 << 16):
        with urllib.request.urlopen(urllib.request.Request(URL, headers={"Range": "bytes=0-0"})) as r:
            self.size = int(r.headers["Content-Range"].split("/")[1])
        self.pos, self.block, self.cache = 0, block, {}

    def seek(self, o, w=0):
        self.pos = {0: o, 1: self.pos + o, 2: self.size + o}[w]
        return self.pos

    def tell(self):
        return self.pos

    def read(self, n=-1):
        n = self.size - self.pos if n < 0 else min(n, self.size - self.pos)
        out, end = b"", self.pos + n
        while self.pos < end:
            i = self.pos // self.block
            if i not in self.cache:
                self.cache[i] = fetch(i * self.block, min((i + 1) * self.block, self.size))
            o = self.pos - i * self.block
            part = self.cache[i][o:o + end - self.pos]
            out += part
            self.pos += len(part)
        return out

    def readinto(self, b):
        d = self.read(len(b))
        b[:len(d)] = d
        return len(d)


def span(d, row):
    """(offset, size) in the file of the chunk that holds `row` (a B-tree lookup, not a walk)."""
    q = d.id.get_chunk_info_by_coord((row // d.chunks[0] * d.chunks[0],) + (0,) * (d.ndim - 1))
    return q.byte_offset, q.size
