"""Paired counts and exact McNemar tests over the result files of `evaluate.py`."""
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

OUT = Path.home() / ".cache/noeira/lewm_pusht/hops"
PAIRS = [("direct", "hops"), ("direct", "hops_new"), ("hops_new", "hops"), ("hops", "hops_ctl"), ("hops", "hops_min"),
         ("hops", "oracle"), ("cem", "hops_cem"), ("cem", "hops_new_cem"), ("hops_new_cem", "hops_cem"), ("hops", "hops_cem")]
R = {}
for f in sorted(OUT.glob("result_*.json")):
    d = json.loads(f.read_text())
    R.setdefault(d["model"], {})[d["arm"]] = d
for m, arms in R.items():
    print(f"== {m}")
    for a, d in arms.items():
        print(f"  {a:13s}" + "".join(f"  {k}: {np.mean(v['success']):6.1%} of {len(v['success'])}" for k, v in d["dist"].items()))
    for a, b in PAIRS:
        if a not in arms or b not in arms:
            continue
        line = f"  {a} -> {b}:"
        for k in arms[a]["dist"]:
            if k not in arms[b]["dist"]:
                continue
            x, y = ({(e, s): v for e, s, v in zip(d["eps"], d["starts"], d["dist"][k]["success"])} for d in (arms[a], arms[b]))
            both = sorted(set(x) & set(y))
            x, y = np.array([x[q] for q in both]), np.array([y[q] for q in both])
            up, dn = int((y > x).sum()), int((x > y).sum())
            p = binomtest(up, up + dn).pvalue if up + dn else 1.0
            line += f"  {k}: {(y.mean() - x.mean()) * 100:+.1f} (+{up}/-{dn}, p {p:.1g})"
        print(line)
