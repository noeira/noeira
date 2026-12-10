#!/usr/bin/env python3
"""One-step error of a reference checkpoint on STORED frames, in millimetres.

No simulator and no feedback: the model is shown a stored frame of a pair's
`trajectory_0` with `trajectory_1` as the demonstration, and its predicted
actions are compared with the labels. It answers what the training loss does
not: a flow-matching loss weighs small flow times, where a millimetre of
action error is divided by the time, so 0.05 says nothing in millimetres.

    python tools/icil/offline_error.py --ref /workspace/synthicl \\
        --matched evalM/p0 [--mismatch evalX/p0] --resume run/model_20000.pth \\
        --norm-stats run/norm_stats.json --context ends --episodes 30

Reported per context (matched; with `--mismatch`, another task on the same
props; blank): the first action's fingertip error against the label's own
step length, its direction error, the rotation, the jaw, and the error of
the first four actions' sum (what a 4-action execution moves by). The
`mean step` row is the error of always predicting the store's mean action:
a model that is not below it has learned nothing about where to go.

On the pairs a checkpoint was TRAINED on this is the memorisation check.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--ref", type=Path, required=True)
    p.add_argument("--matched", type=Path, required=True)
    p.add_argument("--mismatch", type=Path, default=None)
    p.add_argument("--resume", type=Path, required=True)
    p.add_argument("--norm-stats", type=Path, required=True)
    p.add_argument("--context", choices=["ends", "first"], required=True)
    p.add_argument("--episodes", type=int, default=30)
    p.add_argument("--frames", type=int, default=8, help="frames sampled per episode")
    p.add_argument("--samples", type=int, default=1, help="flow samples averaged per frame")
    p.add_argument("--flow-steps", type=int, default=0,
                   help="Euler steps of the flow at inference (0: the checkpoint's own, 10). 1 is the model's "
                        "one-shot estimate from pure noise: its mean action, with no integration at all")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--backbone", choices=["dino_v2", "dino_v3"], default="dino_v2")
    p.add_argument("--dino-repo", type=Path, default=Path("."))
    p.add_argument("--dino-weights", type=Path, default=Path("."))
    p.add_argument("--views", type=int, choices=[2, 3], default=3)
    p.add_argument("--subgoal", choices=["on", "off"], default="off")
    p.add_argument("--state", choices=["off", "on"], default="off")
    p.add_argument("--labels", choices=["reached", "cmd"], default="reached")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    if args.out is None:
        args.out = args.resume.with_name(f"offline_{args.resume.stem}.json")

    import closed_loop as cl
    import train_reference as tr

    model = cl.Model(args)
    if args.flow_steps > 0:
        model.model.num_inference_timesteps = args.flow_steps
    idx_m = tr.manifest_index(args.matched)
    idx_x = tr.manifest_index(args.mismatch) if args.mismatch is not None else {}
    seeds = [s for s in sorted(idx_m) if args.mismatch is None or s in idx_x][: args.episodes]
    conds = ["matched"] + (["mismatch"] if args.mismatch is not None else []) + ["blank"]
    keys = ("pos", "dir", "rot", "jaw", "pos4", "step", "mean_pos")
    res = {c: {k: [] for k in keys} | {"phase": []} for c in conds}
    rng = np.random.RandomState(args.seed)
    all_labels = []
    plan = []
    for seed in seeds:
        path, _ = idx_m[seed]
        with h5py.File(path, "r") as h:
            g = h["trajectory_0"]
            lab = g["actions_cmd" if args.labels == "cmd" else "actions"][...].astype(np.float64)
            qpos0 = g["qpos"][0]
        n_r = cl.unfold_frames(qpos0)
        T = len(lab)
        frames = sorted(rng.choice(np.arange(n_r, T - 1), size=min(args.frames, T - 1 - n_r), replace=False))
        plan.append((seed, path, lab, frames))
        all_labels.append(lab[n_r: T - 1])
    mean_action = np.concatenate(all_labels).mean(axis=0)

    for seed, path, lab, frames in plan:
        with h5py.File(path, "r") as h:
            g = h["trajectory_0"]
            imgs = [g[k][...] for k in ("images_front", "images_wrist", "images_side")]
            states = g["robot_states"][...].astype(np.float64)
        T = len(lab)
        for cond in conds:
            model.begin("mismatch" if cond == "mismatch" else "matched",
                        idx_x[seed][0] if cond == "mismatch" else path, lab)
            if cond == "blank":
                for k in list(model.batch):
                    if k.startswith("prompt_images") or k in ("prompt_action_seq", "prompt_observation_seq"):
                        model.batch[k] = model.batch[k] * 0
            for t in frames:
                live = np.stack([im[t] for im in imgs])
                pred = np.mean([model.act(live, 1000 * s + int(t), state=tr.tool_state(states[t])[0])
                                for s in range(args.samples)], axis=0)
                tgt = np.stack([lab[t + i] if t + i < T - 1 else np.r_[np.zeros(6), lab[-1, 6]] for i in range(8)])
                r = res[cond]
                step = float(np.linalg.norm(tgt[0, :3]))
                r["step"].append(step * 1000)
                r["pos"].append(float(np.linalg.norm(pred[0, :3] - tgt[0, :3])) * 1000)
                r["mean_pos"].append(float(np.linalg.norm(mean_action[:3] - tgt[0, :3])) * 1000)
                pn = float(np.linalg.norm(pred[0, :3]))
                cosang = float(np.dot(pred[0, :3], tgt[0, :3]) / max(pn * step, 1e-12))
                r["dir"].append(float(np.degrees(np.arccos(np.clip(cosang, -1.0, 1.0)))) if step > 0.004 else float("nan"))
                r["rot"].append(float(np.degrees(np.linalg.norm(pred[0, 3:6] - tgt[0, 3:6]))))
                r["jaw"].append(float((pred[0, 6] >= 0.5) == (tgt[0, 6] >= 0.5)))
                r["pos4"].append(float(np.linalg.norm(pred[:4, :3].sum(0) - tgt[:4, :3].sum(0))) * 1000)
                before_close = lab[t, 6] >= 0.5 and not (lab[:t, 6] < 0.5).any()
                r["phase"].append("approach" if before_close else ("carry" if lab[t, 6] < 0.5 else "after"))

    n = len(res["matched"]["pos"])
    print(f"{args.resume} | {len(seeds)} episodes, {n} frames | context {args.context} | "
          f"flow steps {model.model.num_inference_timesteps} x {args.samples} sample(s) | label step median {np.median(res['matched']['step']):.1f} mm | "
          f"mean-step predictor error median {np.median(res['matched']['mean_pos']):.1f} mm")
    for cond in conds:
        r = res[cond]
        ph = np.array(r["phase"])
        line = (f"  {cond:9s} first action: {np.median(r['pos']):5.1f} mm (p90 {np.percentile(r['pos'], 90):5.1f}) | "
                f"direction {np.nanmedian(r['dir']):5.1f} deg | rot {np.median(r['rot']):4.1f} deg | "
                f"jaw right {np.mean(r['jaw']):.3f} | 4-action sum {np.median(r['pos4']):5.1f} mm")
        for name in ("approach", "carry", "after"):
            sel = ph == name
            if sel.any():
                line += f" | {name} {np.median(np.array(r['pos'])[sel]):.1f}"
        print(line, flush=True)
    args.out.write_text(json.dumps({"args": {k: str(v) for k, v in vars(args).items()}, "results": res}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
