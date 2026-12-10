#!/usr/bin/env python3
"""Train the SynthICL REFERENCE model on a noeira pseudo-demonstration store.

Step P2 of the track (`noeira/experimental/icil/README.md`): the released PyTorch
model is the ORACLE for the data (`examples/so101/icil_generate.mojo`) and,
later, for a Mojo inference port. It is not the supported path for anything.

    python tools/icil/train_reference.py --ref /workspace/synthicl \\
        --dataset-dir /workspace/icil/store --out /workspace/icil/run1 \\
        --backbone dino_v2 --views 3 --subgoal off --max-steps 20000

WHAT IS THE REFERENCE'S AND WHAT IS NOT
---------------------------------------
The model (`icil.policy.fm_flowact_icil.FmFlowActICIL`), the dataset class
(`icil.data.pseudo_demo_dataset.PseudoDemoDataset`) and the configuration
(`scripts/train.py`'s `make_configs`) are imported from the reference checkout
(`--ref`, Apache-2.0, github.com/sNiper-Qian/synthicl) and used as they are.
This file is only the loop around them, because the gate needs three things
the released loop does not have:

* A STEP BUDGET. The released loop counts epochs (2,000 by default).
* THE CONTEXT TEST (the track's P2 gate). On held-out episodes, the action
  loss with the episode's own context, with ANOTHER episode's context, and
  with a blank one — same frames, same noise, same flow times (the RNG is
  re-seeded before each). A model that reads the scene and not the
  demonstration scores the same on all three.
* CONFIGURATION THE RELEASE HARD-CODES: the camera list, the backbone, the
  auxiliary subgoal head.

THE LOADER SHIPS 8 TARGET FRAMES PER EPISODE, NOT 80 (`PresampledTargets`)
-------------------------------------------------------------------------
The reference dataset returns every target trajectory padded to 80 frames
(155 MB an item, 1.2 GB a batch of 8), and the model's `forward` then keeps 8
random timesteps of each. Building an item costs 0.15 s; carrying the batch
through collate, shared memory, pinning and upload is what held the run at
0.9 steps/s with the GPU idle (27 Nov, 5 or 7 workers alike). The wrapper
draws the 8 timesteps in the loader by the model's own rule (`randperm(T)[:8]`,
with replacement only when T < 8) and marks them all valid, so `forward`
keeps all 8: the same samples, a tenth of the bytes. Off with
`--full-targets`, and never on with `--subgoal on` (that head reads the whole
trajectory) or in `--control` (it compares whole targets).

A DEMONSTRATION OF MORE THAN SIX FRAMES LOSES ITS END (`--context ends`)
----------------------------------------------------------------------
The reference loader shows `prompt_length` = 6 context frames and cuts a
longer list from the END. `icil_generate.mojo` writes the start, then the
last frame of every move: 7 for onto / beside / displace (75 % of the store,
measured 27 Nov), up to 8 for random. Cut at six, the frame after the gripper
has left — the task's result, unoccluded — is never shown, and an 8-frame
random task loses the release itself. `--context ends` (the default) drops
from the MIDDLE instead: the hover over the prop before the grasp, then the
lift, both of which their neighbours already show. `--context first` is the
reference's cut; run2 (27 Nov) was trained with it.
⚠ `assigned_wps` still numbers the moves as stored: with `--subgoal on` the
subgoal frame of a dropped move is its successor's.

TWO SWITCHES THE RELEASE LEAVES OFF, FOR DIAGNOSIS (`--state`, `--labels`)
-------------------------------------------------------------------------
`--state on`: the tool's pose is given to the action decoder, through the
reference's own `obs_keys` path. The released configuration is RGB-only:
where the gripper is has to be read from pixels in which it covers a few
tokens. What is given is `tool_state`, ten numbers made at load from the
stored `robot_states` row: fingertip point, finger axis, pinch axis, jaw.
⚠ NOT the stored rotation vector: a gripper pointing down is a half-turn
from the identity, exactly where a rotation vector flips sign on a degree of
lean.
`--labels cmd`: train on `actions_cmd`, the steps of the COMMANDED pose,
instead of `actions`, the steps the tool reached. A reached step's length
depends on the arm's lag, which no single frame shows. ⚠ The reference
computes its action range from `actions` whatever the key: the range is
recomputed here for the key in use. A checkpoint must be evaluated with the
switches it was trained with (`closed_loop.py`, `offline_error.py`).

THE ACTION SCALE (`--action-norm std`, the default)
---------------------------------------------------
The reference maps each action dimension to [0, 1] by its MIN and MAX over
the store, and the flow adds noise of standard deviation 1. On our store the
six motion dimensions then have a standard deviation of 0.10-0.23 (a
variance of 0.026 against the noise's 1): the extremes are set by a few
catch-up frames, and a typical step is a small wobble around 0.5. A model
that predicts the noise and the MEAN action already sits at a loss of 0.057,
which is where run2 ended after 20,000 steps (0.050), 12.5 mm off on a 17 mm
step; and 48 pairs were not memorised in 3,000 steps (13 mm on their own
frames, 30 Nov). `std` writes a range of mean -/+ half a standard deviation
into the stats the reference normalises with, so every dimension has unit
variance and a millimetre weighs in the loss. `minmax` is the reference's.
Nothing else changes: the checkpoint's `norm_stats.json` carries the range.

THE GATE: `--control MATCHED_DIR MISMATCH_DIR --resume model.pth`
----------------------------------------------------------------
No training. Two held-out stores from `icil_generate.mojo` with the same
seeds, the second with `--mismatch`: wherever both kept a draw (joined on the
manifests' `seed_0`), `trajectory_0` is the same file content in both, and
`trajectory_1` is the same task in one and ANOTHER TASK ON THE SAME PROPS in
the other. The target is forced to `trajectory_0` and the script REFUSES to
go on if the two stores' targets differ. Four contexts on the same targets,
noise and flow times: matched, other task on the same props, another
episode's, blank. Ratios of the mean action loss come with a bootstrap
interval over paired batches. The track's pass line: matched <= 0.7 x the
lower of the others, interval excluding 1.

`--backbone dino_v2`: the reference's own switch (`DINOv2BackBone`, ViT-S/14
through torch.hub, public weights), at 224 px so the grid stays 16 x 16. The
released configuration is DINOv3 ViT-S/16+ at 256 px, whose weights are gated;
`--backbone dino_v3 --dino-repo ... --dino-weights ...` runs that.

⚠ CUDA ONLY: the reference's `Latte` builds a CUDA memory tracer in its
constructor.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch
from torch.amp import GradScaler, autocast

VIEW_KEYS = ["images_front", "images_wrist", "images_side"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--ref", type=Path, required=True, help="the SynthICL checkout")
    p.add_argument("--dataset-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--backbone", choices=["dino_v2", "dino_v3"], default="dino_v2")
    p.add_argument("--dino-repo", type=Path, default=Path("."))
    p.add_argument("--dino-weights", type=Path, default=Path("."))
    p.add_argument("--views", type=int, choices=[2, 3], default=3)
    p.add_argument("--subgoal", choices=["on", "off"], default="off",
                   help="the auxiliary next-subgoal image head (the paper: it helps from ~30 K pairs)")
    p.add_argument("--batch-size", type=int, default=8,
                   help="episodes per batch; each gives 8 sampled timesteps")
    p.add_argument("--max-steps", type=int, default=20000)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--grad-clip", type=float, default=None,
                   help="the gradient norm's clip (default: the reference's, 1.0). The norm BEFORE the clip is logged")
    p.add_argument("--warmup", type=int, default=0, help="steps of linear learning-rate warm-up")
    p.add_argument("--dropout", type=float, default=None, help="default: the reference's, 0.1, in both transformers")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--train-split", type=float, default=0.95)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--eval-batches", type=int, default=24)
    p.add_argument("--save-every", type=int, default=5000)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda")
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--context", choices=["ends", "first"], default="ends",
                   help="which six frames of a longer demonstration are shown (see the module docstring)")
    p.add_argument("--state", choices=["off", "on"], default="off",
                   help="give the tool's robot_states row to the action decoder (the release is RGB-only)")
    p.add_argument("--labels", choices=["reached", "cmd"], default="reached",
                   help="the store's `actions` (reached steps) or `actions_cmd` (commanded steps)")
    p.add_argument("--action-norm", choices=["std", "minmax"], default="std",
                   help="unit-variance actions, or the reference's min-max to [0, 1] (see the module docstring)")
    p.add_argument("--profile-steps", type=int, default=0,
                   help="no training run: time N steps phase by phase, print the GPU's top operations, exit")
    p.add_argument("--full-targets", action="store_true",
                   help="ship whole padded target trajectories, as the reference loader does")
    p.add_argument("--control", type=Path, nargs=2, default=None, metavar=("MATCHED_DIR", "MISMATCH_DIR"),
                   help="no training: the paired gate on two held-out stores (needs --resume and --norm-stats)")
    p.add_argument("--norm-stats", type=Path, default=None, help="the training run's norm_stats.json")
    p.add_argument("--control-batch", type=int, default=4)
    args = p.parse_args()
    if args.backbone == "dino_v3" and (not args.dino_repo.is_dir() or not args.dino_weights.is_file()):
        p.error("--backbone dino_v3 needs --dino-repo (a clone) and --dino-weights (the .pth)")
    if args.control is not None and (args.resume is None or args.norm_stats is None):
        p.error("--control needs --resume (the checkpoint) and --norm-stats (its run's norm_stats.json)")
    if not (args.ref / "scripts" / "train.py").is_file():
        p.error(f"--ref is not a SynthICL checkout: {args.ref}")
    return args


def reference_configs(args: argparse.Namespace):
    """The released configuration, then this run's overrides."""
    spec = importlib.util.spec_from_file_location("synthicl_train", args.ref / "scripts" / "train.py")
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    shim = argparse.Namespace(
        dataset_dir=args.dataset_dir, dino_repo=args.dino_repo, dino_weights=args.dino_weights,
        checkpoint_dir=args.out, batch_size=args.batch_size, train_split=args.train_split,
        seed=args.seed, device=args.device, epochs=1, num_workers=args.num_workers,
        eval_frequency=args.eval_every, save_frequency=args.save_every,
    )
    dataset, model, shared, act, trainer = ref.make_configs(shim)
    keys = VIEW_KEYS[: args.views]
    shared.image_keys = keys
    act.image_aux_num_views = len(keys)
    act.use_image_as_auxiliary = args.subgoal == "on"
    trainer.lr = args.lr
    if getattr(args, "grad_clip", None) is not None:
        trainer.grad_clip_norm = args.grad_clip
    if getattr(args, "dropout", None) is not None:
        model.dropout = args.dropout
        act.dropout = args.dropout
    if args.backbone == "dino_v2":
        size = (224, 224)   # 224 / 14 = the same 16 x 16 grid as 256 / 16
        model.vision_backbone = "dino_v2"
        model.patch_size = 14
        model.image_size = size
        shared.image_size = size
        act.vision_backbone = "dino_v2"
        act.patch_size = 14
        act.image_size = size
        act.input_shapes = {"observation.images.top": [3, 224, 224]}
    if getattr(args, "state", "off") == "on":
        shared.obs_keys = [TOOL_STATE]
        model.obs_dim = TOOL_STATE_DIM
        act.input_shapes = {**act.input_shapes, "observation.state": [TOOL_STATE_DIM]}
    if getattr(args, "labels", "reached") == "cmd":
        shared.action_key = "actions_cmd"
    return dataset, model, shared, act, trainer


TOOL_STATE = "tool_state"
TOOL_STATE_DIM = 10


def tool_state(robot_states):
    """`robot_states` rows (fingertip point, rotation vector of the gripper
    frame, jaw) as `tool_state` rows: fingertip point, finger axis (the
    frame's -z), pinch axis (its +x), jaw."""
    import numpy as np

    rs = np.asarray(robot_states, dtype=np.float64).reshape(-1, 7)
    rv = rs[:, 3:6]
    th = np.linalg.norm(rv, axis=1, keepdims=True)
    k = rv / np.maximum(th, 1e-12)
    c, s = np.cos(th), np.sin(th)

    def rotate(v):
        v = np.broadcast_to(np.asarray(v, dtype=np.float64), k.shape)
        return v * c + np.cross(k, v) * s + k * (k * v).sum(axis=1, keepdims=True) * (1.0 - c)

    gx = rotate([1.0, 0.0, 0.0])
    fz = -rotate([0.0, 0.0, 1.0])
    return np.concatenate([rs[:, :3], fz, gx, rs[:, 6:7]], axis=1).astype(np.float32)


def state_range(files):
    """Min and max of `tool_state` over `files`."""
    import h5py
    import numpy as np

    rows = []
    for f in files:
        with h5py.File(f, "r") as h:
            for g in h.values():
                rows.append(tool_state(g["robot_states"][...]))
    a = np.concatenate(rows)
    return a.min(axis=0), a.max(axis=0)


def action_range(files, key: str, norm: str):
    """The range the reference normalises the label `key` with, over `files`:
    its min and max (`minmax`; the reference's own `calculate_norm` reads
    `actions` whatever the action key), or mean -/+ half a standard deviation
    (`std`), which gives every dimension unit variance."""
    import h5py
    import numpy as np

    rows = []
    for f in files:
        with h5py.File(f, "r") as h:
            for g in h.values():
                rows.append(g[key][...])
    a = np.concatenate(rows).astype(np.float64)
    if norm == "minmax":
        return a.min(axis=0).astype(np.float32), a.max(axis=0).astype(np.float32)
    mean, std = a.mean(axis=0), np.maximum(a.std(axis=0), 1e-6)
    return (mean - 0.5 * std).astype(np.float32), (mean + 0.5 * std).astype(np.float32)


def context_frames(waypoints, n: int):
    """At most `n` of a demonstration's frames, dropping from the middle: the
    hover before the grasp (1), then the lift (3), then the grasp (2); past
    that, the first `n - 1` and the last."""
    idx = list(range(len(waypoints)))
    for drop in (1, 3, 2):
        if len(idx) <= n:
            break
        if drop in idx:
            idx.remove(drop)
    if len(idx) > n:
        idx = idx[: n - 1] + idx[-1:]
    return waypoints[idx]


def dataset_class(base, keep: str, state: str = "off"):
    """The reference dataset class, with `--context` and `--state` applied to
    what it reads."""
    if keep == "first" and state == "off":
        return base

    class Adapted(base):
        def hdf5_to_dict(self, hdf5_file):
            d = super().hdf5_to_dict(hdf5_file)
            for traj in d.values():
                if not isinstance(traj, dict):
                    continue
                if keep == "ends" and self.waypoint_key in traj:
                    w = traj[self.waypoint_key]
                    if len(w) > self.prompt_length:
                        traj[self.waypoint_key] = context_frames(w, self.prompt_length)
                if state == "on" and "robot_states" in traj:
                    traj[TOOL_STATE] = tool_state(traj["robot_states"])
            return d

    return Adapted


class PresampledTargets(torch.utils.data.Dataset):
    """A reference dataset whose items hold only the `n` target timesteps the
    model would have sampled (see the module docstring). `fixed`: the draw is
    a function of the item's index, so a held-out item is the same at every
    evaluation."""

    def __init__(self, base, image_keys, n: int, fixed: bool):
        self.base = base
        self.image_keys = list(image_keys)
        self.n = n
        self.fixed = fixed

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        item = self.base[index]
        if item is None:
            return None
        mask = item["task_padding_mask"]
        if mask.ndim != 1:
            raise RuntimeError("PresampledTargets: a per-pixel task mask is not handled")
        length = max(int((~mask.bool()).sum()), 1)
        gen = torch.Generator().manual_seed(index) if self.fixed else None
        if length >= self.n:
            idx = torch.randperm(length, generator=gen)[: self.n]
        else:
            idx = torch.randint(0, length, (self.n,), generator=gen)
        for k in self.image_keys + ["action", "auxiliary", "observation"]:
            if k in item and torch.is_tensor(item[k]):
                item[k] = item[k][idx]
        item["task_padding_mask"] = torch.zeros(self.n, dtype=mask.dtype)
        return item


def profile_run(model, loader, optimizer, scaler, trainer_cfg, device, n_steps: int) -> None:
    """Where a training step's time goes: data wait, upload, forward (with the
    frozen backbones, the context encoder and the action transformer timed by
    hooks), backward, optimiser; then the GPU's top operations."""
    from icil.common.utils import move_to_device

    def step(batch):
        optimizer.zero_grad(set_to_none=True)
        with autocast(device_type="cuda"):
            _, loss, _ = model(batch)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), trainer_cfg.grad_clip_norm)
        scaler.step(optimizer)
        scaler.update()
        return loss

    parts = {}
    for name in ("backbone", "encoder", "act", "act.backbone"):
        mod = model
        for attr in name.split("."):
            mod = getattr(mod, attr, None)
            if mod is None:
                break
        if mod is None:
            continue
        rec = {"events": [], "open": []}
        parts[name] = rec

        def pre(_m, _i, rec=rec):
            e = torch.cuda.Event(enable_timing=True)
            e.record()
            rec["open"].append(e)

        def post(_m, _i, _o, rec=rec):
            e = torch.cuda.Event(enable_timing=True)
            e.record()
            rec["events"].append((rec["open"].pop(), e))

        mod.register_forward_pre_hook(pre)
        mod.register_forward_hook(post)

    it = iter(loader)
    model.train()
    for _ in range(5):                      # warm-up: allocator, autotuning, workers
        step(move_to_device(next(it), device, torch.float32))
    torch.cuda.synchronize()
    for rec in parts.values():
        rec["events"].clear()
    acc = {k: 0.0 for k in ("data", "upload", "forward", "backward", "optimiser")}
    for _ in range(n_steps):
        t0 = time.time()
        batch = next(it)
        t1 = time.time()
        batch = move_to_device(batch, device, torch.float32)
        torch.cuda.synchronize()
        t2 = time.time()
        optimizer.zero_grad(set_to_none=True)
        with autocast(device_type="cuda"):
            _, loss, _ = model(batch)
        torch.cuda.synchronize()
        t3 = time.time()
        scaler.scale(loss).backward()
        torch.cuda.synchronize()
        t4 = time.time()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), trainer_cfg.grad_clip_norm)
        scaler.step(optimizer)
        scaler.update()
        torch.cuda.synchronize()
        t5 = time.time()
        for k, dt in zip(acc, (t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4)):
            acc[k] += dt
    total = sum(acc.values())
    print(f"profile: {n_steps} steps, {1000 * total / n_steps:.0f} ms a step ({n_steps / total:.2f} steps/s)", flush=True)
    for k, v in acc.items():
        print(f"  {k:10s} {1000 * v / n_steps:7.1f} ms  {100 * v / total:5.1f} %")
    for name, rec in parts.items():
        ms = sum(a.elapsed_time(b) for a, b in rec["events"]) / n_steps
        print(f"  forward of {name:13s} {ms:7.1f} ms a step ({len(rec['events']) // n_steps} call(s) a step)")
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(4):
            step(move_to_device(next(it), device, torch.float32))
        torch.cuda.synchronize()
    print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=22, max_name_column_width=60))
    print(f"  peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)


def context_keys(batch: dict) -> list:
    """Every key of a batch that describes the DEMONSTRATION: its frames, its
    actions, its states, its lengths. ⚠ Swapping the frames alone leaves the
    demonstration's actions in place and under-tests the model."""
    return [k for k in batch if "prompt" in k and torch.is_tensor(batch[k])]


def other_episode(batch: dict) -> dict:
    out = dict(batch)
    for k in context_keys(batch):
        out[k] = torch.roll(batch[k], shifts=1, dims=0)
    return out


def blank_context(batch: dict, keys) -> dict:
    """Zero frames, actions and states; the lengths and masks stay."""
    out = dict(batch)
    for k in [f"prompt_{v}" for v in keys] + ["prompt_action_seq", "prompt_observation_seq"]:
        if k in batch:
            out[k] = torch.zeros_like(batch[k])
    return out


def with_context_of(batch: dict, donor: dict) -> dict:
    out = dict(batch)
    for k in context_keys(batch):
        out[k] = donor[k]
    return out


class TargetFirst:
    """A dataset's RNG, except that the TARGET is always `trajectory_0`
    (the class draws it with `rng.choice(traj_keys)`, no other argument)."""

    def __init__(self, rng):
        self._rng = rng

    def choice(self, seq, *a, **k):
        if not a and not k:
            return seq[0]
        return self._rng.choice(seq, *a, **k)

    def __getattr__(self, name):
        return getattr(self._rng, name)


def manifest_index(root: Path) -> dict:
    """seed_0 -> episode file, over every `manifest.tsv` under `root`."""
    out = {}
    for mf in sorted(root.rglob("manifest.tsv")):
        rows = mf.read_text().strip().split("\n")
        cols = rows[0].split("\t")
        for row in rows[1:]:
            rec = dict(zip(cols, row.split("\t")))
            out[int(rec["seed_0"])] = (mf.parent / f"episode_{rec['episode']}.h5", rec)
    return out


def bootstrap_ratio(num, den, n_boot: int = 4000, seed: int = 0):
    """mean(num) / mean(den) and its 95 % interval, resampling PAIRED batches."""
    import numpy as np

    num = np.asarray(num)
    den = np.asarray(den)
    rs = np.random.RandomState(seed)
    idx = rs.randint(0, len(num), size=(n_boot, len(num)))
    r = num[idx].mean(axis=1) / den[idx].mean(axis=1)
    return float(num.mean() / den.mean()), float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))


def control_test(model, args, dataset_cfg, shared_cfg, device) -> dict:
    """The track's P2 gate (see the module docstring)."""
    import copy

    from icil.common.utils import collate_fn, move_to_device
    from icil.data.pseudo_demo_dataset import PseudoDemoDataset as _Base

    PseudoDemoDataset = dataset_class(_Base, args.context, args.state)
    idx_m = manifest_index(args.control[0])
    idx_x = manifest_index(args.control[1])
    common = sorted(set(idx_m) & set(idx_x))
    if len(common) < 2 * args.control_batch:
        raise SystemExit(f"control: only {len(common)} draws kept by both stores")
    same_kind = sum(1 for s in common if idx_x[s][1]["kind"] == idx_x[s][1]["kind_1"])
    loaders = []
    for root, idx in ((args.control[0], idx_m), (args.control[1], idx_x)):
        cfg = copy.deepcopy(dataset_cfg)
        cfg.hdf5_path = str(root.resolve())
        cfg.train_val_split = 1.0
        ds = PseudoDemoDataset(cfg, shared_cfg, split="train")
        ds.load_norm_stats(args.norm_stats)
        ds.task_keys = [str(idx[s][0]) for s in common]
        ds.rng = TargetFirst(ds.rng)
        loaders.append(torch.utils.data.DataLoader(
            ds, batch_size=args.control_batch, shuffle=False, drop_last=True, collate_fn=collate_fn, num_workers=0))
    keys = shared_cfg.image_keys
    names = ["matched", "same_props_other_task", "other_episode", "blank"]
    per = {n: [] for n in names}
    model.eval()
    with torch.no_grad():
        for bi, (bm, bx) in enumerate(zip(*loaders)):
            bm = move_to_device(bm, device, torch.float32)
            bx = move_to_device(bx, device, torch.float32)
            for k in ["action", "observation"] + list(keys):
                if k in bm and not torch.equal(bm[k], bx[k]):
                    raise SystemExit(f"control: the two stores' TARGETS differ at batch {bi}, key {k}: not paired")
            variants = {
                "matched": bm, "same_props_other_task": with_context_of(bm, bx),
                "other_episode": other_episode(bm), "blank": blank_context(bm, keys),
            }
            for name in names:
                torch.manual_seed(args.seed + bi)
                torch.cuda.manual_seed_all(args.seed + bi)
                with autocast(device_type="cuda"):
                    _, _, detail = model(variants[name])
                per[name].append(float(detail[0]))
    res = {"episodes": len(per["matched"]) * args.control_batch, "batches": len(per["matched"]),
           "draws_in_both": len(common), "second_task_same_kind": same_kind}
    for name in names:
        res[name] = sum(per[name]) / len(per[name])
    for name in names[1:]:
        r, lo, hi = bootstrap_ratio(per["matched"], per[name])
        res[f"matched_over_{name}"] = {"ratio": r, "lo95": lo, "hi95": hi}
    worst = min(names[1:], key=lambda n: res[n])
    w = res[f"matched_over_{worst}"]
    res["gate"] = {"against": worst, **w, "pass": bool(w["ratio"] <= 0.7 and w["hi95"] < 1.0)}
    return res


def context_test(model, loader, device, keys, n_batches: int, seed: int) -> dict:
    """The action loss on held-out episodes under three contexts. Paired: the
    RNG is re-seeded before each forward, so the sampled timesteps, the flow
    times, the noise and the colour jitter are the same in the three."""
    from icil.common.utils import move_to_device

    sums = {"matched": 0.0, "mismatched": 0.0, "blank": 0.0}
    n = 0
    model.eval()
    with torch.no_grad():
        for bi, batch in enumerate(loader):
            if bi >= n_batches:
                break
            if batch["action"].shape[0] < 2:
                continue
            batch = move_to_device(batch, device, torch.float32)
            variants = {"matched": batch, "mismatched": other_episode(batch), "blank": blank_context(batch, keys)}
            for name, b in variants.items():
                torch.manual_seed(seed + bi)
                torch.cuda.manual_seed_all(seed + bi)
                with autocast(device_type="cuda"):
                    _, _, detail = model(b)
                sums[name] += float(detail[0])
            n += 1
    model.train()
    out = {k: v / max(n, 1) for k, v in sums.items()}
    out["batches"] = n
    worst = min(out["mismatched"], out["blank"])
    out["ratio"] = out["matched"] / worst if worst > 0 else float("nan")
    return out


def main() -> int:
    args = parse_args()
    sys.path.insert(0, str(args.ref))
    from icil.common.utils import collate_fn, move_to_device
    from icil.data.pseudo_demo_dataset import PseudoDemoDataset as _Base
    from icil.policy.fm_flowact_icil import FmFlowActICIL

    PseudoDemoDataset = dataset_class(_Base, args.context, args.state)
    dataset_cfg, model_cfg, shared_cfg, act_cfg, trainer_cfg = reference_configs(args)
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.control is None:
        (args.out / "config.json").write_text(json.dumps({
            "args": {k: str(v) for k, v in vars(args).items()},
            "dataset": asdict(dataset_cfg), "model": asdict(model_cfg),
            "shared": asdict(shared_cfg), "act": asdict(act_cfg), "trainer": asdict(trainer_cfg),
        }, indent=2))

    model = FmFlowActICIL(model_cfg, shared_cfg, act_cfg).to(device)
    if args.resume is not None:
        model.load_state_dict(torch.load(args.resume, map_location=device, weights_only=True))
    if args.control is not None:
        res = control_test(model, args, dataset_cfg, shared_cfg, device)
        print("control " + json.dumps(res, indent=1), flush=True)
        (args.out / f"control_{args.resume.stem}.json").write_text(json.dumps(res, indent=1))
        return 0
    train_ds = PseudoDemoDataset(dataset_cfg, shared_cfg, split="train")
    eval_ds = PseudoDemoDataset(dataset_cfg, shared_cfg, split="eval")
    if args.labels == "cmd" or args.action_norm == "std":
        train_ds.action_min, train_ds.action_max = action_range(
            train_ds.task_keys, shared_cfg.action_key, args.action_norm)
    if args.state == "on":
        train_ds.obs_min, train_ds.obs_max = state_range(train_ds.task_keys)
    train_ds.save_norm_stats(args.out / "norm_stats.json")
    eval_ds.load_norm_stats(args.out / "norm_stats.json")
    n_train, n_eval = len(train_ds), len(eval_ds)
    presample = not args.full_targets and args.subgoal == "off"
    if presample:
        n_s = shared_cfg.n_samples_per_task
        train_ds = PresampledTargets(train_ds, shared_cfg.image_keys, n_s, fixed=False)
        eval_ds = PresampledTargets(eval_ds, shared_cfg.image_keys, n_s, fixed=True)
    common = dict(batch_size=shared_cfg.batch_size, collate_fn=collate_fn, pin_memory=True)
    workers = dict(num_workers=args.num_workers, persistent_workers=args.num_workers > 0)
    if n_train < 1000:
        # a few dozen pairs (the memorisation check): an epoch of 6 batches spends
        # half its time restarting the loader, so the set is walked many times an epoch
        train_ds = torch.utils.data.ConcatDataset([train_ds] * (4000 // max(n_train, 1) + 1))
    if args.num_workers > 0:
        workers["prefetch_factor"] = 2 if presample else 1   # a full batch is 1.2 GB of padded frames
    train_loader = torch.utils.data.DataLoader(train_ds, shuffle=True, drop_last=True, **common, **workers)
    eval_loader = torch.utils.data.DataLoader(eval_ds, shuffle=False, num_workers=2, prefetch_factor=1, **common)

    n_all = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"episodes: train {n_train} eval {n_eval} | targets {'8 presampled' if presample else 'whole'} | context {args.context} | state {args.state} | labels {args.labels} | actions {args.action_norm} | views {shared_cfg.image_keys} | "
          f"backbone {model_cfg.vision_backbone} at {model_cfg.image_size} | subgoal {args.subgoal} | "
          f"parameters {n_all:,} ({n_trainable:,} trainable)", flush=True)

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=trainer_cfg.lr)
    scaler = GradScaler("cuda")
    if args.profile_steps > 0:
        profile_run(model, train_loader, optimizer, scaler, trainer_cfg, device, args.profile_steps)
        return 0
    metrics = (args.out / "metrics.jsonl").open("a")
    step = 0
    t_data = 0.0
    t_step = 0.0
    run_action = 0.0
    run_sub = 0.0
    run_n = 0
    run_gn = 0.0
    t0 = time.time()
    model.train()
    while step < args.max_steps:
        t_wait = time.time()
        for batch in train_loader:
            t_got = time.time()
            t_data += t_got - t_wait
            batch = move_to_device(batch, device, torch.float32)
            optimizer.zero_grad(set_to_none=True)
            with autocast(device_type="cuda"):
                _, loss, detail = model(batch)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            run_gn += float(torch.nn.utils.clip_grad_norm_(model.parameters(), trainer_cfg.grad_clip_norm))
            if args.warmup > 0 and step < args.warmup:
                for group in optimizer.param_groups:
                    group["lr"] = trainer_cfg.lr * (step + 1) / args.warmup
            scaler.step(optimizer)
            scaler.update()
            step += 1
            run_action += float(detail[0])
            run_sub += float(detail[1])
            run_n += 1
            t_step += time.time() - t_got
            if step % args.log_every == 0:
                rec = {
                    "step": step, "action_loss": run_action / run_n, "subgoal_loss": run_sub / run_n,
                    "it_per_s": step / (time.time() - t0), "data_wait_frac": t_data / (t_data + t_step),
                    "grad_norm": run_gn / run_n,
                    "gpu_gb": torch.cuda.max_memory_allocated() / 1e9, "elapsed_min": (time.time() - t0) / 60,
                }
                print("train " + json.dumps({k: round(v, 5) if isinstance(v, float) else v for k, v in rec.items()}), flush=True)
                metrics.write(json.dumps({"kind": "train", **rec}) + "\n")
                metrics.flush()
                run_action = run_sub = run_gn = 0.0
                run_n = 0
            if step % args.eval_every == 0 or step == args.max_steps:
                res = context_test(model, eval_loader, device, shared_cfg.image_keys, args.eval_batches, args.seed)
                print("context " + json.dumps({"step": step, **{k: round(v, 5) if isinstance(v, float) else v for k, v in res.items()}}), flush=True)
                metrics.write(json.dumps({"kind": "context", "step": step, **res}) + "\n")
                metrics.flush()
            if step % args.save_every == 0 or step == args.max_steps:
                torch.save(model.state_dict(), args.out / f"model_{step}.pth")
            if step >= args.max_steps:
                break
            t_wait = time.time()
    print(f"done: {step} steps in {(time.time() - t0) / 60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
