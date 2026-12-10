#!/usr/bin/env python3
"""Closed loop of the SynthICL REFERENCE model in noeira's prop-pool simulator.

The question the action loss cannot answer: shown ONE demonstration, does the
model trained by `train_reference.py` do the task, in physics, on a scene it
has never seen? The simulator is `examples/so101/icil_sim_server.mojo` (its
header is the wire and what an action does); this script owns the episodes.

    python tools/icil/closed_loop.py --ref /workspace/synthicl \\
        --server /workspace/icil/icil_sim_server --repo /workspace/noeira \\
        --matched /workspace/icil/evalM/p0 --mismatch /workspace/icil/evalX/p0 \\
        --store-seed 50000000 --task-seed 501 \\
        --resume run1/model_20000.pth --norm-stats run1/norm_stats.json \\
        --policy model --episodes 100 --out run1/closed_loop_p0.json

AN EPISODE is one pair of a HELD-OUT store written by `icil_generate.mojo`:
`trajectory_1` is the demonstration (another scene, same task), and
`trajectory_0` gives the test scene (its frame 0) and the verdict's reference
(where the scripted rollout left the grasped prop on that very scene).
`--store-seed` and `--task-seed` are the ones that store was generated with:
they give back each scene's colours and lights.

POLICIES
- `model`   the checkpoint, conditioned on the demonstration. With
            `--mismatch` (the same seeds, generated with `--mismatch`) every
            episode is run a second time with a demonstration of ANOTHER task
            on the same props: a model that reads the scene and not the
            demonstration succeeds as often.
- `labels`  the test scene's own stored labels, replayed. No model. It gates
            the bridge: if this does not reproduce the scripted rollout, the
            server does not execute an action the way the store means it.
- `zero`    nothing. The rate a verdict gives for free.

VERDICT, per episode: the grasped prop within `--tol-mm` (horizontally, and
vertically) of where the scripted rollout left it — once a few frames after
the jaw lets go (`release`), once after the episode and a settle (`final`).
`trivial` counts the episodes where the prop STARTS within the tolerance.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

PROPS = ["bowl", "brick", "cube20", "bar", "tall", "plate", "block"]
N_ARM = 5
READY = (-1.0, 1.2, 1.0)        # pseudo_task.READY_LIFT / _ELBOW / _WRIST
MAX_DQ = 0.2                    # pseudo_task.MAX_DQ
OP_RESET, OP_STEP, OP_SETTLE, OP_QUIT = 1, 2, 3, 4
MAGIC = 0x1C11


def prop_qadr(k: int) -> int:
    return 6 + 7 * k


class Sim:
    """The simulator server and its two FIFOs."""

    def __init__(self, server: Path, repo: Path, task_seed: int, crop: str, resize: int, nq: int, log: Path,
                 labels: str = "reached"):
        self.dir = Path(tempfile.mkdtemp(prefix="icil_bridge_", dir="/dev/shm"))
        os.mkfifo(self.dir / "cmd")
        os.mkfifo(self.dir / "rep")
        self.nq = nq
        self.resize = resize
        self.log = log.open("w")
        pixi = os.environ.get("PIXI", "/workspace/.pixi-bin/bin/pixi")
        self.proc = subprocess.Popen(
            [pixi, "run", str(server), "--dir", str(self.dir), "--task-seed", str(task_seed),
             "--crop-front", crop, "--resize", str(resize)] + (["--labels", "cmd"] if labels == "cmd" else []),
            cwd=repo, stdout=self.log, stderr=subprocess.STDOUT)
        # each open blocks until the server opens the other end
        self.cmd = open(self.dir / "cmd", "wb", buffering=0)
        self.rep = open(self.dir / "rep", "rb")

    def _read(self, n: int) -> bytes:
        buf = self.rep.read(n)
        if len(buf) != n:
            raise RuntimeError(f"the simulator closed the wire ({len(buf)} of {n} bytes); see its log")
        return buf

    def _reply(self) -> dict:
        hdr = struct.unpack("8i", self._read(32))
        if hdr[0] != MAGIC:
            raise RuntimeError(f"bad reply header {hdr}")
        qpos = np.frombuffer(self._read(self.nq * 8), dtype=np.float64).copy()
        pose = np.frombuffer(self._read(72), dtype=np.float64).copy()
        r = self.resize
        img = np.frombuffer(self._read(3 * r * r * 3), dtype=np.uint8).reshape(3, r, r, 3).copy()
        return {"frames": hdr[2], "jaw_open": bool(hdr[3]), "qpos": qpos, "pose": pose, "images": img}

    def reset(self, q0: np.ndarray, draw: int) -> dict:
        self.cmd.write(struct.pack("8i", OP_RESET, 0, draw, 0, 0, 0, 0, 0) + q0.astype(np.float64).tobytes())
        return self._reply()

    def step(self, actions: np.ndarray) -> dict:
        a = np.ascontiguousarray(actions, dtype=np.float32).reshape(-1, 7)
        self.cmd.write(struct.pack("8i", OP_STEP, len(a), 0, 0, 0, 0, 0, 0) + a.tobytes())
        return self._reply()

    def settle(self, n: int) -> dict:
        self.cmd.write(struct.pack("8i", OP_SETTLE, n, 0, 0, 0, 0, 0, 0))
        return self._reply()

    def close(self):
        try:
            self.cmd.write(struct.pack("8i", OP_QUIT, 0, 0, 0, 0, 0, 0, 0))
            self.cmd.close()
            self.proc.wait(timeout=60)
        finally:
            if self.proc.poll() is None:
                self.proc.kill()
            self.log.close()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--server", type=Path, required=True)
    p.add_argument("--repo", type=Path, required=True, help="the noeira checkout the server runs in")
    p.add_argument("--matched", type=Path, required=True, help="ONE generator output folder (holds manifest.tsv)")
    p.add_argument("--mismatch", type=Path, default=None, help="the same seeds, generated with --mismatch")
    p.add_argument("--store-seed", type=int, required=True, help="that folder's --seed")
    p.add_argument("--task-seed", type=int, required=True, help="that folder's --task-seed")
    p.add_argument("--crop-front", default="16,36,224,168")
    p.add_argument("--policy", choices=["model", "labels", "zero"], default="model")
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--exec", type=int, default=4, dest="n_exec", help="actions executed per query (of the 8 predicted)")
    p.add_argument("--budget", type=float, default=1.5, help="frames allowed, as a multiple of the scripted rollout's")
    p.add_argument("--after-release", type=int, default=8, help="frames run after the jaw lets go")
    p.add_argument("--tol-mm", type=float, default=25.0)
    p.add_argument("--oracle-grasp", action="store_true",
                   help="DIAGNOSTIC: at the policy's first close, if the prop nearest the fingertip is the task's (within "
                        "--oracle-radius), the sim makes the scripted grasp on the prop where it now is, then hands back")
    p.add_argument("--oracle-radius", type=float, default=60.0, help="mm, fingertip to the task's prop, horizontal")
    p.add_argument("--oracle-jaw", type=float, default=None, metavar="MM",
                   help="DIAGNOSTIC: until the first close, the jaw is held open while the fingertip is more than MM "
                        "above the scripted rollout's height at its close (the model's own jaw decides below it)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--debug-frames", type=int, default=0, help="save the frames of the first N episodes")
    # the model (policy `model`)
    p.add_argument("--ref", type=Path, default=None)
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--norm-stats", type=Path, default=None)
    p.add_argument("--backbone", choices=["dino_v2", "dino_v3"], default="dino_v2")
    p.add_argument("--dino-repo", type=Path, default=Path("."))
    p.add_argument("--dino-weights", type=Path, default=Path("."))
    p.add_argument("--views", type=int, choices=[2, 3], default=3)
    p.add_argument("--subgoal", choices=["on", "off"], default="off")
    p.add_argument("--state", choices=["off", "on"], default="off", help="as the checkpoint was trained")
    p.add_argument("--labels", choices=["reached", "cmd"], default="reached",
                   help="as the checkpoint was trained; `cmd` needs a server built with that mode")
    p.add_argument("--context", choices=["ends", "first"], required=False, default=None,
                   help="as the checkpoint was TRAINED (`train_reference.py --context`); required with --policy model")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    if args.policy == "model" and (
        args.ref is None or args.resume is None or args.norm_stats is None or args.context is None
    ):
        p.error("--policy model needs --ref, --resume, --norm-stats and --context")
    return args


class Model:
    """The checkpoint, and the reference's own dataset class to build a
    demonstration exactly as training saw it."""

    def __init__(self, args: argparse.Namespace):
        import torch
        import train_reference as tr

        self.torch = torch
        shim = argparse.Namespace(**vars(args))
        shim.dataset_dir = args.matched
        shim.out = args.out.parent
        shim.batch_size, shim.train_split, shim.num_workers = 1, 1.0, 0
        shim.eval_every, shim.save_every, shim.lr = 1000, 1000, 1e-4
        sys.path.insert(0, str(args.ref))
        from icil.common.utils import collate_fn, move_to_device
        from icil.data.pseudo_demo_dataset import PseudoDemoDataset as _Base
        from icil.policy.fm_flowact_icil import FmFlowActICIL

        PseudoDemoDataset = tr.dataset_class(_Base, args.context, args.state)
        self.collate, self.to_device = collate_fn, move_to_device
        dataset_cfg, model_cfg, shared_cfg, act_cfg, _ = tr.reference_configs(shim)
        self.keys = list(shared_cfg.image_keys)
        self.size = tuple(shared_cfg.image_size)
        self.device = torch.device(args.device)
        self.model = FmFlowActICIL(model_cfg, shared_cfg, act_cfg).to(self.device)
        self.model.load_state_dict(torch.load(args.resume, map_location=self.device, weights_only=True))
        self.model.eval()
        self.ds = {}
        for name, root in (("matched", args.matched), ("mismatch", args.mismatch)):
            if root is None:
                continue
            cfg = copy.deepcopy(dataset_cfg)
            cfg.hdf5_path = str(root.resolve())
            cfg.train_val_split = 1.0
            ds = PseudoDemoDataset(cfg, shared_cfg, split="train")
            ds.load_norm_stats(args.norm_stats)
            ds.rng = tr.TargetFirst(ds.rng)
            self.ds[name] = ds
        d0 = self.ds["matched"]
        self.a_min = np.asarray(d0.action_min, dtype=np.float64)
        self.a_max = np.asarray(d0.action_max, dtype=np.float64)
        self.with_state = args.state == "on"
        self.o_min = np.asarray(d0.obs_min, dtype=np.float64)
        self.o_max = np.asarray(d0.obs_max, dtype=np.float64)
        self.batch = None

    def begin(self, cond: str, path: Path, raw_actions: np.ndarray):
        ds = self.ds[cond]
        ds.task_keys = [str(path)]
        item = ds[0]
        if item is None:
            raise RuntimeError(f"the dataset class could not load {path}")
        self.batch = self.to_device(self.collate([item]), self.device, self.torch.float32)
        if cond == "matched":
            # the normalisation, read back: a stored label must come out as stored
            got = self.denorm(self.batch["action"][0, : len(raw_actions), 0].double().cpu().numpy())
            if not np.allclose(got, raw_actions, atol=2e-4):
                raise RuntimeError("the labels do not survive the normalisation round trip")

    def denorm(self, a: np.ndarray) -> np.ndarray:
        return a * (self.a_max - self.a_min + 1e-6) + self.a_min

    def act(self, images: np.ndarray, seed: int, state: np.ndarray | None = None) -> np.ndarray:
        """`images`: (3, R, R, 3) u8, front / wrist / side. Returns (8, 7).
        `state`: a `tool_state` row (`state_of`), for a model trained with one."""
        torch = self.torch
        b = dict(self.batch)
        for vi, key in enumerate(self.keys):
            tmpl = self.batch[key]
            if tmpl.ndim != 6 or tuple(tmpl.shape[-3:-1]) != self.size:
                raise RuntimeError(f"unexpected target image layout {tuple(tmpl.shape)} for {key}")
            live = torch.from_numpy(images[vi]).to(self.device, torch.float32) / 255.0
            b[key] = live.view(1, 1, 1, *live.shape).contiguous()
        if self.with_state:
            if state is None:
                raise RuntimeError("this checkpoint was trained with --state on: act() needs the state")
            o = (np.asarray(state, dtype=np.float64) - self.o_min) / (self.o_max - self.o_min + 1e-6)
            b["observation"] = torch.from_numpy(o).to(self.device, torch.float32).view(1, 1, 1, -1)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        with torch.no_grad(), torch.autocast(device_type="cuda"):
            x = self.model.inference(b)
        return self.denorm(x[0].double().cpu().numpy())


def lean_deg(fz: np.ndarray) -> float:
    """The finger axis' angle from straight down."""
    return float(np.degrees(np.arccos(np.clip(-fz[2], -1.0, 1.0))))


def rotvec_finger(rv: np.ndarray) -> np.ndarray:
    """The finger axis (the gripper's -z) of a stored `robot_states` rotation."""
    th = float(np.linalg.norm(rv))
    if th < 1e-12:
        return np.array([0.0, 0.0, -1.0])
    k = rv / th
    z = np.array([0.0, 0.0, 1.0])
    rz = z * np.cos(th) + np.cross(k, z) * np.sin(th) + k * np.dot(k, z) * (1.0 - np.cos(th))
    return -rz


def state_of(pose: np.ndarray, jaw_open: bool) -> np.ndarray:
    """A `tool_state` row (`train_reference.tool_state`) from the server's
    tool pose: fingertip point, finger axis, pinch axis, jaw."""
    return np.r_[pose[:3], pose[3:6], pose[6:9], 1.0 if jaw_open else 0.0]


def unfold_frames(q0: np.ndarray) -> int:
    """How many frames a stored trajectory spends reaching the ready pose
    (the server does them at RESET)."""
    dq = max(abs(READY[i] - q0[1 + i]) for i in range(3))
    return int(math.ceil(dq / MAX_DQ))


def rv_to_mat(rv: np.ndarray) -> np.ndarray:
    th = float(np.linalg.norm(rv))
    if th < 1e-12:
        return np.eye(3)
    k = rv / th
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + np.sin(th) * K + (1.0 - np.cos(th)) * (K @ K)


def mat_to_rv(R: np.ndarray) -> np.ndarray:
    th = float(np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)))
    if th < 1e-9:
        return np.zeros(3)
    if np.pi - th < 1e-6:
        w, V = np.linalg.eigh((R + np.eye(3)) / 2.0)
        return V[:, int(np.argmax(w))] * th
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2.0 * np.sin(th))
    return v * th


def pose_mat(pose: np.ndarray) -> np.ndarray:
    """The gripper's rotation from the server's tool pose, as `tower_kin.rot_from_axes`: columns pinch axis
    (+x), z x x, and the finger axis reversed (+z)."""
    gx = np.asarray(pose[6:9], dtype=np.float64)
    z = -np.asarray(pose[3:6], dtype=np.float64)
    return np.stack([gx, np.cross(z, gx), z], axis=1)


def quat_yaw(w: float, x: float, y: float, z: float) -> float:
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def pinch_yaw(R: np.ndarray) -> float:
    return math.atan2(R[1, 0], R[0, 0])


def half_turn(e: float) -> float:
    """An angle folded into [-pi/2, pi/2): the pinch closes from either side."""
    return (e + math.pi / 2.0) % math.pi - math.pi / 2.0


def oracle_grasp(sim, rep: dict, states: np.ndarray, qpos: np.ndarray, fo: int, adr: int,
                 max_step: float = 0.012, clearance: float = 0.03, max_steps_leg: int = 15) -> tuple:
    """The scripted grasp, made on the prop WHERE IT NOW IS: the fingertip point and pinch yaw of the
    scripted rollout's last open-jaw frame before its close (`fo`), carried with the prop's position and
    yaw from that frame to the live one. The gripper rises `clearance` above it, crosses over, descends.
    Every step is at most `max_step`, recomputed from the pose the arm REACHED (a lag between command and
    arm is corrected). Only the pinch YAW is commanded: the finger's lean is the arm's (a 5-joint arm), and
    commanding a rotation it cannot reach winds the commanded pose up. The jaw is left open: the caller
    closes it. Returns the last reply, the frames spent, and the residual (mm, deg)."""
    ps, pc = qpos[fo, adr:adr + 7], rep["qpos"][adr:adr + 7]
    dyaw = quat_yaw(*pc[3:7]) - quat_yaw(*ps[3:7])
    tgt = pc[:3] + rot_z(dyaw) @ (states[fo, :3] - ps[:3])
    yaw_t = pinch_yaw(rv_to_mat(states[fo, 3:6])) + dyaw
    tip = np.asarray(rep["pose"][:3], dtype=np.float64)
    z_up = max(float(tip[2]), float(tgt[2]) + clearance)
    legs = [(np.array([tip[0], tip[1], z_up]), False), (np.array([tgt[0], tgt[1], z_up]), True), (tgt, True)]
    frames = 0
    for pos, turn in legs:
        for _ in range(max_steps_leg):
            d = pos - np.asarray(rep["pose"][:3], dtype=np.float64)
            e = half_turn(yaw_t - pinch_yaw(pose_mat(rep["pose"]))) if turn else 0.0
            dist = float(np.linalg.norm(d))
            if dist < 0.0015 and abs(e) < math.radians(1.5):
                break
            n = max(1, math.ceil(dist / max_step), math.ceil(abs(e) / 0.15))
            rep = sim.step(np.r_[d / n, 0.0, 0.0, e / n, 1.0][None, :])
            frames += 1
    res_mm = float(np.linalg.norm(np.asarray(rep["pose"][:3]) - tgt) * 1000.0)
    res_deg = float(np.degrees(abs(half_turn(yaw_t - pinch_yaw(pose_mat(rep["pose"]))))))
    return rep, frames, res_mm, res_deg


def verdict(pos: np.ndarray, ref: np.ndarray, tol_mm: float) -> dict:
    d = (pos - ref) * 1000.0
    xy = float(np.hypot(d[0], d[1]))
    return {"xy_mm": xy, "z_mm": float(d[2]), "ok": bool(xy <= tol_mm and abs(d[2]) <= tol_mm)}


def run_episode(sim: Sim, args, rec: dict, h5path: Path, draw: int, policy, cond: str, save_dir: Path | None) -> dict:
    with h5py.File(h5path, "r") as h:
        qpos = h["trajectory_0/qpos"][...]
        labels = h["trajectory_0/" + ("actions_cmd" if args.labels == "cmd" else "actions")][...].astype(np.float64)
        states = h["trajectory_0/robot_states"][...].astype(np.float64)
    a = PROPS.index(rec["a"])
    adr = prop_qadr(a)
    start = qpos[0, adr:adr + 3].copy()
    ref = qpos[-1, adr:adr + 3].copy()
    n_scripted = len(qpos)
    n_r = unfold_frames(qpos[0])
    # the scripted rollout at the frame its jaw has closed: the yardstick for `at_close`
    closes = [f for f in range(n_scripted - 1) if labels[f, 6] < 0.5]
    fc = closes[0] + 1 if closes else n_scripted - 1
    scripted_close = {
        "lean_deg": lean_deg(rotvec_finger(states[fc, 3:6])), "tip_z_mm": float(states[fc, 2] * 1000.0),
        "tip_to_prop_mm": float(np.hypot(*(states[fc, :2] - qpos[fc, adr:adr + 2])) * 1000.0),
        "frame": fc - n_r,
    }
    at_close = None
    # the scripted approach: every label step up to the close (mm), and the height the close is made at
    appr = labels[n_r:max(n_r, fc - 1), :3] * 1000.0
    grasp_z = float(states[fc, 2])
    trace = []  # per executed action before the first close: predicted step (mm), its dz, the tip height before it
    gated = 0
    min_z = float("inf")
    oracle = None
    oracle_frames = 0  # the replayed labels' cursor does not count them
    budget = min(int(args.budget * n_scripted) + 8, 160)
    if args.policy == "model":
        policy.begin(cond, h5path if cond == "matched" else rec["mismatch_path"], labels)
    rep = sim.reset(qpos[0], draw)
    # the state this side computes must be the one the store holds at that frame
    import train_reference as _tr

    s0 = state_of(rep["pose"], True)
    stored0 = _tr.tool_state(states[n_r])[0]
    if np.abs(s0[:9] - stored0[:9]).max() > 0.03:
        raise RuntimeError(f"the state after reset is not the stored one: {s0} against {stored0}")
    frames = 0
    jaw_open = True
    closed_once = False
    release_frame = None
    rel = None
    lift = 0.0
    picked = None
    # the props on the desk (a parked prop is metres away)
    on_desk = [k for k in range(len(PROPS)) if abs(qpos[0, prop_qadr(k)]) < 1.0]
    strip = [rep["images"]]
    while frames < budget:
        if args.policy == "model":
            chunk = policy.act(rep["images"], args.seed + frames,
                               state=state_of(rep["pose"], rep["jaw_open"]))[: args.n_exec]
        elif args.policy == "labels":
            idx = [n_r + frames - oracle_frames + i for i in range(args.n_exec)]
            chunk = np.stack([
                labels[j] if j < n_scripted - 1 else np.r_[np.zeros(6), labels[-1, 6]] for j in idx])
        else:
            chunk = np.tile(np.r_[np.zeros(6), 1.0], (args.n_exec, 1))
        if args.oracle_grasp and oracle is None and not closed_once:
            ic = next((i for i, act in enumerate(chunk) if act[6] < 0.5), None)
            if ic is not None:
                if ic > 0:
                    rep = sim.step(chunk[:ic])
                    frames += ic
                    strip.append(rep["images"])
                tip = rep["pose"][:2]
                near = min(on_desk, key=lambda k: float(np.hypot(*(rep["qpos"][prop_qadr(k):prop_qadr(k) + 2] - tip))))
                d_mm = float(np.hypot(*(rep["qpos"][prop_qadr(near):prop_qadr(near) + 2] - tip)) * 1000.0)
                oracle = {"nearest": PROPS[near], "dist_mm": d_mm, "frame": frames, "triggered": False}
                if near == a and d_mm <= args.oracle_radius:
                    rep, nf, res_mm, res_deg = oracle_grasp(sim, rep, states, qpos, fc - 1, adr)
                    frames += nf
                    oracle_frames += nf
                    budget += nf
                    strip.append(rep["images"])
                    oracle.update({"triggered": True, "frames": nf, "residual_mm": res_mm, "residual_deg": res_deg})
                    chunk = np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
                else:
                    chunk = chunk[ic:]
        z_est = float(rep["pose"][2])
        for i, act in enumerate(chunk):
            if not closed_once:
                trace.append([float(np.linalg.norm(act[:3]) * 1000.0), float(act[2] * 1000.0), z_est * 1000.0])
                min_z = min(min_z, z_est)
                if args.oracle_jaw is not None and act[6] < 0.5 and z_est > grasp_z + args.oracle_jaw / 1000.0:
                    chunk[i, 6] = 1.0
                    act = chunk[i]
                    gated += 1
                z_est += float(act[2])
            now_open = act[6] >= 0.5
            if not now_open:
                closed_once = True
            if now_open and not jaw_open and closed_once and release_frame is None:
                release_frame = frames + i
            jaw_open = now_open
        rep = sim.step(chunk)
        frames += len(chunk)
        strip.append(rep["images"])
        if closed_once and picked is None:
            # the prop nearest the fingertips after the chunk that first closed the jaw
            tip = rep["pose"][:2]
            picked = min(on_desk, key=lambda k: float(np.hypot(*(rep["qpos"][prop_qadr(k):prop_qadr(k) + 2] - tip))))
            picked_mm = float(np.hypot(*(rep["qpos"][prop_qadr(picked):prop_qadr(picked) + 2] - tip)) * 1000.0)
            at_close = {
                "lean_deg": lean_deg(rep["pose"][3:6]), "tip_z_mm": float(rep["pose"][2] * 1000.0),
                "tip_to_prop_mm": float(np.hypot(*(rep["qpos"][adr:adr + 2] - tip)) * 1000.0), "frame": frames,
            }
        if not jaw_open:
            lift = max(lift, float(rep["qpos"][adr + 2] - start[2]))
        if release_frame is not None and rel is None and frames - release_frame >= 3:
            rel = verdict(rep["qpos"][adr:adr + 3], ref, args.tol_mm)
        if release_frame is not None and frames - release_frame >= args.after_release:
            break
        if args.policy == "labels" and n_r + frames - oracle_frames >= n_scripted - 1:
            break
    rep = sim.settle(31)
    fin = verdict(rep["qpos"][adr:adr + 3], ref, args.tol_mm)
    if rel is None:
        rel = dict(fin)
        rel["ok"] = bool(fin["ok"] and release_frame is not None)
    if save_dir is not None:
        from PIL import Image

        cols = strip[:: max(1, len(strip) // 10)][:10]
        sheet = np.concatenate([np.concatenate(list(c), axis=0) for c in cols], axis=1)
        Image.fromarray(sheet).save(save_dir / f"ep_{rec['episode']}_{cond}_{rec['kind']}_{rec['a']}_{rec['b']}.png")
    return {
        "episode": int(rec["episode"]), "kind": rec["kind"], "a": rec["a"], "b": rec["b"], "cond": cond,
        "frames": frames, "scripted_frames": n_scripted, "closed": closed_once, "released": release_frame is not None,
        "lift_mm": lift * 1000.0, "release": rel, "final": fin,
        "closed_on": PROPS[picked] if picked is not None else None,
        "closed_on_mm": picked_mm if picked is not None else None,
        "props_on_desk": len(on_desk), "at_close": at_close, "scripted_close": scripted_close,
        "approach": {
            "policy_step_mm": [t[0] for t in trace], "policy_dz_mm": [t[1] for t in trace],
            "policy_tip_z_mm": [t[2] for t in trace], "min_tip_z_before_close_mm": min_z * 1000.0,
            "scripted_step_mm": [float(x) for x in np.linalg.norm(appr, axis=1)],
            "scripted_dz_mm": [float(x) for x in appr[:, 2]], "grasp_z_mm": grasp_z * 1000.0,
            "jaw_closes_overridden": gated,
        },
        "oracle_grasp": oracle,
        "trivial": verdict(start, ref, args.tol_mm)["ok"],
        "moved_mm": float(np.linalg.norm(ref - start) * 1000.0),
    }


def summarise(rows: list) -> dict:
    out = {}
    for cond in sorted({r["cond"] for r in rows}):
        rs = [r for r in rows if r["cond"] == cond]
        n = len(rs)

        def rate(f):
            return round(sum(1 for r in rs if f(r)) / n, 4)

        s = {
            "episodes": n,
            "success_release": rate(lambda r: r["release"]["ok"]),
            "success_final": rate(lambda r: r["final"]["ok"]),
            "closed_the_jaw": rate(lambda r: r["closed"]),
            # `a` is the prop the TEST scene's task grasps (the matched demonstration's)
            "closed_on_the_tasks_prop": rate(lambda r: r["closed_on"] == r["a"]),
            "closed_on_another_prop": rate(lambda r: r["closed_on"] is not None and r["closed_on"] != r["a"]),
            # where the wrong demonstration grasps ANOTHER prop: did the gripper follow it there?
            "wrong_demo_grasps_another_prop": sum(1 for r in rs if "demo" in r and r["demo"]["a_1"] != r["a"]),
            "followed_the_wrong_demo_there": sum(
                1 for r in rs if "demo" in r and r["demo"]["a_1"] != r["a"] and r["closed_on"] == r["demo"]["a_1"]),
            "lifted_15mm": rate(lambda r: r["lift_mm"] >= 15.0),
            "released": rate(lambda r: r["released"]),
            "trivial": rate(lambda r: r["trivial"]),
            "median_xy_mm_final": round(float(np.median([r["final"]["xy_mm"] for r in rs])), 1),
            "by_kind": {},
        }
        for kind in sorted({r["kind"] for r in rs}):
            rk = [r for r in rs if r["kind"] == kind]
            s["by_kind"][kind] = {
                "n": len(rk),
                "success_release": round(sum(r["release"]["ok"] for r in rk) / len(rk), 3),
                "success_final": round(sum(r["final"]["ok"] for r in rk) / len(rk), 3),
                "trivial": round(sum(r["trivial"] for r in rk) / len(rk), 3),
            }
        out[cond] = s
    return out


def main() -> int:
    args = parse_args()
    import train_reference as tr

    idx_m = tr.manifest_index(args.matched)
    seeds = sorted(idx_m)
    idx_x = {}
    if args.mismatch is not None:
        idx_x = tr.manifest_index(args.mismatch)
        seeds = [s for s in seeds if s in idx_x]
    seeds = seeds[args.first: args.first + args.episodes]
    conds = ["matched"] + (["mismatch"] if args.mismatch is not None and args.policy == "model" else [])
    policy = Model(args) if args.policy == "model" else None
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_dir = None
    if args.debug_frames > 0:
        save_dir = args.out.parent / (args.out.stem + "_frames")
        save_dir.mkdir(exist_ok=True)
    with h5py.File(idx_m[seeds[0]][0], "r") as h:
        nq = h["trajectory_0/qpos"].shape[1]
        resize = h["trajectory_0/images_front"].shape[1]
    sim = Sim(args.server, args.repo, args.task_seed, args.crop_front, resize, nq, args.out.with_suffix(".server.log"),
              labels=args.labels)
    rows = []
    t0 = time.time()
    try:
        for ei, seed in enumerate(seeds):
            path, rec = idx_m[seed]
            rec = dict(rec)
            if seed in idx_x:
                rec["mismatch_path"] = idx_x[seed][0]
            draw = (seed - args.store_seed) // 2
            for cond in conds:
                row = run_episode(sim, args, rec, path, draw, policy, cond,
                                  save_dir if ei < args.debug_frames else None)
                row["seed_0"] = seed
                if cond == "mismatch":
                    row["demo"] = {k: idx_x[seed][1][k] for k in ("kind_1", "a_1", "b_1")}
                rows.append(row)
            if (ei + 1) % 10 == 0 or ei + 1 == len(seeds):
                s = summarise(rows)
                line = " | ".join(f"{c}: release {v['success_release']:.2f} final {v['success_final']:.2f}" for c, v in s.items())
                print(f"{ei + 1}/{len(seeds)} episodes, {time.time() - t0:.0f} s | {line}", flush=True)
                args.out.write_text(json.dumps({"args": {k: str(v) for k, v in vars(args).items()},
                                                "summary": s, "rows": rows}, indent=1))
    finally:
        sim.close()
    print(json.dumps(summarise(rows), indent=1))
    if policy is not None:
        tc = policy.torch.cuda
        print(f"policy GPU memory: peak allocated {tc.max_memory_allocated() / 2**30:.2f} GiB, "
              f"reserved {tc.memory_reserved() / 2**30:.2f} GiB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
