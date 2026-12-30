#!/usr/bin/env python3
"""A corpus of mjlab-G1 states for the GPU physics benches: the robot while it
stumbles, falls and lies on the floor, so that a timed step solves real
contacts and not a robot standing still.

    pixi run python tools/g1/make_g1_state_corpus.py OUT_DIR [--states 4096] [--worlds 256] [--steps 200] [--seed 0]

MuJoCo (the pixi runtime) rolls `noeira/envs/robots/assets/unitree_g1_mjlab.xml`
out on the CPU, one world after the other. The model's torque motors are
turned into the position servos they stand for (mjlab's gains: kp = armature
(2 pi 10)^2, kd = 4 armature 2 pi 10, force clipped to the motor's effort), so
the rollout is the env's physics without the env.

Each world:
- draws a foot friction in [0.3, 1.2] and a torso CoM offset within
  +-(0.025, 0.05, 0.05) m, held for the whole rollout;
- starts from the `stand` key with noise on the root pose, the joints and the
  velocities;
- is driven by position targets = the default pose + an Ornstein-Uhlenbeck
  walk in action units (sigma 0.75, tau 0.4 s);
- is pushed about once a second: a horizontal velocity of 0.4 to 1.5 m/s
  added to the pelvis;
- restarts when the pelvis is below 0.25 m or the torso is tilted more than
  0.8 rad from the upright.

A state is recorded BEFORE each control step (4 substeps of 5 ms), with the
target that step applies. Half of the corpus is drawn from the 25 control
steps before a fall, half from all states, without replacement.

Written to OUT_DIR, row-major little-endian float32, W = --states:

    qpos.f32 [W, nq]   qvel.f32 [W, nv]   warm.f32 [W, nv]  (qacc_warmstart)
    ctrl.f32 [W, nu]   the position targets, rad
    friction.f32 [W]   com.f32 [W, 3]
    lane_dr.f32 [W, nbody * 4]   per body (friction, CoM dx, dy, dz): the
                       friction on the two foot bodies, the offset on the
                       torso, zero elsewhere (`physics3d/constraints/lane_dr.mojo`)
    servo.f32 [2, nu]  kp, kd
    meta.json          the recipe, the seed and the corpus statistics
"""
import argparse
import json
import math
import os

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
XML = os.path.join(REPO, "noeira", "envs", "robots", "assets", "unitree_g1_mjlab.xml")

SUBSTEPS = 4
NATURAL_FREQ = 2.0 * math.pi * 10.0
DAMPING_RATIO = 2.0
FRICTION = (0.3, 1.2)
COM_LIMIT = (0.025, 0.05, 0.05)
OU_SIGMA, OU_TAU = 0.75, 0.4
PUSH_RATE, PUSH_SPEED = 1.0, (0.4, 1.5)
FALL_HEIGHT, FALL_TILT = 0.25, 0.8
PRE_FALL = 25
RESET_NOISE = dict(pos=(0.05, 0.05, 0.01), rpy=(0.1, 0.1, 0.2), joint=0.1, vel=(0.5, 0.5, 0.2, 0.52, 0.52, 0.78))


def servo_model():
    m = mujoco.MjModel.from_xml_path(XML)
    arm = m.dof_armature[6:]
    kp = arm * NATURAL_FREQ**2
    kd = 2.0 * DAMPING_RATIO * arm * NATURAL_FREQ
    effort = m.actuator_ctrlrange[:, 1].copy()
    m.actuator_forcerange[:] = m.actuator_ctrlrange
    m.actuator_forcelimited[:] = 1
    m.actuator_ctrllimited[:] = 0
    m.actuator_gainprm[:, 0] = kp
    m.actuator_biastype[:] = mujoco.mjtBias.mjBIAS_AFFINE
    m.actuator_biasprm[:, 1] = -kp
    m.actuator_biasprm[:, 2] = -kd
    return m, kp, kd, 0.25 * effort / kp


def quat_from_rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r / 2), math.sin(r / 2), math.cos(p / 2), math.sin(p / 2), math.cos(y / 2), math.sin(y / 2)
    return np.array([cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--states", type=int, default=4096)
    ap.add_argument("--worlds", type=int, default=256)
    ap.add_argument("--steps", type=int, default=200, help="control steps per world")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    m, kp, kd, scale = servo_model()
    d = mujoco.MjData(m)
    key = m.key_qpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, "stand")].copy()
    default = key[7:].copy()
    feet = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in ("left_ankle_roll_link", "right_ankle_roll_link")]
    torso = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
    foot_geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] in feet and (m.geom_contype[g] or m.geom_conaffinity[g])]
    friction0 = m.geom_friction[foot_geoms, 0].copy()
    ipos0 = m.body_ipos[torso].copy()
    dt = m.opt.timestep * SUBSTEPS

    rec = {k: [] for k in ("qpos", "qvel", "warm", "ctrl", "friction", "com", "ncon", "nefc", "niter")}
    prefall = []
    falls = 0
    for _ in range(a.worlds):
        mu = rng.uniform(*FRICTION)
        com = rng.uniform(-1.0, 1.0, 3) * COM_LIMIT
        m.geom_friction[foot_geoms, 0] = mu
        m.body_ipos[torso] = ipos0 + com

        def reset():
            mujoco.mj_resetData(m, d)
            d.qpos[:] = key
            n = RESET_NOISE
            d.qpos[0:3] += rng.uniform(-1.0, 1.0, 3) * n["pos"]
            d.qpos[3:7] = quat_from_rpy(*(rng.uniform(-1.0, 1.0, 3) * n["rpy"]))
            d.qpos[7:] += rng.uniform(-1.0, 1.0, m.nu) * n["joint"]
            d.qvel[0:6] = rng.uniform(-1.0, 1.0, 6) * n["vel"]
            mujoco.mj_forward(m, d)
            d.qacc_warmstart[:] = d.qacc
            return np.zeros(m.nu)

        x = reset()
        start = len(rec["qpos"])
        for _ in range(a.steps):
            x += -x / OU_TAU * dt + OU_SIGMA * math.sqrt(2.0 * dt / OU_TAU) * rng.standard_normal(m.nu)
            if rng.random() < PUSH_RATE * dt:
                ang = rng.uniform(0.0, 2.0 * math.pi)
                d.qvel[0:2] += rng.uniform(*PUSH_SPEED) * np.array([math.cos(ang), math.sin(ang)])
            target = default + scale * x
            rec["qpos"].append(d.qpos.copy())
            rec["qvel"].append(d.qvel.copy())
            rec["warm"].append(d.qacc_warmstart.copy())
            rec["ctrl"].append(target.copy())
            rec["friction"].append(mu)
            rec["com"].append(com.copy())
            prefall.append(False)
            d.ctrl[:] = target
            ncon = nefc = niter = 0
            for _ in range(SUBSTEPS):
                mujoco.mj_step(m, d)
                ncon, nefc, niter = max(ncon, d.ncon), max(nefc, d.nefc), max(niter, int(d.solver_niter[0]))
            rec["ncon"].append(ncon)
            rec["nefc"].append(nefc)
            rec["niter"].append(niter)
            up_z = 1.0 - 2.0 * (d.qpos[4] ** 2 + d.qpos[5] ** 2)  # world z of the pelvis's z axis
            if d.qpos[2] < FALL_HEIGHT or math.acos(max(-1.0, min(1.0, up_z))) > FALL_TILT or not np.isfinite(d.qpos).all():
                falls += 1
                for i in range(max(start, len(prefall) - PRE_FALL), len(prefall)):
                    prefall[i] = True
                x = reset()
                start = len(rec["qpos"])
    m.geom_friction[foot_geoms, 0] = friction0
    m.body_ipos[torso] = ipos0

    pool = len(rec["qpos"])
    prefall = np.array(prefall)
    pre_idx = np.flatnonzero(prefall)
    n_pre = min(a.states // 2, len(pre_idx))
    pick_pre = rng.choice(pre_idx, n_pre, replace=False)
    rest = np.setdiff1d(np.arange(pool), pick_pre)
    assert len(rest) >= a.states - n_pre, "pool too small: raise --worlds or --steps"
    pick = np.concatenate([pick_pre, rng.choice(rest, a.states - n_pre, replace=False)])
    rng.shuffle(pick)

    os.makedirs(a.out, exist_ok=True)
    arrays = {k: np.asarray(rec[k])[pick] for k in ("qpos", "qvel", "warm", "ctrl", "friction", "com")}
    lane_dr = np.zeros((a.states, m.nbody, 4), np.float32)
    for b in feet:
        lane_dr[:, b, 0] = arrays["friction"]
    lane_dr[:, torso, 1:4] = arrays["com"]
    arrays["lane_dr"] = lane_dr
    arrays["servo"] = np.stack([kp, kd])
    sums = {}
    for name, arr in arrays.items():
        arr = np.ascontiguousarray(arr, dtype="<f4")
        arr.tofile(os.path.join(a.out, name + ".f32"))
        sums[name] = dict(shape=list(arr.shape), sum=float(arr.astype(np.float64).sum()))
    ncon, nefc, niter = (np.asarray(rec[k])[pick] for k in ("ncon", "nefc", "niter"))
    stats = dict(
        pool=pool, falls=falls, picked_prefall=int(n_pre),
        contacts=dict(mean=float(ncon.mean()), max=int(ncon.max()), none=float((ncon == 0).mean())),
        rows=dict(mean=float(nefc.mean()), max=int(nefc.max())),
        newton_iterations=dict(mean=float(niter.mean()), max=int(niter.max())),
        pelvis_height=dict(min=float(arrays["qpos"][:, 2].min()), max=float(arrays["qpos"][:, 2].max())),
    )
    meta = dict(
        generator="tools/g1/make_g1_state_corpus.py", seed=a.seed, states=a.states, worlds=a.worlds, steps=a.steps,
        mujoco=mujoco.__version__, model="noeira/envs/robots/assets/unitree_g1_mjlab.xml",
        nq=m.nq, nv=m.nv, nu=m.nu, nbody=m.nbody, timestep=m.opt.timestep, substeps=SUBSTEPS,
        integrator=mujoco.mjtIntegrator(m.opt.integrator).name, iterations=m.opt.iterations,
        foot_bodies=feet, torso_body=torso, files=sums, stats=stats,
    )
    with open(os.path.join(a.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
