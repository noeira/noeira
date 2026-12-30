#!/usr/bin/env python3
"""MuJoCo Warp on HalfCheetah: the column beside `bench_half_cheetah_batch.mojo`, same XML, same call.

    # mujoco-warp and warp-lang are not in the pixi env; install them beside it WITHOUT their dependencies, so the
    # env's pinned MuJoCo is the one that loads:
    #   uv pip install --target DIR --no-deps "mujoco-warp==4.2.0" "warp-lang==1.20.1" absl-py etils typing-extensions
    PYTHONPATH=DIR pixi run python benchmarks/physics3d_gpu/bench_half_cheetah_mjwarp.py [warmup=100] [steps=1000]
    # WORLDS=1,16,64,256,1024,4096 in the environment selects the rows

The Mojo bench's protocol: start at qpos0 with its reset noise (+-0.1 on the positions, 0.1 * normal on the
velocities), ctrl = 0.1 on every actuator, WARMUP untimed env steps, STEPS timed between two synchronisations.
One env step is one CUDA graph of 5 x `mjw.step`; the control is uploaded before each, as in the Mojo bench. The
Mojo column also computes the observation, the reward and the reset; this one is physics alone.

`mjwarp-testspeed` drives the same model with a noise of 0.01 around 0 instead: the robot stands, here it moves.
"""
import os
import sys
import time

import mujoco
import numpy as np
import warp as wp
import mujoco_warp as mjw

XML = "noeira/envs/half_cheetah/assets/half_cheetah.xml"
FRAME_SKIP = 5


def bench(mjm, n, warmup, steps):
    rng = np.random.default_rng(7)
    mjd = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, mjd)
    m = mjw.put_model(mjm)
    d = mjw.put_data(mjm, mjd, nworld=n, nconmax=24, njmax=96)  # per world; ~2 contacts used
    d.qpos.assign((mjd.qpos + rng.uniform(-0.1, 0.1, (n, mjm.nq))).astype(np.float32))
    d.qvel.assign((0.1 * rng.standard_normal((n, mjm.nv))).astype(np.float32))
    ctrl = wp.array(np.full((n, mjm.nu), 0.1, np.float32), dtype=wp.float32, device="cpu", pinned=True)

    def env_step():
        for _ in range(FRAME_SKIP):
            mjw.step(m, d)

    wp.copy(d.ctrl, ctrl)
    env_step()  # compiles the kernels
    wp.synchronize()
    with wp.ScopedCapture() as cap:
        env_step()
    graph = cap.graph

    for _ in range(warmup):
        wp.copy(d.ctrl, ctrl)
        wp.capture_launch(graph)
    wp.synchronize()
    t0 = time.perf_counter()
    for _ in range(steps):
        wp.copy(d.ctrl, ctrl)
        wp.capture_launch(graph)
    wp.synchronize()
    dt = time.perf_counter() - t0
    q = d.qpos.numpy()
    print(
        "RESULT side=mjwarp model=half_cheetah n_envs=%d steps=%d us_per_batch_step=%.1f env_steps_per_s=%d "
        "physics_steps_per_s=%d contacts_per_world=%.2f solver_iters=%.2f finite=%s"
        % (n, steps, dt / steps * 1e6, int(n * steps / dt), int(n * steps * FRAME_SKIP / dt),
           int(np.asarray(d.nacon.numpy()).sum()) / n, float(d.solver_niter.numpy().mean()),
           bool(np.isfinite(q).all())), flush=True)


def main():
    warmup = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
    wp.config.quiet = True
    wp.init()
    print("mujoco", mujoco.__version__, "| mujoco_warp", getattr(mjw, "__version__", "?"), "| warp", wp.__version__,
          "| device", wp.get_device(), flush=True)
    mjm = mujoco.MjModel.from_xml_path(XML)
    for n in (int(x) for x in os.environ.get("WORLDS", "1,16,64,256,1024,4096").split(",")):
        bench(mjm, n, warmup, steps)


if __name__ == "__main__":
    main()
