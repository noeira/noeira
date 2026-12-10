#!/usr/bin/env python3
"""MuJoCo Warp on the SO-ARM101 under Euler and under `discrete`: the other
column for `bench_so_arm101_discrete.mojo`.

    # with mujoco 4.0.1, mujoco-warp 4.0.1 and warp-lang on the path (not in
    # the pixi env: install them beside it and set PYTHONPATH)
    python benchmarks/physics3d_gpu/bench_so_arm101_discrete_mjwarp.py [warmup=50] [steps=300]

The same protocol as the Mojo bench where MuJoCo Warp allows it:
- the model `noeira/envs/robots/assets/so_arm101.xml`, the file the Mojo env
  is built from (no `<option>`: Newton, pyramidal cone, 2 ms), the integrator
  set on the compiled model;
- every world at `qpos0`, one target per world held for the whole run: the
  normalised action 0.5 sin(0.37 w + 1.1 i) mapped onto each actuator's
  `ctrlrange`, as the Mojo env maps it;
- a control step is 10 physics steps (the reach env's `FRAME_SKIP`);
  WARMUP control steps untimed, STEPS timed between two synchronisations.

What differs, both in MuJoCo Warp's favour: its control step is PHYSICS ONLY
(the Mojo row also computes the observation, the reward and `done`, and runs
the selective reset), and it is timed twice, eager and as a CUDA graph
captured once and replayed (the Mojo row is eager).

Each row ends with the sum of every world's `qpos` and the number of
contacts over all worlds at the end. The two integrators' sums differ, and
each is within 1e-4 relative of the Mojo bench's for the same integrator
(256 worlds: 179.4194 against 179.4351 under Euler, 179.3975 against
179.4036 under `discrete`): the same model driven to the same poses, not
the same reset to the digit. About one contact a world.

MEASURED on an RTX 5090 (10 Dec 2026, MuJoCo Warp 4.0.1, warp 1.19.0, 50 +
300 control steps), physics steps a second, beside the Mojo bench's rows of
the same day:

| worlds | MuJoCo Warp, Euler | MuJoCo Warp, `discrete` | noeira, Euler | noeira, `discrete` |
|---|---|---|---|---|
| 256 | 0.50 M | 0.46 M | 0.86 M | 0.62 M |
| 1,024 | 1.86 M | 1.69 M | 3.07 M | 1.51 M |
| 4,096 | 6.70 M | 6.01 M | 6.47 M | 2.90 M |

(MuJoCo Warp with its graph; eager it runs 0.06 M, 0.14 M and 0.23 M under
Euler.) Under `discrete` MuJoCo Warp is 2.1 times noeira at 4,096 worlds
and 1.1 times at 1,024; noeira is 1.4 times MuJoCo Warp at 256. `discrete`
costs MuJoCo Warp 8 to 10 % over Euler. MuJoCo Warp's graph takes 5.1 to
6.8 ms a control step whatever the world count, so it gains on every row as
the count grows.
"""

import sys
import time

import mujoco
import numpy as np
import warp as wp
import mujoco_warp as mjw

MODEL = "noeira/envs/robots/assets/so_arm101.xml"
FRAME_SKIP = 10


def bench(mjm, name, n, warmup, steps, use_graph):
    mjd = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, mjd)
    m = mjw.put_model(mjm)
    d = mjw.put_data(mjm, mjd, nworld=n, nconmax=64, njmax=256)

    lo = mjm.actuator_ctrlrange[:, 0]
    hi = mjm.actuator_ctrlrange[:, 1]
    w = np.arange(n)[:, None]
    i = np.arange(mjm.nu)[None, :]
    a = 0.5 * np.sin(0.37 * w + 1.1 * i)
    ctrl = wp.array((lo + (a + 1.0) * 0.5 * (hi - lo)).astype(np.float32), dtype=wp.float32)

    def control_step():
        for _ in range(FRAME_SKIP):
            mjw.step(m, d)

    wp.copy(d.ctrl, ctrl)
    control_step()  # compiles the kernels
    wp.synchronize()
    graph = None
    if use_graph:
        with wp.ScopedCapture() as cap:
            control_step()
        graph = cap.graph

    def one():
        wp.copy(d.ctrl, ctrl)
        if graph is not None:
            wp.capture_launch(graph)
        else:
            control_step()

    for _ in range(warmup):
        one()
    wp.synchronize()
    t0 = time.perf_counter()
    for _ in range(steps):
        one()
    wp.synchronize()
    dt = time.perf_counter() - t0

    q = d.qpos.numpy()
    nacon = d.nacon.numpy() if hasattr(d, "nacon") else None
    print(
        "RESULT side=mjwarp mode=%s model=so_arm101 integrator=%s n_envs=%d steps=%d "
        "us_per_batch_step=%.1f env_steps_per_s=%d physics_steps_per_s=%d qpos_sum=%.10f finite=%s contacts_all_worlds=%s"
        % (
            "graph" if use_graph else "eager", name, n, steps,
            dt / steps * 1e6, int(n * steps / dt), int(n * steps * FRAME_SKIP / dt),
            float(q.astype(np.float64).sum()), bool(np.isfinite(q).all()),
            "?" if nacon is None else int(np.asarray(nacon).sum()),
        ),
        flush=True,
    )


def main():
    warmup = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 300
    wp.config.quiet = True
    wp.init()
    print("mujoco", mujoco.__version__, "| mujoco_warp", getattr(mjw, "__version__", "?"),
          "| warp", wp.__version__, "| device", wp.get_device(), "| warmup", warmup, "| steps", steps, flush=True)
    integrators = [
        ("euler", mujoco.mjtIntegrator.mjINT_EULER),
        ("discrete", mujoco.mjtIntegrator.mjINT_DISCRETE),
    ]
    for n in (256, 1024, 4096):
        for name, code in integrators:
            mjm = mujoco.MjModel.from_xml_path(MODEL)
            mjm.opt.integrator = code
            print("model nv", mjm.nv, "nu", mjm.nu, "ngeom", mjm.ngeom, "h", mjm.opt.timestep,
                  "solver", mujoco.mjtSolver(mjm.opt.solver).name,
                  "cone", mujoco.mjtCone(mjm.opt.cone).name,
                  "integrator", mujoco.mjtIntegrator(mjm.opt.integrator).name, flush=True)
            for use_graph in (False, True):
                try:
                    bench(mjm, name, n, warmup, steps, use_graph)
                except Exception as e:  # an unsupported option is a result, not a crash
                    print("RESULT side=mjwarp mode=%s integrator=%s n_envs=%d FAILED %s %s"
                          % ("graph" if use_graph else "eager", name, n, type(e).__name__, str(e)[:300]), flush=True)


if __name__ == "__main__":
    main()
