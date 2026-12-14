#!/usr/bin/env python3
"""MuJoCo Warp on the mjlab G1 from a corpus of contact states: the column
beside `bench_g1_corpus.mojo`, same model file, same states, same call.

    # mujoco-warp and warp-lang are not in the pixi env; install them beside it WITHOUT their dependencies, so the
    # env's pinned MuJoCo is the one that loads:
    #   uv pip install --target DIR --no-deps "mujoco-warp==4.0.1" "warp-lang==1.19.0" absl-py etils typing-extensions
    PYTHONPATH=DIR pixi run python benchmarks/physics3d_gpu/bench_g1_corpus_mjwarp.py \
        noeira/envs/robots/assets/unitree_g1_mjlab.xml CORPUS_DIR [warmup=20] [calls=200] [rounds=5]
    # WORLDS=512,1024,4096 and INTEGRATORS=euler,implicitfast in the environment select the rows

The model's actuators are torque motors (the env computes the PD itself,
every substep). Here each motor is turned into the position servo it stands
for on the compiled model: kp and kd from the corpus's `servo.f32` (mjlab's
numbers), force range = the motor's control range (+- effort), no control
range. Under Euler that is the env's physics: an explicit PD clipped to the
effort, re-evaluated each substep. Under implicitfast it is mjlab's.

A timed call is one CUDA graph: four copies (qpos, qvel, qacc_warmstart,
ctrl) and 4 x `mjw.step`. Each round is CALLS graph launches between two
synchronisations; fastest round and median.

Not done here: the corpus's per-world friction and CoM offsets (the model's
own values are used). That changes which contacts slide, not how many there
are.
"""
import os
import sys
import time

import mujoco
import numpy as np
import warp as wp
import mujoco_warp as mjw

SUBSTEPS = 4
CORPUS_WORLDS = 4096


def load(corpus, name, width, n):
    a = np.fromfile(os.path.join(corpus, name + ".f32"), dtype="<f4").reshape(CORPUS_WORLDS, width)
    return np.ascontiguousarray(a[np.arange(n) % CORPUS_WORLDS])


def servo_model(xml, corpus, integrator):
    m = mujoco.MjModel.from_xml_path(xml)
    kpkd = np.fromfile(os.path.join(corpus, "servo.f32"), dtype="<f4").reshape(2, m.nu).astype(np.float64)
    m.actuator_forcerange[:] = m.actuator_ctrlrange
    m.actuator_forcelimited[:] = 1
    m.actuator_ctrllimited[:] = 0
    m.actuator_gainprm[:, 0] = kpkd[0]
    m.actuator_biastype[:] = mujoco.mjtBias.mjBIAS_AFFINE
    m.actuator_biasprm[:, 1] = -kpkd[0]
    m.actuator_biasprm[:, 2] = -kpkd[1]
    m.opt.integrator = integrator
    return m


def bench(mjm, name, corpus, n, warmup, calls, rounds):
    mjd = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, mjd)
    m = mjw.put_model(mjm)
    # The two "limit reached" messages are printed from inside the step, once per world that hit the limit. NablaEngine's
    # kit masks them too, as MuJoCo Warp's own G1 benchmark does. The contact and row overflow warnings stay on: those
    # would mean dropped contacts.
    if hasattr(mjw, "OverflowType") and hasattr(m.opt, "warn_overflow"):
        m.opt.warn_overflow &= ~(mjw.OverflowType.LS_ITERATIONS | mjw.OverflowType.ITERATIONS)
    d = mjw.put_data(mjm, mjd, nworld=n, nconmax=64, njmax=192)

    src = {
        "qpos": wp.array(load(corpus, "qpos", mjm.nq, n), dtype=wp.float32),
        "qvel": wp.array(load(corpus, "qvel", mjm.nv, n), dtype=wp.float32),
        "qacc_warmstart": wp.array(load(corpus, "warm", mjm.nv, n), dtype=wp.float32),
        "ctrl": wp.array(load(corpus, "ctrl", mjm.nu, n), dtype=wp.float32),
    }

    def call():
        for k, a in src.items():
            wp.copy(getattr(d, k), a)
        for _ in range(SUBSTEPS):
            mjw.step(m, d)

    call()  # compiles the kernels
    wp.synchronize()
    with wp.ScopedCapture() as cap:
        call()
    graph = cap.graph

    for _ in range(warmup):
        wp.capture_launch(graph)
    wp.synchronize()
    times = []
    for _ in range(rounds):
        wp.synchronize()
        t0 = time.perf_counter()
        for _ in range(calls):
            wp.capture_launch(graph)
        wp.synchronize()
        times.append((time.perf_counter() - t0) / calls * 1e3)

    q = d.qpos.numpy()
    nacon = int(np.asarray(d.nacon.numpy()).sum()) if hasattr(d, "nacon") else -1
    niter = d.solver_niter.numpy() if hasattr(d, "solver_niter") else None
    nefc = d.nefc.numpy() if hasattr(d, "nefc") else None
    best, med = min(times), sorted(times)[len(times) // 2]
    print(
        "RESULT side=mjwarp model=g1_mjlab integrator=%s worlds=%d ms_per_control_step_best=%.4f "
        "ms_per_control_step_median=%.4f world_steps_per_s=%d physics_steps_per_s=%d"
        % (name, n, best, med, int(n / best * 1e3), int(n * SUBSTEPS / best * 1e3)), flush=True)
    print(
        "CHECK contacts_per_world_at_end=%.3f newton_iters_last_solve=%s capped_last_solve=%s rows_last_solve=%s "
        "rows_max=%s qpos_sum=%.6f finite=%s"
        % (
            nacon / n,
            "?" if niter is None else "%.3f" % float(niter.mean()),
            "?" if niter is None else int((niter >= mjm.opt.iterations).sum()),
            "?" if nefc is None else "%.2f" % float(nefc.mean()),
            "?" if nefc is None else int(nefc.max()),
            float(q.astype(np.float64).sum()), bool(np.isfinite(q).all()),
        ), flush=True)
    print("ROUNDS ms:", " ".join("%.4f" % t for t in times), flush=True)


def main():
    xml, corpus = sys.argv[1], sys.argv[2]
    warmup = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    calls = int(sys.argv[4]) if len(sys.argv) > 4 else 200
    rounds = int(sys.argv[5]) if len(sys.argv) > 5 else 5
    worlds = [int(x) for x in os.environ.get("WORLDS", "512,1024,4096").split(",")]
    only = os.environ.get("INTEGRATORS", "euler,implicitfast").split(",")
    wp.config.quiet = True
    wp.init()
    print("mujoco", mujoco.__version__, "| mujoco_warp", getattr(mjw, "__version__", "?"), "| warp", wp.__version__,
          "| device", wp.get_device(), "| warmup", warmup, "| calls", calls, "| rounds", rounds, flush=True)
    for name, code in (("euler", mujoco.mjtIntegrator.mjINT_EULER),
                       ("implicitfast", mujoco.mjtIntegrator.mjINT_IMPLICITFAST)):
        if name not in only:
            continue
        mjm = servo_model(xml, corpus, code)
        print("model nv", mjm.nv, "nu", mjm.nu, "ngeom", mjm.ngeom, "h", mjm.opt.timestep, "iterations",
              mjm.opt.iterations, "ls_iterations", mjm.opt.ls_iterations, "integrator",
              mujoco.mjtIntegrator(mjm.opt.integrator).name, flush=True)
        for n in worlds:
            try:
                bench(mjm, name, corpus, n, warmup, calls, rounds)
            except Exception as e:  # an unsupported option is a result, not a crash
                print("RESULT side=mjwarp integrator=%s worlds=%d FAILED %s: %s" % (name, n, type(e).__name__, e),
                      flush=True)


if __name__ == "__main__":
    main()
