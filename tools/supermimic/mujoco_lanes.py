"""Stock MuJoCo lanes for `examples/g1/supermimic_eval_mujoco.mojo`: the mjlab G1 with MuJoCo's own position servos.

One `mjModel` shared by every lane, one `mjData` a lane. The servo (kp, kd, the effort limit) is MuJoCo's native
actuator, so `mj_step` evaluates it at every substep and no torque law of ours is in the loop. Nothing here reads
noeira's physics: the XML is the same file, the gains are handed over by the caller.

The physics is chosen by the environment variable SM_MJ:

    model     the XML as it is: Euler, 5 ms, 10 Newton iterations (the training setting)
    default   the same with MuJoCo's default solver budget (100 iterations, 50 line-search steps, tolerance 1e-8)
    mjlab     `default` with the `implicitfast` integrator, as mjlab runs this robot
    fine      `mjlab` at 1 ms (20 substeps a control step)
    elliptic  `mjlab` with the elliptic friction cone

SM_MJ_FRICTION=x keeps the feet's sliding friction at x whatever the evaluation sets (it sets 1; the XML has 0.6).
"""
import os

import mujoco
import numpy as np

XML = "noeira/envs/robots/assets/unitree_g1_mjlab.xml"
CONTROL_DT = 0.02
MODES = ("model", "default", "mjlab", "fine", "elliptic")
_S = {}


def setup(kp, kd, effort):
    """Build the shared model (once) and describe it."""
    if "m" in _S:
        return _S["text"]
    mode = os.environ.get("SM_MJ", "model")
    if mode not in MODES:
        raise ValueError(f"SM_MJ={mode}: one of {MODES}")
    spec = mujoco.MjSpec.from_file(XML)
    kp, kd, effort = (np.array([float(x) for x in v]) for v in (kp, kd, effort))
    if len(spec.actuators) != 29 or not len(kp) == len(kd) == len(effort) == 29:
        raise ValueError("expected 29 actuators and gains")
    for i, a in enumerate(spec.actuators):
        a.gaintype, a.biastype = mujoco.mjtGain.mjGAIN_FIXED, mujoco.mjtBias.mjBIAS_AFFINE
        a.gainprm[0] = kp[i]
        a.biasprm[:3] = (0.0, -kp[i], -kd[i])
        a.ctrllimited, a.forcelimited, a.forcerange = False, True, (-effort[i], effort[i])
    m = spec.compile()
    if [int(m.jnt_qposadr[m.actuator_trnid[i, 0]]) for i in range(29)] != list(range(7, 36)):
        raise ValueError("the actuators are not in joint order")
    if mode != "model":
        m.opt.iterations, m.opt.ls_iterations, m.opt.tolerance = 100, 50, 1e-8
    if mode in ("mjlab", "fine", "elliptic"):
        m.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    if mode == "fine":
        m.opt.timestep = 0.001
    if mode == "elliptic":
        m.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    feet = [g for g in range(m.ngeom) if m.geom_contype[g] and m.body(int(m.geom_bodyid[g])).name.endswith("_ankle_roll_link")]
    if len(feet) != 14 or any(int(m.geom_priority[g]) != 1 for g in feet):
        raise ValueError(f"expected 14 foot geoms of priority 1, found {len(feet)}")
    _S.update(m=m, feet=feet, n=round(CONTROL_DT / m.opt.timestep), fixed=os.environ.get("SM_MJ_FRICTION"))
    if _S["fixed"] is not None:
        m.geom_friction[feet, 0] = float(_S["fixed"])
    _S["text"] = (
        f"MuJoCo {mujoco.__version__} | {mode}: integrator {mujoco.mjtIntegrator(m.opt.integrator).name}, "
        f"cone {mujoco.mjtCone(m.opt.cone).name}, {m.opt.timestep * 1e3:g} ms x {_S['n']}, "
        f"{m.opt.iterations} iterations, tolerance {m.opt.tolerance:g}"
    )
    return _S["text"]


def set_foot_friction(mu):
    if _S["fixed"] is None:
        _S["m"].geom_friction[_S["feet"], 0] = float(mu)


def foot_friction():
    return float(_S["m"].geom_friction[_S["feet"][0], 0])


class Lane:
    """One `mjData`. `qpos`, `qvel`, `ctrl` are views of its memory: the caller reads and writes them in place."""

    def __init__(self):
        self.d = mujoco.MjData(_S["m"])
        self.qpos, self.qvel, self.ctrl = self.d.qpos, self.d.qvel, self.d.ctrl

    def addresses(self):
        return [int(v.ctypes.data) for v in (self.qpos, self.qvel, self.ctrl)]

    def clear(self):
        """Forget the last episode (warm start, time); the caller then writes the state and calls `forward`."""
        mujoco.mj_resetData(_S["m"], self.d)

    def forward(self):
        mujoco.mj_forward(_S["m"], self.d)

    def step(self):
        mujoco.mj_step(_S["m"], self.d, _S["n"])


def _self_test():
    """In mode `model`, the native servo against `g1_mjlab_ref.ReferencePD`'s hand-written torque law on the XML's
    own torque motors: the same smooth random actions from the stand, 100 control steps; the states must agree."""
    import sys
    sys.path.insert(0, "tests/robots")
    import g1_mjlab_ref as ref
    pd = ref.ReferencePD()
    print(setup(pd.kp, pd.kd, pd.effort))
    m = mujoco.MjModel.from_xml_path(XML)
    d = mujoco.MjData(m)
    pd.stand_state(mujoco, m, d)
    lane = Lane()
    lane.clear()
    lane.qpos[:], lane.qvel[:] = d.qpos, d.qvel
    lane.forward()
    rng = np.random.default_rng(0)
    a, worst, clipped = np.zeros(29), 0.0, 0
    for _ in range(100):
        a = 0.8 * a + 0.6 * rng.normal(0, 1.0, 29)
        pd.control_step(mujoco, m, d, a)
        lane.ctrl[:] = pd.default + pd.scale * a
        lane.step()
        clipped += int((np.abs(lane.d.actuator_force) >= pd.effort - 1e-9).sum())
        worst = max(worst, float(np.abs(lane.qpos - d.qpos).max()))
    print(f"worst qpos difference {worst:.2e} | torques at their limit {clipped} | contacts at the end {lane.d.ncon} | pelvis z {lane.qpos[2]:.3f}")
    ok = worst < 1e-9 and clipped > 0 and lane.d.ncon > 0
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(_self_test())
