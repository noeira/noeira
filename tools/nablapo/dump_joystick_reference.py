"""The G1 joystick task of the original NablaPO, as numbers: what our port of it
(`noeira/envs/g1_joystick/`) is held against.

    <venv>/bin/python tools/nablapo/dump_joystick_reference.py \\
        --nablapo references/NablaPO-e5ff5c1 \\
        --menagerie references/mujoco_menagerie-main --out /tmp/g1_joystick

NOTHING IS WRITTEN AGAIN HERE: every number comes from `JoystickEnv`'s own
methods (github.com/sailab-ai/NablaPO at e5ff5c1, Apache-2.0), in float64, and
every derivative from `jax.jacrev` through them. The venv needs what its
pyproject pins for a CPU: jax 0.12.0.1, optax 0.2.8, mujoco and mujoco-mjx 3.17.0.

One row is one control step whose physics is GIVEN: a state before it, a random
state after it, and all that the task keeps (command, clock, history, the draws
of the randomisation). The task's random choices during the step (a new
command, a push, the noise) are read back from its result, so that the port is
given them too.

Files, float64, a row a step:

    in_*    what goes in        out_*   what the task makes of it
    jac_*   d(out of `G_NAMES`)/d(input), [rows, len(G_NAMES) * size]
    const_* what the task reads of the robot
"""

import argparse
import os
import sys
import tomllib
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

TERMS = ("v_lin", "v_lin_fine", "v_yaw", "v_yaw_fine", "v_upright", "v_height",
         "v_pose_upper", "v_pose_leg", "v_slip", "v_clear", "v_flight",
         "v_impact", "v_gait", "v_swing_h", "v_sep", "v_arm_body", "v_arm_env",
         "v_arm_latcm", "v_arm_swing", "v_arm_elbow", "sat", "action_rate",
         "joint_limit")
# the scalars that are differentiated: each weighted term, the penalty before a
# termination, then fixed random mixes of the critic's input, of the newest row
# of the history, and of the setpoints
G_NAMES = TERMS + ("term_pen", "critic", "proprio", "ctrl")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--nablapo", type=Path, required=True)
    p.add_argument("--menagerie", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--rows", type=int, default=96)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    sys.path.insert(0, str(a.nablapo / "src"))

    import jax
    jax.config.update("jax_enable_x64", True)
    import dataclasses
    import jax.numpy as jnp
    import numpy as np
    from nablapo.core.windows import termination_penalty
    from nablapo.tasks.g1.dr import G1DR
    from nablapo.tasks.joystick.config import (
        JoystickCommands, JoystickConfig, JoystickReward, JoystickTerms)
    from nablapo.tasks.joystick.env import HIST, NH, PROPRIO_DIM, JoystickEnv

    demo = tomllib.loads(
        (a.nablapo / "configs/demos/joystick_early.toml").read_text())["task"]
    tup = lambda d: {k: tuple(v) if isinstance(v, list) else v for k, v in d.items()}  # noqa: E731
    cfg = dataclasses.replace(
        JoystickConfig(), qvel_limit=demo["qvel_limit"],
        solver_iterations=demo["solver_iterations"],
        reward=JoystickReward(**demo["reward"]), terms=JoystickTerms(**tup(demo["terms"])),
        commands=JoystickCommands(**tup(demo["commands"])), dr=G1DR(**tup(demo["dr"])))
    env = JoystickEnv(cfg, a.menagerie / "unitree_g1" / "scene_mjx.xml")
    e = env.bind(env.tables())  # arm_ramp = 1: the four arm terms at full weight
    active = [t for t in TERMS if env.weights[t] != 0.0]
    assert active == list(TERMS), set(TERMS) ^ set(active)

    n, nu = a.rows, env.nu
    rng = np.random.default_rng(a.seed)
    key = jax.random.PRNGKey(a.seed)
    k0, k1 = jax.random.split(key)
    s0 = jax.vmap(e.reset)(jax.random.split(k0, n), jnp.zeros(n, jnp.int32))

    def quat(yaw, tilt, way):
        half = 0.5 * tilt
        qt = np.stack([np.cos(half), np.sin(half) * np.cos(way), np.sin(half) * np.sin(way), 0 * half], -1)
        c, s = np.cos(yaw / 2), np.sin(yaw / 2)
        w, x, y, z = qt.T
        return np.stack([c * w - s * z, c * x - s * y, c * y + s * x, c * z + s * w], -1)

    q0 = np.asarray(env.q0, np.float64)
    names = env._jn

    def states(spread):
        """Random states near standing, the feet close to the floor in most."""
        q = np.tile(np.asarray(env.q_stand, np.float64), (n, 1))
        v = rng.normal(size=(n, env.m.nv)) * np.r_[[0.6] * 3, [0.8] * 3, [2.0] * nu]
        q[:, :2] = rng.uniform(-3, 3, (n, 2))
        tilt = np.abs(rng.normal(size=n)) * 0.25
        tilt[5::12] = rng.uniform(1.2, 2.0, len(tilt[5::12]))  # fallen, or nearly
        q[:, 3:7] = quat(rng.uniform(-np.pi, np.pi, n), tilt, rng.uniform(-np.pi, np.pi, n))
        q[:, 7:] = q0 + rng.uniform(-spread, spread, (n, nu))
        # a third of the rows: the arms pressed against the body
        for i in range(0, n, 3):
            q[i, 7 + names.index("left_shoulder_roll_joint")] = rng.uniform(-0.35, 0.0)
            q[i, 7 + names.index("right_shoulder_roll_joint")] = rng.uniform(0.0, 0.35)
        # a fifth: some joints past nine tenths of their range
        lo, hi = np.asarray(env.soft_lo), np.asarray(env.soft_hi)
        for i in range(1, n, 5):
            for j in rng.integers(0, nu, 4):
                q[i, 7 + j] = (hi[j] + 0.05) if rng.random() < 0.5 else (lo[j] - 0.05)
        # the height: the lowest sole point just over or under the floor
        post = jax.jit(jax.vmap(lambda qq, vv: env.sole_low(
            env._post(env.mx, env.d0.replace(qpos=qq, qvel=vv)))))
        low = np.asarray(post(jnp.asarray(q), jnp.asarray(v))).min(1)
        near = rng.random(n) < 0.75
        q[:, 2] += np.where(near, rng.uniform(-0.006, 0.03, n) - low, rng.uniform(-0.2, 0.2, n))
        q[7::12, 2] += rng.choice([-0.4, 0.4], len(q[7::12]))  # out of the height's bounds
        return q, v

    qa, va = states(0.3)
    q1, v1 = states(0.3)
    act = rng.normal(size=(n, nu)) * 0.8
    prev = rng.normal(size=(n, nu)) * 0.8
    # two episodes in five have saturated setpoints
    act[::5] *= 8.0
    prev[1::5] *= 8.0
    hist = rng.normal(size=(n, HIST, PROPRIO_DIM))
    cnt = rng.integers(0, NH, n).astype(np.float64)
    phist = q1[:, None, :2] + np.cumsum(rng.normal(size=(n, NH, 2)) * 0.012, 1)
    since = rng.integers(0, 160, n).astype(np.float64)
    # one or two steps before a new command, and before a push
    timers = np.stack([rng.integers(1, 4, n), rng.integers(1, 4, n)], -1).astype(np.float64)
    phase = rng.random(n)

    ks = jax.random.split(k1, (3, n))
    cmd = np.asarray(jax.vmap(e.sample_cmd)(ks[0]), np.float64)
    mult = np.asarray(jax.vmap(e.sample_mult)(ks[1]), np.float64)
    f64 = lambda x: jnp.asarray(x, jnp.float64)  # noqa: E731
    xi = s0.xi._replace(
        friction=f64(s0.xi.friction), enc_bias=f64(s0.xi.enc_bias), com=f64(s0.xi.com), kp=f64(s0.xi.kp),
        delay=f64(s0.xi.delay), cmd=f64(cmd), mult=f64(mult), phase=f64(phase), since=f64(since),
        timers=f64(timers), phist=f64(phist), pcnt=f64(cnt), vavg=jnp.zeros((n, 2), jnp.float64))
    s0 = s0._replace(dx=s0.dx.replace(qpos=f64(qa), qvel=f64(va)), hist=f64(hist), prev_a=f64(prev), xi=xi,
                     key=ks[2])

    nc = env.obs.critic_dim
    mix_c = rng.normal(size=nc)
    mix_p = rng.normal(size=PROPRIO_DIM)
    mix_u = rng.normal(size=nu)
    W = demo_window(a.nablapo)

    def one(s, q_before, q_after, v_after, action, prev_a, path):
        s = s._replace(dx=s.dx.replace(qpos=q_before), prev_a=prev_a, xi=s.xi._replace(phist=path))
        s2 = e.finish_physics(s, action, q_after, v_after, s.dx.qacc_warmstart)
        _, terms = e.reward(s, s2, action)
        pen = termination_penalty(e.hazard_features(s2)[None], env.hazard_thresholds, W[0], W[1], env.dt)[0]
        co = e.critic_obs(s2)
        ctrl = e.ctrl_state(s, action)
        out = jnp.stack([terms[t] for t in TERMS] + [pen, co @ mix_c, s2.hist[-1] @ mix_p, ctrl @ mix_u])
        return out, (s2, co, ctrl)

    args = (s0, f64(qa), f64(q1), f64(v1), f64(act), f64(prev), f64(phist))
    out, (s2, co, ctrl) = jax.jit(jax.vmap(one))(*args)
    jac = jax.jit(jax.vmap(jax.jacrev(lambda *x: one(*x)[0], argnums=(1, 2, 3, 4, 5, 6))))(*args)

    a.out.mkdir(parents=True, exist_ok=True)

    def save(name, x):
        x = np.asarray(x, np.float64)
        np.save(a.out / f"{name}.npy", np.ascontiguousarray(x.reshape(x.shape[0], -1)))

    save("in_q0", qa), save("in_v0", va), save("in_q1", q1), save("in_v1", v1)
    save("in_action", act), save("in_prev", prev), save("in_hist", hist), save("in_phist", phist)
    for k in ("friction", "enc_bias", "com", "kp", "delay", "cmd", "mult", "phase", "since", "pcnt"):
        save(f"in_{k}", getattr(s0.xi, k))
    # the step's random choices, read back
    save("in_new_cmd", s2.xi.cmd), save("in_new_mult", s2.xi.mult)
    save("in_push", push_of(np, q1, v1, np.asarray(s2.dx.qvel)))
    clean = jax.vmap(e.proprio)(s0.dx.replace(qpos=f64(q1), qvel=f64(v1)), s0.xi, f64(act))
    save("in_noise", np.asarray(s2.hist[:, -1]) - np.asarray(clean))

    save("out_scalars", out)
    save("out_v1", s2.dx.qvel), save("out_critic", co), save("out_ctrl", ctrl), save("out_hist", s2.hist)
    for k in ("phase", "since", "pcnt", "vavg", "phist"):
        save(f"out_{k}", getattr(s2.xi, k))
    save("out_goal", jax.vmap(e.goal)(s2))
    save("out_dead", jax.vmap(e.terminated)(s2).astype(jnp.float64))
    save("out_mirror_weight", jax.vmap(e.mirror_weight)(s2))
    save("out_mirror_hist", env.mirror().hist(s2.hist.reshape(n, -1)))
    save("out_mirror_goal", env.mirror().goal(jax.vmap(e.goal)(s2)))
    for name, j in zip(("q0", "q1", "v1", "action", "prev", "phist"), jac):
        save(f"jac_{name}", j)
    save("mix_critic", mix_c[None]), save("mix_proprio", mix_p[None]), save("mix_ctrl", mix_u[None])

    one_row = lambda x: np.asarray(x, np.float64).reshape(1, -1)  # noqa: E731
    save("const_stand", one_row(np.r_[env.q_stand, env.foot_z0]))
    save("const_soft", one_row(np.r_[env.soft_lo, env.soft_hi]))
    save("const_ctrl", one_row(np.r_[env.ctrl_lo, env.ctrl_hi]))
    save("const_servo", one_row(np.r_[env.kp_j, env.kd_j, env.effort_j, env.action_scale]))
    save("const_mirror", one_row(np.r_[env.perm, env.sign]))
    save("const_body_mass", one_row(env.m.body_mass))
    (a.out / "names.txt").write_text("\n".join(G_NAMES) + "\n")

    o = np.asarray(out)
    print("rows that each scalar is not 0 in, of", n)
    for i, name in enumerate(G_NAMES):
        print(f"  {name:13s} {int((np.abs(o[:, i]) > 1e-12).sum()):4d}   largest {np.abs(o[:, i]).max():.4g}")
    fired = np.abs(np.asarray(s2.dx.qvel) - v1).max(1) > 1e-9
    print("pushed", int(fired.sum()), " a new command", int((np.abs(np.asarray(s2.xi.cmd) - cmd).max(1) > 0).sum()),
          " steady", int(np.asarray(jax.vmap(e.steady)(s2.xi)).sum()), " delayed", int(np.asarray(xi.delay).sum()),
          " ended", int(np.asarray(jax.vmap(e.terminated)(s2)).sum()))
    print("wrote", a.out)


def demo_window(root):
    """(the penalty's weight, its offsets) that the demo trains with."""
    t = tomllib.loads((root / "configs/tech/termination_penalty.toml").read_text())
    return t["params"]["weight"], tuple(t["defaults"]["joystick"]["offsets"])


def push_of(np, q, v_before, v_after):
    """A push as its draws: the change of the world's velocity in x and y, and of
    the world's yaw rate (which the state holds in the body's axes)."""
    d = v_after - v_before
    w, x, y, z = q[:, 3], q[:, 4], q[:, 5], q[:, 6]
    third = np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)
    return np.stack([d[:, 0], d[:, 1], (third * d[:, 3:6]).sum(-1)], -1)


if __name__ == "__main__":
    main()
