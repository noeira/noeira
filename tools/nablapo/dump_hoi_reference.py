"""The G1 box task ("hoi") of the original NablaPO, as numbers: what our port of
it (`noeira/envs/g1_hoi/`) is held against.

    <venv>/bin/python tools/nablapo/dump_hoi_reference.py \\
        --nablapo references/NablaPO-e5ff5c1 --engine references/NablaEngine \\
        --menagerie references/mujoco_menagerie-main \\
        --clips ~/omniretarget/robot-object --out /tmp/g1_hoi
    <venv>/bin/python tools/nablapo/dump_hoi_reference.py ... --model \\
        noeira/envs/robots/assets/unitree_g1_mjlab_hoi.xml

NOTHING IS WRITTEN AGAIN HERE: every number comes from `HoiEnv`'s own methods
(github.com/sailab-ai/NablaPO at e5ff5c1, Apache-2.0) with the options of its
`configs/demos/hoi_box.toml`, in float64, and every derivative from
`jax.jacrev` through them. The venv is the joystick dump's (jax 0.12.0.1,
mujoco 3.17.0); NablaEngine is read as source for its Python kinematics
(`envs/kin.py`, `envs/convert.py`): its compiled engine is not needed, because
one row is one control step whose physics is GIVEN: a state before it, a
random state after it, and all that the task keeps.

`--model` compares the original's scene with our asset instead: masses,
joints, collision geoms, and for every `<pair>` of the original what MuJoCo's
rule for two geoms gives on ours.

Files, float64, a row a step (or a frame, for `ref_*` and `tab_*`):

    raw_qpos    the clip as its file has it, and `raw_fps`
    ref_*       the clip at 50 Hz and what the task derives from it
    in_*        what goes in        out_*   what the task makes of it
    jac_*       d(out of `G_NAMES`)/d(input), [rows, len(G_NAMES) * size]
    const_*     what the task reads of the robot and of the box
"""

import argparse
import dataclasses
import os
import sys
import tomllib
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

TERMS = ("body_pos", "body_ori", "body_lin_vel", "body_ang_vel", "root_pos",
         "root_ori", "action_rate", "joint_limit", "contact", "object_pos",
         "object_ori")
# the scalars that are differentiated: each weighted term, the penalty before a
# termination, the smooth stand-in of the robot's ending, then fixed random
# mixes of the policy's current input (the newest proprioception and the actor
# blocks), of the goal, of the critic's input and of the setpoints
G_NAMES = TERMS + ("term_pen", "survival", "actor", "goal", "critic", "ctrl")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--nablapo", type=Path, required=True)
    p.add_argument("--engine", type=Path, required=True)
    p.add_argument("--menagerie", type=Path, required=True)
    p.add_argument("--clips", type=Path, required=True)
    p.add_argument("--out", type=Path)
    p.add_argument("--model", type=Path, help="compare the scene with this asset, and stop")
    p.add_argument("--rows", type=int, default=96)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    sys.path.insert(0, str(a.nablapo / "src"))
    sys.path.insert(1, str(a.engine / "src"))
    if a.out is not None:
        os.environ.setdefault("NABLAPO_DATA", str(a.out / "cache"))

    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    import numpy as np
    from nablapo.core.windows import termination_penalty
    from nablapo.tasks.hoi import motion
    from nablapo.tasks.hoi.config import HoiConfig, HoiContactStarts, HoiReward
    from nablapo.tasks.hoi.env import HIST, PROPRIO_DIM, HoiEnv, HoiState

    demo = tomllib.loads((a.nablapo / "configs/demos/hoi_box.toml").read_text())
    tech = demo["techniques"]
    assert "residual_actions" in tech and "applied_action_obs" in tech, tech
    cfg = dataclasses.replace(
        HoiConfig(), residual_action=True, obs_applied_action=True,
        reward=HoiReward(**demo["task"]["reward"]),
        contact_starts=HoiContactStarts(**demo["task"]["contact_starts"]))
    assert tuple(demo["task"]["clips"]) == cfg.clips
    lib = motion.load_omniretarget(a.clips, list(cfg.clips), 0.02)
    env = HoiEnv(lib, cfg, a.menagerie / "unitree_g1" / "scene_mjx.xml")
    if a.model is not None:
        sys.exit(compare_model(np, env, a.model))
    e = env.bind(env.tables())

    n, nu, nq, nv = a.rows, env.nu, env.m.nq, env.m.nv
    qa_, da_ = env.qa, env.da
    F = env.n_frames
    rng = np.random.default_rng(a.seed)
    f64 = lambda x: jnp.asarray(x, jnp.float64)  # noqa: E731
    last = np.asarray(env.ref_last)
    rq, rv = np.asarray(env.ref_qpos, np.float64), np.asarray(env.ref_qvel, np.float64)

    def turned(q, rot):
        """Quaternions q (w first) turned by the rotation vectors rot, in the world."""
        ang = np.linalg.norm(rot, axis=1, keepdims=True)
        d = np.concatenate([np.cos(ang / 2), rot / (ang + 1e-12) * np.sin(ang / 2)], 1)
        w1, x1, y1, z1 = d.T
        w2, x2, y2, z2 = q.T
        return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                         w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], -1)

    # the frames: over the whole clip, and some at its very end
    frame = rng.integers(0, F, n)
    frame[3::16] = F - 1
    frame[4::16] = F - 2
    frame2 = np.minimum(frame + 1, last[frame])

    def states(at, spread, edges=False):
        """The reference's states of the frames `at`, moved: by a little in most
        rows, and far enough to end the episode in some. With `edges`, some rows
        are the reference itself moved in ONE way, to 4 % inside or outside one
        of the four bounds that end an episode: what holds the bounds
        themselves."""
        q, v = rq[at].copy(), rv[at] + rng.normal(size=(n, nv)) * 0.5
        q[:, :3] += rng.normal(size=(n, 3)) * 0.04
        q[0::7, 2] += rng.choice([-0.3, 0.3], len(q[0::7]))  # past the height bound
        tilt = rng.normal(size=(n, 3)) * 0.08
        tilt[2::9] *= 10.0  # past the tilt bound
        q[:, 3:7] = turned(q[:, 3:7], tilt)
        q[:, 7:qa_] += rng.uniform(-spread, spread, (n, nu))
        lo, hi = np.asarray(env.soft_lo), np.asarray(env.soft_hi)
        for i in range(1, n, 5):  # joints past nine tenths of their range
            for j in rng.integers(0, nu, 4):
                q[i, 7 + j] = (hi[j] + 0.05) if rng.random() < 0.5 else (lo[j] - 0.05)
        q[:, qa_:qa_ + 3] += rng.normal(size=(n, 3)) * 0.03
        q[5::6, qa_:qa_ + 3] += rng.choice([-0.6, 0.6], (len(q[5::6]), 3))  # the box far from its place
        turn = rng.normal(size=(n, 3)) * 0.1
        turn[6::8] *= 12.0  # the box tipped over
        q[:, qa_ + 3:qa_ + 7] = turned(q[:, qa_ + 3:qa_ + 7], turn)
        if edges:
            tc = cfg.termination
            for k in range(4):
                for m, i in enumerate(range((8, 9, 10, 12)[k], n, 16)):
                    side = 0.96 if m % 2 == 0 else 1.04
                    q[i] = rq[at[i]]
                    if k == 0:  # the box from its place
                        d = rng.normal(size=3)
                        q[i, qa_:qa_ + 3] += side * tc.object_pos[0] * d / np.linalg.norm(d)
                    elif k == 1:  # the box from its upright: about a horizontal axis
                        rot = side * np.radians(tc.object_tilt_deg[0]) * np.array([np.cos(i), np.sin(i), 0.0])
                        q[i, qa_ + 3:qa_ + 7] = turned(q[i:i + 1, qa_ + 3:qa_ + 7], rot[None])[0]
                    elif k == 2:  # the pelvis's height
                        q[i, 2] += side * tc.height * (1.0 if m % 4 < 2 else -1.0)
                    else:  # its lean: turned about x until gravity's z is that far off
                        w_, x_, y_, z_ = q[i, 3:7]
                        r12, r22 = 2 * (y_ * z_ - w_ * x_), 1 - 2 * (x_ * x_ + y_ * y_)
                        off = lambda th: r22 - (np.sin(th) * r12 + np.cos(th) * r22) - side * tc.tilt  # noqa: E731
                        lo_, hi_ = 0.0, 2.6
                        assert off(lo_) < 0 < off(hi_), (i, off(lo_), off(hi_))
                        for _ in range(60):
                            mid = 0.5 * (lo_ + hi_)
                            lo_, hi_ = (mid, hi_) if off(mid) < 0 else (lo_, mid)
                        q[i, 3:7] = turned(q[i:i + 1, 3:7], np.array([[lo_, 0.0, 0.0]]))[0]
        return q, v

    q0, v0 = states(frame, 0.2)
    q1, v1 = states(frame2, 0.2, edges=True)
    v1[11::24, 5] = 2e3  # a step that the task refuses: the state before it is kept
    act = rng.normal(size=(n, nu)) * 0.8
    prev = rng.normal(size=(n, nu)) * 0.8
    act[::5] *= 8.0  # setpoints past their range
    hist = rng.normal(size=(n, HIST, PROPRIO_DIM))
    force = np.abs(rng.normal(size=(n, env.n_pairs))) * 40.0 * (rng.random((n, env.n_pairs)) < 0.5)
    touch = rng.random((n, 2)) < 0.5
    miss = rng.integers(0, 3, n).astype(np.float64)
    ep = rng.integers(0, 200, n)

    mix_a = rng.normal(size=PROPRIO_DIM + sum(s.dim for s in env.obs.current))
    n_goal = sum(s.dim for s in env.obs.goal)
    n_critic = sum(s.dim for s in env.obs.critic)
    mix_g, mix_c, mix_u = rng.normal(size=n_goal), rng.normal(size=n_critic), rng.normal(size=nu)
    W = demo_window(a.nablapo)
    obj = env.obj0
    keys = jax.random.split(jax.random.PRNGKey(a.seed), n)

    def one(f, f2, ep_, key, q_before, v_before, q_after, v_after, action, prev_a, hist_, force_, touch_, miss_):
        """One world: the task's own batched functions, on a batch of one."""
        b = lambda x: jnp.asarray(x)[None]  # noqa: E731
        ob = jax.tree_util.tree_map(b, obj)
        s = HoiState(b(q_before), b(v_before), jnp.zeros((1, nv)), b(f), b(ep_), b(hist_), b(prev_a), ob,
                     jnp.zeros((1, env.n_pairs)), jnp.zeros((1, 2), bool), b(miss_), jnp.zeros((1,), bool), b(key),
                     e._derive(b(q_before), b(v_before), ob))
        ctrl = e.ctrl_of(action, f)
        a_obs = e.applied_action(action, f)
        s2 = e._finish(s, b(f2), b(a_obs), b(q_after), b(v_after), jnp.zeros((1, nv)), b(force_), b(touch_))
        _, terms = e._reward(s, s2, b(action))
        pen = termination_penalty(e._hazard(s2), env.hazard_thresholds, W[0], W[1], env.dt)[0]
        h, g = e._obs(s2)
        co = e._cobs(s2)[0]
        cur = h[0, (HIST - 1) * PROPRIO_DIM:]
        out = jnp.stack([terms[t][0] for t in TERMS]
                        + [pen, e.survival(s2)[0], cur @ mix_a, g[0] @ mix_g, co @ mix_c, ctrl @ mix_u])
        cf = e.contact_features(s2)
        errs = jnp.stack([x[0] for x in e.object_errors(s2)])
        dead = e._terminated(s2)[0]
        over = (s2.index >= e.ref_last[s2.index])[0]
        return out, dict(hist=s2.hist[0], goal=g[0], critic=co, ctrl=ctrl, prev=s2.prev_a[0], q=s2.qpos[0],
                         v=s2.qvel[0], miss=s2.miss[0], bad=s2.bad[0], dist=cf["dist"][0], normal=cf["normal"][0],
                         contact=cf["contact"][0], errors=errs, hazard=e._hazard(s2)[0], dead=dead, over=over,
                         actor=cur[PROPRIO_DIM:])

    args = (jnp.asarray(frame, jnp.int32), jnp.asarray(frame2, jnp.int32), jnp.asarray(ep, jnp.int32), keys,
            f64(q0), f64(v0), f64(q1), f64(v1), f64(act), f64(prev), f64(hist), f64(force), jnp.asarray(touch),
            f64(miss))
    out, aux = jax.jit(jax.vmap(one))(*args)
    # by the state after the step, the action, and the action before it
    jac = jax.jit(jax.vmap(jax.jacrev(lambda *x: one(*x)[0], argnums=(6, 7, 8, 9))))(*args)

    a.out.mkdir(parents=True, exist_ok=True)

    def save(name, x):
        x = np.asarray(x, np.float64)
        np.save(a.out / f"{name}.npy", np.ascontiguousarray(x.reshape(x.shape[0], -1)))

    one_row = lambda x: np.asarray(x, np.float64).reshape(1, -1)  # noqa: E731

    # ── the clip: as its file has it, and what the task makes of it ──────────
    with np.load(a.clips / f"{cfg.clips[0]}.npz") as z:
        save("raw_qpos", z["qpos"])
        save("raw_fps", one_row(float(z["fps"])))
    save("ref_qpos", rq), save("ref_qvel", rv)
    for name, k in (("body_pos", "rb_pos"), ("body_R", "rb_R"), ("body_lin", "rb_lin"), ("body_ang", "rb_ang"),
                    ("box_R", "ref_objR"), ("pelvis_R", "ref_Rp"), ("goal", "goal_feat"), ("labels", "labels")):
        save(f"ref_{name}", getattr(env, k))
    save("ref_valid", env.valid.astype(np.float64)[:, None])
    save("ref_dmin", env._d_ref_min[:, None])
    save("const_pair_weight", one_row(env.w_pair))

    # ── the robot and the box ────────────────────────────────────────────────
    save("const_soft", one_row(np.r_[env.soft_lo, env.soft_hi]))
    save("const_ctrl", one_row(np.r_[env.ctrl_lo, env.ctrl_hi]))
    save("const_servo", one_row(np.r_[env.kp, env.kd, env.effort, env.action_scale, env.q0]))
    save("const_box", one_row(np.r_[np.asarray(env.obj_half), np.asarray(env.obj_center),
                                    np.asarray(env.obj_rot).reshape(-1)]))
    save("const_capsules", one_row(np.r_[env.radius, env.half_len]))
    save("const_bodies", one_row(np.r_[env.bids, env.pelvis, env.box_b]))
    names = [env.mc.geom(g).name for g in env.cg]
    (a.out / "contact_geoms.txt").write_text("\n".join(names) + "\n")
    save("const_force_mask", one_row(np.asarray(env.force_mask, np.float64)))
    save("const_required", one_row(env.required))
    save("const_window", one_row(np.r_[W[0], W[1], env.hazard_thresholds, env.max_reward]))

    # ── the rows ─────────────────────────────────────────────────────────────
    save("in_frame", frame[:, None]), save("in_frame2", frame2[:, None]), save("in_ep", ep[:, None])
    save("in_q0", q0), save("in_v0", v0), save("in_q1", q1), save("in_v1", v1)
    save("in_action", act), save("in_prev", prev), save("in_hist", hist)
    save("in_force", force), save("in_touch", touch.astype(np.float64)), save("in_miss", miss[:, None])
    save("out_scalars", out)
    for k in ("hist", "goal", "critic", "ctrl", "prev", "q", "v", "dist", "normal", "contact", "errors", "hazard",
              "actor"):
        save(f"out_{k}", aux[k])
    for k in ("miss", "bad", "dead", "over"):
        save(f"out_{k}", np.asarray(aux[k], np.float64)[:, None])
    for name, j in zip(("q1", "v1", "action", "prev"), jac):
        save(f"jac_{name}", j)
    save("mix_actor", mix_a[None]), save("mix_goal", mix_g[None]), save("mix_critic", mix_c[None])
    save("mix_ctrl", mix_u[None])
    (a.out / "names.txt").write_text("\n".join(G_NAMES) + "\n")

    o = np.asarray(out)
    print("rows that each scalar is not 0 in, of", n)
    for i, name in enumerate(G_NAMES):
        print(f"  {name:13s} {int((np.abs(o[:, i]) > 1e-12).sum()):4d}   largest {np.abs(o[:, i]).max():.4g}")
    c = np.asarray(aux["contact"])
    print("frames", F, " start frames without contact", int(env.valid.sum()),
          " pairs in contact, a row's most", int(c.sum(1).max()), " rows with one", int((c.sum(1) > 0).sum()),
          " ended", int(np.asarray(aux["dead"]).sum()), " refused", int(np.asarray(aux["bad"]).sum()),
          " at the clip's end", int(np.asarray(aux["over"]).sum()),
          " setpoints clipped in", int((np.abs(np.asarray(aux["prev"]) - act).max(1) > 1e-9).sum()))
    # each bound that ends an episode, alone: (rows just inside it, rows just outside)
    hz, er, dd = np.asarray(aux["hazard"]), np.asarray(aux["errors"]), np.asarray(aux["dead"])
    tc = cfg.termination
    part = np.stack([(tc.height - hz[:, 0]) / tc.height, (tc.tilt - hz[:, 2]) / tc.tilt,
                     er[:, 0] / tc.object_pos[0], er[:, 2] / np.radians(tc.object_tilt_deg[0])], 1)
    for k, name in enumerate(("height", "lean", "box from its place", "box from its upright")):
        alone = np.all(np.delete(part, k, 1) < 0.9, 1) & ~np.asarray(aux["bad"])
        print(f"  {name:22s} just inside and alive {int((alone & (part[:, k] > 0.9) & (part[:, k] < 1) & ~dd).sum())}"
              f"   just outside and ended {int((alone & (part[:, k] > 1) & (part[:, k] < 1.1) & dd).sum())}")
    print("wrote", a.out)


def demo_window(root):
    """(the penalty's weight, its offsets) that the demo trains with."""
    t = tomllib.loads((root / "configs/tech/termination_penalty.toml").read_text())
    return t["params"]["weight"], tuple(t["defaults"]["hoi"]["offsets"])


def compare_model(np, env, asset):
    """The original's scene (its source model, before the engine's conversion)
    against our asset. Returns the number of differences."""
    import mujoco
    theirs, ours = env.mc, mujoco.MjModel.from_xml_path(str(asset))
    bad = 0

    def check(what, x, y, tol=1e-6):  # the two files round their numbers apart
        nonlocal bad
        x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
        if x.shape != y.shape or np.abs(x - y).max() > tol:
            bad += 1
            worst = "shapes %s %s" % (x.shape, y.shape) if x.shape != y.shape else "%.3g" % np.abs(x - y).max()
            print("  DIFFERS", what, worst)

    check("nq nv nu nbody njnt", [theirs.nq, theirs.nv, theirs.nu, theirs.nbody, theirs.njnt],
          [ours.nq, ours.nv, ours.nu, ours.nbody, ours.njnt])
    names = lambda m, kind, n: [mujoco.mj_id2name(m, kind, i) for i in range(n)]  # noqa: E731
    B, J = mujoco.mjtObj.mjOBJ_BODY, mujoco.mjtObj.mjOBJ_JOINT
    if names(theirs, B, theirs.nbody) != names(ours, B, ours.nbody):
        bad += 1
        print("  DIFFERS the bodies' names or order")
    if names(theirs, J, theirs.njnt) != names(ours, J, ours.njnt):
        bad += 1
        print("  DIFFERS the joints' names or order")
    for f in ("body_parentid", "body_pos", "body_quat", "body_mass", "body_inertia", "body_ipos", "body_iquat",
              "jnt_type", "jnt_qposadr", "jnt_dofadr", "jnt_pos", "jnt_axis", "jnt_range",
              "jnt_solref", "jnt_solimp", "jnt_stiffness", "dof_armature", "dof_damping", "dof_frictionloss"):
        check(f, getattr(theirs, f), getattr(ours, f))
    # the motors' limits and gains are not in our asset: the task's test holds
    # `const_servo` against `unitree_g1_mjlab_pd`
    check("timestep, cone, gravity",
          [theirs.opt.timestep, theirs.opt.cone, *theirs.opt.gravity, theirs.opt.impratio],
          [ours.opt.timestep, ours.opt.cone, *ours.opt.gravity, ours.opt.impratio])
    # each solver's own count: the bake says why ours is not theirs
    print("  solver iterations: theirs", theirs.opt.iterations, "ours", ours.opt.iterations)
    # the collision geoms, by name (ours has the visual meshes too)
    G = mujoco.mjtObj.mjOBJ_GEOM
    col = [n for n in names(theirs, G, theirs.ngeom)]
    for n in col:
        g, h = theirs.geom(n).id, mujoco.mj_name2id(ours, G, n)
        if h < 0:
            bad += 1
            print("  DIFFERS no geom", n)
            continue
        for f in ("geom_type", "geom_bodyid", "geom_size", "geom_pos", "geom_quat", "geom_margin", "geom_gap"):
            check(f + " of " + n, getattr(theirs, f)[g], getattr(ours, f)[h])
    extra = [mujoco.mj_id2name(ours, G, h) for h in range(ours.ngeom)
             if (ours.geom_contype[h] or ours.geom_conaffinity[h]) and mujoco.mj_id2name(ours, G, h) not in col]
    if extra:
        bad += 1
        print("  DIFFERS geoms that collide in ours only:", extra)

    # the pairs: what MuJoCo's rule for two geoms gives on ours
    def collides(g, h):
        b1, b2 = int(ours.geom_bodyid[g]), int(ours.geom_bodyid[h])
        w1, w2 = int(ours.body_weldid[b1]), int(ours.body_weldid[b2])
        if w1 == w2:
            return False
        if not ((ours.geom_contype[g] & ours.geom_conaffinity[h]) or (ours.geom_contype[h] & ours.geom_conaffinity[g])):
            return False
        p1, p2 = int(ours.body_weldid[ours.body_parentid[w1]]), int(ours.body_weldid[ours.body_parentid[w2]])
        if (w1 != 0 and w2 != 0) and (p1 == w2 or p2 == w1):
            return False
        for x in range(ours.nexclude):
            s = int(ours.exclude_signature[x])
            if {s >> 16, s & 0xFFFF} == {b1, b2}:
                return False
        return True

    seen, differ = set(), {}
    for p in range(theirs.npair):
        n1, n2 = theirs.geom(int(theirs.pair_geom1[p])).name, theirs.geom(int(theirs.pair_geom2[p])).name
        g, h = mujoco.mj_name2id(ours, G, n1), mujoco.mj_name2id(ours, G, n2)
        seen.add(frozenset((g, h)))
        kind = "foot, foot" if "_foot" in n1 and "_foot" in n2 else "other"
        if not collides(g, h):
            differ.setdefault("a pair of the original's that ours does not make", []).append((n1, n2))
            continue
        assert ours.geom_priority[g] == ours.geom_priority[h] == 0
        mine = dict(condim=max(ours.geom_condim[g], ours.geom_condim[h]),
                    friction=np.maximum(ours.geom_friction[g], ours.geom_friction[h])[[0, 0, 1, 2, 2]],
                    solref=0.5 * (ours.geom_solref[g] + ours.geom_solref[h]),
                    solimp=0.5 * (ours.geom_solimp[g] + ours.geom_solimp[h]),
                    margin=max(ours.geom_margin[g], ours.geom_margin[h]), gap=max(ours.geom_gap[g], ours.geom_gap[h]))
        want = dict(condim=theirs.pair_dim[p], friction=theirs.pair_friction[p], solref=theirs.pair_solref[p],
                    solimp=theirs.pair_solimp[p], margin=theirs.pair_margin[p], gap=theirs.pair_gap[p])
        for k in mine:
            x, y = np.atleast_1d(np.asarray(mine[k], np.float64)), np.atleast_1d(np.asarray(want[k], np.float64))
            if k == "friction":  # only the sliding friction is read at condim 3 and below
                x, y = x[:2], y[:2]
            if np.abs(x - y).max() > 1e-9:
                differ.setdefault("%s of a pair (%s)" % (k, kind), []).append((n1, n2, y.tolist(), x.tolist()))
    made = {frozenset((g, h)) for g in range(ours.ngeom) for h in range(g + 1, ours.ngeom) if collides(g, h)}
    for pair in made - seen:
        g, h = sorted(pair)
        differ.setdefault("a pair that ours makes and the original does not", []).append(
            (mujoco.mj_id2name(ours, G, g), mujoco.mj_id2name(ours, G, h)))
    for what, items in differ.items():
        print("  DIFFERS", what, ":", len(items), "e.g.", items[0])
        bad += 0 if what == "friction of a pair (foot, foot)" else 1
    print("pairs of the original:", theirs.npair, " made by ours:", len(made),
          " differences that are not the foot-on-foot friction:", bad)
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    main()
