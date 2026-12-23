"""The original NablaPO's schedules, as numbers: what `NablaPOConfig`'s
`policy_rate`, `critic_rate` and `left` are held against
(`tests/deep_agents/nablapo/test_nablapo_schedules.mojo`).

    <venv>/bin/python tools/nablapo/dump_schedule_reference.py \\
        --nablapo references/NablaPO-e5ff5c1 --engine references/NablaEngine

NOTHING IS WRITTEN AGAIN HERE: the numbers come from `core/schedules.py`
(github.com/sailab-ai/NablaPO at e5ff5c1, Apache-2.0) with the schedule that
`configs/demos/hoi_box.toml` resolves to. The original counts optimizer steps
(8 of the policy's and 20 of the critic's in an update); a row is the middle
of an update. Prints the rows of the test's table, then the critic's rate
where it has a floor of its own (0.25; the demo gives both the same).
"""

import argparse
import dataclasses
import os
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")

UPDATES = (0, 37, 99, 100, 300, 499, 500, 650, 799, 800, 1000, 2000, 3000, 8000, 15999, 16000, 20000)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nablapo", required=True)
    ap.add_argument("--engine", required=True)
    a = ap.parse_args()
    sys.path.insert(0, a.nablapo + "/src")
    sys.path.insert(0, a.engine + "/src")
    from nablapo.config.loader import resolve
    from nablapo.core import schedules

    cfg = resolve(a.nablapo + "/configs/demos/hoi_box.toml").config
    s, t, c = cfg.learner.schedule, cfg.learner.targets, cfg.learner.critic
    policy = schedules.policy_schedule(s, 1.0, t.steps)
    per_c = c.epochs * c.minibatches
    critic = schedules.lr_schedule(s, 1.0, per_c, schedules.critic_floor(s))
    import jax.numpy as jnp
    print("# update, the policy's rate, the critic's, the step: parts of their base values")
    for u in UPDATES:
        p = float(policy((u + 0.5) * t.steps))
        q = float(critic((u + 0.5) * per_c))
        d = float(schedules.cosine_fraction(jnp.asarray(u), s.decay_steps, t.step_floor, s.decay_start))
        print(f"    Row({u}, {p:.9g}, {q:.9g}, {d:.9g}),")
    own = dataclasses.replace(s, critic_decay_to=0.25)
    critic = schedules.lr_schedule(own, 1.0, per_c, schedules.critic_floor(own))
    policy = schedules.policy_schedule(own, 1.0, t.steps)
    print("# update, the critic's rate with a floor of its own (0.25), the policy's")
    for u in (1000, 3000, 8000, 15999, 20000):
        print(f"    Own({u}, {float(critic((u + 0.5) * per_c)):.9g}, {float(policy((u + 0.5) * t.steps)):.9g}),")
    print("# warmup", s.warmup_steps, "boost", s.boost, "hold", s.decay_start, "end", s.decay_steps,
          "floors", s.decay_to, schedules.critic_floor(s), t.step_floor, "drop", s.drop)


if __name__ == "__main__":
    main()
