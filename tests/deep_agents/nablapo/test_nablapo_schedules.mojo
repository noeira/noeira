"""`NablaPOConfig`'s schedules against the original NablaPO's.

    pixi run mojo run -I . tests/deep_agents/nablapo/test_nablapo_schedules.mojo

The table is what `tools/nablapo/dump_schedule_reference.py` prints: the
original's `core/schedules.py` with the schedule of its box demo, at the middle
of an update. Ours has one value an update, the original's cosine moves
inside one: by 4.7e-5 over half of one where it is steepest, which is the
tolerance. The demo gives the critic the policy's floor: the second table is
the critic with a floor of its own.

Then the defaults, which must be what they were before the schedule had a hold,
a boost and a drop: `left` is `cosine` over the run.
"""

from std.math import abs

from noeira.deep_agents.nablapo.options import NablaPOConfig


@fieldwise_init
struct Row(Copyable, Movable):
    var update: Int
    var policy: Float64
    var critic: Float64
    var step: Float64


def main() raises:
    var rows = [
        Row(0, 0.0149999997, 0.00499999989, 1),
        Row(37, 1.125, 0.375, 1),
        Row(99, 2.98500013, 0.995000005, 1),
        Row(100, 3, 1, 1),
        Row(300, 3, 1, 1),
        Row(499, 3, 1, 1),
        Row(500, 2.99666667, 1, 1),
        Row(650, 1.99666667, 1, 1),
        Row(799, 1.00333333, 1, 1),
        Row(800, 1, 1, 1),
        Row(1000, 1, 1, 1),
        Row(2000, 0.990156591, 0.990156591, 0.992351651),
        Row(3000, 0.961076319, 0.961076319, 0.969740868),
        Row(8000, 0.596990943, 0.596990943, 0.686584949),
        Row(15999, 0.100000001, 0.100000001, 0.300000012),
        Row(16000, 0.0199999996, 0.100000001, 0.300000012),
        Row(20000, 0.0199999996, 0.100000001, 0.300000012),
    ]
    var failures = 0
    # a run of 3,000 updates: the schedule's end is its own, not the run's
    var cfg = NablaPOConfig.for_tracking(3000 * 2048 * 64, 1.0)
    comptime TOL = 5e-5
    var worst = 0.0
    for i in range(len(rows)):
        var r = rows[i].copy()
        var p = cfg.policy_rate(r.update, 3000)
        var c = cfg.critic_rate(r.update, 3000)
        var s = cfg.left(cfg.step_floor, r.update, 3000)
        var off = max(abs(p - r.policy), max(abs(c - r.critic), abs(s - r.step)))
        worst = max(worst, off)
        if off > TOL:
            failures += 1
            print(
                "FAIL update", r.update, "| policy", p, "for", r.policy,
                "| critic", c, "for", r.critic, "| step", s, "for", r.step,
            )
    print("the box demo's schedule, 17 updates: worst", worst)
    # the critic with a floor of its own, 0.25 (the step is not in this table)
    var own = [
        Row(1000, 1, 1, 0),
        Row(3000, 0.961076319, 0.967563629, 0),
        Row(8000, 0.596990943, 0.664159119, 0),
        Row(15999, 0.100000001, 0.25, 0),
        Row(20000, 0.0199999996, 0.25, 0),
    ]
    cfg.critic_floor = 0.25
    for i in range(len(own)):
        var r = own[i].copy()
        var c = cfg.critic_rate(r.update, 3000)
        var p = cfg.policy_rate(r.update, 3000)
        if abs(c - r.critic) > TOL or abs(p - r.policy) > TOL:
            failures += 1
            print(
                "FAIL its own floor, update", r.update, "| critic", c, "for",
                r.critic, "| policy", p, "for", r.policy,
            )
    # every part of it shows in the table: a rate above 1, a rate held at 1
    # past the warmup, one between its floor and 1, the floors, the drop
    var boosted = 0
    var held = 0
    var down = 0
    var dropped = 0
    for i in range(len(rows)):
        var r = rows[i].copy()
        if r.policy > 1.5: boosted += 1
        if r.update >= 800 and r.policy == 1: held += 1
        if r.policy < 0.99 and r.policy > 0.11: down += 1
        if r.policy < 0.05 and r.critic > 0.09 and r.update > 1000: dropped += 1
    if boosted < 3 or held < 2 or down < 2 or dropped < 2:
        failures += 1
        print("FAIL the table does not show every part", boosted, held, down, dropped)

    # the defaults: one cosine over the run, no boost, the critic as the policy
    var plain = NablaPOConfig(total_steps=1000)
    var most = 0.0
    for u in range(0, 1300, 7):
        var was = NablaPOConfig.cosine(plain.lr_floor, u, 1000) * plain.rise(u)
        most = max(most, abs(plain.policy_rate(u, 1000) - was))
        most = max(most, abs(plain.critic_rate(u, 1000) - was))
        most = max(
            most,
            abs(
                plain.left(plain.step_floor, u, 1000)
                - NablaPOConfig.cosine(plain.step_floor, u, 1000)
            ),
        )
    if most != 0:
        failures += 1
        print("FAIL the defaults moved by", most)
    # and the humanoid's, whose floors are 1: nothing but the warmup
    var joy = NablaPOConfig.for_humanoid(1000, 1.0)
    for u in [0, 50, 99, 100, 5000]:
        var want = joy.rise(u)
        if joy.policy_rate(u, 1000) != want or joy.critic_rate(u, 1000) != want:
            failures += 1
            print("FAIL the humanoid's rate at", u)
        if joy.left(joy.step_floor, u, 1000) != 1:
            failures += 1
            print("FAIL the humanoid's step at", u)
    if failures > 0:
        raise Error(String(failures) + " failures")
    print("ALL PASS")
