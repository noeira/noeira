"""SuperMimic's training schedule: the lr and a resumed run (`agent.mojo`).

    pixi run mojo run -I . tests/deep_agents/supermimic/test_supermimic_schedule.mojo

Answers known by construction, no reference implementation.

WHAT EACH SECTION CAN CATCH
===========================
[1] the cosine (`schedule.cosine_lr`): base at 0, 3 % of it from the end of
    its decay (250 / 320 of the run) on, the midpoint between.
[2] realmimic's warm restart (`training/schedule.py` `scheduled_lr`): 0.3 x
    base at the restart, 0.03 x base after its decay, the midpoint 0.165 x.
[3] a resumed agent: it counts on from the checkpoint's iteration to the
    run's total (not by it), keeps the checkpoint's update count while the
    warm-up runs again (its replay is empty), and takes the restarted lr;
    without a restart it stays on the first cosine.
[4] a step planned for a short run (`--lr-floor`, `--lr-end`): the two values
    untouched give the cosine of [1] bit for bit; set, the floor is reached at
    its iteration and held.
[5] the kept checkpoints (`--ckpt-keep`) and their mean (`load_average`): one
    file per checkpoint, the mean of three different policies value by value,
    the last file's world model and counters, files out of order refused.
"""

from std.math import abs
from std.os.path import exists

from noeira.deep_agents.supermimic.agent import sm_agent, sm_cosine_lr, sm_restart_lr
from noeira.deep_agents.supermimic.config import SMConfig
from noeira.deep_agents.supermimic.metrics import sm_kept_path
from noeira.deep_agents.supermimic.params import sm_snapshot
from noeira.deep_agents.supermimic.prompt_eval import sm_stand_library
from noeira.deep_agents.supermimic.robot import G1MjlabRobot


comptime R = G1MjlabRobot
comptime C = SMConfig["cpu", R, 32, 16, 32, 32, 32, 32, 32, 32, 32, 32, 32, 16, 8, 8, 8, 8]


struct Tally:
    var checks: Int
    var fails: Int

    def __init__(out self):
        self.checks = 0
        self.fails = 0

    def truth(mut self, ok: Bool, msg: String):
        self.checks += 1
        if ok:
            print("  ok:", msg)
        else:
            self.fails += 1
            print("  FAIL:", msg)


def _near(a: Float64, b: Float64) -> Bool:
    return abs(a - b) <= 1e-12 * max(abs(b), 1e-30)


def main() raises:
    var t = Tally()
    comptime BASE = 2e-4

    print("\n[1] the cosine")
    t.truth(_near(sm_cosine_lr(0, 320000, BASE), BASE), "base at step 0")
    t.truth(_near(sm_cosine_lr(125000, 320000, BASE), BASE * (0.03 + 0.97 * 0.5)), "the midpoint of its 250k decay")
    t.truth(_near(sm_cosine_lr(250000, 320000, BASE), 0.03 * BASE) and _near(sm_cosine_lr(319999, 320000, BASE), 0.03 * BASE), "3 % from 250k on")

    print("\n[2] the warm restart")
    t.truth(_near(sm_restart_lr(0, 30000, BASE, 0.3), 0.3 * BASE), "0.3 x base at the restart")
    t.truth(_near(sm_restart_lr(15000, 30000, BASE, 0.3), 0.165 * BASE), "0.165 x base halfway")
    t.truth(_near(sm_restart_lr(30000, 30000, BASE, 0.3), 0.03 * BASE) and _near(sm_restart_lr(90000, 30000, BASE, 0.3), 0.03 * BASE), "0.03 x base after its decay")

    print("\n[3] a resumed agent")
    var sim0 = R.SIM.create()
    var agent = sm_agent[C](sm_stand_library[R](2, 200, 0.05, sim0.qpos(2)), 2000, False, 0)
    agent.resume(1000, 400, 0.3, 500)
    agent.train(1004, 0)
    t.truth(agent.iteration == 1004, "it counts on from 1000 to the total 1004, not by it (" + String(agent.iteration) + ")")
    t.truth(agent.updates == 400, "and keeps 400 updates while the warm-up runs again (" + String(agent.updates) + ")")
    t.truth(_near(agent._lr(), sm_restart_lr(4, 500, agent.sched.lr, 0.3)), "its lr is the restart's, 4 steps in")
    var plain = sm_agent[C](sm_stand_library[R](2, 200, 0.05, sim0.qpos(2)), 2000, False, 1)
    plain.resume(1000, 400)
    t.truth(_near(plain._lr(), sm_cosine_lr(1000, 2000, plain.sched.lr)), "without a restart it stays on the first cosine")

    print("\n[4] a planned step")
    var sc = plain.sched.copy()
    var same = True
    for it in range(0, 2001, 125):
        same = same and sc.lr_at(it) == sm_cosine_lr(it, 2000, sc.lr)
    t.truth(same, "untouched, the schedule is the cosine of [1], bit for bit")
    sc.lr_floor = 0.3
    sc.lr_end = 1900
    t.truth(_near(sc.lr_at(0), sc.lr) and _near(sc.lr_at(950), 0.65 * sc.lr), "floor 0.3 at 1900: base at 0, 0.65 x base halfway")
    t.truth(_near(sc.lr_at(1900), 0.3 * sc.lr) and _near(sc.lr_at(2000), 0.3 * sc.lr), "0.3 x base from 1900 on")
    t.truth(sc.lr_at(1899) > 0.3 * sc.lr, "and not before")

    print("\n[5] kept checkpoints and their mean")
    var path = String("/tmp/sm_schedule_test.ckpt")
    plain.train(1004, 0, checkpoint_every=2, checkpoint_path=path, checkpoint_keep=True)
    t.truth(sm_kept_path(path, 1002) == "/tmp/sm_schedule_test_it1002.ckpt", "a kept file is named by its iteration")
    t.truth(exists(sm_kept_path(path, 1002)) and exists(sm_kept_path(path, 1004)), "both checkpoints stayed")
    var third = sm_agent[C](sm_stand_library[R](2, 200, 0.05, sim0.qpos(2)), 2000, False, 2)     # its own seed: another policy
    var files: List[String] = ["/tmp/sm_schedule_a.ckpt", "/tmp/sm_schedule_b.ckpt", "/tmp/sm_schedule_c.ckpt"]
    agent.trainer.save_state(files[0], 10, 4)
    plain.trainer.save_state(files[1], 20, 8)
    third.trainer.save_state(files[2], 30, 12)
    var a = sm_snapshot["cpu"](agent.trainer.pol, None)
    var b = sm_snapshot["cpu"](plain.trainer.pol, None)
    var c = sm_snapshot["cpu"](third.trainer.pol, None)
    var wm3 = sm_snapshot["cpu"](third.trainer.wm, None)
    var ctr = plain.trainer.load_average(files)
    var m = sm_snapshot["cpu"](plain.trainer.pol, None)
    var wm = sm_snapshot["cpu"](plain.trainer.wm, None)
    var worst = 0.0
    var apart = 0.0
    for i in range(len(m)):
        for j in range(len(m[i])):
            var want = (Float64(a[i][j]) + Float64(b[i][j]) + Float64(c[i][j])) / 3.0
            worst = max(worst, abs(Float64(m[i][j]) - want))
            apart = max(apart, abs(Float64(c[i][j]) - want))
    t.truth(worst <= 1e-6, "the mean of the three policies (worst " + String(worst) + ")")
    t.truth(apart > 1e-2, "which differ: the last one is up to " + String(apart) + " from it")
    var wm_diff = 0.0
    for i in range(len(wm)):
        for j in range(len(wm[i])):
            wm_diff = max(wm_diff, abs(Float64(wm[i][j]) - Float64(wm3[i][j])))
    t.truth(wm_diff == 0.0 and ctr[0] == 30 and ctr[1] == 12, "the world model and the counters are the last file's")
    var refused = False
    var wrong: List[String] = [files[2].copy(), files[0].copy()]
    try:
        _ = plain.trainer.load_average(wrong)
    except:
        refused = True
    t.truth(refused, "files out of order are refused")

    print("\n===", t.checks - t.fails, "/", t.checks, "passed ===")
    if t.fails > 0:
        raise Error("test_supermimic_schedule: " + String(t.fails) + " failed")
