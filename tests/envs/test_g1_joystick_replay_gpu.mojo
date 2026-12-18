"""A world put back where another has been goes on as that one did.

    pixi run -e nvidia mojo build -I . tests/envs/test_g1_joystick_replay_gpu.mojo -o t
    (on Metal: -D WARP_ON_METAL=1)

Worlds walk for 150 steps, every state saved in a ring that goes round; one of
them starts an episode on the way. At steps before and after that, and after the
ring has begun to write over itself, another env loads the states and must see
the same (the history is rebuilt from the states before) and take the same next
step, bit for bit: the reward and what follows it read the path of the last
stride, also rebuilt. Then left and right: an image of an image is the original.
"""

from std.math import sin

from max.gpu.host import DeviceContext

from noeira.deep_agents.training.diff_env import P, PI, PU
from noeira.envs.g1_joystick.env import G1JoystickEnv, JoystickOptions
from noeira.envs.g1_joystick.chance import DICE_STEP
from noeira.envs.g1_joystick.task import (
    JOY_GOAL, JOY_HIST, JOY_NQ, JOY_NU, JOY_NV, JOY_PATH, JOY_PROPRIO,
)
from noeira.nn.constants import DT
from noeira.nn.core.tensor import Tensor, TensorImpl

comptime F = Scalar[DT]
comptime N = 4
comptime Env = G1JoystickEnv[N, 1]
comptime OBS = Env.OBS_DIM
comptime STATE = Env.CRITIC_DIM
comptime DIM = Env.STATE_DIM
comptime RING = 30 + Env.STATE_BACK
comptime STEPS = 150
comptime AGAIN = 61  # world 1 starts an episode after this step


def at(mut t: Tensor, o: Int = 0) -> P:
    return rebind[P](t.dev.value().unsafe_ptr()).unsafe_offset(o)


def off(
    name: String, mut a: Tensor, mut b: Tensor, n: Int, ctx: DeviceContext[]
) raises -> Int:
    """1 if a number of them differs, or if they are all 0."""
    a.download(ctx)
    b.download(ctx)
    var worst = F(0)
    var which = -1
    var some = False
    for i in range(n):
        some = some or a.data[i] != 0
        var d = abs(a.data[i] - b.data[i])
        if not (d <= worst):
            worst = d
            which = i
    if which >= 0 or not some:
        print("FAIL", name, "off by", worst, "at", which, "| any", some)
        return 1
    return 0


def main() raises:
    var ctx = DeviceContext()
    var env = Env(ctx)
    var other = Env(ctx)
    other.chance = False
    var states = Tensor.alloc_gpu(ctx, RING * N * DIM)
    var one = Tensor.alloc_gpu(ctx, N)
    var act = Tensor.alloc_gpu(ctx, N * JOY_NU)
    var r1 = Tensor.alloc_gpu(ctx, N)
    var r2 = Tensor.alloc_gpu(ctx, N)
    var s1 = Tensor.alloc_gpu(ctx, N * STATE)
    var s2 = Tensor.alloc_gpu(ctx, N * STATE)
    var o1 = Tensor.alloc_gpu(ctx, N * OBS)
    var o2 = Tensor.alloc_gpu(ctx, N * OBS)
    var d1 = Tensor.alloc_gpu(ctx, N)
    var d2 = Tensor.alloc_gpu(ctx, N)
    var zero = TensorImpl[DType.uint64].alloc_gpu(ctx, 1)
    zero.dev.value().enqueue_fill(0)
    var draw = rebind[PU](zero.dev.value().unsafe_ptr())
    var pick = TensorImpl[DType.int32].alloc_gpu(ctx, N)
    var fails = 0
    var compared = 0

    one.dev.value().enqueue_fill(1)
    env.restart(at(one), draw, 5, 0)
    other.restart(at(one), draw, 77, 0)
    for t in range(STEPS):
        # after step t - 1: the state that step t starts from
        env.save_state(at(states, (t % RING) * N * DIM))
        var actions = List[F]()
        for i in range(N * JOY_NU):
            actions.append(F(0.1) * sin(F(t) * 0.37 + F(i) * 1.3))
        act.data = actions^
        act.upload_resident(ctx)
        # the draws of a step are by its number: no noise on what is compared,
        # and the other env throws the same dice
        env.chance = False
        var now = t in (0, 5, 40, 62, 66, 80, 124, 125, 149)
        if now:
            var places = List[Int32]()
            for w in range(N):
                places.append(Int32((t % RING) * N + w))
            pick.data = places^
            pick.upload_resident(ctx)
            other.load_state[RING, N](
                at(states), rebind[PI](pick.dev.value().unsafe_ptr())
            )
            other.key = env.key
            other.tick.dev.value().enqueue_fill(UInt64(t) * UInt64(DICE_STEP))
            var at_t = String(" at step ") + String(t)
            env.observe(0, at(o1))
            other.observe(0, at(o2))
            fails += off("the observation" + at_t, o1, o2, N * OBS, ctx)
            env.observe_state(0, at(s1))
            other.observe_state(0, at(s2))
            fails += off("the critic's" + at_t, s1, s2, N * STATE, ctx)
            fails += off(
                "the last action" + at_t, env.prev, other.prev,
                N * JOY_NU if t > 0 else 0, ctx,
            ) if t > 0 else 0
        env.step(0, at(act), at(r1), at(s1), at(d1))
        if now:
            var at_t = String(" after step ") + String(t)
            other.step(0, at(act), at(r2), at(s2), at(d2))
            fails += off("the reward" + at_t, r1, r2, N, ctx)
            fails += off("the critic's" + at_t, s1, s2, N * STATE, ctx)
            fails += off("positions" + at_t, env.q1, other.q1, N * JOY_NQ, ctx)
            fails += off("speeds" + at_t, env.v1, other.v1, N * JOY_NV, ctx)
            compared += 1
            d1.download(ctx)
            for w in range(N):
                if d1.data[w] != 0:
                    print("world", w, "fell" + at_t)
        if t == AGAIN:
            var which: List[F] = [0, 1, 0, 0]
            one.data = which^
            one.upload_resident(ctx)
            env.chance = True
            env.restart(at(one), draw, 6, 0)
    print("compared", compared, "steps of", N, "worlds")

    # a state of another world, earlier: world 2 of step 130 in every place
    var places = List[Int32](length=N, fill=Int32((130 % RING) * N + 2))
    pick.data = places^
    pick.upload_resident(ctx)
    other.load_state[RING, N](
        at(states), rebind[PI](pick.dev.value().unsafe_ptr())
    )
    ctx.synchronize()
    other.win.d.qpos.download(ctx)
    states.download(ctx)
    for w in range(N):
        for i in range(JOY_NQ):
            if other.win.d.qpos.data[w * JOY_NQ + i] != states.data[
                ((130 % RING) * N + 2) * DIM + i
            ]:
                print("FAIL another world's state, number", i)
                fails += 1

    # left and right
    env.mirror_obs[N](at(o1), at(o2))
    var o3 = Tensor.alloc_gpu(ctx, N * OBS)
    env.mirror_obs[N](at(o2), at(o3))
    fails += off("an image's image", o1, o3, N * OBS, ctx)
    o2.download(ctx)
    var same = 0
    for i in range(N * OBS):
        same += 1 if o1.data[i] == o2.data[i] else 0
    if same > N * OBS // 2:
        print("FAIL the image is the original:", same, "of", N * OBS)
        fails += 1
    # an action in the history is mirrored as an action is
    comptime FROM = 3 * JOY_PROPRIO + 2 * JOY_NU + 6
    var a1 = Tensor.alloc_gpu(ctx, N * JOY_NU)
    var a2 = Tensor.alloc_gpu(ctx, N * JOY_NU)
    var a3 = Tensor.alloc_gpu(ctx, N * JOY_NU)
    var there = List[F]()
    var image = List[F]()
    for w in range(N):
        for j in range(JOY_NU):
            there.append(o1.data[w * OBS + FROM + j])
            image.append(o2.data[w * OBS + FROM + j])
    a1.data = there^
    a1.upload_resident(ctx)
    a3.data = image^
    a3.upload_resident(ctx)
    env.mirror_action[N](at(a1), at(a2))
    fails += off("an action's image", a3, a2, N * JOY_NU, ctx)

    if fails > 0:
        raise Error(String(fails) + " failures")
    print("ALL PASS")
