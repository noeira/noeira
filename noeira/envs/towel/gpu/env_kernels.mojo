"""The env's own kernels around the physics chain: `So101TowelEnv`'s
definition (`noeira/envs/towel/so101_towel_env.mojo`) on the device.

- `actk`: a policy step's action (NU values a world, the framework's
  `DT`) clamped to [-1, 1] and mapped onto the actuators' `ctrlrange`, as
  `So101TowelEnv.set_action`; the chain holds it for `frame_skip` physics
  steps.
- `resetk`: the worlds of a mask (every world, or those whose `done` is
  set) back at the env's reset state: the arm at `arm_q0`, every other
  coordinate at `qpos0`, `qvel` 0, the warm start 0, the step count and the
  flags 0. It covers everything a world carries from one step to the next:
  the float64 state, its copy in the chain's dtype, the float64 `qpos` the
  contact kernels read, and the warm start. A reset world also takes its
  pending physical parameters (`params.mojo`: `PWN` into `PW`).
- `obsk[TASK]`: the observation (the NU actuated joints' `qpos` and
  `qvel`, then the task's keypoints in the world) and the task's reward
  (`towel_tasks.mojo`, G6e: the CPU env's `get_obs_list` and
  `task_reward`, the same task functions), read from the float64 state,
  kept in float64 (`OBS64`, `REW64`) and handed to the driver in `DT`. After a step it also counts the step and sets `done`:
  the time limit, or a world whose chain raised a flag this episode (a
  capacity the chain's static sizes did not cover; the CPU env ends an
  episode whose physics step raised the same way). `terminated` is
  always 0: the env has no natural termination. A world's rest positions
  (its keypoints', its reward's) and so its task parameters are at its
  size (`params.rest_pos`).
"""

from std.math import sqrt
from std.memory import stack_allocation
from max.gpu import thread_idx, block_idx
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier

from noeira.nn.constants import DT
from .config import TOWEL_GDT, TOWEL_NU
from .params import NPW, PW_SIZE, PW_CX, rest_pos
from noeira.envs.towel.towel_tasks import TowelTask, KP_MAX, RED_MAX, KPA, TPA, REDA, V3

comptime GF = Scalar[TOWEL_GDT]
comptime PG = Pointer[GF, MutAnyOrigin]
comptime PD = Pointer[Scalar[DT], MutAnyOrigin]
comptime PX = Pointer[Float64, MutAnyOrigin]
comptime PI = Pointer[Int32, MutAnyOrigin]
comptime XSH = Pointer[Float64, MutAnyOrigin, address_space=AddressSpace.SHARED]

comptime ETPB = 256  # threads of resetk and obsk (a power of two: obsk's tree sum)


def task_obs_dim[TASK: TowelTask]() -> Int:
    """The observation's length under TASK: 2 NU + 3 NKP."""
    return 2 * TOWEL_NU + 3 * TASK.NKP

# obsk's modes
comptime OBS_STEP = 0  # after a policy step: obs, reward, step count, done
comptime OBS_RESET_ALL = 1  # after a reset of every world: obs only
comptime OBS_RESET_DONE = 2  # after a reset of the worlds whose done is set: their obs only


def actk(A: PD, LO: PX, HI: PX, CT: PX, nu_: Int64):
    """`So101TowelEnv.set_action`: clamp to [-1, 1], then onto ctrlrange."""
    var w = block_idx.x
    var a = thread_idx.x
    var nu = Int(nu_)
    if a < nu:
        var x = Float64(A[unsafe_offset=w * nu + a])
        if x > 1.0:
            x = 1.0
        if x < -1.0:
            x = -1.0
        var lo = LO[unsafe_offset=a]
        CT[unsafe_offset=w * nu + a] = lo + 0.5 * (x + 1.0) * (HI[unsafe_offset=a] - lo)


def resetk(
    DONE: PD, all_: Int64, SX0: PX, SX: PX, ST: PG, QP: PX, QWS: PG, STEPS: PI, FLAG: PI, nq_: Int64, nv_: Int64,
    pfs_: Int64, PW: PX, PWN: PX,
):
    """World w back at the reset state if `all_` or its `done` is set. QWS
    is the solve's warm start slot of problem 0, `pfs` a problem's length.
    The world's pending parameters (PWN) become its own (PW)."""
    var w = block_idx.x
    if all_ == 0 and not (Float64(DONE[unsafe_offset=w]) > 0.5):
        return
    var t = thread_idx.x
    var nq = Int(nq_)
    var nv = Int(nv_)
    var snw = nq + nv
    var i = t
    while i < snw:
        var v = SX0[unsafe_offset=i]
        SX[unsafe_offset=w * snw + i] = v
        ST[unsafe_offset=w * snw + i] = GF(v)
        if i < nq:
            QP[unsafe_offset=w * nq + i] = v
        i += ETPB
    i = t
    while i < nv:
        QWS[unsafe_offset=w * Int(pfs_) + i] = GF(0)
        i += ETPB
    if t < NPW:
        PW[unsafe_offset=w * NPW + t] = PWN[unsafe_offset=w * NPW + t]
    if t == 0:
        STEPS[unsafe_offset=w] = 0
        FLAG[unsafe_offset=w] = 0


def obsk[TASK: TowelTask](
    SX: PX, VERT0: PX, QADR: PI, V0: PX, KP: PI,
    OBS64: PX, REW64: PX, OBS: PD, REW: PD, DONE: PD, TERM: PD, STEPS: PI, FLAG: PI,
    nq_: Int64, nv_: Int64, n_: Int64, max_steps_: Int64, mode_: Int64, PW: PX,
):
    """The CPU env's `get_obs_list` and `task_reward` for world w; after a
    step (`OBS_STEP`) the step count and `done` too. The task's parameters
    come from its keypoints' rest positions at the world's size (every
    thread derives them: NKP loads)."""
    comptime NOB = 2 * TOWEL_NU + 3 * TASK.NKP
    comptime NR = TASK.NRED
    var w = block_idx.x
    var ssz = PW[unsafe_offset=w * NPW + PW_SIZE]
    var cen = Array[Float64, 3](fill=0.0)
    for r in range(3):
        cen[r] = PW[unsafe_offset=w * NPW + PW_CX + r]
    var t = thread_idx.x
    var mode = Int(mode_)
    if mode == OBS_RESET_DONE and not (Float64(DONE[unsafe_offset=w]) > 0.5):
        return
    var nq = Int(nq_)
    var nv = Int(nv_)
    var n = Int(n_)
    var sw = w * (nq + nv)
    var ob = w * NOB
    if t < TOWEL_NU:
        var q = SX[unsafe_offset=sw + t]
        var v = SX[unsafe_offset=sw + nq + t]
        OBS64[unsafe_offset=ob + t] = q
        OBS64[unsafe_offset=ob + TOWEL_NU + t] = v
        OBS[unsafe_offset=ob + t] = Scalar[DT](q)
        OBS[unsafe_offset=ob + TOWEL_NU + t] = Scalar[DT](v)
    if t < 3 * TASK.NKP:
        var c = _kp_now(SX, VERT0, QADR, KP, sw, t // 3, t % 3, cen, ssz)
        OBS64[unsafe_offset=ob + 2 * TOWEL_NU + t] = c
        OBS[unsafe_offset=ob + 2 * TOWEL_NU + t] = Scalar[DT](c)
    if mode != OBS_STEP:
        return
    # the task's parameters, from its keypoints at rest at this world's size
    var kp0 = KPA(fill=0.0)
    for k in range(3 * TASK.NKP):
        kp0[k] = rest_pos(V0[unsafe_offset=3 * Int(KP[unsafe_offset=k // 3]) + k % 3], cen[k % 3], ssz)
    var tp = TASK.params(kp0)
    # the vertices' terms: a thread's run, then a tree over the block
    var red = rebind[XSH](stack_allocation[ETPB * RED_MAX, Float64, address_space=AddressSpace.SHARED]())
    var acc = REDA(fill=0.0)
    var i = t
    while i < n:
        var x0 = V3(fill=0.0)
        var x1 = V3(fill=0.0)
        var qa_i = Int(QADR[unsafe_offset=i])
        for r in range(3):
            x0[r] = rest_pos(V0[unsafe_offset=3 * i + r], cen[r], ssz)
            x1[r] = rest_pos(VERT0[unsafe_offset=3 * i + r], cen[r], ssz) + (
                SX[unsafe_offset=sw + qa_i + r] if qa_i >= 0 else 0.0  # pinned: on its rest place
            )
        var tm = TASK.terms(x0, x1, tp)
        comptime for k in range(NR):
            acc[k] += tm[k]
        i += ETPB
    comptime for k in range(NR):
        red[unsafe_offset=k * ETPB + t] = acc[k]
    barrier()
    var half = ETPB // 2
    while half > 0:
        if t < half:
            comptime for k in range(NR):
                red[unsafe_offset=k * ETPB + t] += red[unsafe_offset=k * ETPB + t + half]
        barrier()
        half //= 2
    if t == 0:
        var sums = REDA(fill=0.0)
        comptime for k in range(NR):
            sums[k] = red[unsafe_offset=k * ETPB]
        var kp = KPA(fill=0.0)
        for k in range(3 * TASK.NKP):
            kp[k] = _kp_now(SX, VERT0, QADR, KP, sw, k // 3, k % 3, cen, ssz)
        var rw = TASK.reward(sums, kp, kp0, tp)
        REW64[unsafe_offset=w] = rw
        REW[unsafe_offset=w] = Scalar[DT](rw)
        var steps = Int(STEPS[unsafe_offset=w]) + 1
        STEPS[unsafe_offset=w] = Int32(steps)
        var done = steps >= Int(max_steps_) or FLAG[unsafe_offset=w] != 0
        DONE[unsafe_offset=w] = Scalar[DT](1.0) if done else Scalar[DT](0.0)
        TERM[unsafe_offset=w] = Scalar[DT](0.0)


@always_inline
def _kp_now(
    SX: PX, VERT0: PX, QADR: PI, KP: PI, sw: Int, c: Int, r: Int, cen: Array[Float64, 3], ssz: Float64
) -> Float64:
    """Keypoint c's coordinate r in the world now, at the world's size (a
    pinned vertex at its rest place)."""
    var i = Int(KP[unsafe_offset=c])
    var qa = Int(QADR[unsafe_offset=i])
    var x = rest_pos(VERT0[unsafe_offset=3 * i + r], cen[r], ssz)
    return x + (SX[unsafe_offset=sw + qa + r] if qa >= 0 else 0.0)
