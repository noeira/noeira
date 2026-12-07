"""The env's own kernels around the physics chain: `So101TowelEnv`'s
definition (`noeira/envs/towel/so101_towel_env.mojo`) on the device.

- `actk`: a policy step's action (six values a world, the framework's
  `DT`) clamped to [-1, 1] and mapped onto the actuators' `ctrlrange`, as
  `So101TowelEnv.set_action`; the chain holds it for `frame_skip` physics
  steps.
- `resetk`: the worlds of a mask (every world, or those whose `done` is
  set) back at the env's reset state: the arm at `arm_q0`, every other
  coordinate at `qpos0`, `qvel` 0, the warm start 0, the step count and the
  flags 0. It covers everything a world carries from one step to the next:
  the float64 state, its copy in the chain's dtype, the float64 `qpos` the
  contact kernels read, and the warm start.
- `obsk`: the observation (the six actuated joints' `qpos` and `qvel`,
  then the four corners in the world) and the reward (minus the fold's
  stay and miss metrics, `So101TowelEnv.fold_reward`), read from the
  float64 state, kept in float64 (`OBS64`, `REW64`) and handed to the
  driver in `DT`. After a step it also counts the step and sets `done`:
  the time limit, or a world whose chain raised a flag this episode (a
  capacity the chain's static sizes did not cover; the CPU env ends an
  episode whose physics step raised the same way). `terminated` is
  always 0: the env has no natural termination.
"""

from std.math import sqrt
from std.memory import stack_allocation
from max.gpu import thread_idx, block_idx
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier

from noeira.nn.constants import DT
from .config import TOWEL_GDT

comptime GF = Scalar[TOWEL_GDT]
comptime PG = Pointer[GF, MutAnyOrigin]
comptime PD = Pointer[Scalar[DT], MutAnyOrigin]
comptime PX = Pointer[Float64, MutAnyOrigin]
comptime PI = Pointer[Int32, MutAnyOrigin]
comptime XSH = Pointer[Float64, MutAnyOrigin, address_space=AddressSpace.SHARED]

comptime EOBS = 24
comptime ETPB = 256  # threads of resetk and obsk (a power of two: obsk's tree sum)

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
    pfs_: Int64,
):
    """World w back at the reset state if `all_` or its `done` is set. QWS
    is the solve's warm start slot of problem 0, `pfs` a problem's length."""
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
    if t == 0:
        STEPS[unsafe_offset=w] = 0
        FLAG[unsafe_offset=w] = 0


def obsk(
    SX: PX, VERT0: PX, QADR: PI, V0: PX, COR: PI,
    OBS64: PX, REW64: PX, OBS: PD, REW: PD, DONE: PD, TERM: PD, STEPS: PI, FLAG: PI,
    nq_: Int64, nv_: Int64, n_: Int64, fold_x: Float64, max_steps_: Int64, mode_: Int64,
):
    """`So101TowelEnv.get_obs_list` and `fold_reward` for world w; after a
    step (`OBS_STEP`) the step count and `done` too."""
    var w = block_idx.x
    var t = thread_idx.x
    var mode = Int(mode_)
    if mode == OBS_RESET_DONE and not (Float64(DONE[unsafe_offset=w]) > 0.5):
        return
    var nq = Int(nq_)
    var nv = Int(nv_)
    var n = Int(n_)
    var sw = w * (nq + nv)
    var ob = w * EOBS
    if t < 6:
        var q = SX[unsafe_offset=sw + t]
        var v = SX[unsafe_offset=sw + nq + t]
        OBS64[unsafe_offset=ob + t] = q
        OBS64[unsafe_offset=ob + 6 + t] = v
        OBS[unsafe_offset=ob + t] = Scalar[DT](q)
        OBS[unsafe_offset=ob + 6 + t] = Scalar[DT](v)
    if t < 12:
        var i = Int(COR[unsafe_offset=t // 3])
        var r = t % 3
        var c = VERT0[unsafe_offset=3 * i + r] + SX[unsafe_offset=sw + Int(QADR[unsafe_offset=i]) + r]
        OBS64[unsafe_offset=ob + 12 + t] = c
        OBS[unsafe_offset=ob + 12 + t] = Scalar[DT](c)
    if mode != OBS_STEP:
        return
    var sst = rebind[XSH](stack_allocation[ETPB, Float64, address_space=AddressSpace.SHARED]())
    var smi = rebind[XSH](stack_allocation[ETPB, Float64, address_space=AddressSpace.SHARED]())
    var nst = rebind[XSH](stack_allocation[ETPB, Float64, address_space=AddressSpace.SHARED]())
    var nmi = rebind[XSH](stack_allocation[ETPB, Float64, address_space=AddressSpace.SHARED]())
    var stay = 0.0
    var miss = 0.0
    var ns = 0.0
    var nm = 0.0
    var i = t
    while i < n:
        var x0 = V0[unsafe_offset=3 * i]
        var y0 = V0[unsafe_offset=3 * i + 1]
        var qa = sw + Int(QADR[unsafe_offset=i])
        var x1 = VERT0[unsafe_offset=3 * i] + SX[unsafe_offset=qa]
        var y1 = VERT0[unsafe_offset=3 * i + 1] + SX[unsafe_offset=qa + 1]
        if x0 > fold_x + 1e-6:
            stay += sqrt((x1 - x0) * (x1 - x0) + (y1 - y0) * (y1 - y0))
            ns += 1.0
        elif x0 < fold_x - 1e-6:
            var xm = 2.0 * fold_x - x0
            miss += sqrt((x1 - xm) * (x1 - xm) + (y1 - y0) * (y1 - y0))
            nm += 1.0
        i += ETPB
    sst[unsafe_offset=t] = stay
    smi[unsafe_offset=t] = miss
    nst[unsafe_offset=t] = ns
    nmi[unsafe_offset=t] = nm
    barrier()
    var half = ETPB // 2
    while half > 0:
        if t < half:
            sst[unsafe_offset=t] += sst[unsafe_offset=t + half]
            smi[unsafe_offset=t] += smi[unsafe_offset=t + half]
            nst[unsafe_offset=t] += nst[unsafe_offset=t + half]
            nmi[unsafe_offset=t] += nmi[unsafe_offset=t + half]
        barrier()
        half //= 2
    if t == 0:
        var a = sst[unsafe_offset=0] / max(nst[unsafe_offset=0], 1.0)
        var b = smi[unsafe_offset=0] / max(nmi[unsafe_offset=0], 1.0)
        var rw = -(a + b)
        REW64[unsafe_offset=w] = rw
        REW[unsafe_offset=w] = Scalar[DT](rw)
        var steps = Int(STEPS[unsafe_offset=w]) + 1
        STEPS[unsafe_offset=w] = Int32(steps)
        var done = steps >= Int(max_steps_) or FLAG[unsafe_offset=w] != 0
        DONE[unsafe_offset=w] = Scalar[DT](1.0) if done else Scalar[DT](0.0)
        TERM[unsafe_offset=w] = Scalar[DT](0.0)
