"""What one `EulerIntegrator.step` leaves behind on the one-warp route,
against the kernels the route does not launch. Batched G1 (mjlab's), 4 lanes.

On the route `je_budget.newton_warp_route` selects, `step` computes the
smooth dynamics with three launches where it had seven:

    kinematics_warp   for forward_kinematics, compute_subtree_com, compute_cdof
    rne_warp          for compute_bias_forces_rne and compute_body_velocities
    chol_solve_warp   for ldl_factor + ldl_solve

Each kernel has its own test against the kernel it stands for
(`test_warp_fk_gpu`, `test_warp_rne_gpu`, `test_warp_chol_gpu`). This file
asks the question those cannot: does `step` itself, as the batched env builds
it (`LANE_DR=True`), leave every field a later reader expects? A field a
skipped kernel used to write, and that no new kernel writes, keeps the
previous step's value and nothing fails.

One step from a state with a velocity on every dof and each lane's own
centre-of-mass offsets (three different ones a body); then the same state
again through the seven kernels, one by one. Compared, each lane relative to
its largest value (at least 1):

    d.xpos  d.xquat  d.xipos  d.site_xpos  d.subtree_com
    d.xvel  d.xangvel  scratch.cdof  scratch.bias

Checked on every run, so that the comparison is of what it says:
  - THE STEP TOOK THE ROUTE: `scratch.L` and `scratch.rne_cfrc`, which only
    `ldl_factor` and `compute_bias_forces_rne` write, still hold the 777
    written before the step;
  - every compared field held 777 on the device before the step;
  - the step integrated: `qpos` moved;
  - the lanes are apart, and the bodies move.

NOT HERE, because the G1 declares no sensor: that the velocity-stage sensors,
which `step` evaluates after `rne_warp` on this route (they read the
velocities it writes), see this step's velocities.
`test_warp_route_envs_gpu` holds them on dm_control's quadruped.

NVIDIA ONLY: the batched G1 does not build for Metal; this prints SKIP.

Run: pixi run -e nvidia mojo run -I . tests/physics3d/test_warp_step_g1_gpu.mojo
"""

from std.math import abs, sqrt
from max.gpu.host import default_accelerator

from max.gpu.host import DeviceContext

from noeira.envs.phyics3d_batched_env import Phyics3dBatchedEnv
from noeira.envs.robots.unitree_g1_mjlab_config import UnitreeG1MjlabConfig
from noeira.envs.robots.unitree_g1_mjlab_xml import UnitreeG1MjlabModel
from noeira.nn.constants import DT
from noeira.physics3d.kinematics.forward_kinematics import (
    forward_kinematics,
    compute_body_velocities,
)
from noeira.physics3d.dynamics.subtree_com import compute_subtree_com
from noeira.physics3d.dynamics.cdof import compute_cdof
from noeira.physics3d.dynamics.rne import compute_bias_forces_rne

comptime NL = 4
comptime GEnv = Phyics3dBatchedEnv[
    UnitreeG1MjlabModel, UnitreeG1MjlabConfig, NL, TERMINATE_ON_UNHEALTHY=False, LANE_DR=True,
]
comptime NQ = GEnv.NQ
comptime NV = GEnv.NV
comptime NB = GEnv.NBODY
comptime NS = GEnv.MD.NSITE
# The unit tests' bars: poses 2e-6, the rest 5e-6.
comptime BAR_POSE = 2e-6
comptime BAR = 5e-6
comptime POISON = 777.0


def _fields(mut env: GEnv, ctx: DeviceContext[]) raises -> List[List[Float64]]:
    """The nine compared fields, from the device."""
    env.d.xpos.download(ctx)
    env.d.xquat.download(ctx)
    env.d.xipos.download(ctx)
    env.d.site_xpos.download(ctx)
    env.d.subtree_com.download(ctx)
    env.d.xvel.download(ctx)
    env.d.xangvel.download(ctx)
    env.integ_euler.scratch.cdof.download(ctx)
    env.integ_euler.scratch.bias.download(ctx)
    var out = List[List[Float64]]()
    for _ in range(9):
        out.append(List[Float64]())
    for i in range(NL * NB * 3):
        out[0].append(Float64(env.d.xpos.data[i]))
        out[2].append(Float64(env.d.xipos.data[i]))
        out[4].append(Float64(env.d.subtree_com.data[i]))
        out[5].append(Float64(env.d.xvel.data[i]))
        out[6].append(Float64(env.d.xangvel.data[i]))
    for i in range(NL * NB * 4):
        out[1].append(Float64(env.d.xquat.data[i]))
    for i in range(NL * NS * 3):
        out[3].append(Float64(env.d.site_xpos.data[i]))
    for i in range(NL * NV * 6):
        out[7].append(Float64(env.integ_euler.scratch.cdof.data[i]))
    for i in range(NL * NV):
        out[8].append(Float64(env.integ_euler.scratch.bias.data[i]))
    return out^


def _poison(mut env: GEnv, ctx: DeviceContext[]) raises:
    """777 in every compared field and in the two that prove the route."""
    for i in range(NL * NB * 3):
        env.d.xpos.data[i] = POISON
        env.d.xipos.data[i] = POISON
        env.d.subtree_com.data[i] = POISON
        env.d.xvel.data[i] = POISON
        env.d.xangvel.data[i] = POISON
    for i in range(NL * NB * 4):
        env.d.xquat.data[i] = POISON
    for i in range(NL * NS * 3):
        env.d.site_xpos.data[i] = POISON
    for i in range(NL * NV * 6):
        env.integ_euler.scratch.cdof.data[i] = POISON
    for i in range(NL * NV):
        env.integ_euler.scratch.bias.data[i] = POISON
    for i in range(env.integ_euler.scratch.L.n):
        env.integ_euler.scratch.L.data[i] = POISON
    for i in range(env.integ_euler.scratch.rne_cfrc.n):
        env.integ_euler.scratch.rne_cfrc.data[i] = POISON
    env.d.xpos.upload_resident(ctx)
    env.d.xquat.upload_resident(ctx)
    env.d.xipos.upload_resident(ctx)
    env.d.site_xpos.upload_resident(ctx)
    env.d.subtree_com.upload_resident(ctx)
    env.d.xvel.upload_resident(ctx)
    env.d.xangvel.upload_resident(ctx)
    env.integ_euler.scratch.cdof.upload_resident(ctx)
    env.integ_euler.scratch.bias.upload_resident(ctx)
    env.integ_euler.scratch.L.upload_resident(ctx)
    env.integ_euler.scratch.rne_cfrc.upload_resident(ctx)


def _worst(a: List[Float64], b: List[Float64], per_lane: Int) -> Float64:
    var worst = Float64(0)
    for l in range(NL):
        var big = Float64(1)
        var diff = Float64(0)
        for i in range(per_lane):
            var k = l * per_lane + i
            if abs(b[k]) > big:
                big = abs(b[k])
            if abs(a[k] - b[k]) > diff:
                diff = abs(a[k] - b[k])
        if diff / big > worst:
            worst = diff / big
    return worst


def main() raises:
    comptime if not default_accelerator().is_nvidia_gpu():
        print("SKIP test_warp_step_g1_gpu: needs an NVIDIA accelerator (the batched G1)")
        return
    else:
        var ctx = DeviceContext()
        var env = GEnv(ctx)
        env.reset_batch[NL](Optional(ctx), 0)
        env.d.qpos.download(ctx)
        var base = List[Float64]()
        for k in range(NQ):
            base.append(Float64(env.d.qpos.data[k]))
        print("the reset pose's root height:", base[2], " bodies:", NB, " nv:", NV, " sites:", NS)

        # ── the state: each lane its own pose, a velocity on every dof, and
        #    its own centre-of-mass offsets ──────────────────────────────────
        var q0 = List[Float64]()
        var v0 = List[Float64]()
        for l in range(NL):
            for k in range(NQ):
                var q = base[k]
                if k >= 7:
                    q += 0.12 * Float64(l) * Float64((l * 7 + k * 5) % 11 - 5) / 5.0
                q0.append(q)
            # in the air, tilted
            var o = l * NQ
            q0[o + 0] = 0.3 * Float64(l)
            q0[o + 2] = base[2] + 0.4
            var qw = 1.0
            var qx = 0.2 * Float64(l)
            var qy = 0.1 - 0.15 * Float64(l)
            var qz = 0.1 * Float64(l)
            var qn = sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
            q0[o + 3] = qw / qn
            q0[o + 4] = qx / qn
            q0[o + 5] = qy / qn
            q0[o + 6] = qz / qn
            for k in range(NV):
                var v = Float64((l * 7 + k * 5) % 13 - 6)
                if v == 0.0:
                    v = 2.0
                v0.append(v / 3.0)
        for l in range(NL):
            for b in range(NB):
                for k in range(3):
                    env.d.lane_dr.data[(l * NB + b) * 4 + 1 + k] = Scalar[DT](
                        Float64((l * 5 + b * 3 + k * 2) % 7 - 3) / 100.0
                    )
        for i in range(NL * NQ):
            env.d.qpos.data[i] = Scalar[DT](q0[i])
        for i in range(NL * NV):
            env.d.qvel.data[i] = Scalar[DT](v0[i])
            env.d.qacc.data[i] = 0
            env.d.qacc_warmstart.data[i] = 0
            env.d.qfrc.data[i] = 0
        env.d.qpos.upload_resident(ctx)
        env.d.qvel.upload_resident(ctx)
        env.d.qacc.upload_resident(ctx)
        env.d.qacc_warmstart.upload_resident(ctx)
        env.d.qfrc.upload_resident(ctx)
        env.d.lane_dr.upload_resident(ctx)

        # ── one step of the env's integrator ────────────────────────────────
        _poison(env, ctx)
        env.integ_euler.step["gpu"](env.d, env.mf, ctx)
        var stepped = _fields(env, ctx)
        env.integ_euler.scratch.L.download(ctx)
        env.integ_euler.scratch.rne_cfrc.download(ctx)
        env.d.qpos.download(ctx)
        var routed = True
        for i in range(env.integ_euler.scratch.L.n):
            if Float64(env.integ_euler.scratch.L.data[i]) != POISON:
                routed = False
        for i in range(env.integ_euler.scratch.rne_cfrc.n):
            if Float64(env.integ_euler.scratch.rne_cfrc.data[i]) != POISON:
                routed = False
        if not routed:
            raise Error(
                "the step wrote `scratch.L` or `scratch.rne_cfrc`: it did not"
                " take the one-warp route, and this file compared the"
                " reference kernels with themselves"
            )
        print("  ok: the step took the one-warp route (no `L D L'`, no `rne_cfrc`)")
        var moved = Float64(0)
        for i in range(NL * NQ):
            var dq = abs(Float64(env.d.qpos.data[i]) - q0[i])
            if dq != dq:
                raise Error("qpos is not finite after the step")
            if dq > moved:
                moved = dq
        if moved < 1e-4:
            raise Error("the step did not integrate: qpos moved by " + String(moved))
        print("  ok: the step integrated (qpos moved by up to", moved, ")")
        for f in range(9):
            for i in range(len(stepped[f])):
                if stepped[f][i] == POISON:
                    raise Error(
                        "field " + String(f) + ", word " + String(i) + ": the"
                        " step left the value written before it"
                    )
        print("  ok: no compared field keeps what it held before the step")

        # ── the same state through the kernels the route does not launch ────
        for i in range(NL * NQ):
            env.d.qpos.data[i] = Scalar[DT](q0[i])
        env.d.qpos.upload_resident(ctx)
        env.d.qvel.upload_resident(ctx)  # the host copy is still the state's
        _poison(env, ctx)
        forward_kinematics["gpu", DT, BATCH=NL, LANE_DR=True](env.d, env.mf, Optional(ctx))
        compute_subtree_com["gpu", DT, BATCH=NL](env.d, env.mf, Optional(ctx))
        compute_body_velocities["gpu", DT, BATCH=NL, LANE_DR=True](env.d, env.mf, Optional(ctx))
        compute_cdof["gpu", DT, BATCH=NL](env.d, env.mf, env.integ_euler.scratch, Optional(ctx))
        compute_bias_forces_rne["gpu", DT, BATCH=NL](env.d, env.mf, env.integ_euler.scratch, Optional(ctx))
        var reference = _fields(env, ctx)

        var apart = Float64(0)
        for i in range(NB * 3):
            var dd = abs(reference[0][3 * NB * 3 + i] - reference[0][i])
            if dd > apart:
                apart = dd
        var moving = 0
        for i in range(NL * NB * 3):
            if abs(reference[5][i]) > 0.3:
                moving += 1
        print("  lane 3 from lane 0:", apart, "m; body velocity components over 0.3 m/s:", moving)
        if apart < 0.05 or moving < NL * NB:
            raise Error("the lanes hold one pose, or the bodies hardly move")

        var names = [
            "xpos", "xquat", "xipos", "site_xpos", "subtree_com", "xvel",
            "xangvel", "cdof", "bias",
        ]
        var per = [NB * 3, NB * 4, NB * 3, NS * 3, NB * 3, NB * 3, NB * 3, NV * 6, NV]
        var failed = 0
        for f in range(9):
            var e = _worst(stepped[f], reference[f], per[f])
            var bar = BAR_POSE if f < 4 else BAR
            if e <= bar:
                print("  ok:", names[f], e, " (bar", bar, ")")
            else:
                print("  FAIL:", names[f], e, " (bar", bar, ")")
                failed += 1
        if failed > 0:
            raise Error(
                String(failed) + " field(s) the step leaves are not what the"
                " reference kernels compute from the same state"
            )
        print("test_warp_step_g1_gpu: ALL PASS")
