"""The `discrete` integrator's servo terms, per dof — the CPU and device twins.

`mj_effActuation` (engine_metric.c:2179): an actuator whose force depends on
its length or velocity adds `(h^2*gp + h*gv) * moment^T moment` to the metric
and `-h*gp * actuator_velocity * moment` to the smooth force, with
`gv = max(0, -d force / d velocity)` and `gp = max(0, -d force / d length)`.
For the affine bias this engine's actuator record holds, those are `kv` and
`-biasprm[1]`. On a transmission of ONE dof the moment is the single entry
`gear*coef`, so the term is a diagonal entry and the integrator's factor holds
it exactly; `efm_sum_env` leaves, per dof,

    Data.dof_efm_d = sum over the servos on that dof of  gv * (gear*coef)^2
    Data.dof_efm_k = ...                                  gp * (gear*coef)^2

and `integrator/discrete.mojo` scales them by `h` and `h^2`.

WHICH SERVOS CONTRIBUTE THIS STEP is not decided here. MuJoCo skips one that
is clamped by its `forcerange`, or that sits on a joint held at its
`actuatorfrcrange` (`mjd_actuatorDerivSkip`) — the rule the implicit
integrators' derivative already follows, and the actuation routines already
publish its answer per actuator in `Data.actdamp_act`. Both routines below
read that flag and nothing else about saturation.

⚠ TWO SPELLINGS, KEPT SIDE BY SIDE ON PURPOSE. `efm_sum_cpu` walks the host
lists (`apply_actions_fields` holds its `SpecFields` immutably, and a tensor
view needs a mutable owner); `efm_sum_env` walks the device tiles. Statement
for statement the same, in one file so that an edit to one is made with the
other in view, and gated against each other by
`tests/robots/test_so_arm101_discrete_gpu_vs_cpu.mojo` with a servo crossing
its forcerange both ways.

⚠ A TRANSMISSION OVER SEVERAL DOFS IS NOT SUMMED, IT IS POISONED, and so is a
tendon with a spring or a damper (`efm_sum_cpu`'s last loop). Its term is
rank one ACROSS dofs — MuJoCo keeps its diagonal in the factor and solves the
rest by conjugate gradient (`mj_effSolve`) — and the diagonal alone is a
different metric. A NaN on those dofs makes the CPU integrator raise;
`discrete.discrete_actuator_refusal` is the same test asked once, statically,
by an owner that cannot afford to find out at a step.
"""

from std.math import nan
from layout import TileTensor, TensorLayout
from max.gpu import thread_idx, block_idx, block_dim
from noeira.core.tiles import Tile

from noeira.physics3d.fields import Data, DimsLike, SpecFields
from noeira.physics3d.parser.flat_model import (
    ACT_KIND_POSITION,
    ACT_KIND_VELOCITY,
)
from noeira.physics3d.gpu.constants import (
    MODEL_ACTUATOR_SIZE,
    ACT_IDX_KIND,
    ACT_IDX_GEAR,
    ACT_IDX_KV,
    ACT_IDX_BIAS1,
    ACT_IDX_TRN_N,
    ACT_IDX_TRN_DADR_0,
    ACT_IDX_TRN_COEF_0,
    MODEL_ACT_TENDON_SIZE,
    ACTTEN_IDX_STIFFNESS,
    ACTTEN_IDX_DAMPING,
    ACTTEN_IDX_TRN_N,
    ACTTEN_IDX_TRN_DADR_0,
)


def efm_sum_cpu[
    DTYPE: DType, D: DimsLike, D2: DimsLike
](
    sf: SpecFields[DTYPE, D],
    mut d: Data[DTYPE, D2, 1],
):
    """`d.dof_efm_d` / `d.dof_efm_k` from the servos `d.actdamp_act` marks —
    the host twin of `efm_sum_env`, called at the end of
    `apply_actions_fields`."""
    var nv = d.dims.get_nv()
    for i in range(nv):
        d.dof_efm_d.data[i] = Scalar[DTYPE](0)
        d.dof_efm_k.data[i] = Scalar[DTYPE](0)
    for a in range(sf.dims.get_nact()):
        if d.actdamp_act.data[a] == Scalar[DTYPE](0):
            continue
        var o = a * MODEL_ACTUATOR_SIZE
        var kind = Int(sf.actuators.data[o + ACT_IDX_KIND])
        if kind != ACT_KIND_POSITION and kind != ACT_KIND_VELOCITY:
            continue
        var gv = sf.actuators.data[o + ACT_IDX_KV]
        if gv < Scalar[DTYPE](0):
            gv = Scalar[DTYPE](0)
        var gp = -sf.actuators.data[o + ACT_IDX_BIAS1]
        if gp < Scalar[DTYPE](0):
            gp = Scalar[DTYPE](0)
        if gv == Scalar[DTYPE](0) and gp == Scalar[DTYPE](0):
            continue
        var gear = sf.actuators.data[o + ACT_IDX_GEAR]
        var n = Int(sf.actuators.data[o + ACT_IDX_TRN_N])
        for k in range(n):
            var dadr = Int(sf.actuators.data[o + ACT_IDX_TRN_DADR_0 + k])
            if dadr < 0 or dadr >= nv:
                continue
            if n != 1:
                d.dof_efm_k.data[dadr] = nan[DTYPE]()
                continue
            var gc = gear * sf.actuators.data[o + ACT_IDX_TRN_COEF_0 + k]
            d.dof_efm_d.data[dadr] = d.dof_efm_d.data[dadr] + gv * gc * gc
            d.dof_efm_k.data[dadr] = d.dof_efm_k.data[dadr] + gp * gc * gc
    # A tendon with a spring or a damper: a rank-one term of the metric that
    # is not built. Same NaN, on its dofs, so the CPU integrator raises
    # (`discrete_actuator_refusal` is the static half; the device has only
    # that one).
    var n_ten = sf.dims.get_nten()
    if n_ten < 1:
        n_ten = 1
    for t in range(n_ten):
        var to = t * MODEL_ACT_TENDON_SIZE
        if (
            sf.act_tendons.data[to + ACTTEN_IDX_STIFFNESS] == Scalar[DTYPE](0)
            and sf.act_tendons.data[to + ACTTEN_IDX_DAMPING] == Scalar[DTYPE](0)
        ):
            continue
        var nt = Int(sf.act_tendons.data[to + ACTTEN_IDX_TRN_N])
        for k in range(nt):
            var dadr = Int(sf.act_tendons.data[to + ACTTEN_IDX_TRN_DADR_0 + k])
            if dadr >= 0 and dadr < nv:
                d.dof_efm_k.data[dadr] = nan[DTYPE]()


@always_inline
def efm_sum_env[
    DTYPE: DType,
    L_ACT: TensorLayout,
    L_LIVE: TensorLayout,
    L_NV: TensorLayout,
](
    env: Int,
    nv: Int,
    nact: Int,
    acts: TileTensor[DTYPE, L_ACT, MutAnyOrigin],
    live: TileTensor[DTYPE, L_LIVE, MutAnyOrigin],
    efm_d: TileTensor[DTYPE, L_NV, MutAnyOrigin],
    efm_k: TileTensor[DTYPE, L_NV, MutAnyOrigin],
):
    """`efm_d[env, :]`, `efm_k[env, :]` from the servos `live` marks.

    `acts` is the flat actuator table (`SpecFields.actuators`), `live` is
    `Data.actdamp_act` ([BATCH, NACT]): non-zero for a position or velocity
    servo that is not saturated this step.
    """
    for i in range(nv):
        efm_d[env, i] = Scalar[DTYPE](0)
        efm_k[env, i] = Scalar[DTYPE](0)
    for a in range(nact):
        if rebind[Scalar[DTYPE]](live[env, a]) == Scalar[DTYPE](0):
            continue
        var o = a * MODEL_ACTUATOR_SIZE
        var kind = Int(rebind[Scalar[DTYPE]](acts[o + ACT_IDX_KIND]))
        if kind != ACT_KIND_POSITION and kind != ACT_KIND_VELOCITY:
            continue
        var gv = rebind[Scalar[DTYPE]](acts[o + ACT_IDX_KV])
        if gv < Scalar[DTYPE](0):
            gv = Scalar[DTYPE](0)
        var gp = -rebind[Scalar[DTYPE]](acts[o + ACT_IDX_BIAS1])
        if gp < Scalar[DTYPE](0):
            gp = Scalar[DTYPE](0)
        if gv == Scalar[DTYPE](0) and gp == Scalar[DTYPE](0):
            continue
        var gear = rebind[Scalar[DTYPE]](acts[o + ACT_IDX_GEAR])
        var n = Int(rebind[Scalar[DTYPE]](acts[o + ACT_IDX_TRN_N]))
        for k in range(n):
            var dadr = Int(
                rebind[Scalar[DTYPE]](acts[o + ACT_IDX_TRN_DADR_0 + k])
            )
            if dadr < 0 or dadr >= nv:
                continue
            if n != 1:
                efm_k[env, dadr] = nan[DTYPE]()
                continue
            var gc = gear * rebind[Scalar[DTYPE]](
                acts[o + ACT_IDX_TRN_COEF_0 + k]
            )
            efm_d[env, dadr] = (
                rebind[Scalar[DTYPE]](efm_d[env, dadr]) + gv * gc * gc
            )
            efm_k[env, dadr] = (
                rebind[Scalar[DTYPE]](efm_k[env, dadr]) + gp * gc * gc
            )


def efm_sum_kernel[
    DTYPE: DType, NV: Int, NACT: Int, BATCH: Int
](
    acts: Tile[DTYPE, NACT * MODEL_ACTUATOR_SIZE],
    live: Tile[DTYPE, BATCH, NACT],
    efm_d: Tile[DTYPE, BATCH, NV],
    efm_k: Tile[DTYPE, BATCH, NV],
):
    """One thread per environment, after `apply_actions_kernel_gpu`."""
    var env = Int(block_dim.x * block_idx.x + thread_idx.x)
    if env >= BATCH:
        return
    efm_sum_env[DTYPE](env, NV, NACT, acts, live, efm_d, efm_k)
