"""Every spatial tendon's length and Jacobian at this pose, once per step.

`<option integrator="discrete"/>` reads a spatial tendon in up to six places
of the Newton solve: its limit row, its equality row, its spring as a row of
the metric and that row's share of the per-dof weights, and the same two for
a servo on it. Each used to call `spatial_tendon_length_jac` — the polyline
through sites and round wrap geoms — on its own.

⚠⚠ ON THE DEVICE THAT ROUTING, INLINED IN THE `DISCRETE` INSTANTIATION OF THE
PER-ENVIRONMENT NEWTON KERNEL, CAME OUT WRONG. Measured on Metal, 30 Nov
2026, batched env against the CPU env at the same float32 (which is 1e-7 from
float64): a spatial tendon at its limit 0.03 to 0.2 away after a few steps,
a servo on a tendon wrapped round a sphere 4e-4 to 3e-3, while the same servo
on the tendon running straight, a FIXED tendon at its limit, a servo on a
site, and the same spatial rows under Euler were at 1e-9 or bit-equal. One
spelling, right on the CPU; so not the arithmetic. The cause inside that
kernel was not found.

So under `discrete` the routing is not in the solve kernel at all. The
integrator fills a table here, after `cdof` and before the solve — on the
device with a kernel of its own, `tendon_table_kernel`, as small as the pose
pass's, which computes the same routing correctly — and the rows read the
table (`spatial_tendon_from_table`). It also removes five of the six walks
per tendon per step.

WHERE THE TABLE LIVES: the third section of `DynamicsScratch.efm_wp`
(`types.efm_side_cols`), one record of `nv + 1` per tendon — the length, then
the Jacobian. A record is written for a SPATIAL tendon only; nothing reads
the others.

⚠ ONLY UNDER `discrete`. Euler, implicitfast and RK4 keep the in-kernel call
in the limit and equality builders, which is measured right on the device
there (`test_ball_in_cup_gpu_vs_cpu`, and a wrapped tendon at its limit in
the probes of this work).
"""

from layout import TileTensor, TensorLayout
from max.gpu import thread_idx, block_idx, block_dim
from noeira.core.tiles import Tile

from ..fields import Dims, DimsLike, Scratch
from ..types import efm_side_cols
from ..gpu.constants import (
    MODEL_BODY_SIZE,
    MODEL_GEOM_SIZE,
    MODEL_JOINT_SIZE,
    MODEL_META_SIZE,
    MODEL_META_IDX_NTENDON,
    MODEL_SITE_SIZE,
    MODEL_TENDON_SIZE,
    TENDON_IDX_KIND,
    TENDON_KIND_SPATIAL,
)
from .tendon import spatial_tendon_length_jac


@always_inline
def ten_tab_base(nv: Int, nact: Int) -> Int:
    """First column of the tendon section of `efm_wp`."""
    return nv + (nact if nact > 0 else 1)


@always_inline
def spatial_tendon_from_table[
    DTYPE: DType, V_CAP: Int, L_TAB: TensorLayout
](
    env: Int,
    t: Int,
    nv: Int,
    tab: TileTensor[DTYPE, L_TAB, MutAnyOrigin],
    tab_base: Int,
    mut J_row: Scratch[Scalar[DTYPE], V_CAP],
) -> Scalar[DTYPE]:
    """Spatial tendon `t`'s length, with `J_row` its Jacobian: what
    `spatial_tendon_length_jac` returned when the table was filled."""
    var o = tab_base + t * (nv + 1)
    for i in range(nv):
        J_row[i] = rebind[Scalar[DTYPE]](tab[env, o + 1 + i])
    return rebind[Scalar[DTYPE]](tab[env, o])


@always_inline
def tendon_table_env[
    DTYPE: DType,
    V_CAP: Int,
    BATCH: Int,
    D: DimsLike,
    L_TENDONS: TensorLayout,
    L_SITES: TensorLayout,
    L_GEOMS: TensorLayout,
    L_BODIES: TensorLayout,
    L_JOINTS: TensorLayout,
    L_MMETA: TensorLayout,
    L_B3: TensorLayout,
    L_CDOF: TensorLayout,
    L_XQUAT: TensorLayout,
    L_TAB: TensorLayout,
](
    env: Int,
    dims: D,
    tendons: TileTensor[DTYPE, L_TENDONS, MutAnyOrigin],
    sites: TileTensor[DTYPE, L_SITES, MutAnyOrigin],
    geoms: TileTensor[DTYPE, L_GEOMS, MutAnyOrigin],
    bodies: TileTensor[DTYPE, L_BODIES, MutAnyOrigin],
    joints: TileTensor[DTYPE, L_JOINTS, MutAnyOrigin],
    mmeta: TileTensor[DTYPE, L_MMETA, MutAnyOrigin],
    subtree_com: TileTensor[DTYPE, L_B3, MutAnyOrigin],
    cdof: TileTensor[DTYPE, L_CDOF, MutAnyOrigin],
    xpos: TileTensor[DTYPE, L_B3, MutAnyOrigin],
    xquat: TileTensor[DTYPE, L_XQUAT, MutAnyOrigin],
    tab: TileTensor[DTYPE, L_TAB, MutAnyOrigin],
):
    """Fill one environment's records for its spatial tendons."""
    var nv = dims.get_nv()
    var nten = Int(rebind[Scalar[DTYPE]](mmeta[MODEL_META_IDX_NTENDON]))
    if nten > dims.get_ntendon():
        nten = dims.get_ntendon()
    var base = ten_tab_base(nv, dims.get_nact())
    var tJ = Scratch[Scalar[DTYPE], V_CAP](nv, fill=Scalar[DTYPE](0))
    for t in range(nten):
        if (
            Int(rebind[Scalar[DTYPE]](tendons[t, TENDON_IDX_KIND]))
            != TENDON_KIND_SPATIAL
        ):
            continue
        var ten_len = spatial_tendon_length_jac[DTYPE, V_CAP, BATCH](
            env, t, dims, tendons, sites, geoms, bodies, joints, mmeta,
            subtree_com, cdof, xpos, xquat, tJ,
        )
        var o = base + t * (nv + 1)
        tab[env, o] = ten_len
        for i in range(nv):
            tab[env, o + 1 + i] = tJ[i]


def tendon_table_kernel[
    DTYPE: DType,
    NQ: Int,
    NV: Int,
    NBODY: Int,
    NJOINT: Int,
    NGEOM: Int,
    NSITE: Int,
    NTENDON: Int,
    NACT: Int,
    BATCH: Int,
](
    tendons: Tile[DTYPE, NTENDON, MODEL_TENDON_SIZE],
    sites: Tile[DTYPE, NSITE, MODEL_SITE_SIZE],
    geoms: Tile[DTYPE, NGEOM, MODEL_GEOM_SIZE],
    bodies: Tile[DTYPE, NBODY, MODEL_BODY_SIZE],
    joints: Tile[DTYPE, NJOINT, MODEL_JOINT_SIZE],
    mmeta: Tile[DTYPE, MODEL_META_SIZE],
    subtree_com: Tile[DTYPE, BATCH, NBODY * 3],
    cdof: Tile[DTYPE, BATCH, NV * 6],
    xpos: Tile[DTYPE, BATCH, NBODY * 3],
    xquat: Tile[DTYPE, BATCH, NBODY * 4],
    tab: Tile[DTYPE, BATCH, efm_side_cols[NV, NACT, NTENDON]()],
):
    """One thread per environment, after `cdof`, before the solve."""
    var env = Int(block_dim.x * block_idx.x + thread_idx.x)
    if env >= BATCH:
        return
    # ⚠ Every dimension a callee reads is named: an inline `Dims[...]` field
    # that is not named is 0, silently.
    tendon_table_env[DTYPE, NV, BATCH](
        env,
        Dims[
            nq=NQ, nv=NV, nbody=NBODY, njoint=NJOINT, ngeom=NGEOM,
            nsite=NSITE, ntendon=NTENDON, nact=NACT,
        ](),
        tendons, sites, geoms, bodies, joints, mmeta, subtree_com, cdof,
        xpos, xquat, tab,
    )
