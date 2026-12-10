"""`mjTRN_SITE`'s moment: the six-vector gear of an actuator on a site, as a
row over the dofs.

Its own module because three places call it and they must not import each
other: the CPU pose pass and the device pose kernel
(`dynamics/pose_transmission.mojo`), and the Newton solve, which under the
`discrete` integrator builds the metric row of a servo on a site from this
step's moment (`constraints/metric_rows.mojo`).
"""

from layout import TileTensor, TensorLayout

from ..fields import DimsLike, Scratch
from ..kinematics.quat_math import gpu_quat_rotate
from ..constraints.contact_solve import _angular_jacobian_row
from ..gpu.constants import (
    SITE_IDX_BODY,
    SITE_IDX_QUAT_X,
    SITE_IDX_QUAT_Y,
    SITE_IDX_QUAT_Z,
    SITE_IDX_QUAT_W,
)
from .jac_contact_row import _contact_jacobian_row
from .tendon import _site_world


@always_inline
def site_transmission_moment[
    DTYPE: DType,
    V_CAP: Int,
    BATCH: Int,
    D: DimsLike,
    L_SITES: TensorLayout,
    L_BODIES: TensorLayout,
    L_JOINTS: TensorLayout,
    L_MMETA: TensorLayout,
    L_B3: TensorLayout,
    L_CDOF: TensorLayout,
    L_XQUAT: TensorLayout,
](
    env: Int,
    sid: Int,
    dims: D,
    g0: Scalar[DTYPE],
    g1: Scalar[DTYPE],
    g2: Scalar[DTYPE],
    g3: Scalar[DTYPE],
    g4: Scalar[DTYPE],
    g5: Scalar[DTYPE],
    sites: TileTensor[DTYPE, L_SITES, MutAnyOrigin],
    bodies: TileTensor[DTYPE, L_BODIES, MutAnyOrigin],
    joints: TileTensor[DTYPE, L_JOINTS, MutAnyOrigin],
    mmeta: TileTensor[DTYPE, L_MMETA, MutAnyOrigin],
    subtree_com: TileTensor[DTYPE, L_B3, MutAnyOrigin],
    cdof: TileTensor[DTYPE, L_CDOF, MutAnyOrigin],
    xpos: TileTensor[DTYPE, L_B3, MutAnyOrigin],
    xquat: TileTensor[DTYPE, L_XQUAT, MutAnyOrigin],
    mut tJ: Scratch[Scalar[DTYPE], V_CAP],
    mut tW: Scratch[Scalar[DTYPE], V_CAP],
    nv: Int,
):
    """`mjTRN_SITE`'s moment, `jacp^T w + jacr^T w2`, into `tJ`.

    `w` is the gear's force half and `w2` its torque half, both turned into
    the world by the site's frame (`R_body · R_site`). ONE SPELLING FOR BOTH
    TARGETS: the CPU loop and the device kernel below call this.

    ⚠ TWO PROJECTED ROWS, NOT THE 3-BY-nv JACOBIANS. `jac_point` would give
    `jacp` and `jacr` whole, six `nv` vectors of per-thread storage on the
    device to contract them once. `_contact_jacobian_row` is the same
    `cdof_lin + cdof_ang x offset` already dotted with a direction, and
    `_angular_jacobian_row` the same for `cdof_ang`; with the second body
    the world (0) each is `J^T dir` for the site's body alone. Both already
    run inside the device solvers. `tW` is scratch for the second row.

    The site's world pose is composed from `xpos` / `xquat` and the site's
    local record, not read from `site_xpos` — see `tendon._site_world`.
    """
    var s_body = Int(rebind[Scalar[DTYPE]](sites[sid, SITE_IDX_BODY]))
    var sp = _site_world[DTYPE, BATCH](
        env, sid, s_body, dims, sites, xpos, xquat
    )
    var sqx = rebind[Scalar[DTYPE]](sites[sid, SITE_IDX_QUAT_X])
    var sqy = rebind[Scalar[DTYPE]](sites[sid, SITE_IDX_QUAT_Y])
    var sqz = rebind[Scalar[DTYPE]](sites[sid, SITE_IDX_QUAT_Z])
    var sqw = rebind[Scalar[DTYPE]](sites[sid, SITE_IDX_QUAT_W])
    # ⚠ `xquat` IS STORED (x, y, z, w) — w LAST — while a free joint's
    # `qpos` stores it w FIRST.
    var bqx = rebind[Scalar[DTYPE]](xquat[env, s_body * 4 + 0])
    var bqy = rebind[Scalar[DTYPE]](xquat[env, s_body * 4 + 1])
    var bqz = rebind[Scalar[DTYPE]](xquat[env, s_body * 4 + 2])
    var bqw = rebind[Scalar[DTYPE]](xquat[env, s_body * 4 + 3])

    # gear -> a world-frame wrench. `R_body · (R_site · gear)`.
    var wl = gpu_quat_rotate[DTYPE](sqx, sqy, sqz, sqw, g0, g1, g2)
    var w = gpu_quat_rotate[DTYPE](bqx, bqy, bqz, bqw, wl[0], wl[1], wl[2])
    var w2l = gpu_quat_rotate[DTYPE](sqx, sqy, sqz, sqw, g3, g4, g5)
    var w2 = gpu_quat_rotate[DTYPE](
        bqx, bqy, bqz, bqw, w2l[0], w2l[1], w2l[2]
    )

    _contact_jacobian_row[DTYPE, V_CAP](
        env, subtree_com, joints, bodies, mmeta, cdof,
        s_body, 0, sp[0], sp[1], sp[2], w[0], w[1], w[2], tJ, nv,
    )
    _angular_jacobian_row[DTYPE, V_CAP](
        env, joints, bodies, mmeta, cdof,
        s_body, 0, w2[0], w2[1], w2[2], tW, nv,
    )
    for a in range(nv):
        tJ[a] = tJ[a] + tW[a]
