"""The mass matrix (CRBA) on one warp (NVIDIA).

`mass_matrix.compute_mass_matrix` with `TREEWALK` is a block of `nv` threads
that meets at seven barriers, one of them around a pass of thread 0 alone (the
children's inertias into their parents'), and walks a dof's ancestors through
global memory. Here a world is one warp, on `warp_rne`'s plan: no lane waits
on a level of the tree, a mask of each body's ancestors says who is under
whom.

  own        the lane of body `b`: its ten inertia words about the root's
             centre of mass.
  composite  the same lane: the sum of the ten words over the bodies under
             `b`, straight-line code over all bodies, those not under `b`
             adding zero.
  force      the lane of dof `d`: the force `I_c cdof_d` of its body's
             composite.
  entries    word `e` of the packed lower triangle, `(i, j)`: `cdof_j . f_i`
             where `j` is `i` or an ancestor of it, zero elsewhere.

The formulas are `mass_matrix`'s own functions. The composite is summed body
by body from the last, not child into parent: the two kernels agree to
rounding.

TWO FORMS OF THE RESULT, both in `scratch.M` (`nv * nv` words a world):

  dense   `M[i * nv + j]`, both triangles, WITHOUT the armature: what every
          other kernel reads.
  packed  words `0 .. nv (nv + 1) / 2 - 1`, `i (i + 1) / 2 + j` for `j <= i`,
          WITH the joints' armature on the diagonal. Only the one-warp Newton
          kernel and `chol_solve_warp` read it, when they are told. The last
          word of the field, which is the last pivot of the dense form, is
          NaN: a dense reader of a packed world cannot go unnoticed.

At most 64 bodies (the mask) and 64 dofs.
"""

from std.collections import Array
from std.sys import size_of
from max.gpu import thread_idx, block_idx, WARP_SIZE
from max.gpu.host import DeviceContext
from noeira.core.tiles import Tile, shared_tile

from .mass_matrix import MM_COMP, mm_body_inertia, mm_dof_force
from .warp_chol import wsync, sh, tri_row_of
from ..joint_types import joint_ndof
from ..fields import Data, Model, DynamicsScratch, DimsLike
from ..gpu.constants import (
    MODEL_BODY_SIZE,
    MODEL_JOINT_SIZE,
    BODY_IDX_PARENT,
    JOINT_IDX_TYPE,
    JOINT_IDX_BODY_ID,
    JOINT_IDX_DOF_ADR,
    JOINT_IDX_ARMATURE,
)

# Words a body has in shared memory: its ten, and two so that four can be
# loaded at once.
comptime _COMP_STRIDE: Int = 12


def _crba_warp_kernel[
    DTYPE: DType,
    NV: Int,
    NBODY: Int,
    NJOINT: Int,
    BATCH: Int,
    PACKED: Bool,
](
    xquat: Tile[DTYPE, BATCH, NBODY * 4],
    xipos: Tile[DTYPE, BATCH, NBODY * 3],
    subtree_com: Tile[DTYPE, BATCH, NBODY * 3],
    bodies: Tile[DTYPE, NBODY, MODEL_BODY_SIZE],
    joints: Tile[DTYPE, NJOINT, MODEL_JOINT_SIZE],
    cdof: Tile[DTYPE, BATCH, NV * 6],
    M: Tile[DTYPE, BATCH, NV * NV],
):
    comptime BODY_ROUNDS = (NBODY + WARP_SIZE - 1) // WARP_SIZE
    comptime JOINT_ROUNDS = (NJOINT + WARP_SIZE - 1) // WARP_SIZE
    comptime DOF_ROUNDS = (NV + WARP_SIZE - 1) // WARP_SIZE
    comptime CDOF_ROUNDS = (NV * 6 + WARP_SIZE - 1) // WARP_SIZE
    comptime NTRI = NV * (NV + 1) // 2
    comptime TRI_ROUNDS = (NTRI + WARP_SIZE - 1) // WARP_SIZE
    comptime W4 = SIMD[DTYPE, 4]
    comptime ALIGN = 4 * size_of[Scalar[DTYPE]]()
    var env = Int(block_idx.x)
    var lane = Int(thread_idx.x)
    if env >= BATCH:
        return

    var par_sh = shared_tile[DType.int32, NBODY]()
    var anc_sh = shared_tile[DType.uint64, NBODY]()
    var dbody_sh = shared_tile[DType.int32, NV]()
    var danc_sh = shared_tile[DType.uint64, NV]()
    var arm_sh = shared_tile[DTYPE, NV if PACKED else 1]()
    var cd_sh = shared_tile[DTYPE, NV * 6]()
    var f_sh = shared_tile[DTYPE, NV * 6]()
    var own_sh = shared_tile[DTYPE, NBODY * _COMP_STRIDE, alignment=ALIGN]()
    var cmp_sh = shared_tile[DTYPE, NBODY * _COMP_STRIDE, alignment=ALIGN]()

    # ── load: the tree, each dof's body, cdof; and the body's own inertia ───
    comptime for r in range(BODY_ROUNDS):
        var b = lane + r * WARP_SIZE
        if b < NBODY:
            par_sh[b] = Int32(
                Int(rebind[Scalar[DTYPE]](bodies[b, BODY_IDX_PARENT]))
            )
            var own = mm_body_inertia[DTYPE](
                env, b, xquat, xipos, subtree_com, bodies
            )
            comptime for k in range(MM_COMP):
                own_sh[b * _COMP_STRIDE + k] = own[k]
            comptime for k in range(MM_COMP, _COMP_STRIDE):
                own_sh[b * _COMP_STRIDE + k] = Scalar[DTYPE](0)
    comptime for r in range(JOINT_ROUNDS):
        var j = lane + r * WARP_SIZE
        if j < NJOINT:
            var jb = Int32(
                Int(rebind[Scalar[DTYPE]](joints[j, JOINT_IDX_BODY_ID]))
            )
            var adr = Int(rebind[Scalar[DTYPE]](joints[j, JOINT_IDX_DOF_ADR]))
            var nd = joint_ndof(
                Int(rebind[Scalar[DTYPE]](joints[j, JOINT_IDX_TYPE]))
            )
            for k in range(nd):
                dbody_sh[adr + k] = jb
                comptime if PACKED:
                    arm_sh[adr + k] = rebind[Scalar[DTYPE]](
                        joints[j, JOINT_IDX_ARMATURE]
                    )
    comptime for r in range(CDOF_ROUNDS):
        var e = lane + r * WARP_SIZE
        if e < NV * 6:
            cd_sh[e] = rebind[Scalar[DTYPE]](cdof[env, e])
    wsync()

    # ── each body's ancestors and itself, one bit a body; the world is no
    #    body's ancestor (bit 0 is set in the world's own word only) ─────────
    comptime for r in range(BODY_ROUNDS):
        var b = lane + r * WARP_SIZE
        if b < NBODY:
            var a = UInt64(1) << UInt64(b)
            var p = Int(rebind[Int32](par_sh[b]))
            for _ in range(NBODY):
                if p <= 0:
                    break
                a = a | (UInt64(1) << UInt64(p))
                p = Int(rebind[Int32](par_sh[p]))
            anc_sh[b] = a
    wsync()

    # ── composite inertias. Every lane loads every body's words (the same
    #    address on the whole warp) and adds those under its own body ────────
    comptime for r in range(BODY_ROUNDS):
        var b = lane + r * WARP_SIZE
        if b < NBODY:
            var s0 = W4(0)
            var s1 = W4(0)
            var s2 = W4(0)
            var bit = UInt64(b)
            comptime for cc in range(NBODY):
                comptime c = NBODY - 1 - cc
                comptime o = c * _COMP_STRIDE
                var under = (
                    (rebind[UInt64](anc_sh[c]) >> bit) & UInt64(1)
                ) != UInt64(0)
                var w0 = own_sh.unsafe_ptr().unsafe_load[width=4, alignment=ALIGN](o)
                var w1 = own_sh.unsafe_ptr().unsafe_load[width=4, alignment=ALIGN](o + 4)
                var w2 = own_sh.unsafe_ptr().unsafe_load[width=4, alignment=ALIGN](o + 8)
                if under:
                    s0 += w0
                    s1 += w1
                    s2 += w2
            var o = b * _COMP_STRIDE
            cmp_sh.unsafe_ptr().unsafe_store[width=4, alignment=ALIGN](o, s0)
            cmp_sh.unsafe_ptr().unsafe_store[width=4, alignment=ALIGN](o + 4, s1)
            cmp_sh.unsafe_ptr().unsafe_store[width=4, alignment=ALIGN](o + 8, s2)
    wsync()

    # ── each dof's force, and its ancestors' mask ───────────────────────────
    comptime for r in range(DOF_ROUNDS):
        var d = lane + r * WARP_SIZE
        if d < NV:
            var db = Int(rebind[Int32](dbody_sh[d]))
            danc_sh[d] = rebind[UInt64](anc_sh[db])
            var c = Array[Scalar[DTYPE], MM_COMP](fill=Scalar[DTYPE](0))
            comptime for k in range(MM_COMP):
                c[k] = sh(cmp_sh, db * _COMP_STRIDE + k)
            var f = mm_dof_force[DTYPE](
                c,
                sh(cd_sh, d * 6 + 0), sh(cd_sh, d * 6 + 1),
                sh(cd_sh, d * 6 + 2), sh(cd_sh, d * 6 + 3),
                sh(cd_sh, d * 6 + 4), sh(cd_sh, d * 6 + 5),
            )
            comptime for k in range(6):
                f_sh[d * 6 + k] = f[k]
    wsync()

    # ── the entries, 32 of the packed triangle a round ──────────────────────
    comptime for r in range(TRI_ROUNDS):
        var e = lane + r * WARP_SIZE
        if e < NTRI:
            var i = tri_row_of(e)
            var j = e - i * (i + 1) // 2
            # The dofs of a body come before those of the bodies under it, and
            # a body's own in the order of its chain: with `j <= i`, "on the
            # chain" is "on an ancestor, or on the same body".
            var mij = Scalar[DTYPE](0)
            var jb = UInt64(Int(rebind[Int32](dbody_sh[j])))
            if (
                (rebind[UInt64](danc_sh[i]) >> jb) & UInt64(1)
            ) != UInt64(0):
                mij = (
                    sh(cd_sh, j * 6 + 0) * sh(f_sh, i * 6 + 0)
                    + sh(cd_sh, j * 6 + 1) * sh(f_sh, i * 6 + 1)
                    + sh(cd_sh, j * 6 + 2) * sh(f_sh, i * 6 + 2)
                    + sh(cd_sh, j * 6 + 3) * sh(f_sh, i * 6 + 3)
                    + sh(cd_sh, j * 6 + 4) * sh(f_sh, i * 6 + 4)
                    + sh(cd_sh, j * 6 + 5) * sh(f_sh, i * 6 + 5)
                )
            comptime if PACKED:
                if i == j:
                    mij += sh(arm_sh, i)
                M[env, e] = mij
            else:
                M[env, i * NV + j] = mij
                if i != j:
                    M[env, j * NV + i] = mij
    comptime if PACKED:
        if lane == 0:
            M[env, NV * NV - 1] = Scalar[DTYPE](0) / Scalar[DTYPE](0)


def mass_matrix_warp[
    DTYPE: DType, D: DimsLike, BATCH: Int, PACKED: Bool
](
    mut d: Data[DTYPE, D, BATCH],
    mut m: Model[DTYPE, D],
    mut scratch: DynamicsScratch[DTYPE, D, BATCH],
    ctx: DeviceContext[],
) raises:
    """`scratch.M` on the device, one warp a world: what
    `mass_matrix.compute_mass_matrix` computes, to rounding; with `PACKED` as
    a packed lower triangle with the armature (the module's docstring). Reads
    the poses, `d.subtree_com` and `scratch.cdof`. NVIDIA only."""
    comptime assert 1 <= D.NBODY <= 64 and 2 <= D.NV <= 64, (
        "mass_matrix_warp: at most 64 bodies (a body's ancestors are one"
        " 64-bit mask) and 2 to 64 dofs"
    )
    ctx.enqueue_function[
        _crba_warp_kernel[DTYPE, D.NV, D.NBODY, D.NJOINT, BATCH, PACKED]
    ](
        d.xquat.tt["gpu", BATCH, D.NBODY * 4](),
        d.xipos.tt["gpu", BATCH, D.NBODY * 3](),
        d.subtree_com.tt["gpu", BATCH, D.NBODY * 3](),
        m.bodies.tt["gpu", D.NBODY, MODEL_BODY_SIZE](),
        m.joints.tt["gpu", D.NJOINT, MODEL_JOINT_SIZE](),
        scratch.cdof.tt["gpu", BATCH, D.NV * 6](),
        scratch.M.tt["gpu", BATCH, D.NV * D.NV](),
        grid_dim=(BATCH,),
        block_dim=(WARP_SIZE,),
    )
