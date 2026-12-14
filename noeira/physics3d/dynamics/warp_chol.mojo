"""A dense Cholesky factor and its solves on one warp (NVIDIA).

The factor is the packed lower triangle in shared memory. The warp takes a
column in ONE sweep (lane `l` has row `k + l`, and a second row `k + 32 + l`
while the column is longer than a warp), and the columns, their dot products
and the steps of the two triangular solves are unrolled at compile time:
straight-line loads at fixed offsets, no loop counter. On one warp a world's
work is a serial chain of instructions, and a counter and an index computed
at run time are links of it (`solver/newton_warp.mojo` has the measurements:
the factor of a 35-dof robot 2.5 times faster than the same sweep in a loop,
the solves 3.3 times).

Two users:

- `newton_warp._newton_warp_fields_kernel`, for the Newton step's Hessian;
- `chol_solve_warp` here, `x = M^-1 b` for one right-hand side, which stands
  for `ldl.ldl_factor` + `ldl.ldl_solve` where nothing else reads the factor
  (`EulerIntegrator` on the one-warp Newton route: the smooth acceleration,
  and Euler's damped solve). Those two are a block of `nv` threads with a
  barrier a column, and one thread walking 600 dependent loads, all in global
  memory: 179 and 116 us a launch at 4,096 worlds of the G1 on an RTX 5090,
  twice a substep.

The factor is `L L'` with the pivot's RECIPROCAL on the diagonal (the solves
multiply). It is not `ldl`'s `L D L'`, and its sums are in another order: the
two agree to rounding.

At most 64 dofs: a lane has at most two rows of a column.
"""

from std.math import sqrt
from std.collections import Array
from std.sys.intrinsics import llvm_intrinsic
from max.gpu import thread_idx, block_idx, WARP_SIZE
from max.gpu.host import DeviceContext
from max.gpu.primitives import warp
from max.gpu.memory import AddressSpace
from layout import TileTensor, TensorLayout
from noeira.core.tiles import Tile, shared_tile
from noeira.nn.core.tensor import TensorImpl

# A pivot under this is clamped to it, and the factor reports it.
comptime WARP_CHOL_MINVAL: Float64 = 1e-15


@always_inline
def wsum[DTYPE: DType](x: Scalar[DTYPE]) -> Scalar[DTYPE]:
    """The sum of `x` over the warp, the same bits on every lane."""
    return warp.shuffle_idx(warp.sum(x), 0)


@always_inline
def wsync():
    """Every lane of the warp is here before any goes on (`__syncwarp`): the
    stores to shared memory made before it are visible after it. In a block
    of one warp this is all a `barrier()` would do, without the block
    barrier's cost."""
    llvm_intrinsic["llvm.nvvm.bar.warp.sync", NoneType](UInt32(0xFFFFFFFF))


@always_inline
def sh[
    DT: DType, L: TensorLayout
](
    t: TileTensor[DT, L, MutAnyOrigin, address_space=AddressSpace.SHARED],
    i: Int,
) -> Scalar[DT]:
    """Word `i` of a tile in shared memory."""
    return rebind[Scalar[DT]](t[i])


@always_inline
def tri_row_of(e: Int) -> Int:
    """The row of word `e` of a packed lower triangle (`e = i (i + 1) / 2 +
    j`, `j <= i`), without a branch. Exact for rows up to 64: at a row's
    first word the square root is of a perfect square, and its last word is
    `2 / (2 i + 3)` short of the next row, 0.015 at worst against the 0.001
    added."""
    return Int(
        (sqrt(Scalar[DType.float32](8 * e + 1)) - Scalar[DType.float32](1))
        * Scalar[DType.float32](0.5)
        + Scalar[DType.float32](1e-3)
    )


@always_inline
def warp_chol_factor[
    NV: Int, DT: DType, LL: TensorLayout
](
    L_sh: TileTensor[DT, LL, MutAnyOrigin, address_space=AddressSpace.SHARED],
    lane: Int,
) -> Bool:
    """Factor the packed lower triangle in `L_sh` in place. Left-looking:
    column `k` is rows `k .. NV-1` and the warp takes them in one sweep, lane
    `l` with row `k + l` (lane 0 the pivot), so every lane's dot product is
    `k` long. Rows owned by a fixed lane (`l`, `l + 32`) made a second sweep
    for the rows past 32, at the price of a first. Returns whether a pivot
    was clamped.

    `lane`: the lane index. A caller that factors inside a loop passes one
    the compiler cannot prove constant in the loop (`newton_warp`, THE
    REGISTER CAP), or every row index below is computed before the loop and
    kept in a register."""
    var fail = False
    comptime for k in range(NV):
        comptime rk = k * (k + 1) // 2
        var i0 = k + lane
        var ri0 = i0 * (i0 + 1) // 2
        var v0 = Scalar[DT](0)
        if i0 < NV:
            v0 = sh(L_sh, ri0 + k)
            comptime for j in range(k):
                v0 -= sh(L_sh, ri0 + j) * sh(L_sh, rk + j)
        var diag = warp.shuffle_idx(v0, 0)
        if diag < Scalar[DT](WARP_CHOL_MINVAL):
            fail = True
            diag = Scalar[DT](WARP_CHOL_MINVAL)
        var inv = Scalar[DT](1) / sqrt(diag)
        if i0 < NV:
            if lane == 0:
                L_sh[ri0 + k] = inv  # the solves multiply
            else:
                L_sh[ri0 + k] = v0 * inv
        comptime if k + WARP_SIZE < NV:
            var i1 = i0 + WARP_SIZE
            if i1 < NV:
                var ri1 = i1 * (i1 + 1) // 2
                var v1 = sh(L_sh, ri1 + k)
                comptime for j in range(k):
                    v1 -= sh(L_sh, ri1 + j) * sh(L_sh, rk + j)
                L_sh[ri1 + k] = v1 * inv
        wsync()
    return fail


@always_inline
def warp_chol_solve[
    NV: Int, NEGATE: Bool, DT: DType, LL: TensorLayout, LB: TensorLayout,
    LX: TensorLayout,
](
    L_sh: TileTensor[DT, LL, MutAnyOrigin, address_space=AddressSpace.SHARED],
    b_sh: TileTensor[DT, LB, MutAnyOrigin, address_space=AddressSpace.SHARED],
    x_sh: TileTensor[DT, LX, MutAnyOrigin, address_space=AddressSpace.SHARED],
    lane: Int,
    lane_idx: Int,
):
    """`x = (L L')^-1 b` (`-b` with `NEGATE`) from `warp_chol_factor`'s
    factor, into `x_sh`, visible to the warp on return.

    Lane `r` carries row `r` (the first 32 rows); each step one shuffle hands
    the pivot row's value to the warp. The rows past 32 (three on a 35-dof
    robot) are solved on every lane alike, from one warp sum each: carried
    as a second row of a lane they would add a row's work to each of the 70
    steps. A lane out of a step's range reads a valid word and keeps its
    value; a lane past the last row (a model of fewer than 32 dofs) computes
    row 0 again and stores nothing.

    `lane`: the lane; `lane_idx`: the same value, which the caller may make
    opaque to an enclosing loop (see `warp_chol_factor`)."""
    comptime NM = NV if NV < WARP_SIZE else WARP_SIZE
    comptime NT = NV - NM
    var row = lane_idx if lane_idx < NM else 0
    var tl = row * (row + 1) // 2
    var y = sh(b_sh, row)
    comptime if NEGATE:
        y = -y
    # forward: L y = b
    comptime for k in range(NM):
        var yk = warp.shuffle_idx(y, UInt32(k)) * sh(L_sh, k * (k + 1) // 2 + k)
        var lf = sh(L_sh, tl + (k if row > k else row))
        var y_upd = y - lf * yk
        y = yk if row == k else (y_upd if row > k else y)
    var yt = Array[Scalar[DT], NT if NT > 0 else 1](fill=Scalar[DT](0))
    comptime for t in range(NT):
        comptime rt = (NM + t) * (NM + t + 1) // 2
        var part = Scalar[DT](0)
        if lane < NM:
            part = sh(L_sh, rt + row) * y
        var acc_t = sh(b_sh, NM + t)
        comptime if NEGATE:
            acc_t = -acc_t
        acc_t -= wsum(part)
        comptime for u in range(t):
            acc_t -= sh(L_sh, rt + NM + u) * yt[u]
        yt[t] = acc_t * sh(L_sh, rt + NM + t)
    # backward: L' x = y, the tail rows first
    comptime for tt in range(NT):
        comptime t = NT - 1 - tt
        var x_t = yt[t]
        comptime for u in range(t + 1, NT):
            x_t -= sh(L_sh, (NM + u) * (NM + u + 1) // 2 + NM + t) * yt[u]
        yt[t] = x_t * sh(L_sh, (NM + t) * (NM + t + 1) // 2 + NM + t)
    comptime for t in range(NT):
        y -= sh(L_sh, (NM + t) * (NM + t + 1) // 2 + row) * yt[t]
    comptime for kk in range(NM):
        comptime k = NM - 1 - kk
        var xk = warp.shuffle_idx(y, UInt32(k)) * sh(L_sh, k * (k + 1) // 2 + k)
        var lb = sh(L_sh, k * (k + 1) // 2 + (row if row < k else k))
        var x_upd = y - lb * xk
        y = xk if row == k else (x_upd if row < k else y)
    if lane < NM:
        x_sh[lane] = y
    comptime if NT > 0:
        if lane == 0:
            comptime for t in range(NT):
                x_sh[NM + t] = yt[t]
    wsync()


def _chol_solve_warp_kernel[
    DTYPE: DType, NV: Int, BATCH: Int
](
    M: Tile[DTYPE, BATCH, NV * NV],
    b: Tile[DTYPE, BATCH, NV],
    x: Tile[DTYPE, BATCH, NV],
):
    """`x = M^-1 b`, one warp a world. `M` is read (its lower triangle) and
    left as it is; `x` may be `b`."""
    comptime NTRI = NV * (NV + 1) // 2
    comptime ROUNDS = (NTRI + WARP_SIZE - 1) // WARP_SIZE
    var env = Int(block_idx.x)
    var lane = Int(thread_idx.x)
    if env >= BATCH:
        return
    var L_sh = shared_tile[DTYPE, NTRI]()
    var b_sh = shared_tile[DTYPE, NV]()
    var x_sh = shared_tile[DTYPE, NV]()
    # The triangle, 32 words a round: unrolled, so the loads of a lane are
    # issued one after the other without waiting on a counter.
    comptime for r in range(ROUNDS):
        var e = lane + r * WARP_SIZE
        comptime if (r + 1) * WARP_SIZE <= NTRI:
            var i = tri_row_of(e)
            L_sh[e] = rebind[Scalar[DTYPE]](
                M[env, i * NV + (e - i * (i + 1) // 2)]
            )
        else:
            if e < NTRI:
                var i = tri_row_of(e)
                L_sh[e] = rebind[Scalar[DTYPE]](
                    M[env, i * NV + (e - i * (i + 1) // 2)]
                )
    for d in range(lane, NV, WARP_SIZE):
        b_sh[d] = rebind[Scalar[DTYPE]](b[env, d])
    wsync()
    # A clamped pivot is not reported: `M` is positive definite by
    # construction (CRBA plus armature), as `ldl_factor` assumes too.
    _ = warp_chol_factor[NV](L_sh, lane)
    warp_chol_solve[NV, False](L_sh, b_sh, x_sh, lane, lane)
    for d in range(lane, NV, WARP_SIZE):
        x[env, d] = sh(x_sh, d)


def chol_solve_warp[
    DTYPE: DType, NV: Int, BATCH: Int
](
    mut M: TensorImpl[DTYPE],
    mut b: TensorImpl[DTYPE],
    mut x: TensorImpl[DTYPE],
    ctx: DeviceContext,
) raises:
    """`x = M^-1 b` on the device for `BATCH` worlds (`M`: `[BATCH, NV*NV]`,
    symmetric positive definite, its lower triangle read). NVIDIA only."""
    comptime assert NV >= 1 and NV <= 2 * WARP_SIZE, (
        "chol_solve_warp: 1 to 64 dofs (a lane has at most two rows of a"
        " column)"
    )
    ctx.enqueue_function[_chol_solve_warp_kernel[DTYPE, NV, BATCH]](
        M.tt["gpu", BATCH, NV * NV](),
        b.tt["gpu", BATCH, NV](),
        x.tt["gpu", BATCH, NV](),
        grid_dim=(BATCH,),
        block_dim=(WARP_SIZE,),
    )
