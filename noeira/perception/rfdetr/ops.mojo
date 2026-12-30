# +--------------------------------------------------------------------------+ #
# | RF-DETR — the kernels its port needs beyond SAM 3's (`sam3.ops`)
# +--------------------------------------------------------------------------+ #
"""Token-major throughout (`[row, channel]`, a feature map's row = y W + x), as
`noeira.perception.sam3`: a 1x1 conv is a linear, a 3x3 conv nine GEMMs on
shifted copies (`conv3x3_tm`), a depthwise 3x3 its own kernel. The shared
pieces — the safetensors weights, linear, LayerNorm, GELU, `mha` — are
`sam3.ops`'.
"""

from std.math import exp, floor, sin, cos
from std.memory import stack_allocation
from max.gpu import thread_idx, block_idx, global_idx
from max.gpu.sync import barrier
from max.gpu.memory import AddressSpace
from max.gpu.host import DeviceContext, DeviceBuffer

from noeira.nn.constants import DT
from noeira.perception.sam3.ops import TPB, Ptr, blocks, gemm_tb, add_kernel, _d, _act
from noeira.perception.sam3.neck import shift_kernel, tap_weights_kernel, CONV_CUDNN
from noeira.nn.core.cudnn_conv import cudnn_conv_forward


comptime IPtr = Pointer[Scalar[DType.int32], MutAnyOrigin]
comptime U8Ptr = Pointer[Scalar[DType.uint8], MutAnyOrigin]

# The Seg-Small geometry (384 input, patch 12, 2 x 2 windows).
comptime IMG: Int = 384
comptime PATCH: Int = 12
comptime GRID: Int = IMG // PATCH
"""32."""
comptime NTOK: Int = GRID * GRID
comptime NWIN: Int = 2
comptime WIN: Int = GRID // NWIN
"""16: a window is 16 x 16 tokens."""
comptime WTOK: Int = WIN * WIN + 1
"""257: a window's tokens and its CLS copy."""
comptime BB_DIM: Int = 384


@always_inline
def _src_index(i: Int, src: Int, dst: Int) -> Tuple[Int, Int, Scalar[DT]]:
    """torch's bilinear source taps for output `i` (`align_corners=False`, no
    explicit scale): `max((i + 0.5) src / dst - 0.5, 0)`, its floor, the next
    (clamped), the weight of the next — `vision.resize_pad._Axis`'s."""
    var scale = Scalar[DT](src) / Scalar[DT](dst)
    var real = scale * (Scalar[DT](i) + Scalar[DT](0.5)) - Scalar[DT](0.5)
    if real < Scalar[DT](0):
        real = Scalar[DT](0)
    var lo = Int(real)
    return (lo, min(lo + 1, src - 1), real - Scalar[DT](lo))


def preprocess_kernel(rgb: U8Ptr, dst: Ptr, h_n: Int64, w_n: Int64):
    """The picture (uint8 HWC RGB, h x w) -> the network's [3, 384, 384]: / 255,
    torch's separable bilinear (each source row interpolated along x, then the
    two rows along y — `torch_bilinear_chw`'s order), `(v - mean) / std`.
    Grid `(ceil(384 / TPB), 384, 3)`."""
    var x = Int(block_idx.x) * TPB + Int(thread_idx.x)
    var y = Int(block_idx.y)
    var c = Int(block_idx.z)
    if x >= IMG:
        return
    var H = Int(h_n)
    var W = Int(w_n)
    var ax = _src_index(x, W, IMG)
    var ay = _src_index(y, H, IMG)
    var x0 = ax[0]
    var x1 = ax[1]
    var wx = ax[2]
    var y0 = ay[0]
    var y1 = ay[1]
    var wy = ay[2]
    var k = Scalar[DT](255.0)
    var a = Scalar[DT](Int(rgb[unsafe_offset=(y0 * W + x0) * 3 + c])) / k
    var b = Scalar[DT](Int(rgb[unsafe_offset=(y0 * W + x1) * 3 + c])) / k
    var t0 = a * (Scalar[DT](1) - wx) + b * wx
    a = Scalar[DT](Int(rgb[unsafe_offset=(y1 * W + x0) * 3 + c])) / k
    b = Scalar[DT](Int(rgb[unsafe_offset=(y1 * W + x1) * 3 + c])) / k
    var t1 = a * (Scalar[DT](1) - wx) + b * wx
    var v = t0 * (Scalar[DT](1) - wy) + t1 * wy
    var mean = Scalar[DT](0.485) if c == 0 else (Scalar[DT](0.456) if c == 1 else Scalar[DT](0.406))
    var std = Scalar[DT](0.229) if c == 0 else (Scalar[DT](0.224) if c == 1 else Scalar[DT](0.225))
    dst[unsafe_offset=(c * IMG + y) * IMG + x] = (v - mean) / std


def mask_post_kernel(masks: Ptr, qidx: IPtr, dst: U8Ptr, side_n: Int64, h_n: Int64, w_n: Int64):
    """Kept query `k`'s [side x side] mask logits resized to the picture (torch's
    separable bilinear, as `torch_bilinear_chw`) and cut at 0 -> `dst[k, y, x]`
    in {0, 1}. Grid `(ceil(W / TPB), H, K)`."""
    var x = Int(block_idx.x) * TPB + Int(thread_idx.x)
    var y = Int(block_idx.y)
    var k = Int(block_idx.z)
    var W = Int(w_n)
    var H = Int(h_n)
    if x >= W:
        return
    var S = Int(side_n)
    var base = Int(qidx[unsafe_offset=k]) * S * S
    var ax = _src_index(x, S, W)
    var ay = _src_index(y, S, H)
    var wx = ax[2]
    var wy = ay[2]
    var t0 = masks[unsafe_offset=base + ay[0] * S + ax[0]] * (Scalar[DT](1) - wx) + masks[unsafe_offset=base + ay[0] * S + ax[1]] * wx
    var t1 = masks[unsafe_offset=base + ay[1] * S + ax[0]] * (Scalar[DT](1) - wx) + masks[unsafe_offset=base + ay[1] * S + ax[1]] * wx
    var v = t0 * (Scalar[DT](1) - wy) + t1 * wy
    dst[unsafe_offset=(k * H + y) * W + x] = UInt8(1) if v > Scalar[DT](0) else UInt8(0)


def patchify_kernel(px: Ptr, dst: Ptr):
    """`dst[n, c 144 + ky 12 + kx] = px[c, 12 r + ky, 12 col + kx]`, n = r 32 + col
    (the patch conv's weight order). Grid `(ceil(432 / TPB), NTOK)`."""
    var e = Int(block_idx.x) * TPB + Int(thread_idx.x)
    var n = Int(block_idx.y)
    if e >= 3 * PATCH * PATCH:
        return
    var c = e // (PATCH * PATCH)
    var rem = e - c * PATCH * PATCH
    var ky = rem // PATCH
    var kx = rem - ky * PATCH
    var r = n // GRID
    var col = n - r * GRID
    dst[unsafe_offset=n * 3 * PATCH * PATCH + e] = px[unsafe_offset=(c * IMG + r * PATCH + ky) * IMG + col * PATCH + kx]


@always_inline
def _win_raster(m: Int) -> Int:
    """Window-order token `m` (window w = m // 256 row-major in the 2 x 2, then
    its 16 x 16 tokens row-major) -> its raster index."""
    var w = m // (WIN * WIN)
    var i = m - w * WIN * WIN
    var wr = w // NWIN
    var wc = w - wr * NWIN
    return (wr * WIN + i // WIN) * GRID + wc * WIN + (i % WIN)


def window_embed_kernel(tok: Ptr, cls: Ptr, pos: Ptr, dst: Ptr):
    """`dst [4 x 257, D]`: per window its CLS (+ pos[0]) then its 256 tokens
    (+ their pos[1 + raster]). Grid `(ceil(D / TPB), 4 x 257)`."""
    var d = Int(block_idx.x) * TPB + Int(thread_idx.x)
    var row = Int(block_idx.y)
    if d >= BB_DIM:
        return
    var w = row // WTOK
    var j = row - w * WTOK
    if j == 0:
        dst[unsafe_offset=row * BB_DIM + d] = cls[unsafe_offset=d] + pos[unsafe_offset=d]
        return
    var n = _win_raster(w * WIN * WIN + j - 1)
    dst[unsafe_offset=row * BB_DIM + d] = tok[unsafe_offset=n * BB_DIM + d] + pos[unsafe_offset=(1 + n) * BB_DIM + d]


def unwindow_kernel(src: Ptr, dst: Ptr, dst_cols: Int64, col_off: Int64):
    """`dst[n, col_off + d] = src[window row of raster token n, d]` (CLS rows
    dropped): a tap back in raster order, into its slice of the projector's
    concatenation. Grid `(ceil(D / TPB), NTOK)`."""
    var d = Int(block_idx.x) * TPB + Int(thread_idx.x)
    var m = Int(block_idx.y)
    if d >= BB_DIM:
        return
    var w = m // (WIN * WIN)
    var n = _win_raster(m)
    dst[unsafe_offset=n * Int(dst_cols) + Int(col_off) + d] = src[unsafe_offset=(m + w + 1) * BB_DIM + d]


def scale_add_kernel(x: Ptr, a: Ptr, lam: Ptr, cols_n: Int64):
    """`x[r, c] += lam[c] a[r, c]` (DINOv2's layer scale). Grid `(rows, ceil(cols / TPB))`."""
    var c = Int(block_idx.y) * TPB + Int(thread_idx.x)
    var cols = Int(cols_n)
    if c < cols:
        var i = Int(block_idx.x) * cols + c
        x[unsafe_offset=i] = x[unsafe_offset=i] + lam[unsafe_offset=c] * a[unsafe_offset=i]


def bias_scale_add_kernel(x: Ptr, y: Ptr, b: Ptr, lam: Ptr, cols_n: Int64):
    """`x[r, c] += lam[c] (y[r, c] + b[c])` — a bias-free linear's bias folded
    into the layer-scale residual (the same floats as the bias pass, then
    `scale_add_kernel`). Grid `(rows, ceil(cols / TPB))`."""
    var c = Int(block_idx.y) * TPB + Int(thread_idx.x)
    var cols = Int(cols_n)
    if c < cols:
        var i = Int(block_idx.x) * cols + c
        x[unsafe_offset=i] = x[unsafe_offset=i] + lam[unsafe_offset=c] * (y[unsafe_offset=i] + b[unsafe_offset=c])


def silu_kernel(x: Ptr, n_n: Int64):
    var i = Int(global_idx.x)
    if i < Int(n_n):
        var v = x[unsafe_offset=i]
        x[unsafe_offset=i] = v / (Scalar[DT](1) + exp(-v))


def copy_cols_kernel(src: Ptr, src_cols: Int64, src_off: Int64, dst: Ptr, dst_cols: Int64, dst_off: Int64, width: Int64):
    """`dst[r, dst_off + c] = src[r, src_off + c]`, c < width. Grid `(rows, ceil(width / TPB))`."""
    var c = Int(block_idx.y) * TPB + Int(thread_idx.x)
    if c < Int(width):
        var r = Int(block_idx.x)
        dst[unsafe_offset=r * Int(dst_cols) + Int(dst_off) + c] = src[unsafe_offset=r * Int(src_cols) + Int(src_off) + c]


def gather_rows_kernel(src: Ptr, idx: IPtr, dst: Ptr, cols_n: Int64):
    """`dst[i, :] = src[idx[i], :]`. Grid `(n, ceil(cols / TPB))`."""
    var c = Int(block_idx.y) * TPB + Int(thread_idx.x)
    var cols = Int(cols_n)
    if c < cols:
        var i = Int(block_idx.x)
        dst[unsafe_offset=i * cols + c] = src[unsafe_offset=Int(idx[unsafe_offset=i]) * cols + c]


def row_max_kernel(x: Ptr, dst: Ptr, rows_n: Int64, cols_n: Int64):
    """`dst[r] = max_c x[r, c]` (the two-stage's best class logit a token; the
    host loop's order: start at column 0). Grid `ceil(rows / TPB)`."""
    var r = Int(global_idx.x)
    if r < Int(rows_n):
        var cols = Int(cols_n)
        var m = x[unsafe_offset=r * cols]
        for c in range(1, cols):
            m = max(m, x[unsafe_offset=r * cols + c])
        dst[unsafe_offset=r] = m


comptime TOPK_N: Int = 1024
"""The two-stage's tokens (32 x 32): one block sorts them all."""


def topk_kernel(v: Ptr, idx: IPtr, k_n: Int64):
    """The `k` largest of `v[0 : 1024]`, descending, ties to the LOWER index —
    `rfdetr`'s `torch.topk` on the max logits (sorted) — by one block's bitonic sort of
    (value, index) in shared memory. One block of 1024 threads."""
    var t = Int(thread_idx.x)
    var sv = stack_allocation[TOPK_N, Scalar[DT], address_space=AddressSpace.shared]()
    var si = stack_allocation[TOPK_N, Scalar[DType.int32], address_space=AddressSpace.shared]()
    sv[unsafe_offset=t] = v[unsafe_offset=t]
    si[unsafe_offset=t] = Int32(t)
    barrier()
    var k = 2
    while k <= TOPK_N:
        var j = k // 2
        while j > 0:
            var l = t ^ j
            if l > t:
                var vt = sv[unsafe_offset=t]
                var vl = sv[unsafe_offset=l]
                var it = si[unsafe_offset=t]
                var il = si[unsafe_offset=l]
                # "first" = larger value, or the same value and the lower index
                var l_first = vl > vt or (vl == vt and il < it)
                var t_first = vt > vl or (vt == vl and it < il)
                if ((t & k) == 0 and l_first) or ((t & k) != 0 and t_first):
                    sv[unsafe_offset=t] = vl
                    sv[unsafe_offset=l] = vt
                    si[unsafe_offset=t] = il
                    si[unsafe_offset=l] = it
            barrier()
            j //= 2
        k *= 2
    if t < Int(k_n):
        idx[unsafe_offset=t] = si[unsafe_offset=t]


def propose_kernel(d: Ptr, idx: IPtr, refpoint: Ptr, dst: Ptr, grid_n: Int64):
    """The decoder's reference boxes [k, 4] (cxcywh): the two-stage deltas `d` on
    the fixed anchor of token `idx[i]` ((x + 0.5) / G, (y + 0.5) / G, 0.05,
    0.05), then the learned `refpoint[i]` composed onto that (both bbox_reparam:
    `xy = d_xy wh + xy`, `wh = exp(d_wh) wh`) — the host code's operations.
    Grid `ceil(k / TPB)`."""
    var i = Int(global_idx.x)
    if i >= 100:
        return
    var G = Int(grid_n)
    var n = Int(idx[unsafe_offset=i])
    var ax = (Scalar[DT](n % G) + Scalar[DT](0.5)) / Scalar[DT](G)
    var ay = (Scalar[DT](n // G) + Scalar[DT](0.5)) / Scalar[DT](G)
    var aw = Scalar[DT](0.05)
    var ah = Scalar[DT](0.05)
    var tx = d[unsafe_offset=i * 4] * aw + ax
    var ty = d[unsafe_offset=i * 4 + 1] * ah + ay
    var tw = exp(d[unsafe_offset=i * 4 + 2]) * aw
    var th = exp(d[unsafe_offset=i * 4 + 3]) * ah
    dst[unsafe_offset=i * 4] = refpoint[unsafe_offset=i * 4] * tw + tx
    dst[unsafe_offset=i * 4 + 1] = refpoint[unsafe_offset=i * 4 + 1] * th + ty
    dst[unsafe_offset=i * 4 + 2] = exp(refpoint[unsafe_offset=i * 4 + 2]) * tw
    dst[unsafe_offset=i * 4 + 3] = exp(refpoint[unsafe_offset=i * 4 + 3]) * th


def sine_kernel(rb: Ptr, dim_t: Ptr, dst: Ptr):
    """`gen_sineembed_for_position` [k, 512] on the device: per box its y, x, w,
    h encodings, `a = (c 2 pi) / dim_t[i]`, sin at even i, cos at odd (`gen_sineembed_for_position`'s
    operations: the scale first, then the division). Grid `(4, k)`, 128 threads."""
    var i = Int(thread_idx.x)
    var s = Int(block_idx.x)
    var q = Int(block_idx.y)
    var src = 1 if s == 0 else (0 if s == 1 else s)
    var c = rb[unsafe_offset=q * 4 + src] * Scalar[DT](6.283185307179586)
    var a = c / dim_t[unsafe_offset=i]
    dst[unsafe_offset=(q * 4 + s) * 128 + i] = sin(a) if i % 2 == 0 else cos(a)


def boxes_kernel(d: Ptr, rb: Ptr, dst: Ptr):
    """The final boxes [k, 4]: the head's deltas on the reference boxes
    (bbox_reparam). Grid `ceil(k / TPB)`."""
    var i = Int(global_idx.x)
    if i >= 100:
        return
    dst[unsafe_offset=i * 4] = d[unsafe_offset=i * 4] * rb[unsafe_offset=i * 4 + 2] + rb[unsafe_offset=i * 4]
    dst[unsafe_offset=i * 4 + 1] = d[unsafe_offset=i * 4 + 1] * rb[unsafe_offset=i * 4 + 3] + rb[unsafe_offset=i * 4 + 1]
    dst[unsafe_offset=i * 4 + 2] = exp(d[unsafe_offset=i * 4 + 2]) * rb[unsafe_offset=i * 4 + 2]
    dst[unsafe_offset=i * 4 + 3] = exp(d[unsafe_offset=i * 4 + 3]) * rb[unsafe_offset=i * 4 + 3]


def add_scalar_kernel(x: Ptr, b: Ptr, n_n: Int64):
    var i = Int(global_idx.x)
    if i < Int(n_n):
        x[unsafe_offset=i] = x[unsafe_offset=i] + b[unsafe_offset=0]


def msda_kernel(value: Ptr, offs: Ptr, attw: Ptr, rb: Ptr, dst: Ptr, w_n: Int64, h_n: Int64, swap_xy: Int64):
    """Multi-scale deformable attention, one level, 16 heads x 16, 2 points:
    `out[q, 16 h + d] = sum_p softmax_p(attw[q, 2 h + p]) bilinear(value[:, 16 h + d],
    ref_xy + off[q, h, p] / 2 * ref_wh * 0.5)` — `MSDeformAttn` with
    `grid_sample(bilinear, zeros, align_corners=False)`: pixel `loc W - 0.5`, a
    neighbour outside the map counts 0. Grid `(queries, 16)`, 16 threads.
    `swap_xy` (falsification only): the offsets' x and y swapped."""
    comptime HEADS = 16
    comptime HDIM = 16
    comptime CH = HEADS * HDIM
    var q = Int(block_idx.x)
    var h = Int(block_idx.y)
    var d = Int(thread_idx.x)
    var W = Int(w_n)
    var H = Int(h_n)
    var rx = rb[unsafe_offset=q * 4]
    var ry = rb[unsafe_offset=q * 4 + 1]
    var rw = rb[unsafe_offset=q * 4 + 2]
    var rh = rb[unsafe_offset=q * 4 + 3]
    var a0 = attw[unsafe_offset=q * 2 * HEADS + h * 2]
    var a1 = attw[unsafe_offset=q * 2 * HEADS + h * 2 + 1]
    var mx = max(a0, a1)
    var e0 = exp(a0 - mx)
    var e1 = exp(a1 - mx)
    var s = e0 + e1
    var acc = Scalar[DT](0)
    for p in range(2):
        var ox = offs[unsafe_offset=q * 4 * HEADS + (h * 2 + p) * 2]
        var oy = offs[unsafe_offset=q * 4 * HEADS + (h * 2 + p) * 2 + 1]
        if swap_xy != 0:
            var t = ox
            ox = oy
            oy = t
        var lx = rx + ox / Scalar[DT](2) * rw * Scalar[DT](0.5)
        var ly = ry + oy / Scalar[DT](2) * rh * Scalar[DT](0.5)
        var px = lx * Scalar[DT](W) - Scalar[DT](0.5)
        var py = ly * Scalar[DT](H) - Scalar[DT](0.5)
        var fx0 = floor(px)
        var fy0 = floor(py)
        var x0 = Int(fx0)
        var y0 = Int(fy0)
        var tx = px - fx0
        var ty = py - fy0
        var v = Scalar[DT](0)
        for dy in range(2):
            var yy = y0 + dy
            var wy = ty if dy == 1 else Scalar[DT](1) - ty
            for dx in range(2):
                var xx = x0 + dx
                var wx = tx if dx == 1 else Scalar[DT](1) - tx
                if xx >= 0 and xx < W and yy >= 0 and yy < H:
                    v += wx * wy * value[unsafe_offset=(yy * W + xx) * CH + h * HDIM + d]
        var wp = (e0 if p == 0 else e1) / s
        acc += v * wp
    dst[unsafe_offset=q * CH + h * HDIM + d] = acc


def dwconv3x3_kernel(x: Ptr, w: Ptr, b: Ptr, dst: Ptr, h_n: Int64, w_n: Int64, c_n: Int64):
    """Depthwise 3x3, padding 1, token-major: `dst[n, c] = b[c] + sum w[c, ky, kx]
    x[(y + ky - 1, x + kx - 1), c]` (zeros outside). Grid `(H W, ceil(C / TPB))`."""
    var c = Int(block_idx.y) * TPB + Int(thread_idx.x)
    var n = Int(block_idx.x)
    var C = Int(c_n)
    if c >= C:
        return
    var W = Int(w_n)
    var H = Int(h_n)
    var y = _d(n, W)
    var xx = n - y * W
    var s = b[unsafe_offset=c]
    for ky in range(3):
        var yy = y + ky - 1
        if yy < 0 or yy >= H:
            continue
        for kx in range(3):
            var x2 = xx + kx - 1
            if x2 < 0 or x2 >= W:
                continue
            s += w[unsafe_offset=c * 9 + ky * 3 + kx] * x[unsafe_offset=(yy * W + x2) * C + c]
    dst[unsafe_offset=n * C + c] = s


comptime V4_TPB: Int = 64
"""Threads a block for the 4-channels-a-thread kernels (256 channels = 64 x 4)."""


def dw_taps_kernel(w: Ptr, dst: Ptr, c_n: Int64):
    """`dst[t, c] = w[c, 0, ky, kx]`, t = 3 ky + kx (tap-major: a tap's channels
    contiguous). Grid `(ceil(C / TPB), 9)`."""
    var c = Int(block_idx.x) * TPB + Int(thread_idx.x)
    var t = Int(block_idx.y)
    if c < Int(c_n):
        dst[unsafe_offset=t * Int(c_n) + c] = w[unsafe_offset=c * 9 + t]


def dwconv3x3_v4_kernel(x: Ptr, wt: Ptr, b: Ptr, dst: Ptr, h_n: Int64, w_n: Int64, c_n: Int64):
    """`dwconv3x3_kernel` four channels a thread (16-byte loads; `wt` tap-major
    [9, C], `dw_taps_kernel`), the same per-channel sum order. Grid `(H W,
    ceil(C / 4 V4_TPB))`, V4_TPB threads."""
    var c = (Int(block_idx.y) * V4_TPB + Int(thread_idx.x)) * 4
    var n = Int(block_idx.x)
    var C = Int(c_n)
    if c >= C:
        return
    var W = Int(w_n)
    var H = Int(h_n)
    var y = _d(n, W)
    var xx = n - y * W
    var s = b.unsafe_load[width=4, alignment=16](c)
    for ky in range(3):
        var yy = y + ky - 1
        if yy < 0 or yy >= H:
            continue
        for kx in range(3):
            var x2 = xx + kx - 1
            if x2 < 0 or x2 >= W:
                continue
            s += wt.unsafe_load[width=4, alignment=16]((ky * 3 + kx) * C + c) * x.unsafe_load[width=4, alignment=16]((yy * W + x2) * C + c)
    dst.unsafe_store[alignment=16](n * C + c, s)


def bias_gelu_add_kernel(x: Ptr, y: Ptr, b: Ptr, cols_n: Int64):
    """`x[r, c] += gelu(y[r, c] + b[c])` (exact GELU), four columns a thread: a
    bias-free linear's bias, its GELU and the residual add in one pass (the
    same floats as bias, GELU, add). Grid `(rows, ceil(cols / 4 V4_TPB))`."""
    var c = (Int(block_idx.y) * V4_TPB + Int(thread_idx.x)) * 4
    var cols = Int(cols_n)
    if c < cols:
        var i = Int(block_idx.x) * cols + c
        var v = y.unsafe_load[width=4, alignment=16](i) + b.unsafe_load[width=4, alignment=16](c)
        x.unsafe_store[alignment=16](i, x.unsafe_load[width=4, alignment=16](i) + _act[1, 4](v))


def upsample_bilinear_v4_kernel(src: Ptr, dst: Ptr, hi_n: Int64, wi_n: Int64, ho_n: Int64, wo_n: Int64, c_n: Int64):
    """`upsample_bilinear_kernel` four channels a thread (16-byte loads), the
    same per-element arithmetic. Grid `(Ho Wo, ceil(C / 4 V4_TPB))`, V4_TPB threads."""
    var c = (Int(block_idx.y) * V4_TPB + Int(thread_idx.x)) * 4
    var n = Int(block_idx.x)
    var C = Int(c_n)
    if c >= C:
        return
    var Hi = Int(hi_n)
    var Wi = Int(wi_n)
    var Wo = Int(wo_n)
    var oy = _d(n, Wo)
    var ox = n - oy * Wo
    var sy = max((Scalar[DT](oy) + Scalar[DT](0.5)) * (Scalar[DT](Hi) / Scalar[DT](Int(ho_n))) - Scalar[DT](0.5), Scalar[DT](0))
    var sx = max((Scalar[DT](ox) + Scalar[DT](0.5)) * (Scalar[DT](Wi) / Scalar[DT](Wo)) - Scalar[DT](0.5), Scalar[DT](0))
    var y0 = Int(sy)
    var x0 = Int(sx)
    var y1 = min(y0 + 1, Hi - 1)
    var x1 = min(x0 + 1, Wi - 1)
    var ly = SIMD[DT, 4](sy - Scalar[DT](y0))
    var lx = SIMD[DT, 4](sx - Scalar[DT](x0))
    var one = SIMD[DT, 4](1)
    var top = src.unsafe_load[width=4, alignment=16]((y0 * Wi + x0) * C + c) * (one - lx) + src.unsafe_load[width=4, alignment=16]((y0 * Wi + x1) * C + c) * lx
    var bot = src.unsafe_load[width=4, alignment=16]((y1 * Wi + x0) * C + c) * (one - lx) + src.unsafe_load[width=4, alignment=16]((y1 * Wi + x1) * C + c) * lx
    dst.unsafe_store[alignment=16](n * C + c, top * (one - ly) + bot * ly)


def bias_act_v4_kernel[ACT: Int](x: Ptr, b: Ptr, cols_n: Int64):
    """`x[r, c] = act(x[r, c] + b[c])` in place, four columns a thread (`sam3.ops.
    bias_act_kernel`'s arithmetic). Grid `(rows, ceil(cols / 4 V4_TPB))`, V4_TPB threads."""
    var c = (Int(block_idx.y) * V4_TPB + Int(thread_idx.x)) * 4
    var cols = Int(cols_n)
    if c < cols:
        var i = Int(block_idx.x) * cols + c
        x.unsafe_store[alignment=16](i, _act[ACT, 4](x.unsafe_load[width=4, alignment=16](i) + b.unsafe_load[width=4, alignment=16](c)))


def upsample_bilinear_kernel(src: Ptr, dst: Ptr, hi_n: Int64, wi_n: Int64, ho_n: Int64, wo_n: Int64, c_n: Int64):
    """`F.interpolate(bilinear, align_corners=False)` token-major: source pixel
    `max((o + 0.5) in / out - 0.5, 0)`, its floor and the next (clamped).
    Grid `(Ho Wo, ceil(C / TPB))`."""
    var c = Int(block_idx.y) * TPB + Int(thread_idx.x)
    var n = Int(block_idx.x)
    var C = Int(c_n)
    if c >= C:
        return
    var Hi = Int(hi_n)
    var Wi = Int(wi_n)
    var Wo = Int(wo_n)
    var oy = _d(n, Wo)
    var ox = n - oy * Wo
    var sy = max((Scalar[DT](oy) + Scalar[DT](0.5)) * (Scalar[DT](Hi) / Scalar[DT](Int(ho_n))) - Scalar[DT](0.5), Scalar[DT](0))
    var sx = max((Scalar[DT](ox) + Scalar[DT](0.5)) * (Scalar[DT](Wi) / Scalar[DT](Wo)) - Scalar[DT](0.5), Scalar[DT](0))
    var y0 = Int(sy)
    var x0 = Int(sx)
    var y1 = min(y0 + 1, Hi - 1)
    var x1 = min(x0 + 1, Wi - 1)
    var ly = sy - Scalar[DT](y0)
    var lx = sx - Scalar[DT](x0)
    var top = src[unsafe_offset=(y0 * Wi + x0) * C + c] * (Scalar[DT](1) - lx) + src[unsafe_offset=(y0 * Wi + x1) * C + c] * lx
    var bot = src[unsafe_offset=(y1 * Wi + x0) * C + c] * (Scalar[DT](1) - lx) + src[unsafe_offset=(y1 * Wi + x1) * C + c] * lx
    dst[unsafe_offset=n * C + c] = top * (Scalar[DT](1) - ly) + bot * ly


def conv_taps(ctx: DeviceContext[], w: DeviceBuffer[DT], cout: Int, cin: Int) raises -> DeviceBuffer[DT]:
    """A [cout, cin, 3, 3] conv weight as [9, cout, cin], one GEMM operand per tap —
    or, with CONV_CUDNN (TF32 / bf16 builds on NVIDIA), cuDNN's NHWC filter
    [cout, 3, 3, cin]."""
    var t = ctx.enqueue_create_buffer[DT](9 * cout * cin)
    ctx.enqueue_function[tap_weights_kernel](
        w, t, Int64(cout), Int64(cin), Int64(1 if CONV_CUDNN else 0), grid_dim=(blocks(cin), cout, 9), block_dim=TPB,
    )
    return t^


def conv3x3_tm(
    ctx: DeviceContext[], x: DeviceBuffer[DT], h: Int, w: Int, cin: Int, cout: Int, taps: DeviceBuffer[DT],
) raises -> DeviceBuffer[DT]:
    """A 3x3 conv, padding 1, no bias, on token-major `x [h w, cin]`: per tap a
    shifted copy through one GEMM, summed — or, with CONV_CUDNN, one cuDNN
    implicit-GEMM call (the C2f's 128 -> 128 at 32 x 32: 9 shifts, 9 GEMMs and 8
    adds a conv before)."""
    var n = h * w
    comptime if CONV_CUDNN:
        if h != GRID or w != GRID or cin != 128 or cout != 128:
            raise Error("rfdetr conv3x3_tm: the cuDNN plan is built for 128 -> 128 at 32 x 32")
        var y = ctx.enqueue_create_buffer[DT](n * cout)
        cudnn_conv_forward[1, 128, 128, 3, 1, 1, GRID, GRID, True, True](ctx, y, x, taps)
        return y^
    var out = ctx.enqueue_create_buffer[DT](n * cout)
    var xs = ctx.enqueue_create_buffer[DT](n * cin)
    var part = ctx.enqueue_create_buffer[DT](n * cout)
    for t in range(9):
        ctx.enqueue_function[shift_kernel](
            x, xs, Int64(h), Int64(w), Int64(cin), Int64(t // 3 - 1), Int64(t % 3 - 1),
            grid_dim=(n, blocks(cin)), block_dim=TPB,
        )
        if t == 0:
            gemm_tb(ctx, out, xs, taps.create_sub_buffer[DT](0, cout * cin), n, cout, cin)
        else:
            gemm_tb(ctx, part, xs, taps.create_sub_buffer[DT](t * cout * cin, cout * cin), n, cout, cin)
            ctx.enqueue_function[add_kernel](out, part, Int64(n * cout), grid_dim=blocks(n * cout), block_dim=TPB)
    return out^
