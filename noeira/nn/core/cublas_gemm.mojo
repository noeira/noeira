"""`cublas_gemm` — row-major fp32 GEMMs through cuBLAS, for `Linear`'s
backward on NVIDIA.

    dw[K, N] += x[B, K]ᵀ @ go[B, N]     cublas_gemm[TA=True,  TB=False], β = 1
    gx[B, K]  = go[B, N] @ w[K, N]ᵀ     cublas_gemm[TA=False, TB=True],  β = 0

MAX's GPU matmul rejects `transpose_a` (linalg/matmul: "transpose_a not yet
supported"), so the weight gradient used to transpose the forward input into
`cacheT` (a full pass over [B, K]), GEMM into a `dW_tmp`, then add that into
the master gradient. cuBLAS takes the transpose and β = 1 natively: one call,
no transposed copy, no temporary, no accumulate kernel. And it takes ANY
shape without allocating, so neither GEMM needs the padded operands that
MAX's dispatch demands (`n % 128 == 0` or a per-call 32 MB vendor fallback).

MAX ships the bindings (`_cublas.cublas`) and its vendor `matmul` wraps them,
but that wrapper allocates and zeroes a fresh 32 MB workspace on EVERY call
(an allocation inside a captured graph, and 32 MB of memset per GEMM). This
calls `cublasGemmEx` directly on MAX's shared per-context handle with ONE
persistent workspace per context (`_shared_workspace`).

⚠ ONE HANDLE AND ONE WORKSPACE PER STREAM, NOT MAX'S. MAX keeps one cuBLAS
handle per DEVICE (`_get_global_handle` keys it by `ctx.id()`, the device's
number: two `DeviceContext`s on the Orin both say 0 and get the same handle)
and re-attaches it to the caller's stream on every call. A process whose
models each run on their own thread with their own context (the room demo:
the recogniser, d1, the reply model and the voice, loading at the same time)
then races: one thread attaches its stream, another attaches its own, and the
first one's GEMM is launched on the second's stream, while both use one
workspace. The demo's start-up lost d1 to it (`cublas_gemm: [29x2048]
K=7680 ... EXECUTION_FAILED` in d1's warm-up, docs/ROBOT_BRAIN_PLAN.md and
docs/NN_MODEL_PORTS_PLAN.md §12.8.7). So `cublas_handle` creates a handle per
stream, bound to that stream once, and the workspace is per stream too: a
stream is driven from one thread, and its GEMMs run in order.

Row-major → cuBLAS's column-major: a row-major X[r, c] is the column-major
Xᵀ, so C = AᵀB (row-major) is Cᵀ = Bᵀ·A (column-major) = go_col · x_colᵀ:
ops (N, T), dims (N, K, B), leading dims (N, K, N) — the call MAX's own
wrapper makes for `transpose_a=True, c_row_major=True`.

NVIDIA only. Deterministic (cuBLAS's default, atomics-free GEMMs), so an
eager step and its CUDA-graph replay stay bit-identical.
"""

from max.gpu.host import default_accelerator
from std.sys.defines import get_defined_string, is_defined
from std.ffi import _get_global_or_null, external_call
from std.memory.alloc import Layout as AllocLayout
from max.gpu.host import KernelLoadScope
from max.gpu.host import CUDA
from max.gpu.host import DeviceContext, DeviceBuffer
from linalg.matmul.vendor.blas import _get_global_handle, Backend, _ffi_void_ptr
from _cublas.cublas import (
    Algorithm,
    ComputeType,
    _convert_to_cublas_datatype,
    _convert_to_cublas_transpose,
    check_cublas_error,
    cublasGemmEx,
    cublasMath_t,
    cublasSetMathMode,
    cublasSetWorkspace,
    cublasCreate,
    cublasSetStream,
    cublasHandle_t,
)
from _cublas.dtype import DataType

from noeira.nn.constants import DT
from std.memory import alloc


comptime GEMM_PATH = get_defined_string["NN_GEMM_PATH", "auto"]()
"""Which GEMM `Linear` / `LinearAct` use on NVIDIA (fp32), for A/B runs.

  - `auto` (default): the backward through `cublas_gemm`; the forward through
    it where `cublas_fwd` says so, MAX's `mm` / `mm_bias` elsewhere;
  - `max`: MAX's GEMMs everywhere, padded where MAX's dispatch needs it (the
    paths before cuBLAS);
  - `cublas`: `cublas_gemm` for every forward and backward GEMM;
  - `fwdmax` / `bwdmax`: MAX's GEMMs for the forward / the backward only, the
    other direction as `auto` (to bisect a difference between the two);
  - `linmax` / `convmax`: MAX's GEMMs for `Linear` / `LinearAct` only, or for
    `Conv2D` only (bisects a model-level difference between the two)."""

comptime CUBLAS_FP32 = is_defined["NN_CUBLAS_FP32"]()
"""`-D NN_CUBLAS_FP32`: `cublas_gemm` computes every GEMM in full fp32."""


def cublas_tf32(m: Int, n: Int, k: Int) -> Bool:
    """Whether a `cublas_gemm` of `m * n * k` multiply-adds runs in TF32
    (comptime). A layer's three GEMMs (forward, dW, dx) share the product
    B * IN * OUT, so a layer gets one precision.

    Full fp32 below 2^24 MACs: there it costs 0-20 % over TF32 on an RTX 5090
    (a few us), and it is what the small-batch layers ran before: MAX's
    vendor fallback computes fp32, and PPO on Hopper (minibatch 64) stalled
    in 7 of 20 seeds with TF32 GEMMs against 2 of 20 on the old path and 3 of
    15 in fp32. From 2^24 up, TF32 (fp32 costs 1.3-2.3x there), as MAX's
    multistage kernel always ran those shapes: SAC's 256-wide trunk at batch
    256, GPT, ViT."""
    if CUBLAS_FP32:
        return False
    return m * n * k >= (1 << 24)

comptime CUBLAS_BWD = default_accelerator().is_nvidia_gpu() and GEMM_PATH != "max" and GEMM_PATH != "bwdmax" and GEMM_PATH != "linmax"
"""The NVIDIA fp32 backward of `Linear` / `LinearAct` runs on `cublas_gemm`."""


def cublas_fwd(m: Int, n: Int, k: Int, padded: Bool) -> Bool:
    """Whether a forward GEMM `[m, k] @ [k, n]` runs on `cublas_gemm` (comptime).
    `padded`: MAX's dispatch would need the operands padded to take its
    multistage path.

    `auto` keeps MAX's GEMM in the three regimes where it measured faster
    (`benchmarks/bench_linear_gemm_paths_gpu.mojo`, RTX 5090, 119 shapes from
    noeira's agents and nn examples); everywhere else cuBLAS was 1.0-20x
    faster, most of all at the small and mid-size shapes RL nets run (2-3x
    typical; a padded 128-wide tile over an 8- or 64-wide layer):

      - m == 1 on an aligned shape: MAX's GEMV (SAC eval [1, 256] @ [256,
        256]: 2.5 vs 2.7 us);
      - m >= 16384, 96 <= k <= 1024, n >= 64: MAX's multistage kernel at
        large batch (GPT qkv [16384, 384] @ [384, 1152]: 170 vs 210 us;
        PPO GAE [24576, 99] @ [99, 512]: 67 vs 75 us);
      - m <= 32 with a weight of 2^25+ elements on an aligned shape: weight
        streaming (DreamerV3's [16, 3072] @ [3072, 13824]: 109 vs 144 us).

    With this rule every measured shape is within 4% of the faster path."""
    if not default_accelerator().is_nvidia_gpu() or GEMM_PATH == "max" or GEMM_PATH == "fwdmax" or GEMM_PATH == "linmax":
        return False
    if GEMM_PATH == "cublas":
        return True
    if m == 1 and not padded:
        return False
    if m >= 16384 and k >= 96 and k <= 1024 and n >= 64:
        return False
    if m <= 32 and k * n >= (1 << 25) and not padded:
        return False
    return True


comptime CUBLAS_WS_BYTES = 32 * 1024 * 1024
"""The shared workspace. With 4 MiB cuBLAS picked slower kernels for the
backward at large batch (dW over 6144 rows: 79 vs 35 us with 32 MiB, where
MAX's took 56); 32 MiB is NVIDIA's recommendation for Hopper and later.
Less only makes it pick other kernels, never fail."""


comptime CUBLAS_MAX_HANDLE = is_defined["NOEIRA_CUBLAS_MAX_HANDLE"]()
"""`-D NOEIRA_CUBLAS_MAX_HANDLE`: the old path, MAX's one handle per device and a workspace per device, for the
before / after of `tests/nn/test_cublas_threads_gpu.mojo`. Never for a program."""


def _stream_key(c: DeviceContext[]) raises -> Int:
    """What tells one context's stream from another's (`ctx.id()` is the device's number)."""
    var s = CUDA(c.stream())
    if not s:
        raise Error("cublas: the context has no CUDA stream")
    return Int(s.value())


def cublas_handle(c: DeviceContext[]) raises -> cublasHandle_t[MutAnyOrigin]:
    """`noeira`'s cuBLAS handle for `c`'s stream: created on first use, bound to that stream, kept for the
    life of the process (the module note: MAX's is one per device, shared by every thread)."""
    var name = String("NOEIRA_CUBLAS_H_", _stream_key(c))
    var g = _get_global_or_null(name)
    if g:
        return g.value().unsafe_bitcast[cublasHandle_t[MutAnyOrigin]]()[]
    var h = cublasHandle_t[MutAnyOrigin]()
    with KernelLoadScope(c):
        check_cublas_error(cublasCreate(Pointer(to=h)))
    check_cublas_error(cublasSetStream(h, CUDA(c.stream())))
    var p = alloc(AllocLayout[cublasHandle_t[MutAnyOrigin]].single()).unsafe_leak()
    p.unsafe_write(h)
    external_call["KGEN_CompilerRT_InsertGlobal", NoneType](
        StringSpan(name), p.unsafe_bitcast[NoneType]()
    )
    return h


def _shared_workspace(c: DeviceContext[]) raises -> DeviceBuffer[DType.uint8]:
    """The stream's cuBLAS workspace: ONE buffer per `DeviceContext` stream, created
    on first use and kept for the life of the process (a captured graph holds
    its raw pointer). Shared by every layer: GEMMs on one stream run in order,
    so they never use it at the same time.

    Created on the first call, which must be EAGER (an allocation cannot be
    captured); every trainer runs its step once before capturing it. Stored
    the way MAX keeps its per-context BLAS handle (`_get_global_handle`)."""
    var name = String("NOEIRA_CUBLAS_WS_", Int(c.device().id) if CUBLAS_MAX_HANDLE else _stream_key(c))
    var g = _get_global_or_null(name)
    if g:
        return g.value().unsafe_bitcast[DeviceBuffer[DType.uint8]]()[]
    var p = alloc(AllocLayout[DeviceBuffer[DType.uint8]].single()).unsafe_leak()
    p.unsafe_write(c.enqueue_create_buffer[DType.uint8](CUBLAS_WS_BYTES))
    external_call["KGEN_CompilerRT_InsertGlobal", NoneType](
        StringSpan(name), p.unsafe_bitcast[NoneType]()
    )
    return p[]


def cublas_gemm[
    TA: Bool, TB: Bool, TF32: Bool = True
](
    c: DeviceContext[],
    dst: DeviceBuffer[DT],
    a: DeviceBuffer[DT],
    b: DeviceBuffer[DT],
    M: Int,
    N: Int,
    K: Int,
    beta: Float32,
    alpha: Float32 = 1.0,
) raises:
    """`dst[M, N] = alpha · op(a) @ op(b) + beta · dst`, all row-major fp32 (computed
    in TF32 when `TF32`, else full fp32; see `cublas_tf32`): op(a) is a[M, K], or a[K, M]ᵀ when `TA`; op(b) is b[K, N], or
    b[N, K]ᵀ when `TB`. The workspace is the context's shared one
    (`_shared_workspace`).

    Row-major X with row stride ld is cuBLAS's column-major Xᵀ, so
    out = op(a)·op(b) is outᵀ = op(b)ᵀ·op(a)ᵀ: cuBLAS gets (b, a) with the
    same transpose flags, dims (N, M, K) and the operands' own row strides as
    leading dimensions — MAX's own `c_row_major` mapping."""
    comptime assert DT == DType.float32, "cublas_gemm: fp32 only"
    _gemm_ex[TA, TB, DT, DT, TF32](c, dst, a, b, M, N, K, beta, alpha)


def cublas_gemm_lp[
    TA: Bool, TB: Bool, IN_DT: DType, OUT_DT: DType
](
    c: DeviceContext[],
    dst: DeviceBuffer[OUT_DT],
    a: DeviceBuffer[IN_DT],
    b: DeviceBuffer[IN_DT],
    M: Int,
    N: Int,
    K: Int,
    beta: Float32,
) raises:
    """`cublas_gemm` with low-precision operands, for the bf16-flow `Linear`:
    `a` and `b` are `IN_DT` (bf16), `dst` is `OUT_DT` — bf16 for an
    activation (y, dx), fp32 for the master weight gradient, accumulated in
    place with `beta = 1`. Accumulation is fp32 (`COMPUTE_32F`) either way;
    bf16 operands run on the tensor cores without a TF32 mode."""
    _gemm_ex[TA, TB, IN_DT, OUT_DT, False](c, dst, a, b, M, N, K, beta)


def cublas_gemm_i8(
    c: DeviceContext[],
    dst: DeviceBuffer[DType.int32],
    a: DeviceBuffer[DType.int8],
    b: DeviceBuffer[DType.int8],
    M: Int,
    N: Int,
    K: Int,
) raises:
    """`dst[M, N] = a[M, K] @ b[N, K]^T`, int8 operands, exact int32 sums, on the
    int8 tensor cores (`COMPUTE_32I`). Row-major as `cublas_gemm`; only this
    one transpose form: it is cuBLAS's "TN" in column-major, the form int8
    GEMMs require. cuBLAS also wants `K` and the leading dimensions to be
    multiples of 4 (checked here)."""
    comptime assert default_accelerator().is_nvidia_gpu(), "cuBLAS is NVIDIA-only"
    if K % 4 != 0 or N % 4 != 0:
        raise Error(String("cublas_gemm_i8: K (", K, ") and N (", N, ") must be multiples of 4"))
    var ws = _shared_workspace(c)
    var handle: cublasHandle_t[MutAnyOrigin]
    comptime if CUBLAS_MAX_HANDLE:
        handle = _get_global_handle[DT, Backend.CUBLAS](c)._get_cublas()
    else:
        handle = cublas_handle(c)
    check_cublas_error(
        cublasSetWorkspace(handle, _ffi_void_ptr(ws.unsafe_ptr()), CUBLAS_WS_BYTES)
    )
    check_cublas_error(cublasSetMathMode(handle, cublasMath_t.CUBLAS_DEFAULT_MATH))
    var alpha_v = Int32(1)
    var beta_v = Int32(0)
    check_cublas_error(
        cublasGemmEx(
            handle,
            _convert_to_cublas_transpose(True),
            _convert_to_cublas_transpose(False),
            Int32(N),
            Int32(M),
            Int32(K),
            Pointer(to=alpha_v).unsafe_bitcast[NoneType]().as_imm().as_unsafe_any_origin(),
            _ffi_void_ptr(b.unsafe_ptr()),
            DataType.R_8I,
            Int32(K),
            _ffi_void_ptr(a.unsafe_ptr()),
            DataType.R_8I,
            Int32(K),
            Pointer(to=beta_v).unsafe_bitcast[NoneType]().as_imm().as_unsafe_any_origin(),
            _ffi_void_ptr(dst.unsafe_ptr()),
            DataType.R_32I,
            Int32(N),
            ComputeType.COMPUTE_32I,
            Algorithm.DEFAULT,
        ),
        msg=String("cublas_gemm_i8: [", M, "x", N, "] K=", K),
    )


def _gemm_ex[
    TA: Bool, TB: Bool, IN_DT: DType, OUT_DT: DType, TF32: Bool
](
    c: DeviceContext[],
    dst: DeviceBuffer[OUT_DT],
    a: DeviceBuffer[IN_DT],
    b: DeviceBuffer[IN_DT],
    M: Int,
    N: Int,
    K: Int,
    beta: Float32,
    alpha: Float32 = 1.0,
) raises:
    """The one `cublasGemmEx` call behind `cublas_gemm` / `cublas_gemm_lp`
    (row-major mapping in `cublas_gemm`'s docstring)."""
    comptime assert default_accelerator().is_nvidia_gpu(), "cuBLAS is NVIDIA-only"
    var ws = _shared_workspace(c)
    var handle: cublasHandle_t[MutAnyOrigin]
    comptime if CUBLAS_MAX_HANDLE:
        handle = _get_global_handle[DT, Backend.CUBLAS](c)._get_cublas()
    else:
        handle = cublas_handle(c)
    check_cublas_error(
        cublasSetWorkspace(handle, _ffi_void_ptr(ws.unsafe_ptr()), CUBLAS_WS_BYTES)
    )
    check_cublas_error(
        cublasSetMathMode(
            handle,
            cublasMath_t.CUBLAS_TF32_TENSOR_OP_MATH if TF32 else cublasMath_t.CUBLAS_DEFAULT_MATH,
        )
    )
    var alpha_v = alpha
    var beta_v = beta
    var lda = M if TA else K
    var ldb = K if TB else N
    check_cublas_error(
        cublasGemmEx(
            handle,
            _convert_to_cublas_transpose(TB),
            _convert_to_cublas_transpose(TA),
            Int32(N),
            Int32(M),
            Int32(K),
            Pointer(to=alpha_v)
            .unsafe_bitcast[NoneType]()
            .as_imm()
            .as_unsafe_any_origin(),
            _ffi_void_ptr(b.unsafe_ptr()),
            _convert_to_cublas_datatype[IN_DT](),
            Int32(ldb),
            _ffi_void_ptr(a.unsafe_ptr()),
            _convert_to_cublas_datatype[IN_DT](),
            Int32(lda),
            Pointer(to=beta_v)
            .unsafe_bitcast[NoneType]()
            .as_imm()
            .as_unsafe_any_origin(),
            _ffi_void_ptr(dst.unsafe_ptr()),
            _convert_to_cublas_datatype[OUT_DT](),
            Int32(N),
            ComputeType.COMPUTE_32F_FAST_TF32 if TF32 else ComputeType.COMPUTE_32F,
            Algorithm.DEFAULT,
        ),
        msg=String("cublas_gemm: [", M, "x", N, "] K=", K, " TA=", TA, " TB=", TB, " ", IN_DT, "->", OUT_DT),
    )
