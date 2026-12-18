"""DreamerV3 CPU↔GPU train-step parity (Metal) — CONTINUOUS (Gaussian) actor.

Builds a CPU trainer and a GPU trainer with IDENTICAL config, feeds both a
BYTE-IDENTICAL fixed minibatch (via `load_minibatch`) plus identical
pre-seeded imagination noise, runs N `_run_minibatch`s on each target and
compares per-step WM + AC losses.

This is the validation gate for the `_ac_gpu`→`_ac_cpu` parity port (NS=T·B
imagination starts, mean-normalized cotangents, repval value-loss). Both paths
read the SAME pre-filled `state.noise[(t*NS+b)*ACT+a]`, so the only difference
is CPU vs GPU kernel arithmetic → expect float32-level agreement.

NOTE: the minibatch is loaded directly (not drawn from the replay). As of
Stage 3 P2b the backends use genuinely different samplers (host `SequenceReplay`
vs device-Philox `GPUSequenceReplay`), so they no longer draw the same window
from the same host seed; the replays are gated separately by
`tests/nn/dreamerv3/test_gpu_sequence_replay.mojo`. This test isolates the
WM/AC MATH parity by feeding identical inputs.

Run: `pixi run -e apple mojo run -I . tests/nn/test_dreamerv3_ac_parity.mojo`
"""

from std.memory import alloc
from std.random import seed
from std.testing import assert_true
from max.gpu.host import DeviceContext

from noeira.nn.constants import DT
from noeira.deep_agents.dreamerv3.trainer import DreamerV3Trainer
from std.memory.alloc import unsafe_alloc

comptime OBS = 3
comptime ACT = 1
comptime DETER = 16
comptime H = 12
comptime STOCH = 3
comptime CLASSES = 5
comptime BLOCKS = 4
comptime TOKEN = 8
comptime DEC_U = 8
comptime HU = 8
comptime VU = 8
comptime PU = 8
comptime BINS = 7
comptime B = 2
comptime T = 3
comptime T_IMAG = 4
comptime CAP = 256
comptime ITERS = 12
comptime SEED = 1234

comptime CpuTr = DreamerV3Trainer[
    "cpu", OBS, ACT, DETER, H, STOCH, CLASSES, BLOCKS, TOKEN, DEC_U, HU, VU,
    PU, BINS, B, T, T_IMAG, CAP,
]
comptime GpuTr = DreamerV3Trainer[
    "gpu", OBS, ACT, DETER, H, STOCH, CLASSES, BLOCKS, TOKEN, DEC_U, HU, VU,
    PU, BINS, B, T, T_IMAG, CAP,
]


def _lcg(mut s: UInt64) -> Scalar[DT]:
    """Deterministic [-1, 1) sample from a 64-bit LCG (host-only) so the
    synthetic minibatch is reproducible."""
    s = s * UInt64(6364136223846793005) + UInt64(1442695040888963407)
    return Scalar[DT]((Float64((s >> 33)) / Float64(UInt64(1) << 31)) - 1.0)


def main() raises:
    print("=" * 70)
    print("DreamerV3 CPU↔GPU train-step parity — CONTINUOUS")
    print("=" * 70)
    var ctx = DeviceContext()

    # ── one fixed synthetic minibatch, shared by both backends ──
    var mb_obs = unsafe_alloc[Scalar[DT]](B * (T + 1) * OBS).as_unsafe_any_origin()
    var mb_act = unsafe_alloc[Scalar[DT]](B * T * ACT).as_unsafe_any_origin()
    var mb_rew = unsafe_alloc[Scalar[DT]](B * T).as_unsafe_any_origin()
    var mb_dne = unsafe_alloc[Scalar[DT]](B * T).as_unsafe_any_origin()
    var mb_fst = unsafe_alloc[Scalar[DT]](B * (T + 1)).as_unsafe_any_origin()
    var s = UInt64(99887766)
    for i in range(B * (T + 1) * OBS):
        mb_obs[unsafe_offset=i] = _lcg(s)
    for i in range(B * T * ACT):
        mb_act[unsafe_offset=i] = _lcg(s)
    for i in range(B * T):
        mb_rew[unsafe_offset=i] = _lcg(s)
        mb_dne[unsafe_offset=i] = Scalar[DT](0.0)   # episodes don't terminate in-window
    for b in range(B):
        for t in range(T + 1):
            mb_fst[unsafe_offset=b * (T + 1) + t] = Scalar[DT](1.0) if t == 0 else Scalar[DT](0.0)

    var wm_cpu = unsafe_alloc[Scalar[DT]](ITERS).as_unsafe_any_origin()
    var ac_cpu = unsafe_alloc[Scalar[DT]](ITERS).as_unsafe_any_origin()
    var wm_gpu = unsafe_alloc[Scalar[DT]](ITERS).as_unsafe_any_origin()
    var ac_gpu = unsafe_alloc[Scalar[DT]](ITERS).as_unsafe_any_origin()

    # Run parity for BOTH slowtar=False (online-value bootstrap) and slowtar=True
    # (EMA slowvalue bootstrap) — the device λ-return now honors slowtar (reads
    # svlog when True), so both must match the CPU.
    for slowtar_flag in [False, True]:
        print("--- slowtar =", slowtar_flag, " ---")
        # reseed before EACH make so both backends draw IDENTICAL initial weights.
        seed(SEED)
        var cpu = CpuTr.make(
            lr=Scalar[DT](2e-3), learning_starts=0, warmup_steps=0,
            slowtar=slowtar_flag,
        )
        seed(SEED)
        # device_noise=False → host-seeded noise (uploaded) so the GPU reads the
        # SAME noise as the CPU (production uses on-device Philox; that path can't
        # be bit-matched against host RNG, gated by the capture-parity test).
        var gpu = GpuTr.make(
            ctx=ctx, lr=Scalar[DT](2e-3), learning_starts=0, warmup_steps=0,
            device_noise=False, slowtar=slowtar_flag,
        )

        for it in range(ITERS):
            cpu.load_minibatch(mb_obs, mb_act, mb_rew, mb_dne, mb_fst)
            gpu.load_minibatch(mb_obs, mb_act, mb_rew, mb_dne, mb_fst)
            seed(SEED + it)
            cpu._run_minibatch(True)
            seed(SEED + it)
            gpu._run_minibatch(True)
            wm_cpu[unsafe_offset=it] = cpu.last_wm_loss()
            ac_cpu[unsafe_offset=it] = cpu.last_ac_loss()
            wm_gpu[unsafe_offset=it] = gpu.last_wm_loss()
            ac_gpu[unsafe_offset=it] = gpu.last_ac_loss()

        var max_wm: Scalar[DT] = 0.0
        var max_ac: Scalar[DT] = 0.0
        for it in range(ITERS):
            var dw = wm_cpu[unsafe_offset=it] - wm_gpu[unsafe_offset=it]
            if dw < 0: dw = -dw
            var da = ac_cpu[unsafe_offset=it] - ac_gpu[unsafe_offset=it]
            if da < 0: da = -da
            if dw > max_wm: max_wm = dw
            if da > max_ac: max_ac = da
        print(
            "  slowtar", slowtar_flag, " max |ΔWM| =", max_wm,
            "  max |ΔAC| =", max_ac,
        )
        assert_true(max_wm < Scalar[DT](1e-1), "WM CPU↔GPU parity")
        assert_true(max_ac < Scalar[DT](1e-1), "AC CPU↔GPU parity")
    print("=" * 70)
    print("PARITY PASSED — _ac_gpu matches _ac_cpu (slowtar False + True)")
    print("=" * 70)
    mb_obs.unsafe_free(); mb_act.unsafe_free(); mb_rew.unsafe_free(); mb_dne.unsafe_free(); mb_fst.unsafe_free()
    wm_cpu.unsafe_free(); ac_cpu.unsafe_free(); wm_gpu.unsafe_free(); ac_gpu.unsafe_free()
