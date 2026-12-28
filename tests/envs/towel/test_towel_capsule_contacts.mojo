"""A capsule against a shell's triangles in the towel's device chain, vs
MuJoCo 4.1.0.

No towel scene has a capsule, so nothing else runs this branch of `g4k`. Its
item routine (`flex_contacts._item`: the triangle's box test, then
`_cap_tri`) is called here on the 1,400 patches of
`tests/physics3d/capsule_triangle_ref.py`, each with its own tables, written
as `tables.mojo` writes them (the neighbours from `FlexShell`'s): counted
first, then written, as the kernel does. The contacts must be MuJoCo's, on
the same triangle, in the same order.

ON THE HOST always: the routine takes plain pointers. On an NVIDIA GPU, in a
kernel as well, one thread a patch.

    pixi run mojo run -I . tests/envs/towel/test_towel_capsule_contacts.mojo
    pixi run -e nvidia mojo run -I . -D NOEIRA_TOWEL_F64 tests/envs/towel/test_towel_capsule_contacts.mojo

MEASURED (28 Dec 2026): 5,924 contacts, no patch with others. The worst
distance, position and normal are 6.1e-9, 1.2e-6 and 4.1e-4 in float32 and
1.9e-17, 2.7e-15 and 9.0e-13 in float64 on the host; 5.8e-9, 3.1e-7 and 1.0e-4,
and 1.2e-17, 1.1e-15 and 3.8e-13, on an RTX 5090.
"""

from std.math import abs, sqrt
from std.python import Python
from std.sys import has_accelerator
from std.testing import assert_true, TestSuite
from max.gpu import block_idx, thread_idx
from max.gpu.host import DeviceContext, default_accelerator

from noeira.envs.towel.gpu import flex_contacts as g4m
from noeira.envs.towel.gpu.config import TOWEL_GDT
from noeira.envs.towel.gpu.params import NSHM, SH_RAD
from noeira.physics3d.constants import GEOM_CAPSULE
from noeira.physics3d.flex.shell import _neighbours

comptime R = 0.008
comptime HALF = 0.03
comptime RT = 0.002
comptime MARGIN = 0.001
comptime NV = 6
comptime NTI = 128  # a patch's integers
comptime NTF = g4m.FT0 + g4m.GS + NSHM
comptime NXS = 3 * NV + 6 * 4 + 6
comptime MAXC = 32
comptime BAR = 1e-11 if TOWEL_GDT == DType.float64 else 1e-5


struct Patches(Movable):
    var n: Int
    var TI: List[Int32]
    var TF: List[Float64]
    var GP: List[Float64]
    var XS: List[Float64]
    var want: List[Float64]  # MAXC * 8 a patch
    var count: List[Int]
    var tris: List[Int]  # 4 a patch: which of the four each one is

    def __init__(out self) raises:
        self.n = 0
        self.TI = List[Int32]()
        self.TF = List[Float64]()
        self.GP = List[Float64]()
        self.XS = List[Float64]()
        self.want = List[Float64]()
        self.count = List[Int]()
        self.tris = List[Int]()
        var sys = Python.import_module("sys")
        sys.path.insert(0, "tests/physics3d")
        var rows = List[Float64]()
        for v in Python.import_module("capsule_triangle_ref").reference():
            rows.append(Float64(py=v))
        var at = 0
        while at < len(rows):
            at = self._add(rows, at)

    def _add(mut self, rows: List[Float64], at: Int) raises -> Int:
        var four: List[Int] = [0, 1, 2, 2, 1, 3, 0, 2, 4, 1, 0, 5]
        var elem = List[Int]()
        var ids = List[Int]()
        for t in range(4):
            if rows[at + t] > 0.5:
                ids.append(t)
                for k in range(3):
                    elem.append(four[3 * t + k])
        var nt = len(ids)
        for t in range(4):
            self.tris.append(ids[t] if t < nt else -1)

        var TI = List[Int32](length=g4m.HDR, fill=0)
        TI[g4m.H_NV] = NV
        TI[g4m.H_NT] = Int32(nt)
        TI[g4m.H_NG] = 1
        TI[g4m.H_NI] = Int32(nt)
        TI[g4m.H_MID] = 1

        def put(mut TI: List[Int32], slot: Int, v: List[Int]):
            TI[slot] = Int32(len(TI))
            for x in v:
                TI.append(Int32(x))

        put(TI, g4m.H_ELEM, elem)
        put(TI, g4m.H_NBR, _neighbours(elem, NV))
        put(TI, g4m.H_ESH, List[Int](length=nt, fill=0))
        put(TI, g4m.H_VSH, List[Int](length=NV, fill=0))
        put(TI, g4m.H_VBODY, [1, 2, 3, 4, 5, 6])
        put(TI, g4m.H_GTYPE, [Int(GEOM_CAPSULE)])
        put(TI, g4m.H_GBODY, [7])
        put(TI, g4m.H_ISTART, [0, nt])
        TI[g4m.H_SHM] = Int32(g4m.FT0 + g4m.GS)
        assert_true(len(TI) <= NTI, "NTI is too small")
        TI.resize(NTI, 0)
        self.TI.extend(TI^)

        # size 3, radius, half length, rbound, box 3, its centre 3, margin
        var TF = List[Float64](length=NTF, fill=0)
        var g: List[Float64] = [
            0, 0, 0, R, HALF, R + HALF, R, R, R + HALF, 0, 0, 0, MARGIN,
        ]
        for k in range(len(g)):
            TF[g4m.FT0 + k] = g[k]
        TF[g4m.FT0 + g4m.GS + SH_RAD] = RT
        self.TF.extend(TF^)

        # the pose: any frame with that axis
        var u: List[Float64] = [rows[at + 25], rows[at + 26], rows[at + 27]]
        var a: List[Float64] = [1.0, 0.0, 0.0]
        if abs(u[0]) > 0.7:
            a = [0.0, 1.0, 0.0]
        var x: List[Float64] = [
            a[1] * u[2] - a[2] * u[1], a[2] * u[0] - a[0] * u[2],
            a[0] * u[1] - a[1] * u[0],
        ]
        var s = sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2])
        for r in range(3):
            x[r] /= s
        for r in range(3):
            self.GP.append(rows[at + 22 + r])
        for r in range(3):
            var y = (
                u[(r + 1) % 3] * x[(r + 2) % 3]
                - u[(r + 2) % 3] * x[(r + 1) % 3]
            )
            self.GP.append(x[r])
            self.GP.append(y)
            self.GP.append(u[r])

        # the vertices, the triangles' boxes and theirs
        for k in range(3 * NV):
            self.XS.append(rows[at + 4 + k])
        var lo_all: List[Float64] = [1e9, 1e9, 1e9]
        var hi_all: List[Float64] = [-1e9, -1e9, -1e9]
        for t in range(4):
            var c = List[Float64](length=3, fill=0)
            var h = List[Float64](length=3, fill=0)
            for j in range(3 if t < nt else 0):
                var lo = 1e9
                var hi = -1e9
                for k in range(3):
                    var v = rows[at + 4 + 3 * elem[3 * t + k] + j]
                    lo = min(lo, v)
                    hi = max(hi, v)
                c[j] = (lo + hi) / 2
                h[j] = (hi - lo) / 2 + RT
                lo_all[j] = min(lo_all[j], lo - RT)
                hi_all[j] = max(hi_all[j], hi + RT)
            if t < nt:
                self.XS.extend(c^)
                self.XS.extend(h^)
        self.XS.extend(lo_all^)
        self.XS.extend(hi_all^)
        self.n += 1
        self.XS.resize(self.n * NXS, 0)

        var m = Int(rows[at + 28])
        self.count.append(m)
        for k in range(8 * MAXC):
            self.want.append(rows[at + 29 + k] if k < 8 * m else 0.0)
        return at + 29 + 8 * m

    def check(self, got: List[Float64], num: List[Int32]) raises:
        """`got`: `REC` numbers a contact, MAXC a patch; `num`, 1 + NFLAG."""
        var apart = 0
        var first = -1
        var total = 0
        var worst: List[Float64] = [0.0, 0.0, 0.0]
        for p in range(self.n):
            var k = Int(num[p * (1 + g4m.NFLAG)])
            total += self.count[p]
            # MuJoCo's by triangle, as the items go
            var order = List[Int]()
            for t in range(4):
                for i in range(self.count[p]):
                    if Int(self.want[8 * (p * MAXC + i)]) == self.tris[4 * p + t]:
                        order.append(8 * (p * MAXC + i))
            var bad = k != len(order)
            for i in range(0 if bad else k):
                var o = (p * MAXC + i) * g4m.REC
                var w = order[i]
                if self.tris[4 * p + Int(got[o + 1])] != Int(self.want[w]):
                    bad = True
                    continue
                var e: List[Float64] = [abs(got[o + 2] - self.want[w + 1]), 0.0, 0.0]
                var one = 0.0
                for r in range(3):
                    e[1] = max(e[1], abs(got[o + 3 + r] - self.want[w + 2 + r]))
                    e[2] = max(e[2], abs(got[o + 6 + r] - self.want[w + 5 + r]))
                    one += got[o + 9 + r]
                if max(e[0], max(e[1], e[2] * 1e-2)) > BAR or abs(one - 1) > 1e-5:
                    bad = True
                    continue
                for r in range(3):
                    worst[r] = max(worst[r], e[r])
            if bad:
                apart += 1
                if first < 0:
                    first = p
        print("  ", self.n, "patches,", total, "contacts | patches with others:", apart, "first", first,
              "| worst: dist", worst[0], "pos", worst[1], "normal", worst[2])
        assert_true(total > 5000, "hardly a contact")
        assert_true(apart == 0, "the towel's contacts of a capsule are not MuJoCo's")


@always_inline
def _patch(TI: g4m.PI, TF: g4m.PX, GP: g4m.PX, XS: g4m.PX, OUT: g4m.PX, OI: g4m.PI, p: Int):
    """A patch, as `g4k` takes a world: count, then write."""
    var ti = TI.unsafe_offset(p * NTI)
    var tf = TF.unsafe_offset(p * NTF)
    var gp = GP.unsafe_offset(p * g4m.NP)
    var oi = OI.unsafe_offset(p * (1 + g4m.NFLAG))
    var cnt = 0
    for wr in range(2):
        cnt = 0
        for it in range(g4m._ti(ti, g4m.H_NI)):
            cnt += g4m._item(
                ti, tf, gp, XS, OUT, oi + 1, it, wr == 1, cnt, 0, p * NXS,
                p * MAXC * g4m.REC, 0,
            )
    oi[unsafe_offset=0] = Int32(cnt)


# parametric, as `_on_the_device`: the suite's reflection builds every
# function that is not, for this machine
def _kernel[BLOCK: Int](TI: g4m.PI, TF: g4m.PX, GP: g4m.PX, XS: g4m.PX, OUT: g4m.PX, OI: g4m.PI, n: Int64):
    var p = Int(block_idx.x) * BLOCK + Int(thread_idx.x)
    if p < Int(n):
        _patch(TI, TF, GP, XS, OUT, OI, p)


def test_on_the_host() raises:
    var s = Patches()
    var out = List[Float64](length=s.n * MAXC * g4m.REC, fill=0)
    var num = List[Int32](length=s.n * (1 + g4m.NFLAG), fill=0)
    print("--- the towel's capsule, on the host,", TOWEL_GDT)
    for p in range(s.n):
        _patch(
            rebind[g4m.PI](s.TI.unsafe_ptr()),
            rebind[g4m.PX](s.TF.unsafe_ptr()),
            rebind[g4m.PX](s.GP.unsafe_ptr()),
            rebind[g4m.PX](s.XS.unsafe_ptr()),
            rebind[g4m.PX](out.unsafe_ptr()),
            rebind[g4m.PI](num.unsafe_ptr()), p,
        )
    s.check(out, num)


def test_on_the_device() raises:
    # the chain is built for CUDA alone
    var there = False
    comptime if has_accelerator():
        comptime if default_accelerator().is_nvidia_gpu():
            there = True
            _on_the_device[128]()
    if not there:
        print("--- the towel's capsule on the device: SKIPPED, no NVIDIA GPU")


def _on_the_device[BLOCK: Int]() raises:
    var s = Patches()
    var ctx = DeviceContext()
    print("--- the towel's capsule, on", ctx.name(), TOWEL_GDT)
    var TI = ctx.enqueue_create_buffer[DType.int32](len(s.TI))
    var TF = ctx.enqueue_create_buffer[DType.float64](len(s.TF))
    var GP = ctx.enqueue_create_buffer[DType.float64](len(s.GP))
    var XS = ctx.enqueue_create_buffer[DType.float64](len(s.XS))
    with TI.map_to_host() as h:
        for k in range(len(s.TI)):
            h[k] = s.TI[k]
    with TF.map_to_host() as h:
        for k in range(len(s.TF)):
            h[k] = s.TF[k]
    with GP.map_to_host() as h:
        for k in range(len(s.GP)):
            h[k] = s.GP[k]
    with XS.map_to_host() as h:
        for k in range(len(s.XS)):
            h[k] = s.XS[k]
    var OUT = ctx.enqueue_create_buffer[DType.float64](s.n * MAXC * g4m.REC)
    var OI = ctx.enqueue_create_buffer[DType.int32](s.n * (1 + g4m.NFLAG))
    OUT.enqueue_fill(0)
    OI.enqueue_fill(0)
    ctx.enqueue_function[_kernel[BLOCK]](
        rebind[g4m.PI](TI.unsafe_ptr()), rebind[g4m.PX](TF.unsafe_ptr()),
        rebind[g4m.PX](GP.unsafe_ptr()), rebind[g4m.PX](XS.unsafe_ptr()),
        rebind[g4m.PX](OUT.unsafe_ptr()), rebind[g4m.PI](OI.unsafe_ptr()),
        Int64(s.n), grid_dim=(s.n + BLOCK - 1) // BLOCK, block_dim=BLOCK,
    )
    ctx.synchronize()
    var out = List[Float64](capacity=len(OUT))
    var num = List[Int32](capacity=len(OI))
    with OUT.map_to_host() as h:
        for k in range(len(OUT)):
            out.append(h[k])
    with OI.map_to_host() as h:
        for k in range(len(OI)):
            num.append(h[k])
    s.check(out, num)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
