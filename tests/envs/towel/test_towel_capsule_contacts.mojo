"""A capsule and a box against a shell's triangle in the towel's device chain,
vs MuJoCo 4.2.0.

No towel scene has a capsule, so nothing else runs that branch of `g4k`. Its
item routines (`flex_contacts._item_near`, the triangle's box test, then
`_item_contacts`, the closed forms of `flex/tri.mojo` with the triangles across
its edges, then `_item_write`) are called here on
the cases of `tests/physics3d/flex_colliders_ref.py`, what MuJoCo's own source
answers to one triangle, each with its own tables, written as `tables.mojo`
writes them. The contacts must
be MuJoCo's, in the same order. (The merging of what neighbouring triangles
share comes after the items, and is held by the scenes' gates.)

ON THE HOST always: the routine takes plain pointers. On an NVIDIA GPU, in a
kernel as well, one thread a case.

    pixi run mojo run -I . tests/envs/towel/test_towel_capsule_contacts.mojo
    pixi run -e nvidia mojo run -I . -D NOEIRA_TOWEL_F64 tests/envs/towel/test_towel_capsule_contacts.mojo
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
from noeira.physics3d.constants import GEOM_BOX, GEOM_CAPSULE

comptime RT = 0.002
comptime MARGIN = 0.001
comptime NV = 6  # the triangle, then the vertex across each of its edges
comptime GBODY = 7
comptime NTI = 128  # a case's integers
comptime NTF = g4m.FT0 + g4m.GS + NSHM
comptime NXS = 3 * NV + 6 + 6
comptime MAXC = 32
comptime BAR = 1e-11 if TOWEL_GDT == DType.float64 else 1e-5
# cases that may have other contacts, float32 being across a threshold
comptime MAY_DIFFER = 0 if TOWEL_GDT == DType.float64 else 6


struct Cases(Movable):
    var n: Int
    var TI: List[Int32]
    var TF: List[Float64]
    var GP: List[Float64]
    var XS: List[Float64]
    var want: List[Float64]  # MAXC * 7 a case
    var count: List[Int]
    var loose: List[Bool]  # MuJoCo's own answer is a tie's

    def __init__(out self, box: Bool) raises:
        self.n = 0
        self.TI = List[Int32]()
        self.TF = List[Float64]()
        self.GP = List[Float64]()
        self.XS = List[Float64]()
        self.want = List[Float64]()
        self.count = List[Int]()
        self.loose = List[Bool]()
        var sys = Python.import_module("sys")
        sys.path.insert(0, "tests/physics3d")
        var rows = List[Float64]()
        for v in Python.import_module("flex_colliders_ref").reference("box" if box else "capsule"):
            rows.append(Float64(py=v))
        var at = 1
        while at < len(rows):
            at = self._add(rows, at, Int(rows[0]), box)

    def _add(mut self, rows: List[Float64], at: Int, nin: Int, box: Bool) raises -> Int:
        # loose; position 3, rotation 9, size 3, triangle 9, the vertices
        # across its edges 9, are they 3 (and for a capsule: active 3, own 3)
        self.loose.append(rows[at] > 0.5)
        var x = at + 1
        var nbr = List[Int]()
        var own = List[Int]()
        var body: List[Int] = [1, 2, 3, 4, 5, 6]
        for k in range(3):
            nbr.append(3 + k if rows[x + 33 + k] > 0.5 else -1)
            own.append(0)
            if not box:
                own[k] = 1 if rows[x + 39 + k] > 0.5 else 0
                if rows[x + 36 + k] < 0.5:
                    body[3 + k] = GBODY  # its triangle does not meet the geom

        var TI = List[Int32](length=g4m.HDR, fill=0)
        TI[g4m.H_NV] = NV
        TI[g4m.H_NT] = 1
        TI[g4m.H_NG] = 1
        TI[g4m.H_NI] = 1
        TI[g4m.H_MID] = 1

        def put(mut TI: List[Int32], slot: Int, v: List[Int]):
            TI[slot] = Int32(len(TI))
            for e in v:
                TI.append(Int32(e))

        put(TI, g4m.H_ELEM, [0, 1, 2])
        put(TI, g4m.H_NBR, nbr)
        put(TI, g4m.H_OWN, own)
        put(TI, g4m.H_ESH, [0])
        put(TI, g4m.H_VSH, List[Int](length=NV, fill=0))
        put(TI, g4m.H_VBODY, body)
        put(TI, g4m.H_GTYPE, [Int(GEOM_BOX) if box else Int(GEOM_CAPSULE)])
        put(TI, g4m.H_GBODY, [GBODY])
        put(TI, g4m.H_ISTART, [0, 1])
        TI[g4m.H_SHM] = Int32(g4m.FT0 + g4m.GS)
        assert_true(len(TI) <= NTI, "NTI is too small")
        TI.resize(NTI, 0)
        self.TI.extend(TI^)

        # size 3, radius, half length, rbound, box 3, its centre 3, margin
        var s0 = rows[x + 12]
        var s1 = rows[x + 13]
        var s2 = rows[x + 14]
        var g: List[Float64]
        if box:
            g = [s0, s1, s2, 0, 0, sqrt(s0 * s0 + s1 * s1 + s2 * s2), s0, s1, s2, 0, 0, 0, MARGIN]
        else:
            g = [0, 0, 0, s0, s1, s0 + s1, s0, s0, s0 + s1, 0, 0, 0, MARGIN]
        var TF = List[Float64](length=NTF, fill=0)
        for k in range(len(g)):
            TF[g4m.FT0 + k] = g[k]
        TF[g4m.FT0 + g4m.GS + SH_RAD] = RT
        self.TF.extend(TF^)

        # position and rotation, row-major
        for k in range(12):
            self.GP.append(rows[x + k])

        # the vertices, the triangle's box and the shell's
        for k in range(3 * NV):
            self.XS.append(rows[x + 15 + k])
        var lo = List[Float64]()
        var hi = List[Float64]()
        for j in range(3):
            var a = rows[x + 15 + j]
            var b = rows[x + 18 + j]
            var c = rows[x + 21 + j]
            lo.append(min(a, min(b, c)) - RT)
            hi.append(max(a, max(b, c)) + RT)
        for j in range(3):
            self.XS.append((lo[j] + hi[j]) / 2)
        for j in range(3):
            self.XS.append((hi[j] - lo[j]) / 2)
        self.XS.extend(lo^)
        self.XS.extend(hi^)
        self.n += 1
        assert_true(len(self.XS) == self.n * NXS, "NXS")

        var m = Int(rows[x + nin])
        assert_true(m <= MAXC, "MAXC is too small")
        self.count.append(m)
        for k in range(7 * MAXC):
            self.want.append(rows[x + nin + 1 + k] if k < 7 * m else 0.0)
        return x + nin + 1 + 7 * m

    def check(self, got: List[Float64], num: List[Int32]) raises:
        """`got`: `REC` numbers a contact, MAXC a case; `num`, 1 + NFLAG."""
        var apart = 0
        var total = 0
        var ties = 0
        var worst: List[Float64] = [0.0, 0.0, 0.0]
        var kinds = List[Int](length=8, fill=0)
        for p in range(self.n):
            total += self.count[p]
            if self.loose[p]:
                ties += 1
                continue
            var k = Int(num[p * (1 + g4m.NFLAG)])
            var bad = k != self.count[p]
            for i in range(0 if bad else k):
                var o = (p * MAXC + i) * g4m.REC
                var w = 7 * (p * MAXC + i)
                var e: List[Float64] = [abs(got[o + 2] - self.want[w]), 0.0, 0.0]
                var one = 0.0
                for r in range(3):
                    e[1] = max(e[1], abs(got[o + 3 + r] - self.want[w + 1 + r]))
                    e[2] = max(e[2], abs(got[o + 6 + r] - self.want[w + 4 + r]))
                    one += got[o + 9 + r]
                if max(e[0], max(e[1], e[2] * 1e-2)) > BAR or abs(one - 1) > 1e-5:
                    bad = True
                    continue
                for r in range(3):
                    worst[r] = max(worst[r], e[r])
            if bad:
                apart += 1
                kinds[p % 8] += 1
        print("  ", self.n, "cases,", total, "contacts, MuJoCo's own ties", ties, "| cases with others:", apart, "by kind", kinds[0], kinds[1], kinds[2], kinds[3], kinds[4], kinds[5], kinds[6], kinds[7],
              "| worst: dist", worst[0], "pos", worst[1], "normal", worst[2])
        assert_true(total > 1000 and ties * 100 <= self.n, "hardly a contact")
        assert_true(apart <= MAY_DIFFER, "the towel's contacts of a geom are not MuJoCo's")


@always_inline
def _patch(TI: g4m.PI, TF: g4m.PX, GP: g4m.PX, XS: g4m.PX, OUT: g4m.PX, OI: g4m.PI, p: Int):
    """A case, as `g4k` takes an item: near, its contacts, written."""
    var ti = TI.unsafe_offset(p * NTI)
    var tf = TF.unsafe_offset(p * NTF)
    var gp = GP.unsafe_offset(p * g4m.NP)
    var oi = OI.unsafe_offset(p * (1 + g4m.NFLAG))
    var xb = p * NXS
    var cnt = 0
    var con = Array[g4m.F, g4m.ITEM_MAX * g4m.CONTACT_REC](fill=0)
    for it in range(g4m._ti(ti, g4m.H_NI)):
        if g4m._item_near(ti, tf, gp, XS, oi + 1, it, 0, xb, 0):
            var q = g4m._item_of(ti, tf, it, 0)
            var c = g4m._item_contacts(ti, tf, gp, XS, q, xb, con)
            g4m._item_write(ti, gp, XS, OUT, p * MAXC + cnt, q, xb, con, c)
            cnt += c
    oi[unsafe_offset=0] = Int32(cnt)


# parametric, as `_on_the_device`: the suite's reflection builds every
# function that is not, for this machine
def _kernel[BLOCK: Int](TI: g4m.PI, TF: g4m.PX, GP: g4m.PX, XS: g4m.PX, OUT: g4m.PX, OI: g4m.PI, n: Int64):
    var p = Int(block_idx.x) * BLOCK + Int(thread_idx.x)
    if p < Int(n):
        _patch(TI, TF, GP, XS, OUT, OI, p)


def _on_the_host(box: Bool) raises:
    var s = Cases(box)
    var out = List[Float64](length=s.n * MAXC * g4m.REC, fill=0)
    var num = List[Int32](length=s.n * (1 + g4m.NFLAG), fill=0)
    print("--- the towel's", "box," if box else "capsule,", "on the host,", TOWEL_GDT)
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


def test_capsule_on_the_host() raises:
    _on_the_host(False)


def test_box_on_the_host() raises:
    _on_the_host(True)


def test_on_the_device() raises:
    # the chain is built for CUDA alone
    var there = False
    comptime if has_accelerator():
        comptime if default_accelerator().is_nvidia_gpu():
            there = True
            _on_the_device[128](False)
            _on_the_device[128](True)
    if not there:
        print("--- the towel's contacts on the device: SKIPPED, no NVIDIA GPU")


def _on_the_device[BLOCK: Int](box: Bool) raises:
    var s = Cases(box)
    var ctx = DeviceContext()
    print("--- the towel's", "box," if box else "capsule,", "on", ctx.name(), TOWEL_GDT)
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
