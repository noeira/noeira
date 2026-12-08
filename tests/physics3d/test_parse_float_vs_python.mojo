"""`xml_parser._parse_float` against CPython's `float()`, bit for bit.

CPython's `float()` is correctly rounded (David Gay's algorithm), so it is
the reference: every string below must parse to the same double.

The strings are what generated MJCF holds. `repr` writes a double's shortest
round-trip digits, up to 17 significant ones, with up to four leading zeros
before scientific notation takes over (`0.00037499999999999995`). `%g` and
`%.17g` write 6 and 17 significant digits. Scientific forms come from numpy
(`format_float_scientific`, as `d0_fold_ref._sci` writes them). The values
are random doubles from 1e-12 to 1e6, both signs, with a fixed seed, plus
hand-picked cases: leading zeros, 17-digit mantissas over 2^53, more than
17 digits, exponents past 22.

Two defects this gates (found 8 Dec 2026, G6b's host check):
  - a fraction's leading zeros counted among the 17 digits kept, so
    "0.00037499999999999995" kept 13 significant digits and parsed 2.7e-13
    relative off;
  - a mantissa over 2^53 (most 17-digit `repr`s) was accumulated in float
    arithmetic and scaled in two roundings (the fraction, then the exponent),
    so it parsed an ulp or two off.

Not vacuous: the parser before the fix failed 5,221 of these strings
(worst: "0.0000000000000000000001" parsed to 0) and two of the five comptime
ones ("0.30000000000000004" parsed to 0.3: the integer part's "0" counted).

Past a decimal exponent of 280 the parser scales in steps
(`xml_parser._scale10`); those strings (`FAR`) are held to 4 ulp, not to
the bit.

The comptime path is checked too: a few strings are parsed in a `comptime`
expression (the comptime MJCF parser's path) and compared with the same
reference.

Run: pixi run mojo run -I . tests/physics3d/test_parse_float_vs_python.mojo
"""
from std.python import Python, PythonObject

from noeira.physics3d.parser.xml_parser import _parse_float


def _bits(x: Float64) -> UInt64:
    return SIMD[DType.float64, 1](x).to_bits[DType.uint64]()


def _ref_bits(struct_: PythonObject, v: PythonObject) raises -> UInt64:
    """A Python float's bits, read through `struct` as a signed int64 (a
    Python int past 2^63 does not convert)."""
    return UInt64(Int64(Int(py=struct_.unpack("<q", struct_.pack("<d", v))[0])))


def _strings() raises -> PythonObject:
    """The test's strings, built in Python (seeded)."""
    var gen = Python.import_module("builtins").exec
    var ns = Python.dict()
    gen(
        """
import random, numpy as np
rng = random.Random(1234)
vs = []
for _ in range(4000):
    e = rng.uniform(-12, 6)
    v = rng.random() * 10.0 ** e
    vs.append(-v if rng.random() < 0.3 else v)
# exact powers of two and short decimals, as hand-written MJCF has them
vs += [0.5, 0.25, 0.002, 0.01, 0.3, 1e6, 3e-4, 0.0075, 0.14, 0.24]
HAND = ['0.00037499999999999995', '0.0037499999999999999', '0.000099999999999999995',
        '3.7499999999999995e-4', '9007199254740993', '9007199254740993.0',
        '12345678901234567890', '0.12345678901234567890123', '1.0000000000000002',
        '0.30000000000000004', '1e-30', '2.5e-25', '1e23', '123.456e20', '-0.0', '0',
        '+1.5', '1E-3', '007.25', '0.0000000000000000000001']
out = [repr(v) for v in vs] + ['%g' % v for v in vs] + ['%.17g' % v for v in vs]
out += [np.format_float_scientific(v, unique=True, trim='-') for v in vs]
out += ['%.20f' % v for v in vs[:500] if abs(v) > 1e-3] + HAND
""",
        ns,
    )
    return ns["out"]


def main() raises:
    var strs = _strings()
    var builtins = Python.import_module("builtins")
    var struct_ = Python.import_module("struct")
    var n = Int(py=builtins.len(strs))
    var bad = 0
    var shown = 0
    var worst = 0.0
    for i in range(n):
        var s = String(py=strs[i])
        var ref_ = Float64(py=builtins.float(strs[i]))
        var got = _parse_float(s)
        # the reference's bits through struct, not through a Mojo conversion
        var rb = _ref_bits(struct_, builtins.float(strs[i]))
        if _bits(got) != rb:
            bad += 1
            var rel = abs(got - ref_) / max(abs(ref_), 1e-300)
            worst = max(worst, rel)
            if shown < 12:
                print("  MISMATCH", s, "->", got, "want", ref_, "rel", rel)
                shown += 1
    print("runtime:", n, "strings,", bad, "differ from float() (worst relative", worst, ")")

    # past 1e+-280: within 4 ulp
    var far: List[String] = ["4.9406564584124654e-300", "1.7976931348623157e308", "2.2250738585072014e-290",
                             "-6.02214076e299"]
    var fbad = 0
    for k in range(len(far)):
        var ref_ = Float64(py=builtins.float(far[k]))
        var got = _parse_float(far[k])
        var ulps = abs(Float64(Int64(_bits(got)) - Int64(_bits(ref_))))
        print("  far", far[k], "->", got, "|", ulps, "ulp")
        if ulps > 4.0:
            fbad += 1

    # the comptime path (the comptime MJCF parser calls the same function)
    comptime c0 = _parse_float("0.00037499999999999995")
    comptime c1 = _parse_float("0.30000000000000004")
    comptime c2 = _parse_float("9007199254740993")
    comptime c3 = _parse_float("1.2345678901234567e-7")
    comptime c4 = _parse_float("0.002")
    var cs: List[Float64] = [c0, c1, c2, c3, c4]
    var cstr: List[String] = ["0.00037499999999999995", "0.30000000000000004", "9007199254740993",
                              "1.2345678901234567e-7", "0.002"]
    var cbad = 0
    for k in range(len(cs)):
        var rb = _ref_bits(struct_, builtins.float(cstr[k]))
        if _bits(cs[k]) != rb:
            print("  COMPTIME MISMATCH", cstr[k], "->", cs[k])
            cbad += 1
    print("comptime:", len(cs), "strings,", cbad, "differ")
    if bad > 0 or cbad > 0 or fbad > 0:
        raise Error("test_parse_float_vs_python: FAIL")
    print("test_parse_float_vs_python: PASS")
