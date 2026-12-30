"""Which lane computes which pair of a contact's dofs, for the Hessian of the
one-warp Newton kernel (`newton_warp`, `WARP_HESS_SCHED`).

A contact adds `J_a . C . J_b` to the entry of every pair `(a, b)`, `b <= a <
nd`, of its `nd` support dofs. Dealt as pair `p` to lane `p mod 32`, a lane
reads two fresh rows a pair and finds `a` with a square root. Here a lane
keeps ONE column `b` and takes three rows `a` of it, so it reads `b`'s row
once for three products.

The pairs are cut in SETS of consecutive rows, `lo <= a < hi`. Within a set,
column `b` has rows `max(lo, b) .. hi - 1`, dealt to as many lanes as it takes
at three a lane, the lanes' rows interleaved; `hi` is the largest for which
the columns fit the warp. The first set is the first 12 dofs: one leg of a
robot with a free base. A support of `nd` dofs needs the sets with `lo < nd`,
and in them a pair counts when `a < nd`. The layout (a fixed column a lane,
three passes) is NablaEngine's `hess_columns`.

Rows past the 32nd are not scheduled: their columns alone outnumber the warp.

Everything here is integer arithmetic on the host or the device, and
`tests/physics3d/test_hess_sched.mojo` checks every size on the CPU.
"""

comptime HESS_PASSES: Int = 3
# The lanes a set is dealt to. A constant and not `WARP_SIZE`, which is 0 in a
# build for a machine without a GPU, where the schedule would cover no row.
comptime HESS_LANES: Int = 32
# "No row": above any support's size.
comptime HESS_NONE: Int = 255


@always_inline
def _rows_to_lanes(rows: Int) -> Int:
    return (rows + HESS_PASSES - 1) // HESS_PASSES


def hess_sched_rows(nv: Int) -> Int:
    """Rows the schedule covers for supports of up to `nv` dofs."""
    return nv if nv < HESS_LANES else HESS_LANES


def hess_set_end(lo: Int, kd: Int) -> Int:
    """The end `hi` of the set that starts at row `lo`, of `kd` rows."""
    var best = lo + 1
    for hi in range(lo + 1, kd + 1):
        var lanes = 0
        for b in range(hi):
            lanes += _rows_to_lanes(hi - (lo if lo > b else b))
        if lanes > HESS_LANES:
            break
        best = hi
    return best


def hess_set_lo(k: Int, kd: Int) -> Int:
    """The first row of set `k`; `kd` past the last set."""
    var lo = 0
    for _ in range(k):
        if lo >= kd:
            return kd
        lo = hess_set_end(lo, kd)
    return lo


def hess_set_count(kd: Int) -> Int:
    """The sets that cover `kd` rows."""
    var n = 0
    var lo = 0
    while lo < kd:
        lo = hess_set_end(lo, kd)
        n += 1
    return n


@always_inline
def hess_sched_word(lo: Int, hi: Int, lane: Int) -> UInt32:
    """This lane's pairs of the set `lo .. hi`: the column in bits 0-7, its
    three rows in bits 8-15, 16-23 and 24-31 (`HESS_NONE`: none)."""
    var left = lane
    for b in range(hi):
        var first = lo if lo > b else b
        var n = _rows_to_lanes(hi - first)
        if left < n:
            var w = UInt32(b)
            for t in range(HESS_PASSES):
                var a = first + left + n * t
                if a >= hi:
                    a = HESS_NONE
                w |= UInt32(a) << UInt32(8 + 8 * t)
            return w
        left -= n
    return UInt32(0xFFFFFF00)
