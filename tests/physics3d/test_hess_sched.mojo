"""`solver/hess_sched`: every pair of a contact's dofs goes to one lane, once.

For every support size the one-warp Newton kernel can schedule (up to 32
rows, robots of 1 to 64 dofs), the sets a support needs are walked as the
kernel walks them (`_hess_set_add`: a set counts when it starts under `nd`, a
column when it is in the support, a row likewise), and each pair `(a, b)`,
`b <= a < nd`, must come up exactly once, with no pair outside.

Also: the first set is the 12 dofs of a leg on a free base, the case the cut
was chosen for, and a set never needs more lanes than a warp has.

CPU. Run: pixi run mojo run -I . tests/physics3d/test_hess_sched.mojo
"""

from noeira.physics3d.solver.hess_sched import (
    HESS_PASSES,
    hess_sched_rows,
    hess_sched_word,
    hess_set_count,
    hess_set_lo,
)


def main() raises:
    var sizes = 0
    for nv in range(1, 65):
        var kd = hess_sched_rows(nv)
        if kd != min(nv, 32):
            raise Error("nv " + String(nv) + ": the schedule covers " + String(kd) + " rows")
        var sets = hess_set_count(kd)
        if hess_set_lo(0, kd) != 0 or hess_set_lo(sets, kd) != kd:
            raise Error("nv " + String(nv) + ": the sets do not cover the rows")
        if nv >= 12 and hess_set_lo(1, kd) < 12:
            raise Error("a leg's 12 dofs take more than one set")
        for nd in range(1, kd + 1):
            var seen = List[Int]()
            for _ in range(32 * 32):
                seen.append(0)
            for s in range(sets):
                var lo = hess_set_lo(s, kd)
                if lo >= nd:
                    continue
                for lane in range(32):
                    var w = hess_sched_word(lo, hess_set_lo(s + 1, kd), lane)
                    var b = Int(w & 255)
                    if b >= nd:
                        continue
                    for t in range(HESS_PASSES):
                        var a = Int((w >> UInt32(8 + 8 * t)) & 255)
                        if a < nd:
                            seen[a * 32 + b] += 1
            for a in range(32):
                for b in range(32):
                    var want = 1 if b <= a and a < nd else 0
                    if seen[a * 32 + b] != want:
                        raise Error(
                            "nv " + String(nv) + ", support " + String(nd) + ": pair ("
                            + String(a) + ", " + String(b) + ") is taken "
                            + String(seen[a * 32 + b]) + " times"
                        )
            sizes += 1
    print("test_hess_sched: ALL PASS (", sizes, "supports;", hess_set_count(32), "sets for 32 rows )")
